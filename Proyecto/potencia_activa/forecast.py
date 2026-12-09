"""Funcionalidad de pronóstico: 24 h de potencia activa a partir de la historia reciente."""

import numpy as np
import pandas as pd

from calendar_co import is_holiday
from occupancy import FEATURES as OCUP_FEATURES, attach as attach_occupancy


def _get(series: pd.Series, ts, default):
    try:
        v = series.loc[ts]
        return float(v) if not pd.isna(v) else default
    except KeyError:
        return default


def forecast_day(history: pd.Series, bundle: dict, ocupacion=None) -> pd.DataFrame:
    """Pronostica las próximas 24 h desde el último timestamp válido de `history`.

    `history`: serie horaria de potencia (kW), índice datetime local. Puede tener huecos.
    `bundle`: dict con `features`, `clim` (Series multiíndice), `fallback`, `gbm_res`.
    `gbm_res` puede ser None: en ese caso el pronóstico es la climatología pura.
    `ocupacion`: DataFrame opcional con las features de ocupación indexadas por hora
    objetivo. Si falta, se lee el horario de `data/recursos`.
    """
    history = history.sort_index()
    history = history[~history.index.duplicated()]
    valid = history.dropna()
    if len(valid) < 24:
        raise ValueError("Se necesitan al menos 24 horas válidas de historia.")
    origin = valid.index[-1]
    p0 = float(valid.iloc[-1])

    # Rejilla horaria completa: los lags son por calendario, no por fila válida
    full = history.reindex(pd.date_range(history.index.min(), history.index.max(), freq="1h"))
    lag1 = _get(full, origin - pd.Timedelta(hours=1), p0)
    lag24 = _get(full, origin - pd.Timedelta(hours=24), p0)
    lag168 = _get(full, origin - pd.Timedelta(hours=168), lag24)
    roll3 = full.loc[origin - pd.Timedelta(hours=2):origin].mean()
    roll6 = full.loc[origin - pd.Timedelta(hours=5):origin].mean()
    roll24 = full.loc[origin - pd.Timedelta(hours=23):origin].mean()
    std24 = full.loc[origin - pd.Timedelta(hours=23):origin].std()
    roll3 = p0 if pd.isna(roll3) else float(roll3)
    roll6 = p0 if pd.isna(roll6) else float(roll6)
    roll24 = p0 if pd.isna(roll24) else float(roll24)
    std24 = 0.0 if pd.isna(std24) else float(std24)

    targets = [origin + pd.Timedelta(hours=k) for k in range(1, 25)]
    usa_ocup = any(f in bundle["features"] for f in OCUP_FEATURES)
    ocup = None
    if usa_ocup:
        ocup = attach_occupancy(targets, bundle, ocupacion)

    rows = []
    for k in range(1, 25):
        target = origin + pd.Timedelta(hours=k)
        prev_day = _get(full, target - pd.Timedelta(hours=24), p0)
        prev_week = _get(full, target - pd.Timedelta(hours=168), prev_day)
        a1 = 2 * np.pi * target.hour / 24
        ad = 2 * np.pi * target.dayofweek / 7
        feriado = is_holiday(target.date())
        weekend = int(target.dayofweek >= 5 or feriado)
        row = {
            "horizon": k, "P_origin": p0, "lag1": lag1, "lag24": lag24, "lag168": lag168,
            "roll3": roll3, "roll6": roll6, "roll24": roll24, "std24": std24,
            "prev_day": prev_day, "prev_week": prev_week,
            "target_hour": target.hour, "target_dow": target.dayofweek,
            "target_weekend": weekend,
            "origin_hour": origin.hour, "origin_dow": origin.dayofweek,
            "hour_sin1": np.sin(a1), "hour_cos1": np.cos(a1),
            "hour_sin2": np.sin(2 * a1), "hour_cos2": np.cos(2 * a1),
            "hour_sin3": np.sin(3 * a1), "hour_cos3": np.cos(3 * a1),
            "dow_sin": np.sin(ad), "dow_cos": np.cos(ad),
            "feriado": feriado,
        }
        if ocup is not None:
            fila = ocup.iloc[k - 1]
            for f in OCUP_FEATURES:
                row[f] = float(fila[f])
        rows.append(row)

    X = pd.DataFrame(rows)
    clim = np.array([bundle["clim"].get((h, w), bundle["fallback"])
                     for h, w in zip(X.target_hour, X.target_weekend)])
    model = bundle.get("gbm_res")
    resid = model.predict(X[bundle["features"]]) if model is not None else np.zeros(len(X))
    # En feriado no se usa el residuo: el perfil de fin de semana es el prior.
    resid = np.where(X["feriado"].values, 0.0, resid)
    out = pd.DataFrame({
        "target": targets,
        "P_hat": clim + resid,
        "P_clim": clim,
        "resid_hat": resid,
        "feriado": X["feriado"].values,
    })
    if "sigma_h" in bundle:
        sig = out["target"].dt.hour.map(bundle["sigma_h"]).astype(float)
        fallback_sig = float(bundle.get("sigma_global", 0.25))
        sig = sig.fillna(fallback_sig)
        z = float(bundle.get("z80", 1.2816))
        out["sigma"] = sig.values
        out["lower"] = out["P_hat"] - z * sig.values
        out["upper"] = out["P_hat"] + z * sig.values
    out["hora"] = out["target"].dt.strftime("%H:%M")
    return out


def forecast_holiday(date, bundle: dict) -> pd.DataFrame:
    """24 h de un feriado: perfil de fin de semana, sin residuo.

    Es el prior de feriado: si el día es festivo, el edificio no tiene
    ocupación laboral; se usa la celda de fin de semana de la climatología.
    """
    d = pd.Timestamp(date)
    if d.tzinfo is None:
        d = d.tz_localize("America/Bogota")
    rows = []
    for h in range(24):
        target = d + pd.Timedelta(hours=h)
        clim = float(bundle["clim"].get((h, 1), bundle["fallback"]))
        rows.append({
            "target": target,
            "P_hat": clim,
            "P_clim": clim,
            "resid_hat": 0.0,
            "hora": target.strftime("%H:%M"),
            "feriado": True,
        })
    out = pd.DataFrame(rows)
    if "sigma_h" in bundle:
        sig = out["target"].dt.hour.map(bundle["sigma_h"]).astype(float)
        sig = sig.fillna(float(bundle.get("sigma_global", 0.25)))
        z = float(bundle.get("z80", 1.2816))
        out["sigma"] = sig.values
        out["lower"] = out["P_hat"] - z * sig.values
        out["upper"] = out["P_hat"] + z * sig.values
    return out


def summary_forecast(fc: pd.DataFrame) -> dict:
    idx = fc["P_hat"].idxmax()
    return {
        "energia_kwh": float(fc["P_hat"].sum()),
        "pico_kw": float(fc["P_hat"].max()),
        "hora_pico": str(fc.loc[idx, "target"]),
    }


if __name__ == "__main__":
    import joblib
    from pathlib import Path

    root = Path(__file__).resolve().parent
    h = pd.read_csv(root / "data" / "processed" / "potencia_horaria_corregida.csv", index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert("America/Bogota")
    bundle = joblib.load(root / "models" / "pronostico_24h_corregido.joblib")
    hist = h["P"].dropna()
    fc = forecast_day(hist, bundle)
    print(fc.round({"P_hat": 3, "P_clim": 3, "resid_hat": 3}).to_string(index=False))
    print(summary_forecast(fc))
