"""Variables exógenas: clima del campus (Open-Meteo) y feriados.

Tres preguntas:
  1. ¿Qué variables climáticas correlacionan con el consumo horario?
  2. ¿Sobrevive esa correlación al quitar el ciclo diario compartido?
  3. ¿Agregar clima mejora el pronóstico de 24 h?

La correlación cruda entre temperatura y potencia es tramposa: ambas suben
y bajan con la hora del día. Por eso se reporta también la correlación de
los residuos (consumo menos climatología vs. clima menos su ciclo horario).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import model_selection_corrected as ms  # noqa: E402
from calendar_co import is_holiday  # noqa: E402

TAB = ROOT / "reports" / "tables"
CACHE = ROOT / "data" / "processed" / "clima_horario.csv"
HOURLY = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
TZ = "America/Bogota"
LAT, LON = 5.0296, -75.4720  # campus La Nubia, Manizales

VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "apparent_temperature",
    "precipitation", "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "pressure_msl", "surface_pressure", "wind_speed_10m", "wind_gusts_10m",
    "wind_direction_10m", "shortwave_radiation", "direct_radiation", "diffuse_radiation",
    "direct_normal_irradiance", "et0_fao_evapotranspiration", "vapour_pressure_deficit",
    "soil_temperature_0_to_7cm", "soil_moisture_0_to_7cm", "boundary_layer_height",
    "cape", "sunshine_duration", "visibility",
]

WEATHER_FEATS = ["temperature_2m", "relative_humidity_2m", "cloud_cover",
                 "shortwave_radiation", "precipitation", "pressure_msl", "wind_speed_10m"]


def _to_tz(idx) -> pd.DatetimeIndex:
    idx = pd.to_datetime(idx)
    if idx.tz is None:
        return idx.tz_localize(TZ)
    return idx.tz_convert(TZ)


def load_weather() -> pd.DataFrame:
    if CACHE.exists():
        w = pd.read_csv(CACHE, index_col=0)
        w.index = _to_tz(w.index)
        return w.dropna(axis=1, how="all")

    params = {
        "latitude": LAT, "longitude": LON,
        "start_date": "2026-10-06", "end_date": "2026-11-30",
        "hourly": ",".join(VARS),
        "timezone": TZ,
    }
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=90)
    r.raise_for_status()
    payload = r.json()["hourly"]
    w = pd.DataFrame(payload)
    w.index = _to_tz(w["time"])
    w = w.drop(columns=["time"])
    w.index.name = "ts"
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    w.to_csv(CACHE, index_label="ts")
    return w


def load_hourly() -> pd.Series:
    h = pd.read_csv(HOURLY, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    return h["P"].sort_index()


def _pearson(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 10:
        return np.nan, np.nan
    r, p = stats.pearsonr(d.iloc[:, 0], d.iloc[:, 1])
    return float(r), float(p)


def hourly_correlations(p: pd.Series, w: pd.DataFrame) -> pd.DataFrame:
    """Correlación directa de cada variable climática con la potencia horaria.

    No se ajusta por la hora del día: el clima se reporta como descriptor.
    La columna `r_dentro_hora` queda solo como control de robustez.
    """
    hour = p.index.hour
    weekend = (p.index.dayofweek >= 5).astype(int)
    clim = p.groupby([hour, weekend]).transform("mean")
    resid = p - clim
    w_anom = w.groupby(w.index.hour).transform(lambda s: s - s.mean())

    rows = []
    for col in w.columns:
        raw_r, raw_p = _pearson(p, w[col])
        d = pd.concat([p, w[col]], axis=1).dropna()
        rho = float(stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]) if len(d) > 10 else np.nan
        res_r, res_p = _pearson(resid, w_anom[col])
        rows.append({
            "variable": col,
            "r": raw_r, "p": raw_p, "rho": rho,
            "r_dentro_hora": res_r, "p_dentro_hora": res_p,
        })
    out = pd.DataFrame(rows)
    out["abs_r"] = out["r"].abs()
    return out.sort_values("abs_r", ascending=False)


def daily_correlations(p: pd.Series, w: pd.DataFrame) -> pd.DataFrame:
    energy = p.resample("1D").sum(min_count=24)
    daily = pd.DataFrame({
        "temp_media": w["temperature_2m"].resample("1D").mean(),
        "temp_max": w["temperature_2m"].resample("1D").max(),
        "temp_min": w["temperature_2m"].resample("1D").min(),
        "humedad_media": w["relative_humidity_2m"].resample("1D").mean(),
        "nubosidad_media": w["cloud_cover"].resample("1D").mean(),
        "radiacion_suma": w["shortwave_radiation"].resample("1D").sum(),
        "lluvia_suma": w["precipitation"].resample("1D").sum(),
        "viento_medio": w["wind_speed_10m"].resample("1D").mean(),
        "presion_media": w["pressure_msl"].resample("1D").mean(),
    })
    rows = []
    for col in daily.columns:
        r, pv = _pearson(energy, daily[col])
        rows.append({"variable": col, "r": r, "p": pv})
    out = pd.DataFrame(rows)
    out["abs_r"] = out["r"].abs()
    return out.sort_values("abs_r", ascending=False)


def holiday_effect(p: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"P": p})
    df["fecha"] = df.index.date
    df["feriado"] = [is_holiday(d) for d in df["fecha"]]
    df["dow"] = df.index.dayofweek
    energy = df.groupby("fecha").agg(
        energia=("P", lambda s: s.sum(min_count=24)),
        horas=("P", "count"),
        feriado=("feriado", "first"),
        dow=("dow", "first"),
    )
    energy = energy[energy["horas"] >= 24]
    energy["tipo"] = np.where(energy["feriado"], "feriado",
                              np.where(energy["dow"] >= 5, "fin de semana", "laboral"))
    resumen = energy.groupby("tipo")["energia"].agg(["count", "mean", "std", "min", "max"])
    resumen["dif_vs_laboral"] = resumen["mean"] - resumen.loc["laboral", "mean"]
    resumen["dif_%"] = resumen["dif_vs_laboral"] / resumen.loc["laboral", "mean"] * 100
    return resumen.round(2)


def model_test() -> pd.DataFrame:
    """¿El clima mejora el 24 h? Mismos folds, con y sin variables climáticas."""
    df = ms.df.copy()
    df["feriado"] = [is_holiday(t.date()) for t in df["target"]]
    df["weekend_prod"] = ((df["target_dow"] >= 5) | df["feriado"]).astype(int)

    w = load_weather()
    df = df.merge(w[WEATHER_FEATS], left_on="target", right_index=True, how="left")
    if df[WEATHER_FEATS].isna().any().any():
        faltan = int(df[WEATHER_FEATS].isna().any(axis=1).sum())
        print(f"  aviso: {faltan} filas sin clima, se descartan del test")

    resultados = []
    for nombre, cols in [("sin_clima", []), ("con_clima", WEATHER_FEATS)]:
        feats = ms.FEATURES + cols
        for k in range(1, 6):
            train_days = set().union(*ms.blocks[:k])
            test_days = set(ms.blocks[k])
            tr = df[df.origin_day.isin(train_days)].dropna(subset=feats + ["y"]).copy()
            te = df[df.origin_day.isin(test_days)].dropna(subset=feats + ["y"]).copy()
            if len(te) == 0:
                continue

            c48 = tr.groupby(["target_hour", "weekend_prod"])["y"].mean()
            fb = float(tr["y"].mean())
            tr["clim"] = [c48.get((a, b), fb) for a, b in zip(tr.target_hour, tr.weekend_prod)]
            te["clim"] = [c48.get((a, b), fb) for a, b in zip(te.target_hour, te.weekend_prod)]
            tr["resid"] = tr["y"] - tr["clim"]

            t0 = time.time()
            gbm = HistGradientBoostingRegressor(
                max_depth=3, learning_rate=0.03, max_iter=150,
                l2_regularization=10.0, min_samples_leaf=30, random_state=0)
            gbm.fit(tr[feats], tr["resid"])
            pred_h = te["clim"].values + gbm.predict(te[feats])

            rf = RandomForestRegressor(
                n_estimators=400, max_depth=None, min_samples_leaf=5,
                max_features=0.5, n_jobs=-1, random_state=0)
            rf.fit(tr[feats], tr["y"])
            pred_rf = rf.predict(te[feats])

            resultados.append({
                "conjunto": nombre, "fold": k,
                "MAE_hibrido": mean_absolute_error(te.y, pred_h),
                "MAE_rf": mean_absolute_error(te.y, pred_rf),
                "segundos": time.time() - t0,
            })
    return pd.DataFrame(resultados)


def main():
    p = load_hourly()
    w = load_weather().reindex(p.index)
    cobertura = int(w.notna().any(axis=1).sum())
    print("Horas de consumo:", int(p.notna().sum()), "| horas con clima alineado:", cobertura)
    print("Rango clima:", w.index.min(), "->", w.index.max())

    hc = hourly_correlations(p, w)
    hc.to_csv(TAB / "01_clima_correlaciones_horarias.csv", index=False)
    print("\n=== Correlación del clima con el consumo horario ===")
    print(hc.head(12)[["variable", "r", "rho", "p"]].round(3).to_string(index=False))

    dc = daily_correlations(p, w)
    dc.to_csv(TAB / "01_clima_correlaciones_diarias.csv", index=False)
    print("\n=== Correlación con la energía diaria ===")
    print(dc.round(3).to_string(index=False))

    he = holiday_effect(p)
    he.to_csv(TAB / "01_feriado_efecto.csv")
    print("\n=== Efecto del feriado en la energía diaria (kWh) ===")
    print(he.to_string())

    print("\n=== ¿El clima mejora el modelo de 24 h? ===")
    mt = model_test()
    mt.to_csv(TAB / "01_clima_modelo.csv", index=False)
    piv = mt.pivot(index="fold", columns="conjunto", values=["MAE_hibrido", "MAE_rf"])
    print(piv.round(3).to_string())
    resumen = mt.groupby("conjunto")[["MAE_hibrido", "MAE_rf"]].agg(["median", "mean"])
    print("\nResumen:")
    print(resumen.round(3).to_string())


if __name__ == "__main__":
    main()
