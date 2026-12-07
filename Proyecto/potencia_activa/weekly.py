"""Modelo semanal de energía diaria para el chatbot.

- Tabla diaria a partir de la serie horaria.
- Climatología por tipo de día con prior de feriado.
- Residuo Ridge opcional.
- Pronóstico a 7 días, intervalos y alarmas.
"""

from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from calendar_co import day_type, holiday_name, holidays_for_year, is_holiday, model_type

ROOT = Path(__file__).resolve().parent
HOURLY = ROOT / "data" / "processed" / "potencia_horaria.csv"
TAB = ROOT / "reports" / "tables"
MODELS = ROOT / "models"
for p in (TAB, MODELS):
    p.mkdir(parents=True, exist_ok=True)

TZ = "America/Bogota"
FEATURES = ["k", "lag1", "lag7", "roll7", "trend", "last_week_same_dow"]


def _ts(value):
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize(TZ)
    else:
        ts = ts.tz_convert(TZ)
    return ts.normalize()


def build_daily_table(hourly_path=HOURLY, save=True):
    h = pd.read_csv(hourly_path, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    g = h["P"]

    def _peak_hour(s):
        if s.notna().sum() == 0:
            return ""
        return s.idxmax().strftime("%H:%M")

    daily = pd.DataFrame({
        "energia_kwh": g.resample("1D").sum(min_count=1),
        "horas_validas": g.resample("1D").count(),
        "pico_kw": g.resample("1D").max(),
        "hora_pico": g.resample("1D").apply(_peak_hour),
    })
    daily["cobertura"] = daily["horas_validas"] / 24.0
    daily["valida"] = daily["horas_validas"] >= 20
    daily["completo"] = daily["horas_validas"] >= 24
    daily["fecha"] = daily.index.date
    daily["dow"] = daily.index.dayofweek
    daily["weekend"] = daily["dow"] >= 5
    daily["holiday"] = [is_holiday(x.date()) for x in daily.index]
    daily["holiday_name"] = [holiday_name(x.date()) for x in daily.index]
    daily["tipo"] = [day_type(x.date()) for x in daily.index]
    daily["tipo_modelo"] = [model_type(x.date()) for x in daily.index]
    daily.loc[~daily["valida"], "energia_kwh"] = np.nan
    if save:
        daily.to_csv(TAB / "01_diario.csv", index_label="fecha_hora")
    return daily


def build_rows(daily, start=None, end=None):
    valid = daily[daily["completo"] & daily["energia_kwh"].notna()]
    rows = []
    for origin in valid.index:
        if start is not None and origin < _ts(start):
            continue
        if end is not None and origin > _ts(end):
            continue
        for k in range(1, 8):
            target = origin + pd.Timedelta(days=k)
            if target not in daily.index:
                continue
            if not bool(daily.loc[target, "completo"]):
                continue
            y = daily.loc[target, "energia_kwh"]
            if pd.isna(y):
                continue
            rows.append({"origin": origin, "target": target, "k": k, "y": float(y)})
    return pd.DataFrame(rows)


def mu_table(daily_train, shrink=1.0):
    valid = daily_train[daily_train["completo"] & daily_train["energia_kwh"].notna()]
    if len(valid) == 0:
        raise ValueError("No hay días válidos para entrenar.")
    overall = float(valid["energia_kwh"].mean())
    wd = valid[valid["dow"] < 5]["energia_kwh"]
    we = valid[valid["dow"] >= 5]["energia_kwh"]
    wd_mean = float(wd.mean()) if len(wd) else overall
    we_mean = float(we.mean()) if len(we) else overall

    mu = {}
    for tipo, g in valid.groupby("tipo_modelo"):
        if tipo == "feriado":
            continue
        base = we_mean if tipo in ("sab", "dom") else wd_mean
        n = len(g)
        mu[tipo] = (n * float(g["energia_kwh"].mean()) + shrink * base) / (n + shrink)

    hol = valid[valid["tipo_modelo"] == "feriado"]["energia_kwh"]
    n_h = len(hol)
    lam = 3.0 / (3.0 + n_h)
    mu["feriado"] = lam * we_mean + (1.0 - lam) * (float(hol.mean()) if n_h else we_mean)
    return mu, overall, wd_mean, we_mean


def _get(daily, ts):
    if ts in daily.index:
        v = daily.loc[ts, "energia_kwh"]
        if pd.notna(v):
            return float(v)
    return None


def feature_row(daily, origin, target, k, mu, fallback, tipo_target=None):
    lag1 = _get(daily, origin - pd.Timedelta(days=1))
    lag7 = _get(daily, origin - pd.Timedelta(days=7))
    r7 = [_get(daily, origin - pd.Timedelta(days=i)) for i in range(7)]
    r7 = [v for v in r7 if v is not None]
    roll7 = float(np.mean(r7)) if r7 else None
    r3 = [_get(daily, origin - pd.Timedelta(days=i)) for i in range(3)]
    r3 = [v for v in r3 if v is not None]
    roll3 = float(np.mean(r3)) if r3 else roll7
    trend = (roll3 - roll7) if (roll3 is not None and roll7 is not None) else 0.0
    lw = _get(daily, target - pd.Timedelta(days=7))

    tipo = tipo_target
    if tipo is None:
        tipo = daily.loc[target, "tipo_modelo"] if target in daily.index else "laboral"
    base = float(mu.get(tipo, fallback))
    return {
        "k": float(k),
        "lag1": float(lag1) if lag1 is not None else base,
        "lag7": float(lag7) if lag7 is not None else base,
        "roll7": float(roll7) if roll7 is not None else base,
        "trend": float(trend) if trend is not None else 0.0,
        "last_week_same_dow": float(lw) if lw is not None else base,
    }


def loo_climatology_residuals(daily_train):
    """Residuos leave-one-out de la climatología.

    Son la base del intervalo y de la probabilidad de alarma: el residuo
    in-sample de una tabla de 4 tipos con 15-20 días es demasiado optimista.
    """
    valid = daily_train[daily_train["completo"] & daily_train["energia_kwh"].notna()]
    rows = []
    for idx in valid.index:
        tr = valid.drop(idx)
        if len(tr) == 0:
            continue
        mu, fb, _, _ = mu_table(tr)
        base = float(mu.get(valid.loc[idx, "tipo_modelo"], fb))
        rows.append({
            "tipo_modelo": valid.loc[idx, "tipo_modelo"],
            "resid": float(valid.loc[idx, "energia_kwh"]) - base,
        })
    return pd.DataFrame(rows)


def fit_model(daily, train_end=None, use_residual=False, shrink=1.0, alpha=10.0):
    train = daily if train_end is None else daily[daily.index <= _ts(train_end)]
    mu, fallback, wd_mean, we_mean = mu_table(train, shrink)
    rows = build_rows(train)

    X_rows, y = [], []
    for _, r in rows.iterrows():
        f = feature_row(train, r["origin"], r["target"], int(r["k"]), mu, fallback)
        base = float(mu.get(train.loc[r["target"], "tipo_modelo"], fallback))
        X_rows.append(f)
        y.append(float(r["y"]) - base)

    X = pd.DataFrame(X_rows, columns=FEATURES)
    y = np.asarray(y, dtype=float)
    ridge = None
    if use_residual and len(X) >= 15:
        ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=alpha))])
        ridge.fit(X[FEATURES], y)
    ridge_res = y - (ridge.predict(X[FEATURES]) if ridge is not None else 0.0)
    loo_res = loo_climatology_residuals(train)
    # Intervalo conservador: distribución LOO de la climatología.
    sigma_t = {}
    if len(loo_res) == 0:
        q10, q90 = -10.0, 10.0
        sigma = 10.0
        ridge_sigma = 10.0
    else:
        r = loo_res["resid"].to_numpy(dtype=float)
        q10, q90 = np.quantile(r, [0.1, 0.9])
        sigma = float(np.std(r, ddof=1)) if len(r) > 1 else float(np.std(r))
        if len(ridge_res) > 1:
            ridge_sigma = float(np.std(ridge_res, ddof=1))
        elif len(ridge_res) == 1:
            ridge_sigma = 0.0
        else:
            ridge_sigma = sigma
        for t, g in loo_res.groupby("tipo_modelo"):
            n_t = len(g)
            v_t = float(np.var(g["resid"], ddof=1)) if n_t > 1 else sigma ** 2
            # encogimiento de la varianza hacia la global
            sigma_t[t] = float(np.sqrt((n_t * v_t + 3.0 * sigma ** 2) / (n_t + 3.0)))

    return {
        "mu": mu,
        "fallback": float(fallback),
        "wd_mean": float(wd_mean),
        "we_mean": float(we_mean),
        "ridge": ridge,
        "features": FEATURES,
        "q10": float(q10),
        "q90": float(q90),
        "resid_std": float(sigma),
        "sigma_t": sigma_t,
        "ridge_resid_std": float(ridge_sigma),
        "train_end": str(train.index.max().date()) if len(train) else None,
        "n_rows": int(len(X)),
        "n_days": int(train["completo"].sum()),
    }


def predict_week(bundle, daily, origin, use_naive=True):
    origin = _ts(origin)
    rows = []
    for k in range(1, 8):
        target = origin + pd.Timedelta(days=k)
        tipo = day_type(target.date())
        tipo_modelo = model_type(target.date())
        mu = float(bundle["mu"].get(tipo_modelo, bundle["fallback"]))
        f = feature_row(daily, origin, target, k, bundle["mu"], bundle["fallback"], tipo_target=tipo_modelo)
        g = 0.0
        if bundle["ridge"] is not None and tipo_modelo != "feriado":
            g = float(bundle["ridge"].predict(pd.DataFrame([f])[bundle["features"]])[0])
        naive = _get(daily, target - pd.Timedelta(days=7)) if tipo_modelo != "feriado" else None
        # Si existe el mismo día de la semana anterior, es un predictor más fuerte
        # que la media del tipo. Para feriado no se usa: el día anterior es laboral.
        e = float(naive) if (use_naive and naive is not None) else (mu + g)
        rows.append({
            "origen": origin.date(),
            "fecha": target.date(),
            "k": k,
            "tipo": tipo,
            "tipo_modelo": tipo_modelo,
            "clim": mu,
            "E_hat": e,
            "lower": e + bundle["q10"],
            "upper": e + bundle["q90"],
        })
    return pd.DataFrame(rows)


def thresholds(daily, absolute=None):
    valid = daily[daily["completo"] & daily["energia_kwh"].notna()]
    out = {}
    for t, g in valid.groupby("tipo_modelo"):
        p90 = float(g["energia_kwh"].quantile(0.9))
        if len(g) > 1:
            floor = float(g["energia_kwh"].mean() + 1.5 * g["energia_kwh"].std())
            out[t] = max(p90, floor) if np.isfinite(floor) else p90
        else:
            out[t] = p90
    # Con un solo feriado, su P90 es ese único valor: usar el mayor umbral de fin de semana.
    weekend = [out.get("sab"), out.get("dom")]
    weekend = [v for v in weekend if v is not None and np.isfinite(v)]
    out["feriado"] = max(weekend) if weekend else float(valid["energia_kwh"].quantile(0.9))
    if absolute is not None:
        out = {t: float(absolute) for t in out}
    return out


def suggest(tipo, level, fecha):
    if level in ("critica", "alta"):
        if tipo == "feriado":
            return "Día festivo: revisar equipos que quedaron encendidos; no debería haber carga de ocupación."
        return "Revisar HVAC, iluminación y equipos; comparar con el mismo día de la semana anterior."
    if level == "info":
        if tipo == "feriado":
            return "Día festivo: verificar que no queden equipos encendidos; el consumo esperado es bajo."
        return "Monitorear; el pronóstico está cerca del umbral."
    return "Sin acción."


def add_alarms(fc, daily, bundle, absolute=None):
    th = thresholds(daily, absolute=absolute)
    out = fc.copy()
    levels, probs, umbrales, sugerencias = [], [], [], []
    for _, r in out.iterrows():
        T = float(th.get(r["tipo_modelo"], th.get("feriado", np.nan)))
        sigma = float(bundle.get("sigma_t", {}).get(r["tipo_modelo"], bundle["resid_std"]))
        sigma = max(sigma, 1e-6)
        p = float(1.0 - norm.cdf((T - r["E_hat"]) / sigma))
        if r["E_hat"] > T or p > 0.8:
            level = "critica"
        elif p > 0.5:
            level = "alta"
        elif p > 0.3:
            level = "info"
        else:
            level = "sin_alerta"
        levels.append(level)
        probs.append(p)
        umbrales.append(T)
        sugerencias.append(suggest(r["tipo_modelo"], level, r["fecha"]))
    out["umbral"] = umbrales
    out["toca_umbral"] = [bool(u > t) for u, t in zip(out["upper"], umbrales)]
    out["p_excede"] = probs
    out["alerta"] = levels
    out["sugerencia"] = sugerencias
    return out


def evaluate(fc, daily):
    d = fc.copy()
    d["fecha"] = pd.to_datetime(d["fecha"]).dt.date
    actual = daily[["fecha", "energia_kwh", "completo"]].copy()
    d = d.merge(actual, on="fecha", how="left")
    d = d[d["energia_kwh"].notna() & d["completo"]].copy()
    if len(d) == 0:
        return {"n": 0}, d
    err = d["E_hat"] - d["energia_kwh"]
    m = {
        "n": int(len(d)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err) / d["energia_kwh"]) * 100),
        "cobertura80": float(((d["lower"] <= d["energia_kwh"]) & (d["energia_kwh"] <= d["upper"])).mean()),
    }
    if "clim" in d.columns:
        mae_clim = float(np.mean(np.abs(d["clim"] - d["energia_kwh"])))
        m["MAE_clim"] = mae_clim
        m["skill_clim"] = 1.0 - m["MAE"] / mae_clim if mae_clim else np.nan
    naive_map = daily[daily["completo"]].set_index("fecha")["energia_kwh"].to_dict()
    d["naive"] = [naive_map.get(f - timedelta(days=7), np.nan) for f in d["fecha"]]
    ok = d["naive"].notna()
    if ok.any():
        mae_naive = float(np.mean(np.abs(d.loc[ok, "naive"] - d.loc[ok, "energia_kwh"])))
        mae_model_naive = float(np.mean(np.abs(d.loc[ok, "E_hat"] - d.loc[ok, "energia_kwh"])))
        m["MAE_naive"] = mae_naive
        m["MAE_model_naive"] = mae_model_naive
        m["skill_naive"] = 1.0 - mae_model_naive / mae_naive if mae_naive else np.nan
    return m, d


def backtest(daily, use_residual=False, alpha=10.0, use_naive=True):
    valid = daily[daily["completo"] & daily["energia_kwh"].notna()]
    parts = []
    for origin in valid.index:
        # solo orígenes con al menos un target completo en los próximos 7 días
        future = [origin + pd.Timedelta(days=k) for k in range(1, 8)]
        if not any((t in daily.index) and bool(daily.loc[t, "completo"]) for t in future):
            continue
        bundle = fit_model(daily, train_end=origin, use_residual=use_residual, alpha=alpha)
        fc = predict_week(bundle, daily, origin, use_naive=use_naive)
        parts.append(fc)
    if not parts:
        return pd.DataFrame(), {"n": 0}
    fc = pd.concat(parts, ignore_index=True)
    metrics, detail = evaluate(fc, daily)
    return fc, metrics, detail


def forecast_week(daily, origin, bundle=None, absolute=None, use_naive=True):
    """Pronóstico de 7 días + alarmas + sugerencias para el chatbot."""
    train = daily[daily.index <= _ts(origin)]
    if bundle is None:
        bundle = fit_model(train, train_end=origin)
    fc = predict_week(bundle, daily, origin, use_naive=use_naive)
    return add_alarms(fc, train, bundle, absolute=absolute)


DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def project_holidays(daily, year=2027, bundle=None, absolute=None):
    """Proyecta la energía de los feriados de un año con el modelo actual.

    Es un escenario: usa el nivel de 2026 y el prior de feriado. No hay datos
    de 2027, así que no es una validación; sirve para planificación.
    """
    if bundle is None:
        bundle = fit_model(daily)
    mu_fer = float(bundle["mu"].get("feriado", bundle["fallback"]))
    mu_lab = float(bundle["mu"].get("laboral", bundle["fallback"]))
    mu_sab = float(bundle["mu"].get("sab", bundle["fallback"]))
    mu_dom = float(bundle["mu"].get("dom", bundle["fallback"]))
    th = thresholds(daily, absolute=absolute)
    T = float(th.get("feriado", th.get("sab", mu_fer + 10)))
    sigma = float(bundle.get("sigma_t", {}).get("feriado", bundle["resid_std"]))
    sigma = max(sigma, 1e-6)

    rows = []
    for d, name in sorted(holidays_for_year(year).items()):
        dow = d.weekday()
        e = mu_fer
        lower = e + bundle["q10"]
        upper = e + bundle["q90"]
        if dow < 5:
            normal = mu_lab
            comparacion = "laboral"
        elif dow == 5:
            normal = mu_sab
            comparacion = "sábado"
        else:
            normal = mu_dom
            comparacion = "domingo"
        ahorro = normal - e
        p = float(1.0 - norm.cdf((T - e) / sigma))
        rows.append({
            "fecha": d,
            "dia": DIAS[dow],
            "festivo": name,
            "tipo_modelo": "feriado",
            "E_hat": e,
            "lower": lower,
            "upper": upper,
            "normal_comparable": normal,
            "comparacion": comparacion,
            "ahorro_vs_normal": ahorro,
            "umbral": T,
            "p_excede": p,
            "riesgo_alto": bool(e > T or p > 0.8),
            "sugerencia": (
                "Día festivo: aprovechar para mantenimiento y verificar equipos que queden encendidos."
                if dow < 5 else
                "Día festivo en fin de semana: el consumo esperado es similar a un fin de semana normal."
            ),
        })
    return pd.DataFrame(rows)


def save(bundle, path=MODELS / "semanal.joblib"):
    joblib.dump(bundle, path)
    return path


def load(path=MODELS / "semanal.joblib"):
    return joblib.load(path)


if __name__ == "__main__":
    d = build_daily_table()
    print("Días:", len(d), "| válidos:", int(d["valida"].sum()), "| completos:", int(d["completo"].sum()))
    print(d[d["valida"]][["fecha", "tipo", "energia_kwh", "pico_kw", "horas_validas"]].tail(10).to_string(index=False))

    b_all = fit_model(d)
    save(b_all)
    print("\nBundle guardado:", {k: b_all[k] for k in ("train_end", "n_days", "n_rows", "resid_std")})

    train = d[d.index <= _ts("2026-11-15")]
    b = fit_model(train)
    print("\nDry run 16-11:", {k: b[k] for k in ("train_end", "n_days", "n_rows", "resid_std")})
    fc = forecast_week(d, "2026-11-15", b)
    print(fc.to_string(index=False))
