"""Bundle 24 h: híbrido climatología + GBM del residuo, con ocupación.

La selección de 11 modelos dejó al híbrido GBM como el mejor modelo ML.
La climatología es el baseline y la ocupación programada de las salas entra
como feature del residuo: es el driver real del consumo.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from occupancy import FEATURES as OCUP_FEATURES, load_schedule

OUT = ROOT / "models"
OUT.mkdir(parents=True, exist_ok=True)

H = 24
h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria_corregida.csv", index_col=0)
h.index = pd.to_datetime(h.index, utc=True).tz_convert("America/Bogota")
h = h[["P", "n"]].copy()

h["lag1"] = h["P"].shift(1)
h["lag24"] = h["P"].shift(24)
h["lag168"] = h["P"].shift(168)
h["roll3"] = h["P"].rolling(3).mean()
h["roll6"] = h["P"].rolling(6).mean()
h["roll24"] = h["P"].rolling(24).mean()
h["std24"] = h["P"].rolling(24).std()

rows = []
for t in h.index:
    if t + pd.Timedelta(hours=H) > h.index.max():
        break
    p0 = h.loc[t, "P"]
    if np.isnan(p0):
        continue

    def g(col, default):
        v = h.loc[t, col]
        return default if np.isnan(v) else v

    lag24 = g("lag24", p0); lag168 = g("lag168", lag24)
    roll3 = g("roll3", p0); roll6 = g("roll6", p0); roll24 = g("roll24", p0)
    std24 = g("std24", 0.0); lag1 = g("lag1", p0)
    for k in range(1, H + 1):
        tt = t + pd.Timedelta(hours=k)
        y = h.loc[tt, "P"]
        if np.isnan(y):
            continue
        prev_day = h["P"].get(tt - pd.Timedelta(hours=24), np.nan)
        if np.isnan(prev_day):
            continue
        prev_week = h["P"].get(tt - pd.Timedelta(hours=168), np.nan)
        if np.isnan(prev_week):
            prev_week = prev_day
        a1 = 2 * np.pi * tt.hour / 24
        ad = 2 * np.pi * tt.dayofweek / 7
        rows.append(dict(y=y, target=tt, target_hour=tt.hour, target_weekend=int(tt.dayofweek >= 5),
                         target_dow=tt.dayofweek, horizon=k,
                         P_origin=p0, lag1=lag1, lag24=lag24, lag168=lag168,
                         roll3=roll3, roll6=roll6, roll24=roll24, std24=std24,
                         prev_day=prev_day, prev_week=prev_week,
                         origin_hour=t.hour, origin_dow=t.dayofweek,
                         hour_sin1=np.sin(a1), hour_cos1=np.cos(a1),
                         hour_sin2=np.sin(2*a1), hour_cos2=np.cos(2*a1),
                         hour_sin3=np.sin(3*a1), hour_cos3=np.cos(3*a1),
                         dow_sin=np.sin(ad), dow_cos=np.cos(ad)))
df = pd.DataFrame(rows)
schedule = load_schedule()
df = df.merge(schedule[OCUP_FEATURES], left_on="target", right_index=True, how="left")
faltan = int(df[OCUP_FEATURES].isna().any(axis=1).sum())
if faltan:
    raise SystemExit(f"{faltan} filas sin ocupación programada; revisar el recurso")

features = ["horizon", "P_origin", "lag1", "lag24", "lag168",
            "roll3", "roll6", "roll24", "std24",
            "prev_day", "prev_week", "target_hour", "target_dow",
            "target_weekend", "origin_hour", "origin_dow",
            "hour_sin1", "hour_cos1", "hour_sin2", "hour_cos2",
            "hour_sin3", "hour_cos3", "dow_sin", "dow_cos"] + OCUP_FEATURES
clim = df.groupby(["target_hour", "target_weekend"])["y"].mean()
fallback = float(df["y"].mean())
df["clim"] = [clim.get((a, b), fallback) for a, b in zip(df.target_hour, df.target_weekend)]
df["resid"] = df["y"] - df["clim"]
ocup_clim = df.groupby(["target_hour", "target_weekend"])[OCUP_FEATURES].mean()
gbm_res = HistGradientBoostingRegressor(
    max_depth=3, learning_rate=0.03, max_iter=150,
    l2_regularization=10.0, min_samples_leaf=30, random_state=0,
)
gbm_res.fit(df[features], df["resid"])
bundle = {
    "features": features,
    "clim": clim,
    "fallback": fallback,
    "gbm_res": gbm_res,
    "ocup_clim": ocup_clim,
    "usa_ocupacion": True,
    "tipo": "hibrido_gbm_ocupacion",
}

# ------------------------------------------------------------------ banda horaria
# Residuos rolling día por día con el bundle ya entrenado. La varianza por hora
# se encoge hacia la global porque con ~33 muestras por hora es inestable.
from forecast import forecast_day  # noqa: E402

TZ = "America/Bogota"
SIMULADA = ROOT / "data" / "processed" / "potencia_horaria_simulada.csv"
fuente = SIMULADA if SIMULADA.exists() else ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
serie = pd.read_csv(fuente, index_col=0)
serie.index = pd.to_datetime(serie.index, utc=True).tz_convert(TZ)
p = serie["P"].sort_index()

dias = sorted(set(p.dropna().index.normalize()))
errores = []
for dia in dias:
    act = p.loc[dia: dia + pd.Timedelta(hours=23)].dropna()
    hist = p.loc[: dia - pd.Timedelta(hours=1)].dropna()
    if len(act) < 24 or len(hist) < 24:
        continue
    fc = forecast_day(hist, bundle).set_index("target")["P_hat"]
    e = (act - fc.reindex(act.index)).dropna()
    if len(e) == 24:
        errores.append(pd.DataFrame({"hora": e.index.hour, "err": e.values}))

e = pd.concat(errores)
sigma_global = float(e["err"].std(ddof=1))
K = 10.0
sig = {}
for hora, g in e.groupby("hora")["err"]:
    n = len(g)
    v = float(g.var(ddof=1)) if n > 1 else sigma_global ** 2
    sig[hora] = float(np.sqrt((n * v + K * sigma_global ** 2) / (n + K)))

bundle["sigma_h"] = pd.Series(sig).sort_index()
bundle["sigma_global"] = sigma_global
bundle["z80"] = 1.2816
bundle["banda"] = "sigma_h encogida (k=10), z=1.2816"

TAB = ROOT / "reports" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
tabla = pd.DataFrame({
    "hora": bundle["sigma_h"].index,
    "sigma_kw": bundle["sigma_h"].values,
    "banda_80_kw": bundle["sigma_h"].values * bundle["z80"],
})
tabla.to_csv(TAB / "01_banda_horaria.csv", index=False)

joblib.dump(bundle, OUT / "pronostico_24h_corregido.joblib")
print("Guardado en", OUT / "pronostico_24h_corregido.joblib")
print("Celdas:", len(clim), "| fallback:", round(fallback, 3), "kW | GBM residual con ocupación")
print("Features:", len(features))
print(f"Banda por hora: sigma {bundle['sigma_h'].min():.3f} a {bundle['sigma_h'].max():.3f} kW "
      f"(global {sigma_global:.3f})")
