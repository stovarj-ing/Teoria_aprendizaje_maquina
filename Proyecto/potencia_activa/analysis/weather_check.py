"""Chequeo preliminar: ¿el clima agrega señal a la energía diaria del bloque S1?"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneOut, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "reports" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

LAT, LON = 5.0296, -75.4720  # Campus La Nubia, UNAL Manizales
START, END = "2026-10-06", "2026-11-21"

params = {
    "latitude": LAT,
    "longitude": LON,
    "start_date": START,
    "end_date": END,
    "hourly": ",".join([
        "temperature_2m", "relative_humidity_2m", "precipitation",
        "shortwave_radiation", "cloud_cover", "wind_speed_10m",
    ]),
    "timezone": "America/Bogota",
}
url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
print("Consultando Open-Meteo...")
with urllib.request.urlopen(url, timeout=60) as r:
    data = json.load(r)

w = pd.DataFrame(data["hourly"])
w["time"] = pd.to_datetime(w["time"]).dt.tz_localize("America/Bogota")
w = w.set_index("time")
print("Horas de clima:", len(w), "|", w.index.min(), "a", w.index.max())

daily_w = pd.DataFrame({
    "T_mean": w["temperature_2m"].resample("1D").mean(),
    "T_max": w["temperature_2m"].resample("1D").max(),
    "T_min": w["temperature_2m"].resample("1D").min(),
    "RH_mean": w["relative_humidity_2m"].resample("1D").mean(),
    "precip_sum": w["precipitation"].resample("1D").sum(),
    "rad_sum": w["shortwave_radiation"].resample("1D").sum(),
    "cloud_mean": w["cloud_cover"].resample("1D").mean(),
    "wind_mean": w["wind_speed_10m"].resample("1D").mean(),
})
daily_w["T_range"] = daily_w["T_max"] - daily_w["T_min"]
daily_w["CDH18"] = (w["temperature_2m"].clip(lower=18) - 18).resample("1D").sum()
daily_w["HDH18"] = (18 - w["temperature_2m"]).clip(lower=0).resample("1D").sum()

h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria.csv", index_col=0)
h.index = pd.to_datetime(h.index, utc=True).tz_convert("America/Bogota")
e = h["P"].resample("1D").agg(["sum", "count"])
e = e[e["count"] >= 20].rename(columns={"sum": "energia_kwh", "count": "horas"})
d = e.join(daily_w, how="inner")
d["dow"] = d.index.dayofweek
d.to_csv(TAB / "01_clima_diario.csv")
print("\nDías con energía y clima:", len(d))
print(d[["energia_kwh", "T_mean", "RH_mean", "precip_sum", "rad_sum", "CDH18", "HDH18"]].round(2).to_string())

cols = ["T_mean", "T_max", "T_min", "T_range", "RH_mean", "precip_sum",
        "rad_sum", "cloud_mean", "wind_mean", "CDH18", "HDH18"]

print("\nCorrelación cruda (Pearson) con energía diaria:")
for c in cols:
    r, p = stats.pearsonr(d["energia_kwh"], d[c])
    print(f"  {c:10s} r={r:+.3f}  p={p:.3f}")

X_dow = pd.get_dummies(d["dow"], prefix="dow", drop_first=True).astype(float)
def residualize(y, X):
    return y - LinearRegression().fit(X, y).predict(X)
r_energy = residualize(d["energia_kwh"], X_dow)
print("\nCorrelación parcial controlando día de semana:")
for c in cols:
    r_w = residualize(d[c], X_dow)
    r, p = stats.pearsonr(r_energy, r_w)
    print(f"  {c:10s} r={r:+.3f}  p={p:.3f}")

y = d["energia_kwh"].values
for name, X in [
    ("solo_dow", X_dow),
    ("dow+T_mean+RH_mean", pd.concat([X_dow, d[["T_mean", "RH_mean"]]], axis=1)),
    ("dow+CDH18+RH_mean", pd.concat([X_dow, d[["CDH18", "RH_mean"]]], axis=1)),
    ("dow+rad_sum+RH_mean", pd.concat([X_dow, d[["rad_sum", "RH_mean"]]], axis=1)),
]:
    X = X.astype(float)
    m = LinearRegression().fit(X, y)
    pred = m.predict(X)
    loo = cross_val_predict(LinearRegression(), X, y, cv=LeaveOneOut())
    n, k = X.shape[0], X.shape[1]
    r2 = m.score(X, y)
    adj = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    print(f"\n{name}: R2={r2:.3f}  R2adj={adj:.3f}  MAE_in={mean_absolute_error(y, pred):.2f}  MAE_LOO={mean_absolute_error(y, loo):.2f}")
    for col, coef in zip(X.columns, m.coef_):
        print(f"   {col:20s} {coef:+.3f}")
