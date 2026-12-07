"""Backtest rolling diario del modelo 24 h corregido.

Para cada día objetivo D con 24 h válidas, se pronostica desde D-1 23:00
y se compara con el real. Incluye feriados (el modelo los detecta).
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forecast import forecast_day, summary_forecast  # noqa: E402

TAB = ROOT / "reports" / "tables"
h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria_corregida.csv", index_col=0)
h.index = pd.to_datetime(h.index, utc=True).tz_convert("America/Bogota")
b = joblib.load(ROOT / "models" / "pronostico_24h_corregido.joblib")
P = h["P"]

rows = []
for day in sorted(set(P.dropna().index.date)):
    d0 = pd.Timestamp(day, tz="America/Bogota")
    prev = d0 - pd.Timedelta(hours=1)
    hist = P.loc[:prev].dropna()
    if len(hist) == 0 or hist.index[-1] != prev:
        continue
    actual = P.loc[d0:d0 + pd.Timedelta(hours=23)]
    if actual.notna().sum() < 24:
        continue
    fc = forecast_day(hist, b)
    pred = fc.set_index("target")["P_hat"]
    pred = pred.reindex(actual.index)
    rows.append({
        "fecha": day,
        "n": int(actual.notna().sum()),
        "pred_kwh": float(pred.sum()),
        "real_kwh": float(actual.sum()),
        "err_kwh": float(pred.sum() - actual.sum()),
        "ape_%": float(abs(pred.sum() - actual.sum()) / actual.sum() * 100),
        "mae_kw": float(mean_absolute_error(actual, pred)),
        "pico_pred": float(pred.max()),
        "pico_real": float(actual.max()),
        "feriado": bool(fc["feriado"].any()),
    })

res = pd.DataFrame(rows)
res.to_csv(TAB / "01_backtest_diario_24h.csv", index=False)
print(res.round(2).to_string(index=False))
print("\nResumen:")
print("  días:", len(res))
print("  error diario mediano: %.2f kWh (%.2f %%)" % (res.err_kwh.abs().median(), res["ape_%"].median()))
print("  error diario medio:   %.2f kWh (%.2f %%)" % (res.err_kwh.abs().mean(), res["ape_%"].mean()))
print("  MAE horario medio:    %.4f kW" % res.mae_kw.mean())
print("  error de pico medio:  %.3f kW" % (res.pico_pred - res.pico_real).abs().mean())
print("\nFeriados:")
print(res[res.feriado].round(2).to_string(index=False))
print("\nPeores días por |error|:")
print(res.reindex(res.err_kwh.abs().sort_values(ascending=False).index).head(5).round(2).to_string(index=False))
