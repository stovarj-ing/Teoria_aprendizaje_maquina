"""Prueba prospectiva del modelo de 24 h para una fecha objetivo.

Uso:
    python analysis/prospective_test.py --date 2026-12-08 --train-end 2026-12-07
    python analysis/prospective_test.py --date 2026-11-16 --train-end 2026-11-15  # dry run

Congela la historia en `--train-end`, pronostica las 24 h del día objetivo y,
si el dato real ya existe, compara energía, pico y error horario.
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from calendar_co import holiday_name, is_holiday  # noqa: E402
from forecast import forecast_day, forecast_holiday, summary_forecast  # noqa: E402

TAB = ROOT / "reports" / "tables"
HOURLY = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
BUNDLE = ROOT / "models" / "pronostico_24h_corregido.joblib"
TZ = "America/Bogota"


def _midnight(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(TZ)
    return ts.tz_convert(TZ).normalize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-12-08", help="fecha objetivo (YYYY-MM-DD)")
    ap.add_argument("--train-end", default=None, help="último día de entrenamiento (por defecto, el anterior)")
    ap.add_argument("--hourly", default=str(HOURLY), help="serie horaria (por defecto, la corregida)")
    args = ap.parse_args()

    target = pd.Timestamp(args.date).date()
    target_ts = _midnight(target)
    train_end = pd.Timestamp(args.train_end).date() if args.train_end else (target_ts - pd.Timedelta(days=1)).date()

    h = pd.read_csv(args.hourly, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    h = h.sort_index()
    bundle = joblib.load(BUNDLE)

    print(f"Fecha objetivo: {target} ({holiday_name(target) or 'día normal'})")
    print(f"Entrenamiento hasta: {train_end}")
    print(f"Último dato disponible: {h['P'].dropna().index.max():%Y-%m-%d %H:%M}")

    hist = h["P"].loc[: _midnight(train_end) + pd.Timedelta(hours=23)].dropna()
    if len(hist) < 24:
        print("\nERROR: no hay 24 horas de historia hasta la fecha de entrenamiento.")
        print("Actualizá la serie horaria y volvé a correr el script.")
        return 1

    if is_holiday(target):
        fc = forecast_holiday(target, bundle)
        origen = "perfil de feriado (climatología de fin de semana, residuo 0)"
    else:
        fc = forecast_day(hist, bundle)
        origen = f"historia hasta {hist.index.max():%Y-%m-%d %H:%M}"

    out = TAB / f"01_prospectivo_{target}.csv"
    fc.to_csv(out, index=False)
    print(f"\nPronóstico 24 h ({origen}):")
    print(fc.round({"P_hat": 3, "P_clim": 3, "resid_hat": 3}).to_string(index=False))

    s = summary_forecast(fc)
    print(f"\nEnergía 24 h: {s['energia_kwh']:.1f} kWh | "
          f"pico: {s['pico_kw']:.2f} kW | hora: {pd.Timestamp(s['hora_pico']):%H:%M}")
    print(f"Guardado en {out}")

    act = h["P"].loc[target_ts: target_ts + pd.Timedelta(hours=23)].dropna()
    if len(act) < 24:
        print("\nSin día real completo todavía: evaluación pendiente.")
        return 0

    pred = fc.set_index("target")["P_hat"].reindex(act.index)
    err = pred - act
    res = pd.DataFrame([{
        "fecha": target,
        "feriado": bool(is_holiday(target)),
        "real_kwh": float(act.sum()),
        "pred_kwh": float(pred.sum()),
        "error_kwh": float(pred.sum() - act.sum()),
        "ape_%": float(abs(pred.sum() - act.sum()) / act.sum() * 100),
        "pico_real": float(act.max()),
        "pico_pred": float(pred.max()),
        "mae_kw": float(np.mean(np.abs(err))),
        "sesgo_kw": float(np.mean(err)),
    }])
    res_out = TAB / f"01_prospectivo_{target}_evaluacion.csv"
    res.to_csv(res_out, index=False)
    print("\nEvaluación:")
    print(res.round(3).to_string(index=False))
    print(f"Guardado en {res_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
