"""Prueba prospectiva del modelo semanal para una fecha (por defecto 2026-12-08).

Uso:
    python analysis/prospective_test.py --date 2026-12-08 --train-end 2026-12-07
    python analysis/prospective_test.py --date 2026-11-16 --train-end 2026-11-15  # dry run
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from weekly import _ts, build_daily_table, fit_model, forecast_week  # noqa: E402

TAB = ROOT / "reports" / "tables"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-12-08", help="fecha objetivo (YYYY-MM-DD)")
    ap.add_argument("--train-end", default=None, help="último día de entrenamiento (por defecto, día anterior)")
    ap.add_argument("--absolute", type=float, default=None, help="umbral absoluto de energía diaria (kWh)")
    ap.add_argument("--hourly", default=str(ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"),
                    help="serie horaria (por defecto, la corregida)")
    args = ap.parse_args()

    target = pd.Timestamp(args.date).date()
    train_end = args.train_end or (pd.Timestamp(target) - pd.Timedelta(days=1)).date().isoformat()
    daily = build_daily_table(hourly_path=Path(args.hourly))
    max_date = daily.index.max().date()

    print(f"Fecha objetivo: {target}")
    print(f"Entrenamiento hasta: {train_end}")
    print(f"Último dato disponible: {max_date}")

    if _ts(train_end) > daily.index.max():
        print("\nERROR: no hay datos hasta la fecha de entrenamiento.")
        print("Actualizá la serie horaria y volvé a correr el script.")
        return 1

    train = daily[daily.index <= _ts(train_end)]
    bundle = fit_model(train, train_end=train_end)
    origin = _ts(target) - pd.Timedelta(days=1)
    fc = forecast_week(daily, origin, bundle, absolute=args.absolute, use_naive=False)
    row = fc[fc["fecha"] == target]

    out = TAB / f"01_prospectivo_{target}.csv"
    fc.to_csv(out, index=False)
    print(f"\nPronóstico de 7 días (origen {origin.date()}):")
    print(fc.to_string(index=False))
    print(f"\nGuardado en {out}")

    actual_row = daily[daily["fecha"] == target]
    if len(actual_row) and bool(actual_row["completo"].iloc[0]):
        actual = float(actual_row["energia_kwh"].iloc[0])
        e = float(row["E_hat"].iloc[0]) - actual
        covered = bool(row["lower"].iloc[0] <= actual <= row["upper"].iloc[0])
        res = pd.DataFrame([{
            "fecha": target,
            "tipo_modelo": row["tipo_modelo"].iloc[0],
            "real_kwh": actual,
            "pred_kwh": float(row["E_hat"].iloc[0]),
            "error_kwh": e,
            "ape_%": abs(e) / actual * 100 if actual else None,
            "lower": float(row["lower"].iloc[0]),
            "upper": float(row["upper"].iloc[0]),
            "cubre_80": covered,
            "umbral": float(row["umbral"].iloc[0]),
            "p_excede": float(row["p_excede"].iloc[0]),
            "alerta": row["alerta"].iloc[0],
            "sugerencia": row["sugerencia"].iloc[0],
        }])
        res_out = TAB / f"01_prospectivo_{target}_evaluacion.csv"
        res.to_csv(res_out, index=False)
        print("\nEvaluación:")
        print(res.round(3).to_string(index=False))
        print(f"Guardado en {res_out}")
    else:
        print("\nSin dato real todavía: evaluación pendiente.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
