"""Evaluación del modelo semanal: LOO, backtest rolling y prueba del feriado."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from weekly import (  # noqa: E402
    add_alarms,
    backtest,
    build_daily_table,
    fit_model,
    mu_table,
    predict_week,
)

TAB = ROOT / "reports" / "tables"


def loo_types(daily, tipo_col):
    v = daily[daily["completo"] & daily["energia_kwh"].notna()].copy()
    v["tipo_modelo"] = v[tipo_col]
    res = []
    for idx in v.index:
        tr = v.drop(idx)
        if len(tr) == 0:
            continue
        mu, fb, _, _ = mu_table(tr)
        base = float(mu.get(v.loc[idx, "tipo_modelo"], fb))
        res.append(float(v.loc[idx, "energia_kwh"]) - base)
    res = np.asarray(res)
    return {
        "tipo": tipo_col,
        "n": len(res),
        "MAE": float(np.mean(np.abs(res))),
        "std": float(np.std(res, ddof=1)),
        "q10": float(np.quantile(res, 0.1)),
        "q90": float(np.quantile(res, 0.9)),
    }


def weekly_totals(detail):
    rows = []
    for origin, g in detail.groupby("origen"):
        if len(g) != 7:
            continue
        rows.append({
            "origen": origin,
            "real_kwh": float(g["energia_kwh"].sum()),
            "pred_kwh": float(g["E_hat"].sum()),
            "error_kwh": float(g["E_hat"].sum() - g["energia_kwh"].sum()),
            "ape_%": float(abs(g["E_hat"].sum() - g["energia_kwh"].sum()) / g["energia_kwh"].sum() * 100),
        })
    return pd.DataFrame(rows)


def main():
    daily = build_daily_table()
    print("Días totales:", len(daily), "| válidos:", int(daily["valida"].sum()), "| completos:", int(daily["completo"].sum()))
    print("\nDías completos:")
    print(daily[daily["completo"]][["fecha", "tipo", "tipo_modelo", "energia_kwh", "pico_kw"]].to_string(index=False))

    print("\nLOO: 7 tipos vs 4 tipos")
    loo = pd.DataFrame([loo_types(daily, "tipo"), loo_types(daily, "tipo_modelo")])
    print(loo.round(3).to_string(index=False))
    loo.to_csv(TAB / "01_semanal_loo_tipos.csv", index=False)

    print("\nBacktest rolling")
    rows = []
    details = {}
    configs = [
        ("climatologia", False, False),
        ("climatologia+naive", False, True),
        ("climatologia+ridge", True, False),
        ("climatologia+ridge+naive", True, True),
    ]
    for name, use_res, use_naive in configs:
        fc, met, detail = backtest(daily, use_residual=use_res, use_naive=use_naive)
        rows.append({"modelo": name, **met})
        details[name] = detail
        slug = name.replace("+", "_")
        detail.to_csv(TAB / f"01_semanal_backtest_{slug}.csv", index=False)
        print(f"\n{name}:")
        print(pd.Series(met).round(3).to_string())
        if len(detail):
            print("  MAE por horizonte:")
            print(detail.groupby("k").apply(lambda g: np.mean(np.abs(g["E_hat"] - g["energia_kwh"]))).round(2).to_string())
            wt = weekly_totals(detail)
            if len(wt):
                print("  Totales semanales completos:")
                print(wt.round(2).to_string(index=False))
                wt.to_csv(TAB / f"01_semanal_totales_{slug}.csv", index=False)
    met = pd.DataFrame(rows)
    met.to_csv(TAB / "01_semanal_metricas.csv", index=False)
    print("\nResumen:")
    print(met.round(3).to_string(index=False))

    print("\nPrueba del feriado 16-11 (entrenando hasta 15-11)")
    train = daily[daily.index <= pd.Timestamp("2026-11-15", tz="America/Bogota")]
    b = fit_model(train)
    fc = add_alarms(predict_week(b, daily, "2026-11-15"), train, b)
    fc.to_csv(TAB / "01_semanal_pronostico.csv", index=False)
    print(fc.to_string(index=False))
    h = fc[fc["fecha"] == pd.Timestamp("2026-11-16").date()]
    real = float(daily.loc[daily["fecha"] == pd.Timestamp("2026-11-16").date(), "energia_kwh"].iloc[0])
    if len(h):
        print(f"\n16-11 real: {real:.2f} kWh | pronóstico: {h['E_hat'].iloc[0]:.2f} | error: {h['E_hat'].iloc[0]-real:+.2f} kWh")


if __name__ == "__main__":
    main()
