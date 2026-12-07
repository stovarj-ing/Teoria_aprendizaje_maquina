"""Modelo semanal sobre la serie corregida (PF del analizador)."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from weekly import (  # noqa: E402
    add_alarms,
    backtest,
    build_daily_table,
    fit_model,
    forecast_week,
    project_holidays,
)

TAB = ROOT / "reports" / "tables"
HOURLY = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"


def main():
    d = build_daily_table(hourly_path=HOURLY, save=False)
    d.to_csv(TAB / "01_diario_corregido.csv", index_label="fecha_hora")
    print("Días totales:", len(d), "| válidos:", int(d["valida"].sum()), "| completos:", int(d["completo"].sum()))
    print(d[d["completo"]][["fecha", "tipo_modelo", "energia_kwh"]].tail(12).to_string(index=False))

    fc, met, detail = backtest(d, use_residual=False, use_naive=False)
    print("\nBacktest semanal (climatología pura):")
    print(pd.Series(met).round(3).to_string())
    detail.to_csv(TAB / "01_semanal_backtest_corregido.csv", index=False)

    b = fit_model(d)
    proj = project_holidays(d, 2027, b)
    proj.to_csv(TAB / "01_feriados_2027_corregido.csv", index=False)
    print("\nProyección 2027 (corregida):")
    print(proj[["fecha", "dia", "festivo", "E_hat", "normal_comparable", "ahorro_vs_normal"]].round(1).to_string(index=False))
    lab = proj[proj["comparacion"] == "laboral"]
    print(f"\nFeriados 2027: {len(proj)} | en laboral: {len(lab)} | ahorro medio {lab['ahorro_vs_normal'].mean():.1f} kWh/día | total {lab['ahorro_vs_normal'].sum():.0f} kWh")

    # último pronóstico disponible
    origin = d[d["completo"]].index.max()
    last = forecast_week(d, origin, b, use_naive=False)
    print("\nÚltimo pronóstico (origen", origin.date(), "):")
    print(last[["fecha", "tipo_modelo", "E_hat", "lower", "upper", "alerta"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
