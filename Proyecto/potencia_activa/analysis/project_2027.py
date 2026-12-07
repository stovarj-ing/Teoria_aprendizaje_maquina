"""Proyección de los feriados 2027 con el modelo semanal actual.

Es un escenario: usa el nivel de 2026 y el prior de feriado. No hay datos de
2027, así que no es una validación; sirve para planificación.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from weekly import build_daily_table, fit_model, project_holidays  # noqa: E402

TAB = ROOT / "reports" / "tables"


def main():
    daily = build_daily_table()
    bundle = fit_model(daily)
    proj = project_holidays(daily, 2027, bundle)
    proj.to_csv(TAB / "01_feriados_2027.csv", index=False)

    print("Proyección 2027 (escenario con el nivel de 2026; no es validación)")
    print(proj[["fecha", "dia", "festivo", "E_hat", "lower", "upper",
                "normal_comparable", "ahorro_vs_normal", "riesgo_alto"]].round(1).to_string(index=False))

    laborables = proj[proj["comparacion"] == "laboral"]
    print(f"\nFeriados 2027: {len(proj)}")
    print(f"  En día laboral: {len(laborables)}")
    print(f"  Ahorro medio vs día laboral: {laborables['ahorro_vs_normal'].mean():.1f} kWh/día")
    print(f"  Ahorro total vs días laborales: {laborables['ahorro_vs_normal'].sum():.0f} kWh")
    print(f"  Energía proyectada por feriado: {proj['E_hat'].mean():.1f} kWh/día")
    print(f"  Días con riesgo alto: {int(proj['riesgo_alto'].sum())}")
    print(f"\nGuardado en {TAB / '01_feriados_2027.csv'}")


if __name__ == "__main__":
    main()
