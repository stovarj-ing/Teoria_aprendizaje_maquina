"""Perfil horario de 24 h del feriado 8 de diciembre (2026 y 2027).

Aplica la regla del modelo: si el día es feriado, se usa la celda de fin de
semana de la climatología y el residuo del GBM se anula.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forecast import forecast_holiday, summary_forecast  # noqa: E402

TAB = ROOT / "reports" / "tables"
BUNDLE = ROOT / "models" / "pronostico_24h_corregido.joblib"


def main():
    bundle = joblib.load(BUNDLE)

    profiles = []
    for date in ["2026-12-08", "2027-12-08"]:
        print("=" * 72)
        print("Feriado:", date)
        fc = forecast_holiday(date, bundle)
        profiles.append(fc.assign(fecha=date))
        print(fc.round({"P_hat": 3, "P_clim": 3}).to_string(index=False))
        s = summary_forecast(fc)
        print(f"\nEnergía 24 h: {s['energia_kwh']:.1f} kWh | "
              f"pico: {s['pico_kw']:.2f} kW | hora: {s['hora_pico']}")

    out = TAB / "01_feriado_8dic_24h.csv"
    pd.concat(profiles, ignore_index=True).to_csv(out, index=False)
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
