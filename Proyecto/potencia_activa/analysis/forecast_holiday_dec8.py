"""Predicción del feriado 8 de diciembre (2026 y 2027) sabiendo que es feriado."""

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forecast import forecast_holiday, summary_forecast  # noqa: E402
from weekly import build_daily_table, fit_model, project_holidays  # noqa: E402

TAB = ROOT / "reports" / "tables"
HOURLY = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"


def main():
    b24 = joblib.load(ROOT / "models" / "pronostico_24h_corregido.joblib")
    daily = build_daily_table(hourly_path=HOURLY, save=False)
    bw = fit_model(daily)

    profiles = []
    for date in ["2026-12-08", "2027-12-08"]:
        print("=" * 72)
        print("Feriado:", date)
        fc = forecast_holiday(date, b24)
        profiles.append(fc.assign(fecha=date))
        print(fc.round({"P_hat": 3, "P_clim": 3}).to_string(index=False))
        s = summary_forecast(fc)
        print(f"\nEnergía 24 h: {s['energia_kwh']:.1f} kWh | "
              f"pico: {s['pico_kw']:.2f} kW | hora: {s['hora_pico']}")
    pd.concat(profiles, ignore_index=True).to_csv(TAB / "01_feriado_8dic_24h.csv", index=False)

    print("\n" + "=" * 72)
    print("Proyección semanal del feriado 8-12")
    for year in [2026, 2027]:
        p = project_holidays(daily, year, bw)
        row = p[p["fecha"] == pd.Timestamp(f"{year}-12-08").date()]
        if len(row):
            r = row.iloc[0]
            print(f"\n{year}-12-08 ({r['dia']}):")
            print(f"  energía: {r['E_hat']:.1f} kWh  [{r['lower']:.1f}, {r['upper']:.1f}]")
            print(f"  día comparable ({r['comparacion']}): {r['normal_comparable']:.1f} kWh")
            print(f"  ahorro vs normal: {r['ahorro_vs_normal']:.1f} kWh")
            print(f"  umbral: {r['umbral']:.1f} kWh | p_excede: {r['p_excede']:.3f} | riesgo alto: {r['riesgo_alto']}")

    out = TAB / "01_feriado_8dic.csv"
    p26 = project_holidays(daily, 2026, bw)
    p27 = project_holidays(daily, 2027, bw)
    pd.concat([p26, p27]).to_csv(out, index=False)
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
