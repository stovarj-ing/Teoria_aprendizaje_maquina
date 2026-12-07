"""Construye la serie corregida del medidor 200.

El P viejo es S * PF_viejo, con PF_viejo ~0.51. El analizador nuevo mide
PF ~0.99. Se corrige el P viejo con P_corr = S * PF_ref y se une con el
tramo nuevo, que ya trae energía activa correcta.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAM = ROOT.parents[2]
OLD = ROOT.parent / "data" / "processed" / "medidor200_1min.csv"
NEW_FILES = [TAM / "S1_ 2.txt", TAM / "Edificio S1 Red normal.txt"]
OUT = ROOT / "data" / "processed"
TAB = ROOT / "reports" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

PF_REF = 0.99
TZ = "America/Bogota"


def read_new(path):
    df = pd.read_csv(path, sep=";", decimal=",", encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    df["start"] = pd.to_datetime(df["Start(Hora est. Pacífico, Sudamérica)"],
                                 format="%Y-%m-%d %H:%M:%S,%f").dt.tz_localize(TZ)
    df["stop"] = pd.to_datetime(df["Stop(Hora est. Pacífico, Sudamérica)"],
                                format="%Y-%m-%d %H:%M:%S,%f").dt.tz_localize(TZ)
    df["dur_h"] = (df["stop"] - df["start"]).dt.total_seconds() / 3600
    df = df[df["dur_h"] > 0].copy()
    df["P_kw"] = df["ActiveEnergy_Total_avg"] / 1000 / df["dur_h"]
    df["S_kva"] = df["ApparentEnergy_Total_avg"] / 1000 / df["dur_h"]
    return df


def new_to_1min(new):
    rows = []
    for _, r in new.iterrows():
        p = float(r["P_kw"]); s = float(r["S_kva"])
        if not np.isfinite(p) or s <= 0:
            continue
        minutes = pd.date_range(r["start"].floor("min"), r["stop"].ceil("min"),
                                freq="min", inclusive="left")
        for m in minutes:
            if m < r["start"].floor("min") or m >= r["stop"].ceil("min"):
                continue
            pf = min(max(p / s, 0.0), 1.0)
            q = float(np.sqrt(max(s * s - p * p, 0.0)))
            rows.append({
                "ts": m,
                "P": p, "I": float(r["Irms_A_avg"]),
                "V": float(r["Vrms_AN_avg"]) * np.sqrt(3.0),
                "PF": pf, "Q": q, "S": s, "F": 60.0,
                "n": 1, "gap": False, "low_quality": False, "meter": 200,
            })
    out = pd.DataFrame(rows).set_index("ts").sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def main():
    old = pd.read_csv(OLD, index_col=0, parse_dates=True)
    old.index = pd.to_datetime(old.index, utc=True).tz_convert(TZ)
    old["P"] = old["S"] * PF_REF
    old["Q"] = np.sqrt(np.maximum(old["S"] ** 2 - old["P"] ** 2, 0.0))
    old["PF"] = np.where(old["S"] > 0, old["P"] / old["S"], np.nan)
    old["meter"] = 200

    new = pd.concat([read_new(p) for p in NEW_FILES], ignore_index=True)
    new = new.sort_values("start").drop_duplicates("start")
    new1 = new_to_1min(new)

    combined = pd.concat([old, new1])
    combined = combined.sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    full = pd.date_range(combined.index.min(), combined.index.max(), freq="min", tz=TZ)
    combined = combined.reindex(full)
    combined.index.name = "ts_utc"
    combined.to_csv(OUT / "medidor200_1min_corregido.csv", index_label="ts_utc")

    g = combined["P"]
    h = g.resample("1h").agg(P="mean", n="count")
    h.loc[h["n"] < 30, "P"] = np.nan
    h.to_csv(OUT / "potencia_horaria_corregida.csv", index_label="ts_utc")

    daily = pd.DataFrame({
        "energia_kwh": h["P"].resample("1D").sum(min_count=1),
        "horas_validas": h["P"].resample("1D").count(),
    })
    daily["valida"] = daily["horas_validas"] >= 20
    daily.to_csv(TAB / "01_diario_corregido.csv", index_label="fecha")

    # validación 21-11
    day = pd.Timestamp("2026-11-21", tz=TZ)
    old_day = old.loc[day:day + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)]
    new_day = new[(new.start.dt.date == day.date())]
    val = pd.DataFrame([{
        "fecha": day.date(),
        "old_kwh": old_day["P"].sum() / 60,
        "old_S_kvah": old_day["S"].sum() / 60,
        "old_PF": old_day["PF"].mean(),
        "new_kwh": new_day["ActiveEnergy_Total_avg"].sum() / 1000,
        "new_S_kvah": new_day["ApparentEnergy_Total_avg"].sum() / 1000,
        "new_PF": (new_day["ActiveEnergy_Total_avg"] / new_day["ApparentEnergy_Total_avg"]).mean(),
    }])
    val["ratio_kwh"] = val["new_kwh"] / val["old_kwh"]
    val["dif_%"] = (val["new_kwh"] - val["old_kwh"]) / val["new_kwh"] * 100
    val.to_csv(TAB / "01_correccion_validacion.csv", index=False)
    print(val.round(2).to_string(index=False))
    print("\n1-min corregido:", OUT / "medidor200_1min_corregido.csv")
    print("Horario corregido:", OUT / "potencia_horaria_corregida.csv")
    print("Diario corregido:", TAB / "01_diario_corregido.csv")
    print("\nHoras corregidas:", int(h["P"].notna().sum()), "| días válidos:", int(daily["valida"].sum()))


if __name__ == "__main__":
    main()
