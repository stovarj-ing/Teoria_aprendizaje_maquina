"""Ocupación vs clima: qué variable explica el consumo del bloque.

Une las dos fuentes exógenas en una sola tabla (clima de Open-Meteo y
ocupación programada de las salas) y relaciona el horario de oficina con la
curva de consumo.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from occupancy import FEATURES as OCUP, load_schedule  # noqa: E402

TZ = "America/Bogota"
HOURLY = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"


def corr(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 10:
        return np.nan, np.nan
    r, p = stats.pearsonr(d.iloc[:, 0], d.iloc[:, 1])
    return float(r), float(p)


def main():
    h = pd.read_csv(HOURLY, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    p = h["P"].sort_index()
    sched = load_schedule()
    df = pd.concat([p.rename("P"), sched[OCUP]], axis=1).dropna()

    print(f"Horas alineadas: {len(df)} | rango {df.index.min():%d-%m %H:%M} a {df.index.max():%d-%m %H:%M}")

    filas = []
    for f in OCUP:
        r, pv = corr(df["P"], df[f])
        d = df[["P", f]].dropna()
        rho = float(stats.spearmanr(d["P"], d[f])[0])
        por_hora = df.groupby(df.index.hour).apply(
            lambda g: g["P"].corr(g[f]), include_groups=False)
        filas.append({"variable": f, "fuente": "ocupacion", "r": r, "rho": rho,
                      "p": pv, "r_dentro_hora": float(por_hora.mean())})

    clima = pd.read_csv(TAB / "01_clima_correlaciones_horarias.csv").head(6)
    for _, row in clima.iterrows():
        filas.append({"variable": row["variable"], "fuente": "clima",
                      "r": row["r"], "rho": row["rho"], "p": row["p"],
                      "r_dentro_hora": row.get("r_dentro_hora", np.nan)})

    tabla = pd.DataFrame(filas).sort_values("r", ascending=False)
    tabla.round(4).to_csv(TAB / "01_exogenas_comparacion.csv", index=False)

    print("\n=== Clima vs ocupación ===")
    print(tabla[["variable", "fuente", "r", "rho", "r_dentro_hora"]].round(3).to_string(index=False))

    # ---------------------------------------------------------- horario de oficina
    oficina = df["oficinas_activas"] > 0.05
    dentro = df.loc[oficina, "P"]
    fuera = df.loc[~oficina, "P"]
    print(f"\nOficinas activas (>0,05): {int(oficina.sum())} h | "
          f"P media {dentro.mean():.2f} kW vs {fuera.mean():.2f} kW fuera "
          f"({dentro.mean() - fuera.mean():+.2f} kW, {dentro.mean() / fuera.mean() * 100 - 100:+.1f} %)")

    laboral = df[(df.index.dayofweek < 5)]
    perfil_p = laboral.groupby(laboral.index.hour)["P"].mean()
    perfil_oc = laboral.groupby(laboral.index.hour)["ocupacion_total_s1"].mean()
    perfil_of = laboral.groupby(laboral.index.hour)["oficinas_activas"].mean()
    horas_oficina = perfil_of[perfil_of > 0.05].index.tolist()
    print(f"Horario de oficina (media): {min(horas_oficina)}:00 a {max(horas_oficina)}:00")

    # ---------------------------------------------------------- figura
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.scatter(df["ocupacion_total_s1"], df["P"], s=10, alpha=0.35,
               color="#2e8b57", edgecolor="none")
    b, a = np.polyfit(df["ocupacion_total_s1"], df["P"], 1)
    xs = np.linspace(df["ocupacion_total_s1"].min(), df["ocupacion_total_s1"].max(), 50)
    ax.plot(xs, a + b * xs, color="#0f172a", lw=1.6)
    r, _ = corr(df["P"], df["ocupacion_total_s1"])
    ax.set_title(f"Ocupación vs potencia — r = {r:.3f}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Ocupación programada (salas + oficinas)")
    ax.set_ylabel("Potencia (kW)")
    ax.grid(color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    horas = perfil_p.index.to_numpy()
    ax.bar(horas, perfil_oc.values, color="#cbd5e1", width=0.75,
           label="Ocupación (eje derecho)", alpha=0.9)
    ax.set_ylabel("Ocupación programada")
    ax.set_xlabel("Hora")
    ax2 = ax.twinx()
    ax2.plot(horas, perfil_p.values, color="#2563eb", lw=2.4, marker="o", ms=4,
             label="Potencia media")
    ax2.set_ylabel("Potencia media (kW)")
    ax.axvspan(min(horas_oficina) - 0.5, max(horas_oficina) + 0.5, color="#f59e0b", alpha=0.08)
    ax.set_title(f"Curva laboral y horario de oficina ({min(horas_oficina)}:00–{max(horas_oficina)}:00)",
                 fontsize=11, fontweight="bold")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top",):
        ax.spines[s].set_visible(False)
        ax2.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG / "08_ocupacion.png", dpi=200, facecolor="white")
    fig.savefig(FIG / "08_ocupacion.svg", facecolor="white")
    print("\nFigura guardada en", FIG / "08_ocupacion.png")


if __name__ == "__main__":
    main()
