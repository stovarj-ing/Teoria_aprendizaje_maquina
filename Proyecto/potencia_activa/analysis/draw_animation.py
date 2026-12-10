"""GIF explicativo del proceso de predicción de 24 h.

Seis cuadros sobre un caso real (origen 28-11 23:00, objetivo 29-11):

  1. la serie y el origen
  2. las ventanas que se toman en t0
  3. la climatología c(h, w)
  4. la corrección g(x) del GBM
  5. la suma y_hat = c + g con su banda
  6. el resultado contra el real
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forecast import forecast_day, summary_forecast  # noqa: E402

FIG = ROOT / "reports" / "figures"
TZ = "America/Bogota"

NAVY = "#1f3a5f"
BLUE = "#2563eb"
GREEN = "#2e8b57"
AMBER = "#f59e0b"
GRAY = "#94a3b8"
RED = "#dc2626"

h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria_corregida.csv", index_col=0)
h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
p = h["P"].sort_index()
bundle = joblib.load(ROOT / "models" / "pronostico_24h_corregido.joblib")

ORIGEN = pd.Timestamp("2026-11-28 23:00", tz=TZ)
OBJETIVO = pd.Timestamp("2026-11-29", tz=TZ)
hist = p.loc[:ORIGEN].dropna()
fc = forecast_day(hist, bundle)
resumen = summary_forecast(fc)
real = p.loc[OBJETIVO:OBJETIVO + pd.Timedelta(hours=23)].dropna()

ventana = p.loc[pd.Timestamp("2026-11-24", tz=TZ):ORIGEN]
horas = fc["target"].dt.hour.to_numpy()
p_clim = fc["P_clim"].to_numpy()
p_hat = fc["P_hat"].to_numpy()
resid = fc["resid_hat"].to_numpy()
lower = fc["lower"].to_numpy()
upper = fc["upper"].to_numpy()
real_h = real.reindex(fc["target"]).to_numpy()

TITULOS = [
    "1. La serie y el origen",
    "2. Ventanas de features en t0",
    "3. Climatología c(h, w)",
    "4. Corrección g(x) del GBM",
    "5. Pronóstico  ŷ = c + g",
    "6. Resultado del día",
]
SUBS = [
    "Hasta t0 = 28-11 23:00. Todo lo que está a la derecha es futuro.",
    "Lags, medias móviles y la misma hora del día anterior: todo medible en t0.",
    "Media de cada hora para laboral / fin de semana. 48 celdas.",
    "El GBM corrige el nivel: aprende el residuo de la climatología.",
    "Climatología + corrección, con la banda del 80 % por hora.",
    "Energía, pico y error contra lo medido.",
]

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(9.6, 6.8), gridspec_kw={"height_ratios": [1, 1.15]})
fig.patch.set_facecolor("white")
subtitulo = fig.text(0.5, 0.925, "", ha="center", fontsize=9.5, color="#444444")


def base_superior():
    ax1.plot(ventana.index, ventana.values, color=NAVY, lw=1.8)
    ax1.axvline(ORIGEN, color=RED, ls="--", lw=1.4)
    ax1.plot([ORIGEN], [ventana.values[-1]], "o", color=RED, ms=7, zorder=5)
    ax1.set_xlim(ventana.index.min(), ventana.index.max() + pd.Timedelta(hours=6))
    ax1.set_ylim(10.2, 14.8)
    ax1.set_ylabel("kW")
    ax1.grid(color="#e5e7eb", lw=0.8)
    ax1.set_axisbelow(True)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)


def base_inferior():
    ax2.set_xlim(-0.5, 23.5)
    ax2.set_ylim(9.5, 15.2)
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_xlabel("Hora del 29-11")
    ax2.set_ylabel("kW")
    ax2.grid(color="#e5e7eb", lw=0.8)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)


def dibujar(i):
    ax1.clear()
    ax2.clear()
    base_superior()
    base_inferior()
    if i == 0:
        ax2.text(0.5, 0.5,
                 "El día 29-11 se arma con 24 filas:\nuna por cada hora futura",
                 transform=ax2.transAxes, ha="center", va="center",
                 fontsize=12, color="#64748b")

    fig.suptitle(TITULOS[i], fontsize=14, fontweight="bold", color=NAVY, y=0.98)
    subtitulo.set_text(SUBS[i])

    # ---- panel superior
    ax1.annotate("t0", xy=(ORIGEN, ventana.values[-1]),
                 xytext=(-38, 18), textcoords="offset points",
                 color=RED, fontsize=11, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))

    if i >= 1:
        ayer = ORIGEN - pd.Timedelta(hours=23)
        ax1.axvspan(ayer, ORIGEN, color=BLUE, alpha=0.10)
        ax1.annotate("roll24 / std24\n(últimas 24 h)", xy=(ayer + pd.Timedelta(hours=12), 14.3),
                     ha="center", fontsize=8, color=BLUE)
        ax1.annotate("prev_day\n(misma hora de ayer)", xy=(ORIGEN - pd.Timedelta(hours=12), 10.35),
                     ha="center", fontsize=8, color=GREEN)

    # ---- panel inferior
    if i >= 2:
        ax2.plot(horas, p_clim, color=GRAY, lw=2.4, ls="--", label="climatología c(h,w)")
    if i >= 3:
        ax2.bar(horas, resid, bottom=p_clim, color=AMBER, alpha=0.75, width=0.6,
                label="corrección g(x)")
    if i >= 4:
        ax2.fill_between(horas, lower, upper, color=BLUE, alpha=0.12, label="banda 80 %")
        ax2.plot(horas, p_hat, color=BLUE, lw=2.6, label="pronóstico ŷ")
    if i >= 5:
        ax2.plot(horas, real_h, color=GREEN, lw=2.2, marker="o", ms=3, label="real")
        ax2.text(0.98, 0.96,
                 f"Energía {resumen['energia_kwh']:.1f} kWh · pico {resumen['pico_kw']:.2f} kW "
                 f"a las {pd.Timestamp(resumen['hora_pico']):%H:%M}\n"
                 f"Real {real.sum():.1f} kWh · error {resumen['energia_kwh'] - real.sum():+.2f} kWh "
                 f"({(resumen['energia_kwh'] - real.sum()) / real.sum() * 100:+.2f} %)",
                 transform=ax2.transAxes, ha="right", va="top", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.5", fc="#f8fafc", ec="#cbd5e1"))

    if i >= 2:
        ax2.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

    fig.tight_layout(rect=(0, 0, 1, 0.92))


anim = FuncAnimation(fig, dibujar, frames=range(6), interval=1600)
salida = FIG / "11_proceso_24h.gif"
anim.save(salida, writer=PillowWriter(fps=1), dpi=110)
plt.close(fig)
print("Guardado en", salida, f"({salida.stat().st_size / 1e6:.2f} MB)")
