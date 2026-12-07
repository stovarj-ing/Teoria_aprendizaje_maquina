"""Diagrama de flujo del proyecto: modelo de 24 h y dashboard."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

NAVY = "#1f3a5f"
BLUE = "#e8f0f8"
GREEN = "#e9f5ee"
GREEN_E = "#2e8b57"
ORANGE = "#fdf1e6"
ORANGE_E = "#d9822b"
GRAY = "#f4f4f4"
GRAY_E = "#777777"
PURPLE = "#f0eaf7"
PURPLE_E = "#6a4c93"

fig, ax = plt.subplots(figsize=(13, 14))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def box(x, y, w, h, title, lines, fc, ec, tc=NAVY, fs=8.8):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        linewidth=1.6, edgecolor=ec, facecolor=fc,
        transform=ax.transAxes, zorder=2))
    ax.text(x, y + h / 2 - 0.020, title, ha="center", va="top",
            fontsize=11, fontweight="bold", color=tc,
            transform=ax.transAxes, zorder=3)
    ax.text(x, y + h / 2 - 0.047, "\n".join(lines), ha="center", va="top",
            fontsize=fs, family="DejaVu Sans Mono", color="#222222",
            transform=ax.transAxes, zorder=3, linespacing=1.4)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), transform=ax.transAxes,
        arrowstyle="-|>", mutation_scale=16, linewidth=1.6,
        color="#555555", shrinkA=0, shrinkB=0, zorder=1))


ax.text(0.5, 0.995, "Flujo del proyecto — predicción de potencia activa",
        ha="center", va="top", fontsize=17, fontweight="bold", color=NAVY)
ax.text(0.5, 0.968, "24 h: híbrido climatología + GBM  |  regla de feriado  |  dashboard",
        ha="center", va="top", fontsize=10.5, color="#444444")

# 1. Datos
box(0.5, 0.905, 0.84, 0.080, "1. Fuentes de datos",
    ["Medidor 200 (1 min): P, S, I, V, PF",
     "Analizador (5 min): energía activa/aparente, V/I por fase, PF"],
    BLUE, NAVY)

# 2. Corrección PF
box(0.5, 0.800, 0.78, 0.090, "2. Corrección PF y unión",
    ["P_viejo = S x 0.99      P_nuevo = E_activa / dt",
     "Serie corregida: 814 h válidas | 28 días | 25 completos"],
    ORANGE, ORANGE_E, tc=ORANGE_E)

# 3. Serie horaria
box(0.5, 0.695, 0.60, 0.080, "3. Serie horaria",
    ["P(t) = media horaria de cada hora",
     "feriado marcado con el calendario"],
    GREEN, GREEN_E, tc=GREEN_E)

# 4. Features
box(0.5, 0.570, 0.72, 0.130, "4. Features x(t0,h)",
    ["P_t0, lag1/24/168, roll3/6/24, std24",
     "prev_day = P(t0+h-24)",
     "prev_week = P(t0+h-168)",
     "hora, dow, weekend, h, Fourier"],
    GRAY, GRAY_E)

# 5. Modelo
box(0.5, 0.4025, 0.74, 0.165, "5. Modelo 24 h",
    ["Normal:  y_hat = c(h,w) + g(x)",
     "Feriado:  y_hat = c(h,1),  g = 0",
     "",
     "c(h,w) = media por hora y tipo de día",
     "g(x)   = GBM del residuo r = y - c",
     "150 árboles, depth 3, lr 0.03, L2 10"],
    PURPLE, PURPLE_E, tc=PURPLE_E)

# 6. Predicción
box(0.5, 0.260, 0.66, 0.080, "6. Predicción 24 h",
    ["y_hat = (y_hat(t0+1), ..., y_hat(t0+24))",
     "directo, sin recursión"],
    BLUE, NAVY)

# 7. Post-proceso
box(0.5, 0.150, 0.70, 0.100, "7. Post-proceso",
    ["Energía: E_hat = suma y_hat  [kWh]",
     "Pico: P_max = max y_hat, h* = argmax",
     "Banda: [y_hat - 1.28 s, y_hat + 1.28 s]"],
    GREEN, GREEN_E, tc=GREEN_E)

# 8. Dashboard
box(0.5, 0.0375, 0.78, 0.085, "8. Dashboard (Streamlit)",
    ["curva 24 h + climatología + banda + real",
     "energía, pico, hora del pico y validación rolling"],
    BLUE, NAVY)

# Flechas
arrow(0.5, 0.8650, 0.5, 0.8450)
arrow(0.5, 0.7550, 0.5, 0.7350)
arrow(0.5, 0.6550, 0.5, 0.6350)
arrow(0.5, 0.5050, 0.5, 0.4850)
arrow(0.5, 0.3200, 0.5, 0.3000)
arrow(0.5, 0.2200, 0.5, 0.2000)
arrow(0.5, 0.1000, 0.5, 0.0800)

fig.savefig(FIG / "05_flujo_proyecto.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(FIG / "05_flujo_proyecto.svg", bbox_inches="tight", facecolor="white")
print("Guardado en", FIG / "05_flujo_proyecto.png")
