"""Genera el diagrama de flujo del modelo híbrido 24 h."""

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

fig, ax = plt.subplots(figsize=(12, 15))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def box(x, y, w, h, title, lines, fc, ec, title_color=NAVY, fs=8.8):
    rect = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        linewidth=1.7, edgecolor=ec, facecolor=fc,
        transform=ax.transAxes, zorder=2,
    )
    ax.add_patch(rect)
    top = y + h / 2
    ax.text(x, top - 0.024, title, ha="center", va="top",
            fontsize=11.5, fontweight="bold", color=title_color,
            transform=ax.transAxes, zorder=3)
    ax.text(x, top - 0.060, "\n".join(lines), ha="center", va="top",
            fontsize=fs, family="DejaVu Sans Mono", color="#222222",
            transform=ax.transAxes, zorder=3, linespacing=1.40)


def arrow(x1, y1, x2, y2):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2), transform=ax.transAxes,
        arrowstyle="-|>", mutation_scale=18, linewidth=1.8,
        color="#555555", shrinkA=0, shrinkB=0, zorder=1,
    )
    ax.add_patch(arr)


ax.text(0.5, 0.990, "Flujo de predicción — modelo híbrido 24 h",
        ha="center", va="top", fontsize=17, fontweight="bold", color=NAVY)
ax.text(0.5, 0.966, "Climatología por hora/tipo de día  +  GBM del residuo",
        ha="center", va="top", fontsize=11.5, color="#444444")

# 1. Entrada
box(0.5, 0.875, 0.70, 0.115, "1. Entrada",
    ["Historia:  P_s  para  s <= t0",
     "Calendario:  hora, dow, weekend",
     "Horizonte:  h = 1..24"],
    BLUE, NAVY, fs=9.0)

# 2. Features
box(0.5, 0.730, 0.86, 0.155, "2. Construcción de features  x(t0,h)",
    ["[ P_t0, lag1, lag24, lag168, roll3, roll6, roll24, std24,",
     "  prev_day, prev_week, hora, dow, weekend, h, Fourier ]",
     "prev_day  = P(t0+h-24)      prev_week = P(t0+h-168)",
     "todo x(t0,h) es medible en t0  ->  no hay fuga"],
    GRAY, GRAY_E, fs=8.4)

# 3A. Climatología
box(0.27, 0.520, 0.42, 0.190, "3A. Climatología",
    ["c(h,w) = media de y",
     "hora h, tipo w",
     "w = 1 si fin de semana",
     "48 celdas = 24 x 2",
     "es una tabla, no una funcion"],
    GREEN, GREEN_E, title_color=GREEN_E, fs=8.5)

# 3B. GBM del residuo
box(0.73, 0.520, 0.42, 0.190, "3B. GBM del residuo",
    ["r = y - c(h,w)",
     "g(x) = nu * sum_m T_m(x)",
     "hoja: gamma = sum(r)/(n+lambda)",
     "depth=3, 150 arboles, lr=0.03",
     "aprende la correccion, no el perfil"],
    ORANGE, ORANGE_E, title_color=ORANGE_E, fs=8.2)

# 4. Suma
box(0.5, 0.350, 0.70, 0.115, "4. Suma híbrida",
    ["y_hat(t0+h) = c(h,w) + g(x(t0,h))",
     "error:  y - y_hat = r - g"],
    PURPLE, PURPLE_E, title_color=PURPLE_E, fs=9.8)

# 5. Vector 24 h
box(0.5, 0.215, 0.62, 0.100, "5. Vector de 24 h",
    ["y_hat = ( y_hat(t0+1), ..., y_hat(t0+24) )",
     "24 valores, sin recursion"],
    BLUE, NAVY, fs=9.0)

# 6. Post-proceso
box(0.5, 0.080, 0.82, 0.140, "6. Post-proceso",
    ["E_hat = sum_h y_hat(t0+h)                  [kWh]",
     "P_max = max_h y_hat,   h* = argmax_h y_hat",
     "intervalo: [ y_hat + q10,  y_hat + q90 ]",
     "z = (E_hat - E) / sigma        (despues del hecho)",
     "alerta + sugerencia para el chatbot"],
    GREEN, GREEN_E, title_color=GREEN_E, fs=8.2)

# Flechas
arrow(0.5, 0.8175, 0.5, 0.8075)
arrow(0.43, 0.6525, 0.27, 0.615)
arrow(0.57, 0.6525, 0.73, 0.615)
arrow(0.27, 0.425, 0.42, 0.4075)
arrow(0.73, 0.425, 0.58, 0.4075)
arrow(0.5, 0.2925, 0.5, 0.265)
arrow(0.5, 0.165, 0.5, 0.1505)

fig.savefig(FIG / "02_flujo_hibrido.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(FIG / "02_flujo_hibrido.svg", bbox_inches="tight", facecolor="white")
print("Guardado en", FIG / "02_flujo_hibrido.png")
