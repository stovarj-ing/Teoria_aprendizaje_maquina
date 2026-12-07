"""Diagrama de flujo del proyecto: 24 h + capa semanal/chatbot."""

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

fig, ax = plt.subplots(figsize=(16, 15))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def box(x, y, w, h, title, lines, fc, ec, tc=NAVY, fs=8.6):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        linewidth=1.6, edgecolor=ec, facecolor=fc,
        transform=ax.transAxes, zorder=2))
    ax.text(x, y + h / 2 - 0.020, title, ha="center", va="top",
            fontsize=10.5, fontweight="bold", color=tc,
            transform=ax.transAxes, zorder=3)
    ax.text(x, y + h / 2 - 0.045, "\n".join(lines), ha="center", va="top",
            fontsize=fs, family="DejaVu Sans Mono", color="#222222",
            transform=ax.transAxes, zorder=3, linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), transform=ax.transAxes,
        arrowstyle="-|>", mutation_scale=16, linewidth=1.6,
        color="#555555", shrinkA=0, shrinkB=0, zorder=1))


ax.text(0.5, 0.995, "Flujo del proyecto — predicción de potencia activa",
        ha="center", va="top", fontsize=17, fontweight="bold", color=NAVY)
ax.text(0.5, 0.970, "24 h: híbrido climatología + GBM  |  Semana: climatología + prior de feriado  |  Chatbot",
        ha="center", va="top", fontsize=10.5, color="#444444")

# 1. Datos
box(0.5, 0.905, 0.88, 0.085, "1. Fuentes de datos",
    ["Medidor 200 (1 min): P, S, I, V, PF",
     "Analizador (5 min): energía activa/aparente, V/I por fase, PF"],
    BLUE, NAVY, fs=8.8)

# 2. Corrección PF
box(0.5, 0.805, 0.80, 0.090, "2. Corrección PF y unión",
    ["P_viejo = S x 0.99      P_nuevo = E_activa / dt",
     "Serie corregida: 814 h válidas | 28 días | 25 completos"],
    ORANGE, ORANGE_E, tc=ORANGE_E, fs=8.6)

# 3. Series
box(0.27, 0.695, 0.40, 0.090, "3. Serie horaria",
    ["P(t) = media horaria",
     "E(d) = suma diaria"],
    GREEN, GREEN_E, tc=GREEN_E, fs=8.4)

box(0.76, 0.695, 0.38, 0.090, "3b. Serie diaria",
    ["E(d) = suma de P horaria",
     "feriado en calendario"],
    GREEN, GREEN_E, tc=GREEN_E, fs=8.4)

# 4. Features
box(0.27, 0.575, 0.44, 0.130, "4. Features x(t0,h)",
    ["P_t0, lag1/24/168, roll3/6/24, std24",
     "prev_day = P(t0+h-24)",
     "prev_week = P(t0+h-168)",
     "hora, dow, weekend, h, Fourier"],
    GRAY, GRAY_E, fs=8.2)

# 4b. Modelo semanal
box(0.76, 0.565, 0.42, 0.150, "4b. Modelo semanal",
    ["E_hat(d) = mu_tipo(d)",
     "tipo = laboral / sab / dom / feriado",
     "mu_feriado = mu_fin_de_semana",
     "sin GBM: 25 días, carga plana"],
    PURPLE, PURPLE_E, tc=PURPLE_E, fs=8.2)

# 5. Modelo 24 h
box(0.27, 0.420, 0.46, 0.165, "5. Modelo 24 h",
    ["Normal:  y_hat = c(h,w) + g(x)",
     "Feriado:  y_hat = c(h,1),  g = 0",
     "",
     "c(h,w) = media por hora y tipo de día",
     "g(x)   = GBM del residuo r = y - c",
     "150 árboles, depth 3, lr 0.03, L2 10"],
    PURPLE, PURPLE_E, tc=PURPLE_E, fs=8.2)

# 5b. Pronóstico semanal
box(0.76, 0.420, 0.42, 0.105, "5b. Pronóstico semanal",
    ["7 energías diarias (kWh/día)",
     "intervalo del 80 %",
     "proyección 2027 de feriados"],
    BLUE, NAVY, fs=8.6)

# 6. Predicción 24 h
box(0.27, 0.280, 0.44, 0.090, "6. Predicción 24 h",
    ["y_hat = (y_hat(t0+1), ..., y_hat(t0+24))",
     "directo, sin recursión"],
    BLUE, NAVY, fs=8.8)

# 7. Post-proceso
box(0.27, 0.165, 0.46, 0.110, "7. Post-proceso",
    ["Energía: E_hat = suma y_hat  [kWh]",
     "Pico: P_max = max y_hat, h* = argmax",
     "Intervalo: [y_hat + q10, y_hat + q90]",
     "Anomalía: z = (E_hat - E) / sigma"],
    GREEN, GREEN_E, tc=GREEN_E, fs=8.2)

# 8. Chatbot
box(0.5, 0.055, 0.86, 0.100, "8. Chatbot: alarmas, sugerencias y planificación",
    ["24 h para la curva del día 1; semanal para la semana y 2027",
     "alerta si p_excede > 0.5/0.8 o si el límite superior supera el umbral",
     "sugerencias: mantenimiento, equipos encendidos, calidad de energía"],
    GREEN, GREEN_E, tc=GREEN_E, fs=8.2)

# Flechas
arrow(0.5, 0.8625, 0.5, 0.850)
arrow(0.27, 0.760, 0.27, 0.740)
arrow(0.76, 0.760, 0.76, 0.740)
arrow(0.27, 0.650, 0.27, 0.640)
arrow(0.27, 0.510, 0.27, 0.5025)
arrow(0.27, 0.3375, 0.27, 0.325)
arrow(0.27, 0.235, 0.27, 0.220)
arrow(0.27, 0.110, 0.34, 0.105)
arrow(0.76, 0.650, 0.76, 0.640)
arrow(0.76, 0.490, 0.76, 0.4725)
arrow(0.76, 0.3675, 0.66, 0.105)

fig.savefig(FIG / "05_flujo_proyecto.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(FIG / "05_flujo_proyecto.svg", bbox_inches="tight", facecolor="white")
print("Guardado en", FIG / "05_flujo_proyecto.png")
