"""Materializa la matriz 24x27 de un dia y el flujo posterior.

Caso: t0 = 26-11 23:00 -> objetivo 27-11 (viernes, laboral).
Salidas:
  reports/tables/12_matriz_24x27.csv      matriz completa (24 filas x 27 cols)
  reports/tables/12_flujo_prediccion.csv  c, g, y_hat y banda por hora
  reports/figures/12_matriz_y_flujo.png   esquema de la matriz + flujo
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import forecast as F  # noqa: E402

TZ = "America/Bogota"
NAVY = "#1f3a5f"
BLUE = "#2563eb"
GREEN = "#2e8b57"
AMBER = "#f59e0b"
GRAY = "#94a3b8"
LIGHT = "#f1f5f9"

ORIGEN = pd.Timestamp("2026-11-26 23:00", tz=TZ)

h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria_simulada.csv", index_col=0)
h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
p = h["P"].sort_index()
hist = p.loc[:ORIGEN].dropna()

bundle = joblib.load(ROOT / "models" / "pronostico_24h_corregido.joblib")


class Spy:
    """Envuelve el GBM para capturar la matriz X que recibe."""

    def __init__(self, m):
        self.m = m
        self.X = None

    def predict(self, X):
        self.X = X.copy()
        return self.m.predict(X)


spy = Spy(bundle["gbm_res"])
b = dict(bundle)
b["gbm_res"] = spy
fc = F.forecast_day(hist, b)

X = spy.X
assert X.shape == (24, 27), X.shape

# --- tabla 1: matriz completa
tabla = X.copy()
tabla.insert(0, "target", fc["target"].dt.strftime("%d-%m %H:%M").values)
out_dir = ROOT / "reports" / "tables"
out_dir.mkdir(parents=True, exist_ok=True)
tabla.to_csv(out_dir / "12_matriz_24x27.csv", index=False)

# --- tabla 2: flujo posterior
flujo = pd.DataFrame({
    "hora": fc["target"].dt.strftime("%H:%M"),
    "k": X["horizon"].astype(int),
    "tipo": np.where(X["target_weekend"].astype(int) == 1, "finde/feriado", "laboral"),
    "c(h,w)": fc["P_clim"].round(3),
    "g(x)": fc["resid_hat"].round(3),
    "y_hat": fc["P_hat"].round(3),
    "sigma": fc["sigma"].round(3),
    "lower": fc["lower"].round(3),
    "upper": fc["upper"].round(3),
})
flujo.to_csv(out_dir / "12_flujo_prediccion.csv", index=False)

resumen = F.summary_forecast(fc)
real = p.loc[fc["target"].iloc[0]:fc["target"].iloc[-1]].reindex(fc["target"])

print("=== ORIGEN ===")
print("t0:", ORIGEN, " P_origin:", round(float(hist.iloc[-1]), 3))
print("\n=== MATRIZ 24x27 (features x horas) ===")
print(X.round(3).to_string())
print("\n=== FLUJO ===")
print(flujo.to_string(index=False))
print("\n=== RESUMEN ===", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in resumen.items()})
print("real total:", round(float(real.sum()), 3), " error kWh:", round(resumen["energia_kwh"] - float(real.sum()), 3))

# =====================================================================
# FIGURA
# =====================================================================
GRUPOS = [
    ("Horizonte", ["horizon"]),
    ("Nivel en t0 *", ["P_origin", "lag1", "roll3", "roll6", "roll24", "std24"]),
    ("Memoria diaria *", ["lag24", "lag168"]),
    ("Persistencia\ndel objetivo", ["prev_day", "prev_week"]),
    ("Calendario\ndel objetivo", ["target_hour", "target_dow", "target_weekend"]),
    ("Calendario\ndel origen *", ["origin_hour", "origin_dow"]),
    ("Ciclicas\ndel objetivo", ["hour_sin1", "hour_cos1", "hour_sin2", "hour_cos2",
                                "hour_sin3", "hour_cos3", "dow_sin", "dow_cos"]),
    ("Ocupacion\nprogramada", ["ocupacion_total_s1", "salas_s1_programadas", "oficinas_activas"]),
]
COLORES = ["#1f3a5f", "#2563eb", "#0ea5e9", "#f59e0b", "#2e8b57",
           "#64748b", "#7c3aed", "#dc2626"]

fig = plt.figure(figsize=(15.6, 9.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[1.0, 1.0],
                      left=0.075, right=0.985, top=0.855, bottom=0.105,
                      wspace=0.20, hspace=0.30)

# ---------- (A) la matriz
axA = fig.add_subplot(gs[:, 0])
feats = X.columns.tolist()
M = X.to_numpy(dtype=float)
Z = (M - M.mean(axis=0, keepdims=True)) / np.where(M.std(axis=0, keepdims=True) == 0, 1,
                                                   M.std(axis=0, keepdims=True))
im = axA.imshow(Z.T, aspect="auto", cmap="RdBu_r", vmin=-2.2, vmax=2.2,
                interpolation="nearest", extent=(-0.5, 23.5, len(feats) - 0.5, -0.5))
axA.set_xticks(range(0, 24, 2))
axA.set_xticklabels([f"{k:02d}:00" for k in range(0, 24, 2)], fontsize=8)
axA.set_yticks(range(len(feats)))
axA.set_yticklabels(feats, fontsize=7.4)
axA.yaxis.tick_right()
axA.tick_params(axis="y", length=0, pad=4, labelsize=7.4)
axA.set_xlabel("hora objetivo del 27-11", fontsize=9.5)
axA.set_title("A. La matriz X: 24 filas (horas) x 27 columnas (features)", fontsize=11.5,
              fontweight="bold", color=NAVY, loc="left", pad=10)
axA.tick_params(length=0)
for s in axA.spines.values():
    s.set_edgecolor("#cbd5e1")

# llaves por grupo a la izquierda
pos = -1
for (nombre, cols), col in zip(GRUPOS, COLORES):
    n = len(cols)
    y0, y1 = pos + 0.5, pos + n + 0.5
    axA.add_patch(Rectangle((-0.95, y0), 0.30, n, transform=axA.transData,
                            clip_on=False, facecolor=col, edgecolor="none", alpha=0.9))
    axA.text(-1.12, (y0 + y1) / 2, nombre, transform=axA.transData, ha="right",
             va="center", fontsize=7.2, color=col, fontweight="bold", clip_on=False,
             linespacing=1.25)
    if n > 1:
        axA.axhline(y1 - 0.5, color="white", lw=1.2)
    pos += n
axA.set_xlim(-0.5, 23.5)
axA.set_ylim(len(feats) - 0.5, -0.5)
cb = fig.colorbar(im, ax=axA, orientation="horizontal", fraction=0.035, pad=0.14,
                  aspect=45)
cb.set_label("valor normalizado por columna", fontsize=8)
cb.ax.tick_params(labelsize=7)
fig.text(0.075, 0.025,
         "* constante en las 24 horas: identifica el origen, no la hora objetivo.",
         fontsize=8.4, color="#475569", ha="left")

# ---------- (B) flujo
axB = fig.add_subplot(gs[0, 1])
axB.set_xlim(0, 10)
axB.set_ylim(0, 6.2)
axB.axis("off")
axB.set_title("B. Que se hace con la matriz", fontsize=11.5, fontweight="bold",
              color=NAVY, loc="left")


def caja(x, y, w, hh, texto, fc_, ec, fs=8.6, bold=False, tc="#0f172a"):
    axB.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=0.10,rounding_size=0.18",
                                 facecolor=fc_, edgecolor=ec, lw=1.4))
    axB.text(x + w / 2, y + hh / 2, texto, ha="center", va="center", fontsize=fs,
             color=tc, fontweight="bold" if bold else "normal", linespacing=1.35)


def flecha(x0, y0, x1, y1, color="#334155", style="-|>", rad=0.0):
    axB.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                  mutation_scale=13, lw=1.5, color=color,
                                  connectionstyle=f"arc3,rad={rad}"))


caja(0.15, 2.45, 2.05, 1.30, "X\n24 x 27", LIGHT, "#94a3b8", fs=9.5, bold=True)

caja(3.35, 3.85, 2.55, 1.35, "lookup c(h, w)\ntabla 48 celdas", "#eff6ff", BLUE)
caja(3.35, 0.95, 2.55, 1.35, "GBM  g(x)\n27 features", "#fffbeb", AMBER)

flecha(2.22, 3.30, 3.30, 4.30, BLUE, rad=0.12)
flecha(2.22, 2.85, 3.30, 1.85, AMBER, rad=-0.12)

caja(6.55, 2.30, 1.70, 1.55, "y = c + g\n24 valores\nde potencia", "#f0fdf4", GREEN,
     fs=8.8, bold=True)
flecha(5.92, 4.45, 6.50, 3.52, BLUE, rad=-0.15)
flecha(5.92, 1.70, 6.50, 2.62, AMBER, rad=0.15)

caja(8.45, 2.95, 1.45, 1.05, "banda\n z = 1.2816", "#fef2f2", "#dc2626", fs=8.2)
caja(8.45, 1.30, 1.45, 1.05, "resumen\nenergia\npico", "#f8fafc", "#475569", fs=8.0)
flecha(8.27, 3.40, 8.43, 3.48, "#dc2626")
flecha(8.27, 2.70, 8.43, 1.95, "#475569")

axB.text(3.35, 5.55, "Si el dia es feriado, g se fuerza a 0 y queda solo c(h, finde).",
         fontsize=8.0, color="#b91c1c")

# ---------- (C) el dia resultante
axC = fig.add_subplot(gs[1, 1])
horas = np.arange(24)
axC.fill_between(horas, fc["lower"], fc["upper"], color=BLUE, alpha=0.13,
                 label="banda 80 %")
axC.plot(horas, fc["P_clim"], ls="--", lw=2.0, color=GRAY, label="climatologia c")
axC.bar(horas, fc["resid_hat"], bottom=fc["P_clim"], width=0.62, color=AMBER,
        alpha=0.8, label="correccion g")
axC.plot(horas, fc["P_hat"], lw=2.6, color=BLUE, marker="o", ms=3, label="y_hat = c + g")
axC.plot(horas, real.to_numpy(), lw=1.8, color=GREEN, marker="o", ms=2.6, label="real 27-11")
axC.set_xlim(-0.6, 23.6)
axC.set_xticks(range(0, 24, 2))
axC.set_xlabel("hora del 27-11 (viernes)", fontsize=9)
axC.set_ylabel("kW", fontsize=9)
axC.grid(color="#e5e7eb", lw=0.8)
axC.set_axisbelow(True)
for s in ("top", "right"):
    axC.spines[s].set_visible(False)
axC.legend(frameon=False, fontsize=7.4, ncol=3, loc="upper left")
axC.set_title("C. Resultado: 24 filas evaluadas en una pasada", fontsize=11.5,
              fontweight="bold", color=NAVY, loc="left")
axC.text(0.015, 0.62,
         f"Energia {resumen['energia_kwh']:.1f} kWh  ·  pico {resumen['pico_kw']:.2f} kW\n"
         f"real {real.sum():.1f} kWh  ·  error {resumen['energia_kwh'] - real.sum():+.2f} kWh",
         transform=axC.transAxes, ha="left", va="top", fontsize=8.2,
         bbox=dict(boxstyle="round,pad=0.42", fc="#f8fafc", ec="#cbd5e1"))

fig.text(0.115, 0.968, "De una serie a 24 valores: la matriz y el flujo de prediccion",
         fontsize=15, fontweight="bold", color=NAVY, ha="left", va="top")
fig.text(0.115, 0.930,
         "Caso real: origen 26-11 23:00, objetivo 27-11 (viernes). La matriz se arma una vez y sus 24 filas se evaluan juntas.",
         fontsize=9.2, color="#475569", ha="left", va="top")

salida = ROOT / "reports" / "figures" / "12_matriz_y_flujo.png"
fig.savefig(salida, dpi=115, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("\nGuardado:", salida)
