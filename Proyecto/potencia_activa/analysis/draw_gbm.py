"""Diagrama del GBM: de la matriz 24x27 al valor de g.

Caso real: origen 26-11 23:00, objetivo 27-11.
Muestra la estructura de boosting (150 arboles de profundidad 3), el primer
arbol completo con el camino de una fila, y como se acumula g arbol a arbol.
"""

import sys
from collections import Counter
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
RED = "#dc2626"
LIGHT = "#f1f5f9"

ORIGEN = pd.Timestamp("2026-11-26 23:00", tz=TZ)
bundle = joblib.load(ROOT / "models" / "pronostico_24h_corregido.joblib")
model = bundle["gbm_res"]
FEATS = bundle["features"]


class Spy:
    def __init__(self, m):
        self.m = m
        self.X = None

    def predict(self, X):
        self.X = X.copy()
        return self.m.predict(X)


sp = Spy(model)
b = dict(bundle)
b["gbm_res"] = sp
h = pd.read_csv(ROOT / "data" / "processed" / "potencia_horaria_simulada.csv", index_col=0)
h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
fc = F.forecast_day(h["P"].sort_index().loc[:ORIGEN].dropna(), b)
X = sp.X


def leaf(pred, x):
    nd = pred.nodes
    i = 0
    path = []
    while nd["is_leaf"][i] == 0:
        f = int(nd["feature_idx"][i])
        thr = float(nd["num_threshold"][i])
        go = x[f] <= thr
        path.append((int(i), f, thr, bool(go)))
        i = int(nd["left"][i]) if go else int(nd["right"][i])
    return i, float(nd["value"][i]), path


def acumulado(row):
    x = X.iloc[row].to_numpy(float)
    acc = [float(model._baseline_prediction.ravel()[0])]
    for pr in model._predictors:
        _, v, _ = leaf(pr[0], x)
        acc.append(acc[-1] + v)
    return np.array(acc)


arbol1 = model._predictors[0][0]
conteo = Counter()
for r in range(len(X)):
    i, _, _ = leaf(arbol1, X.iloc[r].to_numpy(float))
    conteo[i] += 1

# ---------------------------------------------------------------- figura
fig = plt.figure(figsize=(15.8, 11.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.75], width_ratios=[1.55, 1.0],
                      left=0.04, right=0.985, top=0.862, bottom=0.05,
                      wspace=0.10, hspace=0.20)

# =====================================================================
# A. la cadena de boosting
# =====================================================================
axA = fig.add_subplot(gs[0, :])
axA.set_xlim(0, 13.2)
axA.set_ylim(0, 4.6)
axA.axis("off")
axA.set_title("A. La matriz entra una vez; 150 arboles aportan su hoja y se suman",
              fontsize=11.5, fontweight="bold", color=NAVY, loc="left", pad=10)


def caja(ax, x, y, w, hh, texto, fc_, ec, fs=9, bold=False, tc="#0f172a"):
    ax.add_patch(FancyBboxPatch((x, y), w, hh,
                                boxstyle="round,pad=0.06,rounding_size=0.10",
                                facecolor=fc_, edgecolor=ec, lw=1.5))
    ax.text(x + w / 2, y + hh / 2, texto, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", linespacing=1.3)


def flecha(ax, p0, p1, color="#334155", lw=1.5, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 lw=lw, color=color,
                                 connectionstyle="arc3,rad={}".format(rad)))


# --- matriz
axA.add_patch(Rectangle((0.12, 1.30), 1.42, 2.00, facecolor="white",
                        edgecolor=GRAY, lw=1.4))
for i in range(1, 5):
    axA.plot([0.12, 1.54], [1.30 + i * 2.00 / 5] * 2, color="#e2e8f0", lw=0.8)
for j in range(1, 7):
    axA.plot([0.12 + j * 1.42 / 7] * 2, [1.30, 3.30], color="#e2e8f0", lw=0.8)
axA.text(0.83, 3.42, "X", ha="center", va="bottom", fontsize=11, fontweight="bold", color=NAVY)
axA.text(0.83, 3.80, "24 filas x 27 features", ha="center", va="bottom", fontsize=8,
         color="#334155")
axA.text(0.83, 1.18, "una fila por hora futura", ha="center", va="top", fontsize=7.6,
         color="#64748b")

# --- baseline
caja(axA, 2.00, 1.95, 1.00, 0.70, "b0\n+0,0004", LIGHT, GRAY, fs=8.4, bold=True)
flecha(axA, (1.56, 2.30), (1.98, 2.30), "#334155")

# --- arboles
ys = [3.30, 2.62, 1.94, 1.02]
for y, txt in zip(ys, ["T1", "T2", "T3", "T150"]):
    caja(axA, 3.58, y, 1.22, 0.60, txt, "#fffbeb", AMBER, fs=9, bold=True)
axA.text(4.19, 1.80, "⋮", ha="center", va="top", fontsize=13, color=AMBER, fontweight="bold")
axA.text(4.19, 3.98, "cada uno: 3 preguntas, 8 hojas, x0,03",
         ha="center", va="bottom", fontsize=7.6, color="#92400e")

for y in ys:
    flecha(axA, (3.02, 2.30), (3.55, y + 0.30), AMBER, lw=1.1, rad=0.10 if y > 2.6 else -0.10)

# --- suma
caja(axA, 5.40, 1.55, 1.45, 1.50, "Σ\n150 hojas\n+ b0", "#eff6ff", BLUE, fs=8.8, bold=True)
for y in ys:
    flecha(axA, (4.82, y + 0.30), (5.37, 2.30), BLUE, lw=1.0, rad=-0.14)
axA.text(6.12, 1.40, "una hoja por fila", ha="center", va="top", fontsize=7.4,
         color=BLUE)

# --- g, c y la suma final
caja(axA, 7.45, 2.55, 1.40, 0.72, "g(x)\n-0,242 kW", "#fffbeb", AMBER, fs=8.8, bold=True)
caja(axA, 7.45, 1.38, 1.40, 0.72, "c(h, w)\n+13,156 kW", LIGHT, GRAY, fs=8.4, bold=True)
flecha(axA, (6.87, 2.55), (7.42, 2.86), BLUE)

caja(axA, 9.95, 1.85, 1.55, 0.95, "y_hat\n12,915 kW", "#f0fdf4", GREEN, fs=9.5, bold=True)
flecha(axA, (8.87, 2.86), (9.92, 2.55), AMBER)
flecha(axA, (8.87, 1.74), (9.92, 2.08), "#334155")
axA.text(9.40, 2.30, "+", ha="center", va="center", fontsize=13, color="#334155",
         fontweight="bold")

axA.text(0.12, 0.16,
         "En prediccion los arboles no se pasan datos: los 150 ven la misma X y sus hojas se suman. "
         "El encadenamiento ocurre al entrenar, no al predecir.",
         fontsize=8.2, color="#b91c1c")

# =====================================================================
# B. el arbol 1 completo
# =====================================================================
axB = fig.add_subplot(gs[1, 0])
axB.set_xlim(-0.90, 8.15)
axB.set_ylim(3.90, -1.10)
axB.axis("off")
axB.set_title("B. El arbol 1, entero: tres preguntas y una hoja por fila",
              fontsize=11.5, fontweight="bold", color=NAVY, loc="left", pad=10)

nodes = arbol1.nodes
pos = {}
contador = [0]


def ubicar(i):
    if nodes["is_leaf"][i]:
        pos[i] = contador[0]
        contador[0] += 1
    else:
        xl = ubicar(int(nodes["left"][i]))
        xr = ubicar(int(nodes["right"][i]))
        pos[i] = (xl + xr) / 2
    return pos[i]


ubicar(0)

_, _, path = leaf(arbol1, X.iloc[11].to_numpy(float))
aristas = set()
for p in path:
    nxt = int(nodes["left"][p[0]]) if p[3] else int(nodes["right"][p[0]])
    aristas.add((p[0], nxt))
ultimo = path[-1]
hoja11 = int(nodes["left"][ultimo[0]]) if ultimo[3] else int(nodes["right"][ultimo[0]])
nodos_camino = {p[0] for p in path} | {hoja11}

for i in range(len(nodes)):
    x, y = pos[i], float(nodes["depth"][i])
    es_hoja = bool(nodes["is_leaf"][i])
    activo = i in nodos_camino
    if es_hoja:
        w, hh = 0.86, 0.50
        txt = "{:+.4f}\n{} filas".format(float(nodes["value"][i]),
                                         conteo.get(i, 0)).replace(".", ",")
        fc_ = "#dbeafe" if activo else "#f8fafc"
        ec = BLUE if activo else "#cbd5e1"
        fs = 6.4
    else:
        f = FEATS[int(nodes["feature_idx"][i])]
        thr = float(nodes["num_threshold"][i])
        w, hh = 1.40, 0.52
        txt = "{}\n<= {:.3f}".format(f, thr).replace(".", ",")
        fc_ = "#dbeafe" if activo else "white"
        ec = BLUE if activo else "#94a3b8"
        fs = 6.4
    axB.add_patch(FancyBboxPatch((x - w / 2, y - hh / 2), w, hh,
                                 boxstyle="round,pad=0.04,rounding_size=0.08",
                                 facecolor=fc_, edgecolor=ec,
                                 lw=2.0 if activo else 1.1, zorder=3))
    axB.text(x, y, txt, ha="center", va="center", fontsize=fs, zorder=4,
             fontweight="bold" if activo else "normal",
             color=NAVY if activo else "#334155", linespacing=1.2)

for i in range(len(nodes)):
    if nodes["is_leaf"][i]:
        continue
    for lado, idx in (("izq", int(nodes["left"][i])), ("der", int(nodes["right"][i]))):
        x0, y0 = pos[i], float(nodes["depth"][i]) + 0.26
        x1, y1 = pos[idx], float(nodes["depth"][idx]) - 0.26
        grueso = (i, idx) in aristas
        axB.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-",
                                      lw=2.4 if grueso else 0.9,
                                      color=BLUE if grueso else "#d7dee8", zorder=2))
        if i == 0:
            axB.text((x0 + x1) / 2 + (0.12 if lado == "der" else -0.12), y0 + 0.20,
                     "si" if lado == "izq" else "no", fontsize=6.4,
                     color="#64748b", ha="center", va="bottom")

axB.text(-0.88, -0.92,
         "Las 24 filas caen en solo 3 de las 8 hojas: 12 de noche (0,0000) y 11 de dia (-0,0027).",
         fontsize=7.6, color="#475569")
axB.text(-0.88, 3.72,
         "Camino azul: la fila de las 11:00. Cada hoja es una correccion ya encogida por la tasa 0,03.",
         fontsize=7.6, color="#475569")

# =====================================================================
# C. acumulacion
# =====================================================================
axC = fig.add_subplot(gs[1, 1])
acum = {r: acumulado(r) for r in (0, 11, 16)}
iters = np.arange(0, 151)
for r, col, nom in [(16, RED, "16:00"), (11, BLUE, "11:00"), (0, GRAY, "00:00")]:
    axC.plot(iters, acum[r], lw=2.0, color=col, label="fila {}".format(nom))
    axC.plot([150], [acum[r][-1]], "o", color=col, ms=5)
    axC.annotate("{:+.3f}".format(acum[r][-1]).replace(".", ","),
                 xy=(150, acum[r][-1]), xytext=(8, 0), textcoords="offset points",
                 fontsize=8, color=col, fontweight="bold", va="center")

axC.axhline(0, color="#cbd5e1", lw=0.9, ls=":")
axC.set_xlim(0, 178)
axC.set_ylim(-0.34, 0.10)
axC.set_xlabel("arbol acumulado", fontsize=9)
axC.set_ylabel("g acumulado (kW)", fontsize=9)
axC.grid(color="#eef2f7", lw=0.8)
axC.set_axisbelow(True)
for s in ("top", "right"):
    axC.spines[s].set_visible(False)
axC.legend(frameon=False, fontsize=8, loc="lower left")
axC.set_title("C. La correccion se acumula arbol a arbol", fontsize=11.5,
              fontweight="bold", color=NAVY, loc="left", pad=10)
axC.text(0.02, 0.97,
         "Mismos 150 arboles para las 24 filas: cambia la hoja, no el modelo.",
         transform=axC.transAxes, fontsize=7.8, color="#475569", va="top")

fig.text(0.04, 0.962, "Como piensa el GBM: de la matriz 24x27 a una sola correccion",
         fontsize=15, fontweight="bold", color=NAVY, va="top")
fig.text(0.04, 0.922,
         "Caso real: origen 26-11 23:00, objetivo 27-11. El GBM predice el residuo g; "
         "la climatologia c se suma aparte.",
         fontsize=9.2, color="#475569", va="top")

salida = ROOT / "reports" / "figures" / "13_gbm_arboles.png"
fig.savefig(salida, dpi=115, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Guardado:", salida)
print("g final 11:00:", round(acum[11][-1], 4), "| 00:00:", round(acum[0][-1], 4),
      "| 16:00:", round(acum[16][-1], 4))
print("hojas usadas por las 24 filas:", dict(conteo))
