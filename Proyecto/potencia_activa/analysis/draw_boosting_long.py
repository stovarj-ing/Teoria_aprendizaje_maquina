"""GIF largo: el GBM iterando hasta 600 arboles, desde 0.

Mismo caso que 15_boosting_iteraciones.gif (modelo del fold 5, dia 27-11 desde
el origen 26-11 23:00) pero con tope de 600 arboles y un panel que sigue el MAE
del dia mientras el modelo se mueve.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import forecast as F  # noqa: E402

TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"

NAVY = "#1f3a5f"
BLUE = "#2563eb"
GREEN = "#2e8b57"
AMBER = "#f59e0b"
GRAY = "#94a3b8"
RED = "#dc2626"

TOP = 600
df = pd.read_csv(TAB / "01_dataset_24h.csv", parse_dates=["target", "origin", "origin_day"])
df["origin_day"] = df["origin_day"].dt.date
df["feriado"] = [int(F.is_holiday(t.date())) for t in df["target"]]
df["wk"] = ((df["target_dow"] >= 5) | (df["feriado"] == 1)).astype(int)
FEATS = [c for c in df.columns
         if c not in ("origin", "target", "origin_day", "horizon", "y", "feriado",
                      "weekend_prod", "clim", "resid")]

days = np.array(sorted(set(df["origin_day"])))
blocks = np.array_split(days, 6)
tr = df[df.origin_day.isin(set().union(*blocks[:5]))]
clim = tr.groupby(["target_hour", "wk"])["y"].mean()
fb = float(tr["y"].mean())
tr = tr.assign(clim=[clim.get((a, b), fb) for a, b in zip(tr.target_hour, tr.wk)])

modelo = HistGradientBoostingRegressor(
    max_depth=3, learning_rate=0.03, max_iter=TOP,
    l2_regularization=10.0, min_samples_leaf=30, random_state=0,
    early_stopping=False,
)
modelo.fit(tr[FEATS], tr["y"].to_numpy(float) - tr["clim"].to_numpy(float))

ORIGEN = pd.Timestamp("2026-11-26 23:00", tz="America/Bogota")
DIA = pd.Timestamp("2026-11-27", tz="America/Bogota").date()
dia = df[(df["origin"] == ORIGEN) & (df["target"].dt.date == DIA)].sort_values("target")
assert len(dia) == 24, len(dia)

X = dia[FEATS].to_numpy(float)
y = dia["y"].to_numpy(float)
c = np.array([clim.get((a, b), fb) for a, b in zip(dia.target_hour, dia.wk)])
horas = dia["target"].dt.hour.to_numpy()


def hojas(nd, Xm):
    n = Xm.shape[0]
    idx = np.zeros(n, dtype=int)
    cols = np.arange(n)
    for _ in range(12):
        leaf = nd["is_leaf"][idx].astype(bool)
        if leaf.all():
            break
        f = np.where(leaf, 0, nd["feature_idx"][idx])
        go = Xm[cols, f] <= nd["num_threshold"][idx]
        nxt = np.where(go, nd["left"][idx], nd["right"][idx])
        idx = np.where(leaf, idx, nxt)
    return nd["value"][idx].astype(float)


g = np.zeros((TOP + 1, len(dia)))
g[0] = float(modelo._baseline_prediction.ravel()[0])
for m, pr in enumerate(modelo._predictors, start=1):
    g[m] = g[m - 1] + hojas(pr[0].nodes, X)

pred = c[None, :] + g
mae = np.abs(y[None, :] - pred).mean(axis=1)
mejor_m = int(mae.argmin())
print("MAE a 0/100/150/300/600:", [round(float(mae[k]), 4) for k in (0, 100, 150, 300, TOP)])
print("mejor arboles para este dia:", mejor_m, round(float(mae.min()), 4))
print("g total 0/150/600:", [round(float(g[k].sum()), 2) for k in (0, 150, TOP)])

FRAMES = [0, 1, 2, 3, 5, 7, 10, 14, 19, 25, 33, 43, 56, 72, 92, 118,
          150, 192, 245, 313, 400, 510, 600]
FRAMES = FRAMES + [600, 600]

fig = plt.figure(figsize=(11.6, 8.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], width_ratios=[2.15, 1.0],
                      left=0.07, right=0.975, top=0.845, bottom=0.135,
                      wspace=0.20, hspace=0.34)

ax1 = fig.add_subplot(gs[0, :])
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[1, 1])

ax1.set_xlim(-0.6, 23.6)
ax1.set_ylim(min(y.min(), pred[TOP].min(), c.min()) - 0.45,
             max(y.max(), c.max(), pred[0].max()) + 0.55)
ax1.set_xticks(range(0, 24, 2))
ax1.set_ylabel("kW")
ax1.grid(color="#eef2f7", lw=0.9)
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)
ax1.plot(horas, c, ls="--", lw=2.0, color=GRAY, label="climatologia c(h, w)")
ax1.plot(horas, y, color=GREEN, lw=1.8, marker="o", ms=4, label="real 27-11")
(linea,) = ax1.plot(horas, pred[0], color=BLUE, lw=2.8, label="pronostico c + g")
estelas = [ax1.plot([], [], color=BLUE, lw=1.0, alpha=a)[0] for a in (0.10, 0.20, 0.32)]
ax1.legend(frameon=False, fontsize=8.6, loc="upper left", ncol=3)

ax2.set_xlim(-0.6, 23.6)
ax2.set_ylim(g.min() - 0.10, g.max() + 0.10)
ax2.set_xticks(range(0, 24, 2))
ax2.set_xlabel("hora del 27-11")
ax2.set_ylabel("g (kW)")
ax2.grid(color="#eef2f7", lw=0.9)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.axhline(0, color="#94a3b8", lw=1.0)
barras = ax2.bar(horas, np.zeros(24), width=0.66, color=AMBER, alpha=0.85)
ax2.set_title("La correccion g, hora por hora", fontsize=10.5, color=NAVY, loc="left")

ax3.set_xlim(0, TOP * 1.05)
ax3.set_ylim(0.185, 0.355)
ax3.set_xlabel("arboles")
ax3.set_ylabel("MAE del dia (kW)")
ax3.grid(color="#eef2f7", lw=0.9)
ax3.set_axisbelow(True)
for s in ("top", "right"):
    ax3.spines[s].set_visible(False)
ax3.axvline(150, color=RED, ls=":", lw=1.2)
ax3.text(158, 0.345, "150 desplegado", fontsize=7.2, color=RED, va="top")
(curva,) = ax3.plot([], [], color=BLUE, lw=2.2)
(punto,) = ax3.plot([], [], "o", color=BLUE, ms=6)
(optimo,) = ax3.plot([], [], "o", color=GREEN, ms=7, zorder=5)
ax3.set_title("MAE del dia vs arboles", fontsize=10.5, color=NAVY, loc="left")

titulo = fig.text(0.07, 0.962, "", fontsize=14.5, fontweight="bold", color=NAVY, va="top")
subtitulo = fig.text(0.07, 0.916, "", fontsize=10, color="#475569", va="top")
nota = fig.text(0.975, 0.962, "", fontsize=9.2, color="#334155", ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#cbd5e1"))

fig.text(0.07, 0.062,
         "Modelo del fold 5 (entrenado hasta el 23-11) sobre el 27-11, que nunca vio. "
         "Tope 600 arboles, profundidad 3, tasa 0,03.",
         fontsize=8.0, color="#64748b")
fig.text(0.07, 0.033,
         "En la mediana de los 5 folds el optimo esta en 100 arboles; este dia lo tiene en {}.".format(mejor_m),
         fontsize=8.0, color="#64748b")


def dibujar(i):
    m = FRAMES[i]
    linea.set_ydata(pred[m])
    for j, est in enumerate(estelas):
        est.set_data(horas, pred[FRAMES[max(0, i - 1 - j)]])
    for barra, valor in zip(barras, g[m]):
        barra.set_height(valor)

    curva.set_data(np.arange(m + 1), mae[:m + 1])
    punto.set_data([m], [mae[m]])
    if m >= mejor_m:
        optimo.set_data([mejor_m], [mae[mejor_m]])
    else:
        optimo.set_data([], [])

    titulo.set_text("El modelo se mueve: arbol {} de {}".format(m, TOP))
    if m == 0:
        subtitulo.set_text("Solo la climatologia: la curva arranca en la forma promedio del dia.")
    elif m == 1:
        subtitulo.set_text("El primer arbol mueve el nivel: un corte separa la noche del dia.")
    elif m < 25:
        subtitulo.set_text("Los primeros arboles corrigen el nivel del dia, no la forma.")
    elif m < 150:
        subtitulo.set_text("La curva entra en la zona buena: el MAE del dia cae rapido.")
    elif m < 400:
        subtitulo.set_text("Sigue bajando, pero cada vez menos: la meseta empieza cerca de 150.")
    else:
        subtitulo.set_text("Tramo final: entre 300 y 600 la mejora es marginal, centesimas de kW.")

    paso = float(g[m].sum() - g[m - 1].sum()) if m > 0 else 0.0
    nota.set_text("g total = {:+.2f} kWh\nMAE del dia = {:.3f} kW\neste paso: {:+.3f} kWh"
                  .format(float(g[m].sum()), float(mae[m]), paso))
    return linea, nota


anim = FuncAnimation(fig, dibujar, frames=len(FRAMES), interval=640)
salida = FIG / "16_boosting_600.gif"
anim.save(salida, writer=PillowWriter(fps=1.5), dpi=105)
plt.close(fig)
print("Guardado:", salida, "({:.2f} MB)".format(salida.stat().st_size / 1e6))
