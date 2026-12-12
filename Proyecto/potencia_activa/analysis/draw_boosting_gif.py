"""GIF: como se mueve el GBM al iterar los arboles.

Un dia que el modelo no vio: 27-11, pronosticado desde el origen 26-11 23:00
con el modelo del fold 5 (entrenado solo hasta el 23-11).

Cada cuadro suma un arbol: la curva azul pasa de la climatologia a la
prediccion final y las barras muestran la correccion acumulada g.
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

FEATS = list(pd.read_csv(TAB / "01_dataset_24h.csv", nrows=0).columns)
FEATS = [c for c in FEATS if c not in ("origin", "target", "origin_day", "horizon", "y",
                                        "feriado", "weekend_prod", "clim", "resid")]

df = pd.read_csv(TAB / "01_dataset_24h.csv", parse_dates=["target", "origin", "origin_day"])
df["origin_day"] = df["origin_day"].dt.date
df["feriado"] = [int(F.is_holiday(t.date())) for t in df["target"]]
df["wk"] = ((df["target_dow"] >= 5) | (df["feriado"] == 1)).astype(int)

days = np.array(sorted(set(df["origin_day"])))
blocks = np.array_split(days, 6)
train_days = set().union(*blocks[:5])

tr = df[df.origin_day.isin(train_days)]
clim = tr.groupby(["target_hour", "wk"])["y"].mean()
fb = float(tr["y"].mean())
tr = tr.assign(clim=[clim.get((a, b), fb) for a, b in zip(tr.target_hour, tr.wk)])

modelo = HistGradientBoostingRegressor(
    max_depth=3, learning_rate=0.03, max_iter=150,
    l2_regularization=10.0, min_samples_leaf=30, random_state=0,
    early_stopping=False,
)
modelo.fit(tr[FEATS], tr["y"].to_numpy(float) - tr["clim"].to_numpy(float))

ORIGEN = pd.Timestamp("2026-11-26 23:00", tz="America/Bogota")
DIA = pd.Timestamp("2026-11-27", tz="America/Bogota")
dia = df[(df["origin"] == ORIGEN) & (df["target"].dt.date == DIA.date())].sort_values("target")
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


b0 = float(modelo._baseline_prediction.ravel()[0])
g = np.zeros((len(modelo._predictors) + 1, len(dia)))
g[0] = b0
for m, pr in enumerate(modelo._predictors, start=1):
    g[m] = g[m - 1] + hojas(pr[0].nodes, X)

pred = c[None, :] + g
mae = np.abs(y[None, :] - pred).mean(axis=1)
print("MAE dia 27-11 a 0/1/10/50/150 arboles:",
      [round(float(mae[k]), 4) for k in (0, 1, 10, 50, 150)])
print("g total (suma de las 24 h) a 0/1/10/50/150:",
      [round(float(g[k].sum()), 3) for k in (0, 1, 10, 50, 150)])

FRAMES = [0, 1, 2, 3, 5, 7, 10, 14, 19, 25, 33, 43, 55, 70, 88, 110, 135, 150]
FRAMES = FRAMES + [150, 150]

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10.4, 7.6), gridspec_kw={"height_ratios": [1.35, 1.0]})
fig.patch.set_facecolor("white")

YMIN = min(y.min(), c.min(), pred[FRAMES[0]].min()) - 0.35
YMAX = max(y.max(), c.max()) + 0.45
GMIN = g[:-1].min() - 0.06
GMAX = g[:-1].max() + 0.06

titulo = fig.text(0.06, 0.965, "", fontsize=14.5, fontweight="bold", color=NAVY,
                  va="top")
subtitulo = fig.text(0.06, 0.918, "", fontsize=10, color="#475569", va="top")

ax1.set_xlim(-0.6, 23.6)
ax1.set_ylim(YMIN, YMAX)
ax1.set_xticks(range(0, 24, 2))
ax1.set_xlabel("hora del 27-11")
ax1.set_ylabel("kW")
ax1.grid(color="#eef2f7", lw=0.9)
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)
ax1.plot(horas, c, ls="--", lw=2.0, color=GRAY, label="climatologia c(h, w)")
ax1.plot(horas, y, color=GREEN, lw=1.8, marker="o", ms=4, label="real 27-11")
(linea,) = ax1.plot(horas, pred[0], color=BLUE, lw=2.8, label="pronostico c + g")
estelas = [ax1.plot([], [], color=BLUE, lw=1.0, alpha=a)[0]
           for a in (0.10, 0.20, 0.32)]
ax1.legend(frameon=False, fontsize=8.6, loc="upper left", ncol=3)

ax2.set_xlim(-0.6, 23.6)
ax2.set_ylim(GMIN, GMAX)
ax2.set_xticks(range(0, 24, 2))
ax2.set_xlabel("hora del 27-11")
ax2.set_ylabel("g (kW)")
ax2.grid(color="#eef2f7", lw=0.9)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.axhline(0, color="#94a3b8", lw=1.0)
barras = ax2.bar(horas, np.zeros(24), width=0.66, color=AMBER, alpha=0.85)
ax2.set_title("La correccion g se acumula hora por hora", fontsize=10.5,
              color=NAVY, loc="left")
nota = ax2.text(0.985, 0.06, "", transform=ax2.transAxes, ha="right", va="bottom",
                fontsize=8.8, color="#334155",
                bbox=dict(boxstyle="round,pad=0.42", fc="#f8fafc", ec="#cbd5e1"))

fig.text(0.06, 0.035,
         "Modelo del fold 5: entrenado hasta el 23-11. El 27-11 nunca lo vio. "
         "Origen: 26-11 23:00, 150 arboles de profundidad 3, tasa 0,03.",
         fontsize=8.2, color="#64748b")


def dibujar(i):
    m = FRAMES[i]
    linea.set_ydata(pred[m])
    for j, est in enumerate(estelas):
        k = FRAMES[max(0, i - 1 - j)]
        est.set_data(horas, pred[k])
    for barra, valor in zip(barras, g[m]):
        barra.set_height(valor)

    titulo.set_text("El modelo se mueve: arbol {} de 150".format(m))
    if m == 0:
        subtitulo.set_text("Solo la climatologia: la curva arranca en la forma promedio del dia.")
    elif m == 1:
        subtitulo.set_text("El primer arbol mueve el nivel: un corte separa la noche del dia.")
    elif m < 10:
        subtitulo.set_text("Cada arbol suma una hoja nueva, ya encogida por la tasa 0,03.")
    elif m < 60:
        subtitulo.set_text("La curva se acerca al dia real; los pasos se van haciendo mas chicos.")
    elif m < 150:
        subtitulo.set_text("Ajuste fino: cada arbol aporta cada vez menos.")
    else:
        subtitulo.set_text("Se agota el presupuesto de 150. La curva queda donde termina g.")

    paso = float(g[m].sum() - g[m - 1].sum()) if m > 0 else 0.0
    nota.set_text("g total = {:+.2f} kWh   ·   MAE del dia = {:.3f} kW   ·   este paso: {:+.3f} kWh"
                  .format(float(g[m].sum()), float(mae[m]), paso))
    return linea, nota


anim = FuncAnimation(fig, dibujar, frames=len(FRAMES), interval=760)
salida = FIG / "15_boosting_iteraciones.gif"
anim.save(salida, writer=PillowWriter(fps=1.25), dpi=105)
plt.close(fig)
print("Guardado:", salida, "({:.2f} MB)".format(salida.stat().st_size / 1e6))
