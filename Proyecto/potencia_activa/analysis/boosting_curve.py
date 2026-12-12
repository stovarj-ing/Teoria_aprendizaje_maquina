"""Cuantos arboles necesita el GBM: curva de boosting en los 5 folds.

Responde por que 150:
  - curva de validacion interna del bundle (MSE en el 10 % que usa sklearn)
  - MAE de test al crecer el numero de arboles, en los 5 folds temporales

No cambia el modelo desplegado: es un diagnostico.
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

bundle = joblib.load(ROOT / "models" / "pronostico_24h_corregido.joblib")
FEATS = bundle["features"]
deploy = bundle["gbm_res"]
MAX = 600

df = pd.read_csv(TAB / "01_dataset_24h.csv", parse_dates=["target", "origin", "origin_day"])
df["origin_day"] = df["origin_day"].dt.date
df["feriado"] = [int(F.is_holiday(t.date())) for t in df["target"]]
df["wk"] = ((df["target_dow"] >= 5) | (df["feriado"] == 1)).astype(int)
days = np.array(sorted(set(df["origin_day"])))
blocks = np.array_split(days, 6)


def hojas(nd, X):
    n = X.shape[0]
    idx = np.zeros(n, dtype=int)
    cols = np.arange(n)
    for _ in range(12):
        leaf = nd["is_leaf"][idx].astype(bool)
        if leaf.all():
            break
        f = np.where(leaf, 0, nd["feature_idx"][idx])
        go = X[cols, f] <= nd["num_threshold"][idx]
        nxt = np.where(go, nd["left"][idx], nd["right"][idx])
        idx = np.where(leaf, idx, nxt)
    return nd["value"][idx].astype(float)


curvas = []
filas = []
for k in range(1, 6):
    train_days = set().union(*blocks[:k])
    test_days = set(blocks[k])
    tr = df[df.origin_day.isin(train_days)]
    te = df[df.origin_day.isin(test_days)]

    clim = tr.groupby(["target_hour", "wk"])["y"].mean()
    fb = float(tr["y"].mean())
    ctr = np.array([clim.get((a, b), fb) for a, b in zip(tr.target_hour, tr.wk)])
    cte = np.array([clim.get((a, b), fb) for a, b in zip(te.target_hour, te.wk)])

    m = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=MAX,
        l2_regularization=10.0, min_samples_leaf=30, random_state=0,
        early_stopping=False,
    )
    m.fit(tr[FEATS], tr["y"].to_numpy(float) - ctr)

    Xte = te[FEATS].to_numpy(float)
    yte = te["y"].to_numpy(float)
    acc = np.full(len(te), float(m._baseline_prediction.ravel()[0]))
    mae = []
    for pr in m._predictors:
        acc += hojas(pr[0].nodes, Xte)
        mae.append(np.abs(yte - (cte + acc)).mean())
    mae = np.array(mae)
    curvas.append(mae)
    filas.append({"fold": k, "n_test": len(te), "mae_clim": np.abs(yte - cte).mean(),
                  "mae_150": mae[149], "mae_600": mae[-1],
                  "mejor_arboles": int(np.argmin(mae) + 1), "mejor_mae": mae.min()})
    print("fold", k, "n", len(te), "| clim {:.4f} | 150 {:.4f} | 600 {:.4f} | mejor {} ({:.4f})"
          .format(filas[-1]["mae_clim"], mae[149], mae[-1],
                  filas[-1]["mejor_arboles"], filas[-1]["mejor_mae"]))

C = np.vstack(curvas)
mediana = np.median(C, axis=0)
q25, q75 = np.percentile(C, 25, axis=0), np.percentile(C, 75, axis=0)
n = np.arange(1, MAX + 1)

print("\nmediana MAE test a 1/10/25/50/100/150/300/600:")
for k in (1, 10, 25, 50, 100, 150, 300, 600):
    print("  {:4d}: {:.4f}".format(k, mediana[k - 1]))
print("minimo de la mediana:", round(mediana.min(), 4), "en", int(n[mediana.argmin()]))
print("mejor arboles por fold:", [f["mejor_arboles"] for f in filas])

pd.DataFrame(filas).to_csv(TAB / "14_curva_arboles_folds.csv", index=False)
pd.DataFrame({"arboles": n, "mae_mediana": mediana, "mae_q25": q25, "mae_q75": q75}).to_csv(
    TAB / "14_curva_arboles.csv", index=False)

val = -np.asarray(deploy.validation_score_, dtype=float)
val_it = np.arange(len(val))

# ------------------------------------------------------------------ figura
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8),
                               gridspec_kw={"width_ratios": [1.35, 1.0]})
fig.patch.set_facecolor("white")

ax1.fill_between(n, q25, q75, color=BLUE, alpha=0.0, lw=0)
for i in range(C.shape[0]):
    ax1.plot(n, C[i], color=GRAY, lw=1.0, alpha=0.55,
             label="cada fold" if i == 0 else None)
ax1.plot(n, mediana, color=BLUE, lw=2.6, label="mediana de los 5 folds")
ax1.axvline(150, color=RED, ls="--", lw=1.4)
ax1.annotate("150: lo que se desplego\nMAE mediano {:.3f}".format(mediana[149]),
             xy=(150, mediana[149]), xytext=(205, mediana[149] + 0.018),
             fontsize=8.6, color=RED,
             arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
mejor = int(n[mediana.argmin()])
ax1.plot([mejor], [mediana.min()], "o", color=GREEN, ms=6, zorder=5)
ax1.annotate("minimo {:.3f}\nen {} arboles".format(mediana.min(), mejor),
             xy=(mejor, mediana.min()), xytext=(mejor + 30, mediana.min() - 0.022),
             fontsize=8.4, color=GREEN,
             arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))

ax1.set_xlabel("numero de arboles", fontsize=9.5)
ax1.set_ylabel("MAE de test (kW)", fontsize=9.5)
ax1.set_xlim(0, MAX)
ax1.set_ylim(0.09, 0.33)
ax1.grid(color="#eef2f7", lw=0.8)
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)
ax1.legend(frameon=False, fontsize=8.8, loc="upper left")
ax1.set_title("A. El optimo esta cerca de 100: despues, mas arboles empeoran",
              fontsize=11.5, fontweight="bold", color=NAVY, loc="left", pad=10)

ax2.plot(val_it[1:], val[1:], color=AMBER, lw=2.2)
ax2.plot([val_it[-1]], [val[-1]], "o", color=RED, ms=6)
ax2.annotate("corta en 150\nMSE {:.4f}".format(val[-1]),
             xy=(val_it[-1], val[-1]), xytext=(55, val[-1] + 0.014),
             fontsize=8.6, color=RED,
             arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
ax2.set_xlabel("iteracion del boosting", fontsize=9.5)
ax2.set_ylabel("MSE en el 10 % interno", fontsize=9.5)
ax2.set_xlim(0, len(val) + 20)
ax2.set_ylim(bottom=0)
ax2.grid(color="#eef2f7", lw=0.8)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.set_title("B. La validacion interna dice lo contrario", fontsize=11.5,
              fontweight="bold", color=NAVY, loc="left", pad=10)
ax2.text(0.03, 0.93,
         "baja sin parar porque su 10 % se sortea\npor fila: el mismo target cae en\ntrain y en validacion",
         transform=ax2.transAxes, fontsize=8.0, color="#92400e", va="top")

fig.text(0.012, 0.965, "Por que 150 arboles: la curva real de boosting", fontsize=15,
         fontweight="bold", color=NAVY, va="top")
fig.text(0.012, 0.912,
         "Mismos hiperparametros del bundle, hasta 600 arboles, en los 5 folds temporales.",
         fontsize=9.2, color="#475569", va="top")
fig.tight_layout(rect=(0, 0, 1, 0.895))

salida = FIG / "14_arboles_curva.png"
fig.savefig(salida, dpi=115, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Guardado:", salida)
