"""Gráfico de comparación híbrido GBM vs MLP."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"

df = pd.read_csv(TAB / "01_comparacion_redes.csv")
piv = df.pivot(index="fold", columns="modelo", values="MAE_test")
order = ["hibrido_gbm", "mlp_residuo", "mlp_y"]
piv = piv[order]
colors = {"hibrido_gbm": "#111111", "mlp_residuo": "#d9822b", "mlp_y": "#2e8b57"}
labels = {"hibrido_gbm": "Híbrido GBM", "mlp_residuo": "MLP residual", "mlp_y": "MLP directa"}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Izquierda: mediana y media
ax = axes[0]
med = piv.median()
mean = piv.mean()
x = np.arange(len(order))
w = 0.36
ax.bar(x - w / 2, med[order], w, color=[colors[m] for m in order], label="mediana")
ax.bar(x + w / 2, mean[order], w, color=[colors[m] for m in order], alpha=0.45, label="media")
for i, m in enumerate(order):
    ax.text(i - w / 2, med[m] + 0.01, f"{med[m]:.3f}", ha="center", va="bottom", fontsize=8)
    ax.text(i + w / 2, mean[m] + 0.01, f"{mean[m]:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([labels[m] for m in order])
ax.set_ylabel("MAE test (kW)")
ax.set_title("Mediana y media de 5 folds")
ax.legend(frameon=False, fontsize=8)
ax.grid(axis="y", alpha=0.25)

# Derecha: por fold
ax = axes[1]
for m in order:
    ax.plot(piv.index, piv[m], "o-", color=colors[m], label=labels[m], linewidth=1.8, markersize=5)
ax.set_xlabel("fold")
ax.set_ylabel("MAE test (kW)")
ax.set_title("MAE por fold")
ax.set_xticks(piv.index)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25)

fig.suptitle("Comparación: híbrido GBM vs perceptrones (MLP)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "03_comparacion_redes.png", dpi=180, bbox_inches="tight")
fig.savefig(FIG / "03_comparacion_redes.svg", bbox_inches="tight")
print("Guardado en", FIG / "03_comparacion_redes.png")
print(piv.round(3).to_string())
print("\nMediana:\n", med.round(3).to_string())
print("\nMedia:\n", mean.round(3).to_string())
