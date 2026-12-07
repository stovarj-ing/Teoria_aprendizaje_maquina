"""Gráfico de selección de modelos (serie corregida)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"

r = pd.read_csv(TAB / "01_seleccion_modelos_corregido.csv")
p = r.pivot(index="fold", columns="modelo", values="MAE")

top = ["clim48", "gbm_res_actual", "mlp_directa", "gbm_directo", "rf_residuo", "gbm_res_shallow"]
labels = {
    "clim48": "Climatología",
    "gbm_res_actual": "Híbrido GBM",
    "mlp_directa": "MLP directa",
    "gbm_directo": "GBM directo",
    "rf_residuo": "RF residual",
    "gbm_res_shallow": "GBM shallow",
}
colors = {
    "clim48": "#111111",
    "gbm_res_actual": "#2e8b57",
    "mlp_directa": "#d9822b",
    "gbm_directo": "#6a4c93",
    "rf_residuo": "#1f6fb3",
    "gbm_res_shallow": "#8c8c8c",
}

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

ax = axes[0]
med = p[top].median()
mean = p[top].mean()
x = np.arange(len(top))
w = 0.36
ax.bar(x - w / 2, med[top], w, color=[colors[m] for m in top], label="mediana")
ax.bar(x + w / 2, mean[top], w, color=[colors[m] for m in top], alpha=0.45, label="media")
for i, m in enumerate(top):
    ax.text(i - w / 2, med[m] + 0.005, f"{med[m]:.3f}", ha="center", va="bottom", fontsize=8)
    ax.text(i + w / 2, mean[m] + 0.005, f"{mean[m]:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([labels[m] for m in top], rotation=25, ha="right")
ax.set_ylabel("MAE (kW)")
ax.set_title("MAE global: mediana y media")
ax.legend(frameon=False, fontsize=8)
ax.grid(axis="y", alpha=0.25)

ax = axes[1]
for m in ["clim48", "gbm_res_actual", "mlp_directa", "gbm_directo"]:
    ax.plot(p.index, p[m], "o-", color=colors[m], label=labels[m], linewidth=1.8, markersize=5)
ax.set_xlabel("fold")
ax.set_ylabel("MAE (kW)")
ax.set_title("MAE por fold (fold 5 = holdout)")
ax.set_xticks(p.index)
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.25)

fig.suptitle("Selección de modelos — serie corregida", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "04_seleccion_modelos.png", dpi=180, bbox_inches="tight")
fig.savefig(FIG / "04_seleccion_modelos.svg", bbox_inches="tight")
print("Guardado en", FIG / "04_seleccion_modelos.png")
print("Mediana global:\n", med[top].round(3).to_string())
print("\nFold 5:\n", p.loc[5, top].round(3).sort_values().to_string())
