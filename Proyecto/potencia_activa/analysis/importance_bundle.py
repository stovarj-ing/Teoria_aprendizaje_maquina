"""Importancia por permutación del GBM del bundle desplegado (con ocupación).

Se entrena el mismo GBM con los folds 1-4 y se permuta cada feature sobre el
fold 5, que el modelo no vio. El resultado es la atribución fuera de muestra
del modelo que realmente se usa, no de un benchmark aparte.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import model_selection_corrected as ms  # noqa: E402
from calendar_co import is_holiday  # noqa: E402
from occupancy import FEATURES as OCUP, load_schedule  # noqa: E402

TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"

BASE = ["horizon", "P_origin", "lag1", "lag24", "lag168",
        "roll3", "roll6", "roll24", "std24",
        "prev_day", "prev_week", "target_hour", "target_dow",
        "target_weekend", "feriado", "origin_hour", "origin_dow",
        "hour_sin1", "hour_cos1", "hour_sin2", "hour_cos2",
        "hour_sin3", "hour_cos3", "dow_sin", "dow_cos"]
FEATS = BASE + OCUP

NOMBRES = {
    "prev_day": "prev_day (mismo día anterior)",
    "prev_week": "prev_week (misma hora, semana anterior)",
    "hour_cos1": "hour_cos1 (hora, armónico 1)",
    "oficinas_activas": "oficinas_activas",
    "target_dow": "target_dow (día de la semana)",
    "salas_s1_programadas": "salas_s1_programadas",
    "ocupacion_total_s1": "ocupacion_total_s1",
    "target_hour": "target_hour",
    "std24": "std24",
    "lag24": "lag24",
}


def main():
    df = ms.df.copy()
    df["feriado"] = [int(is_holiday(t.date())) for t in df["target"]]
    df = df.merge(load_schedule()[OCUP], left_on="target", right_index=True, how="left")

    train_days = set().union(*ms.blocks[:4])
    test_days = set(ms.blocks[4])
    tr = df[df.origin_day.isin(train_days)].dropna(subset=FEATS + ["y"]).copy()
    te = df[df.origin_day.isin(test_days)].dropna(subset=FEATS + ["y"]).copy()

    tr["weekend_prod"] = ((tr["target_dow"] >= 5) | (tr["feriado"] == 1)).astype(int)
    te["weekend_prod"] = ((te["target_dow"] >= 5) | (te["feriado"] == 1)).astype(int)
    c48 = tr.groupby(["target_hour", "weekend_prod"])["y"].mean()
    fb = float(tr["y"].mean())
    tr["clim"] = [c48.get((a, b), fb) for a, b in zip(tr.target_hour, tr.weekend_prod)]
    te["clim"] = [c48.get((a, b), fb) for a, b in zip(te.target_hour, te.weekend_prod)]
    tr["resid"] = tr["y"] - tr["clim"]

    gbm = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=150,
        l2_regularization=10.0, min_samples_leaf=30, random_state=0)
    gbm.fit(tr[FEATS], tr["resid"])

    X = te[FEATS].copy()
    base = mean_absolute_error(te.y, te["clim"].values + gbm.predict(X))
    print(f"MAE base fold 5 (fuera de muestra): {base:.3f} kW | filas {len(te)}")

    rng = np.random.default_rng(0)
    filas = []
    for f in FEATS:
        incs = []
        for _ in range(5):
            Xs = X.copy()
            Xs[f] = rng.permutation(Xs[f].values)
            incs.append(mean_absolute_error(te.y, te["clim"].values + gbm.predict(Xs)) - base)
        filas.append({"feature": f, "aumento_mae_kw": float(np.mean(incs))})

    imp = pd.DataFrame(filas).sort_values("aumento_mae_kw", ascending=False)
    imp.to_csv(TAB / "01_importancia_bundle.csv", index=False)
    print(imp.head(12).round(5).to_string(index=False))

    top = imp.head(12).iloc[::-1]
    etiquetas = [NOMBRES.get(f, f) for f in top["feature"]]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(etiquetas, top["aumento_mae_kw"], color="#2e8b57", edgecolor="white")
    ax.axvline(0, color="#64748b", linewidth=0.9)
    ax.set_xlabel("Aumento de MAE al barajar la feature (kW)")
    ax.set_title(f"Importancia del GBM del bundle — fold 5 (MAE base {base:.3f} kW)",
                 fontsize=11, fontweight="bold")
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "09_importancia_bundle.png", dpi=200, facecolor="white")
    fig.savefig(FIG / "09_importancia_bundle.svg", facecolor="white")
    print("Figura guardada en", FIG / "09_importancia_bundle.png")


if __name__ == "__main__":
    main()
