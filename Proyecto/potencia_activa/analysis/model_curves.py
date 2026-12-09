"""Curvas comparativas de modelos sobre los 5 folds.

Dos vistas que el promedio por fold no muestra:

  - ECDF del error absoluto: qué fracción de las horas queda dentro de cada
    error. Más arriba y a la izquierda, mejor.
  - MAE por horizonte: cómo crece el error de 1 h a 24 h.

Se comparan el baseline, el modelo desplegado y cuatro alternativas de árboles.
Todas usan las mismas features (incluida la ocupación).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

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

COLORES = {
    "clim48": "#94a3b8",
    "hibrido": "#2563eb",
    "rf_directo": "#2e8b57",
    "xgb_directo": "#d9822b",
    "xgb_residuo": "#6a4c93",
    "rf_residuo": "#dc2626",
}
NOMBRES = {
    "clim48": "Climatología",
    "hibrido": "Híbrido (usado)",
    "rf_directo": "RF directo",
    "xgb_directo": "XGBoost directo",
    "xgb_residuo": "XGBoost residual",
    "rf_residuo": "RF residual",
}


def main():
    df = ms.df.copy()
    df["feriado"] = [int(is_holiday(t.date())) for t in df["target"]]
    df = df.merge(load_schedule()[OCUP], left_on="target", right_index=True, how="left")

    filas = []
    for k in range(1, 6):
        train_days = set().union(*ms.blocks[:k])
        test_days = set(ms.blocks[k])
        tr = df[df.origin_day.isin(train_days)].dropna(subset=FEATS + ["y"]).copy()
        te = df[df.origin_day.isin(test_days)].dropna(subset=FEATS + ["y"]).copy()
        if len(te) == 0:
            continue

        tr["weekend_prod"] = ((tr["target_dow"] >= 5) | (tr["feriado"] == 1)).astype(int)
        te["weekend_prod"] = ((te["target_dow"] >= 5) | (te["feriado"] == 1)).astype(int)
        c48 = tr.groupby(["target_hour", "weekend_prod"])["y"].mean()
        fb = float(tr["y"].mean())
        tr["clim"] = [c48.get((a, b), fb) for a, b in zip(tr.target_hour, tr.weekend_prod)]
        te["clim"] = [c48.get((a, b), fb) for a, b in zip(te.target_hour, te.weekend_prod)]
        tr["resid"] = tr["y"] - tr["clim"]

        preds = {"clim48": te["clim"].values}

        gbm = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.03, max_iter=150,
            l2_regularization=10.0, min_samples_leaf=30, random_state=0)
        gbm.fit(tr[FEATS], tr["resid"])
        preds["hibrido"] = te["clim"].values + gbm.predict(te[FEATS])

        rf_d = RandomForestRegressor(n_estimators=500, max_depth=None, min_samples_leaf=5,
                                     max_features=0.5, n_jobs=-1, random_state=0)
        rf_d.fit(tr[FEATS], tr["y"])
        preds["rf_directo"] = rf_d.predict(te[FEATS])

        rf_r = RandomForestRegressor(n_estimators=500, max_depth=None, min_samples_leaf=5,
                                     max_features=0.5, n_jobs=-1, random_state=0)
        rf_r.fit(tr[FEATS], tr["resid"])
        preds["rf_residuo"] = te["clim"].values + rf_r.predict(te[FEATS])

        xgb_d = xgb.XGBRegressor(n_estimators=600, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                 min_child_weight=5, random_state=0, n_jobs=-1,
                                 tree_method="hist", verbosity=0)
        xgb_d.fit(tr[FEATS], tr["y"])
        preds["xgb_directo"] = xgb_d.predict(te[FEATS])

        xgb_r = xgb.XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0,
                                 min_child_weight=10, random_state=0, n_jobs=-1,
                                 tree_method="hist", verbosity=0)
        xgb_r.fit(tr[FEATS], tr["resid"])
        preds["xgb_residuo"] = te["clim"].values + xgb_r.predict(te[FEATS])

        for nombre, pred in preds.items():
            for h, y, p in zip(te["horizon"].values, te["y"].values, pred):
                filas.append({"modelo": nombre, "fold": k, "horizonte": int(h),
                              "y": float(y), "pred": float(p),
                              "err_abs": abs(float(y) - float(p))})
        print(f"fold {k} listo")

    errores = pd.DataFrame(filas)
    errores.to_csv(TAB / "01_curvas_errores.csv", index=False)

    por_fold = (errores.groupby(["modelo", "fold"])["err_abs"].mean()
                .unstack("fold").round(3))
    por_fold.to_csv(TAB / "01_curvas_por_fold.csv")
    print("\nMAE por fold:")
    print(por_fold.to_string())

    # ECDF del error absoluto
    umbrales = np.round(np.linspace(0.02, 2.0, 100), 3)
    ecdf = []
    for nombre, g in errores.groupby("modelo"):
        e = g["err_abs"].to_numpy()
        for u in umbrales:
            ecdf.append({"modelo": nombre, "umbral_kw": float(u),
                         "cobertura_%": float((e <= u).mean() * 100)})
    ecdf = pd.DataFrame(ecdf)
    ecdf.to_csv(TAB / "01_curvas_ecdf.csv", index=False)

    # MAE por horizonte
    hor = (errores.groupby(["modelo", "horizonte"])["err_abs"].mean()
           .reset_index().rename(columns={"err_abs": "mae_kw"}))
    hor.to_csv(TAB / "01_curvas_horizonte.csv", index=False)

    print("\nMAE global por modelo:")
    print(errores.groupby("modelo")["err_abs"].mean().sort_values().round(3).to_string())

    # figura
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for nombre, g in ecdf.groupby("modelo"):
        axes[0].plot(g["umbral_kw"], g["cobertura_%"], lw=2,
                     color=COLORES.get(nombre), label=NOMBRES.get(nombre, nombre))
    axes[0].set_xlabel("Error absoluto (kW)")
    axes[0].set_ylabel("% de horas dentro del error")
    axes[0].set_title("Distribución acumulada del error — 5 folds", fontsize=11, fontweight="bold")
    axes[0].grid(color="#e5e7eb", linewidth=0.8)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_axisbelow(True)

    for nombre, g in hor.groupby("modelo"):
        axes[1].plot(g["horizonte"], g["mae_kw"], lw=2, marker="o", ms=3,
                     color=COLORES.get(nombre), label=NOMBRES.get(nombre, nombre))
    axes[1].set_xlabel("Horizonte (h)")
    axes[1].set_ylabel("MAE (kW)")
    axes[1].set_title("Error por horizonte — 5 folds", fontsize=11, fontweight="bold")
    axes[1].set_xticks([1, 6, 12, 18, 24])
    axes[1].grid(color="#e5e7eb", linewidth=0.8)
    axes[1].set_axisbelow(True)

    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG / "10_comparacion_modelos.png", dpi=200, facecolor="white")
    fig.savefig(FIG / "10_comparacion_modelos.svg", facecolor="white")
    print("Figura guardada en", FIG / "10_comparacion_modelos.png")


if __name__ == "__main__":
    main()
