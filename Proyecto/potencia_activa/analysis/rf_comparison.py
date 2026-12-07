"""Comparación de Random Forest contra los modelos ya seleccionados.

Reutiliza el dataset, las features y los folds de `model_selection_corrected`
para que la comparación sea exactamente la misma partición temporal.

Candidatos nuevos:
  - rf_residuo        : el RF podado que ya estaba en la selección (control)
  - rf_residuo_prof   : RF sin límite de profundidad, hoja 5
  - rf_directo        : RF que predice y directamente, sin climatología

Referencias recalculadas en la misma corrida: clim48 y gbm_res_actual.
El resto de los modelos se leen de la tabla guardada de la selección.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import model_selection_corrected as ms  # noqa: E402

TAB = ROOT / "reports" / "tables"
FEATURES = ms.FEATURES
df = ms.df
blocks = ms.blocks

NUEVOS = ["rf_residuo", "rf_residuo_prof", "rf_directo"]


def main():
    results = []
    for k in range(1, 6):
        train_days = set().union(*blocks[:k])
        test_days = set(blocks[k])
        tr = df[df.origin_day.isin(train_days)].copy()
        te = df[df.origin_day.isin(test_days)].copy()
        if len(te) == 0:
            continue

        c48 = tr.groupby(["target_hour", "target_weekend"])["y"].mean()
        fb = float(tr["y"].mean())
        tr["clim48"] = [c48.get((a, b), fb) for a, b in zip(tr.target_hour, tr.target_weekend)]
        te["clim48"] = [c48.get((a, b), fb) for a, b in zip(te.target_hour, te.target_weekend)]
        tr["resid"] = tr["y"] - tr["clim48"]
        te["resid"] = te["y"] - te["clim48"]

        def add(name, pred, t0):
            results.append({
                "fold": k, "modelo": name,
                "MAE": mean_absolute_error(te.y, pred),
                "RMSE": mean_squared_error(te.y, pred) ** 0.5,
                "segundos": time.time() - t0,
            })

        t0 = time.time()
        add("clim48", te["clim48"].values, t0)

        t0 = time.time()
        gbm = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.03, max_iter=150,
            l2_regularization=10.0, min_samples_leaf=30, random_state=0)
        gbm.fit(tr[FEATURES], tr["resid"])
        add("gbm_res_actual", te["clim48"].values + gbm.predict(te[FEATURES]), t0)

        candidatos = [
            ("rf_residuo", dict(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                max_features=0.6, n_jobs=-1, random_state=0), "resid"),
            ("rf_residuo_prof", dict(n_estimators=500, max_depth=None, min_samples_leaf=5,
                                     max_features=0.5, n_jobs=-1, random_state=0), "resid"),
            ("rf_directo", dict(n_estimators=500, max_depth=None, min_samples_leaf=5,
                                max_features=0.5, n_jobs=-1, random_state=0), "y"),
        ]
        for name, params, target in candidatos:
            t0 = time.time()
            model = RandomForestRegressor(**params)
            model.fit(tr[FEATURES], tr[target])
            pred = model.predict(te[FEATURES])
            if target == "resid":
                pred = te["clim48"].values + pred
            add(name, pred, t0)

        print(f"fold {k} listo")

    nuevo = pd.DataFrame(results)

    prev = pd.read_csv(TAB / "01_seleccion_modelos_corregido.csv")
    prev = prev[~prev["modelo"].isin(NUEVOS + ["clim48", "gbm_res_actual"])]
    todo = pd.concat([prev, nuevo], ignore_index=True)
    todo.to_csv(TAB / "01_rf_comparacion.csv", index=False)

    piv = todo.pivot(index="fold", columns="modelo", values="MAE")
    summ = todo.groupby("modelo").agg(
        MAE_mediana=("MAE", "median"),
        MAE_media=("MAE", "mean"),
        RMSE_mediana=("RMSE", "median"),
    ).sort_values("MAE_mediana")

    print("\nMAE por fold (todos los modelos):")
    print(piv.round(3).to_string())
    print("\nResumen (5 folds):")
    print(summ.round(3).to_string())

    print("\nHoldout (fold 5), de mejor a peor:")
    print(piv.loc[5].round(3).sort_values().to_string())

    print("\nRandom Forest vs GBM residual (MAE por fold):")
    comp = pd.DataFrame({
        "rf_residuo": piv["rf_residuo"],
        "rf_residuo_prof": piv["rf_residuo_prof"],
        "rf_directo": piv["rf_directo"],
        "gbm_res_actual": piv["gbm_res_actual"],
    })
    comp["rf_prof - gbm"] = comp["rf_residuo_prof"] - comp["gbm_res_actual"]
    print(comp.round(3).to_string())
    print("\nDiferencia media rf_residuo_prof - gbm_res_actual:",
          round(float(comp["rf_prof - gbm"].mean()), 4), "kW")

    print("\nRandom Forest vs climatología (MAE por fold):")
    comp2 = pd.DataFrame({
        "rf_residuo_prof": piv["rf_residuo_prof"],
        "clim48": piv["clim48"],
    })
    comp2["rf - clim"] = comp2["rf_residuo_prof"] - comp2["clim48"]
    print(comp2.round(3).to_string())
    print("\nDiferencia media rf_residuo_prof - clim48:",
          round(float(comp2["rf - clim"].mean()), 4), "kW")


if __name__ == "__main__":
    main()
