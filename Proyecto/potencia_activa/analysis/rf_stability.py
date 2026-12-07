"""Estabilidad del Random Forest directo: semillas y regularización.

El RF directo ganó en mediana y holdout en `rf_comparison.py`. Antes de
declararlo mejor modelo hay que ver si la ventaja sobrevive al cambio de
semilla y a una poda distinta. Mismos folds, mismo dataset.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import model_selection_corrected as ms  # noqa: E402

TAB = ROOT / "reports" / "tables"
FEATURES = ms.FEATURES
df = ms.df
blocks = ms.blocks

CONFIGS = {
    "rf_directo_l5_mf50": dict(n_estimators=500, max_depth=None, min_samples_leaf=5,
                               max_features=0.5),
    "rf_directo_l10_mf33": dict(n_estimators=500, max_depth=None, min_samples_leaf=10,
                                max_features=0.33),
}
SEEDS = [0, 1, 2]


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
        te["clim48"] = [c48.get((a, b), fb) for a, b in zip(te.target_hour, te.target_weekend)]
        results.append({
            "fold": k, "config": "clim48", "seed": -1,
            "MAE": mean_absolute_error(te.y, te["clim48"].values),
            "RMSE": mean_squared_error(te.y, te["clim48"].values) ** 0.5,
        })

        for name, params in CONFIGS.items():
            for seed in SEEDS:
                t0 = time.time()
                model = RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
                model.fit(tr[FEATURES], tr["y"])
                pred = model.predict(te[FEATURES])
                results.append({
                    "fold": k, "config": name, "seed": seed,
                    "MAE": mean_absolute_error(te.y, pred),
                    "RMSE": mean_squared_error(te.y, pred) ** 0.5,
                    "segundos": time.time() - t0,
                })
        print(f"fold {k} listo")

    res = pd.DataFrame(results)
    res.to_csv(TAB / "01_rf_estabilidad.csv", index=False)

    print("\nMAE por fold (media entre semillas, desvío entre semillas):")
    for name in CONFIGS:
        sub = res[res.config == name]
        tabla = sub.groupby("fold")["MAE"].agg(["mean", "std"])
        print(f"\n{name}")
        print(tabla.round(4).to_string())

    print("\nResumen por configuración (media de semillas por fold):")
    filas = []
    for name in ["clim48"] + list(CONFIGS):
        sub = res[res.config == name]
        if name == "clim48":
            mae_fold = sub.set_index("fold")["MAE"]
            rmse_fold = sub.set_index("fold")["RMSE"]
            filas.append({
                "config": name, "MAE_mediana": mae_fold.median(), "MAE_media": mae_fold.mean(),
                "RMSE_mediana": rmse_fold.median(), "fold5": mae_fold.loc[5],
                "std_entre_semillas": 0.0,
            })
        else:
            mae_fold = sub.groupby("fold")["MAE"].mean()
            rmse_fold = sub.groupby("fold")["RMSE"].mean()
            seed_std = sub.groupby("fold")["MAE"].std().mean()
            filas.append({
                "config": name, "MAE_mediana": mae_fold.median(), "MAE_media": mae_fold.mean(),
                "RMSE_mediana": rmse_fold.median(), "fold5": mae_fold.loc[5],
                "std_entre_semillas": seed_std,
            })
    print(pd.DataFrame(filas).round(4).to_string(index=False))

    print("\nGanadores por fold (semilla 0):")
    piv = res[res.seed.isin([-1, 0])].pivot(index="fold", columns="config", values="MAE")
    print(piv.round(3).to_string())
    print("\nConteo de folds donde cada config es la mejor:")
    print((piv.idxmin(axis=1)).value_counts().to_string())


if __name__ == "__main__":
    main()
