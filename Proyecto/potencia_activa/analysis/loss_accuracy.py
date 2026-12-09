"""Loss y exactitud del modelo de 24 h sobre los 5 folds.

El modelo es de regresión: la "exactitud" de clasificación no aplica. Se
reporta la pérdida que minimiza el GBM (error cuadrático sobre el residuo),
la pérdida fuera de muestra de la predicción final, R², MAPE, la exactitud
como 100 - MAPE y el porcentaje de horas con error dentro de ±0,5 kW.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import model_selection_corrected as ms  # noqa: E402
from calendar_co import is_holiday  # noqa: E402
from occupancy import FEATURES as OCUP, load_schedule  # noqa: E402

TAB = ROOT / "reports" / "tables"
BASE = ["horizon", "P_origin", "lag1", "lag24", "lag168",
        "roll3", "roll6", "roll24", "std24",
        "prev_day", "prev_week", "target_hour", "target_dow",
        "target_weekend", "feriado", "origin_hour", "origin_dow",
        "hour_sin1", "hour_cos1", "hour_sin2", "hour_cos2",
        "hour_sin3", "hour_cos3", "dow_sin", "dow_cos"]
FEATS = BASE + OCUP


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

        gbm = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.03, max_iter=150,
            l2_regularization=10.0, min_samples_leaf=30, random_state=0)
        gbm.fit(tr[FEATS], tr["resid"])

        resid_train = tr["resid"].values - gbm.predict(tr[FEATS])
        err = te["y"].values - (te["clim"].values + gbm.predict(te[FEATS]))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((te["y"].values - te["y"].mean()) ** 2))
        mape = float(np.mean(np.abs(err) / te["y"].values) * 100)

        filas.append({
            "fold": k,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "loss_train_mse": float(np.mean(resid_train ** 2)),
            "loss_test_mse": float(np.mean(err ** 2)),
            "rmse_test": float(np.sqrt(np.mean(err ** 2))),
            "mae_test": float(np.mean(np.abs(err))),
            "r2_test": 1 - ss_res / ss_tot,
            "mape_%": mape,
            "dentro_0_1_%": float(np.mean(np.abs(err) <= 0.1) * 100),
            "dentro_0_25_%": float(np.mean(np.abs(err) <= 0.25) * 100),
            "dentro_0_5_%": float(np.mean(np.abs(err) <= 0.5) * 100),
            "dentro_1_0_%": float(np.mean(np.abs(err) <= 1.0) * 100),
        })

    res = pd.DataFrame(filas)
    res.to_csv(TAB / "01_loss_accuracy.csv", index=False)
    print(res.round(4).to_string(index=False))
    cols = ["loss_train_mse", "loss_test_mse", "rmse_test", "mae_test", "r2_test",
            "mape_%", "dentro_0_1_%", "dentro_0_25_%", "dentro_0_5_%", "dentro_1_0_%"]
    print("\nResumen (mediana de 5 folds):")
    print(res[cols].median().round(4).to_string())
    print("\nResumen (media de 5 folds):")
    print(res[cols].mean().round(4).to_string())


if __name__ == "__main__":
    main()
