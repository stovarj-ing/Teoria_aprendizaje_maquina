"""Benchmark de modelos de 24 h: híbrido, Random Forest y XGBoost.

Mismos folds que `model_selection_corrected`, misma regla de feriado que el
modelo desplegado (feriado -> celda de fin de semana) y `feriado` como feature
explícita para los modelos de árboles.

Al final: importancia por permutación, importancia nativa y SHAP, para leer
qué está usando cada modelo.
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import model_selection_corrected as ms  # noqa: E402
from calendar_co import is_holiday  # noqa: E402

TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"

df = ms.df.copy()
df["feriado"] = [int(is_holiday(t.date())) for t in df["target"]]
df["weekend_prod"] = ((df["target_dow"] >= 5) | (df["feriado"] == 1)).astype(int)
FEATURES = ms.FEATURES + ["feriado"]


def make_models():
    return {
        "rf_directo": RandomForestRegressor(
            n_estimators=500, max_depth=None, min_samples_leaf=5,
            max_features=0.5, n_jobs=-1, random_state=0),
        "rf_residuo": RandomForestRegressor(
            n_estimators=500, max_depth=None, min_samples_leaf=5,
            max_features=0.5, n_jobs=-1, random_state=0),
        "xgb_directo": xgb.XGBRegressor(
            n_estimators=600, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            min_child_weight=5, random_state=0, n_jobs=-1, tree_method="hist",
            verbosity=0),
        "xgb_directo_reg": xgb.XGBRegressor(
            n_estimators=400, max_depth=3, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0,
            min_child_weight=10, random_state=0, n_jobs=-1, tree_method="hist",
            verbosity=0),
        "xgb_residuo": xgb.XGBRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0,
            min_child_weight=10, random_state=0, n_jobs=-1, tree_method="hist",
            verbosity=0),
        "xgb_residuo_reg": xgb.XGBRegressor(
            n_estimators=200, max_depth=2, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=50.0,
            min_child_weight=20, random_state=0, n_jobs=-1, tree_method="hist",
            verbosity=0),
    }


def main():
    resultados = []
    guardado = {}

    for k in range(1, 6):
        train_days = set().union(*ms.blocks[:k])
        test_days = set(ms.blocks[k])
        tr = df[df.origin_day.isin(train_days)].copy()
        te = df[df.origin_day.isin(test_days)].copy()
        if len(te) == 0:
            continue

        c48 = tr.groupby(["target_hour", "weekend_prod"])["y"].mean()
        fb = float(tr["y"].mean())
        tr["clim"] = [c48.get((a, b), fb) for a, b in zip(tr.target_hour, tr.weekend_prod)]
        te["clim"] = [c48.get((a, b), fb) for a, b in zip(te.target_hour, te.weekend_prod)]
        tr["resid"] = tr["y"] - tr["clim"]

        def add(nombre, pred, t0):
            resultados.append({
                "fold": k, "modelo": nombre,
                "MAE": mean_absolute_error(te.y, pred),
                "RMSE": mean_squared_error(te.y, pred) ** 0.5,
                "segundos": time.time() - t0,
            })

        add("clim48", te["clim"].values, time.time())

        t0 = time.time()
        gbm = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.03, max_iter=150,
            l2_regularization=10.0, min_samples_leaf=30, random_state=0)
        gbm.fit(tr[FEATURES], tr["resid"])
        add("hibrido_gbm", te["clim"].values + gbm.predict(te[FEATURES]), t0)

        modelos = make_models()
        for nombre, modelo in modelos.items():
            t0 = time.time()
            if nombre.endswith("_residuo") or nombre.endswith("_residuo_reg"):
                modelo.fit(tr[FEATURES], tr["resid"])
                pred = te["clim"].values + modelo.predict(te[FEATURES])
            else:
                modelo.fit(tr[FEATURES], tr["y"])
                pred = modelo.predict(te[FEATURES])
            add(nombre, pred, t0)

        if k == 5:
            guardado = {"gbm": gbm, "rf": modelos["rf_directo"],
                        "xgb": modelos["xgb_directo"],
                        "tr": tr, "te": te}
        print(f"fold {k} listo")

    res = pd.DataFrame(resultados)
    res.to_csv(TAB / "01_benchmark_modelos.csv", index=False)

    piv = res.pivot(index="fold", columns="modelo", values="MAE")
    summ = res.groupby("modelo").agg(
        MAE_mediana=("MAE", "median"),
        MAE_media=("MAE", "mean"),
        RMSE_mediana=("RMSE", "median"),
        segundos=("segundos", "mean"),
    ).sort_values("MAE_mediana")

    print("\nMAE por fold:")
    print(piv.round(3).to_string())
    print("\nResumen (5 folds):")
    print(summ.round(3).to_string())
    print("\nHoldout (fold 5):")
    print(piv.loc[5].round(3).sort_values().to_string())

    # ------------------------------------------------ interpretabilidad
    te = guardado["te"]
    tr = guardado["tr"]
    filas = []

    def registrar(nombre, importancias):
        for f, v in zip(FEATURES, importancias):
            filas.append({"modelo": nombre, "feature": f, "importancia": float(v)})

    print("\nCalculando importancias por permutación (fold 5)...")
    for nombre, modelo, target in [
        ("hibrido_gbm", guardado["gbm"], "resid"),
        ("rf_directo", guardado["rf"], "y"),
        ("xgb_directo", guardado["xgb"], "y"),
    ]:
        base = te["clim"].values if nombre == "hibrido_gbm" else None
        if target == "resid":
            def score(m, X, y=None):
                pred = te["clim"].values + m.predict(X)
                return -mean_absolute_error(te.y, pred)
        else:
            def score(m, X, y=None):
                return -mean_absolute_error(te.y, m.predict(X))
        r = permutation_importance(modelo, te[FEATURES], te["y"], scoring=score,
                                   n_repeats=5, random_state=0, n_jobs=-1)
        registrar(nombre, r.importances_mean)

    imp = pd.DataFrame(filas)
    imp.to_csv(TAB / "01_importancia_permutacion.csv", index=False)

    print("\nTop 10 por modelo (permutación, aumento de MAE al barajar):")
    for nombre in imp.modelo.unique():
        sub = imp[imp.modelo == nombre].sort_values("importancia", ascending=False).head(10)
        print(f"\n{nombre}")
        print(sub[["feature", "importancia"]].round(4).to_string(index=False))

    # SHAP sobre XGBoost directo
    print("\nCalculando SHAP (XGBoost directo, fold 5)...")
    muestra = te.sample(n=min(800, len(te)), random_state=0)
    explainer = shap.TreeExplainer(guardado["xgb"])
    sv = explainer.shap_values(muestra[FEATURES])
    shap_abs = pd.DataFrame({
        "feature": FEATURES,
        "shap_medio_abs": np.abs(sv).mean(axis=0),
    }).sort_values("shap_medio_abs", ascending=False)
    shap_abs.to_csv(TAB / "01_shap_xgb.csv", index=False)
    print(shap_abs.head(10).round(4).to_string(index=False))

    # figura: top features por permutación, 3 modelos
    top = (imp.groupby("feature")["importancia"].max()
           .sort_values(ascending=False).head(10).index.tolist())
    orden = top[::-1]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    colores = {"hibrido_gbm": "#6a4c93", "rf_directo": "#2e8b57", "xgb_directo": "#d9822b"}
    ancho = 0.26
    for i, nombre in enumerate(["hibrido_gbm", "rf_directo", "xgb_directo"]):
        sub = imp[imp.modelo == nombre].set_index("feature").reindex(orden)["importancia"]
        ax.barh(np.arange(len(orden)) + (i - 1) * ancho, sub.values, height=ancho,
                label=nombre, color=colores[nombre], edgecolor="white")
    ax.set_yticks(np.arange(len(orden)))
    ax.set_yticklabels(orden, fontsize=9)
    ax.set_xlabel("Aumento de MAE al barajar la feature (kW)", fontsize=9)
    ax.set_title("Importancia por permutación — fold 5", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "06_interpretabilidad.png", dpi=200, facecolor="white")
    fig.savefig(FIG / "06_interpretabilidad.svg", facecolor="white")
    print("\nFigura guardada en", FIG / "06_interpretabilidad.png")


if __name__ == "__main__":
    main()
