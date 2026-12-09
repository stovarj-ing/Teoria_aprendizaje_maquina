"""¿La ocupación de las salas mejora el pronóstico de 24 h?

`data/recursos/horarios_s1_lelect.csv` trae una tabla horaria de ocupación:
salas programadas, oficinas activas y un índice total. Es determinista y se
conoce de antemano, así que se puede usar como feature sin fuga temporal.

Se comparan, en los mismos 5 folds:
  - híbrido (climatología + GBM) sin ocupación
  - híbrido con ocupación
  - un modelo que usa solo la ocupación
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import model_selection_corrected as ms  # noqa: E402
from calendar_co import is_holiday  # noqa: E402

TZ = "America/Bogota"
OCUP = ROOT / "data" / "recursos" / "horarios_s1_lelect.csv"
TAB = ROOT / "reports" / "tables"
FEATS_OCUP = ["ocupacion_total_s1", "salas_s1_programadas", "oficinas_activas"]


def load_ocup() -> pd.DataFrame:
    o = pd.read_csv(OCUP)
    o["ts"] = pd.to_datetime(o["ts_local"]).dt.tz_localize(TZ)
    o = o.set_index("ts").sort_index()
    return o[["es_festivo", "es_fin_semana", "s1_101_activa", "s1_202_activa",
              "s1_113_activa", "sala_maquinas_activa", "salas_s1_programadas",
              "oficinas_activas", "ocupacion_total_s1", "actividades"]]


def main():
    df = ms.df.copy()
    df["feriado"] = [int(is_holiday(t.date())) for t in df["target"]]
    o = load_ocup()
    df = df.merge(o[FEATS_OCUP + ["actividades"]], left_on="target", right_index=True, how="left")

    faltan = int(df[FEATS_OCUP].isna().any(axis=1).sum())
    print(f"Filas: {len(df):,} | sin ocupación: {faltan}")

    # ---------------------------------------------------------------- descriptivo
    r = df["y"].corr(df["ocupacion_total_s1"])
    rho = df["y"].corr(df["ocupacion_total_s1"], method="spearman")
    print(f"\nCorrelación ocupación vs potencia: r = {r:.3f} | rho = {rho:.3f}")

    por_hora = df.groupby("target_hour").apply(
        lambda g: g["y"].corr(g["ocupacion_total_s1"]), include_groups=False)
    print(f"Correlación dentro de cada hora: media {por_hora.mean():.3f} "
          f"(min {por_hora.min():.3f}, max {por_hora.max():.3f})")

    # ---------------------------------------------------------------- folds
    res = []
    for k in range(1, 6):
        train_days = set().union(*ms.blocks[:k])
        test_days = set(ms.blocks[k])
        tr = df[df.origin_day.isin(train_days)].dropna(subset=FEATS_OCUP + ["y"]).copy()
        te = df[df.origin_day.isin(test_days)].dropna(subset=FEATS_OCUP + ["y"]).copy()
        if len(te) == 0:
            continue

        tr["weekend_prod"] = ((tr["target_dow"] >= 5) | (tr["feriado"] == 1)).astype(int)
        te["weekend_prod"] = ((te["target_dow"] >= 5) | (te["feriado"] == 1)).astype(int)
        c48 = tr.groupby(["target_hour", "weekend_prod"])["y"].mean()
        fb = float(tr["y"].mean())
        tr["clim"] = [c48.get((a, b), fb) for a, b in zip(tr.target_hour, tr.weekend_prod)]
        te["clim"] = [c48.get((a, b), fb) for a, b in zip(te.target_hour, te.weekend_prod)]
        tr["resid"] = tr["y"] - tr["clim"]

        def gbm(cols):
            m = HistGradientBoostingRegressor(
                max_depth=3, learning_rate=0.03, max_iter=150,
                l2_regularization=10.0, min_samples_leaf=30, random_state=0)
            m.fit(tr[cols], tr["resid"])
            pred = te["clim"].values + m.predict(te[cols])
            return (mean_absolute_error(te.y, pred),
                    mean_squared_error(te.y, pred) ** 0.5)

        base = gbm(ms.FEATURES)
        con = gbm(ms.FEATURES + FEATS_OCUP)

        ridge = Ridge(alpha=1.0)
        ridge.fit(tr[FEATS_OCUP], tr["y"])
        sola = ridge.predict(te[FEATS_OCUP])

        # regresión de la potencia sobre ocupación + hora (sin climatología)
        hora = pd.get_dummies(tr["target_hour"], prefix="h")
        hora_te = pd.get_dummies(te["target_hour"], prefix="h").reindex(columns=hora.columns, fill_value=0)
        X = pd.concat([tr[FEATS_OCUP].reset_index(drop=True), hora.reset_index(drop=True)], axis=1)
        Xte = pd.concat([te[FEATS_OCUP].reset_index(drop=True), hora_te.reset_index(drop=True)], axis=1)
        ridge_h = Ridge(alpha=1.0).fit(X, tr["y"])
        ocup_hora = ridge_h.predict(Xte)

        res.append({
            "fold": k,
            "hibrido": base[0], "hibrido_ocup": con[0],
            "rmse_hib": base[1], "rmse_hib_ocup": con[1],
            "solo_ocupacion": mean_absolute_error(te.y, sola),
            "ocupacion_hora": mean_absolute_error(te.y, ocup_hora),
        })
        print(f"fold {k} listo")

    r = pd.DataFrame(res).set_index("fold")
    r.to_csv(TAB / "01_ocupacion_modelo.csv")
    print("\nMAE por fold (kW):")
    print(r[["hibrido", "hibrido_ocup", "solo_ocupacion", "ocupacion_hora"]].round(3).to_string())
    print("\nResumen:")
    print(r[["hibrido", "hibrido_ocup", "solo_ocupacion", "ocupacion_hora"]]
          .agg(["median", "mean"]).round(3).to_string())
    print(f"\nDelta mediana (con - sin): "
          f"{r['hibrido_ocup'].median() - r['hibrido'].median():+.4f} kW")
    print(f"Delta media   (con - sin): "
          f"{r['hibrido_ocup'].mean() - r['hibrido'].mean():+.4f} kW")


if __name__ == "__main__":
    main()
