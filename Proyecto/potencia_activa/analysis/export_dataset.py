"""Exporta el dataset supervisado completo con las features del modelo.

Una fila por (origen, horizonte) con el target y las 27 features que usa el
bundle, más la climatología y el residuo. Sirve para auditar qué entra al
modelo, no para entrenar.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import model_selection_corrected as ms  # noqa: E402
from calendar_co import is_holiday  # noqa: E402
from occupancy import FEATURES as OCUP, load_schedule  # noqa: E402

TAB = ROOT / "reports" / "tables"
BUNDLE = ROOT / "models" / "pronostico_24h_corregido.joblib"

DICCIONARIO = {
    "origin": "hora de origen t0 desde la que se pronostica",
    "target": "hora objetivo t0 + k",
    "origin_day": "día del origen (clave de los folds)",
    "horizon": "horizonte k, de 1 a 24 horas",
    "y": "potencia observada en la hora objetivo (kW), el target",
    "P_origin": "potencia en el origen (kW)",
    "lag1": "potencia 1 h antes del origen",
    "lag24": "potencia 24 h antes del origen",
    "lag168": "potencia 168 h antes del origen",
    "roll3": "media móvil de 3 h hasta el origen",
    "roll6": "media móvil de 6 h hasta el origen",
    "roll24": "media móvil de 24 h hasta el origen",
    "std24": "desviación de las últimas 24 h hasta el origen",
    "prev_day": "potencia en la hora objetivo del día anterior (t0+h-24)",
    "prev_week": "potencia en la hora objetivo de la semana anterior (t0+h-168)",
    "target_hour": "hora del día objetivo (0-23)",
    "target_dow": "día de la semana objetivo (0 lunes - 6 domingo)",
    "target_weekend": "1 si el objetivo es sábado o domingo",
    "origin_hour": "hora del día del origen",
    "origin_dow": "día de la semana del origen",
    "hour_sin1 / hour_cos1": "codificación cíclica de la hora, armónico 1",
    "hour_sin2 / hour_cos2": "codificación cíclica de la hora, armónico 2",
    "hour_sin3 / hour_cos3": "codificación cíclica de la hora, armónico 3",
    "dow_sin / dow_cos": "codificación cíclica del día de la semana",
    "ocupacion_total_s1": "ocupación programada total (salas + oficinas)",
    "salas_s1_programadas": "número de salas con clase programada en esa hora",
    "oficinas_activas": "oficinas activas en esa hora (0 a 4)",
    "feriado": "1 si el objetivo es festivo (informativo; el modelo lo usa en la regla)",
    "weekend_prod": "1 si el objetivo es fin de semana o feriado (celda de climatología)",
    "clim": "climatología de la celda (hora, weekend_prod)",
    "resid": "y − clim, lo que predice el GBM",
}


def main():
    bundle = joblib.load(BUNDLE)
    feats = bundle["features"]

    df = ms.df.copy()
    df["feriado"] = [int(is_holiday(t.date())) for t in df["target"]]
    df = df.merge(load_schedule()[OCUP], left_on="target", right_index=True, how="left")
    df["weekend_prod"] = ((df["target_dow"] >= 5) | (df["feriado"] == 1)).astype(int)

    clim = df.groupby(["target_hour", "weekend_prod"])["y"].mean()
    fb = float(df["y"].mean())
    df["clim"] = [clim.get((a, b), fb) for a, b in zip(df.target_hour, df.weekend_prod)]
    df["resid"] = df["y"] - df["clim"]

    id_cols = ["origin", "target", "origin_day", "horizon", "y"]
    cols = id_cols + [f for f in feats if f not in id_cols] + \
        ["feriado", "weekend_prod", "clim", "resid"]
    cols = list(dict.fromkeys(cols))
    out = df[cols].sort_values(["origin", "horizon"]).reset_index(drop=True)

    path = TAB / "01_dataset_24h.csv"
    out.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S%z")

    filas = []
    for c in cols:
        tipo = "datetime" if c in ("origin", "target") else (
            "date" if c == "origin_day" else "float")
        filas.append({"columna": c, "tipo": tipo,
                      "descripcion": DICCIONARIO.get(c, "")})
    pd.DataFrame(filas).to_csv(TAB / "01_dataset_24h_diccionario.csv", index=False)

    print(f"Filas: {len(out):,} | Columnas: {len(out.columns)}")
    print(f"Features del modelo: {len(feats)} | pares (origen, horizonte): {out.groupby('origin').size().max()}")
    print(f"Guardado en {path} ({path.stat().st_size / 1e6:.2f} MB)")
    print("\nPrimeras columnas:")
    print(out.head(3).iloc[:, :8].to_string(index=False))
    print("\nColumnas:", ", ".join(out.columns))


if __name__ == "__main__":
    main()
