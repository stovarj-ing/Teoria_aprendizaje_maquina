"""Ocupación programada de las salas S1, como recurso del modelo.

`data/recursos/horarios_s1_lelect.csv` trae una tabla horaria con las salas
programadas, las oficinas activas y un índice total de ocupación. Es
determinista y se conoce de antemano, así que se puede usar como feature
sin fuga temporal.

Si un instante no está en la tabla (por ejemplo, después del 9-12), se usa
la media histórica por hora y tipo de día que guarda el bundle.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SCHEDULE = ROOT / "data" / "recursos" / "horarios_s1_lelect.csv"
TZ = "America/Bogota"

FEATURES = ["ocupacion_total_s1", "salas_s1_programadas", "oficinas_activas"]


@lru_cache(maxsize=2)
def load_schedule(path: str = str(SCHEDULE)) -> pd.DataFrame:
    o = pd.read_csv(path)
    o["ts"] = pd.to_datetime(o["ts_local"]).dt.tz_localize(TZ)
    o = o.set_index("ts").sort_index()
    return o[FEATURES + ["es_festivo", "es_fin_semana", "actividades"]]


def attach(targets, bundle: dict | None = None, schedule: pd.DataFrame | None = None) -> pd.DataFrame:
    """Features de ocupación para los instantes pedidos, con fallback por hora."""
    targets = pd.DatetimeIndex(targets)
    sched = load_schedule() if schedule is None else schedule
    out = sched.reindex(targets)[FEATURES].astype(float).copy()

    if bundle is not None and "ocup_clim" in bundle:
        clim = bundle["ocup_clim"]
        faltan = out.isna().any(axis=1)
        for ts in targets[faltan]:
            key = (ts.hour, int(ts.dayofweek >= 5))
            if key in clim.index:
                out.loc[ts, FEATURES] = clim.loc[key, FEATURES].values

    return out.fillna(0.0)
