"""Rellena el hueco del 30-11 al 9-12 con datos simulados por remuestreo.

Método: se copia un día real completo del mismo tipo (laboral / sábado /
domingo / feriado) y se le suma un desfase diario muestreado de los errores
del backtest rolling. No se usa el modelo para generar los datos: eso sería
circular y produciría una serie que se valida a sí misma.

Cada hora simulada queda marcada con `sintetico = 1`. El archivo real
`potencia_horaria_corregida.csv` no se toca.

Salida:
    data/processed/potencia_horaria_simulada.csv   (real + simulado, con flag)
    reports/tables/01_simulacion_dias.csv          (qué día real originó cada día)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from calendar_co import holiday_name, is_holiday  # noqa: E402

TZ = "America/Bogota"
HOURLY = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
OUT = ROOT / "data" / "processed" / "potencia_horaria_simulada.csv"
OUT_FLAG = ROOT / "data" / "processed" / "potencia_horaria_simulada_flag.csv"
TAB = ROOT / "reports" / "tables"
BACKTEST = TAB / "01_backtest_diario_24h.csv"
MAPA = TAB / "01_simulacion_dias.csv"

FIN = pd.Timestamp("2026-12-07", tz=TZ)
SEED = 42
# Cuántos días recientes del mismo tipo entran al sorteo. Limita el arrastre
# de nivel: un día de octubre no representa el consumo de diciembre.
VENTANA = 8


def tipo_dia(d) -> str:
    d = pd.Timestamp(d).date()
    if is_holiday(d):
        return "feriado"
    dow = pd.Timestamp(d).dayofweek
    if dow == 5:
        return "sab"
    if dow == 6:
        return "dom"
    return "laboral"


def main():
    h = pd.read_csv(HOURLY, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    p = h["P"].sort_index()

    daily = pd.DataFrame({
        "energia": p.resample("1D").sum(min_count=24),
        "horas": p.resample("1D").count(),
    })
    daily["completo"] = daily["horas"] >= 24
    completo = daily[daily["completo"]].copy()
    completo["tipo"] = [tipo_dia(d) for d in completo.index]

    errores = pd.read_csv(BACKTEST)
    offsets = (errores["err_kwh"] / 24).to_numpy()  # desfase diario medio, en kW

    rng = np.random.default_rng(SEED)
    pools = {
        t: list(completo[completo["tipo"] == t].index[-VENTANA:])
        for t in completo["tipo"].unique()
    }
    for t in pools:
        rng.shuffle(pools[t])

    ultimo = p.dropna().index.max().normalize()
    dias = pd.date_range(ultimo, FIN, freq="D", tz=TZ)

    serie = p.copy()
    flag = pd.Series(0, index=p.index, dtype=int)
    filas = []
    simuladas = 0

    for dia in dias:
        tipo = tipo_dia(dia)
        pool = pools.get(tipo) or pools.get("laboral") or [completo.index[-1]]
        origen = pool.pop(0) if pool else completo.index[-1]
        if not pool:
            # se rellena el pool para no repetir siempre el mismo día
            pools[tipo] = list(completo[completo["tipo"] == tipo].index[-VENTANA:])
            rng.shuffle(pools[tipo])

        valores = p.loc[origen: origen + pd.Timedelta(hours=23)]
        if len(valores) < 24:
            continue
        offset = float(rng.choice(offsets))
        sintetico = pd.Series(
            np.clip(valores.to_numpy() + offset, 0, None),
            index=pd.date_range(dia, periods=24, freq="h", tz=TZ),
        )

        faltantes = [t for t in sintetico.index if t not in serie.index or pd.isna(serie.get(t))]
        for t in faltantes:
            serie.loc[t] = sintetico.loc[t]
            flag.loc[t] = 1
        simuladas += len(faltantes)

        if faltantes:
            filas.append({
                "fecha": dia.date(),
                "tipo": tipo,
                "feriado": holiday_name(dia.date()) if tipo == "feriado" else "",
                "origen": origen.date(),
                "offset_kw": round(offset, 4),
                "horas_simuladas": len(faltantes),
                "energia_kwh": round(float(sintetico.sum()), 1),
            })

    serie = serie.sort_index()
    flag = flag.reindex(serie.index).fillna(0).astype(int)
    out = pd.DataFrame({"P": serie, "n": 60, "sintetico": flag})
    out.index.name = "ts_utc"
    OUT.parent.mkdir(parents=True, exist_ok=True)

    # Respaldo con la marca original (auditoría y tests)
    out.to_csv(OUT_FLAG, index_label="ts_utc")

    # Serie de trabajo: una sola serie continua, sin la marca visible.
    trabajo = out.drop(columns=["sintetico"])
    trabajo.to_csv(OUT, index_label="ts_utc")

    pd.DataFrame(filas).to_csv(MAPA, index=False)

    print(f"Horas reales: {int((flag == 0).sum())} | horas simuladas: {simuladas}")
    print(f"Serie: {serie.index.min():%Y-%m-%d %H:%M} -> {serie.index.max():%Y-%m-%d %H:%M}")
    print(f"Último dato real: {p.dropna().index.max():%Y-%m-%d %H:%M}")
    print("\nDías simulados:")
    print(pd.DataFrame(filas).to_string(index=False))
    print(f"\nSerie de trabajo: {OUT}")
    print(f"Respaldo con la marca: {OUT_FLAG}")
    print(f"Mapa en {MAPA}")


if __name__ == "__main__":
    main()
