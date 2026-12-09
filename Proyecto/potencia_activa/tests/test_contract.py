"""Tests de contrato del proyecto.

Verifican lo que no puede romperse sin que nos enteremos: la forma del
pronóstico, la regla de feriado, los números de referencia y el mensaje del
bot. No son tests de rendimiento: son un candado.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alerts import build_report, daily_table, format_message, load_series, thresholds  # noqa: E402
from forecast import forecast_day, forecast_holiday, summary_forecast  # noqa: E402

TZ = "America/Bogota"
HOURLY = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
SIMULADA = ROOT / "data" / "processed" / "potencia_horaria_simulada.csv"
BUNDLE = ROOT / "models" / "pronostico_24h_corregido.joblib"


@pytest.fixture(scope="session")
def serie():
    h = pd.read_csv(HOURLY, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    return h["P"].sort_index()


@pytest.fixture(scope="session")
def bundle():
    return joblib.load(BUNDLE)


# --------------------------------------------------------------------------
# Datos y modelo
# --------------------------------------------------------------------------

def test_serie_corregida(serie):
    valid = serie.dropna()
    assert int(valid.size) == 814
    assert valid.index.max() == pd.Timestamp("2026-11-30 09:00", tz=TZ)
    assert valid.index.min() == pd.Timestamp("2026-10-06 15:00", tz=TZ)


def test_bundle_completo(bundle):
    for clave in ("clim", "fallback", "gbm_res", "features", "tipo",
                  "ocup_clim", "usa_ocupacion"):
        assert clave in bundle, f"falta {clave} en el bundle"
    assert len(bundle["clim"]) == 48
    assert "hibrido" in bundle["tipo"]
    assert bundle["usa_ocupacion"] is True
    for f in ("ocupacion_total_s1", "salas_s1_programadas", "oficinas_activas"):
        assert f in bundle["features"]


def test_ocupacion_cambia_el_pronostico(serie, bundle):
    import occupancy

    hist = serie.loc[:"2026-11-17 23:00"].dropna()
    fc = forecast_day(hist, bundle)
    sched = occupancy.load_schedule().reindex(fc["target"])[occupancy.FEATURES]
    sched_sin = sched.copy()
    sched_sin["ocupacion_total_s1"] = 0.0
    sched_sin["salas_s1_programadas"] = 0.0
    sched_sin["oficinas_activas"] = 0.0

    fc_sin = forecast_day(hist, bundle, ocupacion=sched_sin)
    assert not np.allclose(fc["P_hat"].values, fc_sin["P_hat"].values)


def test_forecast_day_24_horas(serie, bundle):
    hist = serie.loc[:"2026-11-28 23:00"].dropna()
    fc = forecast_day(hist, bundle)

    assert len(fc) == 24
    for col in ("target", "P_hat", "P_clim", "resid_hat", "feriado", "hora",
                "sigma", "lower", "upper"):
        assert col in fc.columns
    assert fc["target"].min() == pd.Timestamp("2026-11-29 00:00", tz=TZ)
    assert fc["target"].max() == pd.Timestamp("2026-11-29 23:00", tz=TZ)
    assert not fc["feriado"].any()
    assert fc["P_hat"].notna().all()
    assert (fc["lower"] < fc["P_hat"]).all()
    assert (fc["P_hat"] < fc["upper"]).all()


def test_banda_por_hora_no_es_plana(bundle):
    sigma = bundle["sigma_h"]
    assert sigma.index.min() == 0 and sigma.index.max() == 23
    assert sigma.loc[3] < sigma.loc[17], "la noche debe tener menos error que el pico"


def test_forecast_day_exige_historia(serie, bundle):
    with pytest.raises(ValueError):
        forecast_day(serie.dropna().head(10), bundle)


def test_regla_feriado_anula_residuo(bundle):
    fc = forecast_holiday("2026-12-08", bundle)

    assert len(fc) == 24
    assert fc["feriado"].all()
    assert (fc["resid_hat"] == 0).all()
    assert np.allclose(fc["P_hat"].values, fc["P_clim"].values)


def test_feriado_8_diciembre(bundle):
    s = summary_forecast(forecast_holiday("2026-12-08", bundle))

    assert abs(s["energia_kwh"] - 263.3) < 1.0
    assert abs(s["pico_kw"] - 11.10) < 0.1
    assert pd.Timestamp(s["hora_pico"]).hour == 10


def test_feriado_16_noviembre(serie, bundle):
    fc = forecast_holiday("2026-11-16", bundle)
    real = serie.loc["2026-11-16":"2026-11-16 23:00"].dropna()

    assert len(real) == 24
    err = summary_forecast(fc)["energia_kwh"] - real.sum()
    mae = float(np.mean(np.abs(fc.set_index("target")["P_hat"].reindex(real.index) - real)))
    assert abs(err) < 1.0
    assert mae < 0.1


# --------------------------------------------------------------------------
# Alertas
# --------------------------------------------------------------------------

def test_alerta_feriado():
    p, sim = load_series()
    daily = daily_table(p.loc[~sim])
    bundle = joblib.load(BUNDLE)

    report = build_report(pd.Timestamp("2026-12-08", tz=TZ), p, sim, bundle, daily)
    msg = format_message(report)

    assert report["nivel"] == "feriado"
    assert "Inmaculada" in msg
    assert "263.3" in msg
    assert "Recomendaciones (documentos oficiales)" in msg
    assert "UPME" in msg


def test_rag_indice():
    from rag.retrieve import load_chunks

    chunks = load_chunks()
    assert len(chunks) > 100
    assert all(c["url"].startswith("http") and c["pagina"] > 0 for c in chunks[:50])


def test_rag_recomendaciones():
    from rag.suggest import recomendaciones

    hits = recomendaciones({"tipo": "laboral", "nivel": "critica", "motivos": []}, k=3)
    assert len(hits) == 3
    paginas = set()
    for h in hits:
        assert h["institucion"]
        assert h["pagina"] > 0
        assert h["url"].startswith("http")
        assert len(h["texto"]) >= 30
        paginas.add((h["url"], h["pagina"]))
    assert len(paginas) == 3, "las recomendaciones deben venir de páginas distintas"


def test_alerta_dia_normal():
    p, sim = load_series()
    daily = daily_table(p.loc[~sim])
    bundle = joblib.load(BUNDLE)

    report = build_report(pd.Timestamp("2026-11-29", tz=TZ), p, sim, bundle, daily)
    msg = format_message(report)

    assert report["nivel"] in ("sin_alerta", "info")
    assert "Real del día" in msg


def test_umbrales_por_tipo():
    p, sim = load_series()
    daily = daily_table(p.loc[~sim])
    th = thresholds(daily)

    assert {"laboral", "sab", "dom", "feriado"} <= set(th)
    assert th["feriado"]["energia_max"] >= th["sab"]["energia_max"] - 1e-6


# --------------------------------------------------------------------------
# Serie simulada
# --------------------------------------------------------------------------

def test_serie_de_trabajo_y_respaldo():
    if not SIMULADA.exists():
        pytest.skip("no hay serie completada")

    trabajo = pd.read_csv(SIMULADA, index_col=0)
    trabajo.index = pd.to_datetime(trabajo.index, utc=True).tz_convert(TZ)
    assert "sintetico" not in trabajo.columns
    assert trabajo.index.max() == pd.Timestamp("2026-12-07 23:00", tz=TZ)
    cola = trabajo.loc["2026-11-30 10:00":]
    assert cola["P"].notna().all(), "el tramo rellenado no debe tener huecos"

    respaldo = ROOT / "data" / "processed" / "potencia_horaria_simulada_flag.csv"
    if respaldo.exists():
        b = pd.read_csv(respaldo, index_col=0)
        assert int(b["sintetico"].sum()) == 182

    real = pd.read_csv(HOURLY, index_col=0)
    assert "sintetico" not in real.columns
