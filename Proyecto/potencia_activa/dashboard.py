"""Dashboard interactivo del pronóstico de potencia activa.

Ejecutar desde la carpeta del proyecto:

    streamlit run dashboard.py

Muestra las curvas del modelo de 24 h, la validación histórica y las métricas
del pronóstico.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calendar_co import day_type, holiday_name, is_holiday  # noqa: E402
from forecast import forecast_day, forecast_holiday, summary_forecast  # noqa: E402

TZ = "America/Bogota"
HOURLY_REAL = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
HOURLY_SIM = ROOT / "data" / "processed" / "potencia_horaria_simulada.csv"
HOURLY = HOURLY_SIM if HOURLY_SIM.exists() else HOURLY_REAL
BUNDLE = ROOT / "models" / "pronostico_24h_corregido.joblib"
BACKTEST = ROOT / "reports" / "tables" / "01_backtest_diario_24h.csv"
CLIMA_CORR = ROOT / "reports" / "tables" / "01_clima_correlaciones_horarias.csv"
CLIMA_MODELO = ROOT / "reports" / "tables" / "01_clima_modelo.csv"
FERIADO_EFECTO = ROOT / "reports" / "tables" / "01_feriado_efecto.csv"
BENCHMARK = ROOT / "reports" / "tables" / "01_benchmark_modelos.csv"
LOSS_ACC = ROOT / "reports" / "tables" / "01_loss_accuracy.csv"
CURVAS_ECDF = ROOT / "reports" / "tables" / "01_curvas_ecdf.csv"
CURVAS_HOR = ROOT / "reports" / "tables" / "01_curvas_horizonte.csv"
CURVAS_FOLD = ROOT / "reports" / "tables" / "01_curvas_por_fold.csv"

COLORES_MODELO = {
    "clim48": "#94a3b8", "hibrido": "#2563eb", "rf_directo": "#2e8b57",
    "xgb_directo": "#d9822b", "xgb_residuo": "#6a4c93", "rf_residuo": "#dc2626",
}
NOMBRES_MODELO = {
    "clim48": "Climatología", "hibrido": "Híbrido (usado)",
    "rf_directo": "RF directo", "xgb_directo": "XGBoost directo",
    "xgb_residuo": "XGBoost residual", "rf_residuo": "RF residual",
}
IMPORTANCIA_FIG = ROOT / "reports" / "figures" / "06_interpretabilidad.png"
IMPORTANCIA_BUNDLE = ROOT / "reports" / "tables" / "01_importancia_bundle.csv"
IMPORTANCIA_BUNDLE_FIG = ROOT / "reports" / "figures" / "09_importancia_bundle.png"
INDICE = ROOT / "reports" / "tables" / "01_indice_consumo.csv"
INDICE_FIG = ROOT / "reports" / "figures" / "07_indice_consumo.png"
EXOGENAS = ROOT / "reports" / "tables" / "01_exogenas_comparacion.csv"
OCUPACION_FIG = ROOT / "reports" / "figures" / "08_ocupacion.png"
# Logotipo UNAL recoloreado para el tema del panel (fuente: Wikimedia Commons).
LOGO_UNAL = ROOT / "assets" / "unal_logotipo_purple.svg"

NOMBRES_CLIMA = {
    "apparent_temperature": "Temp. aparente",
    "soil_temperature_0_to_7cm": "Temp. suelo (0-7 cm)",
    "dew_point_2m": "Punto de rocío",
    "cloud_cover_mid": "Nubosidad media",
    "temperature_2m": "Temperatura",
    "soil_moisture_0_to_7cm": "Humedad suelo (0-7 cm)",
    "cloud_cover_high": "Nubosidad alta",
    "sunshine_duration": "Horas de sol",
    "shortwave_radiation": "Radiación solar",
    "wind_speed_10m": "Viento",
    "wind_gusts_10m": "Ráfagas",
    "relative_humidity_2m": "Humedad relativa",
    "pressure_msl": "Presión",
    "precipitation": "Lluvia",
    "cloud_cover": "Nubosidad total",
    "cloud_cover_low": "Nubosidad baja",
    "direct_radiation": "Radiación directa",
    "diffuse_radiation": "Radiación difusa",
    "direct_normal_irradiance": "Radiación normal directa",
    "surface_pressure": "Presión superficial",
    "wind_direction_10m": "Dirección del viento",
    "et0_fao_evapotranspiration": "Evapotranspiración",
    "vapour_pressure_deficit": "Déficit de presión de vapor",
    "boundary_layer_height": "Altura capa límite",
}

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

C_FC = "#4f46e5"
C_CLIM = "#94a3b8"
C_REAL = "#0f172a"
C_BAND = "rgba(79, 70, 229, 0.12)"
C_HOL = "#f59e0b"
C_ALERT = "#e11d48"
C_OK = "#059669"
C_LINE = "#e5eaf2"
C_MUTED = "#64748b"
TEMPLATE = "plotly_white"
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


# --------------------------------------------------------------------------
# Carga de datos y modelos
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_hourly(path: str = str(HOURLY)) -> pd.DataFrame:
    h = pd.read_csv(path, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    if "sintetico" not in h.columns:
        h["sintetico"] = 0
    h["sintetico"] = h["sintetico"].fillna(0).astype(int)
    return h.sort_index()


@st.cache_data(show_spinner=False)
def load_daily(path: str = str(HOURLY)) -> pd.DataFrame:
    """Resumen diario mínimo: energía, horas válidas, día completo y si es simulado."""
    h = load_hourly(path)
    g = h["P"]
    daily = pd.DataFrame({
        "energia_kwh": g.resample("1D").sum(min_count=1),
        "horas_validas": g.resample("1D").count(),
        "simulado": h["sintetico"].resample("1D").max().astype(bool),
    })
    daily["completo"] = daily["horas_validas"] >= 24
    return daily


@st.cache_resource(show_spinner=False)
def load_bundle_24h(path: str = str(BUNDLE)) -> dict:
    return joblib.load(path)


@st.cache_data(show_spinner="Calculando la banda de error horaria...")
def hourly_stats(path: str = str(HOURLY), model_path: str = str(BUNDLE)) -> dict:
    """Error horario fuera de muestra, día por día, para la banda del gráfico.

    Se pronostica cada día completo usando solo la historia anterior, que es
    el mismo protocolo del backtest rolling. No se reutiliza el día objetivo.
    """
    h = load_hourly(path)
    h = h[h["sintetico"] == 0]
    bundle = joblib.load(model_path)
    p = h["P"].dropna()
    days = pd.Series(p.index).dt.normalize().drop_duplicates().sort_values()
    errs: list[float] = []
    for d in days:
        act = h["P"].loc[d:d + pd.Timedelta(hours=23)].dropna()
        if len(act) < 24:
            continue
        hist = h["P"].loc[:d - pd.Timedelta(hours=1)].dropna()
        if len(hist) < 24:
            continue
        fc = forecast_day(hist, bundle).set_index("target")["P_hat"]
        aligned = fc.reindex(act.index).dropna()
        if len(aligned) < 24:
            continue
        errs.extend((act.loc[aligned.index] - aligned).tolist())
    e = np.asarray(errs, dtype=float)
    if e.size == 0:
        return {"sigma": 0.2, "mae": 0.15, "n": 0}
    return {
        "sigma": float(np.std(e, ddof=1)),
        "mae": float(np.mean(np.abs(e))),
        "n": int(e.size),
    }


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------

def midnight(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(TZ)
    return ts.tz_convert(TZ).normalize()


def tipo_dia(value) -> str:
    d = pd.Timestamp(value).date()
    if is_holiday(d):
        return f"feriado · {holiday_name(d)}"
    return DIAS[pd.Timestamp(value).dayofweek]


def layout(fig: go.Figure, y_title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        template=TEMPLATE,
        height=height,
        margin=dict(l=54, r=20, t=26, b=16),
        bargap=0.28,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            bgcolor="rgba(0,0,0,0)",
            traceorder="normal",
            font=dict(size=11, color=C_MUTED),
        ),
        hovermode="x unified",
        yaxis_title=y_title,
        xaxis_title=None,
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor=C_LINE,
            font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=C_REAL),
        ),
        colorway=[C_FC, C_CLIM, C_REAL, C_HOL, C_OK, C_ALERT],
    )
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linecolor=C_LINE,
        ticks="outside",
        tickcolor="#cbd5e1",
        tickfont=dict(size=11, color=C_MUTED),
    )
    fig.update_yaxes(
        gridcolor="rgba(15, 23, 42, 0.06)",
        zeroline=False,
        tickfont=dict(size=11, color=C_MUTED),
    )
    return fig


def chart(fig: go.Figure) -> None:
    """Dibuja un gráfico con el estilo visual del panel."""
    st.plotly_chart(
        fig,
        theme=None,
        config=PLOTLY_CONFIG,
        use_container_width=True,
    )


def fig_24h(hist: pd.Series, fc: pd.DataFrame,
            sim: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["upper"], mode="lines",
        line=dict(width=0), hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["lower"], mode="lines",
        fill="tonexty", fillcolor=C_BAND, line=dict(width=0),
        name="Banda 80 %", hoverinfo="skip",
    ))
    if len(hist):
        mask = sim.reindex(hist.index).fillna(False).astype(bool) if sim is not None else pd.Series(False, index=hist.index)
        real = hist[~mask]
        sint = hist[mask]
        if len(real):
            fig.add_trace(go.Scatter(
                x=real.index, y=real.values, name="Histórico",
                line=dict(color=C_REAL, width=2), mode="lines",
            ))
        if len(sint):
            fig.add_trace(go.Scatter(
                x=sint.index, y=sint.values, name="Simulado",
                line=dict(color=C_HOL, width=2, dash="dot"), mode="lines",
            ))
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["P_hat"], name="Pronóstico",
        line=dict(color=C_FC, width=2.6), mode="lines",
    ))
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["P_clim"], name="Climatología",
        line=dict(color=C_CLIM, width=1.6, dash="dot"), mode="lines",
    ))
    if bool(fc["feriado"].any()):
        fig.add_vrect(
            x0=fc["target"].min(), x1=fc["target"].max(),
            fillcolor=C_HOL, opacity=0.08, line_width=0, layer="below",
        )
    if len(hist):
        fig.add_vline(x=hist.index.max(), line_dash="dash", line_color="#94a3b8", line_width=1)
    fig = layout(fig, "Potencia activa (kW)")
    fig.update_layout(hovermode="x")
    fig.update_xaxes(tickformat="%d-%m", hoverformat="%d-%m %H:%M")
    return fig


def fig_backtest(df: pd.DataFrame) -> go.Figure:
    etiquetas = df["fecha"].dt.strftime("%d-%m")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=etiquetas, y=df["real_kwh"], name="Real",
        marker=dict(color="#dbe3ee", cornerradius=5),
        hovertemplate="%{x}<br>Real %{y:,.1f} kWh<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=etiquetas, y=df["pred_kwh"], name="Pronóstico",
        mode="lines+markers", line=dict(color=C_FC, width=2.4),
        marker=dict(size=7, color=C_FC, line=dict(width=1.5, color="#ffffff")),
        hovertemplate="%{x}<br>Pronóstico %{y:,.1f} kWh<extra></extra>",
    ))
    fer = df[df["feriado"].astype(bool)]
    if len(fer):
        fig.add_trace(go.Scatter(
            x=fer["fecha"].dt.strftime("%d-%m"), y=fer["real_kwh"], name="Feriado",
            mode="markers",
            marker=dict(color=C_HOL, size=15, symbol="star", line=dict(width=1.5, color="#ffffff")),
            hovertemplate="%{x} · feriado<extra></extra>",
        ))
    fig = layout(fig, "Energía diaria (kWh)", height=430)
    fig.update_xaxes(type="category")
    fig.update_yaxes(rangemode="tozero")
    return fig


def fig_error(df: pd.DataFrame) -> go.Figure:
    etiquetas = df["fecha"].dt.strftime("%d-%m")
    colors = [C_ALERT if v < 0 else C_FC for v in df["err_kwh"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=etiquetas, y=df["err_kwh"], marker=dict(color=colors, cornerradius=4),
        name="Error", hovertemplate="%{x}<br>Error %{y:+.2f} kWh<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="#94a3b8", line_width=1)
    fig = layout(fig, "Error (kWh)", height=300)
    fig.update_xaxes(type="category")
    return fig


def fig_scatter(df: pd.DataFrame) -> go.Figure:
    lo = float(min(df["real_kwh"].min(), df["pred_kwh"].min()))
    hi = float(max(df["real_kwh"].max(), df["pred_kwh"].max()))
    pad = (hi - lo) * 0.06
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[lo - pad, hi + pad], y=[lo - pad, hi + pad], mode="lines",
        line=dict(color="#94a3b8", dash="dash", width=1.2), name="Ideal",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=df["real_kwh"], y=df["pred_kwh"], mode="markers", name="Día",
        marker=dict(color=C_FC, size=9, opacity=0.85, line=dict(width=1.2, color="white")),
        hovertemplate="Real %{x:,.1f}<br>Pred %{y:,.1f} kWh<extra></extra>",
    ))
    fig = layout(fig, "Pronóstico (kWh)", height=430)
    fig.update_xaxes(title_text="Real (kWh)")
    return fig


def fig_clima(corr: pd.DataFrame) -> go.Figure:
    d = corr.reindex(corr["r"].abs().sort_values(ascending=False).index).head(10).iloc[::-1].copy()
    d["nombre"] = d["variable"].map(NOMBRES_CLIMA).fillna(d["variable"])
    fig = go.Figure(go.Bar(
        x=d["r"], y=d["nombre"], orientation="h",
        marker=dict(color=C_FC, cornerradius=5),
        text=[f"{v:.2f}" for v in d["r"]], textposition="outside",
        textfont=dict(size=10.5, color=C_MUTED),
        customdata=d["rho"],
        hovertemplate="%{y}<br>r = %{x:.2f}<br>Spearman = %{customdata:.2f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#64748b", line_width=1)
    fig = layout(fig, "Correlación con la potencia horaria", height=480)
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(title_text=None)
    fig.update_xaxes(range=[0, 0.72], title_text="Correlación de Pearson (r)")
    return fig


def fig_feriado(fer: pd.DataFrame) -> go.Figure:
    orden = ["laboral", "fin de semana", "feriado"]
    d = fer.set_index("tipo").reindex([t for t in orden if t in set(fer["tipo"])])
    etiquetas = [f"{str(t).capitalize()} ({int(n)})" for t, n in zip(d.index, d["count"])]
    colores = {"laboral": C_FC, "fin de semana": C_CLIM, "feriado": C_HOL}
    fig = go.Figure(go.Bar(
        x=etiquetas, y=d["mean"],
        marker=dict(color=[colores.get(t, C_FC) for t in d.index], cornerradius=5),
        text=[f"{v:.1f}" for v in d["mean"]], textposition="outside",
        textfont=dict(size=11, color=C_MUTED),
        hovertemplate="%{x}<br>%{y:.1f} kWh<extra></extra>"))
    fig = layout(fig, "Energía media diaria (kWh)", height=440)
    fig.update_yaxes(rangemode="tozero", title_text=None)
    return fig


def tabla_24h(fc: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "Hora": fc["target"].dt.strftime("%H:%M"),
        "Pronóstico (kW)": fc["P_hat"],
        "Climatología (kW)": fc["P_clim"],
        "Residuo GBM (kW)": fc["resid_hat"],
        "Feriado": np.where(fc["feriado"], "sí", "no"),
    })
    return out


def tarjeta_datos(h: pd.DataFrame, daily: pd.DataFrame) -> None:
    validos = h["P"].dropna()
    completos = daily[daily["completo"]]
    c1, c2, c3, c4 = st.columns(4, gap="small")
    c1.metric("Serie desde", validos.index.min().strftime("%d-%m-%Y"))
    c2.metric("Último dato", validos.index.max().strftime("%d-%m-%Y"))
    c3.metric("Días completos", f"{len(completos)}")
    c4.metric("Horas válidas", f"{len(validos):,}".replace(",", "."))


# --------------------------------------------------------------------------
# Aplicación
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="Pronóstico de potencia activa",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  :root {
    --ink: #0f172a;
    --muted: #64748b;
    --line: #e5eaf2;
    --surface: #ffffff;
    --primary: #4f46e5;
  }

  html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
  }

  .stApp,
  .stApp p,
  .stApp label,
  .stApp li,
  .stApp button,
  .stApp input,
  .stApp textarea,
  .stApp select,
  [data-testid="stMarkdownContainer"],
  [data-testid="stMetricLabel"],
  [data-testid="stMetricValue"],
  [data-testid="stTab"] {
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
  }

  .stApp {
    background:
      radial-gradient(1100px 460px at 8% -12%, rgba(79, 70, 229, .10), transparent 62%),
      radial-gradient(900px 420px at 100% 0%, rgba(13, 148, 136, .07), transparent 58%),
      #f6f8fc;
  }

  [data-testid="stAppDeployButton"] { display: none; }

  .block-container {
    padding-top: 1.15rem;
    padding-bottom: 3rem;
    padding-left: 2rem;
    padding-right: 2rem;
    max-width: 1380px;
  }

  /* Hero */
  .hero {
    position: relative;
    overflow: hidden;
    padding: 30px 34px 26px;
    border-radius: 24px;
    color: #fff;
    background: linear-gradient(135deg, #0b1220 0%, #1e1b4b 52%, #312e81 100%);
    box-shadow: 0 24px 60px -28px rgba(30, 27, 75, .65);
    margin-bottom: 1.25rem;
  }
  .hero::after {
    content: "";
    position: absolute;
    inset: -40% -10% auto auto;
    width: 520px;
    height: 520px;
    background: radial-gradient(circle, rgba(129, 140, 248, .35), transparent 62%);
    pointer-events: none;
  }
  .hero-eyebrow {
    position: relative;
    text-transform: uppercase;
    letter-spacing: .18em;
    font-size: .68rem;
    font-weight: 700;
    color: #c7d2fe;
  }
  .hero h1 {
    position: relative;
    margin: .38rem 0 .42rem;
    font-size: clamp(1.7rem, 2.6vw, 2.35rem);
    line-height: 1.08;
    letter-spacing: -.035em;
    font-weight: 800;
    color: #fff !important;
  }
  .hero p {
    position: relative;
    margin: 0;
    max-width: 820px;
    color: #cbd5e1;
    font-size: .95rem;
    line-height: 1.55;
  }
  .hero-top {
    position: relative;
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 12px;
  }
  .hero-logo {
    display: block;
    width: 62px;
    height: 62px;
    flex: 0 0 auto;
    filter: drop-shadow(0 8px 20px rgba(0, 0, 0, .28));
  }
  .hero-sub {
    margin-top: 3px;
    color: #a5b4fc;
    font-size: .78rem;
    letter-spacing: .02em;
  }
  @media (max-width: 600px) {
    .hero { padding: 22px 22px 20px; }
    .hero-logo { width: 50px; height: 50px; }
    .hero-sub { font-size: .72rem; }
  }
  .chips {
    position: relative;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 18px;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 11px;
    border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, .16);
    background: rgba(255, 255, 255, .07);
    color: #e2e8f0;
    font-size: .73rem;
    font-weight: 500;
    backdrop-filter: blur(4px);
  }
  .chip-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #34d399;
    box-shadow: 0 0 0 3px rgba(52, 211, 153, .16);
  }

  /* KPI cards */
  [data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-top: 3px solid var(--primary);
    border-radius: 16px;
    padding: 14px 16px 13px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
    transition: transform .16s ease, box-shadow .16s ease;
  }
  [data-testid="stMetric"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 28px -12px rgba(15, 23, 42, .18);
  }
  [data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    text-transform: uppercase;
    letter-spacing: .07em;
    font-size: .68rem !important;
    font-weight: 700 !important;
  }
  [data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
    font-size: .68rem !important;
    font-weight: 700 !important;
    letter-spacing: .04em;
    line-height: 1.25;
  }
  [data-testid="stMetricValue"] {
    color: var(--ink) !important;
    font-weight: 700 !important;
    font-size: 1.62rem !important;
    letter-spacing: -.03em;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }
  [data-testid="stMetricValue"] p {
    color: inherit !important;
    font-size: inherit !important;
    font-weight: inherit !important;
    letter-spacing: inherit;
  }
  [data-testid="stMetricLabel"] .stMarkdownEllipsis,
  [data-testid="stMetricLabel"] .stMarkdownEllipsis p {
    white-space: normal;
    overflow: visible;
    text-overflow: clip;
  }
  [data-testid="stMetricValue"] .stMarkdownEllipsis,
  [data-testid="stMetricValue"] .stMarkdownEllipsis p {
    white-space: nowrap;
    overflow: visible;
    text-overflow: clip;
  }
  [data-testid="stMetricDelta"] { font-weight: 600; }

  @media (max-width: 1400px) {
    [data-testid="stMetric"] {
      padding: 11px 12px 10px;
      min-height: 100px;
    }
    [data-testid="stMetricValue"] { font-size: 1.3rem !important; }
    [data-testid="stMetricLabel"] {
      font-size: .56rem !important;
      letter-spacing: .03em;
    }
    [data-testid="stMetricLabel"] p {
      font-size: .56rem !important;
      letter-spacing: .02em;
    }
  }

  /* Tabs */
  [data-testid="stTabs"] div[role="tablist"] {
    display: inline-flex;
    width: fit-content !important;
    max-width: 100%;
    flex: 0 1 auto;
    gap: 4px;
    background: #eef2f8;
    padding: 5px;
    border-radius: 13px;
    border: 1px solid var(--line);
  }
  [data-testid="stTab"] {
    border-radius: 9px;
    padding: 8px 16px;
    font-weight: 600;
    color: #475569;
    cursor: pointer;
    transition: background .15s ease, color .15s ease;
  }
  [data-testid="stTab"]:hover { background: rgba(255, 255, 255, .65); }
  [data-testid="stTab"][aria-selected="true"] {
    background: #fff;
    color: #1e1b4b;
    box-shadow: 0 1px 4px rgba(15, 23, 42, .14);
  }
  [data-testid="stTab"] .react-aria-SelectionIndicator { display: none; }

  /* Cards for charts, tables and images */
  [data-testid="stPlotlyChart"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 10px 12px 4px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
  }
  [data-testid="stDataFrame"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 6px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
  }
  [data-testid="stImage"] img {
    border-radius: 16px;
    border: 1px solid var(--line);
    box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #fbfcff 0%, #f3f6fb 100%);
    border-right: 1px solid var(--line);
  }
  [data-testid="stSidebar"] .block-container { padding-top: 2rem; }
  [data-testid="stSidebar"] h2 { font-size: 1.05rem; letter-spacing: -.01em; }
  .side-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 2px 14px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 16px;
  }
  .side-brand-icon {
    display: grid;
    place-items: center;
    width: 38px;
    height: 38px;
    border-radius: 12px;
    background: linear-gradient(135deg, #4f46e5, #0d9488);
    color: #fff;
    font-size: 18px;
    box-shadow: 0 6px 16px -8px rgba(79, 70, 229, .6);
  }
  .side-brand strong {
    display: block;
    font-size: .93rem;
    color: var(--ink);
    letter-spacing: -.01em;
  }
  .side-brand small { color: var(--muted); font-size: .72rem; }

  /* Headings */
  h2 {
    font-size: 1.28rem !important;
    letter-spacing: -.025em !important;
    margin-top: .25rem;
  }
  h3 { font-size: 1.06rem !important; letter-spacing: -.015em !important; }
  h2::before {
    content: "";
    display: inline-block;
    width: 6px;
    height: 17px;
    margin-right: 10px;
    border-radius: 4px;
    background: linear-gradient(180deg, #6366f1, #0d9488);
    vertical-align: -2px;
  }

  /* Alerts, expanders, buttons */
  [data-testid="stAlert"], [data-testid="stAlertContainer"] {
    border-radius: 14px;
    border: 1px solid var(--line);
  }
  [data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
  }
  .stDownloadButton button, .stButton button {
    border-radius: 10px;
    border: 1px solid #dbe3ee;
    font-weight: 600;
    box-shadow: 0 1px 2px rgba(15, 23, 42, .05);
  }
  .stDownloadButton button:hover, .stButton button:hover {
    border-color: #c7d2fe;
    box-shadow: 0 6px 18px -8px rgba(79, 70, 229, .35);
  }
  hr { border-color: var(--line) !important; }
  [data-testid="stCaptionContainer"] { color: var(--muted); }
</style>
    """,
    unsafe_allow_html=True,
)

h = load_hourly()
daily = load_daily()
bundle = load_bundle_24h()
stats = hourly_stats()

sim_h = int((h["sintetico"] == 1).sum())
real_h = h.loc[h["sintetico"] == 0, "P"].dropna()
last_real = real_h.index.max()
valid_days = daily[daily["completo"]].index
first_day = valid_days.min().date()
last_day = valid_days.max().date()
last_data = h["P"].dropna().index.max()
default_target = (pd.Timestamp(last_day) + pd.Timedelta(days=1)).date()

logo_html = ""
if LOGO_UNAL.exists():
    logo_b64 = base64.b64encode(LOGO_UNAL.read_bytes()).decode("ascii")
    logo_html = (
        f'<img class="hero-logo" src="data:image/svg+xml;base64,{logo_b64}" '
        'alt="Universidad Nacional de Colombia">'
    )

st.markdown(
    f"""
<div class="hero">
  <div class="hero-top">
    {logo_html}
    <div>
      <div class="hero-eyebrow">Universidad Nacional de Colombia · Sede Manizales</div>
      <div class="hero-sub">Panel de planificación · Edificio S1</div>
    </div>
  </div>
  <h1>Pronóstico de potencia activa</h1>
  <p>Híbrido climatología + GBM del residuo con ocupación programada.</p>
  <div class="chips">
    <span class="chip"><span class="chip-dot"></span>Modelo híbrido</span>
    <span class="chip">Ocupación programada</span>
    <span class="chip">Banda de error rolling</span>
  </div>
</div>
    """,
    unsafe_allow_html=True,
)

tarjeta_datos(h, daily)
st.caption(
    f"Último dato: {last_data:%d-%m-%Y %H:%M} · "
    "zona horaria America/Bogota · energía en kWh, potencia en kW"
)
if sim_h:
    sim_ini = h.loc[h["sintetico"] == 1].index.min()
    sim_fin = h.loc[h["sintetico"] == 1].index.max()
    st.warning(
        f"La serie incluye **{sim_h} horas simuladas** ({sim_ini:%d-%m %H:%M} al "
        f"{sim_fin:%d-%m %H:%M}). No son mediciones: completan el hueco para que las "
        "curvas no queden cortadas. No se usan para validar.",
        icon="🧪",
    )
st.divider()

# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.markdown(
        """
<div class="side-brand">
  <span class="side-brand-icon">⚡</span>
  <div>
    <strong>Potencia activa</strong>
    <small>Panel de planificación</small>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.header("Parámetros")
    fecha = st.date_input(
        "Fecha a pronosticar",
        value=default_target,
        min_value=first_day,
        max_value=pd.Timestamp("2027-12-31").date(),
        help=(
            "Para días con datos se usa la historia hasta la medianoche anterior. "
            "Para un feriado se aplica el perfil de fin de semana, que es la regla del modelo."
        ),
    )
    objetivo = midnight(fecha)

    st.markdown(f"**Tipo de día:** {tipo_dia(fecha)}")
    if is_holiday(fecha):
        st.info(
            "Feriado: el modelo usa la celda de fin de semana de la climatología "
            "y anula el residuo del GBM en las 24 horas.",
            icon="🎉",
        )

    st.divider()
    st.subheader("Modelo")
    st.markdown(
        "- **Modelo:** híbrido climatología + GBM del residuo + ocupación\n"
        "- **Banda horaria:** error rolling fuera de muestra\n"
        "- **Unidad:** kW en las curvas, kWh en la energía diaria"
    )
    with st.expander("Métricas de referencia"):
        st.markdown(
            f"- MAE horario: **{stats['mae']:.3f} kW** ({stats['n']} horas)\n"
            "- Backtest diario: mediana **1,18 kWh (0,43 %)**\n"
            "- Feriado 16-11: **0,43 kWh (0,16 %)**"
        )
    with st.expander("Alcance y límites"):
        st.markdown(
            "Es una herramienta de **planificación**, no de operación crítica. "
            "El pico no está garantizado, la regla de feriado es un prior y no un "
            "aprendizaje, y la serie cubre pocos días. Toda decisión debe ir con "
            "margen y revisión humana."
        )

# ---------------------------------------------------------------- Pestañas
tab_24, tab_val, tab_analisis, tab_modelo = st.tabs(
    ["Pronóstico 24 h", "Validación", "Análisis", "Modelo"]
)

# ================================================================ 24 h
with tab_24:
    if is_holiday(fecha):
        fc = forecast_holiday(objetivo, bundle)
        origen_txt = "perfil de feriado (climatología de fin de semana)"
    else:
        hist = h["P"].loc[: objetivo - pd.Timedelta(hours=1)].dropna()
        if len(hist) < 24:
            st.error(
                f"No hay 24 horas de historia antes del {fecha:%d-%m-%Y}. "
                "Elegí una fecha posterior al inicio de la serie."
            )
            st.stop()
        fc = forecast_day(hist, bundle)
        origen_txt = f"historia hasta {hist.index.max():%d-%m-%Y %H:%M}"

    resumen = summary_forecast(fc)
    primera = fc["target"].min()
    ultima = fc["target"].max()
    alineado = bool(primera.hour == 0 and primera.date() == objetivo.date())

    if not alineado:
        st.info(
            f"La serie termina el {last_data:%d-%m-%Y %H:%M}. La ventana de 24 h corre "
            "desde ahí y no cubre el día calendario completo. Para ver un día completo "
            f"elegí una fecha con datos hasta la medianoche anterior (por ejemplo el "
            f"{last_day:%d-%m-%Y}).",
            icon="ℹ️",
        )

    # Real observado en las mismas horas del pronóstico, solo si está medido.
    sub = h.reindex(fc["target"])
    act = sub.loc[sub["sintetico"] == 0, "P"].dropna()
    tiene_real = len(act) >= 24
    real_energy = float(act.sum()) if tiene_real else None

    lbl_energia = "Energía del día" if alineado else "Energía · 24 h móviles"
    lbl_pico = "Pico esperado" if alineado else "Pico · 24 h móviles"

    c1, c2, c3, c4 = st.columns(4, gap="small")
    c1.metric(lbl_energia, f"{resumen['energia_kwh']:.1f} kWh")
    c2.metric(lbl_pico, f"{resumen['pico_kw']:.2f} kW")
    c3.metric("Hora del pico", pd.Timestamp(resumen["hora_pico"]).strftime("%H:%M"))
    if tiene_real:
        err = resumen["energia_kwh"] - real_energy
        c4.metric(
            "Real observado", f"{real_energy:.1f} kWh",
            delta=f"{err:+.2f} kWh",
            delta_color="inverse",
        )
    else:
        sig_pico = float(fc.loc[fc["P_hat"].idxmax(), "sigma"])
        c4.metric(
            "Banda en el pico", f"±{1.2816 * sig_pico:.2f} kW",
            help="σ de la hora del pico. A la noche la banda es más angosta.",
        )

    st.caption(f"Origen: {origen_txt}. Ventana: {primera:%d-%m %H:%M} → {ultima:%d-%m %H:%M}.")

    hist_plot = h["P"].loc[: primera - pd.Timedelta(hours=1)].dropna().tail(72)
    brecha = primera - last_data
    if brecha > pd.Timedelta(hours=36):
        hist_plot = hist_plot.iloc[0:0]
        st.caption(
            f"No hay datos entre el {last_data:%d-%m-%Y %H:%M} y el inicio del pronóstico. "
            "Se muestra solo la curva proyectada, calculada con la climatología."
        )
    fig = fig_24h(hist_plot, fc,
                  h.loc[hist_plot.index, "sintetico"] if len(hist_plot) else None)
    if tiene_real:
        fig.add_trace(go.Scatter(
            x=act.index, y=act.values, name="Real",
            mode="lines+markers", line=dict(color=C_OK, width=2), marker=dict(size=5),
        ))
    chart(fig)

    if is_holiday(fecha):
        st.caption(
            "Regla de feriado: `residuo = 0` y `perfil = c(hora, fin de semana)`. "
            "Sin la regla, el GBM aplicaría el patrón laboral y sobreestimaría el día."
        )

    st.subheader("Perfil horario")
    st.dataframe(
        tabla_24h(fc), hide_index=True, height=420,
        column_config={
            "Pronóstico (kW)": st.column_config.NumberColumn(format="%.3f"),
            "Climatología (kW)": st.column_config.NumberColumn(format="%.3f"),
            "Residuo GBM (kW)": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Resumen")
        filas = [
            (lbl_energia, f"**{resumen['energia_kwh']:.1f} kWh**"),
            ("Pico", f"**{resumen['pico_kw']:.2f} kW**"),
            ("Hora del pico", f"**{pd.Timestamp(resumen['hora_pico']).strftime('%H:%M')}**"),
            ("Mínimo", f"{fc['P_hat'].min():.2f} kW"),
            ("Media horaria", f"{fc['P_hat'].mean():.2f} kW"),
            ("Horas en feriado", f"{int(fc['feriado'].sum())}"),
        ]
        if tiene_real:
            filas.append(("Error vs real", f"{err:+.2f} kWh ({err / real_energy * 100:+.2f} %)"))
        st.markdown(
            "| Concepto | Valor |\n|---|---:|\n"
            + "\n".join(f"| {k} | {v} |" for k, v in filas)
        )
        if tiene_real:
            mae = float(np.mean(np.abs(act.values - fc.set_index("target")["P_hat"].reindex(act.index).values)))
            st.markdown(f"**Error horario observado:** {mae:.3f} kW")
    with right:
        st.subheader("Exportar")
        st.download_button(
            "Descargar perfil (CSV)",
            tabla_24h(fc).to_csv(index=False).encode("utf-8"),
            file_name=f"pronostico_24h_{objetivo:%Y-%m-%d}.csv",
            mime="text/csv",
        )
        st.caption("CSV con las 24 horas: pronóstico, climatología y residuo.")

    with st.expander("📚 Recomendaciones (documentos oficiales)"):
        try:
            from rag.suggest import recomendaciones

            hits = recomendaciones(
                {"tipo": "feriado" if is_holiday(fecha) else "laboral",
                 "nivel": "info", "motivos": []},
                k=3,
            )
            if hits:
                for i, hit in enumerate(hits, 1):
                    st.markdown(
                        f"{i}. {hit['texto']} — "
                        f"[{hit['institucion']}, p. {hit['pagina']}]({hit['url']})"
                    )
                st.caption(
                    "Cada recomendación viene de un documento oficial indexado en `rag/`. "
                    "El enlace abre la fuente en la página citada; el texto es extractivo."
                )
            else:
                st.caption("Sin coincidencias en los documentos para este día.")
        except FileNotFoundError:
            st.caption("Corré `python -m rag.ingest` para construir el índice de documentos.")

# ================================================================ Validación
with tab_val:
    st.subheader("Backtest rolling día por día")
    if not BACKTEST.exists():
        st.warning("No se encontró la tabla de backtest. Corré `analysis/backtest_daily_rolling.py`.")
    else:
        bt = pd.read_csv(BACKTEST)
        bt["fecha"] = pd.to_datetime(bt["fecha"])
        err = bt["pred_kwh"] - bt["real_kwh"]
        ape = (err.abs() / bt["real_kwh"] * 100)

        c1, c2, c3, c4 = st.columns(4, gap="small")
        c1.metric("Días evaluados", len(bt))
        c2.metric("Error mediano", f"{err.abs().median():.2f} kWh", f"{ape.median():.2f} %")
        c3.metric("Error medio", f"{err.abs().mean():.2f} kWh", f"{ape.mean():.2f} %")
        c4.metric("MAE horario", f"{bt['mae_kw'].mean():.3f} kW")

        chart(fig_backtest(bt))

        left, right = st.columns([1.4, 1])
        with left:
            st.subheader("Error diario")
            chart(fig_error(bt))
        with right:
            st.subheader("Pronóstico vs real")
            chart(fig_scatter(bt))

        peor = bt.loc[err.abs().idxmax()]
        st.caption(
            f"Peor día: {peor['fecha']:%d-%m-%Y} con {err.loc[err.abs().idxmax()]:+.2f} kWh "
            f"({ape.loc[err.abs().idxmax()]:.2f} %). Cada día se pronostica desde la medianoche "
            "anterior: las features salen solo de información pasada. El modelo es el bundle "
            "final, así que esto simula el despliegue; la validación estricta fuera de muestra "
            "son los 5 folds (mediana 0,214 kW)."
        )

# ================================================================ Análisis
with tab_analisis:
    st.subheader("Variables exógenas: qué mueve el consumo")
    st.caption(
        "Clima del campus (Open-Meteo, La Nubia) y feriados, medidos sobre la serie corregida. "
        "La correlación del clima es directa, sin ajustar por la hora."
    )

    faltan = [p.name for p in (CLIMA_CORR, FERIADO_EFECTO, CLIMA_MODELO) if not p.exists()]
    if faltan:
        st.warning(
            "Faltan tablas de análisis: " + ", ".join(faltan) + ". "
            "Corré `python analysis/exogenous_weather.py`."
        )
    else:
        corr = pd.read_csv(CLIMA_CORR)
        fer = pd.read_csv(FERIADO_EFECTO)
        cm = pd.read_csv(CLIMA_MODELO)

        st.markdown("**Una sola variable: índice de consumo esperado**")
        st.caption(
            "hora × tipo de día + clima, con validación cruzada por día. "
            "Es la descripción del comportamiento, no un modelo de pronóstico."
        )
        if INDICE.exists():
            idx = pd.read_csv(INDICE)
            r_idx = float(idx["P"].corr(idx["ICE"]))
            r2_idx = r_idx ** 2
            r2_sin = float(idx["P"].corr(idx["ICE_sin_clima"]) ** 2)
            cc1, cc2, cc3 = st.columns(3, gap="small")
            cc1.metric("r del índice", f"{r_idx:.3f}")
            cc2.metric("Varianza explicada", f"{r2_idx * 100:.1f} %")
            cc3.metric(
                "Aporte del clima", f"{(r2_idx - r2_sin) * 100:+.1f} pp",
                help="Puntos porcentuales de varianza que agrega el clima al índice.",
            )
            if INDICE_FIG.exists():
                st.image(str(INDICE_FIG), width="stretch")
        else:
            st.info("Corré `python analysis/consumption_index.py` para generar el índice.")

        st.divider()

        st.markdown("**Ocupación: el driver del consumo**")
        if not EXOGENAS.exists():
            st.info("Corré `python analysis/occupancy_analysis.py` para generar la comparación.")
        else:
            exo = pd.read_csv(EXOGENAS)
            oc = exo[exo["fuente"] == "ocupacion"].sort_values("r", ascending=False)
            cl = exo[exo["fuente"] == "clima"].sort_values("r", ascending=False)
            cc1, cc2, cc3 = st.columns(3, gap="small")
            cc1.metric(
                "Ocupación · r", f"{oc['r'].max():.2f}",
                help=f"{oc.iloc[0]['variable']}: correlación con la potencia horaria.",
            )
            cc2.metric(
                "Dentro de la misma hora", f"{oc['r_dentro_hora'].max():.2f}",
                help="Correlación promedio comparando solo horas iguales. El clima cae a ~0,01.",
            )
            cc3.metric(
                "Clima · r máx.", f"{cl['r'].max():.2f}",
                help=f"{cl.iloc[0]['variable']}: el mejor del clima, sin el control por hora.",
            )
            if OCUPACION_FIG.exists():
                st.image(str(OCUPACION_FIG), width="stretch")
            st.dataframe(
                exo[["variable", "fuente", "r", "rho", "r_dentro_hora"]].round(3),
                hide_index=True, height=340,
                column_config={
                    "r": st.column_config.NumberColumn("r", format="%.3f"),
                    "rho": st.column_config.NumberColumn("rho", format="%.3f"),
                    "r_dentro_hora": st.column_config.NumberColumn("r misma hora", format="%.3f"),
                },
            )
            st.caption(
                "La ocupación sobrevive al control por hora; el clima no. Es el driver, no un proxy."
            )

        st.divider()

        fila_max = corr.loc[corr["r"].abs().idxmax()]
        crudo = float(fila_max["r"])
        rho_max = float(fila_max["rho"])
        nombre_max = NOMBRES_CLIMA.get(fila_max["variable"], fila_max["variable"])
        fila_fer = fer[fer["tipo"] == "feriado"].iloc[0]
        piv = cm.pivot(index="fold", columns="conjunto", values="MAE_hibrido")
        d_clima = float(piv["con_clima"].median() - piv["sin_clima"].median())

        c1, c2, c3, c4 = st.columns(4, gap="small")
        c1.metric(
            "r del clima", f"{crudo:.2f}",
            help=f"{nombre_max}: correlación de Pearson con la potencia horaria.",
        )
        c2.metric(
            "Spearman", f"{rho_max:.2f}",
            help=f"{nombre_max}: correlación de rangos, robusta a no linealidad.",
        )
        c3.metric(
            "Feriado", f"{fila_fer['dif_vs_laboral']:+.1f} kWh",
            delta=f"{fila_fer['dif_%']:+.1f} %", delta_color="off",
            help="Diferencia de energía media diaria contra un día laboral.",
        )
        c4.metric(
            "Clima en MAE", f"{d_clima:+.3f} kW",
            help="Mediana de 5 folds del híbrido: con clima menos sin clima. Positivo = empeora.",
        )

        left, right = st.columns([1.35, 1])
        with left:
            st.markdown("**Correlación del clima con el consumo horario**")
            chart(fig_clima(corr))
            st.caption("Correlación directa, sin ajustar por la hora. El hover muestra el Spearman.")
        with right:
            st.markdown("**Energía media por tipo de día**")
            chart(fig_feriado(fer))
            st.caption("El feriado es indistinguible de un fin de semana.")

        st.markdown(
            f"- La variable más correlacionada es **{nombre_max}**: r = **{crudo:.2f}** "
            f"(Spearman {rho_max:.2f}).\n"
            f"- El feriado vale **{fila_fer['dif_vs_laboral']:+.1f} kWh/día ({fila_fer['dif_%']:+.1f} %)**, "
            "mucho más que cualquier variable climática.\n"
            f"- El clima **describe** el comportamiento, pero no mejora el MAE del híbrido "
            f"(**{d_clima:+.3f} kW**): se usa para explicar, no para pronosticar."
        )

        st.divider()
        st.subheader("Comparación de modelos")
        if not BENCHMARK.exists():
            st.info("Corré `python analysis/model_benchmark.py` para generar la comparación.")
        else:
            b = pd.read_csv(BENCHMARK)
            bpiv = b.pivot(index="fold", columns="modelo", values="MAE")
            resumen = pd.DataFrame({
                "MAE mediana": bpiv.median(),
                "MAE media": bpiv.mean(),
                "Holdout (fold 5)": bpiv.loc[5],
            }).sort_values("MAE media")
            st.dataframe(
                resumen.round(3), height=310,
                column_config={
                    "MAE mediana": st.column_config.NumberColumn(format="%.3f"),
                    "MAE media": st.column_config.NumberColumn(format="%.3f"),
                    "Holdout (fold 5)": st.column_config.NumberColumn(format="%.3f"),
                },
            )
            st.caption(
                "Los modelos directos ganan mediana y holdout pero se derrumban en el fold del feriado "
                "(0,365–0,393 kW vs 0,121–0,142 de los residuales). Las tres mejores alternativas están "
                "dentro de 0,006 kW."
            )
            st.markdown("**Qué usa el GBM del modelo desplegado**")
            if IMPORTANCIA_BUNDLE.exists():
                imp = pd.read_csv(IMPORTANCIA_BUNDLE).head(10)
                st.dataframe(
                    imp, hide_index=True, height=300,
                    column_config={
                        "aumento_mae_kw": st.column_config.NumberColumn(
                            "Aumento de MAE (kW)", format="%.4f"),
                    },
                )
                if IMPORTANCIA_BUNDLE_FIG.exists():
                    st.image(str(IMPORTANCIA_BUNDLE_FIG), width="stretch")
                st.caption(
                    "El modelo se apoya en la persistencia (`prev_day`, `prev_week`) y en la hora. "
                    "La ocupación es mixta: las oficinas suman, las salas restan porque el calendario "
                    "ya las contiene. El clima no aparece."
                )
            elif IMPORTANCIA_FIG.exists():
                st.image(str(IMPORTANCIA_FIG), width="stretch")

# ================================================================ Modelo
with tab_modelo:
    st.subheader("Cómo funciona el pronóstico")
    st.markdown(
        """
**24 horas (curva horaria).** El modelo separa el patrón repetitivo del desvío del día:

```text
y_hat(h) = c(h, tipo_de_día) + g(x_h)
```

- `c(h, tipo)` es la **climatología**: la media histórica de esa hora para laboral,
  sábado, domingo o feriado. Es el esqueleto de la curva.
- `g(x_h)` es un **gradiente boosting** que corrige con la historia reciente
  (última hora, mismo día anterior, misma hora de la semana pasada, medias móviles)
  y con la hora objetivo codificada de forma cíclica.
- Si el día es **feriado**, `g = 0` y se usa la celda de fin de semana. El edificio
  no tiene ocupación laboral; el GBM no debe inventar un pico de oficina.

**Unidades.** Las curvas están en kW (potencia instantánea media horaria). La
energía diaria es la suma de las 24 horas y se expresa en kWh.
"""
    )

    st.subheader("Resultados de referencia")
    st.markdown(
        f"""
| Prueba | Resultado |
|---|---|
| Selección de 11 modelos (5 folds) | Híbrido GBM: mediana **0,224 kW**, media **0,237**, holdout **0,213** |
| Climatología sola (baseline) | mediana 0,218, holdout 0,198 |
| Backtest rolling diario (24 días) | mediana **1,18 kWh (0,43 %)**, media 1,66 kWh (0,60 %) |
| Feriado 16-11 | **263,34 vs 262,91 kWh** · error 0,43 kWh (0,16 %) |
| Error horario rolling (banda) | MAE **{stats['mae']:.3f} kW** en {stats['n']} horas |
"""
    )

    st.subheader("Loss y exactitud (5 folds)")
    if not LOSS_ACC.exists():
        st.info("Corré `python analysis/loss_accuracy.py` para generar la tabla.")
    else:
        la = pd.read_csv(LOSS_ACC)
        med = la.median()
        st.markdown(
            f"""
| Métrica | Mediana de 5 folds |
|---|---:|
| Loss de entrenamiento (MSE del residuo) | {med['loss_train_mse']:.3f} |
| **Loss fuera de muestra (MSE de la predicción)** | **{med['loss_test_mse']:.3f}** |
| RMSE | {med['rmse_test']:.3f} kW |
| MAE | {med['mae_test']:.3f} kW |
| R² | {med['r2_test']:.3f} |
| MAPE | {med['mape_%']:.2f} % |
"""
        )
        st.caption(
            "El modelo es de regresión: no hay exactitud de clasificación. Se reporta R² "
            "(varianza explicada) y MAPE (error relativo). La exactitud depende de la "
            "tolerancia que se acepte: está abajo. El GBM minimiza el error cuadrático del "
            "residuo; la loss de test es la de la predicción final fuera de muestra."
        )

        st.markdown("**Exactitud por tolerancia**")
        tol = pd.DataFrame({
            "Tolerancia": ["±0,1 kW", "±0,25 kW", "±0,5 kW", "±1,0 kW"],
            "Horas dentro": [med["dentro_0_1_%"], med["dentro_0_25_%"],
                             med["dentro_0_5_%"], med["dentro_1_0_%"]],
        })
        fig = go.Figure(go.Bar(
            x=tol["Tolerancia"], y=tol["Horas dentro"],
            marker=dict(color=["#cbd5e1", "#93c5fd", C_FC, "#1e40af"], cornerradius=4),
            text=[f"{v:.1f} %" for v in tol["Horas dentro"]], textposition="outside",
            hovertemplate="%{x}: %{y:.1f} % de las horas<extra></extra>",
        ))
        fig = layout(fig, "% de horas dentro de la tolerancia", height=340)
        fig.update_yaxes(rangemode="tozero", range=[0, 108])
        fig.update_xaxes(title_text="Tolerancia del error absoluto")
        st.plotly_chart(fig, theme=None)
        st.caption(
            "No hay una exactitud única: depende de cuánto error se tolere. El "
            f"{med['dentro_0_5_%']:.0f} % de las horas queda dentro de medio kW y el "
            f"{med['dentro_1_0_%']:.0f} % dentro de uno. Para la energía del día, el error "
            "mediano es 0,43 %."
        )

    st.subheader("Comparación con otros modelos")
    if not (CURVAS_ECDF.exists() and CURVAS_HOR.exists()):
        st.info("Corré `python analysis/model_curves.py` para generar las curvas.")
    else:
        ecdf = pd.read_csv(CURVAS_ECDF)
        hor = pd.read_csv(CURVAS_HOR)

        fig = go.Figure()
        for modelo, g in ecdf.groupby("modelo"):
            fig.add_trace(go.Scatter(
                x=g["umbral_kw"], y=g["cobertura_%"], mode="lines",
                name=NOMBRES_MODELO.get(modelo, modelo),
                line=dict(color=COLORES_MODELO.get(modelo), width=2.2),
                hovertemplate="%{x:.2f} kW → %{y:.1f} %<extra>" + modelo + "</extra>",
            ))
        fig = layout(fig, "% de horas dentro del error", height=400)
        fig.update_xaxes(title_text="Error absoluto (kW)")
        fig.update_layout(hovermode="x")
        st.plotly_chart(fig, theme=None)
        st.caption(
            "Cada curva dice qué fracción de las horas queda dentro de un error dado: "
            "más arriba y a la izquierda, mejor. Es la distribución completa, no el promedio."
        )

        fig = go.Figure()
        for modelo, g in hor.groupby("modelo"):
            fig.add_trace(go.Scatter(
                x=g["horizonte"], y=g["mae_kw"], mode="lines+markers",
                name=NOMBRES_MODELO.get(modelo, modelo),
                line=dict(color=COLORES_MODELO.get(modelo), width=2.2),
                marker=dict(size=4),
                hovertemplate="h=%{x}<br>MAE %{y:.3f} kW<extra>" + modelo + "</extra>",
            ))
        fig = layout(fig, "MAE (kW)", height=400)
        fig.update_xaxes(title_text="Horizonte (h)", dtick=3)
        st.plotly_chart(fig, theme=None)
        st.caption(
            "Cómo crece el error de 1 h a 24 h. La pendiente importa: un modelo que "
            "arranca bien y se degrada rápido no sirve para el día completo."
        )

        if CURVAS_FOLD.exists():
            pf = pd.read_csv(CURVAS_FOLD, index_col=0)
            pf.index = [NOMBRES_MODELO.get(i, i) for i in pf.index]
            st.dataframe(
                pf.round(3), height=260,
                column_config={c: st.column_config.NumberColumn(format="%.3f") for c in pf.columns},
            )
            st.caption(
                "Con ocupación, los árboles directos quedan por delante en el MAE agrupado. "
                "El híbrido conserva la estructura aditiva (climatología + corrección) y la "
                "regla de feriado; la comparación queda visible para discutirla."
            )
    st.info(
        "La banda usa **σ por hora** (encogida hacia la global) del error rolling: "
        "se achica a la noche y se abre en el pico. Es un 80 % empírico, no un "
        "intervalo garantizado.",
        icon="📐",
    )

st.divider()
st.caption(
    f"Serie corregida por factor de potencia · {len(h['P'].dropna()):,} horas válidas · "
    f"último dato {last_data:%d-%m-%Y %H:%M} · "
    "Modelo de planificación, no de operación crítica."
)
