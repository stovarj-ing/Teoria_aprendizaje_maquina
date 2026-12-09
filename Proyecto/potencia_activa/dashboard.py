"""Dashboard interactivo del pronóstico de potencia activa.

Ejecutar desde la carpeta del proyecto:

    streamlit run dashboard.py

Muestra las curvas del modelo de 24 h, la validación histórica y las métricas
del pronóstico.
"""

from __future__ import annotations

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
IMPORTANCIA_FIG = ROOT / "reports" / "figures" / "06_interpretabilidad.png"
INDICE = ROOT / "reports" / "tables" / "01_indice_consumo.csv"
INDICE_FIG = ROOT / "reports" / "figures" / "07_indice_consumo.png"
EXOGENAS = ROOT / "reports" / "tables" / "01_exogenas_comparacion.csv"
OCUPACION_FIG = ROOT / "reports" / "figures" / "08_ocupacion.png"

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

C_FC = "#2563eb"
C_CLIM = "#94a3b8"
C_REAL = "#0f172a"
C_BAND = "rgba(37, 99, 235, 0.13)"
C_HOL = "#f59e0b"
C_ALERT = "#dc2626"
C_OK = "#059669"
TEMPLATE = "plotly_white"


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
        margin=dict(l=50, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, traceorder="normal"),
        hovermode="x unified",
        yaxis_title=y_title,
        xaxis_title=None,
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#0f172a"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(15, 23, 42, 0.08)")
    return fig


def fig_24h(hist: pd.Series, fc: pd.DataFrame, sigma: float,
            sim: pd.Series | None = None) -> go.Figure:
    band = 1.2816 * sigma  # banda del 80 %
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["P_hat"] + band, mode="lines",
        line=dict(width=0), hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["P_hat"] - band, mode="lines",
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
    return fig


def fig_backtest(df: pd.DataFrame) -> go.Figure:
    etiquetas = df["fecha"].dt.strftime("%d-%m")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=etiquetas, y=df["real_kwh"], name="Real",
        marker=dict(color="#cbd5e1", cornerradius=3),
        hovertemplate="%{x}<br>Real %{y:,.1f} kWh<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=etiquetas, y=df["pred_kwh"], name="Pronóstico",
        mode="lines+markers", line=dict(color=C_FC, width=2.4), marker=dict(size=7),
        hovertemplate="%{x}<br>Pronóstico %{y:,.1f} kWh<extra></extra>",
    ))
    fer = df[df["feriado"].astype(bool)]
    if len(fer):
        fig.add_trace(go.Scatter(
            x=fer["fecha"].dt.strftime("%d-%m"), y=fer["real_kwh"], name="Feriado",
            mode="markers", marker=dict(color=C_HOL, size=15, symbol="star"),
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
        x=etiquetas, y=df["err_kwh"], marker=dict(color=colors, cornerradius=3),
        name="Error", hovertemplate="%{x}<br>Error %{y:+.2f} kWh<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="#64748b", line_width=1)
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
        marker=dict(color=C_FC, size=9, opacity=0.8, line=dict(width=1, color="white")),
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
        marker=dict(color=C_FC, cornerradius=4),
        text=[f"{v:.2f}" for v in d["r"]], textposition="outside",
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
        marker=dict(color=[colores.get(t, C_FC) for t in d.index], cornerradius=4),
        text=[f"{v:.1f}" for v in d["mean"]], textposition="outside",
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
    reales = h.loc[h["sintetico"] == 0, "P"].dropna()
    completos = daily[daily["completo"] & ~daily["simulado"]]
    sim_h = int((h["sintetico"] == 1).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Serie desde", reales.index.min().strftime("%d-%m-%Y"))
    c2.metric("Último real", reales.index.max().strftime("%d-%m-%Y"))
    c3.metric("Días reales", f"{len(completos)}")
    c4.metric("Simuladas", f"{sim_h}")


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
      .block-container {padding-top: 2.4rem; padding-bottom: 2rem; max-width: 1320px;}
      h1 {font-size: 2.15rem !important; line-height: 1.15 !important;}
      [data-testid="stMetricValue"] {font-size: 1.55rem;}
      [data-testid="stMetricLabel"] {text-transform: uppercase; letter-spacing: .04em; font-size: .72rem;}
      h2, h3 {letter-spacing: -0.01em;}
      div[data-testid="stTabs"] button {font-weight: 600;}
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

st.title("⚡ Pronóstico de potencia activa")
st.caption(
    "Edificio 200 · Universidad Nacional de Colombia, sede Manizales · "
    "Híbrido climatología + GBM del residuo con ocupación programada"
)

tarjeta_datos(h, daily)
st.caption(
    f"Último dato real: {last_real:%d-%m-%Y %H:%M} · "
    f"serie disponible hasta {last_data:%d-%m-%Y %H:%M} · "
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
            "- Backtest diario: mediana **1,23 kWh (0,44 %)**\n"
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

    c1, c2, c3, c4 = st.columns(4)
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
        c4.metric("Banda 80 %", f"±{1.2816 * stats['sigma']:.2f} kW")

    st.caption(f"Origen: {origen_txt}. Ventana: {primera:%d-%m %H:%M} → {ultima:%d-%m %H:%M}.")

    hist_plot = h["P"].loc[: primera - pd.Timedelta(hours=1)].dropna().tail(72)
    brecha = primera - last_data
    if brecha > pd.Timedelta(hours=36):
        hist_plot = hist_plot.iloc[0:0]
        st.caption(
            f"No hay datos entre el {last_data:%d-%m-%Y %H:%M} y el inicio del pronóstico. "
            "Se muestra solo la curva proyectada, calculada con la climatología."
        )
    fig = fig_24h(hist_plot, fc, stats["sigma"],
                  h.loc[hist_plot.index, "sintetico"] if len(hist_plot) else None)
    if tiene_real:
        fig.add_trace(go.Scatter(
            x=act.index, y=act.values, name="Real",
            mode="lines+markers", line=dict(color=C_OK, width=2), marker=dict(size=5),
        ))
    st.plotly_chart(fig, theme=None)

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

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Días evaluados", len(bt))
        c2.metric("Error mediano", f"{err.abs().median():.2f} kWh", f"{ape.median():.2f} %")
        c3.metric("Error medio", f"{err.abs().mean():.2f} kWh", f"{ape.mean():.2f} %")
        c4.metric("MAE horario", f"{bt['mae_kw'].mean():.3f} kW")

        st.plotly_chart(fig_backtest(bt), theme=None)

        left, right = st.columns([1.4, 1])
        with left:
            st.subheader("Error diario")
            st.plotly_chart(fig_error(bt), theme=None)
        with right:
            st.subheader("Pronóstico vs real")
            st.plotly_chart(fig_scatter(bt), theme=None)

        peor = bt.loc[err.abs().idxmax()]
        st.caption(
            f"Peor día: {peor['fecha']:%d-%m-%Y} con {err.loc[err.abs().idxmax()]:+.2f} kWh "
            f"({ape.loc[err.abs().idxmax()]:.2f} %). Cada punto se pronostica solo con "
            "información anterior: no hay fuga temporal."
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
            cc1, cc2, cc3 = st.columns(3)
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
            cc1, cc2, cc3 = st.columns(3)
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

        c1, c2, c3, c4 = st.columns(4)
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
            st.plotly_chart(fig_clima(corr), theme=None)
            st.caption("Correlación directa, sin ajustar por la hora. El hover muestra el Spearman.")
        with right:
            st.markdown("**Energía media por tipo de día**")
            st.plotly_chart(fig_feriado(fer), theme=None)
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
            if IMPORTANCIA_FIG.exists():
                st.markdown("**Qué usa cada modelo (importancia por permutación, fold 5)**")
                st.image(str(IMPORTANCIA_FIG), width="stretch")
                st.caption(
                    "Los directos se apoyan en la hora y el día de la semana; el híbrido, en el nivel reciente. "
                    "Ninguna variable climática aparece."
                )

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
| Backtest rolling diario (24 días) | mediana **1,23 kWh (0,44 %)**, media 1,82 kWh (0,66 %) |
| Feriado 16-11 | **263,34 vs 262,91 kWh** · error 0,43 kWh (0,16 %) |
| Error horario fuera de muestra | MAE **{stats['mae']:.3f} kW** en {stats['n']} horas |
"""
    )
    st.info(
        "La banda del gráfico de 24 h es empírica: ±1,28σ del error horario rolling, "
        "equivalente a un 80 % bajo supuesto normal. No es un intervalo garantizado.",
        icon="📐",
    )

st.divider()
st.caption(
    f"Serie corregida por factor de potencia · {len(real_h):,} horas reales · "
    f"{sim_h} simuladas · último dato real {last_real:%d-%m-%Y %H:%M} · "
    "Modelo de planificación, no de operación crítica."
)
