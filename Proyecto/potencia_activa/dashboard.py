"""Dashboard interactivo del pronóstico de potencia activa.

Ejecutar desde la carpeta del proyecto:

    streamlit run dashboard.py

Muestra las curvas del modelo de 24 h, el pronóstico semanal con alarmas,
la validación histórica y la proyección de feriados 2027.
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
from weekly import build_daily_table, fit_model, forecast_week, project_holidays  # noqa: E402

TZ = "America/Bogota"
HOURLY = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
BUNDLE = ROOT / "models" / "pronostico_24h_corregido.joblib"
BACKTEST = ROOT / "reports" / "tables" / "01_backtest_diario_24h.csv"

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

C_FC = "#2563eb"
C_CLIM = "#94a3b8"
C_REAL = "#0f172a"
C_BAND = "rgba(37, 99, 235, 0.13)"
C_HOL = "#f59e0b"
C_ALERT = "#dc2626"
C_OK = "#059669"
TEMPLATE = "plotly_white"

ALERTA_TXT = {
    "critica": "🔴 Crítica",
    "alta": "🟠 Alta",
    "info": "🟡 Info",
    "sin_alerta": "🟢 OK",
}


# --------------------------------------------------------------------------
# Carga de datos y modelos
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_hourly(path: str = str(HOURLY)) -> pd.DataFrame:
    h = pd.read_csv(path, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    return h.sort_index()


@st.cache_data(show_spinner=False)
def load_daily(path: str = str(HOURLY)) -> pd.DataFrame:
    return build_daily_table(path, save=False)


@st.cache_resource(show_spinner=False)
def load_bundle_24h(path: str = str(BUNDLE)) -> dict:
    return joblib.load(path)


@st.cache_resource(show_spinner="Entrenando el modelo semanal...")
def load_weekly_bundle() -> dict:
    return fit_model(load_daily())


@st.cache_data(show_spinner="Calculando la banda de error horaria...")
def hourly_stats(path: str = str(HOURLY), model_path: str = str(BUNDLE)) -> dict:
    """Error horario fuera de muestra, día por día, para la banda del gráfico.

    Se pronostica cada día completo usando solo la historia anterior, que es
    el mismo protocolo del backtest rolling. No se reutiliza el día objetivo.
    """
    h = load_hourly(path)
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


def fig_24h(hist: pd.Series, fc: pd.DataFrame, sigma: float) -> go.Figure:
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
        fig.add_trace(go.Scatter(
            x=hist.index, y=hist.values, name="Histórico",
            line=dict(color=C_REAL, width=2), mode="lines",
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


def fig_weekly(fc: pd.DataFrame) -> go.Figure:
    e = fc["E_hat"].to_numpy()
    lower = fc["lower"].to_numpy()
    upper = fc["upper"].to_numpy()
    colors = [C_HOL if t == "feriado" else C_FC for t in fc["tipo_modelo"]]
    etiquetas = [
        f"{DIAS[pd.Timestamp(f).dayofweek].capitalize()}<br>{pd.Timestamp(f).strftime('%d-%m')}"
        for f in fc["fecha"]
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=etiquetas, y=e, name="Energía esperada",
        marker=dict(color=colors, cornerradius=4),
        error_y=dict(type="data", symmetric=False, array=upper - e, arrayminus=e - lower,
                     color="#64748b", thickness=1.2, width=4),
        text=[f"{v:,.1f}" for v in e], textposition="outside",
        hovertemplate="%{x}<br>%{y:,.1f} kWh<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=etiquetas, y=fc["umbral"], name="Umbral de alerta", mode="lines+markers",
        line=dict(color=C_ALERT, width=1.6, dash="dash"), marker=dict(size=6),
        hovertemplate="Umbral %{y:,.1f} kWh<extra></extra>",
    ))
    fig = layout(fig, "Energía diaria (kWh)", height=430)
    fig.update_yaxes(rangemode="tozero")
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


def fig_2027(proj: pd.DataFrame) -> go.Figure:
    etiquetas = [f"{r.festivo}<br>{r.fecha.strftime('%d-%m')}" for r in proj.itertuples()]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=etiquetas, y=proj["normal_comparable"], name="Día comparable normal",
        marker=dict(color="#cbd5e1", cornerradius=3),
        hovertemplate="%{x}<br>Normal %{y:,.1f} kWh<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=etiquetas, y=proj["E_hat"], name="Feriado proyectado",
        marker=dict(color=C_HOL, cornerradius=3),
        hovertemplate="%{x}<br>Feriado %{y:,.1f} kWh<extra></extra>",
    ))
    fig = layout(fig, "Energía diaria (kWh)", height=540)
    fig.update_layout(barmode="group")
    fig.update_yaxes(rangemode="tozero")
    fig.update_xaxes(type="category", tickangle=-45, tickfont=dict(size=10))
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


TIPO_TXT = {"laboral": "Laboral", "sab": "Sábado", "dom": "Domingo", "feriado": "Feriado"}


def tabla_semanal(fc: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "Fecha": pd.to_datetime(fc["fecha"]).dt.strftime("%d-%m"),
        "Día": [DIAS[pd.Timestamp(f).dayofweek][:3].capitalize() for f in fc["fecha"]],
        "Tipo": [TIPO_TXT.get(t, t) for t in fc["tipo_modelo"]],
        "Alerta": [ALERTA_TXT.get(a, a) for a in fc["alerta"]],
        "Energía (kWh)": fc["E_hat"],
        "IC 80 %": [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(fc["lower"], fc["upper"])],
        "Umbral": fc["umbral"],
        "P(excede)": [f"{p * 100:.0f} %" for p in fc["p_excede"]],
    })
    return out


def export_semanal(fc: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "fecha": pd.to_datetime(fc["fecha"]).dt.strftime("%Y-%m-%d"),
        "dia": [DIAS[pd.Timestamp(f).dayofweek] for f in fc["fecha"]],
        "tipo_modelo": fc["tipo_modelo"],
        "energia_kwh": fc["E_hat"],
        "ic80_inf": fc["lower"],
        "ic80_sup": fc["upper"],
        "umbral_kwh": fc["umbral"],
        "p_excede": fc["p_excede"],
        "alerta": fc["alerta"],
        "sugerencia": fc["sugerencia"],
    })


def tarjeta_datos(h: pd.DataFrame, daily: pd.DataFrame) -> None:
    validos = h["P"].dropna()
    completos = daily[daily["completo"]]
    ultimo = validos.index.max()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Inicio de la serie", validos.index.min().strftime("%d-%m-%Y"))
    c2.metric("Último dato", ultimo.strftime("%d-%m-%Y"))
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
weekly_bundle = load_weekly_bundle()

valid_days = daily[daily["completo"]].index
first_day = valid_days.min().date()
last_day = valid_days.max().date()
last_data = h["P"].dropna().index.max()
default_target = last_day

st.title("⚡ Pronóstico de potencia activa")
st.caption(
    "Edificio 200 · Universidad Nacional de Colombia, sede Manizales · "
    "Modelo híbrido climatología + GBM sobre la serie corregida"
)

tarjeta_datos(h, daily)
st.caption(
    f"Último registro: {h['P'].dropna().index.max():%d-%m-%Y %H:%M} · "
    "zona horaria America/Bogota · energía en kWh, potencia en kW"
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
        "- **24 h:** híbrido climatología + GBM del residuo\n"
        "- **Semanal:** climatología de 4 tipos + prior de feriado\n"
        "- **Banda horaria:** error rolling fuera de muestra\n"
        "- **Unidad:** kW en las curvas, kWh en la energía diaria"
    )
    with st.expander("Métricas de referencia"):
        st.markdown(
            f"- MAE horario: **{stats['mae']:.3f} kW** ({stats['n']} horas)\n"
            "- Backtest diario: mediana **1,23 kWh (0,44 %)**\n"
            "- Feriado 16-11: **0,43 kWh (0,16 %)**\n"
            "- Semanal: MAE **3,41 kWh/día**, cobertura 80 % **82,1 %**"
        )
    with st.expander("Alcance y límites"):
        st.markdown(
            "Es una herramienta de **planificación**, no de operación crítica. "
            "El pico no está garantizado, la regla de feriado es un prior y no un "
            "aprendizaje, y la serie cubre pocos días. Toda decisión debe ir con "
            "margen y revisión humana."
        )

# ---------------------------------------------------------------- Pestañas
tab_24, tab_week, tab_val, tab_2027, tab_modelo = st.tabs(
    ["Pronóstico 24 h", "Semana", "Validación", "Feriados 2027", "Modelo"]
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

    # Real observado en las mismas horas del pronóstico, no en el día calendario.
    act = h["P"].reindex(fc["target"]).dropna()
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
    fig = fig_24h(hist_plot, fc, stats["sigma"])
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

# ================================================================ Semana
with tab_week:
    st.subheader("Pronóstico de 7 días")
    origen = st.date_input(
        "Origen del pronóstico semanal",
        value=last_data.date(),
        min_value=first_day,
        max_value=pd.Timestamp("2027-12-31").date(),
        key="origen_semana",
        help="El modelo usa los datos hasta esta fecha y proyecta los 7 días siguientes.",
    )
    origen_ts = midnight(origen)
    if origen_ts + pd.Timedelta(days=1) > last_data.normalize():
        st.info(
            f"No hay datos después del {last_data:%d-%m-%Y %H:%M}. La semana proyectada "
            "es un escenario: usa la climatología y el prior de feriado, sin residuo nuevo.",
            icon="ℹ️",
        )

    with st.spinner("Calculando la semana..."):
        fw = forecast_week(daily, origen_ts, bundle=None)

    total = float(fw["E_hat"].sum())
    total_inf = float(fw["lower"].sum())
    total_sup = float(fw["upper"].sum())
    n_alertas = int((fw["alerta"] != "sin_alerta").sum())
    n_feriados = int((fw["tipo_modelo"] == "feriado").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Energía semanal", f"{total:.0f} kWh")
    c2.metric("Rango 80 %", f"{total_inf:.0f}–{total_sup:.0f}")
    c3.metric("Feriados", n_feriados)
    c4.metric("Días con alerta", n_alertas)

    st.plotly_chart(fig_weekly(fw), theme=None)
    st.caption(
        "Barras azules: días laborales. Barras ámbar: feriados con prior de fin de semana. "
        "La línea punteada es el umbral de alerta por tipo de día."
    )

    st.subheader("Detalle diario y alarmas")
    st.dataframe(
        tabla_semanal(fw), hide_index=True, height=300,
        column_config={
            "Energía (kWh)": st.column_config.NumberColumn(format="%.1f"),
            "Umbral": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    avisos = fw[fw["alerta"] != "sin_alerta"]
    if len(avisos):
        st.markdown("**Recomendaciones**")
        for r in avisos.itertuples():
            st.markdown(
                f"- **{r.fecha:%d-%m} · {ALERTA_TXT.get(r.alerta, r.alerta)}** — {r.sugerencia}"
            )
    else:
        st.caption("Ningún día supera el umbral esperado para su tipo de día.")
    export = export_semanal(fw)
    st.download_button(
        "Descargar semana (CSV)",
        export.to_csv(index=False).encode("utf-8"),
        file_name=f"pronostico_semana_{origen:%Y-%m-%d}.csv",
        mime="text/csv",
    )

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

# ================================================================ 2027
with tab_2027:
    st.subheader("Proyección de feriados 2027")
    st.caption(
        "Escenario de planificación: no existen datos de 2027. Se usa el nivel de "
        "consumo actual y el prior de feriado, igual que en el pronóstico desplegado."
    )
    proj = project_holidays(daily, 2027, bundle=weekly_bundle)
    proj["fecha"] = pd.to_datetime(proj["fecha"])

    ahorro_total = float(proj["ahorro_vs_normal"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Feriados", len(proj))
    c2.metric("Energía media", f"{proj['E_hat'].mean():.1f} kWh")
    c3.metric("Ahorro medio (kWh)", f"{proj['ahorro_vs_normal'].mean():.1f}")
    c4.metric("Ahorro total", f"{ahorro_total:.0f} kWh")

    st.plotly_chart(fig_2027(proj), theme=None)

    tabla = pd.DataFrame({
        "Fecha": proj["fecha"].dt.strftime("%Y-%m-%d"),
        "Día": [d.capitalize() for d in proj["dia"]],
        "Festivo": proj["festivo"],
        "Feriado (kWh)": proj["E_hat"],
        "Normal comparable (kWh)": proj["normal_comparable"],
        "Ahorro (kWh)": proj["ahorro_vs_normal"],
        "Riesgo alto": np.where(proj["riesgo_alto"], "sí", "no"),
    })
    st.dataframe(
        tabla, hide_index=True, height=380,
        column_config={
            "Feriado (kWh)": st.column_config.NumberColumn(format="%.1f"),
            "Normal comparable (kWh)": st.column_config.NumberColumn(format="%.1f"),
            "Ahorro (kWh)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.download_button(
        "Descargar proyección (CSV)",
        tabla.to_csv(index=False).encode("utf-8"),
        file_name="proyeccion_feriados_2027.csv",
        mime="text/csv",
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

**Semana (energía diaria).** Para 7 días se promedia la energía diaria por tipo de
día y se añade un prior de feriado encogido hacia el fin de semana. El intervalo y
las alarmas salen de residuos *leave-one-out*, no del ajuste in-sample.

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
| Semanal | MAE **3,41 kWh/día**, MAPE 1,23 %, cobertura 80 % **82,1 %** |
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
    f"Serie corregida por factor de potencia · {len(h['P'].dropna()):,} horas válidas · "
    f"último dato {h['P'].dropna().index.max():%d-%m-%Y %H:%M} · "
    "Modelo de planificación, no de operación crítica."
)
