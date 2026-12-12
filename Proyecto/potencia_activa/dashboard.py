"""Dashboard del pronóstico de potencia activa a 24 h — versión simple.

Tres pestañas y una sola gráfica:

    Pronóstico   la curva del día con su banda, los números y la tabla
    Validación   el backtest diario en tabla, sin gráficos
    Modelo       la ecuación, la regla de feriado y los límites

Ejecutar:

    streamlit run dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calendar_co import is_holiday  # noqa: E402
from forecast import forecast_day, forecast_holiday, summary_forecast  # noqa: E402

TZ = "America/Bogota"
HOURLY_REAL = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
HOURLY_SIM = ROOT / "data" / "processed" / "potencia_horaria_simulada.csv"
HOURLY = HOURLY_SIM if HOURLY_SIM.exists() else HOURLY_REAL
BUNDLE = ROOT / "models" / "pronostico_24h_corregido.joblib"
BACKTEST = ROOT / "reports" / "tables" / "01_backtest_diario_24h.csv"

C_FC = "#2563eb"
C_CLIM = "#94a3b8"
C_REAL = "#0f172a"
C_BAND = "rgba(37, 99, 235, 0.13)"

st.set_page_config(page_title="Potencia 24 h", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.8rem; padding-bottom: 1.5rem; max-width: 1180px;}
      [data-testid="stMetricValue"] {font-size: 1.55rem;}
      [data-testid="stMetricLabel"] {font-size: 0.82rem;}
      h1 {font-size: 1.55rem !important; margin-bottom: 0.1rem;}
      div[data-testid="stTabs"] button {font-size: 0.95rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_hourly(path: str = str(HOURLY)) -> pd.DataFrame:
    h = pd.read_csv(path, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    return h.sort_index()


@st.cache_resource(show_spinner=False)
def load_bundle():
    return joblib.load(BUNDLE)


def tipo_dia(fecha: pd.Timestamp) -> str:
    if is_holiday(fecha.date()):
        return "Feriado"
    if fecha.weekday() >= 5:
        return "Fin de semana"
    return "Laboral"


def pronostico(fecha: pd.Timestamp) -> pd.DataFrame:
    h = load_hourly()
    bundle = load_bundle()
    if tipo_dia(fecha) == "Feriado":
        fc = forecast_holiday(fecha.date(), bundle)
        return fc
    corte = fecha.normalize() - pd.Timedelta(hours=1)
    hist = h.loc[:corte, "P"].dropna()
    fc = forecast_day(hist, bundle)
    return fc[fc["target"].dt.date == fecha.date()].reset_index(drop=True)


h = load_hourly()
bundle = load_bundle()
ultimo = h["P"].dropna().index.max()

st.title("Pronóstico de potencia activa a 24 h")
st.caption("Edificio 200 · Universidad Nacional, sede Manizales")

with st.sidebar:
    st.subheader("Fecha")
    fecha = st.date_input("Día a pronosticar", value=ultimo.date() + pd.Timedelta(days=1),
                          label_visibility="collapsed")
    fecha = pd.Timestamp(fecha).tz_localize(TZ)
    st.markdown(f"**{tipo_dia(fecha)}** · {fecha:%d-%m-%Y}")
    if fecha.date() > ultimo.date():
        st.info("Escenario: no hay dato real de este día.")
    st.divider()
    st.caption(f"Modelo: híbrido climatología + GBM\n\nÚltimo dato: {ultimo:%d-%m %H:%M}")

fc = pronostico(fecha)
real = h["P"].reindex(fc["target"])

tab1, tab2, tab3 = st.tabs(["Pronóstico", "Validación", "Modelo"])

# --------------------------------------------------------------------------
# Pronóstico
# --------------------------------------------------------------------------
with tab1:
    if len(fc) != 24:
        st.warning("La serie no tiene 24 h continuas antes de esa fecha. Elegí otro día.")

    res = summary_forecast(fc)
    tiene_real = real.notna().any()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Energía", f"{res['energia_kwh']:.1f} kWh")
    c2.metric("Pico", f"{res['pico_kw']:.2f} kW")
    c3.metric("Hora del pico", f"{pd.Timestamp(res['hora_pico']):%H:%M}")
    if tiene_real:
        err = res["energia_kwh"] - real.sum()
        c4.metric("Error vs real", f"{err:+.1f} kWh",
                  f"{err / real.sum() * 100:+.2f} %", delta_color="off")
    else:
        c4.metric("Tipo de día", tipo_dia(fecha))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["upper"], line=dict(width=0), hoverinfo="skip",
        showlegend=False))
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["lower"], fill="tonexty", fillcolor=C_BAND,
        line=dict(width=0), name="Banda 80 %"))
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["P_clim"], name="Climatología",
        line=dict(color=C_CLIM, width=1.6, dash="dash")))
    fig.add_trace(go.Scatter(
        x=fc["target"], y=fc["P_hat"], name="Pronóstico",
        line=dict(color=C_FC, width=2.6)))
    if tiene_real:
        fig.add_trace(go.Scatter(
            x=fc["target"], y=real, name="Real", mode="lines+markers",
            line=dict(color=C_REAL, width=1.4), marker=dict(size=5)))
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=10, b=10),
        template="plotly_white", hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0, font=dict(size=11)),
        yaxis_title="kW", xaxis_title=None,
    )
    fig.update_xaxes(tickformat="%H:%M", dtick=3600 * 2 * 1000)
    st.plotly_chart(fig, width="stretch",
                    config={"displayModeBar": False})

    tabla = pd.DataFrame({
        "Hora": fc["target"].dt.strftime("%H:%M"),
        "kW": fc["P_hat"].round(2),
        "Banda (kW)": [f"{lo:.2f} – {hi:.2f}" for lo, hi in zip(fc["lower"], fc["upper"])],
    })
    if tiene_real:
        tabla["Real"] = real.round(2).values

    izq, der = st.columns([1.15, 1], gap="large")
    with izq:
        st.dataframe(tabla, hide_index=True, width="stretch", height=300)
    with der:
        st.download_button(
            "Descargar pronóstico (CSV)",
            fc[["target", "P_hat", "lower", "upper"]].to_csv(index=False).encode("utf-8"),
            file_name=f"pronostico_{fecha:%Y-%m-%d}.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption(
            "La banda es el 80 % empírico: σ por hora del error fuera de muestra. "
            "El pico es el máximo de la curva media, no un cuantil."
        )

# --------------------------------------------------------------------------
# Validación
# --------------------------------------------------------------------------
with tab2:
    if not BACKTEST.exists():
        st.info("Falta `01_backtest_diario_24h.csv`.")
    else:
        b = pd.read_csv(BACKTEST, parse_dates=["fecha"])
        err = b["err_kwh"].abs()
        c1, c2, c3 = st.columns(3)
        c1.metric("Error mediano", f"{err.median():.2f} kWh",
                  f"{b['ape_%'].median():.2f} %", delta_color="off")
        c2.metric("Error medio", f"{err.mean():.2f} kWh",
                  f"{b['ape_%'].mean():.2f} %", delta_color="off")
        c3.metric("Días evaluados", f"{len(b)}")

        v = b[["fecha", "pred_kwh", "real_kwh", "err_kwh", "ape_%", "feriado"]].copy()
        v["fecha"] = pd.to_datetime(v["fecha"]).dt.strftime("%d-%m")
        v["feriado"] = v["feriado"].map({True: "Feriado", False: ""})
        v.columns = ["Fecha", "Pronóstico (kWh)", "Real (kWh)", "Error (kWh)",
                     "Error (%)", ""]
        st.dataframe(
            v.style.format({
                "Pronóstico (kWh)": "{:.1f}", "Real (kWh)": "{:.1f}",
                "Error (kWh)": "{:+.1f}", "Error (%)": "{:+.2f}",
            }),
            hide_index=True, width="stretch", height=430,
        )
        st.caption("Cada día se pronosticó solo con historia anterior. "
                   "El 16-11 fue feriado y el modelo lo trata como fin de semana.")

# --------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------
with tab3:
    st.markdown("**El pronóstico es una suma: la tabla del día más una corrección.**")
    st.code("y_hat(h) = c(h, tipo de día) + g(x_h)\n"
            "si el día es feriado:  g = 0", language="text")
    st.markdown(
        "- **c** es la climatología: 48 promedios, hora × tipo de día.\n"
        "- **g** es un GBM de 150 árboles que corrige el nivel con el historial reciente "
        "y la ocupación programada.\n"
        "- La curva se evalúa en 24 filas independientes: no hay recursión."
    )
    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE horario", "0,214 kW")
    c2.metric("R² fuera de muestra", "0,861")
    c3.metric("Error de energía", "0,43 %")
    c4.metric("Horas dentro de ±0,5 kW", "86,4 %")
    st.caption(
        "Límites: 25 días completos y un solo feriado observado. El pico no está "
        "garantizado y la banda es empírica. La prueba del 8-12 queda pendiente del dato real."
    )
