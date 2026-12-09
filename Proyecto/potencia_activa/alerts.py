"""Avisos y sugerencias del pronóstico de 24 h, con envío a Telegram.

Uso:
    python alerts.py --dry-run                  # imprime el mensaje, no envía
    python alerts.py                            # envía el pronóstico de mañana
    python alerts.py --date 2026-12-08          # envía el de una fecha puntual
    python alerts.py --whoami                   # lista los chats que hablaron con el bot

El token y el chat se leen de las variables de entorno:
    TELEGRAM_BOT_TOKEN
    TELEGRAM_CHAT_ID

Nunca se escribe el token en el repo ni se imprime completo.
"""

import argparse
import html as _html
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from calendar_co import holiday_name, is_holiday  # noqa: E402
from forecast import forecast_day, forecast_holiday, summary_forecast  # noqa: E402

TZ = "America/Bogota"
HOURLY_REAL = ROOT / "data" / "processed" / "potencia_horaria_corregida.csv"
HOURLY_SIM = ROOT / "data" / "processed" / "potencia_horaria_simulada.csv"
HOURLY = HOURLY_SIM if HOURLY_SIM.exists() else HOURLY_REAL
BUNDLE = ROOT / "models" / "pronostico_24h_corregido.joblib"

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
TIPO_TXT = {"laboral": "laboral", "sab": "sábado", "dom": "domingo", "feriado": "feriado"}


# --------------------------------------------------------------------------
# Datos y umbrales
# --------------------------------------------------------------------------

def load_series():
    h = pd.read_csv(HOURLY, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    if "sintetico" not in h.columns:
        h["sintetico"] = 0
    h["sintetico"] = h["sintetico"].fillna(0).astype(int)
    h = h.sort_index()
    return h["P"], h["sintetico"].astype(bool)


def daily_table(p: pd.Series) -> pd.DataFrame:
    g = p.resample("1D")
    daily = pd.DataFrame({
        "energia": g.sum(min_count=24),
        "horas": g.count(),
        "pico": g.max(),
    })
    daily["completo"] = daily["horas"] >= 24
    daily["dow"] = daily.index.dayofweek
    daily["feriado"] = [is_holiday(d.date()) for d in daily.index]
    daily["tipo"] = np.where(
        daily["feriado"], "feriado",
        np.where(daily["dow"] >= 5, np.where(daily["dow"] == 5, "sab", "dom"), "laboral"),
    )
    return daily[daily["completo"]]


def thresholds(daily: pd.DataFrame) -> dict:
    """Referencia por tipo de día: P90 y máximo histórico de energía y pico.

    No se usan como disparador directo: con 11-13 días el P90 es inestable.
    El aviso salta cuando el pronóstico supera el máximo histórico del tipo.
    """
    out = {}
    for tipo, g in daily.groupby("tipo"):
        if tipo == "feriado":
            continue
        out[tipo] = {
            "energia_p90": float(g["energia"].quantile(0.9)),
            "pico_p90": float(g["pico"].quantile(0.9)),
            "energia_max": float(g["energia"].max()),
            "pico_max": float(g["pico"].max()),
        }
    finde = [out[t] for t in ("sab", "dom") if t in out]
    if finde:
        out["feriado"] = {
            "energia_p90": max(x["energia_p90"] for x in finde),
            "pico_p90": max(x["pico_p90"] for x in finde),
            "energia_max": max(x["energia_max"] for x in finde),
            "pico_max": max(x["pico_max"] for x in finde),
        }
    return out


# --------------------------------------------------------------------------
# Reporte
# --------------------------------------------------------------------------

def build_report(target: pd.Timestamp, p: pd.Series, sim: pd.Series, bundle: dict, daily: pd.DataFrame) -> dict:
    t = target.normalize()
    hist = p.loc[: t - pd.Timedelta(hours=1)].dropna()
    if len(hist) < 24:
        raise ValueError(f"No hay 24 horas de historia antes del {t:%d-%m-%Y}.")

    feriado = is_holiday(t.date())
    if feriado:
        fc = forecast_holiday(t, bundle)
    else:
        fc = forecast_day(hist, bundle)

    resumen = summary_forecast(fc)
    tipo = "feriado" if feriado else ("sab" if t.dayofweek == 5 else ("dom" if t.dayofweek == 6 else "laboral"))
    th = thresholds(daily).get(tipo, {})
    clim_energia = float(fc["P_clim"].sum())
    desvio = (resumen["energia_kwh"] - clim_energia) / clim_energia * 100 if clim_energia else 0.0

    actual = p.loc[t: t + pd.Timedelta(hours=23)].dropna()
    actual = actual[~sim.reindex(actual.index).fillna(False)]
    real = float(actual.sum()) if len(actual) >= 24 else None
    err = (resumen["energia_kwh"] - real) if real is not None else None
    err_pct = (err / real * 100) if (err is not None and real) else None

    motivos = []
    if th:
        if resumen["energia_kwh"] > th["energia_max"] * 1.02:
            motivos.append(f"energía {resumen['energia_kwh']:.1f} kWh supera el máximo "
                           f"histórico del tipo ({th['energia_max']:.1f})")
        if resumen["pico_kw"] > th["pico_max"] * 1.05:
            motivos.append(f"pico {resumen['pico_kw']:.2f} kW supera el máximo "
                           f"histórico del tipo ({th['pico_max']:.2f})")
    if err_pct is not None and abs(err_pct) > 5:
        motivos.append(f"desvío observado de {err_pct:+.1f} % ({err:+.1f} kWh)")

    if feriado:
        nivel = "feriado"
        sugerencia = "Verificar equipos que queden encendidos; el consumo esperado es bajo."
    elif motivos and (err_pct is not None and abs(err_pct) > 5 or
                      (th and (resumen["energia_kwh"] > th["energia_max"] * 1.02 or
                               resumen["pico_kw"] > th["pico_max"] * 1.05))):
        nivel = "critica"
        sugerencia = "Revisar HVAC, iluminación y equipos; comparar con el mismo día de la semana anterior."
    elif err_pct is not None and abs(err_pct) > 2.5:
        nivel = "info"
        sugerencia = "Monitorear; el consumo real se apartó del pronóstico."
    else:
        nivel = "sin_alerta"
        sugerencia = "Sin acción."

    ultimo = p.dropna().index.max()
    ultimo_real = p.loc[~sim].dropna().index.max()
    sim_h = int(sim.sum())
    sim_idx = sim[sim].index
    sim_ini = sim_idx.min() if len(sim_idx) else ultimo
    edad_h = (pd.Timestamp.now(tz=TZ) - ultimo_real).total_seconds() / 3600
    primera = fc["target"].min()
    desalineado = (not feriado) and (primera.date() != t.date())
    dia_simulado = bool(sim.reindex([t]).fillna(False).iloc[0])

    recomendaciones = []
    if nivel in ("critica", "info", "feriado"):
        try:
            from rag.suggest import recomendaciones as rag_recomendaciones
            recomendaciones = rag_recomendaciones(
                {"tipo": "feriado" if feriado else tipo, "nivel": nivel, "motivos": motivos},
                k=3,
            )
        except Exception:
            recomendaciones = []

    return {
        "fecha": t, "dia": DIAS[t.dayofweek], "tipo": tipo, "feriado": feriado,
        "feriado_nombre": holiday_name(t.date()) if feriado else "",
        "energia": resumen["energia_kwh"], "pico": resumen["pico_kw"],
        "hora_pico": pd.Timestamp(resumen["hora_pico"]),
        "clim_energia": clim_energia, "desvio": desvio,
        "th": th, "nivel": nivel, "motivos": motivos, "sugerencia": sugerencia,
        "recomendaciones": recomendaciones,
        "ultimo_dato": ultimo, "ultimo_real": ultimo_real, "edad_h": edad_h,
        "sim_h": sim_h, "sim_ini": sim_ini, "dia_simulado": dia_simulado,
        "desalineado": desalineado, "primera": primera,
        "real": real, "err": err, "err_pct": err_pct,
    }


ICONO = {"critica": "🔴", "info": "🟡", "feriado": "🎉", "sin_alerta": "🟢"}
TITULO = {"critica": "Alerta de consumo", "info": "Aviso", "feriado": "Feriado", "sin_alerta": "Sin alerta"}


def _esc(texto, html: bool) -> str:
    return _html.escape(str(texto)) if html else str(texto)


def format_message(r: dict, html: bool = False) -> str:
    cab = f"{ICONO[r['nivel']]} {TITULO[r['nivel']]} — {r['dia']} {r['fecha']:%d-%m-%Y}"
    if r["feriado"]:
        cab += f"\nFeriado: {_esc(r['feriado_nombre'], html)}"
    lineas = [
        cab,
        "",
        f"Energía esperada: {r['energia']:.1f} kWh",
        f"Pico: {r['pico']:.2f} kW a las {r['hora_pico']:%H:%M}",
    ]
    th = r.get("th") or {}
    if th and r["tipo"] != "feriado":
        lineas.append(
            f"Referencia {TIPO_TXT.get(r['tipo'], r['tipo'])}: P90 {th['energia_p90']:.0f} kWh / "
            f"{th['pico_p90']:.1f} kW · máx {th['energia_max']:.0f} kWh / {th['pico_max']:.1f} kW"
        )
    if r["real"] is not None:
        lineas.append(
            f"Real del día: {r['real']:.1f} kWh "
            f"({r['err']:+.1f} kWh, {r['err_pct']:+.1f} %)"
        )
    elif r["dia_simulado"]:
        lineas.append("Día simulado: no hay medición real.")

    recs = r.get("recomendaciones") or []
    if recs:
        lineas += ["", "📚 Recomendaciones (documentos oficiales):"]
        for i, h in enumerate(recs, 1):
            cita = f"{h['institucion']}, p. {h['pagina']}"
            if html:
                cita = f'<a href="{h["url"]}">{_html.escape(cita)}</a>'
            lineas.append(f"{i}) {_esc(h['texto'], html)} ({cita})")
        lineas += ["", f"Acción inmediata: {_esc(r['sugerencia'], html)}"]
    else:
        lineas += ["", f"Sugerencia: {_esc(r['sugerencia'], html)}"]

    if r["motivos"]:
        lineas.append("Motivos: " + "; ".join(_esc(m, html) for m in r["motivos"]))
    if r["desalineado"]:
        lineas.append(
            f"⚠️ La serie no llega a la medianoche anterior; el pronóstico arranca el "
            f"{r['primera']:%d-%m %H:%M}."
        )
    if r["sim_h"] and r["fecha"] >= r["sim_ini"].normalize():
        lineas.append(
            f"🧪 El pronóstico usa {r['sim_h']} horas simuladas (serie completada hasta "
            f"{r['ultimo_dato']:%d-%m %H:%M}). Último dato real: {r['ultimo_real']:%d-%m-%Y}."
        )
    elif r["edad_h"] > 36:
        lineas.append(
            f"⚠️ Último dato real: {r['ultimo_real']:%d-%m-%Y %H:%M} "
            f"(hace {r['edad_h'] / 24:.1f} días)."
        )
    return "\n".join(lineas)


# --------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------

def _api(token: str, metodo: str, **payload):
    r = requests.post(f"https://api.telegram.org/bot{token}/{metodo}", json=payload, timeout=20)
    try:
        data = r.json()
    except ValueError:
        data = {"ok": False, "description": r.text[:200]}
    return r.status_code, data


def send_telegram(token: str, chat_id: str, text: str):
    return _api(token, "sendMessage", chat_id=chat_id, text=text,
                parse_mode="HTML", disable_web_page_preview=True)


def whoami(token: str):
    status, data = _api(token, "getUpdates")
    if not data.get("ok"):
        print("Telegram respondió:", status, data.get("description"))
        return 1
    chats = {}
    for upd in data.get("result", []):
        msg = upd.get("message") or upd.get("channel_post") or {}
        chat = msg.get("chat") or {}
        if chat.get("id"):
            chats[chat["id"]] = chat
    if not chats:
        print("No hay chats. Escribile algo al bot y volvé a intentar.")
        return 0
    print("Chats encontrados:")
    for cid, c in chats.items():
        nombre = c.get("title") or c.get("username") or c.get("first_name") or ""
        print(f"  chat_id = {cid}  ({c.get('type')}, {nombre})")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Avisos del pronóstico de 24 h por Telegram.")
    ap.add_argument("--date", default=None, help="fecha objetivo (por defecto, mañana)")
    ap.add_argument("--dry-run", action="store_true", help="imprime el mensaje sin enviarlo")
    ap.add_argument("--whoami", action="store_true", help="lista los chats del bot")
    ap.add_argument("--token", default=os.environ.get("TELEGRAM_BOT_TOKEN"))
    ap.add_argument("--chat-id", default=os.environ.get("TELEGRAM_CHAT_ID"))
    args = ap.parse_args()

    if args.whoami:
        if not args.token:
            print("Falta TELEGRAM_BOT_TOKEN (variable de entorno o --token).")
            return 2
        return whoami(args.token)

    p, sim = load_series()
    bundle = joblib.load(BUNDLE)
    daily = daily_table(p.loc[~sim])

    if args.date:
        target = pd.Timestamp(args.date)
        target = target.tz_localize(TZ) if target.tzinfo is None else target.tz_convert(TZ)
    else:
        # Primer día sin datos: el bot siempre pronostica el día siguiente al
        # último dato disponible, no una fecha que la serie todavía no cubre.
        ultimo = p.dropna().index.max()
        target = ultimo.normalize() + pd.Timedelta(days=1)
        manana = pd.Timestamp.now(tz=TZ).normalize() + pd.Timedelta(days=1)
        if target != manana:
            print(f"[aviso] la serie llega hasta {ultimo:%d-%m %H:%M}; "
                  f"se pronostica el {target:%d-%m}.")

    report = build_report(target, p, sim, bundle, daily)
    print(format_message(report, html=False))

    if args.dry_run:
        if report.get("recomendaciones"):
            print("\nFuentes:")
            for h in report["recomendaciones"]:
                print(f"  - {h['institucion']}, p. {h['pagina']}: {h['url']}")
        print("\n[--dry-run] no se envió nada.")
        return 0
    if not args.token or not args.chat_id:
        print("\nFalta TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID. "
              "Usá --dry-run para probar el mensaje.")
        return 2

    status, data = send_telegram(args.token, args.chat_id, format_message(report, html=True))
    if data.get("ok"):
        print(f"\nEnviado a Telegram (chat {args.chat_id}).")
        return 0
    print(f"\nError de Telegram ({status}): {data.get('description')}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
