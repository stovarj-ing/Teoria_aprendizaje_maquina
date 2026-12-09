"""Sugerencias para el bloque a partir de los documentos oficiales.

Recupera los fragmentos más relevantes para el aviso y extrae la parte que
contiene medidas concretas. La generación es extractiva y con cita: no hay un
modelo de lenguaje inventando texto, todo lo que sale está en la fuente.
"""

import re

from rag.retrieve import search

STOP = {
    "para", "con", "los", "las", "del", "que", "por", "una", "uno", "como",
    "más", "mas", "sus", "este", "esta", "entre", "sobre", "desde", "hasta",
    "cuando", "donde", "todo", "toda", "ser", "son", "fue", "han", "hay",
}

ACCIONES = [
    "apagar", "encender", "sustitu", "led", "sensor", "control", "mantenimiento",
    "limpieza", "program", "regular", "reduc", "eficien", "natural", "aislar",
    "termostato", "horario", "equipos", "luminaria", "climatiz",
]


def build_query(report: dict) -> str:
    tipo = report.get("tipo", "laboral")
    base = ("reducir consumo energia electrica edificio iluminacion climatizacion "
            "equipos oficinas laboratorios apagar encender led sensores control "
            "mantenimiento limpieza horario")
    if report.get("nivel") == "feriado" or tipo == "feriado":
        base += " equipos apagados stand by vacaciones"
    elif "pico" in " ".join(report.get("motivos", [])).lower():
        base += " potencia maxima demanda pico"
    return base


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-záéíóúñ]{4,}", text.lower()) if t not in STOP}


def _acciones(texto: str) -> int:
    low = texto.lower()
    return sum(1 for a in ACCIONES if a in low)


ARTEFACTOS = [
    "Medidas Acción", "Medidas", "Acción", "Elaboración propia", "Fuente:",
    "Tipo Administrativas Operativas Mantenimiento", "Sensibilización y Buenas Practicas",
    "Compra publica sostenible", "MÓDULO 2 GUÍA DE PLANES DE GESTIÓN EFICIENTE DE LA ENERGÍA PARA ENTIDADES PÚBLICAS",
]


def _limpiar(texto: str) -> str:
    for a in ARTEFACTOS:
        texto = texto.replace(a, " ")
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip(" .;-")


def extract_medida(texto: str, max_chars: int = 260) -> str:
    """Ventana con más densidad de medidas concretas."""
    pat = re.compile(
        r"(encender|apagar|sustitu|instalaci|control|sensor|limpieza|program|regular|"
        r"reduc|aislar|term|led|luminaria|climatiz|configur|evitar)", re.I,
    )
    medida = re.compile(
        r"(apagar|encender|led|sensor|stand by|hibernaci|limpieza|configur|evitar|"
        r"sustitu|mantenimiento|control|natural|horario)", re.I,
    )
    candidatos = []
    for m in pat.finditer(texto):
        frag = texto[m.start():m.start() + max_chars]
        candidatos.append((len(medida.findall(frag)), m.start(), frag))
    if not candidatos:
        return _limpiar(texto[:max_chars])
    candidatos.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    frag = candidatos[0][2]
    corte = frag.find(".", 120)
    if corte > 0:
        frag = frag[:corte + 1]
    return _limpiar(frag)


def sugerencias(report: dict, k: int = 2) -> list[dict]:
    """Hasta `k` fragmentos distintos (fuente + página) con una medida concreta."""
    query = build_query(report)
    hits = search(query, k=25)

    # reordena por relevancia léxica + densidad de acciones
    for h in hits:
        h["rank"] = h["score"] + 0.015 * _acciones(h["texto"])
    hits.sort(key=lambda h: h["rank"], reverse=True)

    out, vistos = [], set()
    for h in hits:
        clave = (h["source"], h["pagina"])
        if clave in vistos:
            continue
        medida = extract_medida(h["texto"])
        if len(medida) < 80:
            continue
        vistos.add(clave)
        out.append({
            "institucion": h["institucion"],
            "titulo": h["titulo"],
            "url": h["url"],
            "pagina": h["pagina"],
            "texto": medida,
        })
        if len(out) == k:
            break
    return out


def format_sugerencias(hits: list[dict]) -> str:
    if not hits:
        return ""
    lineas = ["📚 Medidas documentadas:"]
    for h in hits:
        lineas.append(f"• {h['texto']} — {h['institucion']}, p. {h['pagina']}")
    return "\n".join(lineas)
