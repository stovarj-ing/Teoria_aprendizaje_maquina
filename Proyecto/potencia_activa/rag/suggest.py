"""Recomendaciones para el bloque a partir de los documentos oficiales.

Cada recomendación sale de un fragmento recuperado y viaja con su fuente y su
página. La generación es extractiva: no hay un modelo de lenguaje inventando
medidas. El bot las envía como lista numerada con enlace al documento.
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

# Verbos que abren una medida
ACCION_RE = re.compile(
    r"(?=\b(?:apagar|encender|sustitu|configurar|instalar|realizar|evitar|limpiar|"
    r"limpieza|programar|regular|controlar|adquirir|usar|mantener|mantenimiento|"
    r"independizar|aprovechar|sensibilizar|reubicar|separar|revisar|asegurar|comprobar)\b)",
    re.I,
)
MEDIDA_RE = re.compile(
    r"(apagar|encender|led|sensor|stand by|hibernaci|limpieza|configur|evitar|"
    r"sustitu|mantenimiento|control|natural|horario|eficiente|bajo consumo)", re.I,
)

ARTEFACTOS = [
    "Medidas Acción", "Medidas", "Acción", "Elaboración propia", "Fuente:",
    "Tipo Administrativas Operativas Mantenimiento", "Tipo Administrativas Operativas",
    "Sensibilización y Buenas Practicas",
    "Compra publica sostenible", "MÓDULO 2 GUÍA DE PLANES DE GESTIÓN EFICIENTE DE LA ENERGÍA PARA ENTIDADES PÚBLICAS",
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


def _limpiar(texto: str) -> str:
    for a in ARTEFACTOS:
        texto = texto.replace(a, " ")
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip(" .;-")


def _partir_medidas(texto: str, max_chars: int = 200) -> list[str]:
    t = _limpiar(texto)
    partes = [p.strip(" .,;-") for p in ACCION_RE.split(t) if len(p.strip()) >= 30]
    if not partes:
        return []

    def score(p: str) -> float:
        return 2 * len(MEDIDA_RE.findall(p)) + min(len(p), 180) / 180

    partes.sort(key=score, reverse=True)
    out = []
    for p in partes:
        p = re.sub(r"\s+", " ", p).strip()
        corte = p.find(". ", 60)
        if corte > 0:
            p = p[:corte + 1]
        if len(p) > max_chars:
            p = p[:max_chars].rsplit(" ", 1)[0]
        if len(p) >= 30 and p not in out:
            out.append(p)
    return out


def recomendaciones(report: dict, k: int = 3) -> list[dict]:
    """Hasta `k` medidas, una por página, cada una con su documento y página."""
    query = build_query(report)
    hits = search(query, k=25)

    for h in hits:
        low = h["texto"].lower()
        h["rank"] = h["score"] + 0.015 * sum(1 for a in ACCIONES if a in low)
    hits.sort(key=lambda h: h["rank"], reverse=True)

    out, vistos, paginas = [], set(), set()
    for h in hits:
        pagina = (h["source"], h["pagina"])
        if pagina in paginas:
            continue
        for medida in _partir_medidas(h["texto"]):
            clave = medida[:60].lower()
            if clave in vistos:
                continue
            vistos.add(clave)
            paginas.add(pagina)
            out.append({
                "texto": medida,
                "institucion": h["institucion"],
                "titulo": h["titulo"],
                "url": h["url"],
                "pagina": h["pagina"],
            })
            break
        if len(out) == k:
            break
    return out


def format_recomendaciones(hits: list[dict], con_url: bool = False) -> str:
    if not hits:
        return ""
    lineas = []
    for i, h in enumerate(hits, 1):
        cita = f"{h['institucion']}, p. {h['pagina']}"
        if con_url:
            cita += f": {h['url']}"
        lineas.append(f"{i}) {h['texto']} ({cita})")
    return "\n".join(lineas)
