"""Descarga los documentos oficiales y construye el índice de fragmentos.

Los PDFs se guardan en `rag/cache/` (no versionado). El índice queda en
`rag/index/chunks.json` y es lo único que necesita la recuperación.
"""

import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import requests

ROOT = Path(__file__).resolve().parent.parent
RAG = ROOT / "rag"
CACHE = RAG / "cache"
INDEX = RAG / "index"
SOURCES = RAG / "sources.json"

MAX_CHARS = 600
MIN_CHARS = 200


def download(source: dict) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{source['id']}.pdf"
    if path.exists() and path.stat().st_size > 1000:
        return path
    print(f"  descargando {source['id']} ...")
    r = requests.get(source["url"], timeout=120)
    r.raise_for_status()
    path.write_bytes(r.content)
    return path


def clean(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


def chunks_from_page(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Corta por oraciones acumulando hasta max_chars, con solape de una oración."""
    sentences = re.split(r"(?<=[.;:])\s+", text)
    out, buf = [], ""
    for s in sentences:
        if len(buf) + len(s) + 1 <= max_chars:
            buf = f"{buf} {s}".strip()
        else:
            if len(buf) >= MIN_CHARS:
                out.append(buf)
            buf = s
    if len(buf) >= MIN_CHARS:
        out.append(buf)
    return out


def main():
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    INDEX.mkdir(parents=True, exist_ok=True)
    filas = []

    for src in sources:
        path = download(src)
        doc = fitz.open(path)
        n_paginas = len(doc)
        n_frag = 0
        for pagina, page in enumerate(doc, start=1):
            texto = clean(page.get_text("text"))
            if len(texto) < MIN_CHARS:
                continue
            for frag in chunks_from_page(texto):
                filas.append({
                    "source": src["id"],
                    "titulo": src["titulo"],
                    "institucion": src["institucion"],
                    "url": src["url"],
                    "pagina": pagina,
                    "texto": frag,
                })
                n_frag += 1
        print(f"{src['id']}: {n_paginas} páginas -> {n_frag} fragmentos")
        doc.close()

    (INDEX / "chunks.json").write_text(
        json.dumps(filas, ensure_ascii=False), encoding="utf-8")
    print(f"\nFragmentos totales: {len(filas)}")
    print(f"Índice: {INDEX / 'chunks.json'} "
          f"({(INDEX / 'chunks.json').stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
