"""Recuperación de fragmentos por TF-IDF sobre los documentos oficiales."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "rag" / "index" / "chunks.json"


@lru_cache(maxsize=1)
def load_chunks() -> list[dict]:
    if not INDEX.exists():
        raise FileNotFoundError(
            "Falta rag/index/chunks.json. Corré `python -m rag.ingest`.")
    return json.loads(INDEX.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _index():
    chunks = load_chunks()
    vec = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
        min_df=2, max_features=60000, sublinear_tf=True,
    )
    X = vec.fit_transform([c["texto"] for c in chunks])
    return vec, X


def search(query: str, k: int = 3) -> list[dict]:
    vec, X = _index()
    q = vec.transform([query])
    scores = (X @ q.T).toarray().ravel()
    orden = np.argsort(scores)[::-1]
    chunks = load_chunks()
    out = []
    for i in orden:
        if scores[i] <= 0:
            break
        out.append({**chunks[int(i)], "score": float(scores[i])})
        if len(out) == k:
            break
    return out
