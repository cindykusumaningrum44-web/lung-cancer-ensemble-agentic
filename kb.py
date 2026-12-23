"""Knowledge Base lokal untuk AI agent.

Retrieval memakai TF-IDF + cosine similarity (scikit-learn yang sudah terpasang),
jadi tidak butuh API eksternal, tidak butuh embedding berbayar, dan hasilnya
deterministik. Setiap hasil selalu menyertakan id entri sebagai sitasi.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = Path(__file__).resolve().parent / "data" / "knowledge_base.json"

REQUIRED_FIELDS = ("id", "title", "tags", "text")


def _load_entries() -> list[dict[str, Any]]:
    if not KB_PATH.exists():
        raise FileNotFoundError(f"Knowledge base tidak ditemukan: {KB_PATH}")
    raw = json.loads(KB_PATH.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        missing = [f for f in REQUIRED_FIELDS if f not in item]
        if missing:
            raise ValueError(f"Entri KB #{i} tidak lengkap, kurang: {missing}")
        entries.append({
            "id": str(item["id"]),
            "title": str(item["title"]),
            "tags": [str(t) for t in item["tags"]],
            "text": str(item["text"]).strip(),
        })
    if not entries:
        raise ValueError("Knowledge base kosong.")
    return entries


ENTRIES: list[dict[str, Any]] = _load_entries()

# Judul dan tag digandakan agar lebih berbobot saat pencocokan kata kunci.
_CORPUS = [f"{e['title']} {e['title']} {' '.join(e['tags'])} {e['text']}" for e in ENTRIES]

_VECTORIZER = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    sublinear_tf=True,
    strip_accents="unicode",
)
_MATRIX = _VECTORIZER.fit_transform(_CORPUS)


def search(query: str, top_k: int = 3, min_score: float = 0.02) -> list[dict[str, Any]]:
    """Cari entri KB paling relevan. Selalu mengembalikan minimal 1 entri."""
    query = (query or "").strip()
    if not query:
        return [_cite(ENTRIES[0], 0.0)]

    query_vec = _VECTORIZER.transform([query])
    scores = cosine_similarity(query_vec, _MATRIX)[0]
    order = scores.argsort()[::-1]

    results = [
        _cite(ENTRIES[i], float(scores[i]))
        for i in order[: max(1, top_k)]
        if float(scores[i]) >= min_score
    ]
    if not results:  # tidak ada yang cocok: beri entri terdekat supaya agent tetap punya konteks
        results = [_cite(ENTRIES[int(order[0])], float(scores[int(order[0])]))]
    return results


def _cite(entry: dict[str, Any], score: float) -> dict[str, Any]:
    return {
        "id": entry["id"],
        "title": entry["title"],
        "score": round(score, 4),
        "tags": entry["tags"],
        "text": entry["text"],
        "citation": f"[{entry['id']}] {entry['title']}",
    }


def topics() -> list[dict[str, Any]]:
    """Daftar judul entri untuk ditampilkan di UI / API."""
    return [{"id": e["id"], "title": e["title"], "tags": e["tags"]} for e in ENTRIES]


def stats() -> dict[str, Any]:
    return {
        "entries": len(ENTRIES),
        "vocabulary": int(len(_VECTORIZER.vocabulary_)),
        "retriever": "TF-IDF (1-2 gram) + cosine similarity",
        "source": str(KB_PATH.name),
    }


if __name__ == "__main__":  # pemeriksaan cepat: python kb.py "akurasi oob"
    import sys

    q = " ".join(sys.argv[1:]) or "akurasi oob"
    print("Query:", q)
    for hit in search(q):
        print(f"  {hit['citation']}  (skor {hit['score']})")
