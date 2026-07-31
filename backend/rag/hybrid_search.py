"""Hybrid retrieval: combine semantic (vector) search with BM25 lexical search.

Results from both retrievers are merged with Reciprocal Rank Fusion (RRF),
which is robust and needs no score normalization.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from backend.config import settings
from backend.rag import vector_store


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _bm25_search(query: str, k: int) -> list[dict]:
    corpus = vector_store.get_all_documents()
    if not corpus:
        return []

    tokenized = [_tokenize(doc["text"]) for doc in corpus]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(_tokenize(query))

    ranked = sorted(
        zip(corpus, scores), key=lambda pair: pair[1], reverse=True
    )[:k]
    return [
        {**doc, "score": float(score)}
        for doc, score in ranked
        if score > 0
    ]


def _reciprocal_rank_fusion(
    ranked_lists: list[list[dict]], rrf_k: int
) -> list[dict]:
    fused: dict[str, dict] = {}
    for ranked in ranked_lists:
        for rank, hit in enumerate(ranked):
            key = hit["id"]
            entry = fused.setdefault(
                key, {"hit": hit, "rrf": 0.0}
            )
            entry["rrf"] += 1.0 / (rrf_k + rank + 1)

    merged = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)
    results = []
    for entry in merged:
        hit = dict(entry["hit"])
        hit["fusion_score"] = round(entry["rrf"], 6)
        results.append(hit)
    return results


def hybrid_search(query: str, top_k: int | None = None) -> list[dict]:
    """Retrieve the most relevant chunks using semantic + BM25 fused with RRF."""
    top_k = top_k or settings.top_k
    candidate_k = settings.candidate_k

    semantic_hits = vector_store.semantic_search(query, candidate_k)
    lexical_hits = _bm25_search(query, candidate_k)

    fused = _reciprocal_rank_fusion([semantic_hits, lexical_hits], settings.rrf_k)
    return fused[:top_k]
