"""Embeddings with two selectable backends.

1. "hf"   - sentence-transformers (HuggingFace). Best quality. Default model:
             BAAI/bge-large-en-v1.5, a top-ranked open-source retrieval model.
2. "onnx" - ChromaDB's built-in ONNX MiniLM. No HuggingFace access needed
             (works on locked-down corporate networks).

backend="auto" (default) tries HF first and silently falls back to ONNX,
so the same code runs on both an open network and a firewalled one.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from backend.config import settings

# BGE models are trained with this query-side instruction prefix.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _hf_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def _onnx_model():
    from chromadb.utils import embedding_functions

    # Downloads once from ChromaDB's S3 bucket; cached under ~/.cache/chroma.
    return embedding_functions.ONNXMiniLM_L6_V2()


@lru_cache(maxsize=1)
def active_backend() -> str:
    """Resolve which backend is actually in use ('hf' or 'onnx')."""
    if settings.embedding_backend in ("hf", "onnx"):
        return settings.embedding_backend
    # auto: prefer HF, fall back to ONNX (e.g. HuggingFace blocked by firewall)
    try:
        _hf_model()
        return "hf"
    except Exception:
        return "onnx"


def describe() -> str:
    """Human-readable label of the effective embedding model."""
    if active_backend() == "hf":
        return settings.embedding_model
    return "onnx-all-MiniLM-L6-v2 (fallback)"


def model_tag() -> str:
    """Short identifier used to namespace the vector collection per model."""
    name = settings.embedding_model if active_backend() == "hf" else "onnx-minilm-l6-v2"
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of documents."""
    if not texts:
        return []
    if active_backend() == "hf":
        vectors = _hf_model().encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
    else:
        vectors = _onnx_model()(texts)
    return np.asarray(vectors, dtype=float).tolist()


def embed_query(text: str) -> list[float]:
    """Embed a single query string (adds the BGE instruction prefix if needed)."""
    if active_backend() == "hf" and "bge" in settings.embedding_model.lower():
        text = _BGE_QUERY_PREFIX + text
    return embed_texts([text])[0]


def is_available() -> bool:
    """Ensure the active embedding model can be loaded (may download on first call)."""
    try:
        embed_texts(["ok"])
        return True
    except Exception:
        return False
