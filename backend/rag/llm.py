"""LLM client using the HuggingFace Inference API (open-source models on
hosted GPUs). Requires a free HF token (https://huggingface.co/settings/tokens).

If no token is configured the chat endpoint falls back to extractive answers,
so the app still works (retrieval-only).
"""
from __future__ import annotations

import httpx

from backend.config import settings

HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"


SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about resumes/CVs. "
    "Use ONLY the provided context to answer. "
    "If the answer is not contained in the context, say you don't have that "
    "information in the uploaded resume(s). Be concise and factual, and cite "
    "the source file name when relevant."
)


def describe() -> str:
    """Human-readable label of the effective LLM."""
    return f"{settings.hf_api_model} (HF API)"


def build_context(hits: list[dict]) -> str:
    """Format retrieved chunks into a context block for the prompt."""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        source = hit.get("metadata", {}).get("source", "unknown")
        blocks.append(f"[Source {i}: {source}]\n{hit['text']}")
    return "\n\n".join(blocks)


def _hf_api_chat(messages: list[dict]) -> str:
    """Call the HuggingFace Inference API (OpenAI-compatible router)."""
    response = httpx.post(
        HF_ROUTER_URL,
        headers={"Authorization": f"Bearer {settings.hf_token}"},
        json={
            "model": settings.hf_api_model,
            "messages": messages,
            "temperature": settings.llm_temperature,
            "max_tokens": 1024,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def answer(query: str, hits: list[dict], history: list[dict] | None = None) -> str:
    """Send the query + retrieved context to the LLM via the HF Inference API."""
    context = build_context(hits) or "No resume has been uploaded yet."

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append(
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}",
        }
    )

    return _hf_api_chat(messages)


def is_available() -> bool:
    """True when an HF token is configured."""
    return bool(settings.hf_token)


def extractive_answer(query: str, hits: list[dict]) -> str:
    """Fallback answer used when no generative LLM is available.

    Returns the most relevant retrieved resume snippets so the app stays
    useful without an HF token. Retrieval (embeddings + BM25 + RRF) still runs.
    """
    if not hits:
        return (
            "I couldn't find anything relevant in the uploaded resume(s) for "
            f"\"{query}\"."
        )

    lines = [
        "No LLM is configured (set RAG_HF_TOKEN in .env), so here are the most "
        "relevant passages I retrieved from your resume(s):",
        "",
    ]
    for i, hit in enumerate(hits, start=1):
        source = hit.get("metadata", {}).get("source", "unknown")
        snippet = " ".join(hit["text"].split())
        lines.append(f"{i}. ({source}) {snippet}")
    return "\n".join(lines)
