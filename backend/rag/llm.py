"""LLM client for local open-source models served by Ollama."""
from __future__ import annotations

import ollama

from backend.config import settings


SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about resumes/CVs. "
    "Use ONLY the provided context to answer. "
    "If the answer is not contained in the context, say you don't have that "
    "information in the uploaded resume(s). Be concise and factual, and cite "
    "the source file name when relevant."
)


def _client() -> ollama.Client:
    return ollama.Client(host=settings.ollama_host)


def build_context(hits: list[dict]) -> str:
    """Format retrieved chunks into a context block for the prompt."""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        source = hit.get("metadata", {}).get("source", "unknown")
        blocks.append(f"[Source {i}: {source}]\n{hit['text']}")
    return "\n\n".join(blocks)


def answer(query: str, hits: list[dict], history: list[dict] | None = None) -> str:
    """Send the query + retrieved context to the local LLM and return its answer."""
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

    response = _client().chat(
        model=settings.llm_model,
        messages=messages,
        options={"temperature": settings.llm_temperature},
    )
    return response["message"]["content"].strip()


def is_available() -> bool:
    """Check whether the Ollama server is reachable and the model is present."""
    try:
        models = _client().list().get("models", [])
        names = {m.get("model", "") for m in models}
        return any(settings.llm_model in n for n in names)
    except Exception:
        return False


def extractive_answer(query: str, hits: list[dict]) -> str:
    """Fallback answer used when no generative LLM is available.

    Returns the most relevant retrieved resume snippets so the app stays
    useful even without Ollama. Retrieval (embeddings + BM25 + RRF) still runs.
    """
    if not hits:
        return (
            "I couldn't find anything relevant in the uploaded resume(s) for "
            f"\"{query}\"."
        )

    lines = [
        "No local LLM is loaded, so here are the most relevant passages I "
        "retrieved from your resume(s):",
        "",
    ]
    for i, hit in enumerate(hits, start=1):
        source = hit.get("metadata", {}).get("source", "unknown")
        snippet = " ".join(hit["text"].split())
        lines.append(f"{i}. ({source}) {snippet}")
    return "\n".join(lines)
