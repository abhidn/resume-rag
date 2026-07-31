"""FastAPI application: upload resumes, run hybrid RAG, chat with a local LLM."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import ROOT_DIR, settings
from backend.rag import document_processor, embeddings, hybrid_search, llm, vector_store

app = FastAPI(title="Resume RAG Copilot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = ROOT_DIR / "frontend"


# ----------------------------- Schemas -------------------------------------- #
class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]


# ----------------------------- API ------------------------------------------ #
@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_available": llm.is_available(),
        "llm_model": llm.describe(),
        "embedding_available": embeddings.is_available(),
        "embedding_model": embeddings.describe(),
        "indexed_resumes": vector_store.list_sources(),
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in document_processor.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. "
            f"Allowed: {sorted(document_processor.SUPPORTED_EXTENSIONS)}",
        )

    dest = settings.upload_dir / filename
    dest.write_bytes(await file.read())

    try:
        text = document_processor.extract_text(dest)
    except Exception as exc:  # parsing failure -> clean 400
        raise HTTPException(status_code=400, detail=f"Could not read file: {exc}")

    if not text.strip():
        raise HTTPException(status_code=400, detail="No extractable text found in file.")

    if not embeddings.is_available():
        raise HTTPException(
            status_code=503,
            detail=(
                f"Embedding model '{embeddings.describe()}' could not be loaded. "
                "Check your internet connection (first run downloads the model)."
            ),
        )

    chunks = document_processor.chunk_text(
        text, settings.chunk_size, settings.chunk_overlap
    )
    added = vector_store.add_chunks(chunks, source=filename)

    return {
        "filename": filename,
        "chunks_indexed": added,
        "characters": len(text),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    query = req.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if not vector_store.list_sources():
        raise HTTPException(
            status_code=400,
            detail="No resume uploaded yet. Please upload a resume first.",
        )

    hits = hybrid_search.hybrid_search(query)
    if llm.is_available():
        try:
            answer_text = llm.answer(query, hits, history=req.history)
        except Exception:
            # API hiccup (bad token, rate limit, network) -> degrade gracefully
            answer_text = llm.extractive_answer(query, hits)
    else:
        answer_text = llm.extractive_answer(query, hits)

    sources = [
        {
            "source": h.get("metadata", {}).get("source", "unknown"),
            "snippet": h["text"][:240],
            "score": h.get("fusion_score"),
        }
        for h in hits
    ]
    return ChatResponse(answer=answer_text, sources=sources)


@app.delete("/api/reset")
def reset() -> dict:
    vector_store.reset()
    return {"status": "cleared"}


# ----------------------------- Frontend ------------------------------------- #
@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
