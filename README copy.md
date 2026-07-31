# Resume RAG Copilot

A fully **open-source, local** Retrieval-Augmented Generation (RAG) app — like a
mini Copilot for resumes. Upload a resume, it gets **chunked + embedded + stored
in a local vector DB**. Ask questions in a chat UI; your prompt is embedded and
answered using **hybrid search (semantic + BM25)** feeding a **local LLM**.

Nothing leaves your machine.

## Stack (all open source)

| Layer          | Tool                                   |
| -------------- | -------------------------------------- |
| LLM            | [Ollama](https://ollama.com) — default `llama3.3:70b` (best open source); lighter options below |
| Embeddings     | `BAAI/bge-large-en-v1.5` via sentence-transformers (auto-falls back to local ONNX MiniLM if HuggingFace is unreachable) |
| Vector DB      | [ChromaDB](https://www.trychroma.com/) (local, persistent) |
| Lexical search | `rank-bm25`                            |
| Fusion         | Reciprocal Rank Fusion (RRF)           |
| Backend        | FastAPI + Uvicorn                      |
| Frontend       | Vanilla HTML / CSS / JS chat UI        |

> The embedding backend is **auto-detected**: on an open network it uses the
> top-ranked BGE model from HuggingFace; on a locked-down corporate network it
> silently falls back to ChromaDB's built-in ONNX MiniLM so the app still works.

## How it works

```
Upload → extract text → chunk (overlap) → embed → ChromaDB
Prompt → embed query
       → semantic search (vectors) + BM25 (keywords)
       → fuse with RRF → top-K chunks
       → LLM (Ollama) with context → answer + sources in UI
```

## Prerequisites

1. **Python 3.10+**
2. **Ollama** installed and running — https://ollama.com/download

   Pull the best model your hardware can handle, then set `RAG_LLM_MODEL` to it:

   | Model            | Quality              | RAM/VRAM needed |
   | ---------------- | -------------------- | --------------- |
   | `llama3.3:70b`   | Best (default)       | ~40 GB+         |
   | `qwen2.5:32b`    | Excellent            | ~20 GB          |
   | `qwen2.5:14b`    | Great                | ~12 GB          |
   | `llama3.1:8b`    | Very good            | ~8 GB           |
   | `llama3.2:3b`    | Good, fast           | ~4 GB           |

   ```powershell
   ollama pull llama3.3:70b      # or a lighter model from the table
   ```
   (Ollama serves on `http://localhost:11434` automatically.)
3. The embedding model downloads automatically on first upload
   (~1.3 GB for BGE-large, or ~90 MB for the ONNX fallback).

## Setup

```powershell
# from the project root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
uvicorn backend.main:app --reload
```

Then open **http://localhost:8000**.

1. Click **Upload resume** (PDF / DOCX / TXT / MD).
2. Ask questions in the chat, e.g.:
   - "What are the candidate's top skills?"
   - "Summarize the work experience."
   - "Does this person know Kubernetes?"

Answers include an expandable **sources** section showing the retrieved chunks.

## Configuration

Override any setting via environment variables (prefix `RAG_`) or a `.env` file:

```env
RAG_LLM_MODEL=qwen2.5:14b       # pick any model from the table above
RAG_EMBEDDING_BACKEND=auto      # auto | hf | onnx
RAG_EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
RAG_CHUNK_SIZE=800
RAG_TOP_K=5
RAG_OLLAMA_HOST=http://localhost:11434
```

See [backend/config.py](backend/config.py) for all options.

## Project structure

```
backend/
  config.py              # settings
  main.py                # FastAPI app + endpoints
  rag/
    document_processor.py # parse + chunk resumes
    embeddings.py         # local embedding model
    vector_store.py       # ChromaDB persistence
    hybrid_search.py      # semantic + BM25 + RRF
    llm.py                # Ollama chat client
frontend/
  index.html / style.css / app.js   # Copilot-like chat UI
data/                    # local uploads + Chroma DB (git-ignored)
```

## API

| Method | Endpoint       | Purpose                          |
| ------ | -------------- | -------------------------------- |
| GET    | `/api/health`  | status, LLM availability, sources |
| POST   | `/api/upload`  | upload + index a resume          |
| POST   | `/api/chat`    | ask a question (hybrid RAG)      |
| DELETE | `/api/reset`   | clear all indexed resumes        |

## Notes

- First run downloads the embedding model once (BGE-large ~1.3 GB, ONNX fallback ~90 MB).
- Collections are namespaced per embedding model, so switching models re-indexes
  cleanly — just re-upload your resume after switching.
- If the LLM shows "offline", make sure Ollama is running and the model is pulled.
  Without an LLM, chat still works in retrieval-only mode (returns best passages).
