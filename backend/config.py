"""Application configuration.

All settings can be overridden with environment variables (or a .env file).
Everything defaults to a fully local, open-source stack.
"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root = the folder that contains the `backend` package.
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # --- Storage ---
    data_dir: Path = DATA_DIR
    upload_dir: Path = DATA_DIR / "uploads"
    chroma_dir: Path = DATA_DIR / "chroma"
    collection_name: str = "resumes"

    # --- Embeddings ---
    # backend: "auto" (HF, fall back to ONNX), "hf", or "onnx"
    embedding_backend: str = "auto"
    # best open-source retrieval model (used when the HF backend is active)
    embedding_model: str = "BAAI/bge-large-en-v1.5"

    # --- Chunking ---
    chunk_size: int = 800          # characters per chunk
    chunk_overlap: int = 150       # overlap between consecutive chunks

    # --- Retrieval ---
    top_k: int = 5                 # final chunks passed to the LLM
    candidate_k: int = 20          # candidates pulled from each retriever before fusion
    rrf_k: int = 60                # reciprocal-rank-fusion constant

    # --- LLM (Ollama, open source) ---
    ollama_host: str = "http://localhost:11434"
    # Best open-source instruct model on Ollama. Needs ~40 GB RAM/VRAM.
    # Lighter picks: qwen2.5:32b, qwen2.5:14b, llama3.1:8b (see README).
    llm_model: str = "llama3.3:70b"
    llm_temperature: float = 0.2

    def ensure_dirs(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
