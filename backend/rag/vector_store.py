"""Local persistent vector store backed by ChromaDB (open source)."""
from __future__ import annotations

import uuid
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.config import settings
from backend.rag import embeddings


@lru_cache(maxsize=1)
def _client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(settings.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
    )


def _collection():
    # Namespaced per embedding model so switching models never mixes
    # incompatible vector dimensions in one collection.
    return _client().get_or_create_collection(
        name=f"{settings.collection_name}_{embeddings.model_tag()}",
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[str], source: str) -> int:
    """Embed and store chunks. Returns the number of chunks added."""
    if not chunks:
        return 0

    vectors = embeddings.embed_texts(chunks)
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]

    _collection().add(
        ids=ids,
        documents=chunks,
        embeddings=vectors,
        metadatas=metadatas,
    )
    return len(chunks)


def semantic_search(query: str, k: int) -> list[dict]:
    """Return the top-k chunks by cosine similarity."""
    collection = _collection()
    if collection.count() == 0:
        return []

    query_vec = embeddings.embed_query(query)
    result = collection.query(
        query_embeddings=[query_vec],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]
    ids = result["ids"][0]

    hits = []
    for _id, doc, meta, dist in zip(ids, docs, metas, dists):
        hits.append(
            {
                "id": _id,
                "text": doc,
                "metadata": meta,
                "score": 1.0 - float(dist),  # cosine distance -> similarity
            }
        )
    return hits


def get_all_documents() -> list[dict]:
    """Return every stored chunk (used to build the BM25 lexical index)."""
    collection = _collection()
    if collection.count() == 0:
        return []
    result = collection.get(include=["documents", "metadatas"])
    return [
        {"id": _id, "text": doc, "metadata": meta}
        for _id, doc, meta in zip(result["ids"], result["documents"], result["metadatas"])
    ]


def list_sources() -> list[str]:
    """Return the distinct resume file names currently indexed."""
    seen = {d["metadata"].get("source") for d in get_all_documents()}
    return sorted(s for s in seen if s)


def reset() -> None:
    """Delete the whole collection (all indexed resumes)."""
    _client().delete_collection(f"{settings.collection_name}_{embeddings.model_tag()}")
