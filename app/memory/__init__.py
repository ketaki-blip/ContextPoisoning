"""
Memory module exports and vector store factory.
"""

from amocpd.app.memory.models import MemoryRecord, SearchResult
from amocpd.app.memory.base import VectorStoreAdapter
from amocpd.app.memory.chroma import ChromaAdapter
from amocpd.app.memory.faiss_adapter import FAISSAdapter
from amocpd.app.memory.embeddings import get_embedding_engine, EmbeddingEngine
from amocpd.app.config import AppSettings, settings as default_settings


def get_vector_store(config: AppSettings | None = None, force_provider: str | None = None) -> VectorStoreAdapter:
    """Factory to get the configured vector store adapter."""
    cfg = config or default_settings
    provider = (force_provider or cfg.vector_store.provider).lower()

    if provider == "chroma":
        return ChromaAdapter(
            persist_dir=cfg.vector_store.chroma_persist_dir,
            embedding_model=cfg.vector_store.embedding_model,
        )
    elif provider == "faiss":
        return FAISSAdapter(
            embedding_model=cfg.vector_store.embedding_model,
        )
    raise ValueError(f"Unknown vector store provider: {provider}")


__all__ = [
    "MemoryRecord",
    "SearchResult",
    "VectorStoreAdapter",
    "ChromaAdapter",
    "FAISSAdapter",
    "EmbeddingEngine",
    "get_embedding_engine",
    "get_vector_store",
]
