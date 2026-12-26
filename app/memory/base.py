"""
Abstract base class for vector store adapters (ChromaDB, FAISS).
"""

from abc import ABC, abstractmethod
from typing import Any
from amocpd.app.memory.models import MemoryRecord, SearchResult


class VectorStoreAdapter(ABC):
    """Unified interface for vector storage and retrieval."""

    @abstractmethod
    def add(self, memories: list[MemoryRecord], collection: str = "active") -> list[str]:
        """Insert or update memory records."""
        pass

    @abstractmethod
    def search(
        self,
        query: str | list[float],
        top_k: int = 5,
        collection: str = "active",
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Perform semantic similarity search over specified collection."""
        pass

    @abstractmethod
    def get(self, memory_id: str, collection: str = "active") -> MemoryRecord | None:
        """Retrieve a specific memory by its ID."""
        pass

    @abstractmethod
    def list_all(self, collection: str = "active", limit: int = 200) -> list[MemoryRecord]:
        """List all memories in the given collection."""
        pass

    @abstractmethod
    def update(self, memory: MemoryRecord, collection: str = "active") -> bool:
        """Update an existing memory record in place."""
        pass

    @abstractmethod
    def delete(self, memory_id: str, collection: str = "active") -> bool:
        """Delete a memory record permanently."""
        pass

    @abstractmethod
    def count(self, collection: str = "active") -> int:
        """Count total items in a collection."""
        pass

    @abstractmethod
    def move(self, memory_id: str, from_collection: str, to_collection: str) -> bool:
        """Move a memory between collections (e.g. active -> quarantined)."""
        pass

    @abstractmethod
    def clear(self, collection: str | None = None) -> None:
        """Clear all records from a collection or all collections."""
        pass
