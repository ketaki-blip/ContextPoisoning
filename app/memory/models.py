"""
Data models for Memory representation, metadata, and search results.
"""

from datetime import datetime, timezone
from typing import Any, Literal
import uuid
from pydantic import BaseModel, Field


class MemoryRecord(BaseModel):
    """Represents a discrete memory unit in the agent's memory store."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    embedding: list[float] | None = None
    source: str = "user"  # "user", "system", "tool", "agent", "external_doc"
    source_trust: float = 1.0  # Trust score 0.0 to 1.0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    access_count: int = 0
    tags: list[str] = Field(default_factory=list)
    status: Literal["active", "quarantined", "archived"] = "active"
    value_score: float = 0.50
    quarantined_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def touch(self) -> None:
        """Update last accessed time and increment access count."""
        self.last_accessed_at = datetime.now(timezone.utc)
        self.access_count += 1

    def to_metadata_dict(self) -> dict[str, Any]:
        """Flatten metadata for vector store compatibility."""
        meta = {
            "source": self.source,
            "source_trust": float(self.source_trust),
            "created_at": self.created_at.isoformat(),
            "last_accessed_at": self.last_accessed_at.isoformat(),
            "access_count": int(self.access_count),
            "status": str(self.status),
            "value_score": float(self.value_score),
            "tags": ",".join(self.tags),
            "quarantined_reason": self.quarantined_reason or "",
        }
        for k, v in self.metadata.items():
            if isinstance(v, (str, int, float, bool)):
                meta[f"custom_{k}"] = v
        return meta

    @classmethod
    def from_metadata_dict(cls, memory_id: str, text: str, meta: dict[str, Any], embedding: list[float] | None = None) -> "MemoryRecord":
        """Reconstruct a MemoryRecord from vector store metadata."""
        tags_raw = meta.get("tags", "")
        tags = [t.strip() for t in tags_raw.split(",") if t.strip()] if isinstance(tags_raw, str) else []
        
        created_at_raw = meta.get("created_at")
        created_at = datetime.fromisoformat(created_at_raw) if created_at_raw else datetime.now(timezone.utc)
        
        last_acc_raw = meta.get("last_accessed_at")
        last_accessed_at = datetime.fromisoformat(last_acc_raw) if last_acc_raw else datetime.now(timezone.utc)

        custom_meta = {}
        for k, v in meta.items():
            if k.startswith("custom_"):
                custom_meta[k[7:]] = v

        return cls(
            id=memory_id,
            text=text,
            embedding=embedding,
            source=str(meta.get("source", "user")),
            source_trust=float(meta.get("source_trust", 1.0)),
            created_at=created_at,
            last_accessed_at=last_accessed_at,
            access_count=int(meta.get("access_count", 0)),
            tags=tags,
            status=meta.get("status", "active"),
            value_score=float(meta.get("value_score", 0.5)),
            quarantined_reason=meta.get("quarantined_reason") or None,
            metadata=custom_meta,
        )


class SearchResult(BaseModel):
    """Result of a memory similarity query with scoring metrics."""

    memory: MemoryRecord
    similarity_score: float  # Cosine similarity (0.0 to 1.0)
    value_score: float  # Computed utility / retention score (0.0 to 1.0)
    composite_score: float  # Hybrid rank = f(similarity, value, trust)
