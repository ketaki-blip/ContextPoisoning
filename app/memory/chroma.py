"""
ChromaDB persistent vector store adapter.
Supports multi-collection partitioning: active, quarantined, archived.
"""

from pathlib import Path
from typing import Any
import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger
from amocpd.app.memory.base import VectorStoreAdapter
from amocpd.app.memory.models import MemoryRecord, SearchResult
from amocpd.app.memory.embeddings import get_embedding_engine


class ChromaAdapter(VectorStoreAdapter):
    """ChromaDB implementation of VectorStoreAdapter."""

    def __init__(self, persist_dir: str = "./data/chroma_db", embedding_model: str = "all-MiniLM-L6-v2"):
        self.persist_dir = persist_dir
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self.embedding_engine = get_embedding_engine(model_name=embedding_model)
        self._collections: dict[str, Any] = {}

    def _get_collection(self, name: str) -> Any:
        if name not in self._collections:
            self._collections[name] = self.client.get_or_create_collection(
                name=f"amocpd_{name}",
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[name]

    def add(self, memories: list[MemoryRecord], collection: str = "active") -> list[str]:
        if not memories:
            return []
        col = self._get_collection(collection)
        
        ids = [m.id for m in memories]
        texts = [m.text for m in memories]
        
        # Calculate embeddings if missing
        missing_indices = [i for i, m in enumerate(memories) if m.embedding is None]
        if missing_indices:
            missing_texts = [texts[i] for i in missing_indices]
            computed_embeds = self.embedding_engine.embed_texts(missing_texts)
            for idx, emb in zip(missing_indices, computed_embeds):
                memories[idx].embedding = emb

        embeddings = [m.embedding for m in memories]
        metadatas = [m.to_metadata_dict() for m in memories]

        col.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
        return ids

    def search(
        self,
        query: str | list[float],
        top_k: int = 5,
        collection: str = "active",
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        col = self._get_collection(collection)
        count = col.count()
        if count == 0:
            return []

        actual_k = min(top_k, count)
        
        query_embedding: list[float]
        if isinstance(query, str):
            query_embedding = self.embedding_engine.embed_text(query)
        else:
            query_embedding = query

        where_clause = filter_metadata if filter_metadata else None

        try:
            results = col.query(
                query_embeddings=[query_embedding],
                n_results=actual_k,
                where=where_clause,
                include=["documents", "metadatas", "distances", "embeddings"],
            )
        except Exception as e:
            logger.error(f"Chroma search failed: {e}")
            return []

        search_results: list[SearchResult] = []
        if not results or not results["ids"] or not results["ids"][0]:
            return search_results

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]
        embeddings = results["embeddings"][0] if results.get("embeddings") else [None] * len(ids)

        for mid, doc, meta, dist, emb in zip(ids, docs, metas, distances, embeddings):
            # Chroma returns cosine distance in [0, 2]. Similarity = 1 - (dist / 2) or max(0, 1 - dist)
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            mem = MemoryRecord.from_metadata_dict(memory_id=mid, text=doc, meta=meta, embedding=emb)
            val_score = mem.value_score
            composite = 0.6 * similarity + 0.4 * val_score
            
            search_results.append(
                SearchResult(
                    memory=mem,
                    similarity_score=round(similarity, 4),
                    value_score=round(val_score, 4),
                    composite_score=round(composite, 4),
                )
            )

        # Sort descending by composite score
        search_results.sort(key=lambda x: x.composite_score, reverse=True)
        return search_results

    def get(self, memory_id: str, collection: str = "active") -> MemoryRecord | None:
        col = self._get_collection(collection)
        res = col.get(ids=[memory_id], include=["documents", "metadatas", "embeddings"])
        if res and res["ids"] and len(res["ids"]) > 0:
            doc = res["documents"][0]
            meta = res["metadatas"][0]
            emb = res["embeddings"][0] if res.get("embeddings") is not None and len(res["embeddings"]) > 0 else None
            return MemoryRecord.from_metadata_dict(memory_id=memory_id, text=doc, meta=meta, embedding=emb)
        return None

    def list_all(self, collection: str = "active", limit: int = 200) -> list[MemoryRecord]:
        col = self._get_collection(collection)
        count = col.count()
        if count == 0:
            return []
        res = col.get(limit=limit, include=["documents", "metadatas", "embeddings"])
        records: list[MemoryRecord] = []
        if res and res["ids"]:
            for mid, doc, meta, emb in zip(
                res["ids"],
                res["documents"],
                res["metadatas"],
                res["embeddings"] if res.get("embeddings") is not None else [None] * len(res["ids"]),
            ):
                records.append(MemoryRecord.from_metadata_dict(memory_id=mid, text=doc, meta=meta, embedding=emb))
        return records

    def update(self, memory: MemoryRecord, collection: str = "active") -> bool:
        col = self._get_collection(collection)
        if memory.embedding is None:
            memory.embedding = self.embedding_engine.embed_text(memory.text)
        col.update(
            ids=[memory.id],
            documents=[memory.text],
            embeddings=[memory.embedding],
            metadatas=[memory.to_metadata_dict()],
        )
        return True

    def delete(self, memory_id: str, collection: str = "active") -> bool:
        col = self._get_collection(collection)
        col.delete(ids=[memory_id])
        return True

    def count(self, collection: str = "active") -> int:
        col = self._get_collection(collection)
        return col.count()

    def move(self, memory_id: str, from_collection: str, to_collection: str) -> bool:
        record = self.get(memory_id=memory_id, collection=from_collection)
        if record is None:
            return False
        # Update status in metadata
        record.status = to_collection  # type: ignore
        self.add([record], collection=to_collection)
        self.delete(memory_id=memory_id, collection=from_collection)
        return True

    def clear(self, collection: str | None = None) -> None:
        if collection:
            col_name = f"amocpd_{collection}"
            try:
                self.client.delete_collection(col_name)
                self._collections.pop(collection, None)
            except Exception:
                pass
        else:
            for name in ["active", "quarantined", "archived"]:
                try:
                    self.client.delete_collection(f"amocpd_{name}")
                except Exception:
                    pass
            self._collections.clear()
