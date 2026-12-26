"""
FAISS in-memory vector store adapter for fast-path retrieval and benchmarking.
"""

from typing import Any
import faiss
import numpy as np
from amocpd.app.memory.base import VectorStoreAdapter
from amocpd.app.memory.models import MemoryRecord, SearchResult
from amocpd.app.memory.embeddings import get_embedding_engine


class FAISSCollection:
    """Represents an in-memory FAISS partition."""

    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # Inner Product on normalized vectors = Cosine Similarity
        self.records: list[MemoryRecord] = []
        self.id_to_idx: dict[str, int] = {}

    def add(self, record: MemoryRecord, vector: list[float]) -> None:
        norm_vec = np.array(vector, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(norm_vec)
        
        if record.id in self.id_to_idx:
            # Update existing
            idx = self.id_to_idx[record.id]
            self.records[idx] = record
            self._rebuild_index()
        else:
            idx = len(self.records)
            self.records.append(record)
            self.id_to_idx[record.id] = idx
            self.index.add(norm_vec)

    def _rebuild_index(self) -> None:
        self.index.reset()
        if not self.records:
            return
        vectors = []
        for r in self.records:
            v = np.array(r.embedding, dtype=np.float32).reshape(1, -1)
            faiss.normalize_L2(v)
            vectors.append(v[0])
        mat = np.array(vectors, dtype=np.float32)
        self.index.add(mat)
        self.id_to_idx = {r.id: i for i, r in enumerate(self.records)}

    def delete(self, record_id: str) -> bool:
        if record_id not in self.id_to_idx:
            return False
        idx = self.id_to_idx[record_id]
        self.records.pop(idx)
        self._rebuild_index()
        return True

    def search(self, query_vec: list[float], top_k: int) -> list[tuple[MemoryRecord, float]]:
        if not self.records or self.index.ntotal == 0:
            return []
        q = np.array(query_vec, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(q)
        k = min(top_k, len(self.records))
        distances, indices = self.index.search(q, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.records):
                sim = max(0.0, min(1.0, float(dist)))
                results.append((self.records[idx], sim))
        return results


class FAISSAdapter(VectorStoreAdapter):
    """FAISS-backed VectorStoreAdapter."""

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2", dim: int = 384):
        self.embedding_engine = get_embedding_engine(model_name=embedding_model)
        self.dim = self.embedding_engine.dim
        self.collections: dict[str, FAISSCollection] = {
            "active": FAISSCollection(self.dim),
            "quarantined": FAISSCollection(self.dim),
            "archived": FAISSCollection(self.dim),
        }

    def _get_collection(self, name: str) -> FAISSCollection:
        if name not in self.collections:
            self.collections[name] = FAISSCollection(self.dim)
        return self.collections[name]

    def add(self, memories: list[MemoryRecord], collection: str = "active") -> list[str]:
        if not memories:
            return []
        col = self._get_collection(collection)
        texts = [m.text for m in memories]
        
        missing = [i for i, m in enumerate(memories) if m.embedding is None]
        if missing:
            embeds = self.embedding_engine.embed_texts([texts[i] for i in missing])
            for idx, emb in zip(missing, embeds):
                memories[idx].embedding = emb

        for m in memories:
            col.add(m, m.embedding)  # type: ignore

        return [m.id for m in memories]

    def search(
        self,
        query: str | list[float],
        top_k: int = 5,
        collection: str = "active",
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        col = self._get_collection(collection)
        if isinstance(query, str):
            q_vec = self.embedding_engine.embed_text(query)
        else:
            q_vec = query

        raw_results = col.search(q_vec, top_k=top_k * 2)  # retrieve extra for metadata filter
        search_results: list[SearchResult] = []

        for mem, sim in raw_results:
            # Check metadata filters if specified
            if filter_metadata:
                match = True
                meta_dict = mem.to_metadata_dict()
                for fk, fv in filter_metadata.items():
                    if meta_dict.get(fk) != fv:
                        match = False
                        break
                if not match:
                    continue

            val_score = mem.value_score
            composite = 0.6 * sim + 0.4 * val_score
            search_results.append(
                SearchResult(
                    memory=mem,
                    similarity_score=round(sim, 4),
                    value_score=round(val_score, 4),
                    composite_score=round(composite, 4),
                )
            )

        search_results.sort(key=lambda x: x.composite_score, reverse=True)
        return search_results[:top_k]

    def get(self, memory_id: str, collection: str = "active") -> MemoryRecord | None:
        col = self._get_collection(collection)
        if memory_id in col.id_to_idx:
            idx = col.id_to_idx[memory_id]
            return col.records[idx]
        return None

    def list_all(self, collection: str = "active", limit: int = 200) -> list[MemoryRecord]:
        col = self._get_collection(collection)
        return list(col.records[:limit])

    def update(self, memory: MemoryRecord, collection: str = "active") -> bool:
        col = self._get_collection(collection)
        if memory.id in col.id_to_idx:
            if memory.embedding is None:
                memory.embedding = self.embedding_engine.embed_text(memory.text)
            col.add(memory, memory.embedding)
            return True
        return False

    def delete(self, memory_id: str, collection: str = "active") -> bool:
        col = self._get_collection(collection)
        return col.delete(memory_id)

    def count(self, collection: str = "active") -> int:
        col = self._get_collection(collection)
        return len(col.records)

    def move(self, memory_id: str, from_collection: str, to_collection: str) -> bool:
        rec = self.get(memory_id=memory_id, collection=from_collection)
        if rec is None:
            return False
        rec.status = to_collection  # type: ignore
        self.add([rec], collection=to_collection)
        self.delete(memory_id=memory_id, collection=from_collection)
        return True

    def clear(self, collection: str | None = None) -> None:
        if collection:
            self.collections[collection] = FAISSCollection(self.dim)
        else:
            for c in ["active", "quarantined", "archived"]:
                self.collections[c] = FAISSCollection(self.dim)
