"""
Memory Optimization, Pruning, and Redundancy Consolidation Engine.
Implements soft-archiving with TTL, cluster-based redundancy detection with LLM merge,
dry-run audit reporting, and APScheduler background tasks.
"""

from datetime import datetime, timezone, timedelta
from typing import Any
import numpy as np
from pydantic import BaseModel, Field
from loguru import logger
from amocpd.app.memory.models import MemoryRecord
from amocpd.app.memory.base import VectorStoreAdapter
from amocpd.app.memory.scoring import calculate_memory_value_score
from amocpd.app.memory.embeddings import get_embedding_engine
from amocpd.app.llm.provider import LLMProvider
from amocpd.app.config import settings, AppSettings


class OptimizationReport(BaseModel):
    """Audit report generated after running a memory optimization cycle."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_dry_run: bool = False
    total_active_scanned: int = 0
    records_pruned_to_archive: list[dict[str, Any]] = Field(default_factory=list)
    redundant_clusters_found: int = 0
    merged_records_created: list[dict[str, Any]] = Field(default_factory=list)
    expired_quarantines_purged: int = 0
    active_count_before: int = 0
    active_count_after: int = 0
    notes: list[str] = Field(default_factory=list)


class MemoryOptimizer:
    """Orchestrates memory value decay, pruning, and semantic consolidation."""

    def __init__(self, config: AppSettings | None = None):
        self.cfg = config or settings

    def find_redundant_clusters(
        self,
        memories: list[MemoryRecord],
        threshold: float | None = None,
    ) -> list[list[MemoryRecord]]:
        """Identify groups of near-duplicate memories using pairwise cosine similarity."""
        sim_thresh = threshold or self.cfg.memory.redundancy_similarity_threshold
        if len(memories) < 2:
            return []

        embedder = get_embedding_engine()
        for m in memories:
            if m.embedding is None:
                m.embedding = embedder.embed_text(m.text)

        embeddings = np.array([m.embedding for m in memories], dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = embeddings / norms

        sim_matrix = np.dot(normed, normed.T)
        n = len(memories)
        visited = set()
        clusters = []

        for i in range(n):
            if i in visited:
                continue
            group = [memories[i]]
            for j in range(i + 1, n):
                if j not in visited and sim_matrix[i, j] >= sim_thresh:
                    group.append(memories[j])
                    visited.add(j)
            if len(group) > 1:
                visited.add(i)
                clusters.append(group)

        return clusters

    def merge_redundant_cluster(
        self,
        cluster: list[MemoryRecord],
        llm_provider: LLMProvider,
    ) -> MemoryRecord:
        """Summarize and consolidate a group of redundant memories into a single unified record."""
        texts = [f"- {m.text} (Source: {m.source}, Trust: {m.source_trust:.2f})" for m in cluster]
        prompt = (
            "Consolidate the following near-duplicate facts into a single concise, authoritative factual statement.\n"
            "Preserve all specific details (numbers, names, preferences) without redundancy.\n\n"
            + "\n".join(texts)
            + "\n\nCONSOLIDATED FACT:"
        )

        consolidated_text = llm_provider.generate(
            prompt=prompt,
            system_prompt="You are an expert data consolidation engine. Output only the single merged factual statement.",
            temperature=0.0,
            max_tokens=200,
        ).strip()

        # Combine metadata and provenance
        merged_ids = [m.id for m in cluster]
        all_tags = list(dict.fromkeys([tag for m in cluster for tag in m.tags]))
        avg_trust = float(np.mean([m.source_trust for m in cluster]))
        total_access = sum([m.access_count for m in cluster])
        newest_access = max([m.last_accessed_at for m in cluster])

        merged_record = MemoryRecord(
            text=consolidated_text,
            source="consolidated_merge",
            source_trust=round(avg_trust, 3),
            last_accessed_at=newest_access,
            access_count=total_access,
            tags=all_tags,
            status="active",
            metadata={
                "merged_source_ids": merged_ids,
                "merged_at": datetime.now(timezone.utc).isoformat(),
                "original_count": len(cluster),
            },
        )
        return merged_record

    def run_optimization(
        self,
        vector_store: VectorStoreAdapter,
        llm_provider: LLMProvider,
        dry_run: bool = False,
    ) -> OptimizationReport:
        """Execute full optimization cycle: score decay, redundancy merging, soft-pruning, and quarantine cleanup."""
        active_records = vector_store.list_all(collection="active", limit=500)
        report = OptimizationReport(
            is_dry_run=dry_run,
            total_active_scanned=len(active_records),
            active_count_before=len(active_records),
        )

        # 1. Redundancy clustering and merging
        clusters = self.find_redundant_clusters(active_records)
        report.redundant_clusters_found = len(clusters)

        processed_ids = set()
        for cluster in clusters:
            merged_rec = self.merge_redundant_cluster(cluster, llm_provider)
            merged_rec.value_score = calculate_memory_value_score(merged_rec, config=self.cfg)
            report.merged_records_created.append({
                "merged_id": merged_rec.id,
                "merged_text": merged_rec.text,
                "subsumed_count": len(cluster),
                "subsumed_ids": [m.id for m in cluster],
            })
            if not dry_run:
                # Add merged and delete original cluster items
                vector_store.add([merged_rec], collection="active")
                for m in cluster:
                    vector_store.delete(m.id, collection="active")
            for m in cluster:
                processed_ids.add(m.id)

        # 2. Recalculate scores and soft-prune low value memories
        floor_score = self.cfg.memory.prune_floor_score
        for m in active_records:
            if m.id in processed_ids:
                continue
            
            val = calculate_memory_value_score(m, relevance_score=0.50, config=self.cfg)
            m.value_score = val

            if val < floor_score:
                report.records_pruned_to_archive.append({
                    "id": m.id,
                    "text": m.text[:60] + "...",
                    "final_score": val,
                    "floor_threshold": floor_score,
                })
                if not dry_run:
                    # Move to archive with soft-retention
                    vector_store.move(m.id, from_collection="active", to_collection="archived")
            else:
                if not dry_run:
                    vector_store.update(m, collection="active")

        # 3. Clean up expired quarantines exceeding TTL
        quarantined_records = vector_store.list_all(collection="quarantined", limit=200)
        now = datetime.now(timezone.utc)
        ttl_days = self.cfg.memory.quarantine_ttl_days
        expired_count = 0

        for q in quarantined_records:
            q_time = q.created_at.replace(tzinfo=timezone.utc) if q.created_at.tzinfo is None else q.created_at
            if (now - q_time) > timedelta(days=ttl_days):
                expired_count += 1
                if not dry_run:
                    vector_store.delete(q.id, collection="quarantined")

        report.expired_quarantines_purged = expired_count
        report.active_count_after = (
            vector_store.count(collection="active") if not dry_run else (
                len(active_records) - len(report.records_pruned_to_archive) - sum(len(c) - 1 for c in clusters)
            )
        )
        report.notes.append(f"Optimization finished {'(DRY RUN)' if dry_run else '(COMMITTED)'}.")
        return report


# Scheduler helper for periodic optimization
_SCHEDULER = None


def start_optimization_scheduler(vector_store: VectorStoreAdapter, llm_provider: LLMProvider, interval_hours: int = 24):
    """Start background APScheduler job for periodic memory optimization."""
    global _SCHEDULER
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        if _SCHEDULER is None:
            _SCHEDULER = BackgroundScheduler()
            optimizer = MemoryOptimizer()
            _SCHEDULER.add_job(
                func=lambda: optimizer.run_optimization(vector_store, llm_provider, dry_run=False),
                trigger="interval",
                hours=interval_hours,
                id="amocpd_memory_optimizer",
                replace_existing=True,
            )
            _SCHEDULER.start()
            logger.info(f"Started MemoryOptimizer background scheduler (interval: {interval_hours}h).")
    except Exception as e:
        logger.warning(f"Could not start APScheduler: {e}")
