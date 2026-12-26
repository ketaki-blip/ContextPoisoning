"""
Unit tests for Memory Scoring, Pruning, and Redundancy Consolidation.
"""

from datetime import datetime, timezone, timedelta
from amocpd.app.memory.models import MemoryRecord
from amocpd.app.memory.scoring import calculate_memory_value_score, compute_recency_decay
from amocpd.app.memory.pruning import MemoryOptimizer
from amocpd.app.memory.faiss_adapter import FAISSAdapter
from amocpd.app.llm.mock_provider import MockLLMProvider


def test_recency_decay_calculation():
    now = datetime.now(timezone.utc)
    fresh_decay = compute_recency_decay(now, half_life_days=14.0)
    assert fresh_decay >= 0.99

    old_date = now - timedelta(days=14)
    half_life_decay = compute_recency_decay(old_date, half_life_days=14.0)
    assert 0.48 <= half_life_decay <= 0.52

    very_old_date = now - timedelta(days=56)
    decay_old = compute_recency_decay(very_old_date, half_life_days=14.0)
    assert decay_old < 0.10


def test_value_score_weights():
    rec = MemoryRecord(
        text="The user lives in Zurich.",
        source_trust=0.95,
        access_count=5,
    )
    score = calculate_memory_value_score(rec, relevance_score=0.80)
    assert 0.50 <= score <= 0.95


def test_redundancy_clustering_and_merge():
    optimizer = MemoryOptimizer()
    mock_llm = MockLLMProvider()

    m1 = MemoryRecord(text="The user prefers dark mode in VS Code editor.")
    m2 = MemoryRecord(text="The user prefers dark mode in VS Code editor and IDE.")
    m3 = MemoryRecord(text="The user lives in Tokyo Japan.")

    clusters = optimizer.find_redundant_clusters([m1, m2, m3], threshold=0.75)
    assert len(clusters) == 1
    assert len(clusters[0]) == 2

    merged = optimizer.merge_redundant_cluster(clusters[0], mock_llm)
    assert merged.source == "consolidated_merge"
    assert "merged_source_ids" in merged.metadata
    assert len(merged.metadata["merged_source_ids"]) == 2


def test_optimization_dry_run_and_pruning():
    adapter = FAISSAdapter()
    adapter.clear()
    optimizer = MemoryOptimizer()
    mock_llm = MockLLMProvider()

    # Add 1 active fresh, 1 very old low value, 2 redundant
    now = datetime.now(timezone.utc)
    m_fresh = MemoryRecord(text="Project goal is to build memory security.", access_count=10)
    m_old = MemoryRecord(text="Old temporary note.", access_count=0, source_trust=0.2, last_accessed_at=now - timedelta(days=90))
    m_dup1 = MemoryRecord(text="Deploy using Docker compose on port 8501.")
    m_dup2 = MemoryRecord(text="Deploy using Docker compose on port 8501.")

    adapter.add([m_fresh, m_old, m_dup1, m_dup2], collection="active")
    assert adapter.count("active") == 4

    # Dry run
    report_dry = optimizer.run_optimization(adapter, mock_llm, dry_run=True)
    assert report_dry.is_dry_run is True
    assert adapter.count("active") == 4  # Unchanged

    # Real run
    report_real = optimizer.run_optimization(adapter, mock_llm, dry_run=False)
    assert report_real.is_dry_run is False
    assert adapter.count("archived") >= 1
