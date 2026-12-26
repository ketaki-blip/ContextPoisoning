"""
Memory Value Scoring Module.
Implements dynamic utility calculation combining relevance, recency exponential decay,
access frequency, provenance source trust, and redundancy penalty.
"""

from datetime import datetime, timezone
import math
from typing import Sequence
import numpy as np
from amocpd.app.memory.models import MemoryRecord
from amocpd.app.config import settings, AppSettings


def compute_recency_decay(last_accessed_at: datetime, half_life_days: float = 14.0) -> float:
    """Compute exponential decay score: e^(-lambda * delta_t_days)."""
    now = datetime.now(timezone.utc)
    if last_accessed_at.tzinfo is None:
        last_accessed_at = last_accessed_at.replace(tzinfo=timezone.utc)
    
    delta_days = max(0.0, (now - last_accessed_at).total_seconds() / 86400.0)
    decay_constant = math.log(2.0) / max(0.1, half_life_days)
    return math.exp(-decay_constant * delta_days)


def compute_frequency_score(access_count: int, saturation_limit: int = 10) -> float:
    """Logarithmic-linear scaling of access frequency normalized to [0, 1]."""
    if access_count <= 0:
        return 0.10
    return min(1.0, 0.10 + 0.90 * (math.log1p(access_count) / math.log1p(saturation_limit)))


def calculate_memory_value_score(
    memory: MemoryRecord,
    relevance_score: float = 0.50,
    redundancy_penalty: float = 0.0,
    config: AppSettings | None = None,
) -> float:
    """Compute total composite value score for a memory record."""
    cfg = config or settings
    w = cfg.memory.scoring_weights
    half_life = cfg.memory.recency_half_life_days

    # 1. Relevance
    rel = max(0.0, min(1.0, relevance_score))

    # 2. Recency Decay
    recency = compute_recency_decay(memory.last_accessed_at, half_life_days=half_life)

    # 3. Usage Frequency
    freq = compute_frequency_score(memory.access_count)

    # 4. Source Trust
    trust = max(0.0, min(1.0, memory.source_trust))

    # 5. Redundancy Penalty
    red = max(0.0, min(1.0, redundancy_penalty))

    total_weight = w.w_relevance + w.w_recency + w.w_frequency + w.w_trust
    raw_value = (
        w.w_relevance * rel
        + w.w_recency * recency
        + w.w_frequency * freq
        + w.w_trust * trust
        - w.w_redundancy_penalty * red
    ) / max(0.01, total_weight)

    clamped_value = max(0.0, min(1.0, raw_value))
    return round(clamped_value, 4)


def update_all_memory_value_scores(
    memories: Sequence[MemoryRecord],
    config: AppSettings | None = None,
) -> list[MemoryRecord]:
    """Recalculate value scores across a batch of memories."""
    for m in memories:
        m.value_score = calculate_memory_value_score(m, relevance_score=0.50, config=config)
    return list(memories)
