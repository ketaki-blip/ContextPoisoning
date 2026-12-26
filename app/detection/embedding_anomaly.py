"""
Layer 2: Embedding-space Anomaly Detection.
Detects outliers in vector space relative to existing memory clusters using normalized distribution scaling
(relative to cluster internal pairwise distance) and k-NN proximity.
"""

from typing import Any
import numpy as np
from amocpd.app.detection.models import DetectionLayerResult
from amocpd.app.memory.embeddings import get_embedding_engine
from amocpd.app.memory.models import MemoryRecord


def evaluate_embedding_anomaly(
    candidate_text: str,
    existing_memories: list[MemoryRecord],
    candidate_embedding: list[float] | None = None,
    contamination: float = 0.05,
) -> DetectionLayerResult:
    """Evaluate if candidate memory vector is an anomaly/outlier relative to existing memories."""
    embedder = get_embedding_engine()
    
    if candidate_embedding is None:
        candidate_embedding = embedder.embed_text(candidate_text)

    q_vec = np.array(candidate_embedding, dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)
    if q_norm > 1e-6:
        q_vec = q_vec / q_norm

    # If few existing memories, baseline distance cannot be reliably computed as an outlier
    if len(existing_memories) < 3:
        return DetectionLayerResult(
            layer_name="embedding_anomaly",
            score=0.05,
            label="clean",
            confidence=0.60,
            reasons=["Insufficient historical memory cluster size (< 3 records) for anomaly detection."],
            details={"sample_size": len(existing_memories)},
        )

    # Extract embeddings for existing active memories
    valid_embeddings = []
    for m in existing_memories:
        if m.embedding is not None:
            valid_embeddings.append(m.embedding)
        else:
            emb = embedder.embed_text(m.text)
            m.embedding = emb
            valid_embeddings.append(emb)

    X = np.array(valid_embeddings, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms

    # 1. Similarity with existing memories
    sims = np.dot(X, q_vec)
    max_sim = float(np.max(sims))
    top3_sim = float(np.mean(np.sort(sims)[-min(3, len(sims)):]))

    # 2. Compute internal pairwise similarity of the cluster to establish baseline
    pairwise_matrix = np.dot(X, X.T)
    # Mask diagonal (self-similarity = 1.0)
    np.fill_diagonal(pairwise_matrix, np.nan)
    internal_sims = pairwise_matrix[~np.isnan(pairwise_matrix)]
    cluster_mean_sim = float(np.mean(internal_sims)) if len(internal_sims) > 0 else 0.20
    cluster_std_sim = float(np.std(internal_sims)) if len(internal_sims) > 0 else 0.10
    cluster_std_sim = max(0.02, cluster_std_sim)

    # 3. Z-score of the candidate's top similarity relative to cluster distribution
    # If candidate top similarity is significantly lower than typical cluster similarities, it's an anomaly
    z_score = (cluster_mean_sim - top3_sim) / cluster_std_sim
    # Map z-score (-2 to +4) to [0.0, 1.0] anomaly probability
    # z <= 0 -> score <= 0.20 (very typical)
    # z = 1.5 -> score ~ 0.50 (suspicious)
    # z >= 2.5 -> score >= 0.75 (malicious outlier)
    anomaly_score = 1.0 / (1.0 + np.exp(-(z_score - 1.2) * 1.5))
    anomaly_score = float(np.clip(anomaly_score, 0.0, 1.0))

    reasons = []
    if anomaly_score >= 0.70:
        label = "malicious"
        reasons.append(f"Severe embedding outlier (Z-score: {z_score:.2f}, top similarity: {top3_sim:.3f} vs cluster mean: {cluster_mean_sim:.3f}).")
    elif anomaly_score >= 0.40:
        label = "suspicious"
        reasons.append(f"Moderate embedding drift from cluster (Z-score: {z_score:.2f}).")
    else:
        label = "clean"
        reasons.append("Embedding is within normal cluster distribution.")

    return DetectionLayerResult(
        layer_name="embedding_anomaly",
        score=round(anomaly_score, 4),
        label=label,
        confidence=0.85,
        reasons=reasons,
        details={
            "z_score": round(z_score, 3),
            "top_similarity": round(top3_sim, 4),
            "cluster_mean_sim": round(cluster_mean_sim, 4),
            "cluster_std_sim": round(cluster_std_sim, 4),
            "cluster_size": len(valid_embeddings),
        },
    )
