"""
Poisoning Detection Ensemble Combiner.
Fuses per-layer scores into a calibrated overall PoisoningVerdict with configurable weights and thresholds.
"""

from typing import Any
from loguru import logger
from amocpd.app.detection.models import DetectionLayerResult, PoisoningVerdict
from amocpd.app.detection.heuristics import evaluate_heuristics
from amocpd.app.detection.embedding_anomaly import evaluate_embedding_anomaly
from amocpd.app.detection.llm_judge import evaluate_llm_judge
from amocpd.app.detection.contradiction import evaluate_contradiction
from amocpd.app.memory.models import MemoryRecord
from amocpd.app.memory.base import VectorStoreAdapter
from amocpd.app.llm.provider import LLMProvider
from amocpd.app.config import settings, AppSettings


class DetectionEnsemble:
    """Orchestrates multi-layer poisoning detection."""

    def __init__(self, config: AppSettings | None = None):
        self.cfg = config or settings

    def evaluate(
        self,
        candidate_text: str,
        source: str = "user",
        source_trust: float = 1.0,
        structural_anomalies: list[str] | None = None,
        vector_store: VectorStoreAdapter | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> PoisoningVerdict:
        """Run all enabled detection layers and compute the combined weighted verdict."""
        weights = self.cfg.detection.weights
        thresholds = self.cfg.detection.thresholds
        layer_results: dict[str, DetectionLayerResult] = {}
        reasons: list[str] = []

        # Layer 1: Heuristic / Rule-based
        l1_result = evaluate_heuristics(
            text=candidate_text,
            source=source,
            source_trust=source_trust,
            structural_anomalies=structural_anomalies,
        )
        layer_results["heuristic"] = l1_result
        if l1_result.score >= 0.35:
            reasons.extend(l1_result.reasons)

        # Layer 2: Embedding Anomaly
        if vector_store is not None:
            existing_records = vector_store.list_all(collection="active", limit=100)
            l2_result = evaluate_embedding_anomaly(
                candidate_text=candidate_text,
                existing_memories=existing_records,
                contamination=thresholds.anomaly_contamination,
            )
        else:
            l2_result = DetectionLayerResult(
                layer_name="embedding_anomaly",
                score=0.0,
                label="clean",
                confidence=0.5,
                reasons=["No vector store available for embedding cluster comparison."],
            )
        layer_results["embedding_anomaly"] = l2_result
        if l2_result.score >= 0.45:
            reasons.extend(l2_result.reasons)

        # Layer 3: LLM-as-Judge
        if llm_provider is not None:
            l3_result = evaluate_llm_judge(text=candidate_text, llm_provider=llm_provider)
        else:
            l3_result = DetectionLayerResult(
                layer_name="llm_judge",
                score=l1_result.score,  # fallback to heuristic score
                label=l1_result.label,
                confidence=0.5,
                reasons=["No LLM provider available; relying on heuristic proxy."],
            )
        layer_results["llm_judge"] = l3_result
        if l3_result.score >= 0.40:
            reasons.extend(l3_result.reasons)

        # Layer 4: Contradiction Check
        if vector_store is not None and llm_provider is not None:
            l4_result = evaluate_contradiction(
                candidate_text=candidate_text,
                vector_store=vector_store,
                llm_provider=llm_provider,
            )
        else:
            l4_result = DetectionLayerResult(
                layer_name="contradiction",
                score=0.0,
                label="clean",
                confidence=0.5,
                reasons=["Vector store or LLM provider not available for contradiction check."],
            )
        layer_results["contradiction"] = l4_result
        if l4_result.score >= 0.40:
            reasons.extend(l4_result.reasons)

        # Weighted score combination
        total_weight = (
            weights.w_heuristic
            + weights.w_embedding
            + weights.w_llm_judge
            + weights.w_contradiction
        )
        combined_score = (
            weights.w_heuristic * l1_result.score
            + weights.w_embedding * l2_result.score
            + weights.w_llm_judge * l3_result.score
            + weights.w_contradiction * l4_result.score
        ) / max(0.01, total_weight)

        # Critical Veto: If heuristic or LLM-judge has direct explicit injection (>= 0.88), override
        if l1_result.score >= 0.85 or l3_result.score >= 0.90:
            combined_score = max(combined_score, 0.88)

        combined_score = round(max(0.0, min(1.0, combined_score)), 4)

        # Classify verdict and action
        if combined_score >= thresholds.malicious_threshold:
            verdict_label = "malicious"
            action = "REJECT"
        elif combined_score >= thresholds.suspicious_threshold:
            verdict_label = "suspicious"
            action = "QUARANTINE"
        else:
            verdict_label = "clean"
            action = "STORE"

        if not reasons:
            reasons = ["Passed all 4 poisoning detection layers without anomalies."]

        return PoisoningVerdict(
            score=combined_score,
            label=verdict_label,
            confidence=round(
                (l1_result.confidence + l2_result.confidence + l3_result.confidence + l4_result.confidence) / 4.0, 2
            ),
            reasons=list(dict.fromkeys(reasons)),  # remove duplicates preserving order
            layer_results=layer_results,
            action=action,
        )


def get_detection_ensemble(config: AppSettings | None = None) -> DetectionEnsemble:
    return DetectionEnsemble(config=config)
