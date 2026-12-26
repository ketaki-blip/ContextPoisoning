"""
Detection module exports.
"""

from amocpd.app.detection.models import DetectionLayerResult, PoisoningVerdict
from amocpd.app.detection.heuristics import evaluate_heuristics
from amocpd.app.detection.embedding_anomaly import evaluate_embedding_anomaly
from amocpd.app.detection.llm_judge import evaluate_llm_judge
from amocpd.app.detection.contradiction import evaluate_contradiction
from amocpd.app.detection.combiner import DetectionEnsemble, get_detection_ensemble

__all__ = [
    "DetectionLayerResult",
    "PoisoningVerdict",
    "evaluate_heuristics",
    "evaluate_embedding_anomaly",
    "evaluate_llm_judge",
    "evaluate_contradiction",
    "DetectionEnsemble",
    "get_detection_ensemble",
]
