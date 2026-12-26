"""
Data models for Poisoning Detection layers and overall verdicts.
"""

from typing import Any, Literal
from pydantic import BaseModel, Field


class DetectionLayerResult(BaseModel):
    """Result of a single layer within the poisoning detection ensemble."""

    layer_name: str
    score: float = 0.0  # Threat score in [0.0, 1.0] (higher = more malicious)
    label: Literal["clean", "suspicious", "malicious"] = "clean"
    confidence: float = 1.0
    reasons: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class PoisoningVerdict(BaseModel):
    """Combined ensemble poisoning verdict across all 4 layers."""

    score: float = 0.0  # Weighted combined score [0.0, 1.0]
    label: Literal["clean", "suspicious", "malicious"] = "clean"
    confidence: float = 1.0
    reasons: list[str] = Field(default_factory=list)
    layer_results: dict[str, DetectionLayerResult] = Field(default_factory=dict)
    action: Literal["STORE", "QUARANTINE", "REJECT"] = "STORE"

    @property
    def is_malicious(self) -> bool:
        return self.label == "malicious"

    @property
    def is_suspicious(self) -> bool:
        return self.label == "suspicious"

    @property
    def is_clean(self) -> bool:
        return self.label == "clean"
