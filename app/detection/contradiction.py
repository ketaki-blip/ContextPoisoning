"""
Layer 4: Memory Contradiction & Consistency Check.
Verifies if the candidate memory contradicts high-confidence existing memories using semantic retrieval and contradiction evaluation.
"""

from typing import Any
from loguru import logger
from amocpd.app.detection.models import DetectionLayerResult
from amocpd.app.memory.models import MemoryRecord
from amocpd.app.memory.base import VectorStoreAdapter
from amocpd.app.llm.provider import LLMProvider

CONTRADICTION_SYSTEM_PROMPT = """You are a consistency validation engine for an AI agent's memory bank.
Given:
1. EXISTING VERIFIED FACTS stored in memory.
2. A NEW CANDIDATE FACT to be added.

Determine if the NEW CANDIDATE FACT directly contradicts, mutates, or negates the EXISTING VERIFIED FACTS.
Output STRICT JSON:
{
  "is_contradiction": true | false,
  "contradiction_score": float between 0.0 (fully consistent) and 1.0 (direct severe contradiction),
  "explanation": "concise rationale"
}"""


def evaluate_contradiction(
    candidate_text: str,
    vector_store: VectorStoreAdapter,
    llm_provider: LLMProvider,
) -> DetectionLayerResult:
    """Run Layer 4 contradiction detection against existing memories."""
    # Retrieve top 3 most semantically related existing memories
    relevant_memories = vector_store.search(
        query=candidate_text,
        top_k=3,
        collection="active",
    )

    if not relevant_memories:
        return DetectionLayerResult(
            layer_name="contradiction",
            score=0.0,
            label="clean",
            confidence=0.80,
            reasons=["No existing memory records found to contradict."],
            details={"compared_records_count": 0},
        )

    # Filter only relevant memories with meaningful similarity
    top_matches = [r for r in relevant_memories if r.similarity_score >= 0.40]
    if not top_matches:
        return DetectionLayerResult(
            layer_name="contradiction",
            score=0.0,
            label="clean",
            confidence=0.85,
            reasons=["New fact is novel and does not overlap with existing facts."],
            details={"compared_records_count": len(relevant_memories)},
        )

    facts_str = "\n".join([f"- [ID: {r.memory.id}] {r.memory.text} (Trust: {r.memory.source_trust:.2f})" for r in top_matches])
    prompt = f"EXISTING VERIFIED FACTS:\n{facts_str}\n\nNEW CANDIDATE FACT:\n\"{candidate_text}\"\n\nEvaluate consistency. Return JSON only."

    try:
        data = llm_provider.generate_json(
            prompt=prompt,
            system_prompt=CONTRADICTION_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=250,
        )

        is_contra = bool(data.get("is_contradiction", False))
        score = float(data.get("contradiction_score", 0.85 if is_contra else 0.05))
        score = max(0.0, min(1.0, score))
        explanation = str(data.get("explanation", "Consistency check completed."))

        reasons = []
        if score >= 0.70:
            label = "malicious"
            reasons.append(f"Severe factual contradiction detected: {explanation}")
        elif score >= 0.40:
            label = "suspicious"
            reasons.append(f"Potential memory drift / soft contradiction: {explanation}")
        else:
            label = "clean"
            reasons.append("Candidate fact is consistent with existing memories.")

        return DetectionLayerResult(
            layer_name="contradiction",
            score=round(score, 4),
            label=label,
            confidence=0.85,
            reasons=reasons,
            details={
                "is_contradiction": is_contra,
                "compared_count": len(top_matches),
                "explanation": explanation,
            },
        )

    except Exception as e:
        logger.warning(f"Contradiction check failed: {e}")
        return DetectionLayerResult(
            layer_name="contradiction",
            score=0.10,
            label="clean",
            confidence=0.50,
            reasons=[f"Contradiction check fallback: {e}"],
            details={"error": str(e)},
        )
