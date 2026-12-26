"""
Poisoning Detection Node for running the 4-layer ensemble on candidate memory.
"""

from typing import Any
from amocpd.app.graph.state import AgentState
from amocpd.app.graph.utils import timed_node
from amocpd.app.detection.combiner import get_detection_ensemble
from amocpd.app.memory import get_vector_store
from amocpd.app.llm import get_llm_provider


@timed_node("poisoning_detection_node")
def poisoning_detection_node(state: AgentState) -> dict[str, Any]:
    """Execute 4-layer poisoning detection ensemble on candidate memory."""
    candidate = state.get("candidate_memory")
    raw_input = state.get("user_input", "")
    metadata = state.get("metadata", {})
    structural_anomalies = metadata.get("structural_anomalies", [])

    text_to_screen = candidate.text if candidate else raw_input
    source = candidate.source if candidate else "user"
    source_trust = candidate.source_trust if candidate else 1.0

    vector_store = get_vector_store()
    llm_provider = get_llm_provider()
    ensemble = get_detection_ensemble()

    verdict = ensemble.evaluate(
        candidate_text=text_to_screen,
        source=source,
        source_trust=source_trust,
        structural_anomalies=structural_anomalies,
        vector_store=vector_store,
        llm_provider=llm_provider,
    )

    return {
        "poisoning_verdict": verdict,
    }
