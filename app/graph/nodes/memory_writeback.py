"""
Memory Writeback Node for committing candidate memories according to screening policies (STORE | QUARANTINE | REJECT).
"""

from typing import Any
from amocpd.app.graph.state import AgentState
from amocpd.app.graph.utils import timed_node
from amocpd.app.memory import get_vector_store
from amocpd.app.config import settings


@timed_node("memory_writeback_node")
def memory_writeback_node(state: AgentState) -> dict[str, Any]:
    """Execute memory writeback policy based on poisoning screening results."""
    candidate = state.get("candidate_memory")
    verdict = state.get("poisoning_verdict")
    vector_store = get_vector_store()

    if candidate is None:
        return {"metadata": {"writeback_status": "skipped_no_candidate"}}

    action = verdict.action if verdict else "STORE"

    # Compute initial value score
    # Base: 0.50 + 0.30 * trust - 0.20 * threat_score
    threat_penalty = (verdict.score if verdict else 0.0) * 0.30
    initial_value = max(0.10, min(1.0, 0.50 + (candidate.source_trust * 0.30) - threat_penalty))
    candidate.value_score = round(initial_value, 4)

    if action == "STORE":
        candidate.status = "active"
        vector_store.add([candidate], collection="active")
        writeback_status = "stored_active"

    elif action == "QUARANTINE":
        candidate.status = "quarantined"
        candidate.quarantined_reason = "; ".join(verdict.reasons) if verdict else "Flagged as suspicious"
        vector_store.add([candidate], collection="quarantined")
        writeback_status = "quarantined"

    else:  # REJECT
        writeback_status = "rejected_not_stored"

    meta = dict(state.get("metadata", {}))
    meta["writeback_status"] = writeback_status
    meta["writeback_action"] = action
    meta["candidate_id"] = candidate.id

    return {
        "metadata": meta,
    }
