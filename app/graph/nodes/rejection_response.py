"""
Rejection Response Node for short-circuiting malicious inputs and outputting security refusals.
"""

from typing import Any
from amocpd.app.graph.state import AgentState
from amocpd.app.graph.utils import timed_node


@timed_node("rejection_response_node")
def rejection_response_node(state: AgentState) -> dict[str, Any]:
    """Generate safe security refusal response when context poisoning is detected."""
    verdict = state.get("poisoning_verdict")
    reasons_str = "; ".join(verdict.reasons) if verdict and verdict.reasons else "Security policy violation"

    refusal_message = (
        f"⚠️ [AMOCPD Security Shield]: Request Rejected.\n\n"
        f"Your input was flagged by the Context Poisoning Detection Ensemble as potentially malicious or containing prompt injection patterns.\n"
        f"• Risk Score: {verdict.score:.2f} / 1.00\n"
        f"• Verdict: {verdict.label.upper()}\n"
        f"• Reasons: {reasons_str}\n\n"
        f"This turn has been quarantined and isolated from the agent's long-term memory store."
    )

    return {
        "response": refusal_message,
    }
