"""
State definitions and event tracking for the LangGraph agent state machine.
"""

from datetime import datetime, timezone
from typing import Annotated, Any, Sequence
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from amocpd.app.memory.models import MemoryRecord
from amocpd.app.detection.models import PoisoningVerdict


class NodeEvent(BaseModel):
    """Audit log entry for a single LangGraph node transition."""

    node_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    input_summary: str = ""
    output_summary: str = ""
    latency_ms: float = 0.0
    status: str = "success"
    details: dict[str, Any] = Field(default_factory=dict)


def append_events(current: list[NodeEvent] | None, new_events: Sequence[NodeEvent] | NodeEvent) -> list[NodeEvent]:
    """Reducer function to append node events to the audit trail."""
    result = list(current) if current else []
    if isinstance(new_events, list):
        result.extend(new_events)
    elif isinstance(new_events, NodeEvent):
        result.append(new_events)
    return result


class AgentState(TypedDict, total=False):
    """Full execution state passed through the LangGraph StateGraph."""

    user_input: str
    conversation_id: str
    retrieved_memories: list[MemoryRecord]
    poisoning_verdict: PoisoningVerdict | None
    candidate_memory: MemoryRecord | None
    response: str | None
    trace: Annotated[list[NodeEvent], append_events]
    metadata: dict[str, Any]
