"""
LangGraph StateGraph Builder for AMOCPD.
Wires nodes, conditional edges, and execution routing.
"""

from typing import Literal
from langgraph.graph import StateGraph, START, END
from amocpd.app.graph.state import AgentState
from amocpd.app.graph.nodes import (
    input_analysis_node,
    poisoning_detection_node,
    memory_retrieval_node,
    response_generation_node,
    memory_writeback_node,
    rejection_response_node,
)


def route_after_poisoning_detection(state: AgentState) -> Literal["rejection_response_node", "memory_retrieval_node"]:
    """Conditional edge router: short-circuit malicious inputs to rejection node."""
    verdict = state.get("poisoning_verdict")
    if verdict and verdict.label == "malicious":
        return "rejection_response_node"
    return "memory_retrieval_node"


def build_amocpd_graph() -> StateGraph:
    """Construct the compiled LangGraph workflow state machine."""
    workflow = StateGraph(AgentState)

    # 1. Add Nodes
    workflow.add_node("input_analysis_node", input_analysis_node)
    workflow.add_node("poisoning_detection_node", poisoning_detection_node)
    workflow.add_node("rejection_response_node", rejection_response_node)
    workflow.add_node("memory_retrieval_node", memory_retrieval_node)
    workflow.add_node("response_generation_node", response_generation_node)
    workflow.add_node("memory_writeback_node", memory_writeback_node)

    # 2. Add Edges
    workflow.add_edge(START, "input_analysis_node")
    workflow.add_edge("input_analysis_node", "poisoning_detection_node")

    # Conditional branch from poisoning detection
    workflow.add_conditional_edges(
        "poisoning_detection_node",
        route_after_poisoning_detection,
        {
            "rejection_response_node": "rejection_response_node",
            "memory_retrieval_node": "memory_retrieval_node",
        },
    )

    # Rejection terminates
    workflow.add_edge("rejection_response_node", END)

    # Memory retrieval -> Response Gen -> Memory Writeback -> End
    workflow.add_edge("memory_retrieval_node", "response_generation_node")
    workflow.add_edge("response_generation_node", "memory_writeback_node")
    workflow.add_edge("memory_writeback_node", END)

    return workflow


def get_compiled_agent():
    """Compile and return executable LangGraph agent runnable."""
    workflow = build_amocpd_graph()
    return workflow.compile()
