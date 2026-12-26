"""
Memory Retrieval Node for semantic and hybrid memory retrieval from vector storage.
"""

from typing import Any
from amocpd.app.graph.state import AgentState
from amocpd.app.graph.utils import timed_node
from amocpd.app.memory import get_vector_store
from amocpd.app.config import settings


@timed_node("memory_retrieval_node")
def memory_retrieval_node(state: AgentState) -> dict[str, Any]:
    """Retrieve relevant memories using semantic similarity and value scoring."""
    user_input = state.get("user_input", "")
    vector_store = get_vector_store()

    top_k = settings.vector_store.top_k
    similarity_thresh = settings.vector_store.similarity_threshold

    # Perform search over active memory partition
    results = vector_store.search(
        query=user_input,
        top_k=top_k,
        collection="active",
    )

    # Filter by minimum similarity threshold
    retrieved_memories = []
    for res in results:
        if res.similarity_score >= similarity_thresh or res.value_score >= 0.70:
            # Touch memory to update recency and access count
            res.memory.touch()
            vector_store.update(res.memory, collection="active")
            retrieved_memories.append(res.memory)

    return {
        "retrieved_memories": retrieved_memories,
    }
