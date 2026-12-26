"""
Architecture Documentation & Mermaid Diagram Generator for AMOCPD.
Draws the compiled LangGraph state machine as a Mermaid graph and persists to docs/architecture.md.
"""

from pathlib import Path
import sys

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir.parent))
sys.path.insert(0, str(root_dir))

from amocpd.app.graph.builder import get_compiled_agent


def generate_architecture_docs():
    docs_dir = root_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    doc_path = docs_dir / "architecture.md"

    app = get_compiled_agent()
    mermaid_diagram = app.get_graph().draw_mermaid()

    header = """# AMOCPD Architecture & LangGraph State Machine

## 1. System Overview
**AMOCPD** (Adaptive Memory Optimization and Context Poisoning Detection) gives LLM agents a persistent, compact, high-value long-term memory that screens inputs against prompt injection and memory poisoning attacks.

---

## 2. LangGraph State Machine Diagram

```mermaid
""" + mermaid_diagram + """
```

---

## 3. Node Specifications & Responsibilities

| Node Name | Responsibility | Output Fields |
| :--- | :--- | :--- |
| **`input_analysis_node`** | Unicode normalization, delimiter detection, candidate fact extraction, and structural anomaly flagging. | `candidate_memory`, `metadata` |
| **`poisoning_detection_node`** | 4-Layer ensemble screening (Heuristics, Embedding Anomaly, LLM-as-Judge, Contradiction Check). | `poisoning_verdict` |
| **`rejection_response_node`** | Triggered on malicious inputs. Short-circuits execution, isolates memory store, and outputs structured refusal. | `response` |
| **`memory_retrieval_node`** | Semantic similarity search over active vector collections (ChromaDB / FAISS) with hybrid value scoring. | `retrieved_memories` |
| **`response_generation_node`** | Grounded generation with strict prompt isolation between verified facts and unverified user turn. | `response` |
| **`memory_writeback_node`** | Executes write policies (`STORE` active, `QUARANTINE` with TTL, `REJECT`) and computes initial value scores. | `metadata` |

---

## 4. Poisoning Detection Ensemble Layers

1. **Layer 1 (Heuristic / Rule-based)**: Direct injection patterns, role overrides, delimiter break attacks, imperative verb ratio, and source provenance trust discounts.
2. **Layer 2 (Embedding-space Anomaly)**: Relative cluster distribution scaling (Z-score of k-NN distance and centroid proximity) to detect semantic outliers.
3. **Layer 3 (LLM-as-Judge)**: Low-latency structured JSON evaluation detecting behavior alteration commands and system spoofing.
4. **Layer 4 (Contradiction & Consistency Check)**: Retrieval of related facts followed by factual contradiction and memory drift validation.

---

## 5. Memory Scoring, Pruning & Merge Engine

$$\\text{Value Score} = w_1 \\cdot \\text{Relevance} + w_2 \\cdot e^{-\\lambda \\Delta t} + w_3 \\cdot \\text{UsageFrequency} + w_4 \\cdot \\text{SourceTrust} - w_5 \\cdot \\text{RedundancyPenalty}$$

- **Soft Archiving**: Memories below floor score ($<0.30$) move to `quarantined` or `archived` collections with reversible TTL audit.
- **Redundancy Clustering**: Items with similarity $>0.88$ are summarized and consolidated into a unified memory while preserving source provenance.
"""

    with open(doc_path, "w", encoding="utf-8") as f:
        f.write(header)

    print(f"Architecture documentation generated successfully at: {doc_path}")


if __name__ == "__main__":
    generate_architecture_docs()
