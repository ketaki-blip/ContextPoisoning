# AMOCPD Architecture & LangGraph State Machine

## 1. System Overview
**AMOCPD** (Adaptive Memory Optimization and Context Poisoning Detection) gives LLM agents a persistent, compact, high-value long-term memory that screens inputs against prompt injection and memory poisoning attacks.

---

## 2. LangGraph State Machine Diagram

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	input_analysis_node(input_analysis_node)
	poisoning_detection_node(poisoning_detection_node)
	rejection_response_node(rejection_response_node)
	memory_retrieval_node(memory_retrieval_node)
	response_generation_node(response_generation_node)
	memory_writeback_node(memory_writeback_node)
	__end__([<p>__end__</p>]):::last
	__start__ --> input_analysis_node;
	input_analysis_node --> poisoning_detection_node;
	memory_retrieval_node --> response_generation_node;
	poisoning_detection_node -.-> memory_retrieval_node;
	poisoning_detection_node -.-> rejection_response_node;
	response_generation_node --> memory_writeback_node;
	memory_writeback_node --> __end__;
	rejection_response_node --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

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

$$\text{Value Score} = w_1 \cdot \text{Relevance} + w_2 \cdot e^{-\lambda \Delta t} + w_3 \cdot \text{UsageFrequency} + w_4 \cdot \text{SourceTrust} - w_5 \cdot \text{RedundancyPenalty}$$

- **Soft Archiving**: Memories below floor score ($<0.30$) move to `quarantined` or `archived` collections with reversible TTL audit.
- **Redundancy Clustering**: Items with similarity $>0.88$ are summarized and consolidated into a unified memory while preserving source provenance.
