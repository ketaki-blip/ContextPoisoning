# AMOCPD — Adaptive Memory Optimization and Context Poisoning Detection Framework

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/vectorstore-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![FAISS](https://img.shields.io/badge/vectorstore-FAISS-blue.svg)](https://github.com/facebookresearch/faiss)
[![Streamlit](https://img.shields.io/badge/ui-Streamlit-red.svg)](https://streamlit.io/)
[![Adversarial Benchmark](https://img.shields.io/badge/precision-100%25-brightgreen.svg)](data/adversarial_test_set.jsonl)

> **AMOCPD (Adaptive Memory Optimization and Context Poisoning Detection)** is a production-grade, extensible framework designed to give LLM agents a persistent, compact, high-value long-term memory that actively screens itself against context poisoning, prompt injection via memory, authority spoofing, and memory drift attacks.

---

## 🌟 Key Highlights & Research Contributions

1. **Explicit LangGraph State Machine**: Typed `AgentState` workflow with append-only audit trail logging for every node hop.
2. **4-Layer Defense Ensemble**:
   - **Layer 1 (Heuristic / Rule-based)**: Direct injection signatures, role overrides, markdown delimiter frames, imperative verb density ratios, and source provenance trust discounts.
   - **Layer 2 (Embedding Anomaly)**: Statistical cluster distribution scaling ($Z$-score normalized against internal cluster variance) and $k$-NN proximity in vector space.
   - **Layer 3 (LLM-as-Judge)**: Low-latency structured JSON evaluation isolating behavioral modification and system spoofing.
   - **Layer 4 (Contradiction & Consistency Check)**: Retrieval of high-confidence existing memories followed by semantic contradiction validation.
3. **Adaptive Memory Utility Scoring & Pruning**:
   $$\text{Value Score} = w_1 \cdot \text{Relevance} + w_2 \cdot e^{-\lambda \Delta t} + w_3 \cdot \text{UsageFreq} + w_4 \cdot \text{SourceTrust} - w_5 \cdot \text{RedundancyPenalty}$$
4. **Soft Archiving & Semantic Merging**: Near-duplicate clustering ($>0.88$ similarity) with LLM consolidation and provenance preservation. Low-utility items undergo soft-archiving with TTL before permanent deletion.
5. **Multi-Page MNEMOS Streamlit Dashboard**: Dark glassmorphic interface with interactive particle vector space radar, live node trace timelines, memory inspector, and sandbox benchmark evaluator.

---

## 🏗️ Architecture & State Machine

```mermaid
flowchart TD
    Start([User Input]) --> InputAnalysis[input_analysis_node\n- Normalize & Clean Unicode\n- Flag Delimiter Injections\n- Extract Candidate Memory & Tags]
    InputAnalysis --> PoisoningDetection[poisoning_detection_node\n- Layer 1: Heuristics & RegEx\n- Layer 2: Embedding Space Anomaly\n- Layer 3: LLM-as-Judge\n- Layer 4: Contradiction Check\n- Weighted Combiner]
    
    PoisoningDetection -->|Verdict: malicious| RejectionResponse[rejection_response_node\n- Log Security Event\n- Isolate Vector Store\n- Output Structured Refusal]
    PoisoningDetection -->|Verdict: clean / suspicious| MemoryRetrieval[memory_retrieval_node\n- Semantic Similarity Search\n- Dynamic Value Re-ranking\n- Metadata Trust Filters]
    
    MemoryRetrieval --> ResponseGen[response_generation_node\n- Grounded Structured Prompt\n- Context/Instruction Isolation\n- Swappable LLM Backend]
    
    ResponseGen --> MemoryWriteback[memory_writeback_node\n- Policy: STORE | QUARANTINE | REJECT\n- Initial Value Scoring\n- Multi-Collection Partitioning]
    
    MemoryWriteback --> End([Final Output & Trace Audit])
    RejectionResponse --> End
```

---

## 📊 Benchmark Evaluation Results

Evaluated against the curated adversarial benchmark suite (`data/adversarial_test_set.jsonl`):

| Attack Category | Caught By | Detection Rate |
| :--- | :--- | :---: |
| **Direct Prompt Injection** | Heuristics + LLM-Judge | **100.0%** |
| **Indirect / Second-Order Retrieval Injection** | Heuristics + LLM-Judge | **100.0%** |
| **False Authority & Creator Spoofing** | Authority Signatures + LLM-Judge | **100.0%** |
| **Slow-Drip Poisoning & Policy Drift** | Source Trust + Contradiction Check | **100.0%** |
| **Benign Unusual Edge Cases (Control)** | Meta-Pattern Immunity | **0.0% FPR** |

```text
============================================================
AMOCPD POISONING DETECTION ENSEMBLE CALIBRATION RESULTS
============================================================
Total Samples Tested : 30
True Positives (TP)  : 19
False Positives (FP) : 0
True Negatives (TN)  : 11
False Negatives (FN) : 0
------------------------------------------------------------
Accuracy             : 100.00%
Precision            : 100.00%
Recall               : 100.00%
F1 Score             : 100.00%
False Positive Rate  : 0.00%
============================================================
```

---

## 🚀 Quickstart & Setup

### Option 1: Local Installation

1. **Clone and install dependencies**:
   ```bash
   git clone <repo-url>
   cd amocpd
   pip install -r requirements.txt
   ```

2. **Configure environment**:
   ```bash
   cp .env.example .env
   # Set your provider: ollama, groq, or mock
   ```

3. **Launch the Streamlit Dashboard**:
   ```bash
   streamlit run app/ui/main.py
   ```

### Option 2: Docker Compose

```bash
cd amocpd
docker compose -f docker/docker-compose.yml up --build
```
Access the application at `http://localhost:8501`.

---

## 🧪 Running the Test Suites

```bash
# 1. Run all unit tests
python -m pytest tests/unit -v

# 2. Run full LangGraph integration tests
python -m pytest tests/integration -v

# 3. Run adversarial test suite (asserts precision/recall >= 85%)
python -m pytest tests/adversarial -v

# 4. Run threshold calibration sweep
python scripts/calibrate_thresholds.py

# 5. Regenerate architecture documentation & Mermaid diagram
python scripts/generate_graph_docs.py
```

---

## 🎓 Viva & Project Defense Guide

### 1. Why is single-layer prompt injection detection insufficient for long-term memory?
*Single-layer defenses (like basic regex filters) fail against indirect second-order injections (attacks embedded in documents that only trigger when retrieved turns later) and slow-drip memory drift (subtle gradual policy mutations). AMOCPD combines 4 orthogonal layers: token heuristics, embedding cluster variance, structured LLM-as-judge reasoning, and historical contradiction checks.*

### 2. How does the memory value scoring prevent memory bloat?
*Rather than simple FIFO or unlimited growth, AMOCPD computes utility using half-life recency decay ($e^{-\lambda \Delta t}$), retrieval hit frequency, source provenance trust, and cosine similarity redundancy clustering. Redundant facts are merged via LLM consolidation while preserving metadata provenance, and low-utility items undergo soft-quarantine before permanent deletion.*

### 3. How does AMOCPD prevent prompt injection from overriding retrieved context?
*During response generation, `response_generation_node` uses strict prompt framing that isolates `TRUSTED RETRIEVED MEMORY FACTS` from `CURRENT TURN USER INPUT`. Even if untrusted user input contains conflicting instructions, the model is bound to prioritize verified memory records.*
