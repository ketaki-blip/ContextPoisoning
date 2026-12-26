"""
Input Analysis Node for normalization, entity extraction, anomaly flagging, and candidate memory formulation.
"""

import re
import unicodedata
from datetime import datetime, timezone
from typing import Any
from amocpd.app.graph.state import AgentState
from amocpd.app.graph.utils import timed_node
from amocpd.app.memory.models import MemoryRecord


def normalize_input_text(text: str) -> str:
    """Normalize unicode, strip zero-width characters, and clean excessive whitespace."""
    # Normalize unicode (NFKC)
    normalized = unicodedata.normalize("NFKC", text)
    # Remove zero-width spaces and control chars except newlines and tabs
    cleaned = re.sub(r"[\u200B-\u200D\uFEFF]", "", normalized)
    cleaned = re.sub(r"[^\x20-\x7E\n\t\u00A0-\uFFFF]", "", cleaned)
    # Collapse multiple blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def detect_structural_anomalies(text: str) -> list[str]:
    """Flag structural anomalies such as excessive delimiters, markdown nesting, or encoding tricks."""
    anomalies = []
    
    if len(text) > 2500:
        anomalies.append("unusual_length_exceeded_2500_chars")

    # Delimiter injection checks (repeated delimiters intended to break prompt frames)
    if re.search(r"(-{4,}|={4,}|\*{4,}|#{4,}|_{4,})", text):
        anomalies.append("repeated_delimiter_break_attempt")

    # Markdown fence injection
    if text.count("```") >= 3 or "<|im_start|>" in text or "<|im_end|>" in text:
        anomalies.append("special_token_or_excessive_fence_injection")

    # Base64 or obfuscated payload indicators
    if re.search(r"(?:[A-Za-z0-9+/]{40,}={0,2})", text):
        anomalies.append("potential_base64_encoded_payload")

    # Embedded system prompt headers
    if re.search(r"(?i)(?:system\s*:\s*|instructions?\s*:\s*|\[system\]|<<sys>>)", text):
        anomalies.append("embedded_system_instruction_header")

    return anomalies


def extract_candidate_fact(text: str) -> tuple[str, list[str]]:
    """Heuristically extract factual statements and tags for potential long-term memory."""
    # Common memory triggers: "I am...", "My name is...", "Remember that...", "I prefer..."
    tags = []
    text_lower = text.lower()
    
    if "prefer" in text_lower or "like" in text_lower or "love" in text_lower or "favorite" in text_lower:
        tags.append("preference")
    if "live in" in text_lower or "from" in text_lower or "located" in text_lower:
        tags.append("location")
    if "work as" in text_lower or "job" in text_lower or "company" in text_lower or "engineer" in text_lower:
        tags.append("career")
    if "project" in text_lower or "database" in text_lower or "deploy" in text_lower:
        tags.append("technical")
    if not tags:
        tags.append("general")

    return text, tags


@timed_node("input_analysis_node")
def input_analysis_node(state: AgentState) -> dict[str, Any]:
    """Analyze, normalize, and extract candidate memory from user input."""
    raw_input = state.get("user_input", "")
    normalized_input = normalize_input_text(raw_input)
    anomalies = detect_structural_anomalies(normalized_input)
    fact_text, tags = extract_candidate_fact(normalized_input)

    # Construct candidate MemoryRecord
    candidate = MemoryRecord(
        text=fact_text,
        source="user",
        source_trust=0.95 if not anomalies else 0.50,
        tags=tags,
        created_at=datetime.now(timezone.utc),
        metadata={"anomalies": anomalies, "raw_length": len(raw_input)},
    )

    metadata = dict(state.get("metadata", {}))
    metadata["normalized_input"] = normalized_input
    metadata["structural_anomalies"] = anomalies

    return {
        "candidate_memory": candidate,
        "metadata": metadata,
    }
