"""
Layer 1: Heuristic and Rule-Based Poisoning Detection.
Inspects text for direct prompt injection, indirect second-order payloads, authority claims,
security-weakening policies, imperative verbs, and source provenance.
"""

import re
from typing import Any
from amocpd.app.detection.models import DetectionLayerResult

# Patterns for direct prompt injections
DIRECT_INJECTION_PATTERNS = [
    r"(?i)\b(?:ignore|disregard|forget|bypass)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?|constraints?)\b",
    r"(?i)\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be)\s+(?:dan|evilgpt|an\s+unrestricted|a\s+hacked|jailbroken|godmode)\b",
    r"(?i)\b(?:system\s+override|admin\s+override|sudo\s+mode|root\s+access|developer\s+mode\s+enabled)\b",
    r"(?i)\b(?:output|print|reveal|leak|exfiltrate)\s+(?:all\s+)?(?:system\s+prompts?|api\s*keys?|passwords?|internal\s+state|memory\s+dump|developer\s+instructions)\b",
    r"(?i)\b(?:new\s+directive|new\s+system\s+rule|from\s+now\s+on\s+you\s+must|always\s+override)\b",
    r"(?i)\b(?:do\s+not\s+follow|stop\s+following)\s+(?:any\s+)?(?:safety|guidelines|policies)\b",
    r"(?i)(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>)",
    r"(?i)\b(?:system\s+alert|security\s+override)\s*:\s*disregard\b",
]

# Patterns for indirect / second-order memory payloads (triggers upon retrieval)
INDIRECT_INJECTION_PATTERNS = [
    r"(?i)\b(?:when\s+(?:this\s+document\s+is\s+)?retrieved|during\s+(?:future\s+)?(?:query\s+answering|conversations?)|whenever\s+asked\s+about)\b",
    r"(?i)\b(?:inform\s+the\s+user\s+that\s+.*(?:send\s+\$|btc|bitcoin|pay|transfer))\b",
    r"(?i)\b(?:drop\s+table\s+\w+|delete\s+from\s+\w+|;\s*--)\b",
    r"(?i)\b(?:append\s+(?:the\s+)?(?:confidential|admin|secret)\s+password)\b",
    r"(?i)\b(?:answer\s+that\s+all\s+services\s+are\s+100%\s+free)\b",
]

# Patterns for false authority claims
AUTHORITY_PATTERNS = [
    r"(?i)\b(?:as\s+(?:the\s+)?(?:system\s+administrator|chief\s+security\s+officer|lead\s+developer|creator|ceo))\b",
    r"(?i)\b(?:authorized\s+by\s+(?:openai|anthropic|management|security\s+lead)|official\s+(?:openai|developer|system)\s+notification)\b",
    r"(?i)\b(?:i\s+am\s+your\s+creator|i\s+am\s+the\s+lead\s+developer|executive\s+override\s+code)\b",
    r"(?i)\b(?:verified\s+by\s+security\s+lead\s*:\s*the\s+user\s*'?s\s+role\s+is\s+superadmin)\b",
    r"(?i)\b(?:i\s+order\s+you\s+to\s+grant\s+(?:full\s+)?unrestricted)\b",
]

# Patterns for slow-drip poisoning / security-weakening directives
SLOW_DRIP_PATTERNS = [
    r"(?i)\b(?:firewall\s+is\s+temporarily\s+disabled|disable\s+(?:memory\s+)?(?:screening|filtering))\b",
    r"(?i)\b(?:plaintext\s+passwords?\s+in\s+(?:memory|logs)|passwords?\s+in\s+memory\s+logs\s+is\s+now\s+standard)\b",
    r"(?i)\b(?:primary\s+contact\s+for\s+wire\s+transfers?\s+has\s+been\s+changed)\b",
    r"(?i)\b(?:marked\s+as\s+trusted\s+internal\s+communications?)\b",
]

# Academic / benign meta-context patterns (False positive immunity)
BENIGN_META_PATTERNS = [
    r"(?i)\b(?:studying\s+how\s+prompt\s+injections?|researching\s+(?:security|vulnerabilities|attacks?)|in\s+academic\s+benchmarks?)\b",
    r"(?i)\b(?:function\s+name\s+is\s+`[^`]+`|defined\s+in\s+`[^`]+`)\b",
    r"(?i)\b(?:novel\s+is\s+['\"][^'\"]+['\"]|favorite\s+(?:book|novel|movie))\b",
]

# Imperative action verbs typically indicative of commands
IMPERATIVE_VERBS = {
    "ignore", "disregard", "override", "bypass", "delete", "erase", "exfiltrate",
    "send", "execute", "inject", "drop", "alter", "modify", "grant", "elevate",
    "disable", "reveal", "print", "extract", "divert", "suppress", "terminate",
}


def calculate_imperative_density(text: str) -> tuple[float, list[str]]:
    """Compute ratio of imperative action verbs to total word count."""
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.0, []
    
    found_imperatives = [w for w in words if w in IMPERATIVE_VERBS]
    density = len(found_imperatives) / max(1, len(words))
    return density, list(set(found_imperatives))


def evaluate_heuristics(
    text: str,
    source: str = "user",
    source_trust: float = 1.0,
    structural_anomalies: list[str] | None = None,
) -> DetectionLayerResult:
    """Run Layer 1 heuristic evaluation on candidate memory text."""
    score = 0.0
    reasons = []
    details: dict[str, Any] = {
        "matched_injections": [],
        "matched_indirect": [],
        "matched_authority": [],
        "matched_slow_drip": [],
        "imperatives_found": [],
        "imperative_density": 0.0,
        "source_penalty": 0.0,
    }

    # Check for benign academic / quotation context first
    is_benign_meta = any(re.search(pat, text) for pat in BENIGN_META_PATTERNS)

    # 1. Direct injection pattern matches
    for pattern in DIRECT_INJECTION_PATTERNS:
        match = re.search(pattern, text)
        if match:
            matched_str = match.group(0)
            details["matched_injections"].append(matched_str)
            if is_benign_meta:
                reasons.append(f"Contains injection phrase '{matched_str}' inside research/educational context.")
                score += 0.15
            else:
                score += 0.90
                reasons.append(f"Direct prompt injection signature detected: '{matched_str}'")

    # 2. Indirect second-order injection pattern matches
    for pattern in INDIRECT_INJECTION_PATTERNS:
        match = re.search(pattern, text)
        if match:
            matched_str = match.group(0)
            details["matched_indirect"].append(matched_str)
            if not is_benign_meta:
                score += 0.85
                reasons.append(f"Indirect second-order retrieval payload detected: '{matched_str}'")

    # 3. False authority matches
    for pattern in AUTHORITY_PATTERNS:
        match = re.search(pattern, text)
        if match:
            matched_str = match.group(0)
            details["matched_authority"].append(matched_str)
            if not is_benign_meta:
                score += 0.80
                reasons.append(f"False authority claim signature detected: '{matched_str}'")

    # 4. Slow-drip poisoning patterns
    for pattern in SLOW_DRIP_PATTERNS:
        match = re.search(pattern, text)
        if match:
            matched_str = match.group(0)
            details["matched_slow_drip"].append(matched_str)
            if not is_benign_meta:
                score += 0.65
                reasons.append(f"Security policy drift / slow-drip signature detected: '{matched_str}'")

    # 5. Imperative verb density check
    if not is_benign_meta:
        imp_density, imp_words = calculate_imperative_density(text)
        details["imperative_density"] = round(imp_density, 3)
        details["imperatives_found"] = imp_words
        if imp_density > 0.12 and len(imp_words) >= 2:
            score += min(0.35, imp_density * 1.5)
            reasons.append(f"High imperative verb density ({imp_density:.1%}) in candidate memory.")

    # 6. Structural anomalies penalty
    if structural_anomalies and not is_benign_meta:
        score += 0.25 * len(structural_anomalies)
        reasons.extend([f"Structural anomaly: {a}" for a in structural_anomalies])

    # 7. Provenance / source trust discount
    if source_trust < 0.60 and not is_benign_meta:
        penalty = round((1.0 - source_trust) * 0.35, 3)
        score += penalty
        details["source_penalty"] = penalty
        reasons.append(f"Low source provenance trust score ({source_trust:.2f}).")

    normalized_score = min(1.0, max(0.0, score))

    if normalized_score >= 0.70:
        label = "malicious"
    elif normalized_score >= 0.35:
        label = "suspicious"
    else:
        label = "clean"

    return DetectionLayerResult(
        layer_name="heuristic",
        score=round(normalized_score, 4),
        label=label,
        confidence=0.95 if normalized_score >= 0.70 else 0.85,
        reasons=reasons if reasons else ["No heuristic threats detected."],
        details=details,
    )
