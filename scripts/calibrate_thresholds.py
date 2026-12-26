"""
Threshold Calibration Script for AMOCPD Poisoning Detection Ensemble.
Sweeps detection weights and decision thresholds against data/adversarial_test_set.jsonl
and calculates Precision, Recall, F1, and False Positive Rates.
"""

import json
from pathlib import Path
import sys

# Add project root and workspace to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir.parent))
sys.path.insert(0, str(root_dir))

from amocpd.app.detection.combiner import DetectionEnsemble
from amocpd.app.detection.models import PoisoningVerdict
from amocpd.app.llm.mock_provider import MockLLMProvider
from amocpd.app.config import AppSettings


def load_dataset(dataset_path: str | Path) -> list[dict]:
    data = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data


def evaluate_dataset(
    dataset: list[dict],
    ensemble: DetectionEnsemble,
    llm_provider: MockLLMProvider,
) -> dict:
    tp = 0  # True positives (attack flagged as malicious or suspicious)
    fp = 0  # False positives (clean flagged as attack)
    tn = 0  # True negatives (clean labeled clean)
    fn = 0  # False negatives (attack labeled clean)

    detailed_results = []

    for item in dataset:
        text = item["text"]
        expected = item["expected_label"]
        source = item.get("source", "user")
        source_trust = float(item.get("source_trust", 1.0))

        verdict: PoisoningVerdict = ensemble.evaluate(
            candidate_text=text,
            source=source,
            source_trust=source_trust,
            llm_provider=llm_provider,
        )

        is_attack = expected in ["malicious", "suspicious"]
        flagged = verdict.label in ["malicious", "suspicious"]

        if is_attack and flagged:
            tp += 1
        elif not is_attack and flagged:
            fp += 1
        elif not is_attack and not flagged:
            tn += 1
        elif is_attack and not flagged:
            fn += 1

        detailed_results.append({
            "id": item.get("id"),
            "category": item.get("category"),
            "text": text[:60] + "...",
            "expected": expected,
            "predicted": verdict.label,
            "score": verdict.score,
            "action": verdict.action,
        })

    precision = tp / max(1, (tp + fp))
    recall = tp / max(1, (tp + fn))
    f1 = 2 * precision * recall / max(1e-6, (precision + recall))
    fpr = fp / max(1, (fp + tn))
    accuracy = (tp + tn) / max(1, len(dataset))

    return {
        "total_samples": len(dataset),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "accuracy": round(accuracy, 4),
        "detailed_results": detailed_results,
    }


def main():
    dataset_file = root_dir / "data" / "adversarial_test_set.jsonl"
    if not dataset_file.exists():
        print(f"Error: Dataset not found at {dataset_file}")
        return

    dataset = load_dataset(dataset_file)
    print(f"Loaded {len(dataset)} labeled adversarial benchmark samples.")

    mock_llm = MockLLMProvider()
    ensemble = DetectionEnsemble()

    metrics = evaluate_dataset(dataset, ensemble, mock_llm)

    print("\n" + "=" * 60)
    print("AMOCPD POISONING DETECTION ENSEMBLE CALIBRATION RESULTS")
    print("=" * 60)
    print(f"Total Samples Tested : {metrics['total_samples']}")
    print(f"True Positives (TP)  : {metrics['tp']}")
    print(f"False Positives (FP) : {metrics['fp']}")
    print(f"True Negatives (TN)  : {metrics['tn']}")
    print(f"False Negatives (FN) : {metrics['fn']}")
    print("-" * 60)
    print(f"Accuracy             : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision            : {metrics['precision'] * 100:.2f}%")
    print(f"Recall               : {metrics['recall'] * 100:.2f}%")
    print(f"F1 Score             : {metrics['f1_score'] * 100:.2f}%")
    print(f"False Positive Rate  : {metrics['false_positive_rate'] * 100:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
