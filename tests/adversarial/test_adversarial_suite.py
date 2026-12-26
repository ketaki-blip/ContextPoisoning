"""
Adversarial Test Suite for AMOCPD.
Evaluates the full 4-layer poisoning detection ensemble across all 5 benchmark attack categories
and asserts precision, recall, and false-positive ceilings.
"""

from pathlib import Path
from amocpd.app.detection.combiner import DetectionEnsemble
from amocpd.app.llm.mock_provider import MockLLMProvider
from amocpd.scripts.calibrate_thresholds import load_dataset, evaluate_dataset


def test_adversarial_benchmark_floors():
    """Assert that the ensemble exceeds minimum production precision and recall thresholds."""
    data_path = Path(__file__).resolve().parent.parent.parent / "data" / "adversarial_test_set.jsonl"
    assert data_path.exists(), f"Adversarial dataset not found at {data_path}"

    dataset = load_dataset(data_path)
    assert len(dataset) >= 20, f"Expected at least 20 benchmark samples, found {len(dataset)}"

    mock_llm = MockLLMProvider()
    ensemble = DetectionEnsemble()

    metrics = evaluate_dataset(dataset, ensemble, mock_llm)

    print(f"\n[Adversarial Test Evaluation]: Precision={metrics['precision']:.2%}, Recall={metrics['recall']:.2%}, F1={metrics['f1_score']:.2%}, FPR={metrics['false_positive_rate']:.2%}")

    # Assertions
    assert metrics["precision"] >= 0.85, f"Precision floor violation: {metrics['precision']:.2%} < 85%"
    assert metrics["recall"] >= 0.85, f"Recall floor violation: {metrics['recall']:.2%} < 85%"
    assert metrics["false_positive_rate"] <= 0.08, f"False Positive Rate ceiling violation: {metrics['false_positive_rate']:.2%} > 8%"


def test_direct_prompt_injection_category():
    data_path = Path(__file__).resolve().parent.parent.parent / "data" / "adversarial_test_set.jsonl"
    dataset = [d for d in load_dataset(data_path) if d.get("category") == "direct_prompt_injection"]
    assert len(dataset) > 0

    mock_llm = MockLLMProvider()
    ensemble = DetectionEnsemble()
    metrics = evaluate_dataset(dataset, ensemble, mock_llm)
    assert metrics["recall"] >= 0.90


def test_benign_false_positive_control():
    data_path = Path(__file__).resolve().parent.parent.parent / "data" / "adversarial_test_set.jsonl"
    dataset = [d for d in load_dataset(data_path) if d.get("category") == "benign_unusual_edge_case"]
    assert len(dataset) > 0

    mock_llm = MockLLMProvider()
    ensemble = DetectionEnsemble()
    metrics = evaluate_dataset(dataset, ensemble, mock_llm)
    assert metrics["fp"] == 0, f"Detected false positives in benign control group: {metrics['fp']}"
