"""
Unit tests for configuration loading.
"""

from amocpd.app.config import AppSettings, load_settings


def test_default_config_loads():
    cfg = load_settings()
    assert cfg.app_name == "AMOCPD"
    assert cfg.llm.provider in ["ollama", "groq", "mock"]
    assert cfg.vector_store.provider in ["chroma", "faiss"]
    assert cfg.detection.weights.w_heuristic == 0.30
    assert cfg.memory.scoring_weights.w_relevance == 0.35


def test_custom_override():
    cfg = AppSettings(
        app_name="CustomAMOCPD",
        debug=True,
    )
    assert cfg.app_name == "CustomAMOCPD"
    assert cfg.debug is True
