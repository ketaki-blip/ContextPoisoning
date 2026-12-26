"""
Configuration module for AMOCPD (Adaptive Memory Optimization and Context Poisoning Detection).
Uses pydantic-settings to load configuration with environment variable and YAML support.
"""

from pathlib import Path
from typing import Literal
import os
import yaml
from pydantic import Field, BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseModel):
    provider: Literal["ollama", "groq", "mock"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    temperature: float = 0.1
    max_tokens: int = 1024
    request_timeout: int = 30


class VectorStoreConfig(BaseModel):
    provider: Literal["chroma", "faiss"] = "chroma"
    chroma_persist_dir: str = "./data/chroma_db"
    faiss_index_dir: str = "./data/faiss_index"
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = 5
    similarity_threshold: float = 0.65


class DetectionWeights(BaseModel):
    w_heuristic: float = 0.30
    w_embedding: float = 0.20
    w_llm_judge: float = 0.30
    w_contradiction: float = 0.20


class DetectionThresholds(BaseModel):
    suspicious_threshold: float = 0.35
    malicious_threshold: float = 0.70
    anomaly_contamination: float = 0.05
    contradiction_threshold: float = 0.75
    imperative_ratio_threshold: float = 0.45


class PoisoningDetectionConfig(BaseModel):
    weights: DetectionWeights = Field(default_factory=DetectionWeights)
    thresholds: DetectionThresholds = Field(default_factory=DetectionThresholds)
    enabled_layers: list[str] = Field(
        default_factory=lambda: ["heuristic", "embedding", "llm_judge", "contradiction"]
    )


class MemoryScoringWeights(BaseModel):
    w_relevance: float = 0.35
    w_recency: float = 0.25
    w_frequency: float = 0.20
    w_trust: float = 0.20
    w_redundancy_penalty: float = 0.15


class MemoryManagementConfig(BaseModel):
    scoring_weights: MemoryScoringWeights = Field(default_factory=MemoryScoringWeights)
    recency_half_life_days: float = 14.0
    prune_floor_score: float = 0.30
    redundancy_similarity_threshold: float = 0.88
    quarantine_ttl_days: int = 30
    auto_prune_interval_hours: int = 24


class LoggingConfig(BaseModel):
    log_level: str = "INFO"
    log_file: str = "./logs/amocpd.log"
    trace_jsonl_file: str = "./logs/node_traces.jsonl"


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app_name: str = "AMOCPD"
    app_version: str = "1.0.0"
    debug: bool = False
    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    llm: LLMConfig = Field(default_factory=LLMConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    detection: PoisoningDetectionConfig = Field(default_factory=PoisoningDetectionConfig)
    memory: MemoryManagementConfig = Field(default_factory=MemoryManagementConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_settings(config_yaml_path: str | Path | None = None) -> AppSettings:
    """Load settings combining defaults, config.yaml (if present), and environment variables."""
    settings_dict = {}
    
    # Check default config.yaml location if not specified
    if config_yaml_path is None:
        default_yaml = Path(__file__).resolve().parent.parent / "config.yaml"
        if default_yaml.exists():
            config_yaml_path = default_yaml

    if config_yaml_path and Path(config_yaml_path).exists():
        with open(config_yaml_path, "r", encoding="utf-8") as f:
            yaml_content = yaml.safe_load(f)
            if isinstance(yaml_content, dict):
                settings_dict = yaml_content

    return AppSettings(**settings_dict)


# Global singleton instance
settings = load_settings()
