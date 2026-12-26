"""
LLM module exports and provider factory.
"""

from amocpd.app.llm.provider import LLMProvider, LLMResponse
from amocpd.app.llm.ollama_provider import OllamaProvider
from amocpd.app.llm.groq_provider import GroqProvider
from amocpd.app.llm.mock_provider import MockLLMProvider
from amocpd.app.config import AppSettings, settings as default_settings


def get_llm_provider(config: AppSettings | None = None) -> LLMProvider:
    """Factory to instantiate the configured LLM provider."""
    cfg = config or default_settings
    provider_type = cfg.llm.provider.lower()

    if provider_type == "ollama":
        provider = OllamaProvider(
            base_url=cfg.llm.ollama_base_url,
            model=cfg.llm.ollama_model,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
            timeout=cfg.llm.request_timeout,
        )
        if provider.is_available():
            return provider
        # Fallback to mock if Ollama is unreachable in offline/CI environment
        return MockLLMProvider(
            model=f"mock-fallback-{cfg.llm.ollama_model}",
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
        )

    elif provider_type == "groq":
        provider = GroqProvider(
            api_key=cfg.llm.groq_api_key,
            model=cfg.llm.groq_model,
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
            timeout=cfg.llm.request_timeout,
        )
        if provider.is_available():
            return provider
        return MockLLMProvider(
            model=f"mock-fallback-{cfg.llm.groq_model}",
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
        )

    elif provider_type == "mock":
        return MockLLMProvider(
            model="mock-provider",
            temperature=cfg.llm.temperature,
            max_tokens=cfg.llm.max_tokens,
        )

    raise ValueError(f"Unsupported LLM provider: {provider_type}")


__all__ = [
    "LLMProvider",
    "LLMResponse",
    "OllamaProvider",
    "GroqProvider",
    "MockLLMProvider",
    "get_llm_provider",
]
