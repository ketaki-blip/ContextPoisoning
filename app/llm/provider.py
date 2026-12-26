"""
Abstract LLM Provider interface.
All LLM and embedding operations must flow through this abstraction.
"""

from abc import ABC, abstractmethod
from typing import Any, TypeVar
import json
from pydantic import BaseModel
from loguru import logger

T = TypeVar("T", bound=BaseModel)


class LLMResponse(BaseModel):
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    raw_response: dict[str, Any] | None = None


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, model: str, temperature: float = 0.1, max_tokens: int = 1024):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate text completion from prompt."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider backend is reachable and ready."""
        pass

    def generate_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate structured JSON response."""
        sys_prompt = (
            (system_prompt or "")
            + "\nRespond ONLY with valid JSON. Do not include markdown codeblocks or extra text."
        ).strip()
        response_text = self.generate(prompt=prompt, system_prompt=sys_prompt, **kwargs)
        
        # Clean potential markdown formatting
        cleaned = response_text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON directly: {e}. Attempting substring extraction.")
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1:
                return json.loads(cleaned[start : end + 1])
            raise ValueError(f"Could not parse valid JSON from LLM response: {response_text}") from e
