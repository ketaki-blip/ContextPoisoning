"""
Groq API cloud LLM provider implementation.
Uses Groq API for ultra-fast cloud inference.
"""

from typing import Any
import os
from loguru import logger
from amocpd.app.llm.provider import LLMProvider


class GroqProvider(LLMProvider):
    """Groq Cloud API integration."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout: int = 30,
    ):
        super().__init__(model=model, temperature=temperature, max_tokens=max_tokens)
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.timeout = timeout
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self.api_key:
                raise ValueError("Groq API key is missing. Set GROQ_API_KEY or configure in settings.")
            try:
                from groq import Groq
                self._client = Groq(api_key=self.api_key, timeout=self.timeout)
            except ImportError as e:
                raise ImportError("groq package is required for GroqProvider. Install with `pip install groq`.") from e
        return self._client

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        client = self._get_client()
        temp = temperature if temperature is not None else self.temperature
        max_t = max_tokens if max_tokens is not None else self.max_tokens

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            chat_completion = client.chat.completions.create(
                messages=messages,
                model=self.model,
                temperature=temp,
                max_tokens=max_t,
            )
            return chat_completion.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Groq generation failed: {e}")
            raise RuntimeError(f"Groq API error: {e}") from e

    def is_available(self) -> bool:
        if not self.api_key:
            return False
        try:
            client = self._get_client()
            client.models.list()
            return True
        except Exception:
            return False
