"""Thin wrapper around the LLM API, so the rest of the code never touches the SDK.

Swapping to another provider means writing one new class with a `complete` method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 3000) -> LLMResult: ...


class AnthropicClient:
    """Calls the Anthropic Messages API. Reads ANTHROPIC_API_KEY from the environment."""

    def __init__(self, model: str, temperature: float | None = None, api_key: str | None = None):
        import anthropic

        self.model = model
        self.temperature = temperature
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def complete(self, system: str, user: str, max_tokens: int = 3000) -> LLMResult:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        response = self._client.messages.create(**kwargs)
        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        return LLMResult(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
