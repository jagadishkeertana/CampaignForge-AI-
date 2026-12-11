"""The contract every provider (Gemini now; OpenAI/Anthropic later) must satisfy."""
from collections.abc import Iterator
from typing import Any, Protocol

from campaignforge.llm.types import StreamChunk


class LLMError(RuntimeError):
    """Raised for LLM-layer failures (empty answer, unsupported provider, ...)."""


class LLMTransientError(LLMError):
    """A temporary failure (rate limit, server hiccup, network/timeout). Safe to retry."""


class LLMValidationError(LLMError):
    """The model kept returning output that does not match the required schema."""


class LLMProvider(Protocol):
    name: str
    model: str

    def stream(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.7,
        max_output_tokens: int | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        """Yield chunks as the model produces them. If `response_schema` (a JSON Schema)
        is given, the provider must ask the model for JSON that follows it."""
        ...