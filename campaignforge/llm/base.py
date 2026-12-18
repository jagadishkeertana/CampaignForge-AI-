"""The contract every provider (Gemini now; OpenAI/Anthropic later) must satisfy."""
import re
from collections.abc import Iterator
from typing import Any, Protocol

from campaignforge.llm.types import StreamChunk


class LLMError(RuntimeError):
    """Raised for LLM-layer failures (empty answer, unsupported provider, ...)."""


class LLMTransientError(LLMError):
    """A temporary failure (rate limit, server hiccup, network/timeout). Safe to retry."""


class LLMPermanentError(LLMError):
    """The provider refused the request itself (HTTP 400/401/403/404, an invalid key, no
    credit, an unknown model). The same call fails the same way every time: never retried."""


class LLMAuthError(LLMPermanentError):
    """The API key was rejected or lacks permission (401/403, or an invalid-key message)."""


PERMANENT_STATUS = frozenset({400, 401, 403, 404})
AUTH_STATUS = frozenset({401, 403})
_INVALID_KEY = re.compile(r"api[ _-]?key|unauthenticated|permission[ _-]?denied|authentication|"
                          r"x-api-key|credential", re.IGNORECASE)


def error_for_status(status: int | None, message: str) -> LLMError:
    """The error type for a non-retryable HTTP status (call only after the transient check)."""
    if status in AUTH_STATUS or (status in PERMANENT_STATUS and _INVALID_KEY.search(message)):
        return LLMAuthError(message)
    if status in PERMANENT_STATUS:
        return LLMPermanentError(message)
    return LLMError(message)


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