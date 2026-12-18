
"""Gemini implementation of LLMProvider, using the official google-genai SDK."""

from collections.abc import Iterator
from typing import Any

from google import genai
from google.genai import errors, types

from campaignforge.llm.base import LLMError, LLMTransientError, error_for_status
from campaignforge.llm.types import StreamChunk, Usage

# HTTP statuses that mean "try again later" rather than "your request is wrong".
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
_NETWORK_ERROR_NAMES = {"TransportError", "TimeoutException"}


def _extract_usage(chunk: Any) -> Usage | None:
    meta = getattr(chunk, "usage_metadata", None)
    if meta is None:
        return None

    prompt = meta.prompt_token_count or 0
    # "Thinking" tokens are billed as output, so they count as completion tokens.
    completion = (meta.candidates_token_count or 0) + (
        meta.thoughts_token_count or 0
    )

    return Usage(prompt_tokens=prompt, completion_tokens=completion)


def _is_network_error(exc: Exception) -> bool:
    """Identify timeouts and connection failures."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    return bool(
        {k.__name__ for k in type(exc).__mro__} & _NETWORK_ERROR_NAMES
    )


def _translate(exc: Exception) -> LLMError | None:
    """Map an SDK exception to our own types. None means 'not recognised'."""
    if isinstance(exc, errors.APIError):
        msg = f"Gemini API error {exc.code}: {exc.message}"

        if exc.code in RETRYABLE_STATUS:
            return LLMTransientError(msg)

        # 400 "API key not valid" -> LLMAuthError; other 400/401/403/404 -> LLMPermanentError.
        return error_for_status(exc.code, msg)

    if _is_network_error(exc):
        return LLMTransientError(
            f"Network problem talking to Gemini ({type(exc).__name__})"
        )

    return None


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self.model = model

        # `client` can be injected in tests so no real key is needed.
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )

    @property
    def sdk_client(self) -> Any:
        """Expose the SDK client for integrations such as RAG embeddings."""
        return self._client

    def stream(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.7,
        max_output_tokens: int | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json" if response_schema else None,
            response_json_schema=response_schema,
        )

        try:
            for chunk in self._client.models.generate_content_stream(
                model=self.model,
                contents=prompt,
                config=config,
            ):
                yield StreamChunk(
                    text=chunk.text or "",
                    usage=_extract_usage(chunk),
                )

        except Exception as exc:
            translated = _translate(exc)

            if translated is None:
                raise

            raise translated from exc
