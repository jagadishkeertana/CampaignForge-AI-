"""Claude (Anthropic) implementation of LLMProvider, using the official `anthropic` SDK.

Differences from Gemini that this module hides from the rest of the app:
- Current Claude models reject non-default sampling settings (temperature, top_p, top_k)
  with HTTP 400, so `temperature` is accepted for interface compatibility and NOT sent.
  Determinism for structured work comes from structured outputs + Pydantic validation.
- `max_tokens` is required by the Messages API. Adaptive thinking is on by default and its
  tokens count toward `max_tokens`, so the default leaves generous room.
- Structured outputs (`output_config.format`, type `json_schema`) do not accept some JSON
  Schema keywords (minLength, maxLength, minimum, maximum, ...). `transform_schema` moves
  them into field descriptions; Pydantic still enforces them when we validate the reply.
- The SDK's own retries are switched off (max_retries=0) so LLMClient owns retrying and
  the telemetry counts every attempt exactly once.
"""

from collections.abc import Iterator
from typing import Any

import anthropic
from anthropic import transform_schema

from campaignforge.llm.base import LLMError, LLMTransientError, error_for_status
from campaignforge.llm.types import StreamChunk, Usage

DEFAULT_MAX_TOKENS = 16_000
# 529 = "overloaded" (Anthropic-specific). 409 is a transient conflict on Anthropic's side.
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def _usage(input_tokens: int, output_tokens: int, cache_write: int = 0, cache_read: int = 0) -> Usage:
    # Cached prompt tokens are still prompt tokens (priced differently; see pricing.py).
    return Usage(
        prompt_tokens=(input_tokens or 0) + (cache_write or 0) + (cache_read or 0),
        completion_tokens=output_tokens or 0,  # includes thinking tokens
    )


def usage_from(raw: Any) -> Usage:
    """Usage from a final Message.usage object (non-streamed calls)."""
    if raw is None:
        return Usage()
    return _usage(
        getattr(raw, "input_tokens", 0) or 0,
        getattr(raw, "output_tokens", 0) or 0,
        getattr(raw, "cache_creation_input_tokens", 0) or 0,
        getattr(raw, "cache_read_input_tokens", 0) or 0,
    )


def translate(exc: Exception) -> LLMError | None:
    """Map an SDK exception to our own types. None means 'not recognised'."""
    if isinstance(exc, anthropic.APITimeoutError):  # subclass of APIConnectionError
        return LLMTransientError("Timed out talking to Claude")
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMTransientError("Network problem talking to Claude")
    if isinstance(exc, anthropic.APIStatusError):
        msg = f"Claude API error {exc.status_code}: {_message(exc)}"
        if exc.status_code in RETRYABLE_STATUS:
            return LLMTransientError(msg)
        # 401/403 -> LLMAuthError; 400 (e.g. no credit) and 404 (unknown model) -> LLMPermanentError.
        return error_for_status(exc.status_code, msg)
    return None


def _message(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return str(exc)


def check_stop(stop_reason: str | None) -> None:
    """Fail loudly instead of returning half an answer."""
    if stop_reason == "refusal":
        raise LLMError("Claude declined to answer this request (stop_reason=refusal).")
    if stop_reason == "max_tokens":
        raise LLMError(
            "Claude hit max_tokens before finishing; the answer is incomplete. "
            "Raise max_output_tokens."
        )


def make_sdk_client(api_key: str, timeout_s: float) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=api_key, timeout=timeout_s, max_retries=0)


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float = 60.0,
        client: Any | None = None,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.model = model
        self._default_max_tokens = default_max_tokens
        # `client` can be injected in tests so no real key is needed.
        self._client = client or make_sdk_client(api_key, timeout_s)

    @property
    def sdk_client(self) -> Any:
        return self._client

    def _request(
        self, system: str | None, max_output_tokens: int | None,
        response_schema: dict[str, Any] | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_output_tokens or self._default_max_tokens,
        }
        if system:
            kwargs["system"] = system
        if response_schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": transform_schema(response_schema)}
            }
        return kwargs

    def stream(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.7,  # noqa: ARG002 - not sent: Claude rejects it (see module doc)
        max_output_tokens: int | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        kwargs = self._request(system, max_output_tokens, response_schema)
        prompt_usage = (0, 0, 0)
        output_tokens = 0
        stop_reason: str | None = None
        try:
            events = self._client.messages.create(
                messages=[{"role": "user", "content": prompt}], stream=True, **kwargs
            )
            for event in events:
                kind = getattr(event, "type", "")
                if kind == "message_start":
                    u = event.message.usage
                    prompt_usage = (
                        u.input_tokens or 0,
                        getattr(u, "cache_creation_input_tokens", 0) or 0,
                        getattr(u, "cache_read_input_tokens", 0) or 0,
                    )
                    output_tokens = getattr(u, "output_tokens", 0) or 0
                elif kind == "content_block_delta":
                    delta = event.delta
                    if getattr(delta, "type", "") == "text_delta" and delta.text:
                        yield StreamChunk(text=delta.text)
                    # thinking_delta / signature_delta are not part of the answer text
                elif kind == "message_delta":
                    stop_reason = getattr(event.delta, "stop_reason", None) or stop_reason
                    # output_tokens in message_delta is cumulative for the whole message
                    output_tokens = getattr(event.usage, "output_tokens", None) or output_tokens
                    yield StreamChunk(usage=_usage(prompt_usage[0], output_tokens, *prompt_usage[1:]))
        except Exception as exc:
            translated = translate(exc)
            if translated is None:
                raise
            raise translated from exc
        check_stop(stop_reason)
