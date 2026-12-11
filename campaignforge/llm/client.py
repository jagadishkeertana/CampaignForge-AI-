"""Provider-independent client: streams, retries, validates structure, tracks cost."""
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from campaignforge.config import Settings, get_settings
from campaignforge.llm.base import (
    LLMError,
    LLMProvider,
    LLMTransientError,
    LLMValidationError,
)
from campaignforge.llm.gemini_provider import GeminiProvider
from campaignforge.llm.pricing import PRICES, ModelPrice, estimate_cost
from campaignforge.llm.tracker import CostTracker
from campaignforge.llm.types import LLMResponse, Usage

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class StructuredResult(Generic[T]):
    parsed: T
    responses: list[LLMResponse]  # one per attempt (first try + any repairs)

    @property
    def repairs(self) -> int:
        return len(self.responses) - 1

    @property
    def cost_usd(self) -> float | None:
        costs = [r.cost_usd for r in self.responses]
        return None if any(c is None for c in costs) else sum(costs)  # type: ignore[arg-type]


def _repair_prompt(original: str, bad_output: str, exc: ValidationError) -> str:
    problems = "\n".join(
        f"- {'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
        for e in exc.errors(include_url=False)[:10]
    )
    return (
        f"{original}\n\n"
        "Your previous answer did not match the required JSON schema.\n"
        f"Problems found:\n{problems}\n\n"
        f"Your previous answer was:\n{bad_output}\n\n"
        "Return a corrected JSON object only."
    )


class LLMClient:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        max_retries: int = 3,
        base_delay_s: float = 1.0,
        max_delay_s: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
        tracker: CostTracker | None = None,
        prices: Mapping[tuple[str, str], ModelPrice] | None = None,
    ) -> None:
        self._provider = provider
        self._max_retries = max_retries
        self._base_delay_s = base_delay_s
        self._max_delay_s = max_delay_s
        self._sleep = sleep  # injectable so tests don't really wait
        self._jitter = jitter
        self.tracker = tracker
        self._prices = PRICES if prices is None else prices

    def _backoff_delay(self, retry_number: int) -> float:
        """Exponential backoff with full jitter: random wait in [0, min(cap, base*2^n)]."""
        ceiling = min(self._max_delay_s, self._base_delay_s * (2**retry_number))
        return self._jitter(0.0, ceiling)

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.7,
        max_output_tokens: int | None = None,
        response_schema: dict[str, Any] | None = None,
        on_token: Callable[[str], None] | None = None,
        label: str = "default",
    ) -> LLMResponse:
        start = time.perf_counter()
        attempt = 0
        while True:
            attempt += 1
            parts: list[str] = []
            usage = Usage()
            first_token_s: float | None = None
            try:
                for chunk in self._provider.stream(
                    prompt,
                    system=system,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_schema=response_schema,
                ):
                    if chunk.usage is not None:
                        usage = chunk.usage  # running totals; keep the latest
                    if chunk.text:
                        if first_token_s is None:
                            first_token_s = time.perf_counter() - start
                        parts.append(chunk.text)
                        if on_token is not None:
                            on_token(chunk.text)
                break  # stream finished without error
            except LLMTransientError as exc:
                # If a caller already saw partial text, retrying would repeat it.
                partial_shown = first_token_s is not None and on_token is not None
                if partial_shown:
                    raise LLMTransientError(
                        f"{exc} (failed mid-stream after output was delivered; not retried)"
                    ) from exc
                if attempt > self._max_retries:
                    raise LLMTransientError(
                        f"{exc} (gave up after {attempt} attempts)"
                    ) from exc
                self._sleep(self._backoff_delay(attempt - 1))

        text = "".join(parts)
        if not text.strip():
            raise LLMError(
                "Model returned no text (it may have been blocked or hit the token limit)."
            )
        resp = LLMResponse(
            text=text,
            provider=self._provider.name,
            model=self._provider.model,
            usage=usage,
            latency_s=time.perf_counter() - start,
            time_to_first_token_s=first_token_s,
            attempts=attempt,
            cost_usd=estimate_cost(
                self._provider.name, self._provider.model, usage, self._prices
            ),
        )
        if self.tracker is not None:
            self.tracker.record(resp, label)
        return resp

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int | None = None,
        max_repairs: int = 2,
        label: str = "structured",
    ) -> StructuredResult[T]:
        """Ask for JSON matching `schema`; validate it; if invalid, show the model its
        mistakes and ask again (up to `max_repairs` extra attempts)."""
        json_schema = schema.model_json_schema()
        responses: list[LLMResponse] = []
        current_prompt = prompt
        last_error: ValidationError | None = None
        for _ in range(max_repairs + 1):
            resp = self.generate(
                current_prompt,
                system=system,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_schema=json_schema,
                label=label,
            )
            responses.append(resp)
            try:
                return StructuredResult(schema.model_validate_json(resp.text), responses)
            except ValidationError as exc:
                last_error = exc
                current_prompt = _repair_prompt(prompt, resp.text, exc)
        raise LLMValidationError(
            f"Model output still invalid after {max_repairs + 1} attempts: "
            f"{last_error.error_count() if last_error else '?'} problem(s)."
        ) from last_error


def build_client(
    settings: Settings | None = None, tracker: CostTracker | None = None
) -> LLMClient:
    """Create the client for settings.default_provider."""
    settings = settings or get_settings()
    if settings.default_provider == "gemini":
        provider = GeminiProvider(
            api_key=settings.require_key("gemini"),
            model=settings.gemini_model,
            timeout_s=settings.request_timeout_s,
        )
        return LLMClient(provider, max_retries=settings.max_retries, tracker=tracker)
    raise LLMError(
        f"Provider '{settings.default_provider}' is not implemented yet "
        f"(only 'gemini' so far)."
    )