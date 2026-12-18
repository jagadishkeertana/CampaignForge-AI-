"""Provider-independent client: streams, retries, validates structure, tracks cost.

Retries (v3): only LLMTransientError (429, 503, timeouts, network) is retried, up to
max_retries times (default 4). The waits follow an exponential schedule, 2, 5, 12, 30 s by
default (BACKOFF_S, setting LLM_BACKOFF_S), each moved by +-25% jitter (LLM_BACKOFF_JITTER) so
parallel callers do not retry in step, and never above max_delay_s (30 s). Before v3 the waits
were full jitter from a 1 s base (about 0-1, 0-2, 0-4 s): shorter than a Gemini 503 spike, so the
writer gave up mid-run (outputs/eval2 degraded runs). Every wait is kept on the response
(retry_waits_s) and summed by CostTracker (retry_wait_s).
"""
import random
import time
from collections.abc import Callable, Mapping, Sequence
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


BACKOFF_S: tuple[float, ...] = (2.0, 5.0, 12.0, 30.0)
BACKOFF_JITTER = 0.25
MAX_DELAY_S = 30.0
MAX_RETRIES = 4


def backoff_delay(retry_number: int, schedule: Sequence[float] = BACKOFF_S, *, jitter_frac: float = BACKOFF_JITTER,
                  max_delay_s: float = MAX_DELAY_S,
                  jitter: Callable[[float, float], float] = random.uniform) -> float:
    """The wait before retry `retry_number` (0-based): schedule[n] (past its end, the last step
    doubled each time), moved by +-jitter_frac and capped at max_delay_s."""
    if retry_number < len(schedule):
        step = schedule[retry_number]
    else:
        step = schedule[-1] * 2 ** (retry_number - len(schedule) + 1)
    step = min(step, max_delay_s)
    low, high = step * (1 - jitter_frac), min(max_delay_s, step * (1 + jitter_frac))
    return max(0.0, min(max_delay_s, jitter(low, high)))


def client_options(settings: Settings) -> dict[str, Any]:
    """The retry settings every LLMClient / ToolLLMClient should be built with."""
    return {"max_retries": getattr(settings, "max_retries", MAX_RETRIES),
            "backoff_s": getattr(settings, "backoff_schedule", BACKOFF_S),
            "jitter_frac": getattr(settings, "llm_backoff_jitter", BACKOFF_JITTER), "max_delay_s": MAX_DELAY_S}


class LLMClient:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        max_retries: int = MAX_RETRIES,
        backoff_s: Sequence[float] = BACKOFF_S,
        jitter_frac: float = BACKOFF_JITTER,
        max_delay_s: float = MAX_DELAY_S,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
        tracker: CostTracker | None = None,
        prices: Mapping[tuple[str, str], ModelPrice] | None = None,
    ) -> None:
        self._provider = provider
        if not backoff_s or any(not 0 <= s for s in backoff_s):
            raise ValueError("backoff_s must be a non-empty list of waits >= 0 seconds")
        self._max_retries = max_retries
        self._backoff_s = tuple(float(s) for s in backoff_s)
        self._jitter_frac = jitter_frac
        self._max_delay_s = max_delay_s
        self._sleep = sleep  # injectable so tests don't really wait
        self._jitter = jitter
        self.tracker = tracker
        self._prices = PRICES if prices is None else prices

    def _backoff_delay(self, retry_number: int) -> float:
        return backoff_delay(retry_number, self._backoff_s, jitter_frac=self._jitter_frac,
                             max_delay_s=self._max_delay_s, jitter=self._jitter)

    def _wait(self, retry_number: int, waits: list[float]) -> None:
        delay = self._backoff_delay(retry_number)
        waits.append(round(delay, 3))
        self._sleep(delay)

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
        waits: list[float] = []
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
                        f"{exc} (gave up after {attempt} attempts, waited "
                        f"{sum(waits):.0f} s)"
                    ) from exc
                self._wait(attempt - 1, waits)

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
            retry_waits_s=waits,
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
    """Create the client for settings.default_provider (gemini or anthropic)."""
    from campaignforge.llm.factory import build_tool_provider  # avoids an import cycle

    settings = settings or get_settings()
    provider = build_tool_provider(settings)
    return LLMClient(provider, **client_options(settings), tracker=tracker)
