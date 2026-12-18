"""Accumulates telemetry across all LLM calls in one campaign run."""
import threading

from pydantic import BaseModel, ConfigDict

from campaignforge.llm.types import LLMResponse


class CallRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    latency_s: float
    attempts: int
    retry_waits_s: tuple[float, ...] = ()


class LabelTotals(BaseModel):
    calls: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


class RunSummary(BaseModel):
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    cost_complete: bool  # False if any call had no known price (so cost_usd is a lower bound)
    latency_s: float
    retries: int
    retry_wait_s: float = 0.0   # total backoff waited before retries
    by_label: dict[str, LabelTotals]


class CostTracker:
    def __init__(self) -> None:
        self._records: list[CallRecord] = []
        self._lock = threading.Lock()  # agents may call the LLM from several threads later

    def record(self, resp: LLMResponse, label: str = "default") -> None:
        rec = CallRecord(
            label=label,
            provider=resp.provider,
            model=resp.model,
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            cost_usd=resp.cost_usd,
            latency_s=resp.latency_s,
            attempts=resp.attempts,
            retry_waits_s=tuple(resp.retry_waits_s),
        )
        with self._lock:
            self._records.append(rec)

    @property
    def records(self) -> list[CallRecord]:
        with self._lock:
            return list(self._records)

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    def summary(self) -> RunSummary:
        records = self.records
        by_label: dict[str, LabelTotals] = {}
        for r in records:
            t = by_label.setdefault(r.label, LabelTotals())
            t.calls += 1
            t.total_tokens += r.prompt_tokens + r.completion_tokens
            t.cost_usd += r.cost_usd or 0.0
        prompt = sum(r.prompt_tokens for r in records)
        completion = sum(r.completion_tokens for r in records)
        return RunSummary(
            calls=len(records),
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            cost_usd=sum(r.cost_usd or 0.0 for r in records),
            cost_complete=all(r.cost_usd is not None for r in records),
            latency_s=sum(r.latency_s for r in records),
            retries=sum(r.attempts - 1 for r in records),
            retry_wait_s=round(sum(sum(r.retry_waits_s) for r in records), 3),
            by_label=by_label,
        )