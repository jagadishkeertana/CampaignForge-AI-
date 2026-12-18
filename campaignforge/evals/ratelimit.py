"""Rate limits and quota for the eval suite (runner, rejudge, judge-check).

Two kinds, from the error text:
* daily      RESOURCE_EXHAUSTED or quota wording: the day's allowance is spent. Stop now and
             resume later. (Gemini may also tag a per-minute limit RESOURCE_EXHAUSTED; then
             the suite stops early, and rerunning the same command resumes it.)
* temporary  plain 429 / rate limit, 503 "high demand" / overloaded, timeouts and other
             LLMTransientError: wait 60 s, 120 s, 300 s, 600 s (then 600 s again) and continue.
             After 30 minutes of continuous failures the suite stops as for a daily quota.

A third kind is not a limit at all: the provider REJECTED the key or the request
(LLMPermanentError / LLMAuthError: 400/401/403/404). Waiting cannot help, so the suite stops at
once with exit code 4 and records nothing (ProviderRejected).
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Literal

LimitKind = Literal["daily", "temporary"]
BACKOFF_S: tuple[int, ...] = (60, 120, 300, 600)
MAX_FAILING_S = 30 * 60
QUOTA_MESSAGE = "quota reached, rerun the same command later to resume"
REJECTED_MESSAGE = "provider rejected the API key or request: check your API key"
# How a permanent provider error appears in a run's saved errors and warnings: the class name,
# as graph._failure_message, the critic and the copy writer write it ("LLMAuthError: ...").
_PERMANENT = re.compile(r"\b(?:LLMAuthError|LLMPermanentError)\b")
_DAILY = re.compile(r"RESOURCE_EXHAUSTED|\bquota\b", re.IGNORECASE)
_TEMPORARY = re.compile(r"\b429\b|\b503\b|rate[ -]?limit|high demand|overloaded|LLMTransientError|"
                        r"timed out|timeout|temporarily", re.IGNORECASE)


def classify(text: str | None) -> LimitKind | None:
    """"daily", "temporary" or None (not a rate-limit problem)."""
    if not text:
        return None
    if _DAILY.search(text):
        return "daily"
    if _TEMPORARY.search(text):
        return "temporary"
    return None


class LimitHit(RuntimeError):
    """A run (or judge call) was spoilt by a rate limit; it is not recorded and is redone."""

    def __init__(self, kind: LimitKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def limit_from_exception(exc: BaseException) -> LimitHit | None:
    """The LimitHit for an exception (its cause chain included), or None."""
    from campaignforge.llm.base import LLMTransientError
    seen: BaseException | None = exc
    while seen is not None:
        kind = classify(f"{type(seen).__name__}: {seen}")
        if kind is None and isinstance(seen, LLMTransientError):
            kind = "temporary"
        if kind is not None:
            return LimitHit(kind, f"{type(seen).__name__}: {seen}"[:300])
        seen = seen.__cause__
    return None


class ProviderRejected(RuntimeError):
    """The provider refused the key or the request: stop the suite, record nothing."""


def rejected_in_text(texts) -> str | None:
    """The first text that reports a permanent provider error, or None."""
    return next((t for t in texts if t and _PERMANENT.search(t)), None)


def rejected_from_exception(exc: BaseException) -> ProviderRejected | None:
    from campaignforge.llm.base import LLMPermanentError
    seen: BaseException | None = exc
    while seen is not None:
        if isinstance(seen, LLMPermanentError):
            return ProviderRejected(f"{type(seen).__name__}: {seen}"[:300])
        seen = seen.__cause__
    return None


class Backoff:
    """Waits on temporary limits (60/120/300/600 s), stops on a daily quota or after 30
    minutes of continuous failures. ok() after any clean success resets it."""

    def __init__(self, *, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 echo: Callable[[str], None] = print, schedule: tuple[int, ...] = BACKOFF_S,
                 max_failing_s: float = MAX_FAILING_S) -> None:
        self.sleep, self.clock, self.echo = sleep, clock, echo
        self.schedule, self.max_failing_s = schedule, max_failing_s
        self.failing_since: float | None = None
        self.waits = 0
        self.log: list[tuple[float, str]] = []   # (seconds waited, why)

    def ok(self) -> None:
        self.failing_since, self.waits = None, 0

    def hit(self, kind: LimitKind, message: str) -> bool:
        """True: waited, carry on. False: stop the suite (message already printed)."""
        if kind == "daily":
            self.echo(f"  daily quota: {message[:200]}")
            self.echo(QUOTA_MESSAGE)
            return False
        now = self.clock()
        if self.failing_since is None:
            self.failing_since = now
        failing = now - self.failing_since
        if failing >= self.max_failing_s:
            self.echo(f"  still failing after {failing / 60:.0f} minutes: {message[:200]}")
            self.echo(QUOTA_MESSAGE)
            return False
        wait = self.schedule[min(self.waits, len(self.schedule) - 1)]
        self.waits += 1
        self.log.append((wait, message[:200]))
        self.echo(f"  temporary limit ({message[:160]}); wait {self.waits}: {wait}s "
                  f"(failing for {failing / 60:.1f} min)")
        self.sleep(wait)
        return True
