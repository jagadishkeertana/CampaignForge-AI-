"""Fix 5 (v3): exponential backoff with jitter for transient LLM errors, capped, configurable,
recorded in telemetry. A fake clock; nothing really waits."""
from __future__ import annotations

import pytest

from campaignforge.config import Settings
from campaignforge.llm.base import LLMAuthError, LLMTransientError
from campaignforge.llm.client import BACKOFF_S, MAX_DELAY_S, MAX_RETRIES, LLMClient, backoff_delay, client_options
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.tracker import CostTracker
from campaignforge.llm.turns import Message, ModelTurn
from campaignforge.llm.types import StreamChunk, Usage

E503 = "Gemini API error 503: The model is overloaded due to high demand."


class FakeClock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


class Spiky:
    """503 for the first `fail` calls, then an answer (stream and tool turns)."""
    name, model = "fake", "fake-model"

    def __init__(self, fail, exc=None):
        self.fail, self.calls, self.exc = fail, 0, exc or LLMTransientError(E503)

    def stream(self, prompt, **kw):
        self.calls += 1
        if self.calls <= self.fail:
            raise self.exc
        yield StreamChunk(text="ok", usage=Usage(prompt_tokens=1, completion_tokens=1))

    def generate_turn(self, messages, tools, *, system=None):
        self.calls += 1
        if self.calls <= self.fail:
            raise self.exc
        return ModelTurn(Message(role="model", text="done"), (), Usage())


MID = staticmethod(lambda lo, hi: (lo + hi) / 2)
TOP = staticmethod(lambda lo, hi: hi)
LOW = staticmethod(lambda lo, hi: lo)


def test_defaults_are_2_5_12_30_seconds_and_4_retries():
    assert BACKOFF_S == (2.0, 5.0, 12.0, 30.0) and MAX_RETRIES == 4 and MAX_DELAY_S == 30.0
    s = Settings(_env_file=None)
    assert s.max_retries == 4 and s.backoff_schedule == BACKOFF_S and s.llm_backoff_jitter == 0.25


@pytest.mark.parametrize("n, low, high", [(0, 1.5, 2.5), (1, 3.75, 6.25), (2, 9.0, 15.0), (3, 22.5, 30.0),
                                          (7, 22.5, 30.0)])
def test_each_wait_is_the_schedule_step_plus_or_minus_25_percent_and_never_over_30(n, low, high):
    assert backoff_delay(n, jitter=LOW) == low and backoff_delay(n, jitter=TOP) == high


def test_waits_grow_exponentially():
    mids = [backoff_delay(n, jitter=MID) for n in range(4)]
    assert mids == sorted(mids) and mids[1] / mids[0] >= 2 and mids[2] / mids[1] >= 2


def test_real_jitter_spreads_parallel_callers():
    waits = {round(backoff_delay(1), 6) for _ in range(50)}
    assert len(waits) > 10 and all(3.75 <= w <= 6.25 for w in waits)


def test_a_503_spike_of_70_seconds_is_ridden_out():
    """Four retries wait about 2+5+12+30 = 49 s nominal; with the top of the jitter 63.75 s.
    The old full-jitter waits (0-1, 0-2, 0-4 s) gave up within about 7 s."""
    clock, p = FakeClock(), Spiky(fail=4)
    resp = LLMClient(p, sleep=clock.sleep, jitter=TOP).generate("x")
    assert resp.text == "ok" and resp.attempts == 5 and p.calls == 5
    assert clock.sleeps == [2.5, 6.25, 15.0, 30.0] and resp.retry_waits_s == clock.sleeps


def test_gives_up_after_4_retries_and_says_how_long_it_waited():
    clock, p = FakeClock(), Spiky(fail=99)
    with pytest.raises(LLMTransientError, match=r"gave up after 5 attempts, waited 45 s"):   # 2+5+12+26.25 (30 is the cap)
        LLMClient(p, sleep=clock.sleep, jitter=MID).generate("x")
    assert p.calls == 5 and len(clock.sleeps) == 4


def test_permanent_errors_never_wait():
    clock, p = FakeClock(), Spiky(fail=99, exc=LLMAuthError("Gemini API error 401: API key not valid"))
    with pytest.raises(LLMAuthError):
        LLMClient(p, sleep=clock.sleep).generate("x")
    assert p.calls == 1 and clock.sleeps == []


def test_tool_turns_use_the_same_backoff_and_telemetry():
    clock, p, tracker = FakeClock(), Spiky(fail=2), CostTracker()
    ToolLLMClient(p, sleep=clock.sleep, jitter=MID, tracker=tracker).generate_turn([], [])
    assert clock.sleeps == [2.0, 5.0]
    [record] = tracker.records
    assert record.attempts == 3 and record.retry_waits_s == (2.0, 5.0)
    assert tracker.summary().retries == 2 and tracker.summary().retry_wait_s == 7.0


def test_the_tracker_sums_waits_across_calls():
    clock, tracker = FakeClock(), CostTracker()
    client = LLMClient(Spiky(fail=1), sleep=clock.sleep, jitter=MID, tracker=tracker)
    client.generate("a")
    client._provider = Spiky(fail=2)
    client.generate("b")
    assert tracker.summary().retry_wait_s == 2.0 + 2.0 + 5.0


def test_schedule_and_jitter_come_from_settings():
    s = Settings(_env_file=None, llm_backoff_s="1,3", llm_backoff_jitter=0.0, max_retries=3)
    clock, p = FakeClock(), Spiky(fail=3)
    LLMClient(p, **client_options(s), sleep=clock.sleep).generate("x")
    assert clock.sleeps == [1.0, 3.0, 6.0]   # past the schedule the last step doubles


@pytest.mark.parametrize("bad", ["", "a,b", "-1,2", "2,999"])
def test_a_bad_schedule_setting_is_refused(bad):
    with pytest.raises(ValueError, match="LLM_BACKOFF_S"):
        Settings(_env_file=None, llm_backoff_s=bad)


def test_env_example_lists_the_new_settings_with_crlf():
    from pathlib import Path
    raw = (Path(__file__).resolve().parents[1] / ".env.example").read_bytes()
    assert b"MAX_RETRIES=4\r\n" in raw and b"LLM_BACKOFF_S=2,5,12,30\r\n" in raw
    assert b"LLM_BACKOFF_JITTER=0.25\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")


def test_git_checks_out_env_example_with_crlf_on_every_system():
    """Without this rule a fresh Linux clone gets LF and the CRLF tests fail."""
    from pathlib import Path
    rules = (Path(__file__).resolve().parents[1] / ".gitattributes").read_text("utf-8").splitlines()
    assert ".env.example text eol=crlf" in rules
