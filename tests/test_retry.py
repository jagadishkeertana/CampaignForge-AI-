import pytest

from campaignforge.llm.base import LLMError, LLMTransientError
from campaignforge.llm.client import LLMClient
from campaignforge.llm.types import StreamChunk


class ScriptedProvider:
    """Each call to stream() plays the next script: a list of chunks and/or exceptions."""

    name = "scripted"
    model = "s-1"

    def __init__(self, scripts):
        self._scripts = scripts
        self.calls = 0

    def stream(self, prompt, **kwargs):
        script = self._scripts[min(self.calls, len(self._scripts) - 1)]
        self.calls += 1
        for item in script:
            if isinstance(item, Exception):
                raise item
            yield item


def ok(text="done"):
    return [StreamChunk(text=text)]


def make_client(provider, sleeps, **kw):
    defaults = dict(
        max_retries=3, backoff_s=(1.0, 2.0, 4.0), jitter_frac=0.0, max_delay_s=30.0,
        sleep=sleeps.append, jitter=lambda lo, hi: hi,  # always wait the maximum
    )
    defaults.update(kw)
    return LLMClient(provider, **defaults)


def test_retries_transient_errors_then_succeeds():
    p = ScriptedProvider([[LLMTransientError("429")], [LLMTransientError("503")], ok("hi")])
    sleeps = []
    resp = make_client(p, sleeps).generate("x")
    assert resp.text == "hi"
    assert resp.attempts == 3 and p.calls == 3
    assert sleeps == [1.0, 2.0]  # the schedule, in order
    assert resp.retry_waits_s == [1.0, 2.0]   # telemetry keeps every wait


def test_gives_up_after_max_retries_with_clear_message():
    p = ScriptedProvider([[LLMTransientError("503")]])
    sleeps = []
    with pytest.raises(LLMTransientError, match=r"gave up after 4 attempts, waited 7 s"):
        make_client(p, sleeps, max_retries=3).generate("x")
    assert p.calls == 4 and len(sleeps) == 3


def test_permanent_errors_are_not_retried():
    p = ScriptedProvider([[LLMError("404 bad model")], ok()])
    sleeps = []
    with pytest.raises(LLMError):
        make_client(p, sleeps).generate("x")
    assert p.calls == 1 and sleeps == []


def test_unknown_exceptions_are_not_retried_or_hidden():
    p = ScriptedProvider([[ValueError("bug")], ok()])
    with pytest.raises(ValueError):
        make_client(p, []).generate("x")
    assert p.calls == 1


def test_delay_is_capped_by_max_delay():
    p = ScriptedProvider([[LLMTransientError("x")]])
    sleeps = []
    with pytest.raises(LLMTransientError):
        make_client(p, sleeps, backoff_s=(10.0,), max_delay_s=15).generate("x")
    assert sleeps == [10, 15, 15]   # past the schedule the last step doubles, capped at 15


def test_zero_retries_means_a_single_attempt():
    p = ScriptedProvider([[LLMTransientError("x")], ok()])
    with pytest.raises(LLMTransientError):
        make_client(p, [], max_retries=0).generate("x")
    assert p.calls == 1


def test_real_jitter_stays_within_bounds():
    p = ScriptedProvider([[LLMTransientError("x")]])
    sleeps = []
    client = LLMClient(p, max_retries=4, sleep=sleeps.append)   # defaults: 2, 5, 12, 30 s, +-25%
    with pytest.raises(LLMTransientError):
        client.generate("x")
    for step, s in zip((2, 5, 12, 30), sleeps, strict=True):
        assert step * 0.75 <= s <= min(30, step * 1.25)


def test_midstream_failure_is_not_retried_if_callback_already_received_text():
    p = ScriptedProvider([[StreamChunk(text="par"), LLMTransientError("drop")], ok("full")])
    seen = []
    with pytest.raises(LLMTransientError, match="not retried"):
        make_client(p, []).generate("x", on_token=seen.append)
    assert p.calls == 1 and seen == ["par"]


def test_midstream_failure_is_retried_without_callback_and_text_is_not_duplicated():
    p = ScriptedProvider([[StreamChunk(text="par"), LLMTransientError("drop")], ok("full answer")])
    resp = make_client(p, []).generate("x")
    assert resp.text == "full answer"
    assert resp.attempts == 2