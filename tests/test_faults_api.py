"""Pillar 6 Phase B, fault injection (a): API failures, offline.

503 then success, 503 forever, 429 daily quota, timeout and 401, injected into a scripted
provider behind the real LLMClient, through the public entry points: run_studio, the studio CLI,
LiveExecutor + run_suite, and the evals CLI. No network, no real SDK, no .env.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from campaignforge.evals import cli as evals_cli
from campaignforge.evals.metrics import degradation, recovered_errors
from campaignforge.evals.ratelimit import QUOTA_MESSAGE, REJECTED_MESSAGE
from campaignforge.evals.run import LiveExecutor, run_suite
from campaignforge.llm.base import LLMAuthError, LLMPermanentError, LLMTransientError
from campaignforge.studio import cli as studio_cli
from campaignforge.studio.graph import MAX_ATTEMPTS

try:
    from tests.eval_fakes import FakeClock, scenario
    from tests.fault_fakes import (E401, E429_DAILY, E503, ETIMEOUT, REQUEST, ScriptedProvider, build_brand,
                                   patch_live, run)
except ImportError:  # pragma: no cover
    from eval_fakes import FakeClock, scenario
    from fault_fakes import (E401, E429_DAILY, E503, ETIMEOUT, REQUEST, ScriptedProvider, build_brand,
                             patch_live, run)


@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    return build_brand(tmp_path_factory.mktemp("brand"))


def executor(monkeypatch, brand, provider) -> LiveExecutor:
    docs, index = brand
    patch_live(monkeypatch, provider)
    return LiveExecutor(judge_enabled=False, docs_dir=docs, rag_index=index, echo=lambda s: None)


def suite(ex, out, clock=None, echo=None):
    clock = clock or FakeClock()
    lines = []
    # `now` follows the fake clock: an unrecorded run's folder is set aside under a timestamp.
    now = lambda: datetime(2030, 1, 1) + timedelta(seconds=clock.t)  # noqa: E731
    result = run_suite([scenario()], ["loop"], 1, out, ex, sleep_s=0, sleep=clock.sleep, clock=clock,
                       now=now, echo=echo or lines.append)
    return result, lines, clock


def records(out):
    path = out / "results.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()] if path.is_file() else []


def studio_cli_run(tmp_path, brand, monkeypatch, provider, *extra):
    docs, index = brand
    patch_live(monkeypatch, provider)
    return studio_cli.main(["run", "--no-research", "--no-memory", "--docs", str(docs), "--rag-index", str(index),
                            "--output-dir", str(tmp_path / "cli"), "--start-date", "2030-01-02", *extra, REQUEST])


# ---------- 503, then success -----------------------------------------------------------
def test_503_then_success_recovers_and_is_not_degraded(tmp_path, brand):
    provider = ScriptedProvider(blueprint=[LLMTransientError(E503)])
    state, out = run(tmp_path, brand, provider)
    assert state.done and state.blueprint is not None and provider.calls["blueprint"] == 2
    assert len(state.errors) == 1 and "503" in state.errors[0]
    assert degradation(state, False) == []                      # recovered: a normal run
    assert recovered_errors(state) and state.queued_post_ids    # kept for the record; posts queued


def test_503_absorbed_by_client_retries_leaves_no_error(tmp_path, brand):
    provider = ScriptedProvider(blueprint=[LLMTransientError(E503)])
    state, _ = run(tmp_path, brand, provider, max_retries=2)
    assert state.done and state.errors == [] and provider.calls["blueprint"] == 2


def test_503_then_success_through_the_runner_is_recorded_ok(tmp_path, brand, monkeypatch):
    ex = executor(monkeypatch, brand, ScriptedProvider(blueprint=[LLMTransientError(E503)]))
    result, _, clock = suite(ex, tmp_path / "eval")
    [rec] = records(tmp_path / "eval")
    assert result.status == "complete" and rec["status"] == "ok" and rec["degraded_reasons"] == []
    assert any("503" in e for e in rec["recovered_errors"]) and clock.sleeps == []   # no rate-limit wait


# ---------- 503 forever ------------------------------------------------------------------
def test_503_forever_stops_the_studio_cleanly(tmp_path, brand):
    provider = ScriptedProvider(blueprint=[LLMTransientError(E503)] * 50)
    state, out = run(tmp_path, brand, provider, max_retries=1)
    assert state.blueprint is None and not state.done and state.queued_post_ids == []
    assert provider.calls["blueprint"] == MAX_ATTEMPTS * 2      # 3 graph tries x (1 + 1 client retry)
    assert len(state.errors) == MAX_ATTEMPTS and all("503" in e for e in state.errors)
    assert "the run did not finish (partial kit)" in degradation(state, False)
    assert not (out / "kit.zip").exists()                       # nothing that looks like a finished kit


def test_503_forever_studio_cli_exits_1_with_the_error_and_no_traceback(tmp_path, brand, monkeypatch, capsys):
    provider = ScriptedProvider(blueprint=[LLMTransientError(E503)] * 50)
    code = studio_cli_run(tmp_path, brand, monkeypatch, provider)
    text = capsys.readouterr()
    assert code == 1
    assert "ERROR: director failed" in text.out and "503" in text.out
    assert "Traceback" not in text.out + text.err


def test_503_forever_runner_waits_then_stops_with_the_resume_message(tmp_path, brand, monkeypatch):
    ex = executor(monkeypatch, brand, ScriptedProvider(blueprint=[LLMTransientError(E503)] * 500))
    result, lines, clock = suite(ex, tmp_path / "eval")
    assert result.status == "quota" and result.recorded == 0 and records(tmp_path / "eval") == []
    assert clock.sleeps == [60, 120, 300, 600, 600, 600]        # then 30 minutes of failures: stop
    assert QUOTA_MESSAGE in lines and any("still failing after" in line for line in lines)


# ---------- 429 daily quota ----------------------------------------------------------------
def test_daily_quota_429_exits_3_and_records_nothing(tmp_path, brand, monkeypatch, capsys):
    docs, index = brand
    provider = ScriptedProvider(blueprint=[LLMTransientError(E429_DAILY)] * 50)
    patch_live(monkeypatch, provider)
    folder = tmp_path / "scen"
    folder.mkdir()
    (folder / "t-launch.json").write_text(scenario().model_dump_json(), encoding="utf-8")
    out = tmp_path / "eval"
    code = evals_cli.main(["run", "--modes", "loop", "--repeats", "1", "--no-judge", "--sleep", "0",
                           "--scenario-dir", str(folder), "--docs", str(docs), "--rag-index", str(index),
                           "--out", str(out)])
    text = capsys.readouterr().out
    assert code == 3 and records(out) == []
    assert QUOTA_MESSAGE in text and "daily quota" in text and "Traceback" not in text
    assert provider.calls["blueprint"] == MAX_ATTEMPTS          # one run's tries; the suite did not loop


# ---------- timeout ------------------------------------------------------------------------
def test_raw_sdk_timeout_is_retried_by_the_graph(tmp_path, brand):
    provider = ScriptedProvider(blueprint=[TimeoutError("read timed out")])
    state, _ = run(tmp_path, brand, provider)
    assert state.done and degradation(state, False) == [] and "TimeoutError" in state.errors[0]


def test_critic_timeout_flags_every_asset_and_queues_nothing(tmp_path, brand):
    provider = ScriptedProvider(critic=[LLMTransientError(ETIMEOUT)])
    state, _ = run(tmp_path, brand, provider)
    assert state.done and state.queued_post_ids == []
    assert all(c.error and not c.passed for c in state.critiques.values())
    assert len(state.needs_review) == 3 and state.revision_round == 0   # unscored assets are not "revised"
    assert any(r.startswith("critic could not score") for r in degradation(state, False))


def test_critic_timeout_is_redone_by_the_runner_then_recorded_ok(tmp_path, brand, monkeypatch):
    ex = executor(monkeypatch, brand, ScriptedProvider(critic=[LLMTransientError(ETIMEOUT)]))
    result, lines, clock = suite(ex, tmp_path / "eval")
    [rec] = records(tmp_path / "eval")
    assert clock.sleeps == [60] and any("temporary limit" in line for line in lines)
    assert rec["status"] == "ok" and rec["metrics"]["critic_pass_rate"] == 1.0


# ---------- 401 / auth (permanent provider errors) ---------------------------------------
def test_auth_error_is_clear_and_the_client_does_not_retry_it(tmp_path, brand):
    provider = ScriptedProvider(blueprint=[LLMAuthError(E401)] * 50)
    state, _ = run(tmp_path, brand, provider, max_retries=3)
    # max_retries=3 would allow 4 calls per try: one call in all shows neither layer retried.
    assert provider.calls["blueprint"] == 1
    [error] = state.errors
    assert state.blueprint is None and "401" in error and "API key not valid" in error
    assert "not retried: the provider rejected the request" in error


def test_auth_error_studio_cli_exits_1_with_the_message(tmp_path, brand, monkeypatch, capsys):
    code = studio_cli_run(tmp_path, brand, monkeypatch, ScriptedProvider(blueprint=[LLMAuthError(E401)] * 50))
    text = capsys.readouterr()
    assert code == 1 and "API key not valid" in text.out and "Traceback" not in text.out + text.err
    assert "campaign kit incomplete: plan (director: no blueprint) failed" in text.err


def test_auth_error_is_not_retried_by_the_graph(tmp_path, brand):
    provider = ScriptedProvider(blueprint=[LLMAuthError(E401)] * 50)
    run(tmp_path, brand, provider)
    assert provider.calls["blueprint"] == 1


def evals_run(tmp_path, brand, monkeypatch, provider):
    docs, index = brand
    patch_live(monkeypatch, provider)
    folder = tmp_path / "scen"
    folder.mkdir()
    for sid in ("t-a", "t-b"):
        (folder / f"{sid}.json").write_text(scenario(id=sid).model_dump_json(), encoding="utf-8")
    out = tmp_path / "eval"
    code = evals_cli.main(["run", "--modes", "single,loop", "--repeats", "1", "--no-judge", "--sleep", "0",
                           "--scenario-dir", str(folder), "--docs", str(docs), "--rag-index", str(index),
                           "--out", str(out)])
    return code, out


def test_auth_error_stops_the_suite_with_exit_4_and_records_nothing(tmp_path, brand, monkeypatch, capsys):
    provider = ScriptedProvider(blueprint=[LLMAuthError(E401)] * 50)
    code, out = evals_run(tmp_path, brand, monkeypatch, provider)
    text = capsys.readouterr().out
    assert code == 4 and records(out) == []
    assert REJECTED_MESSAGE in text and "Traceback" not in text
    assert provider.calls["blueprint"] == 1                     # first run only: no retry, no next run
    assert "degraded" not in text.split(REJECTED_MESSAGE)[0]


def test_permanent_error_in_the_critic_also_stops_the_suite(tmp_path, brand, monkeypatch, capsys):
    provider = ScriptedProvider(critic=[LLMPermanentError("Claude API error 400: Your credit balance is too low")] * 9)
    code, out = evals_run(tmp_path, brand, monkeypatch, provider)
    assert code == 4 and records(out) == [] and provider.calls["critic"] == 1
    assert "credit balance is too low" in capsys.readouterr().out


def test_a_rejected_key_is_never_waited_on_like_a_rate_limit(tmp_path, brand, monkeypatch):
    """A 403 whose text also says "quota" must stop as rejected, not as a quota or a wait."""
    error = LLMAuthError("Gemini API error 403: PERMISSION_DENIED. The caller has no quota project.")
    ex = executor(monkeypatch, brand, ScriptedProvider(blueprint=[error] * 9))
    result, lines, clock = suite(ex, tmp_path / "eval")
    assert result.status == "rejected" and clock.sleeps == [] and records(tmp_path / "eval") == []
    assert any(line.startswith(REJECTED_MESSAGE) for line in lines)
