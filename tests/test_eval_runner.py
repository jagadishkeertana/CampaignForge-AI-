"""Pillar 6: suite runner (fake executor), rate limits, degraded runs, rejudge, manifest, CLI."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from campaignforge.evals.judge import JudgeResult
from campaignforge.evals.metrics import load_state
from campaignforge.evals.ratelimit import (BACKOFF_S, QUOTA_MESSAGE, Backoff, LimitHit, classify,
                                           limit_from_exception)
from campaignforge.evals.run import (MAX_DEGRADED_ATTEMPTS, RESULTS, append_record, build_record, error_record,
                                     git_info, latest, load_results, needs_judge, plan_runs, rejudge_suite,
                                     replace_judges, run_dir_for, run_suite, set_aside, spoilt_by_limit, to_redo,
                                     write_manifest)
from campaignforge.llm.base import LLMError, LLMTransientError
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.state import AssetCritique

try:
    from tests.eval_fakes import START, FakeClock, make_run, record, scenario
except ImportError:  # pragma: no cover
    from eval_fakes import START, FakeClock, make_run, record, scenario

TEMPLATE = "Copy writer unavailable (LLMTransientError); safe template copy used."


# ---------- plan and ordering ---------------------------------------------------------------
def test_runs_interleave_modes_per_scenario_and_repeat():
    s1, s2 = scenario(id="s1"), scenario(id="s2")
    order = [(s.id, m, r) for s, m, r in plan_runs([s1, s2], ["single", "loop"], 2)]
    assert order[:4] == [("s1", "single", 1), ("s1", "loop", 1), ("s1", "single", 2), ("s1", "loop", 2)]
    assert order[4] == ("s2", "single", 1) and len(order) == 8
    with pytest.raises(ValueError):
        plan_runs([s1], ["both"], 1)


class FakeExecutor:
    """behaviour[(sid, mode, repeat)] = an exception, a record, or callable(call_number) -> either."""

    def __init__(self, behaviour=None):
        self.calls, self.dirs, self.behaviour = [], [], behaviour or {}

    def __call__(self, sc, mode, repeat, run_dir):
        self.calls.append((sc.id, mode, repeat))
        self.dirs.append(run_dir)
        action = self.behaviour.get((sc.id, mode, repeat))
        if callable(action):
            action = action(sum(c == (sc.id, mode, repeat) for c in self.calls))
        if isinstance(action, BaseException):
            raise action
        run_dir.mkdir(parents=True, exist_ok=True)
        rec = action if action is not None else record(sc.id, mode, repeat, judge=7.0)
        return rec.model_copy(update={"run_dir": str(run_dir)})


def suite(tmp_path, executor, scenarios=None, repeats=1, **kw):
    echoes, clock = [], FakeClock()
    result = run_suite(scenarios or [scenario(id="s1"), scenario(id="s2")], ["single", "loop"], repeats,
                       tmp_path, executor, sleep_s=0, sleep=clock.sleep, clock=clock, echo=echoes.append, **kw)
    return result, echoes, clock


def test_resume_skips_completed_runs(tmp_path):
    append_record(tmp_path / RESULTS, record("s1", "single", 1))
    append_record(tmp_path / RESULTS, record("s1", "loop", 1))
    ex = FakeExecutor()
    result, echoes, _ = suite(tmp_path, ex)
    assert ex.calls == [("s2", "single", 1), ("s2", "loop", 1)]
    assert result.skipped == 2 and result.recorded == 2 and result.status == "complete"
    assert any("Resuming: 2 of 4" in e for e in echoes)


def test_a_failing_run_is_recorded_and_the_suite_continues(tmp_path):
    ex = FakeExecutor({("s1", "loop", 1): RuntimeError("node exploded")})
    result, _, _ = suite(tmp_path, ex)
    assert len(ex.calls) == 4 and result.errors == 1 and result.recorded == 4
    bad = [r for r in load_results(tmp_path / RESULTS) if r.status == "error"]
    assert len(bad) == 1 and "node exploded" in bad[0].error and not bad[0].metrics.error_ok


def test_retry_errors_reruns_only_error_records(tmp_path):
    append_record(tmp_path / RESULTS, record("s1", "single", 1, status="error"))
    append_record(tmp_path / RESULTS, record("s1", "loop", 1))
    ex = FakeExecutor()
    suite(tmp_path, ex, scenarios=[scenario(id="s1")], retry_errors=True)
    assert ex.calls == [("s1", "single", 1)]
    assert {r.status for r in latest(load_results(tmp_path / RESULTS))} == {"ok"}


def test_ctrl_c_stops_cleanly_and_keeps_finished_runs(tmp_path):
    ex = FakeExecutor({("s1", "loop", 1): KeyboardInterrupt()})
    result, echoes, _ = suite(tmp_path, ex)
    assert result.status == "interrupted" and result.recorded == 1
    assert any("Ctrl+C" in e for e in echoes)


def test_an_unfinished_run_folder_is_renamed_not_deleted(tmp_path):
    folder = tmp_path / "s1" / "single" / "r1"
    folder.mkdir(parents=True)
    (folder / "state.json").write_text("{}", encoding="utf-8")
    moved = set_aside(folder, datetime(2030, 1, 1, 12, 0))
    assert moved.name == "r1.partial-20300101-120000" and (moved / "state.json").is_file()
    assert set_aside(folder, datetime(2030, 1, 1)) is None


def test_progress_lines_show_count_and_estimate(tmp_path):
    _, echoes, _ = suite(tmp_path, FakeExecutor())
    assert echoes[0].startswith("[1/4] s1 single r1")
    assert any("est." in e and "left" in e for e in echoes)


def test_broken_results_line_is_skipped_with_a_warning(tmp_path):
    append_record(tmp_path / RESULTS, record("s1", "single", 1))
    with (tmp_path / RESULTS).open("a", encoding="utf-8") as f:
        f.write('{"scenario": "cut by a cra\n')
    warnings = []
    assert len(load_results(tmp_path / RESULTS, warnings.append)) == 1 and warnings


def test_error_record_for_an_expected_preflight_error(tmp_path):
    sc = scenario(category="input_edge", expected_platforms=[], expect_error="not supported")
    rec = error_record(sc, "single", 1, tmp_path / "none",
                       ValueError("TikTok is not supported; this studio makes assets for ..."),
                       datetime(2030, 1, 1, tzinfo=timezone.utc), START)
    assert rec.status == "error" and rec.metrics.error_ok and rec.metrics.all_checks


# ---------- rate limits ---------------------------------------------------------------------
@pytest.mark.parametrize("text,kind", [
    ("Gemini API error 503: This model is currently experiencing high demand.", "temporary"),
    ("Gemini API error 429: Too many requests", "temporary"),
    ("LLMTransientError: request timed out", "temporary"),
    ("Gemini API error 429: RESOURCE_EXHAUSTED", "daily"),
    ("You exceeded your current quota, please check your plan", "daily"),
    ("ValueError: bad schema", None),
    (None, None),
])
def test_classify_daily_vs_temporary(text, kind):
    assert classify(text) == kind


def test_limit_from_exception_follows_the_cause_chain():
    try:
        try:
            raise LLMTransientError("Gemini API error 503: high demand")
        except LLMTransientError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as exc:
        hit = limit_from_exception(exc)
    assert hit is not None and hit.kind == "temporary"
    assert limit_from_exception(LLMTransientError("connection reset")).kind == "temporary"
    assert limit_from_exception(LLMError("schema mismatch")) is None


def test_backoff_waits_60_120_300_600_then_600():
    clock = FakeClock()
    b = Backoff(sleep=clock.sleep, clock=clock, echo=lambda _: None, max_failing_s=10 ** 6)
    for _ in range(6):
        assert b.hit("temporary", "503")
    assert clock.sleeps == [60, 120, 300, 600, 600, 600] and list(BACKOFF_S) == [60, 120, 300, 600]
    b.ok()
    assert b.hit("temporary", "503") and clock.sleeps[-1] == 60


def test_backoff_stops_after_30_minutes_of_continuous_failures():
    clock, echoes = FakeClock(), []
    b = Backoff(sleep=clock.sleep, clock=clock, echo=echoes.append)
    hits = 0
    while b.hit("temporary", "503 high demand"):
        hits += 1
    # 28 min after 5 waits (< 30): one more wait; the next failure, at 38 min, stops
    assert hits == 6 and clock.t == 60 + 120 + 300 + 600 + 600 + 600
    assert QUOTA_MESSAGE in echoes and any("still failing" in e for e in echoes)


def test_backoff_stops_at_once_on_a_daily_quota():
    clock, echoes = FakeClock(), []
    assert not Backoff(sleep=clock.sleep, clock=clock, echo=echoes.append).hit("daily", "RESOURCE_EXHAUSTED")
    assert clock.sleeps == [] and QUOTA_MESSAGE in echoes


def test_temporary_limit_waits_logs_and_redoes_the_run(tmp_path):
    ex = FakeExecutor({("s1", "single", 1): lambda n: LimitHit("temporary", "503 high demand") if n <= 2 else None})
    result, echoes, clock = suite(tmp_path, ex)
    assert result.status == "complete" and result.recorded == 4
    assert clock.sleeps == [60, 120]
    assert [w for w, _ in result.waits] == [60, 120]
    assert sum("temporary limit" in e for e in echoes) == 2
    assert ex.calls.count(("s1", "single", 1)) == 3


def test_daily_quota_stops_the_suite_without_recording(tmp_path):
    ex = FakeExecutor({("s1", "loop", 1): LimitHit("daily", "429 RESOURCE_EXHAUSTED")})
    result, echoes, clock = suite(tmp_path, ex)
    assert result.status == "quota" and result.recorded == 1 and clock.sleeps == []
    assert QUOTA_MESSAGE in echoes
    assert [r.key for r in load_results(tmp_path / RESULTS)] == [("s1", "single", 1)]


def test_continuous_temporary_failures_stop_after_30_minutes(tmp_path):
    ex = FakeExecutor({("s1", "single", 1): LimitHit("temporary", "503")})
    result, echoes, clock = suite(tmp_path, ex)
    assert result.status == "quota" and result.recorded == 0 and sum(clock.sleeps) >= 25 * 60
    assert QUOTA_MESSAGE in echoes


def test_spoilt_by_limit_only_when_the_run_was_damaged(tmp_path):
    state = load_state(make_run(tmp_path / "run"))
    assert spoilt_by_limit(state) is None
    recovered = state.model_copy(update={"errors": ["director failed (attempt 1): LLMTransientError: 503"]})
    assert spoilt_by_limit(recovered) is None                     # retried and finished
    crit = {**state.critiques, Platform.LINKEDIN: AssetCritique(
        platform=Platform.LINKEDIN, score=0, passed=False,
        error="critic LLM call failed (LLMTransientError: Gemini API error 429: RESOURCE_EXHAUSTED)")}
    hit = spoilt_by_limit(state.model_copy(update={"critiques": crit}))
    assert hit is not None and hit.kind == "daily"
    unfinished = state.model_copy(update={"done": False, "errors": ["director failed: LLMTransientError: 503"]})
    assert spoilt_by_limit(unfinished).kind == "temporary"
    assert spoilt_by_limit(state.model_copy(update={"done": False, "errors": ["designer failed: ValueError"]})) is None


# ---------- degraded runs -------------------------------------------------------------------
def test_build_record_marks_template_copy_degraded_and_skips_the_judge(tmp_path):
    folder = make_run(tmp_path / "run", warnings=[TEMPLATE])
    calls = []
    rec = build_record(scenario(), "single", 1, folder, started=datetime(2030, 1, 1, tzinfo=timezone.utc),
                       start=START, latency=1.0, usage={"llm_calls": 2}, docs_dir=_docs(tmp_path),
                       judge_fn=lambda s: calls.append(1) or JudgeResult(score=10.0))
    assert rec.status == "degraded" and "template copy" in rec.degraded_reasons[0] and rec.judge is None
    assert calls == []


def test_build_record_for_a_normal_run_keeps_recovered_errors_and_judges(tmp_path):
    folder = make_run(tmp_path / "run")
    state_path = folder / "state.json"
    data = json.loads(state_path.read_text(encoding="utf-8"))
    data["errors"] = ["director failed (attempt 1): LLMTransientError: Gemini API error 503: high demand"]
    state_path.write_text(json.dumps(data), encoding="utf-8")
    rec = build_record(scenario(), "loop", 1, folder, started=datetime(2030, 1, 1, tzinfo=timezone.utc),
                       start=START, latency=1.0, usage={}, docs_dir=_docs(tmp_path),
                       judge_fn=lambda s: JudgeResult(score=8.0))
    assert rec.status == "ok" and rec.judge.score == 8.0 and "503" in rec.recovered_errors[0]


_DOCS = {}


def _docs(tmp_path):
    from campaignforge.rag.sample_docs import write_samples
    if "dir" not in _DOCS:
        folder = tmp_path / "brand_docs"
        write_samples(folder)
        _DOCS["dir"] = folder
    return _DOCS["dir"]


def test_a_degraded_rate_limit_run_is_recorded_then_waits(tmp_path):
    ex = FakeExecutor({("s1", "single", 1): record("s1", "single", 1, status="degraded")})
    result, echoes, clock = suite(tmp_path, ex, scenarios=[scenario(id="s1")])
    assert result.degraded == 1 and result.recorded == 2 and clock.sleeps == [60]
    assert any("DEGRADED" in e for e in echoes)


def test_degraded_runs_are_redone_on_resume_at_most_twice_more(tmp_path):
    degraded = lambda n: record("s1", "single", 1, status="degraded",  # noqa: E731
                                reasons=["research requested but no notes were produced"])
    ex = FakeExecutor({("s1", "single", 1): degraded})
    for _ in range(4):                       # first run + 3 resumes
        suite(tmp_path, ex, scenarios=[scenario(id="s1")])
    assert ex.calls.count(("s1", "single", 1)) == MAX_DEGRADED_ATTEMPTS == 3
    names = [d.name for d in ex.dirs if d.parent.name == "single"]
    assert names == ["r1", "r1-attempt2", "r1-attempt3"]       # each attempt keeps its own folder
    records = load_results(tmp_path / RESULTS)
    assert [r.attempt for r in records if r.mode == "single"] == [1, 2, 3]
    assert to_redo(records) == set()


def test_a_redo_that_comes_back_clean_replaces_the_degraded_run(tmp_path):
    ex = FakeExecutor({("s1", "single", 1): lambda n: record("s1", "single", 1, status="degraded",
                                                             reasons=["critic could not score an asset"])
                       if n == 1 else None})
    suite(tmp_path, ex, scenarios=[scenario(id="s1")])
    suite(tmp_path, ex, scenarios=[scenario(id="s1")])
    final = {r.key: r for r in latest(load_results(tmp_path / RESULTS))}
    assert final[("s1", "single", 1)].status == "ok" and final[("s1", "single", 1)].attempt == 2


# ---------- judge pending never redoes the campaign ---------------------------------------
def test_a_pending_judge_keeps_the_run_and_does_not_rename_it(tmp_path):
    pending = JudgeResult(status="pending", error="judge call failed (LLMTransientError: 503 high demand)")
    ex = FakeExecutor({("s1", "single", 1): record("s1", "single", 1, judge_result=pending)})
    result, echoes, clock = suite(tmp_path, ex, scenarios=[scenario(id="s1")])
    assert ex.calls.count(("s1", "single", 1)) == 1 and result.pending_judges == 1
    assert clock.sleeps == [60]                                    # the service is busy: wait, then go on
    rec = next(r for r in load_results(tmp_path / RESULTS) if r.mode == "single")
    assert rec.status == "ok" and rec.judge.status == "pending" and needs_judge(rec)
    assert not list(tmp_path.glob("s1/single/*.partial-*"))
    suite(tmp_path, ex, scenarios=[scenario(id="s1")])            # resume: the run is NOT redone
    assert ex.calls.count(("s1", "single", 1)) == 1


def test_a_daily_quota_in_the_judge_records_the_run_then_stops(tmp_path):
    pending = JudgeResult(status="pending", error="judge call failed (429 RESOURCE_EXHAUSTED)")
    ex = FakeExecutor({("s1", "single", 1): record("s1", "single", 1, judge_result=pending)})
    result, echoes, _ = suite(tmp_path, ex, scenarios=[scenario(id="s1")])
    assert result.status == "quota" and result.recorded == 1 and QUOTA_MESSAGE in echoes


# ---------- rejudge -----------------------------------------------------------------------
def _rejudge_fixture(tmp_path):
    folder = make_run(tmp_path / "run")
    rows = [record("s1", "single", 1, judge=7.0),                         # fine: untouched
            record("s1", "loop", 1),                                      # judge missing
            record("s2", "single", 1, judge_result=JudgeResult(status="failed", error="bad JSON")),
            record("s2", "loop", 1, judge_result=JudgeResult(status="pending", error="503 high demand")),
            record("s3", "single", 1, status="degraded"),                 # degraded: left to `run`
            record("s3", "loop", 1, status="error")]                      # no content
    rows = [r.model_copy(update={"run_dir": str(folder)}) for r in rows]
    rows[5] = rows[5].model_copy(update={"metrics": rows[5].metrics.model_copy(update={"assets": []})})
    path = tmp_path / RESULTS
    for r in rows:
        append_record(path, r)
    with path.open("a", encoding="utf-8") as f:
        f.write("{broken line\n")
    return path, rows


def test_rejudge_fills_only_missing_pending_or_failed_judges(tmp_path):
    path, rows = _rejudge_fixture(tmp_path)
    assert [needs_judge(r) for r in rows] == [False, True, True, True, False, False]
    seen = []

    def judge_fn(rec):
        seen.append(rec.key)
        return JudgeResult(score=9.0, calls=1, provider="fake/judge")

    out = rejudge_suite(tmp_path, judge_fn, sleep_s=0, echo=lambda _: None)
    assert out.status == "complete" and out.judged == 3 and out.still_failed == 0
    assert seen == [("s1", "loop", 1), ("s2", "single", 1), ("s2", "loop", 1)]
    after = {r.key: r for r in load_results(path)}
    assert after[("s1", "single", 1)].judge.score == 7.0
    for r in rows:   # only the judge field changed
        assert after[r.key].model_dump(exclude={"judge"}) == r.model_dump(exclude={"judge"})
    assert "{broken line" in path.read_text(encoding="utf-8")


def test_rejudge_waits_on_a_temporary_limit_and_stops_on_daily_quota(tmp_path):
    path, _ = _rejudge_fixture(tmp_path)
    clock = FakeClock()
    answers = iter([JudgeResult(status="pending", error="503 high demand"), JudgeResult(score=8.0),
                    JudgeResult(status="pending", error="429 RESOURCE_EXHAUSTED")])
    echoes = []
    out = rejudge_suite(tmp_path, lambda rec: next(answers), sleep_s=0, sleep=clock.sleep, clock=clock,
                        echo=echoes.append)
    assert out.status == "quota" and out.judged == 1 and clock.sleeps == [60] and QUOTA_MESSAGE in echoes
    after = {r.key: r for r in load_results(path)}
    assert after[("s1", "loop", 1)].judge.score == 8.0
    assert after[("s2", "single", 1)].judge.status == "failed"     # not reached: unchanged


def test_replace_judges_updates_the_last_line_of_a_run(tmp_path):
    path = tmp_path / RESULTS
    append_record(path, record("s1", "single", 1, judge=1.0))
    append_record(path, record("s1", "single", 1, judge=2.0))
    replace_judges(path, {("s1", "single", 1): JudgeResult(score=9.0)})
    assert [r.judge.score for r in load_results(path)] == [1.0, 9.0]


def test_run_dirs_per_attempt():
    assert run_dir_for("o", "s", "loop", 2).as_posix() == "o/s/loop/r2"
    assert run_dir_for("o", "s", "loop", 2, 3).as_posix() == "o/s/loop/r2-attempt3"


# ---------- manifest ------------------------------------------------------------------------
def test_manifest_has_commit_and_dirty(tmp_path):
    write_manifest(tmp_path, {"modes": ["single"]}, git=lambda: {"commit": "abc123", "dirty": False})
    entry = json.loads((tmp_path / "manifest.jsonl").read_text(encoding="utf-8"))
    assert entry["commit"] == "abc123" and entry["dirty"] is False and entry["modes"] == ["single"]


def test_git_info_uses_argument_lists_and_reports_failure_as_null():
    calls = []

    class Done:
        def __init__(self, out, code=0):
            self.stdout, self.returncode = out, code

    def fake_run(args, **kw):
        calls.append((args, kw))
        return Done("deadbeef\n") if args[1] == "rev-parse" else Done(" M CLAUDE.md\n")

    assert git_info(fake_run) == {"commit": "deadbeef", "dirty": True}
    assert all(isinstance(a, list) and a[0] == "git" and not kw.get("shell") for a, kw in calls)
    clean = lambda args, **kw: Done("deadbeef\n" if args[1] == "rev-parse" else "")  # noqa: E731
    assert git_info(clean)["dirty"] is False

    def broken(args, **kw):
        raise FileNotFoundError("git not installed")

    assert git_info(broken) == {"commit": None, "dirty": None}
    assert git_info(lambda args, **kw: Done("", 128)) == {"commit": None, "dirty": None}


# ---------- CLI ------------------------------------------------------------------------------
def test_cli_list_and_input_errors(capsys, tmp_path):
    from campaignforge.evals.cli import main, parse_args
    assert main(["list"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 30
    assert main(["run", "--modes", "both"]) == 2            # before any provider is built
    assert main(["run", "--repeats", "0"]) == 2
    assert main(["run", "--scenarios", "no-such-id"]) == 2
    assert "unknown scenario" in capsys.readouterr().err
    assert main(["rejudge", "--in", str(tmp_path)]) == 2     # no results.jsonl
    assert parse_args(["rejudge", "--in", "x"]).in_dir.name == "x"
    assert parse_args(["rejudge", "--out", "y"]).in_dir.name == "y"   # old spelling still works
    assert parse_args(["judge-check"]).command == "judge-check"
