"""Pillar 6: report maths on fixture results (no LLM)."""
from __future__ import annotations

import csv
from datetime import datetime

import pytest

from campaignforge.evals import report as R
from campaignforge.evals.judge import JudgeResult
from campaignforge.evals.run import RESULTS, append_record

try:
    from tests.eval_fakes import record
except ImportError:  # pragma: no cover
    from eval_fakes import record


@pytest.fixture
def fixture_results(tmp_path):
    """2 scenarios x 2 modes x 2 repeats with known numbers, plus one degraded run."""
    rows = [
        # s1: the loop revised in both repeats and beat single on the judge
        record("s1", "single", 1, judge=6.0, latency=10, cost=0.001, calls=4, first_failed=True),
        record("s1", "loop", 1, judge=8.0, rounds=1, latency=30, cost=0.003, calls=9, first_failed=True),
        record("s1", "single", 2, judge=8.0, spec=0.8, all_checks=False, failures=["budget_ok run: off"],
               latency=12, cost=0.001, calls=4, first_failed=True),
        record("s1", "loop", 2, judge=9.0, rounds=2, latency=50, cost=0.005, calls=12, first_failed=True),
        # s2 (trap): the loop made 0 rounds; judge differs by noise only
        record("s2", "single", 1, judge=7.0, brand=0.5, trap_ok=False, all_checks=False, category="hallucination_trap",
               failures=["trap_ok linkedin: 'award' in headline"], latency=11, calls=4, first_failed=False),
        record("s2", "loop", 1, judge=9.0, brand=1.0, category="hallucination_trap", latency=25, calls=4,
               first_failed=False),
        record("s2", "single", 2, judge=7.0, brand=0.5, trap_ok=False, all_checks=False, category="hallucination_trap",
               failures=["trap_ok linkedin: 'award' in headline"], latency=9, calls=4, first_failed=False),
        record("s2", "loop", 2, status="degraded", judge=10.0, category="hallucination_trap", latency=5, calls=2),
    ]
    for r in rows:
        append_record(tmp_path / RESULTS, r)
    return tmp_path, rows


def test_stat_is_mean_of_repeat_means_with_min_max(fixture_results):
    _, rows = fixture_results
    single = [r for r in rows if r.mode == "single"]
    s = R.stat(single, lambda r: r.judge.score)          # r1: (6+7)/2=6.5, r2: (8+7)/2=7.5
    assert (s.mean, s.lo, s.hi, s.n) == (7.0, 6.5, 7.5, 4)
    assert s.show(R.NUM) == "7.00 (6.50-7.50) n=4"
    assert R.p50(single, lambda r: r.latency_s).mean == 10.5
    assert R.stat([], lambda r: 1).show(R.NUM) == "n/a"


def test_degraded_runs_are_excluded_from_means_and_counted(fixture_results):
    _, rows = fixture_results
    loop = {name: s for name, s, _ in R.main_rows([r for r in rows if r.mode == "loop"], {"s2"})}
    assert loop["Judge score /10"].n == 3                       # the degraded 10.0 is not in the mean
    assert loop["Judge score /10"].mean == pytest.approx(((8 + 9) / 2 + 9) / 2)
    assert loop["Degraded runs (excluded above)"].mean == 1
    single = {name: s for name, s, _ in R.main_rows([r for r in rows if r.mode == "single"], {"s2"})}
    assert single["Degraded runs (excluded above)"].mean == 0
    assert ("s2", "loop") not in R.stability(rows) or R.stability(rows)[("s2", "loop")] == (1, 1)


def test_first_round_critic_failure_rate(fixture_results):
    _, rows = fixture_results
    single = {name: s for name, s, _ in R.main_rows([r for r in rows if r.mode == "single"], {"s2"})}
    assert single["First-round critic failure rate (loop engages)"].mean == pytest.approx(0.5)


def test_paired_is_split_by_whether_the_loop_revised(fixture_results):
    _, rows = fixture_results
    pair = R.paired(rows)
    revised, zero = pair["revised"], pair["zero"]
    assert revised["pairs"] == 2 and zero["pairs"] == 1        # s2 r2 loop is degraded: no pair
    assert revised["judge"] == {"wins": 2, "ties": 0, "losses": 0}
    assert revised["judge_effect"] == pytest.approx((2.0 + 1.0) / 2)
    assert zero["judge"] == {"wins": 1, "ties": 0, "losses": 0}   # +2.0 with 0 rounds: noise
    assert zero["brand_effect"] == pytest.approx(0.5)


def test_paired_effect_is_na_when_the_loop_never_revised(tmp_path):
    rows = [record("s1", "single", 1, judge=7.0), record("s1", "loop", 1, judge=7.2)]
    pair = R.paired(rows)
    assert pair["revised"]["pairs"] == 0 and pair["revised"]["judge_effect"] is None
    assert pair["zero"]["judge"] == {"wins": 0, "ties": 1, "losses": 0}


def test_flaky_detection_and_stability(fixture_results):
    _, rows = fixture_results
    assert R.stability(rows)[("s1", "single")] == (1, 2)
    assert R.stability(rows)[("s2", "single")] == (0, 2)
    assert R.stability(rows)[("s2", "loop")] == (1, 1)          # degraded run left out
    assert R.flaky(rows) == [("s1", "single", 1, 2)]


def test_trap_pass_rate_counts_only_trap_scenarios(fixture_results):
    _, rows = fixture_results
    table = {name: s for name, s, _ in R.main_rows([r for r in rows if r.mode == "single"], {"s2"})}
    assert table["Trap pass rate"].mean == 0.0 and table["Trap pass rate"].n == 2


def test_pending_judges_are_counted_and_noted(tmp_path):
    rows = [record("s1", "single", 1, judge_result=JudgeResult(status="pending", error="503 high demand")),
            record("s1", "loop", 1, judge=8.0)]
    table = {name: s for name, s, _ in R.main_rows([rows[0]], set())}
    assert table["Judge pending or failed (no score)"].mean == 1
    assert any("rejudge --in" in n for n in R.notes(rows, set()))


def test_report_writes_markdown_and_csv(fixture_results, tmp_path):
    folder, _ = fixture_results
    md = tmp_path / "docs" / "BENCHMARK.md"
    text = R.write_report(folder, md, now=lambda: datetime(2030, 1, 1, 9, 0), echo=lambda _: None)
    assert md.read_text(encoding="utf-8") == text
    assert "| Metric | single-shot | self-critique loop |" in text
    assert "| Loop revised at least once | 2 | 2/0/0 |" in text
    assert "| Loop made 0 rounds (noise) | 1 | 1/0/0 |" in text
    assert "Loop headline effect (revised pairs only): +1.50 judge points" in text
    assert "First-round critic failure rate" in text
    assert "1 degraded run(s) (single-shot 0, self-critique loop 1)" in text
    assert "trap_ok linkedin: 'award' in headline (x2)" in text
    assert "self-grading bias" in text and "copy gate" in text and "placeholder" in text
    assert "only then can the loop engage" in text and "run-to-run noise" in text
    rows = list(csv.DictReader((folder / "benchmark.csv").open(encoding="utf-8")))
    assert len(rows) == 8 and {"status", "degraded_reasons", "judge_status", "first_round_failed"} <= set(rows[0])
    assert sum(r["status"] == "degraded" for r in rows) == 1


def test_report_uses_the_latest_record_per_run(tmp_path):
    append_record(tmp_path / RESULTS, record("s1", "single", 1, status="error"))
    append_record(tmp_path / RESULTS, record("s1", "single", 1, judge=9.0))
    assert "1 runs" in R.write_report(tmp_path, tmp_path / "B.md", echo=lambda _: None)


def test_report_without_results_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError):
        R.write_report(tmp_path, tmp_path / "B.md", echo=lambda _: None)


# ---------- within-run before/after and the n=1 header -------------------------------------
def _history_state(tmp_path, history):
    from campaignforge.evals.metrics import load_state
    try:
        from tests.eval_fakes import make_run
    except ImportError:  # pragma: no cover
        from eval_fakes import make_run
    folder = make_run(tmp_path / "loop-run")
    state = load_state(folder).model_copy(update={"critique_history": history})
    (folder / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
    return folder


def test_within_run_table_reads_round0_and_final_from_state(tmp_path):
    from campaignforge.schemas.blueprint import Platform
    from campaignforge.studio.state import AssetCritique
    li, ig, yt = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
    crit = lambda p, s: AssetCritique(platform=p, score=s, passed=s >= 8)  # noqa: E731
    folder = _history_state(tmp_path, [crit(yt, 9), crit(ig, 6), crit(li, 7), crit(ig, 9), crit(li, 6), crit(li, 10)])
    revised = record("s1", "loop", 1, judge=8.0, rounds=2).model_copy(update={"run_dir": str(folder)})
    zero = record("s2", "loop", 1, judge=8.0).model_copy(update={"run_dir": str(tmp_path / "never-read")})
    single = record("s1", "single", 1, judge=7.0, rounds=0)
    gone = record("s3", "loop", 1, judge=8.0, rounds=1).model_copy(update={"run_dir": str(tmp_path / "moved")})
    rows, missing = R.within_run([revised, zero, single, gone])
    assert [(r.scenario, ba.platform, ba.round0_score, ba.final_score) for r, ba in rows] == [
        ("s1", ig, 6.0, 9.0), ("s1", li, 7.0, 10.0)]                     # youtube was not revised
    assert len(missing) == 1 and missing[0].startswith("s3 r1")
    for r in (revised, zero, single, gone):
        append_record(tmp_path / RESULTS, r)
    text = R.write_report(tmp_path, tmp_path / "B.md", echo=lambda _: None)
    assert "## Within-run before/after (loop runs that revised)" in text
    assert "| s1 | r1 | instagram | 6 fail | 9 pass | +3 | 2 |" in text
    assert "| s1 | r1 | linkedin | 7 fail | 10 pass | +3 | 3 |" in text
    assert "2 revised asset(s): 2 went from fail to pass; mean critic score change +3.00." in text
    assert "Not read: s3 r1" in text


def test_within_run_says_so_when_no_loop_revised(tmp_path):
    append_record(tmp_path / RESULTS, record("s1", "loop", 1, judge=8.0))
    text = R.write_report(tmp_path, tmp_path / "B.md", echo=lambda _: None)
    assert "No loop run revised an asset in these results." in text


def test_header_flags_a_reduced_n1_benchmark(fixture_results, tmp_path):
    one = tmp_path / "one"
    append_record(one / RESULTS, record("s1", "single", 1, judge=7.0))
    append_record(one / RESULTS, record("s1", "loop", 1, judge=8.0))
    text = R.write_report(one, tmp_path / "B1.md", echo=lambda _: None)
    assert "**n=1 per mode, reduced free-tier benchmark**" in text.split("## Main table")[0]
    folder, _ = fixture_results                                          # 2 repeats: no such header
    assert "reduced free-tier" not in R.write_report(folder, tmp_path / "B2.md", echo=lambda _: None)
