"""Pillar 6 Phase B, fault injection (c): missing and corrupt files, offline.

Brand docs folder missing/empty, a corrupt PDF, a missing or corrupt RAG index, a corrupt
state.json, a results.jsonl with one broken line, a missing schedule.csv, and an image provider
that raises, through the RAG CLI, run_studio, LiveExecutor/run_suite, rejudge and the report.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from campaignforge.evals import cli as evals_cli
from campaignforge.evals.judge import JudgeResult
from campaignforge.evals.metrics import compute_metrics, degradation
from campaignforge.evals.report import write_report
from campaignforge.evals.run import (RESULTS, LiveExecutor, LiveJudge, append_record, build_record, load_results,
                                     rejudge_suite, run_suite)
from campaignforge.rag import cli as rag_cli
from campaignforge.schemas.blueprint import PLATFORM_SPECS
from campaignforge.studio import cli as studio_cli
from campaignforge.studio.preflight import PreflightError
from campaignforge.tools.banner import ImageProviderError

try:
    from tests.eval_fakes import START, FakeClock, make_run, record, scenario
    from tests.fault_fakes import REQUEST, ScriptedProvider, build_brand, patch_live, run
except ImportError:  # pragma: no cover
    from eval_fakes import START, FakeClock, make_run, record, scenario
    from fault_fakes import REQUEST, ScriptedProvider, build_brand, patch_live, run

CORRUPT_PDF = b"%PDF-1.7\n1 0 obj << /Type /Catalog /Pages 2 0 R >>\nthis is not a real pdf body\n%%EOF"


@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    return build_brand(tmp_path_factory.mktemp("brand"))


def no_client():
    raise AssertionError("no API client may be built when the input files are bad")


def rag(argv, capsys):
    code = rag_cli.main(argv, client_factory=no_client)
    text = capsys.readouterr()
    return code, text.out, text.err


# ---------- brand docs folder ------------------------------------------------------------
def test_missing_brand_docs_folder_is_one_clear_line(tmp_path, capsys):
    for command in ("chunks", "ingest"):
        code, out, err = rag([command, "--docs", str(tmp_path / "nope")], capsys)
        assert code == 1 and "ERROR: Folder not found" in err and "Traceback" not in out + err


def test_empty_brand_docs_folder_is_one_clear_line(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    code, out, err = rag(["chunks", "--docs", str(tmp_path / "docs")], capsys)
    assert code == 1 and "ERROR: No PDF files" in err


def test_a_folder_with_only_a_corrupt_pdf_fails_clearly(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "broken.pdf").write_bytes(CORRUPT_PDF)
    code, out, err = rag(["--index", str(tmp_path / "i.npz"), "ingest", "--docs", str(docs)], capsys)
    assert code == 1 and "No usable PDF text" in err and "broken.pdf" in err
    assert not (tmp_path / "i.npz").exists()


def test_a_corrupt_pdf_next_to_good_ones_is_skipped_and_reported(tmp_path, brand, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    for pdf in brand[0].glob("*.pdf"):
        (docs / pdf.name).write_bytes(pdf.read_bytes())
    (docs / "broken.pdf").write_bytes(CORRUPT_PDF)
    code, out, err = rag(["chunks", "--docs", str(docs), "--no-wrap"], capsys)
    assert code == 0 and "Skipped broken.pdf" in out and "[Product Fact Sheet, Page 1]" in out


# ---------- RAG index --------------------------------------------------------------------
def test_missing_rag_index_is_one_clear_line(tmp_path, capsys):
    code, out, err = rag(["--index", str(tmp_path / "none.npz"), "search", "pricing"], capsys)
    assert code == 1 and "No index at" in err and "run ingest first" in err


def test_corrupt_rag_index_asks_for_a_reingest(tmp_path, capsys):
    bad = tmp_path / "index.npz"
    bad.write_bytes(b"PK\x03\x04 not a numpy archive")
    code, out, err = rag(["--index", str(bad), "search", "pricing"], capsys)
    assert code == 1 and "Index is corrupt, re-run ingest" in err


def test_studio_without_a_rag_index_stops_before_any_llm_call(tmp_path, brand):
    provider = ScriptedProvider()
    with pytest.raises(PreflightError) as err:
        run(tmp_path, brand, provider, index=tmp_path / "missing.npz")
    assert "not found; nothing was generated" in str(err.value)
    assert f"python -m campaignforge.rag.cli --index {tmp_path / 'missing.npz'} ingest --docs {brand[0]}" in str(err.value)
    assert sum(provider.calls.values()) == 0


def test_studio_cli_without_a_rag_index_exits_2_with_the_build_command(tmp_path, monkeypatch, capsys):
    provider = ScriptedProvider()
    patch_live(monkeypatch, provider)
    index, docs = tmp_path / "none.npz", tmp_path / "docs"
    code = studio_cli.main(["run", "--rag-index", str(index), "--docs", str(docs), "--output-dir",
                            str(tmp_path / "out"), REQUEST])
    err = capsys.readouterr().err
    assert code == 2 and sum(provider.calls.values()) == 0 and not (tmp_path / "out").exists()
    assert err.strip() == (f"Error: RAG index {index} not found; nothing was generated. Build it first: "
                           f"python -m campaignforge.rag.cli --index {index} ingest --docs {docs}")


def test_evals_run_without_a_rag_index_stops_before_any_llm_call(tmp_path, brand, monkeypatch, capsys):
    provider = ScriptedProvider()
    patch_live(monkeypatch, provider)
    code = evals_cli.main(["run", "--scenarios", "mp-launch-3p", "--repeats", "1", "--out", str(tmp_path / "e"),
                           "--docs", str(brand[0]), "--rag-index", str(tmp_path / "missing.npz")])
    err = capsys.readouterr().err
    assert code == 2 and "RAG index" in err and "rag.cli --index" in err and sum(provider.calls.values()) == 0
    assert len(err.strip().splitlines()) == 1


def test_evals_run_with_a_corrupt_rag_index_exits_2(tmp_path, brand, monkeypatch, capsys):
    bad = tmp_path / "index.npz"
    bad.write_bytes(b"PK\x03\x04 not a numpy archive")
    patch_live(monkeypatch, ScriptedProvider())
    code = evals_cli.main(["run", "--scenarios", "mp-launch-3p", "--out", str(tmp_path / "e"),
                           "--docs", str(brand[0]), "--rag-index", str(bad)])
    assert code == 2 and "does not load" in capsys.readouterr().err


@pytest.mark.parametrize("make_docs, message", [
    (lambda d: None, "not found"),
    (lambda d: d.mkdir(), "no PDF files"),
])
def test_evals_run_with_missing_or_empty_docs_exits_2(tmp_path, brand, monkeypatch, capsys, make_docs, message):
    docs = tmp_path / "docs"
    make_docs(docs)
    patch_live(monkeypatch, ScriptedProvider())
    code = evals_cli.main(["run", "--scenarios", "mp-launch-3p", "--out", str(tmp_path / "e"),
                           "--docs", str(docs), "--rag-index", str(brand[1])])
    assert code == 2 and message in capsys.readouterr().err


def test_evals_run_without_an_api_key_exits_2_and_never_prints_a_key(tmp_path, brand, monkeypatch, capsys):
    try:
        from tests.fault_fakes import Settings
    except ImportError:  # pragma: no cover
        from fault_fakes import Settings
    patch_live(monkeypatch, ScriptedProvider())
    monkeypatch.setattr(Settings, "keys", frozenset({"gemini"}))
    code = evals_cli.main(["run", "--scenarios", "mp-launch-3p", "--out", str(tmp_path / "e"), "--docs",
                           str(brand[0]), "--rag-index", str(brand[1]), "--judge-provider", "anthropic"])
    err = capsys.readouterr().err
    assert code == 2 and "provider anthropic is not configured: ANTHROPIC_API_KEY is missing" in err
    assert "fake-key" not in err


def test_evals_run_with_a_missing_docs_folder_stops_before_any_llm_call(tmp_path, brand, monkeypatch, capsys):
    provider = ScriptedProvider()
    patch_live(monkeypatch, provider)
    folder = tmp_path / "scen"
    folder.mkdir()
    (folder / "t-launch.json").write_text(scenario().model_dump_json(), encoding="utf-8")
    code = evals_cli.main(["run", "--modes", "single", "--repeats", "1", "--no-judge", "--sleep", "0",
                           "--scenario-dir", str(folder), "--docs", str(tmp_path / "no-docs"),
                           "--rag-index", str(brand[1]), "--out", str(tmp_path / "e")])
    assert code == 2 and sum(provider.calls.values()) == 0


def test_missing_docs_folder_in_metrics_is_recorded_as_error_not_ok(tmp_path, brand, monkeypatch):
    """Defence in depth behind the startup check: the suite survives and nothing counts as ok."""
    patch_live(monkeypatch, ScriptedProvider())
    ex = LiveExecutor(judge_enabled=False, docs_dir=tmp_path / "no-docs", rag_index=brand[1], echo=lambda s: None)
    clock = FakeClock()
    result = run_suite([scenario()], ["single"], 1, tmp_path / "e", ex, sleep_s=0, sleep=clock.sleep,
                       clock=clock, echo=lambda s: None)
    [rec] = load_results(tmp_path / "e" / RESULTS)
    assert result.errors == 1 and rec.status == "error" and "Folder not found" in rec.error


# ---------- state.json -------------------------------------------------------------------
def corrupt_state(run_dir: Path) -> Path:
    make_run(run_dir)
    (run_dir / "state.json").write_text('{"config": {"request": "x"', encoding="utf-8")   # cut mid-write
    return run_dir


def test_corrupt_state_json_is_recorded_as_error_and_the_suite_continues(tmp_path):
    def execute(s, mode, repeat, run_dir):
        if s.id == "t-broken":
            corrupt_state(run_dir)
        else:
            make_run(run_dir)
        return build_record(s, mode, repeat, run_dir, started=record().started_at, start=START, latency=1.0,
                            usage={}, docs_dir=Path("data/brand_docs"), judge_fn=None)

    scenarios = [scenario(id="t-broken"), scenario(id="t-good")]
    result = run_suite(scenarios, ["single"], 1, tmp_path, execute, sleep_s=0, echo=lambda s: None)
    recs = {r.scenario: r for r in load_results(tmp_path / RESULTS)}
    assert result.status == "complete" and result.errors == 1
    assert recs["t-broken"].status == "error" and "corrupt state.json" in recs["t-broken"].error
    assert recs["t-broken"].metrics.all_checks is False
    assert recs["t-good"].status == "ok"


def test_studio_cli_refuses_a_folder_with_a_corrupt_state_json(tmp_path, brand, monkeypatch, capsys):
    provider = ScriptedProvider()
    patch_live(monkeypatch, provider)
    out = tmp_path / "out"
    out.mkdir()
    (out / "state.json").write_text("{not json", encoding="utf-8")
    code = studio_cli.main(["run", "--output-dir", str(out), "--rag-index", str(brand[1]), REQUEST])
    assert code == 2 and "already has a run" in capsys.readouterr().err and sum(provider.calls.values()) == 0


class FakeJudgeLLM:
    def generate_structured(self, *a, **k):
        raise AssertionError("a corrupt state.json must not reach the judge")


class OkJudgeLLM:
    def generate_structured(self, *a, **k):
        raise AssertionError("replaced below")


def test_rejudge_survives_a_corrupt_state_json(tmp_path):
    run_dir = corrupt_state(tmp_path / "s1" / "single" / "r1")
    good_dir = make_run(tmp_path / "s2" / "single" / "r1")
    append_record(tmp_path / RESULTS, record("s1").model_copy(update={"run_dir": str(run_dir), "judge": None}))
    append_record(tmp_path / RESULTS, record("s2").model_copy(update={"run_dir": str(good_dir), "judge": None}))
    live = LiveJudge.__new__(LiveJudge)
    live.client, live.label, live.echo = FakeJudgeLLM(), "fake/judge", (lambda s: None)

    def judge_fn(rec):   # the real LiveJudge for the corrupt run; a scripted verdict for the good one
        return live(rec) if rec.scenario == "s1" else JudgeResult(score=8.0, calls=1, provider="fake/judge")

    result = rejudge_suite(tmp_path, judge_fn, sleep_s=0, echo=lambda s: None)
    assert result.status == "complete" and result.judged == 2 and result.still_failed == 1 and result.bad_state == 1
    judges = {r.scenario: r.judge for r in load_results(tmp_path / RESULTS)}
    assert judges["s1"].status == "failed" and judges["s1"].error == "corrupt state.json"
    assert judges["s2"].score == 8.0


def test_report_notes_runs_whose_state_json_is_corrupt(tmp_path):
    bad = JudgeResult(status="failed", error="corrupt state.json", provider="fake/judge")
    recs = [record("s1", "single", judge=7.0), record("s1", "loop", judge_result=bad, rounds=1)]
    (tmp_path / RESULTS).write_text("".join(r.model_dump_json() + "\n" for r in recs), encoding="utf-8")
    text = write_report(tmp_path, tmp_path / "B.md", echo=lambda s: None)
    assert "1 run(s) cannot be judged: their state.json is missing or corrupt (s1 loop r1)" in text
    assert "s1 r1: state.json unreadable (missing state.json)" in text   # the within-run table says so too


# ---------- results.jsonl ----------------------------------------------------------------
def write_results(path: Path, broken_at: int) -> None:
    recs = [record("s1", "single"), record("s1", "loop"), record("s2", "single"), record("s2", "loop")]
    lines = [r.model_dump_json() for r in recs]
    lines[broken_at] = lines[broken_at][: len(lines[broken_at]) // 2]       # cut by a crash
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_report_skips_one_broken_results_line_and_says_so(tmp_path):
    write_results(tmp_path / RESULTS, broken_at=1)
    warned: list[str] = []
    text = write_report(tmp_path, tmp_path / "B.md", echo=warned.append)
    assert warned == [w for w in warned if "line 2 skipped" in w] and len(warned) == 1
    assert "3 runs" in text and (tmp_path / "benchmark.csv").read_text("utf-8").count("\n") == 4  # header + 3


def test_resume_redoes_only_the_run_on_the_broken_line(tmp_path):
    write_results(tmp_path / RESULTS, broken_at=2)
    done: list[tuple[str, str]] = []

    def execute(s, mode, repeat, run_dir):
        done.append((s.id, mode))
        return record(s.id, mode, repeat)

    scenarios = [scenario(id="s1"), scenario(id="s2")]
    run_suite(scenarios, ["single", "loop"], 1, tmp_path, execute, sleep_s=0, echo=lambda s: None)
    assert done == [("s2", "single")]


def test_rejudge_keeps_a_broken_line_as_it_was(tmp_path):
    write_results(tmp_path / RESULTS, broken_at=0)
    broken = (tmp_path / RESULTS).read_text("utf-8").splitlines()[0]
    result = rejudge_suite(tmp_path, lambda r: JudgeResult(score=8.0, calls=1, provider="fake"), sleep_s=0,
                           echo=lambda s: None)
    assert result.status == "complete" and result.judged == 3
    assert (tmp_path / RESULTS).read_text("utf-8").splitlines()[0] == broken


def test_report_with_only_broken_lines_fails_clearly(tmp_path):
    (tmp_path / RESULTS).write_text("{oops\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no results"):
        write_report(tmp_path, tmp_path / "B.md", echo=lambda s: None)


# ---------- schedule.csv -----------------------------------------------------------------
def test_missing_schedule_csv_fails_budget_and_schedule_checks(tmp_path):
    run_dir = make_run(tmp_path / "r")
    (run_dir / "schedule.csv").unlink()
    m = compute_metrics(run_dir, scenario(), start_date=START, docs_dir=Path("data/brand_docs"))
    assert m.budget_ok is False and m.schedule_ok is False and m.all_checks is False
    assert "budget_ok run: schedule.csv is missing" in m.failures


# ---------- image provider ---------------------------------------------------------------
class BrokenImages:
    name = "flux"

    def generate(self, prompt, width, height):
        raise ImageProviderError("image service down (HTTP 500)")


def test_image_provider_error_falls_back_to_placeholder_and_is_reported(tmp_path, brand):
    state, _ = run(tmp_path, brand, ScriptedProvider(), images=BrokenImages())
    assert state.done and state.errors == []
    for platform, path in state.banners.items():
        _, w, h = PLATFORM_SPECS[platform]
        assert Image.open(path).size == (w, h)
        assert any(w.startswith(f"{platform.value} banner uses a placeholder (fallback: image service down")
                   for w in state.warnings)
