"""Pillar 6 Phase B: break points.

* The live break-point scenarios in campaignforge/evals/scenarios_break/ are DATA ONLY here: this
  file checks they load with the existing loader and say what they claim to test. Run them live
  (not part of pytest):
      python -m campaignforge.evals run --scenario-dir campaignforge\\evals\\scenarios_break
             --modes single,loop --repeats 1 --out outputs\\break1 --sleep 4
* Preflight-only break points (budget 0/negative/NaN, days 0/91) need no LLM, so they are tested
  here through check_options and the studio CLI (exit 2, no provider call).
"""
from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from campaignforge.evals import cli as evals_cli
from campaignforge.evals.schema import SCENARIO_DIR, GoldenScenario, load_scenario, load_scenarios
from campaignforge.studio import cli as studio_cli
from campaignforge.studio.preflight import MAX_BUDGET_USD, PreflightError, check_options, check_request, parse_budget
from campaignforge.studio.state import RunConfig

try:
    from tests.fault_fakes import REQUEST, ScriptedProvider, build_brand, patch_live
except ImportError:  # pragma: no cover
    from fault_fakes import REQUEST, ScriptedProvider, build_brand, patch_live

BREAK_DIR = Path(__file__).resolve().parent.parent / "campaignforge" / "evals" / "scenarios_break"
EXPECTED_IDS = {"brk-budget-1usd", "brk-budget-10m", "brk-days-1", "brk-days-90", "brk-request-2000",
                "brk-hindi", "brk-unsupported-only", "brk-blank-padding", "brk-budget-3dp", "brk-days-conflict"}


@pytest.fixture(scope="module")
def scenarios():
    return {s.id: s for s in load_scenarios(BREAK_DIR)}


# ---------- the live break-point files (data only) ----------------------------------------
def test_every_break_file_loads_with_the_existing_loader():
    files = sorted(BREAK_DIR.glob("*.json"))
    assert len(files) == len(EXPECTED_IDS)
    for path in files:
        s = load_scenario(path)
        assert s.category == "input_edge" and s.note, path.name


def test_break_ids_are_the_planned_ten_and_never_golden_ids(scenarios):
    assert set(scenarios) == EXPECTED_IDS
    assert not set(scenarios) & {s.id for s in load_scenarios(SCENARIO_DIR)}
    assert SCENARIO_DIR != BREAK_DIR and len(load_scenarios(SCENARIO_DIR)) == 30   # the golden suite is unchanged


def test_break_values_are_what_their_names_say(scenarios):
    s = scenarios
    assert s["brk-budget-1usd"].budget_usd == 1 and s["brk-budget-10m"].budget_usd == 10_000_000
    assert s["brk-days-1"].days == 1 and s["brk-days-90"].days == 90
    assert len(s["brk-request-2000"].request) == 2000
    assert any("ऀ" <= ch <= "ॿ" for ch in s["brk-hindi"].request)           # Devanagari
    assert s["brk-blank-padding"].request == "campaign"                                 # stripped by the schema
    assert s["brk-blank-padding"].budget_usd is None and s["brk-blank-padding"].days is None
    assert round(s["brk-budget-3dp"].budget_usd * 1000) % 10 != 0                       # a third decimal
    assert check_request(s["brk-days-conflict"].request).duration_in_request and s["brk-days-conflict"].days == 30


PREFLIGHT_ERRORS = {"brk-unsupported-only": "not supported", "brk-blank-padding": "too short"}  # v3: + blank


def test_only_the_unsupported_and_near_empty_cases_expect_a_preflight_error(scenarios):
    for sid, s in scenarios.items():
        check_options(s.budget_usd, s.days)                                             # every option is valid
        if sid in PREFLIGHT_ERRORS:
            assert s.expect_error == PREFLIGHT_ERRORS[sid] and s.expected_platforms == []
            with pytest.raises(PreflightError, match=s.expect_error):
                check_request(s.request)
        else:
            assert s.expect_error is None and s.expected_platforms
            check_request(s.request)


def test_evals_cli_lists_the_break_folder(capsys):
    assert evals_cli.main(["list", "--scenario-dir", str(BREAK_DIR)]) == 0
    assert len(capsys.readouterr().out.splitlines()) == len(EXPECTED_IDS)


# ---------- preflight-only break points (no LLM) -----------------------------------------
@pytest.mark.parametrize("budget, days, message", [
    (0, None, "--budget must be more than 0"),
    (-50, None, "--budget must be more than 0"),
    (math.nan, None, "--budget must be a finite number"),
    (math.inf, None, "--budget must be a finite number"),
    (MAX_BUDGET_USD + 0.01, None, "--budget must be at most 10,000,000 US dollars"),
    (None, 0, "--days must be between 1 and 90"),
    (None, 91, "--days must be between 1 and 90"),
    (None, -3, "--days must be between 1 and 90"),
])
def test_check_options_rejects_out_of_range_values(budget, days, message):
    with pytest.raises(PreflightError, match=message):
        check_options(budget, days)


@pytest.mark.parametrize("flags, message", [
    (["--budget", "0"], "--budget must be more than 0"),
    (["--budget", "-100"], "--budget must be more than 0"),
    (["--budget", "nan"], "--budget must be a finite number of US dollars (got 'nan')"),
    (["--budget", "inf"], "--budget must be a finite number of US dollars (got 'inf')"),
    (["--budget=-inf"], "--budget must be a finite number"),
    (["--budget", "abc"], "--budget must be a number of US dollars, e.g. 4000 or 1250.50 (got 'abc')"),
    (["--budget", "1234.567"], "--budget has more than 2 decimal places (got '1234.567'); use whole cents, e.g. 1234.57"),
    (["--budget", "10000000.01"], "--budget must be at most 10,000,000 US dollars"),
    (["--budget", "1e309"], "--budget must be at most 10,000,000 US dollars"),
    (["--days", "0"], "--days must be between 1 and 90"),
    (["--days", "91"], "--days must be between 1 and 90"),
])
def test_studio_cli_exits_2_before_any_llm_call(tmp_path, monkeypatch, capsys, flags, message):
    provider = ScriptedProvider()
    patch_live(monkeypatch, provider)
    code = studio_cli.main(["run", "--output-dir", str(tmp_path / "out"), *flags, REQUEST])
    text = capsys.readouterr()
    assert code == 2 and message in text.err and "Traceback" not in text.out + text.err
    assert sum(provider.calls.values()) == 0 and not (tmp_path / "out").exists()


@pytest.mark.parametrize("request_text", ["   ", "Run it on TikTok and Facebook"])
def test_studio_cli_rejects_a_blank_or_unsupported_only_request_with_exit_2(tmp_path, monkeypatch, capsys,
                                                                            request_text):
    provider = ScriptedProvider()
    patch_live(monkeypatch, provider)
    code = studio_cli.main(["run", "--output-dir", str(tmp_path / "out"), request_text])
    assert code == 2 and capsys.readouterr().err.startswith("Error:") and sum(provider.calls.values()) == 0


def test_studio_cli_rejects_an_infinite_budget_before_any_llm_call(tmp_path_factory, tmp_path, monkeypatch, capsys):
    docs, index = build_brand(tmp_path_factory.mktemp("brand"))
    provider = ScriptedProvider()
    patch_live(monkeypatch, provider)
    code = studio_cli.main(["run", "--no-research", "--no-memory", "--docs", str(docs), "--rag-index", str(index),
                            "--output-dir", str(tmp_path / "out"), "--start-date", "2030-01-02",
                            "--budget", "inf", REQUEST])
    assert code == 2 and sum(provider.calls.values()) == 0
    assert "finite" in capsys.readouterr().err


@pytest.mark.parametrize("text, value", [
    ("4000", Decimal("4000")), ("1250.50", Decimal("1250.50")), ("$4,000", Decimal("4000")),
    ("12.500", Decimal("12.500")), (" 0.1 ", Decimal("0.1")), ("10000000", Decimal(MAX_BUDGET_USD)),
])
def test_parse_budget_accepts_whole_cents(text, value):
    assert parse_budget(text) == value


@pytest.mark.parametrize("budget", [math.inf, -math.inf, math.nan, 0, -1, MAX_BUDGET_USD + 1])
def test_run_config_refuses_what_preflight_refuses(tmp_path, budget):
    with pytest.raises(ValidationError):
        RunConfig(request=REQUEST, output_dir=tmp_path, budget_usd=budget)


@pytest.mark.parametrize("days", [0, 91, -1])
def test_run_config_caps_days_at_1_to_90(tmp_path, days):
    with pytest.raises(ValidationError):
        RunConfig(request=REQUEST, output_dir=tmp_path, duration_days=days)


def test_run_config_accepts_the_bounds(tmp_path):
    config = RunConfig(request=REQUEST, output_dir=tmp_path, budget_usd=MAX_BUDGET_USD, duration_days=90)
    assert config.budget_usd == MAX_BUDGET_USD and RunConfig(request=REQUEST, output_dir=tmp_path,
                                                             budget_usd=0.01, duration_days=1).duration_days == 1


@pytest.mark.parametrize("field, value", [("budget_usd", 0), ("budget_usd", -1), ("days", 0), ("days", 91)])
def test_scenario_schema_cannot_express_preflight_only_cases(field, value):
    """Why these break points are tests and not scenario files: the schema refuses them."""
    data = {"id": "x-preflight", "category": "input_edge", "request": REQUEST, "expected_platforms": ["linkedin"],
            field: value}
    with pytest.raises(ValidationError):
        GoldenScenario.model_validate(data)
