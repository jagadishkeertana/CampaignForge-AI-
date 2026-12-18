"""Fixes made after the Pillar 6 benchmark (docs/PILLAR6_TRACEABILITY.md, Known gaps).

Error taxonomy (permanent vs transient provider errors), the studio exit code for an
incomplete kit, typed load_state, and the real attempt count in "gave up" reasons.
Offline: SDK error objects are built by hand, LLMs are fakes.
"""
from __future__ import annotations

import anthropic
import httpx
import pytest
from google.genai import errors as genai_errors

from campaignforge.evals import metrics as M
from campaignforge.llm.anthropic_provider import translate as claude_translate
from campaignforge.llm.base import (LLMAuthError, LLMError, LLMPermanentError, LLMTransientError,
                                    error_for_status)
from campaignforge.llm.gemini_provider import _translate as gemini_translate
from campaignforge.orchestrator import CampaignError
from campaignforge.studio import cli as studio_cli
from campaignforge.studio import graph as graph_mod
from campaignforge.studio.graph import incomplete_stages

try:
    from tests.eval_fakes import make_run
    from tests.fault_fakes import REQUEST, ScriptedProvider, build_brand, patch_live
except ImportError:  # pragma: no cover
    from eval_fakes import make_run
    from fault_fakes import REQUEST, ScriptedProvider, build_brand, patch_live

REQ = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    return build_brand(tmp_path_factory.mktemp("brand"))


# ---------- error taxonomy -----------------------------------------------------------------
def gemini_error(code: int, message: str):
    return genai_errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


def claude_error(code: int, message: str):
    response = httpx.Response(code, request=REQ, json={"error": {"message": message}})
    return anthropic.APIStatusError(message, response=response, body={"error": {"message": message}})


@pytest.mark.parametrize("code, message, kind", [
    (400, "API key not valid. Please pass a valid API key.", LLMAuthError),   # Gemini's invalid-key reply
    (401, "Request had invalid authentication credentials.", LLMAuthError),
    (403, "The caller does not have permission", LLMAuthError),
    (404, "models/gemini-9 is not found", LLMPermanentError),
    (400, "Request contains an invalid argument.", LLMPermanentError),
    (429, "Resource has been exhausted", LLMTransientError),
    (503, "The model is overloaded", LLMTransientError),
])
def test_gemini_statuses_map_to_permanent_auth_or_transient(code, message, kind):
    out = gemini_translate(gemini_error(code, message))
    assert type(out) is kind and str(code) in str(out)


@pytest.mark.parametrize("code, message, kind", [
    (401, "invalid x-api-key", LLMAuthError),
    (403, "Your API key does not have permission to use the specified resource.", LLMAuthError),
    (400, "Your credit balance is too low to access the Anthropic API.", LLMPermanentError),
    (404, "model: claude-nope", LLMPermanentError),
    (529, "Overloaded", LLMTransientError),
])
def test_claude_statuses_map_to_permanent_auth_or_transient(code, message, kind):
    assert type(claude_translate(claude_error(code, message))) is kind


def test_permanent_errors_are_llm_errors_but_never_transient():
    assert issubclass(LLMAuthError, LLMPermanentError) and issubclass(LLMPermanentError, LLMError)
    assert not issubclass(LLMPermanentError, LLMTransientError)
    assert type(error_for_status(409, "conflict")) is LLMError       # other statuses stay plain LLMError


def test_a_permanent_cause_is_never_retried_even_inside_a_wrapper():
    try:
        try:
            raise LLMAuthError("Gemini API error 401: API key not valid")
        except LLMAuthError as inner:
            raise RuntimeError("writer failed") from inner
    except RuntimeError as exc:
        assert graph_mod.retryable(exc) is False
        assert "the provider rejected the request" in graph_mod._failure_message(graph_mod.NodeName.DIRECTOR, 0, exc)


# ---------- studio exit code ---------------------------------------------------------------
def test_studio_cli_exits_1_naming_the_budget_and_schedule_stages(tmp_path, brand, monkeypatch, capsys):
    """outputs from `--budget inf` before the fix: the budget step failed but the CLI exited 0."""
    docs, index = brand
    calls = []

    def broken_schedule(*a, **k):
        calls.append(1)
        raise CampaignError("budget step failed: invalid arguments")

    monkeypatch.setattr(graph_mod, "stage_schedule", broken_schedule)
    patch_live(monkeypatch, ScriptedProvider())
    code = studio_cli.main(["run", "--no-research", "--no-memory", "--docs", str(docs), "--rag-index", str(index),
                            "--output-dir", str(tmp_path / "out"), "--start-date", "2030-01-02", REQUEST])
    err = capsys.readouterr().err
    assert code == 1 and len(calls) == 1                         # CampaignError is not retried
    assert "ERROR: campaign kit incomplete: budget (strategist_qa), schedule (strategist_qa) failed" in err


def test_a_complete_kit_has_no_incomplete_stages(tmp_path):
    state = M.load_state(make_run(tmp_path / "run"))
    state = state.model_copy(update={"budget": {"total": 1}, "copy_deck": tmp_path / "d.md", "kit_zip": tmp_path / "k.zip"})
    assert incomplete_stages(state) == []
    assert incomplete_stages(state.model_copy(update={"copy_round": -1, "done": False})) == ["copy (copywriter)",
                                                                                             "assemble"]
    assert incomplete_stages(state.model_copy(update={"blueprint": None})) == ["plan (director: no blueprint)"]


# ---------- typed load_state ---------------------------------------------------------------
def test_load_state_returns_a_typed_error_instead_of_raising(tmp_path):
    missing = M.load_state(tmp_path / "nothing")
    assert isinstance(missing, M.StateError) and missing.reason == "missing state.json"

    run = make_run(tmp_path / "run")
    (run / "state.json").write_text('{"config": {"request": "x"', encoding="utf-8")
    cut = M.load_state(run)
    assert cut.reason == "corrupt state.json" and "not JSON" in cut.detail

    (run / "state.json").write_text('{"config": 5}', encoding="utf-8")
    wrong = M.load_state(run)
    assert wrong.reason == "corrupt state.json" and "does not match CampaignState" in wrong.detail

    (run / "state.json").write_bytes(b"\xff\xfe\x00bad")
    assert M.load_state(run).reason == "corrupt state.json"


def test_compute_metrics_fails_a_run_with_a_corrupt_state_json(tmp_path):
    try:
        from tests.eval_fakes import START, scenario
    except ImportError:  # pragma: no cover
        from eval_fakes import START, scenario
    run = make_run(tmp_path / "run")
    (run / "state.json").write_text("{oops", encoding="utf-8")
    m = M.compute_metrics(run, scenario(), start_date=START)
    assert m.error_ok is False and any("corrupt state.json" in f for f in m.failures)


# ---------- real attempt count -------------------------------------------------------------
def test_gave_up_reason_reports_the_real_number_of_attempts(tmp_path):
    state = M.load_state(make_run(tmp_path / "run", done=False))
    once = state.model_copy(update={
        "attempts": {"director:0": 3},
        "errors": ["director failed (attempt 1, not retried: a deterministic error): LLMValidationError: bad"]})
    assert any(r.startswith("director gave up after 1 attempt (") for r in M.degradation(once, False))
    thrice = state.model_copy(update={
        "attempts": {"copywriter:0": 3},
        "errors": [f"copywriter failed (attempt {i}): LLMTransientError: 503" for i in (1, 2, 3)]})
    assert any(r.startswith("copywriter gave up after 3 attempts (") for r in M.degradation(thrice, False))
