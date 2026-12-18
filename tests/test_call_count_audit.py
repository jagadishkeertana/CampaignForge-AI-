"""Fix 8 (v3): call-count audit. Normal composition (eval2 records):

  single, no rewrite needed      planner 1 + writer 1 + writer retry 0 + critic 1 = 3 (tb-tiny-3p loop r2)
  single, a line rejected        planner 1 + writer 1 + writer retry 1 + critic 1 = 4 (most runs)
  loop, one revision round       4 + rewrite 1 + rewrite retry 1 + critic 1     = 7
  loop, two revision rounds      7 + 3                                          = 10 (trap-salesforce loop r1)

The retry is optional (only when CopyChecker rejected a line), so 3 is a normal run. The
degraded detector reads fallback warnings; call_shortfall is a backstop that needs no warning:
a finished copywriter round without its writer call, or a QA round without its critic call.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from campaignforge.evals.metrics import DEGRADED_WARNINGS, call_shortfall, degradation
from campaignforge.studio.state import CampaignState, NodeEvent, RunConfig

AT = datetime(2030, 1, 1, tzinfo=timezone.utc)


def state(tmp_path, *, copy_rounds=1, qa_rounds=1, warnings=()):
    events = ([NodeEvent(node="director", status="done", at=AT)]
              + [NodeEvent(node="copywriter", status="done", at=AT)] * copy_rounds
              + [NodeEvent(node="strategist_qa", status="done", at=AT)] * qa_rounds)
    return CampaignState(config=RunConfig(request="Promote Zentrova Flow on LinkedIn", output_dir=tmp_path),
                         events=events, warnings=list(warnings), done=True)


@pytest.mark.parametrize("copy_rounds, qa_rounds, writer, critic", [
    (1, 1, 2, 1),      # tb-tiny-3p loop r2: no retry needed
    (1, 1, 3, 1),      # the usual single run
    (2, 2, 5, 2),      # one revision round
    (3, 3, 7, 3),      # two revision rounds
])
def test_the_eval2_compositions_are_not_short(tmp_path, copy_rounds, qa_rounds, writer, critic):
    assert call_shortfall(state(tmp_path, copy_rounds=copy_rounds, qa_rounds=qa_rounds),
                          writer, critic, writer + critic) is None


def test_a_skipped_writer_call_is_caught_without_any_warning(tmp_path):
    # eval2 mp-youtube-heavy loop r2 a1 had writer 1 (planner only), critic 1; here no warning at all
    s = state(tmp_path)
    assert degradation(s, research_requested=False) == []
    reason = call_shortfall(s, 1, 1, 2)
    assert reason.startswith("fewer LLM calls than the stages that ran need: writer 1/2")


def test_a_skipped_critic_round_is_caught(tmp_path):
    assert "critic 1/2" in call_shortfall(state(tmp_path, copy_rounds=2, qa_rounds=2), 5, 1, 6)


def test_untracked_runs_are_not_judged_by_call_count(tmp_path):
    assert call_shortfall(state(tmp_path), 0, 0, 0) is None
    assert call_shortfall(None, 0, 0, 5) is None


@pytest.mark.parametrize("warning, reason", [
    ("Vector search was unavailable; keyword search only was used.", "vector search unavailable"),
    ("Retrieval failed (IndexStoreError: broken). No facts used.", "brand retrieval failed"),
])
def test_retrieval_fallbacks_are_now_degraded(tmp_path, warning, reason):
    assert degradation(state(tmp_path, warnings=[warning]), research_requested=False)[0].startswith(reason)


def test_every_fallback_message_in_the_pipeline_has_a_needle():
    """Each 'unavailable'/'failed' fallback the studio path writes is matched by DEGRADED_WARNINGS."""
    from pathlib import Path
    import re
    root = Path(__file__).resolve().parents[1] / "campaignforge"
    messages = []
    for rel in ("rag/pipeline.py", "studio/graph.py", "orchestrator.py"):
        text = (root / rel).read_text("utf-8")
        messages += re.findall(r'f?"([^"\n]*(?:unavailable|Retrieval failed|after failed attempts|'
                               r'were not checked)[^"\n]*)"', text)
    needles = [n for n, _ in DEGRADED_WARNINGS]
    assert len(messages) >= 11, messages   # 6 pipeline + 4 graph + orchestrator: the scan still sees them
    for m in messages:
        assert any(n in m or m in n for n in needles), m


def test_build_record_adds_the_shortfall_reason(tmp_path):
    import json
    from campaignforge.evals.run import build_record
    try:
        from tests.test_eval_runner import START, _docs, make_run, scenario
    except ImportError:  # pragma: no cover
        from test_eval_runner import START, _docs, make_run, scenario
    folder = make_run(tmp_path / "run")
    path = folder / "state.json"
    data = json.loads(path.read_text("utf-8"))
    data["events"] = [e.model_dump(mode="json") for e in state(tmp_path).events]
    path.write_text(json.dumps(data), "utf-8")
    rec = build_record(scenario(), "single", 1, folder, started=AT, start=START, latency=1.0,
                       usage={"llm_calls": 2, "writer_calls": 1, "critic_calls": 1},
                       docs_dir=_docs(tmp_path), judge_fn=None)
    assert rec.status == "degraded" and "writer 1/2" in rec.degraded_reasons[-1]
