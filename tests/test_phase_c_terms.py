"""Phase C fix 11: the budget and duration are never invented.

Live evidence: outputs\\api\\20261221-210734-8ff9a5a7d755 ("Launch Zentrova Flow on TikTok and
LinkedIn.") got $10,000 over 30 days from the model, while earlier requests without an amount got
$5,000. Code now decides both (campaign_terms). Offline: fake LLMs; the live folder is only read.
"""
from __future__ import annotations

import csv
import json
from datetime import timezone
from pathlib import Path

import pytest

from campaignforge import campaign_agent, orchestrator
from campaignforge.blueprint_generator import SYSTEM_PROMPT
from campaignforge.campaign_agent import run_campaign_agent
from campaignforge.campaign_terms import (BUDGET_DEFAULT_NOTE, DAYS_DEFAULT_NOTE, DEFAULT_BUDGET_USD, DEFAULT_DAYS,
                                          decide_terms, settle, stated_budget, stated_days)
from campaignforge.llm.client import StructuredResult
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import CampaignError, run_campaign, stage_blueprint
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.tools.publisher import PublishQueue

try:
    from tests import test_studio_graph as g
    from tests.rag_fakes import HALLUCINATED, FakeEmbedder, FakeGemini
    from tests.test_campaign_agent import Agent, budget_call, model_turn
    from tests.test_orchestrator import NOW, START, fake_search
    from tests.test_pillar7_requirements import brand, deps_factory, start, to_requests, wait  # noqa: F401
except ImportError:  # pragma: no cover
    import test_studio_graph as g
    from rag_fakes import HALLUCINATED, FakeEmbedder, FakeGemini
    from test_campaign_agent import Agent, budget_call, model_turn
    from test_orchestrator import NOW, START, fake_search
    from test_pillar7_requirements import brand, deps_factory, start, to_requests, wait  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "outputs" / "api" / "20261221-210734-8ff9a5a7d755"
LIVE_REQUEST = "Launch Zentrova Flow on TikTok and LinkedIn."
PLACEHOLDER = "Blank = amount in your request, else $5,000"


def invented(**update) -> CampaignBlueprint:
    """A blueprint whose budget and length the model made up, as in the live run."""
    data = {**HALLUCINATED, "total_budget_usd": 10000.0, "duration_days": 30,
            "assumptions": ["Budget assumed to be $10,000.", "Duration assumed to be 30 days.",
                            "The audience is operations leaders."], **update}
    return CampaignBlueprint.model_validate(data)


def stage(request, *, budget_usd=None, duration_days=None, context=(), monkeypatch, blueprint=None):
    monkeypatch.setattr(orchestrator, "generate_blueprint",
                        lambda client, request, **kw: StructuredResult(blueprint or invented(), []))
    warnings: list[str] = []
    bp = stage_blueprint(None, request, budget_usd=budget_usd, duration_days=duration_days,
                         context=context, warnings=warnings)
    return bp, warnings


# ---------- the four cases asked for ----------------------------------------------------------
def test_no_amount_anywhere_uses_the_defaults_and_says_so(monkeypatch):
    bp, warnings = stage(LIVE_REQUEST, monkeypatch=monkeypatch)
    assert (bp.total_budget_usd, bp.duration_days) == (5000.0, 14) == (DEFAULT_BUDGET_USD, DEFAULT_DAYS)
    assert BUDGET_DEFAULT_NOTE == "Budget not given; used the default $5,000"
    assert bp.assumptions == [BUDGET_DEFAULT_NOTE, DAYS_DEFAULT_NOTE, "The audience is operations leaders."]
    assert warnings == [BUDGET_DEFAULT_NOTE, DAYS_DEFAULT_NOTE]        # no trace of the invented $10,000


def test_amount_only_in_the_request_is_enforced_on_the_blueprint(monkeypatch):
    request = "Launch Zentrova Flow on LinkedIn for 3 weeks with a $4,000 budget"
    bp, warnings = stage(request, monkeypatch=monkeypatch)
    assert (bp.total_budget_usd, bp.duration_days) == (4000.0, 21)
    assert any("$10,000 was replaced by $4,000" in w for w in warnings)
    assert any("30 days was replaced by 21 days" in w for w in warnings)
    right = invented(total_budget_usd=4000.0, duration_days=21, assumptions=[])
    bp, warnings = stage(request, monkeypatch=monkeypatch, blueprint=right)
    assert (bp.total_budget_usd, bp.duration_days, bp.assumptions, warnings) == (4000.0, 21, [], [])


def test_amount_only_in_the_form(monkeypatch):
    bp, warnings = stage(LIVE_REQUEST, budget_usd=1250.5, duration_days=10, monkeypatch=monkeypatch)
    assert (bp.total_budget_usd, bp.duration_days, warnings) == (1250.5, 10, [])
    assert bp.assumptions == ["The audience is operations leaders."]


def test_form_and_request_disagree_the_form_wins_with_a_warning(monkeypatch):
    request = "Launch Zentrova Flow on LinkedIn for 2 weeks with a $6,000 budget"
    bp, warnings = stage(request, budget_usd=4000, duration_days=7, monkeypatch=monkeypatch)
    assert (bp.total_budget_usd, bp.duration_days) == (4000.0, 7)
    assert warnings == ["The budget you entered ($4,000) was used; your request says $6,000. The entered budget wins.",
                        "--days 7 was used; your request says 14 days. The option wins."]
    assert stage(request, budget_usd=6000, duration_days=14, monkeypatch=monkeypatch)[1] == []      # they agree


# ---------- reading the request ------------------------------------------------------------------
@pytest.mark.parametrize("text, values", [
    ("Put most of the $5,000 budget into LinkedIn", (5000,)), ("most of our $5k spend on LinkedIn", (5000,)),
    ("Put most of our 5000 dollar budget into YouTube", (5000,)), ("Budget 5000, two weeks", (5000,)),
    ("5k on LinkedIn", (5000,)), ("USD 3000 over 10 days", (3000,)), ("a ten thousand dollar budget", (10000,)),
    ("a budget of 2,345.67 dollars", (2345.67,)), ("$1.5 million budget", (1_500_000,)),
    ("$3,000 on LinkedIn and $2,000 on YouTube", (3000, 2000)),
    ("Spend $3,000 on LinkedIn and $2,000 on YouTube", (3000, 2000)), ("Spend 4000 on LinkedIn", (4000,)),
    ("$5,000 budget, $3,000 of it on LinkedIn", (5000,)),                # the budget, not its part
    # numbers that are not the campaign's budget
    ("Launch on LinkedIn, Instagram and YouTube", ()), ("trusted by 10,000 customers with 3x ROI", ()),
    ("The Team plan costs 49 US dollars per user per month", ()), ("Promote the $49 plan", ()),
    ("saves teams $1m in costs", ()), ("reach 10k followers", ()), ("a 2-week budget split 50% LinkedIn", ()),
    ("Budget 50% LinkedIn, 50% YouTube", ()), ("Announce a 50 percent holiday discount", ()),
])
def test_stated_budget(text, values):
    assert stated_budget(text).values == values and stated_budget(text).unclear is None


@pytest.mark.parametrize("text", ["€5,000 for LinkedIn", "₹50,000 budget", "A$5,000 budget",
                                  "$100 per day budget", "a few thousand dollars"])
def test_an_unclear_amount_is_neither_defaulted_nor_silent(text, monkeypatch):
    assert stated_budget(text).values == () and stated_budget(text).unclear
    bp, warnings = stage(text + " over 2 weeks", monkeypatch=monkeypatch)
    assert bp.total_budget_usd == 10000.0 and BUDGET_DEFAULT_NOTE not in warnings
    assert any(w.startswith("Budget: the request gives") and "check it" in w for w in warnings)


@pytest.mark.parametrize("text, days", [
    ("a 2-week campaign", (14,)), ("Run for a month", (30,)), ("one-day push", (1,)), ("over 10 days", (10,)),
    ("a fortnight on LinkedIn", (14,)), ("two weeks", (14,)), ("a week-long campaign", (7,)),
    ("Say Zentrova Flow saves teams 10 hours a week", ()), ("Offer a 14-day trial", ()),
    ("slow month-end approvals", ()), ("trusted for the last 3 months", ()), (LIVE_REQUEST, ()),
])
def test_stated_days(text, days):
    assert stated_days(text) == days


def test_several_amounts_keep_a_blueprint_that_matches_them(monkeypatch):
    request = "Spend $3,000 on LinkedIn and $2,000 on YouTube over 2 weeks"
    fits = invented(total_budget_usd=5000.0, duration_days=14)
    assert stage(request, monkeypatch=monkeypatch, blueprint=fits)[0].total_budget_usd == 5000.0     # their total
    bp, warnings = stage("$3,000 or $4,000 on LinkedIn over 2 weeks", monkeypatch=monkeypatch)
    assert bp.total_budget_usd == 4000.0 and any("$10,000 was replaced" in w for w in warnings)


def test_limits(monkeypatch):
    bp, warnings = stage("$500 over 6 months", monkeypatch=monkeypatch)
    assert bp.duration_days == 90 and any("the longest campaign is 90 days" in w for w in warnings)
    with pytest.raises(CampaignError, match="at most 10,000,000"):
        stage("a $50 million budget", monkeypatch=monkeypatch)
    bad = invented().model_copy(update={"duration_days": 120})      # an unusable length is replaced
    assert stage(LIVE_REQUEST, monkeypatch=monkeypatch, blueprint=bad)[0].duration_days == 14


def test_a_session_follow_up_keeps_the_earlier_budget(monkeypatch):
    earlier = ["User: Launch on LinkedIn with $9,000 for 3 weeks", "User: Actually make it $8,000"]
    bp, warnings = stage("Now add Instagram", context=earlier, monkeypatch=monkeypatch)
    assert (bp.total_budget_usd, bp.duration_days) == (8000.0, 21) and BUDGET_DEFAULT_NOTE not in warnings


def test_a_model_cannot_forge_the_default_note():
    bp, _ = settle(invented(assumptions=[BUDGET_DEFAULT_NOTE]), decide_terms("x", budget_usd=700, duration_days=3))
    assert bp.assumptions == []
    assert "choose a sensible value" not in SYSTEM_PROMPT


# ---------- every path ---------------------------------------------------------------------------
class InventingGemini(g.CountingWriter):
    def __init__(self, **kw):
        super().__init__(blueprint=invented().model_dump(mode="json", exclude={"creative_briefs"})
                         | {"creative_briefs": HALLUCINATED["creative_briefs"]}, **kw)


def test_studio_records_the_default_in_assumptions_warnings_deck_and_schedule(tmp_path, brand):  # noqa: F811
    state, out, *_ = g.studio(tmp_path, brand, writer=InventingGemini())      # g.REQUEST: 2 weeks, no amount
    assert (state.blueprint.total_budget_usd, state.blueprint.duration_days) == (5000.0, 14)
    # after grounding: the code's note is kept, the model's free text is not printed
    assert state.blueprint.assumptions[0] == BUDGET_DEFAULT_NOTE and DAYS_DEFAULT_NOTE not in state.blueprint.assumptions
    assert not any("operations leaders" in a for a in state.blueprint.assumptions)
    assert state.warnings.count(BUDGET_DEFAULT_NOTE) == 1
    deck = (out / "copy_deck.md").read_text("utf-8")
    assert f"- {BUDGET_DEFAULT_NOTE}" in deck.split("## Assumptions")[1] and "$10,000" not in deck
    rows = list(csv.DictReader((out / "schedule.csv").open(encoding="utf-8")))
    assert round(sum(float(r["spend_usd"]) for r in rows), 2) == 5000.0 and max(int(r["day"]) for r in rows) == 14


@pytest.mark.parametrize("mode", ["pipeline", "agent"])
def test_week1_paths(tmp_path, monkeypatch, mode):
    module = orchestrator if mode == "pipeline" else campaign_agent
    monkeypatch.setattr(module, "generate_blueprint", lambda client, request: StructuredResult(invented(), []))
    queue = PublishQueue(tmp_path / "q.db", tmp_path / "banners", now=lambda: NOW)
    provider = FakeGemini() if mode == "pipeline" else Agent(model_turn(budget_call()), model_turn(text="ok"))
    run = run_campaign if mode == "pipeline" else run_campaign_agent
    result = run(ToolLLMClient(provider, sleep=lambda s: None), LIVE_REQUEST, output_dir=tmp_path, queue=queue,
                 now=lambda: NOW, tz=timezone.utc, start_date=START, searcher=fake_search, do_research=False)
    assert (result.blueprint.total_budget_usd, result.blueprint.duration_days) == (5000.0, 14)
    assert BUDGET_DEFAULT_NOTE in result.blueprint.assumptions and BUDGET_DEFAULT_NOTE in result.warnings


@pytest.mark.skipif(not LIVE.is_dir(), reason="the live run folder is not present")
def test_replay_of_the_live_run(monkeypatch):
    saved = json.loads((LIVE / "state.json").read_text(encoding="utf-8"))
    assert saved["config"]["request"] == LIVE_REQUEST and saved["config"]["budget_usd"] is None
    old = CampaignBlueprint.model_validate(saved["blueprint"])
    assert (old.total_budget_usd, old.duration_days) == (10000.0, 30)
    bp, _ = stage(LIVE_REQUEST, monkeypatch=monkeypatch, blueprint=old)
    assert (bp.total_budget_usd, bp.duration_days) == (5000.0, 14)


# ---------- the user interfaces ----------------------------------------------------------------------
def test_api_reports_the_assumptions_and_streamlit_shows_them(tmp_path, brand, monkeypatch):  # noqa: F811
    import requests
    import streamlit as st
    from fastapi.testclient import TestClient
    from streamlit.testing.v1 import AppTest

    from campaignforge.api.app import create_app
    client = TestClient(create_app(outputs_root=tmp_path / "api", rag_index=brand[1], docs_dir=brand[0],
                                   build_deps=deps_factory(brand)))
    host = "http://localhost:8000"
    seen = {}
    monkeypatch.delenv("CAMPAIGNFORGE_API_URL", raising=False)
    monkeypatch.setattr(requests, "get", lambda url, timeout=None: to_requests(client.get(url.replace(host, ""))))
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: (
        seen.update(json), to_requests(client.post(url.replace(host, ""), json=json)))[1])
    st.cache_data.clear()
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=60).run()
    assert at.text_input[0].placeholder == PLACEHOLDER
    at.checkbox[0].set_value(False)
    at.button[0].click().run()
    for _ in range(60):
        if any("· done" in s.value for s in at.subheader):
            break
        at.run()
    assert not at.exception and "budget" not in seen
    assert any(c.value == "Assumption: Budget not given; used the default \\$5,000" for c in at.caption)
    view = client.get(f"/campaigns/{at.session_state['job_id']}").json()
    assert BUDGET_DEFAULT_NOTE in view["assumptions"] and BUDGET_DEFAULT_NOTE in view["warnings"]


def test_proof_desk_says_what_a_blank_budget_means_and_lists_assumptions_under_the_budget():
    create = (ROOT / "ui" / "web" / "js" / "views" / "create.js").read_text("utf-8")
    details = (ROOT / "ui" / "web" / "js" / "views" / "details.js").read_text("utf-8")
    assert f"placeholder: '{PLACEHOLDER}'" in create and "let the planner choose" not in create
    assert f"budget: 'In US dollars. {PLACEHOLDER}.'" in create      # in full: the box cuts the placeholder off
    budget = details.split("'Budget by platform'", 1)[1].split("day by day`")[0]
    assert "c.assumptions" in budget
