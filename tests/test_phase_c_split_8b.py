"""Phase C fix 8b: the budget split must follow the request's own words, however it phrases them.

Live evidence: outputs\\api\\20261221-180844-6e079ca64e9f. The request said "Put most of the
$5,000 budget into LinkedIn"; the blueprint gave LinkedIn 80 / Instagram 10 / YouTube 10, but
schedule.csv spent LinkedIn 36.5 / Instagram 53.5 / YouTube 10 ("proportional to leads per
dollar"). stated_split() allowed only "the|our" between "most of" and "budget", so "$5,000" broke
it. Offline: no LLM, the live run folder is only read.
"""
from __future__ import annotations

import copy
import csv
import json
from datetime import timezone
from pathlib import Path

import pytest

from campaignforge import campaign_agent, orchestrator
from campaignforge.blueprint_generator import SYSTEM_PROMPT
from campaignforge.campaign_agent import run_campaign_agent
from campaignforge.evals.metrics import spend_shares
from campaignforge.llm.client import StructuredResult
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import UNASKED_SPLIT_WARNING, split_decision, stage_schedule
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.studio.critic import check_budget
from campaignforge.studio.state import CampaignState
from campaignforge.tools.budget import build_budget_tool, detect_split, stated_split, verify_quote
from campaignforge.tools.publisher import PublishQueue
from campaignforge.tools.registry import ToolRegistry

try:
    from tests.test_campaign_agent import Agent, budget_call, model_turn
    from tests.test_orchestrator import BLUEPRINT, NOW, START, fake_search
except ImportError:  # pragma: no cover
    from test_campaign_agent import Agent, budget_call, model_turn
    from test_orchestrator import BLUEPRINT, NOW, START, fake_search

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "outputs" / "api" / "20261221-180844-6e079ca64e9f"
THREE = ["linkedin", "instagram", "youtube"]
LIVE_REQUEST = (
    "Launch a 2-week lead-generation campaign for Zentrova Flow targeting operations leaders at mid-sized "
    "companies. Focus on workflow automation and business efficiency. Put most of the $5,000 budget into "
    "LinkedIn, with the remaining budget distributed across Instagram and YouTube. Generate unique headlines "
    "and varied calls to action for each platform.")


def blueprint_with(linkedin=80.0, instagram=10.0, youtube=10.0, **extra) -> CampaignBlueprint:
    data = copy.deepcopy(BLUEPRINT)
    data["channel_split"] = {"linkedin_pct": linkedin, "instagram_pct": instagram, "youtube_pct": youtube}
    data.update(extra)
    return CampaignBlueprint.model_validate(data)


def schedule(tmp_path, blueprint, request):
    registry = ToolRegistry()
    registry.register(build_budget_tool(output_dir=tmp_path))
    budget, path, _ = stage_schedule(registry, blueprint, request)
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    return budget, path, spend_shares(rows)


# ---------- the live request -----------------------------------------------------------------
def test_the_live_request_gives_linkedin_80_10_10_from_the_blueprint(tmp_path):
    assert stated_split(LIVE_REQUEST, THREE).platform == "linkedin"
    budget, _, shares = schedule(tmp_path, blueprint_with(), LIVE_REQUEST)
    assert shares == pytest.approx({"linkedin": 80.0, "instagram": 10.0, "youtube": 10.0}, abs=0.01)
    assert budget["split_source"] == "blueprint" and budget["split_notes"] == []


@pytest.mark.skipif(not LIVE.is_dir(), reason="the live run folder is not present")
def test_the_saved_live_run_is_fixed_and_its_old_schedule_is_flagged(tmp_path):
    state = CampaignState.model_validate_json((LIVE / "state.json").read_text(encoding="utf-8"))
    assert state.config.request == LIVE_REQUEST and state.blueprint.split_quote == ""   # made before 8b
    assert any("not the largest share" in p for p in check_budget(state))           # the old schedule
    budget, path, shares = schedule(tmp_path, state.blueprint, state.config.request)
    assert shares == pytest.approx({"linkedin": 80.0, "instagram": 10.0, "youtube": 10.0}, abs=0.01)
    assert check_budget(state.model_copy(update={"schedule_csv": path, "budget": budget})) == []


# ---------- the phrasings ----------------------------------------------------------------------
@pytest.mark.parametrize("request_text, platform", [
    ("Put most of the $5,000 budget into LinkedIn, with the remaining budget across Instagram and YouTube", "linkedin"),
    ("Launch on LinkedIn, Instagram and YouTube with most of our $5k spend on LinkedIn", "linkedin"),
    ("Run it on LinkedIn, Instagram and YouTube and put the majority into LinkedIn", "linkedin"),
    ("LinkedIn should get most of the budget; Instagram and YouTube share the rest", "linkedin"),
    ("Prioritise LinkedIn, with Instagram and YouTube as support", "linkedin"),
    ("Put most of our 5000 dollar budget into YouTube, plus LinkedIn and Instagram", "youtube"),
    ("Launch Zentrova Flow on LinkedIn, Instagram and YouTube and move most of the budget to LinkedIn", "linkedin"),
    ("Launch Zentrova Flow with a YouTube-first campaign: put most of the budget into YouTube video ads, "
     "with supporting LinkedIn posts", "youtube"),
    ("Prioritize Instagram this month", "instagram"),                       # US spelling
    ("Give the lion's share of the budget to Instagram", "instagram"),
    ("We want the biggest part of the $12.5k budget on YouTube", "youtube"),
])
def test_every_phrasing_names_the_lead_platform(request_text, platform):
    found = stated_split(request_text, THREE)
    assert found is not None and found.kind == "direction" and found.platform == platform


@pytest.mark.parametrize("request_text", [
    "Launch a campaign across LinkedIn, Instagram and YouTube",
    "Focus on workflow automation",
    "Write a LinkedIn post about budgets",
    "Focus on workflow automation and business efficiency across LinkedIn, Instagram and YouTube",
    "A 2-week campaign with a $5,000 budget on LinkedIn, Instagram and YouTube",
    "Our most engaged buyers are on LinkedIn; also run Instagram and YouTube",
    "Learn more on LinkedIn, Instagram and YouTube",
    "LinkedIn gets the most engagement and YouTube the most views",
    "Post on LinkedIn first, then Instagram and YouTube",
    "Put most of the budget into LinkedIn and prioritise YouTube",              # two main platforms
])
def test_neutral_requests_state_no_split(request_text):
    assert stated_split(request_text, THREE) is None


# ---------- the blueprint's quote: verified, never trusted alone -------------------------------
def test_a_verified_quote_adds_what_the_regex_misses():
    request = "Launch on LinkedIn, Instagram and YouTube. LinkedIn deserves the lion's share."
    assert stated_split(request, THREE) is None                                 # no regex match
    found, notes = detect_split(request, THREE, quote="linkedin   deserves the Lion's share", flagged=True)
    assert found.kind == "direction" and found.platform == "linkedin" and notes == []


@pytest.mark.parametrize("quote, reason", [
    ("Put most of the budget into LinkedIn", "is not in the request"),          # invented by the model
    ("Focus on workflow automation", "names no platform"),
    ("Launch on LinkedIn, Instagram and YouTube", "does not say how the budget is divided"),
])
def test_a_quote_that_fails_verification_is_not_used_and_is_reported(quote, reason):
    request = "Launch on LinkedIn, Instagram and YouTube. Focus on workflow automation."
    found, notes = detect_split(request, THREE, quote=quote, flagged=True)
    assert found is None and len(notes) == 1 and reason in notes[0] and "it was not used" in notes[0]
    split, problem = verify_quote(request, quote, THREE)
    assert split is None and reason in problem


def test_split_stated_without_a_quote_is_never_trusted():
    found, notes = detect_split("Launch on LinkedIn, Instagram and YouTube", THREE, quote="", flagged=True)
    assert found is None and notes and "quotes no words" in notes[0]
    assert detect_split("Launch on LinkedIn, Instagram and YouTube", THREE) == (None, [])


def test_quote_and_request_naming_different_leads_give_no_split():
    request = "Put most of the budget into LinkedIn. Instagram deserves the lion's share."
    found, notes = detect_split(request, THREE, quote="Instagram deserves the lion's share")
    assert found is None and "instagram and linkedin as the main platform" in notes[-1]


def test_the_quote_is_used_by_the_schedule_and_the_critic(tmp_path):
    request = "Launch on LinkedIn, Instagram and YouTube. LinkedIn deserves the lion's share."
    bp = blueprint_with(split_stated=True, split_quote="LinkedIn deserves the lion's share")
    budget, path, shares = schedule(tmp_path, bp, request)
    assert budget["split_source"] == "blueprint" and shares["linkedin"] == pytest.approx(80.0, abs=0.01)
    assert stated_split(request, THREE, quote=bp.split_quote).platform == "linkedin"


# ---------- the warning when the blueprint favours a platform nobody asked for ----------------
def test_unasked_blueprint_split_is_pointed_out(tmp_path):
    budget, _, shares = schedule(tmp_path, blueprint_with(), "Launch a campaign across LinkedIn, Instagram and YouTube")
    assert budget["split_source"] == "cost per lead"
    assert budget["split_notes"] == [UNASKED_SPLIT_WARNING.format(platform="LinkedIn", pct=80)]
    assert budget["split_notes"][0] == ("The blueprint suggests LinkedIn 80% but the request states no split; "
                                        "the cost-per-lead allocator was used.")
    assert split_decision("Launch a campaign", blueprint_with(50, 20, 30))[1] == []          # below 60%
    assert split_decision("Launch a campaign", blueprint_with(60, 30, 10))[1] == [
        UNASKED_SPLIT_WARNING.format(platform="LinkedIn", pct=60)]                          # 60% counts


def test_unasked_warning_reaches_the_week1_run(tmp_path, monkeypatch):
    bp = blueprint_with()
    monkeypatch.setattr(campaign_agent, "generate_blueprint", lambda client, request: StructuredResult(bp, []))
    queue = PublishQueue(tmp_path / "publish_queue.db", tmp_path / "banners", now=lambda: NOW)
    result = run_campaign_agent(ToolLLMClient(Agent(model_turn(budget_call()), model_turn(text="ok")),
                                              sleep=lambda s: None),
                                "Launch a campaign", output_dir=tmp_path, queue=queue, now=lambda: NOW,
                                tz=timezone.utc, start_date=START, searcher=fake_search)
    assert UNASKED_SPLIT_WARNING.format(platform="LinkedIn", pct=80) in result.warnings


def test_split_notes_reach_the_studio_warnings_once(tmp_path, monkeypatch):
    try:
        from tests import test_phase_c_split as c
        from tests import test_studio_graph as g
    except ImportError:  # pragma: no cover
        import test_phase_c_split as c
        import test_studio_graph as g
    from campaignforge.rag.ingest import load_folder
    from campaignforge.rag.sample_docs import write_samples
    from campaignforge.rag.store import HybridIndex
    try:
        from tests.rag_fakes import FakeEmbedder
    except ImportError:  # pragma: no cover
        from rag_fakes import FakeEmbedder
    write_samples(tmp_path / "docs")
    HybridIndex.build(load_folder(tmp_path / "docs"), FakeEmbedder()).save(tmp_path / "index.npz")
    real = orchestrator.split_decision
    monkeypatch.setattr(orchestrator, "split_decision", lambda request, bp: (real(request, bp)[0], ["SPLIT NOTE"]))
    state, *_ = g.studio(tmp_path / "run", (tmp_path / "docs", tmp_path / "index.npz"), max_rounds=1)
    assert state.warnings.count("SPLIT NOTE") == 1
    assert c is not None


# ---------- the blueprint fields ------------------------------------------------------------------
def test_blueprint_fields_default_off_and_old_blueprints_load():
    old = CampaignBlueprint.model_validate(BLUEPRINT)            # a blueprint made before 8b
    assert old.split_stated is False and old.split_quote == ""
    props = CampaignBlueprint.model_json_schema()["properties"]
    assert "split_stated" in props and "split_quote" in props
    assert "split_stated" not in CampaignBlueprint.model_json_schema().get("required", [])
    assert "ONLY when the user states how to divide the budget" in SYSTEM_PROMPT
    assert "neutral request" in SYSTEM_PROMPT


# ---------- scripts\check_run.py -------------------------------------------------------------------
def load_check_run():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_run", ROOT / "scripts" / "check_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan(shares):
    return [{"platform": p, "spend_usd": f"{v:.2f}"} for p, v in shares.items()]


def test_check_run_budget_follows_the_request():
    module = load_check_run()
    saved = {"config": {"request": LIVE_REQUEST},
             "blueprint": {"creative_briefs": [{"platform": p} for p in THREE], "split_quote": ""},
             "budget": {"split_used": {"linkedin": 36.5, "instagram": 53.5, "youtube": 10.0}, "split_method": "x"}}
    ok, detail = module.budget_follows_request(saved, plan({"linkedin": 1825, "instagram": 2675, "youtube": 500}))
    assert not ok and "linkedin gets 36.5%" in detail
    saved["budget"]["split_used"] = {"linkedin": 80.0, "instagram": 10.0, "youtube": 10.0}
    ok, detail = module.budget_follows_request(saved, plan({"linkedin": 4000, "instagram": 500, "youtube": 500}))
    assert ok and "linkedin gets 80.0%" in detail
    ok, detail = module.budget_follows_request(saved, plan({"linkedin": 3000, "instagram": 1500, "youtube": 500}))
    assert not ok and "more than 0.5 points" in detail                      # largest, but not the split used
    saved["config"]["request"] = "Launch a campaign across LinkedIn, Instagram and YouTube"
    ok, detail = module.budget_follows_request(saved, plan({"linkedin": 1825, "instagram": 2675, "youtube": 500}))
    assert ok and "states no split" in detail


@pytest.mark.skipif(not LIVE.is_dir(), reason="the live run folder is not present")
def test_check_run_fails_the_saved_live_run():
    rows = load_check_run().check(LIVE)
    [row] = [r for r in rows if r[1] == "budget follows the request"]
    assert row[0] == "FAIL" and "linkedin gets 36.5%" in row[2]
    assert json.loads((LIVE / "state.json").read_text(encoding="utf-8"))["config"]["request"] == LIVE_REQUEST
