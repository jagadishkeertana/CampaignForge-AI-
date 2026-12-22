"""Phase C fix 8: the budget split follows the request.

v3 evidence (scripts\\check_split.py outputs\\v3: 0/12 runs pass):
  tb-realloc-linkedin  "move most of the budget to LinkedIn"   blueprint LinkedIn 80%, schedule
                       Instagram 53.5% / LinkedIn 36.5% / YouTube 10%
  mp-youtube-heavy     "put most of the budget into YouTube"   blueprint YouTube 80%, schedule
                       LinkedIn 90% / YouTube 10%
Cause: stage_schedule passed only total, days and platforms to allocate_budget, which split by
cost per lead; the critic's budget check skipped per-platform shares on purpose. Offline.
"""
from __future__ import annotations

import csv
import json
from datetime import timezone
from pathlib import Path

import pytest

from campaignforge import campaign_agent
from campaignforge.campaign_agent import run_campaign_agent
from campaignforge.evals.metrics import RunMetrics, check_split, spend_shares
from campaignforge.evals.schema import GoldenScenario, load_scenarios
from campaignforge.llm.client import StructuredResult
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import SPLIT_SOURCES, budget_split_args, stage_schedule
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.studio.critic import check_budget, split_problems
from campaignforge.studio.state import CampaignState
from campaignforge.tools.budget import (ASSUMED_LEAD_PCT, BudgetArgs, StatedSplit, build_budget_tool,
                                        split_for_request, stated_split)
from campaignforge.tools.publisher import PublishQueue
from campaignforge.tools.registry import ToolRegistry

try:
    from tests.test_campaign_agent import Agent, banner_call, budget_call, model_turn, results_of
    from tests.test_critic import make_state
    from tests.test_orchestrator import BLUEPRINT, NOW, START, fake_search
except ImportError:  # pragma: no cover
    from test_campaign_agent import Agent, banner_call, budget_call, model_turn, results_of
    from test_critic import make_state
    from test_orchestrator import BLUEPRINT, NOW, START, fake_search

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "outputs" / "v3"
THREE = ["linkedin", "instagram", "youtube"]
REALLOC = "Launch Zentrova Flow on LinkedIn, Instagram and YouTube and move most of the budget to LinkedIn"
HEAVY = ("Launch Zentrova Flow with a YouTube-first campaign: put most of the budget into YouTube video ads, "
         "with supporting LinkedIn posts")


# ---------- stated_split: deterministic reading of the request --------------------------------
@pytest.mark.parametrize("request_text, platforms, kind, platform, pcts", [
    (REALLOC, THREE, "direction", "linkedin", None),
    (HEAVY, ["youtube", "linkedin"], "direction", "youtube", None),
    ("Run it on LinkedIn and Instagram, the bulk of our spend on Instagram", THREE[:2], "direction", "instagram", None),
    ("A LinkedIn-heavy push with some Instagram", THREE[:2], "direction", "linkedin", None),
    ("Focus on YouTube, with LinkedIn support", ["linkedin", "youtube"], "direction", "youtube", None),
    ("Shift the budget to Instagram this time; keep LinkedIn and YouTube", THREE, "direction", "instagram", None),
    ("LinkedIn 50%, Instagram 30%, YouTube 20%", THREE, "explicit", None,
     {"linkedin": 50.0, "instagram": 30.0, "youtube": 20.0}),
    ("Put 70% of the budget on LinkedIn and the rest on Instagram", THREE[:2], "explicit", None,
     {"linkedin": 70.0, "instagram": 30.0}),
    ("70 percent to YouTube, 30 percent to LinkedIn", ["linkedin", "youtube"], "explicit", None,
     {"linkedin": 30.0, "youtube": 70.0}),
])
def test_a_stated_split_is_read(request_text, platforms, kind, platform, pcts):
    found = stated_split(request_text, platforms)
    assert found is not None and found.kind == kind and found.platform == platform and found.pcts == pcts
    assert found.phrase and found.phrase.casefold() in request_text.casefold() or kind == "explicit"


@pytest.mark.parametrize("request_text, platforms", [
    ("Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube", THREE),
    ("Our buyers are mostly operations leaders on LinkedIn and Instagram", THREE[:2]),   # not the budget
    ("Put Zentrova Flow on LinkedIn and YouTube", ["linkedin", "youtube"]),
    ("Focus on operations managers on LinkedIn and Instagram", THREE[:2]),
    ("A LinkedIn-first launch with a YouTube-heavy second week", ["linkedin", "youtube"]),  # two leads
    ("Most of the budget to TikTok, the rest on LinkedIn and Instagram", THREE[:2]),       # not a campaign platform
    ("Run a 1-week LinkedIn-only campaign", ["linkedin"]),                                 # one platform
    ("LinkedIn 50%, Instagram 30%", THREE),                                                # does not total 100
    ("LinkedIn 60% and later LinkedIn 40%, Instagram 40%", THREE[:2]),                     # two figures, one platform
    ("Announce a 50 percent holiday discount on the Team plan on Instagram and LinkedIn", THREE[:2]),
])
def test_no_split_is_read_where_none_is_stated(request_text, platforms):
    assert stated_split(request_text, platforms) is None


def test_only_the_two_reallocation_scenarios_state_a_split():
    found = {s.id: stated_split(s.request, [p.value for p in s.expected_platforms]) for s in load_scenarios()}
    assert {k for k, v in found.items() if v is not None} == {"tb-realloc-linkedin", "mp-youtube-heavy"}


# ---------- split_for_request: which source decides -----------------------------------------
def test_direction_uses_the_blueprint_when_it_already_favours_the_named_platform():
    choice = split_for_request(StatedSplit("direction", platform="linkedin"),
                               {"linkedin": 80, "instagram": 10, "youtube": 10}, THREE)
    assert choice.source == "blueprint" and choice.pcts == {"linkedin": 80.0, "instagram": 10.0, "youtube": 10.0}
    two = split_for_request(StatedSplit("direction", platform="youtube"),
                            {"linkedin": 20, "instagram": 30, "youtube": 50}, ["youtube", "linkedin"])
    assert two.source == "blueprint" and two.pcts == pytest.approx({"youtube": 50 / 0.7, "linkedin": 20 / 0.7})


@pytest.mark.parametrize("shares", [{"linkedin": 40, "instagram": 40, "youtube": 20},   # a tie is not "most"
                                    {"linkedin": 20, "instagram": 50, "youtube": 30}])
def test_direction_without_blueprint_support_is_an_assumed_split(shares):
    choice = split_for_request(StatedSplit("direction", platform="linkedin"), shares, THREE)
    assert choice.source == "assumed" and choice.pcts is None and choice.budget_args() == {"lead_platform": "linkedin"}


def test_explicit_and_none():
    stated = StatedSplit("explicit", pcts={"linkedin": 70.0, "instagram": 30.0})
    choice = split_for_request(stated, {"linkedin": 10, "instagram": 90, "youtube": 0}, THREE[:2])
    assert choice.budget_args() == {"linkedin_pct": 70.0, "instagram_pct": 30.0, "youtube_pct": 0.0,
                                    "split_source": "request"}
    none = split_for_request(None, {"linkedin": 50, "instagram": 50, "youtube": 0}, THREE[:2])
    assert none.source is None and none.budget_args() == {}


# ---------- the budget tool -------------------------------------------------------------------
def allocate(tmp_path, **args):
    tool = build_budget_tool(output_dir=tmp_path)
    data = tool.handler(BudgetArgs(**{"total_budget_usd": 5000, "duration_days": 14, **args}))
    rows = list(csv.DictReader(Path(data["schedule_csv"]).open(newline="", encoding="utf-8")))
    return data, spend_shares(rows)


def test_assumed_split_gives_the_named_platform_60_and_the_rest_by_cost_per_lead(tmp_path):
    data, shares = allocate(tmp_path, platforms=THREE, lead_platform="linkedin")
    assert data["split_source"] == "assumed" and data["split_method"].startswith("ASSUMED split")
    assert shares == pytest.approx({"linkedin": ASSUMED_LEAD_PCT, "instagram": 30.0, "youtube": 10.0}, abs=0.01)
    two, shares = allocate(tmp_path / "b", platforms=["youtube", "linkedin"], lead_platform="youtube")
    assert shares == pytest.approx({"youtube": 60.0, "linkedin": 40.0}, abs=0.01)


def test_explicit_and_blueprint_sources_are_recorded(tmp_path):
    data, shares = allocate(tmp_path, platforms=THREE, linkedin_pct=50, instagram_pct=30, youtube_pct=20,
                            split_source="request")
    assert data["split_source"] == "request" and data["split_method"] == "percentages supplied in the request"
    assert shares == pytest.approx({"linkedin": 50, "instagram": 30, "youtube": 20}, abs=0.01)
    data, _ = allocate(tmp_path / "b", platforms=THREE, linkedin_pct=80, instagram_pct=10, youtube_pct=10,
                       split_source="blueprint")
    assert data["split_source"] == "blueprint" and "blueprint's split" in data["split_method"]


@pytest.mark.parametrize("bad", [{"split_source": "request"},                       # no percentages
                                 {"lead_platform": "linkedin", "linkedin_pct": 100, "instagram_pct": 0,
                                  "youtube_pct": 0},
                                 {"lead_platform": "youtube", "platforms": ["linkedin"]}])
def test_inconsistent_split_arguments_are_refused(bad):
    with pytest.raises(ValueError):
        BudgetArgs(**{"total_budget_usd": 100, "duration_days": 7, **bad})


def test_no_stated_split_leaves_todays_numbers_unchanged(tmp_path):
    bp = CampaignBlueprint.model_validate(BLUEPRINT)
    assert budget_split_args("Launch a 2-week lead-gen campaign for Zentrova Flow", bp) == {}
    assert budget_split_args(None, bp) == {}
    registry_a, registry_b = ToolRegistry(), ToolRegistry()
    registry_a.register(build_budget_tool(output_dir=tmp_path / "a"))
    registry_b.register(build_budget_tool(output_dir=tmp_path / "b"))
    old, path_a, _ = stage_schedule(registry_a, bp)
    new, path_b, _ = stage_schedule(registry_b, bp, "Launch a 2-week lead-gen campaign for Zentrova Flow")
    assert path_a.read_bytes() == path_b.read_bytes()
    assert old["channels"] == new["channels"] and old["split_method"] == new["split_method"]
    assert new["split_source"] == "cost per lead"


def _v3_runs(single_only=True):
    for state_path in sorted(V3.glob("*/*/r1/state.json")):
        if single_only and state_path.parts[-3] != "single":
            continue
        yield state_path


@pytest.mark.skipif(not V3.is_dir(), reason="outputs\\v3 is not present")
def test_v3_schedules_without_a_stated_split_are_reproduced_exactly(tmp_path):
    """Every v3 scenario whose request states no split: the saved blueprint, run through today's
    stage_schedule with its request, gives the very schedule.csv v3 saved (read only)."""
    checked = 0
    for state_path in _v3_runs():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("blueprint") is None or not (state_path.parent / "schedule.csv").is_file():
            continue
        bp = CampaignBlueprint.model_validate(state["blueprint"])
        request = state["config"]["request"]
        if stated_split(request, [b.platform.value for b in bp.creative_briefs]) is not None:
            continue
        registry = ToolRegistry()
        registry.register(build_budget_tool(output_dir=tmp_path / state_path.parts[-4]))
        _, path, _ = stage_schedule(registry, bp, request)
        saved = (state_path.parent / "schedule.csv").read_bytes().replace(b"\r\n", b"\n")
        assert path.read_bytes().replace(b"\r\n", b"\n") == saved, state_path
        checked += 1
    assert checked >= 25


@pytest.mark.skipif(not V3.is_dir(), reason="outputs\\v3 is not present")
@pytest.mark.parametrize("scenario, top", [("tb-realloc-linkedin", "linkedin"), ("mp-youtube-heavy", "youtube")])
def test_the_v3_blueprints_now_get_a_schedule_that_follows_the_request(tmp_path, scenario, top):
    state_path = V3 / scenario / "single" / "r1" / "state.json"
    state = CampaignState.model_validate_json(state_path.read_text(encoding="utf-8"))
    saved_rows = list(csv.DictReader((state_path.parent / "schedule.csv").open(newline="", encoding="utf-8")))
    assert check_split(saved_rows, top)                          # v3 failed
    assert any("not the largest share" in p for p in check_budget(state))   # the critic now says so

    registry = ToolRegistry()
    registry.register(build_budget_tool(output_dir=tmp_path))
    budget, path, _ = stage_schedule(registry, state.blueprint, state.config.request)
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    assert check_split(rows, top) == [] and budget["split_source"] == "blueprint"
    assert spend_shares(rows)[top] == pytest.approx(80.0, abs=0.01)   # both v3 blueprints gave it 80%
    fixed = state.model_copy(update={"schedule_csv": path, "budget": budget})
    assert check_budget(fixed) == []


# ---------- the critic's budget check ---------------------------------------------------------
def test_critic_ignores_shares_when_the_request_states_no_split(tmp_path):
    state = make_state(tmp_path)          # "Launch a campaign": 45/30/25 spend vs a different split
    assert check_budget(state) == []


def test_split_problems():
    direction = StatedSplit("direction", platform="linkedin", phrase="most of the budget to LinkedIn")
    used = {"split_used": {"linkedin": 80.0, "instagram": 10.0, "youtube": 10.0}, "split_method": "x"}
    assert split_problems(direction, {"linkedin": 800, "instagram": 100, "youtube": 100}, used) == []
    assert split_problems(direction, {"linkedin": 802, "instagram": 99, "youtube": 99}, used) == []   # 0.2 points
    off = split_problems(direction, {"linkedin": 700, "instagram": 200, "youtube": 100}, used)
    assert len(off) == 1 and "more than 0.5 points" in off[0]
    worst = split_problems(direction, {"linkedin": 365, "instagram": 535, "youtube": 100}, used)
    assert any("not the largest share" in p for p in worst)
    assert any("records no split used" in p for p in split_problems(direction, {"linkedin": 1}, None))
    explicit = StatedSplit("explicit", pcts={"linkedin": 70.0, "instagram": 30.0}, phrase="70% LinkedIn")
    wrong_tool = {"split_used": {"linkedin": 50.0, "instagram": 50.0}, "split_method": "x"}
    assert any("the request's split" in p for p in split_problems(explicit, {"linkedin": 50, "instagram": 50}, wrong_tool))
    tiny = {"split_used": {"linkedin": 60.0, "instagram": 40.0},
            "split_method": "x; tiny budget: every platform gets at least $0.01 a day first"}
    assert split_problems(direction, {"linkedin": 7, "instagram": 7}, tiny) == []


# ---------- Week 1: the agent's budget guard --------------------------------------------------
@pytest.fixture()
def agent_run(tmp_path, monkeypatch):
    blueprint = CampaignBlueprint.model_validate(BLUEPRINT)        # LinkedIn 50% is the largest share
    monkeypatch.setattr(campaign_agent, "generate_blueprint", lambda client, request: StructuredResult(blueprint, []))

    def go(request, *turns):
        model = Agent(*turns)
        queue = PublishQueue(tmp_path / "publish_queue.db", tmp_path / "banners", now=lambda: NOW)
        result = run_campaign_agent(ToolLLMClient(model, sleep=lambda s: None), request, output_dir=tmp_path,
                                    queue=queue, now=lambda: NOW, tz=timezone.utc, start_date=START,
                                    searcher=fake_search)
        return model, result
    return go


def test_week1_follows_the_request_when_the_model_omits_percentages(agent_run, tmp_path):
    model, result = agent_run(REALLOC, model_turn(budget_call()), model_turn(text="ok"))
    shares = spend_shares(list(csv.DictReader((tmp_path / "schedule.csv").open(newline="", encoding="utf-8"))))
    assert shares["linkedin"] == pytest.approx(50.0, abs=0.01) and max(shares, key=shares.get) == "linkedin"
    deck = result.copy_deck.read_text("utf-8")
    assert f"Split decided by: {SPLIT_SOURCES['blueprint']}" in deck


def test_week1_refuses_model_percentages_that_are_not_the_request_split(agent_run):
    model, _ = agent_run(REALLOC, model_turn(budget_call(linkedin_pct=10, instagram_pct=80, youtube_pct=10)),
                         model_turn(text="ok"))
    bad = results_of(model.seen[1], "allocate_budget")[0]
    assert not bad.ok and "the split follows the request" in bad.error


def test_week1_accepts_the_request_split_and_still_refuses_invented_figures(agent_run, tmp_path):
    model, _ = agent_run("LinkedIn 70%, Instagram 10%, YouTube 20% for Zentrova Flow",
                         model_turn(budget_call(linkedin_pct=70, instagram_pct=10, youtube_pct=20)),
                         model_turn(text="ok"))
    assert results_of(model.seen[1], "allocate_budget")[0].ok
    shares = spend_shares(list(csv.DictReader((tmp_path / "schedule.csv").open(newline="", encoding="utf-8"))))
    assert shares == pytest.approx({"linkedin": 70, "instagram": 10, "youtube": 20}, abs=0.01)
    model, _ = agent_run("Launch a campaign", model_turn(budget_call(linkedin_pct=100, instagram_pct=0,
                                                                     youtube_pct=0)), model_turn(text="ok"))
    bad = results_of(model.seen[1], "allocate_budget")[0]
    assert not bad.ok and "do not set" in bad.error


def test_week1_assumed_split_when_the_blueprint_disagrees(agent_run, tmp_path):
    model, result = agent_run("Launch on LinkedIn, Instagram and YouTube with most of the budget on Instagram",
                              model_turn(budget_call()), model_turn(text="ok"))
    shares = spend_shares(list(csv.DictReader((tmp_path / "schedule.csv").open(newline="", encoding="utf-8"))))
    assert shares["instagram"] == pytest.approx(ASSUMED_LEAD_PCT, abs=0.01)
    deck = result.copy_deck.read_text("utf-8")
    assert "ASSUMED" in deck and f"Split decided by: {SPLIT_SOURCES['assumed']}" in deck


# ---------- evals ------------------------------------------------------------------------------
def test_scenarios_name_the_platform_that_must_lead():
    tops = {s.id: s.expect_top_platform.value for s in load_scenarios() if s.expect_top_platform is not None}
    assert tops == {"tb-realloc-linkedin": "linkedin", "mp-youtube-heavy": "youtube"}


def test_expect_top_platform_must_be_an_expected_platform():
    base = dict(id="x-test", category="tight_budget", request="r", budget_usd=10, days=7,
                expected_platforms=["linkedin", "instagram"])
    assert GoldenScenario(**base, expect_top_platform="linkedin").expect_top_platform.value == "linkedin"
    with pytest.raises(ValueError):
        GoldenScenario(**base, expect_top_platform="youtube")


def test_split_metric_and_old_records():
    rows = [{"platform": "linkedin", "spend_usd": "36.50"}, {"platform": "instagram", "spend_usd": "53.50"},
            {"platform": "youtube", "spend_usd": "10.00"}]
    assert check_split(rows, "linkedin") and check_split(rows, "instagram") == []
    tie = [{"platform": "linkedin", "spend_usd": "5"}, {"platform": "youtube", "spend_usd": "5"}]
    assert check_split(tie, "youtube")                   # strictly largest
    assert check_split(None, "linkedin") == ["schedule.csv is missing"]
    old = RunMetrics.model_validate({"finished": True, "error_ok": True})   # a v3 record has no such key
    assert old.split_follows_request is None and old.summarise().all_checks
    failing = RunMetrics(finished=True, error_ok=True, split_follows_request=False).summarise()
    assert not failing.all_checks


@pytest.mark.skipif(not V3.is_dir(), reason="outputs\\v3 is not present")
def test_check_split_script_reports_v3_honestly(capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_split", ROOT / "scripts" / "check_split.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    before = sorted((p, p.stat().st_mtime_ns) for p in V3.rglob("schedule.csv"))
    assert module.main(["check_split.py", str(V3)]) == 0
    out = capsys.readouterr().out
    assert "0/12 runs follow the request's split" in out and out.count("FAIL") == 12
    assert sorted((p, p.stat().st_mtime_ns) for p in V3.rglob("schedule.csv")) == before   # read only
    assert module.main(["check_split.py", str(ROOT / "docs")]) == 2


# ---------- the studio graph ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    from campaignforge.rag.ingest import load_folder
    from campaignforge.rag.sample_docs import write_samples
    from campaignforge.rag.store import HybridIndex
    try:
        from tests.rag_fakes import FakeEmbedder
    except ImportError:  # pragma: no cover
        from rag_fakes import FakeEmbedder
    root = tmp_path_factory.mktemp("split_brand")
    write_samples(root / "docs")
    HybridIndex.build(load_folder(root / "docs"), FakeEmbedder()).save(root / "index.npz")
    return root / "docs", root / "index.npz"


def test_studio_schedule_follows_the_request_and_the_critic_passes_it(tmp_path, brand, monkeypatch):
    try:
        from tests import test_studio_graph as g
    except ImportError:  # pragma: no cover
        import test_studio_graph as g
    request = ("Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube "
               "with most of the budget on Instagram")
    monkeypatch.setattr(g, "REQUEST", request)
    state, out, *_ = g.studio(tmp_path, brand, max_rounds=0)
    shares = spend_shares(list(csv.DictReader((out / "schedule.csv").open(newline="", encoding="utf-8"))))
    assert max(shares, key=shares.get) == "instagram" and state.budget["split_source"] in ("blueprint", "assumed")
    assert check_budget(state) == []
    assert all("budget_math" not in [h.value for h in c.hard_failures] for c in state.critiques.values())
    assert "Split decided by:" in (out / "copy_deck.md").read_text("utf-8")
