"""Week 2 Step 1: the studio's shared state (campaignforge/studio/state.py)."""
import operator
import typing
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from campaignforge.rag.pipeline import Excluded, Grounding, PlatformGrounding
from campaignforge.schemas.blueprint import CampaignBlueprint, Platform
from campaignforge.studio.state import (AssetCritique, CampaignState, GroundingSnapshot, HardCheck,
                                        NodeEvent, NodeName, RubricKey, RunConfig)

try:
    from tests.rag_fakes import HALLUCINATED
except ImportError:
    from rag_fakes import HALLUCINATED

AT = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)


def config(**override):
    return RunConfig(**{"request": "Launch a 2-week lead-gen campaign", "output_dir": Path("outputs/x"),
                        **override})


def event(node=NodeName.DIRECTOR, status="done", **kw):
    return NodeEvent(node=node, status=status, at=AT, **kw)


def full_state() -> CampaignState:
    grounding = Grounding(copy_mode="cited", enabled_claims=True)
    grounding.platforms["linkedin"] = PlatformGrounding(
        "See what fits your team.", [],
        [{"text": "The free trial lasts 14 days. [Product Fact Sheet, Page 2]",
          "sources": ["The free trial lasts 14 days. [Product Fact Sheet, Page 2]"]}])
    grounding.excluded.append(Excluded("campaign name", "Zentrova launch", "replaced by a neutral name"))
    grounding.replaced.append(Excluded("linkedin first draft cta", "Buy", "blueprint draft"))
    grounding.retry = {"retried": True, "rewrite_used": True, "first_attempt_rejections": []}
    copy = {"platform": "linkedin", "headline": "Clear workflows", "hook": "", "body": ["Lead with clarity."],
            "description": "See what fits your team.", "hashtags": ["#Operations"], "fact_ids": [],
            "cta": "Book a demo",
            "claims": [{"text": "The free trial lasts 14 days.", "fact_ids": ["F2"]}]}
    return CampaignState(
        config=config(budget_usd=5000, duration_days=14, max_revision_rounds=1),
        blueprint=CampaignBlueprint.model_validate(HALLUCINATED),
        research_notes="Trend: fewer meetings.",
        grounding=GroundingSnapshot.from_grounding(grounding),
        copies={Platform.LINKEDIN: copy},
        banners={Platform.LINKEDIN: Path("outputs/x/banners/linkedin.png")},
        schedule_csv=Path("outputs/x/schedule.csv"),
        queued_post_ids=[1, 2],
        critiques={Platform.LINKEDIN: AssetCritique(
            platform=Platform.LINKEDIN, score=5.0, hard_failures=[HardCheck.CTA_PRESENT],
            rubric={RubricKey.BRAND_TONE: 2, RubricKey.CTA_STRENGTH: 0},
            fixes=["Use the preferred call to action."], passed=False)},
        revision_round=1, revise_targets=[Platform.LINKEDIN], next_node=NodeName.COPYWRITER,
        errors=["designer: timeout"], events=[event(tokens=120, cost_usd=0.0001)],
        kit_zip=Path("outputs/x/kit.zip"),
    )


# ---------- JSON round trip ----------
def test_full_state_round_trips_through_json():
    state = full_state()
    again = CampaignState.model_validate_json(state.model_dump_json())
    assert again == state
    assert again.copies[Platform.LINKEDIN].claims[0].fact_ids == ["F2"]
    assert again.grounding.cited_lines_by_platform["linkedin"][0].sources[0].endswith("Page 2]")
    assert again.blueprint.creative_briefs[0].width_px == 1200  # derived fields reload


def test_minimal_state_round_trips_and_has_defaults():
    state = CampaignState(config=config())
    again = CampaignState.model_validate_json(state.model_dump_json())
    assert again == state
    assert (again.config.copy_mode, again.config.max_revision_rounds, again.config.pass_score) == (
        "cited", 2, 8.0)
    assert again.events == [] and again.errors == [] and again.revision_round == 0


def test_grounding_snapshot_copies_the_report_fields():
    snap = full_state().grounding
    assert snap.copy_mode == "cited" and snap.claims_enabled
    assert snap.sources == ["[Product Fact Sheet, Page 2]"]
    assert snap.excluded[0].where == "campaign name" and snap.replaced_drafts[0].text == "Buy"
    assert snap.writer_retry["retried"] is True


# ---------- strictness ----------
@pytest.mark.parametrize("model,data", [
    (CampaignState, {"config": {"request": "x", "output_dir": "o"}, "surprise": 1}),
    (CampaignState, {"config": {"request": "x", "output_dir": "o", "surprise": 1}}),
    (RunConfig, {"request": "x", "output_dir": "o", "model": "other"}),
    (NodeEvent, {"node": "director", "status": "done", "at": AT, "extra": 1}),
    (AssetCritique, {"platform": "linkedin", "score": 9, "passed": True, "note": "x"}),
    (GroundingSnapshot, {"copy_mode": "cited", "claims_enabled": True,
                         "keyword_only_retrieval": False, "fact_objects": []}),
])
def test_extra_fields_are_rejected(model, data):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model.model_validate(data)


def test_extra_field_in_json_is_rejected():
    raw = full_state().model_dump_json()[:-1] + ', "unexpected": true}'
    with pytest.raises(ValidationError, match="unexpected"):
        CampaignState.model_validate_json(raw)


@pytest.mark.parametrize("override", [
    {"max_revision_rounds": 4}, {"max_revision_rounds": -1}, {"pass_score": 10.5},
    {"copy_mode": "loose"}, {"budget_usd": 0}, {"duration_days": 0}, {"request": ""},
])
def test_run_config_bounds(override):
    with pytest.raises(ValidationError):
        config(**override)


@pytest.mark.parametrize("data", [
    {"score": 10.5}, {"rubric": {"brand_tone": 3}}, {"rubric": {"vibes": 1}},
    {"fixes": ["a", "b", "c", "d"]}, {"hard_failures": ["dims"], "score": 6.0},
    {"hard_failures": ["not_a_check"], "score": 1.0},
])
def test_critique_rules(data):
    with pytest.raises(ValidationError):
        AssetCritique.model_validate({"platform": "linkedin", "score": 4.0, "passed": False, **data})


def test_hard_failure_at_the_cap_is_allowed():
    assert AssetCritique(platform="youtube", score=5.0, hard_failures=["dims"], passed=False).score == 5.0


# ---------- reducers ----------
def test_only_logs_are_append_only():
    hints = typing.get_type_hints(CampaignState, include_extras=True)
    reducers = {name for name, hint in hints.items()
                if operator.add in getattr(hint, "__metadata__", ())}
    assert reducers == {"errors", "events", "warnings", "critique_history", "findings_given"}


def test_reducers_append_inside_a_langgraph_run():
    from langgraph.graph import END, START, StateGraph

    def director(state: CampaignState):
        return {"events": [event(NodeName.DIRECTOR)], "errors": ["first"], "research_notes": "one"}

    def researcher(state: CampaignState):
        assert len(state.events) == 2  # the initial event plus the director's
        return {"events": [event(NodeName.RESEARCHER)], "errors": ["second"], "research_notes": "two"}

    graph = StateGraph(CampaignState)
    graph.add_node("director", director)
    graph.add_node("researcher", researcher)
    graph.add_edge(START, "director")
    graph.add_edge("director", "researcher")
    graph.add_edge("researcher", END)
    out = graph.compile().invoke(CampaignState(config=config(), events=[event(NodeName.ASSEMBLE)]))
    state = CampaignState.model_validate(out)
    assert [e.node for e in state.events] == [NodeName.ASSEMBLE, NodeName.DIRECTOR, NodeName.RESEARCHER]
    assert state.errors == ["first", "second"]          # appended
    assert state.research_notes == "two"                 # overwritten
