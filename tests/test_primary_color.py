"""The primary brand colour tints the dark fade behind the banner headline.

It must travel from the brand documents and brand memory to the banner tool on every path: both
Week 1 runners, the studio designer and both revise commands. White text must stay readable, so
a light, missing or accent-equal primary keeps the black fade. Offline fakes only.
"""
import json
from datetime import date, datetime, timezone

import pytest
from PIL import Image

from campaignforge import revise as week1_revise
from campaignforge import run_campaign as week1_cli
from campaignforge.campaign_agent import RunState, guard_banner, run_campaign_agent
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.memory.long_term import BrandMemory
from campaignforge.memory.rules import BrandRule
from campaignforge.orchestrator import run_campaign
from campaignforge.rag.pipeline import BrandGrounder, Grounding
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.studio.state import GroundingSnapshot
from campaignforge.tools import banner
from campaignforge.tools.banner import BannerArgs, build_banner_tool, compose, fade_color, white_contrast
from campaignforge.tools.publisher import PublishQueue
from tests.conftest import VALID_BLUEPRINT
from tests.rag_fakes import FakeEmbedder, FakeGemini
from tests.test_revise import world as week1  # noqa: F401 - a fixture
from tests.test_studio_revise import brand, load, world as studio_world  # noqa: F401 - fixtures

NAVY, BLUE = "#0F172A", "#3B82F6"   # primary and accent in the sample Brand Style Guide
BLACK = (0, 0, 0)
NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"


def args(**changes) -> BannerArgs:
    return BannerArgs(**{"platform": "linkedin", "headline": "Calmer operations", "cta": "Book a demo",
                         "visual_prompt": "A modern office", "brand_color": BLUE, **changes})


def drawn(background=(255, 255, 255), **changes) -> Image.Image:
    return compose(Image.new("RGB", (1200, 628), background), args(**changes), None)


@pytest.fixture
def seen(monkeypatch):
    """(platform, primary colour, accent) of every banner drawn."""
    calls, real = [], banner.compose

    def spy(background, a, logo):
        calls.append((a.platform, a.primary_color, a.brand_color))
        return real(background, a, logo)

    monkeypatch.setattr(banner, "compose", spy)
    return calls


# ---------- the colour of the fade -------------------------------------------------------
@pytest.mark.parametrize("primary, expected", [
    (NAVY, (15, 23, 42)), ("#0f172a", (15, 23, 42)), ("#000000", BLACK),
    (None, BLACK),                                       # missing
    (BLUE, BLACK), (BLUE.lower(), BLACK),                # the same as the accent, in any case
    ("#FFFFFF", BLACK), ("#FACC15", BLACK), ("#2563EB", BLACK),   # too light for white text
])
def test_fade_colour(primary, expected):
    assert fade_color(primary, BLUE) == expected


def test_a_dark_primary_that_is_also_the_accent_keeps_the_black_fade():
    assert fade_color(NAVY, NAVY) == BLACK               # the badge would vanish into the fade


def test_every_accepted_colour_keeps_white_text_readable_over_a_white_photo():
    accepted = [(r, g, b) for r in range(0, 256, 15) for g in range(0, 256, 15) for b in range(0, 256, 15)
                if fade_color(f"#{r:02X}{g:02X}{b:02X}", BLUE) == (r, g, b)]
    assert len(accepted) > 100
    strongest = 210 / 255                                # the fade's opacity at the bottom edge
    worst = min(white_contrast(tuple(strongest * c + (1 - strongest) * 255 for c in rgb)) for rgb in accepted)
    assert worst >= 4.5                                  # WCAG AA for normal text


def test_the_fade_is_drawn_in_the_primary_colour():
    corner = (1199, 627)                                 # bottom right: no badge, no text
    r, g, b = drawn(primary_color=NAVY).getpixel(corner)
    assert b > g > r and white_contrast((r, g, b)) >= 7
    assert len(set(drawn().getpixel(corner))) == 1       # black over white is grey
    top = (600, 5)
    assert drawn(primary_color=NAVY).getpixel(top) == drawn().getpixel(top) == (255, 255, 255)


@pytest.mark.parametrize("primary", ["#FACC15", BLUE])
def test_an_unusable_primary_draws_the_same_picture_as_none(primary):
    assert drawn(primary_color=primary).tobytes() == drawn().tobytes()


def test_the_filename_follows_the_primary_colour():
    name = banner.banner_filename
    assert len({name(args()), name(args(primary_color=NAVY)), name(args(primary_color="#1E3A8A"))}) == 3
    assert name(args(primary_color=NAVY)) == name(args(primary_color=NAVY.lower()))
    # No primary: the name an older run gave this banner, so an unchanged revise still matches it.
    assert name(args()) == "linkedin_calmer-operations_4e8ddc18.png"


@pytest.mark.parametrize("bad", ["navy", "#12345", ""])
def test_a_bad_primary_colour_is_refused(bad):
    with pytest.raises(ValueError):
        args(primary_color=bad)


# ---------- Week 1: both runners ---------------------------------------------------------
def run_week1(tmp_path, brand_files, runner, memory=None):
    docs, index = brand_files
    return runner(
        ToolLLMClient(FakeGemini(), sleep=lambda s: None), REQUEST, output_dir=tmp_path / "out",
        queue=PublishQueue(tmp_path / "out" / "q.db", tmp_path / "out" / "banners", now=lambda: NOW),
        now=lambda: NOW, tz=timezone.utc, start_date=date(2030, 1, 2), do_research=False,
        grounder=BrandGrounder(index, FakeEmbedder(), docs_dir=docs, memory=memory))


@pytest.mark.parametrize("runner", [run_campaign, run_campaign_agent])
def test_week1_banners_use_the_documents_primary(tmp_path, brand, seen, runner):  # noqa: F811
    run_week1(tmp_path, brand, runner)
    assert sorted(seen) == [(p, NAVY, BLUE) for p in ("instagram", "linkedin", "youtube")]
    report = json.loads((tmp_path / "out" / "grounding_report.json").read_text("utf-8"))
    assert report["primary_color"] == NAVY


@pytest.mark.parametrize("runner", [run_campaign, run_campaign_agent])
def test_brand_memory_overrides_the_documents_primary(tmp_path, brand, seen, runner):  # noqa: F811
    memory = BrandMemory(tmp_path / "mem.db")
    memory.remember(BrandRule(key="primary_color", value="#14532D", statement="Primary colour is #14532D"))
    run_week1(tmp_path, brand, runner, memory)
    assert {(primary, accent) for _, primary, accent in seen} == {("#14532D", BLUE)}


def test_the_agent_model_cannot_choose_the_primary_colour(tmp_path, seen):
    blueprint = CampaignBlueprint.model_validate(VALID_BLUEPRINT)
    brief = blueprint.creative_briefs[0]
    st = RunState(blueprint, {"linkedin": brief}, tmp_path, BLUE, date(2030, 1, 2), 10, timezone.utc, 3,
                  primary_color=NAVY)
    guard_banner(build_banner_tool(output_dir=tmp_path), st).handler(BannerArgs(
        platform="linkedin", headline=brief.headline, cta=brief.cta, visual_prompt=brief.visual_prompt,
        primary_color="#7C2D12"))
    assert seen == [("linkedin", NAVY, BLUE)]


# ---------- Week 1: revise ---------------------------------------------------------------
@pytest.mark.parametrize("change", ["Make the LinkedIn tone more executive and regenerate the banner",
                                    "Regenerate the LinkedIn banner"])
def test_week1_revise_keeps_the_primary(week1, seen, change):  # noqa: F811
    assert week1_cli.main(["--mode", "pipeline", "--no-research", "--session", "c1",
                           "--output-dir", str(week1.out), *week1.common, REQUEST]) == 0
    seen.clear()
    assert week1_revise.main(["--session", "c1", *week1.common, change]) == 0
    assert seen == [("linkedin", NAVY, BLUE)]


def test_week1_banner_only_revise_uses_a_newly_saved_primary(week1, seen):  # noqa: F811
    assert week1_cli.main(["--mode", "pipeline", "--no-research", "--session", "c1",
                           "--output-dir", str(week1.out), *week1.common, REQUEST]) == 0
    BrandMemory(week1.tmp / "mem.db").remember(
        BrandRule(key="primary_color", value="#14532D", statement="Primary colour is #14532D"))
    seen.clear()
    assert week1_revise.main(["--session", "c1", *week1.common, "Regenerate the LinkedIn banner"]) == 0
    assert seen == [("linkedin", "#14532D", BLUE)]


# ---------- studio: run, revise, older state files ---------------------------------------
def test_studio_run_carries_the_primary(studio_world, seen):  # noqa: F811
    state = studio_world.run()
    assert state.grounding.primary_color == NAVY
    assert sorted(seen) == [(p, NAVY, BLUE) for p in ("instagram", "linkedin", "youtube")]


@pytest.mark.parametrize("change", ["Make the LinkedIn tone more executive and regenerate the banner",
                                    "Regenerate the LinkedIn banner"])
def test_studio_revise_keeps_the_primary(studio_world, seen, change):  # noqa: F811
    studio_world.run()
    seen.clear()
    assert studio_world.revise(change) == 0
    assert seen == [("linkedin", NAVY, BLUE)]
    assert load(studio_world.out).grounding.primary_color == NAVY


def test_a_state_saved_before_primary_color_still_loads_and_revises(studio_world, seen):  # noqa: F811
    studio_world.run()
    state_path, report_path = studio_world.out / "state.json", studio_world.out / "grounding_report.json"
    state, report = (json.loads(p.read_text("utf-8")) for p in (state_path, report_path))
    del state["grounding"]["primary_color"], report["primary_color"]
    state_path.write_text(json.dumps(state), "utf-8")
    report_path.write_text(json.dumps(report), "utf-8")
    assert load(studio_world.out).grounding.primary_color is None
    seen.clear()
    assert studio_world.revise("Regenerate the LinkedIn banner") == 0
    assert seen == [("linkedin", None, BLUE)]            # nothing saved: black fade
    seen.clear()
    assert studio_world.revise("Make the LinkedIn tone more executive and regenerate the banner") == 0
    assert seen == [("linkedin", NAVY, BLUE)]            # the documents were read again


def test_the_snapshot_round_trip_and_merge_keep_the_primary():
    grounding = Grounding(enabled_claims=True, degraded=False)
    grounding.rules.primary_color = NAVY
    new = GroundingSnapshot.from_grounding(grounding)
    assert new.to_grounding().rules.primary_color == NAVY
    old = new.model_copy(update={"primary_color": None})
    assert old.merged(new, ["linkedin"]).primary_color == NAVY
    assert new.merged(old, ["linkedin"]).primary_color == NAVY
