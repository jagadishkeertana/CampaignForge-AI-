import csv
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from campaignforge import orchestrator
from campaignforge.llm.base import LLMError
from campaignforge.llm.client import StructuredResult
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.tool_types import ToolCall
from campaignforge.llm.turns import Message, ModelTurn
from campaignforge.llm.types import Usage
from campaignforge.orchestrator import CampaignError, run_campaign
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.tools.banner import ImageProviderError
from campaignforge.tools.publisher import PublishQueue

NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
START = date(2030, 1, 2)

BLUEPRINT = {
    "campaign_name": "B2B Product Lead Generation Campaign",
    "objective": "lead_generation",
    "duration_days": 14,
    "total_budget_usd": 5000.0,
    "target_audience": {
        "persona": "Decision makers and business leaders", "industry": "B2B",
        "company_size": "50-500 employees",
        "pain_points": ["Inefficient operational workflows"],
    },
    "channel_split": {"youtube_pct": 30.0, "instagram_pct": 20.0, "linkedin_pct": 50.0},
    "creative_briefs": [
        {"platform": "linkedin", "headline": "Optimize Your Business Operations",
         "primary_text": "Discover how our solution helps teams streamline workflows.",
         "cta": "Book a demo", "visual_prompt": "A modern corporate office workspace."},
        {"platform": "instagram", "headline": "Scale Your Enterprise Effortlessly",
         "primary_text": "Empower your team with modern tools.",
         "cta": "Learn more", "visual_prompt": "Abstract geometric shapes."},
        {"platform": "youtube", "headline": "Transform Your Workflow Today",
         "primary_text": "Watch our overview.",
         "cta": "Watch now", "visual_prompt": "A team in a bright conference room."},
    ],
    "assumptions": ["Total budget assumed to be 5000 USD."],
}


class Scripted:
    """A fake model: replays scripted turns."""

    name, model = "fake", "fake-model"

    def __init__(self, *turns):
        self.turns, self.calls = list(turns), 0

    def generate_turn(self, messages, tools, *, system=None):
        self.calls += 1
        item = self.turns.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def turn(text="", call=None):
    calls = (ToolCall(name="search_trends", args={"query": "b2b linkedin trends"}, id="s1"),) if call else ()
    return ModelTurn(Message(role="model", text=text), calls, Usage())


def search_script():
    return Scripted(turn(call=True), turn("- Short videos are rising https://example.com/a"))


def fake_search(query, max_results, timelimit):
    return [{"title": "Trends", "href": "https://example.com/a", "body": "snippet"}]


class BadImages:
    name = "bad"

    def generate(self, prompt, width, height):
        raise RuntimeError("boom")


@pytest.fixture
def env(tmp_path, monkeypatch):
    blueprint = CampaignBlueprint.model_validate(BLUEPRINT)
    monkeypatch.setattr(
        orchestrator, "generate_blueprint",
        lambda client, request: StructuredResult(blueprint, []),
    )
    queue = PublishQueue(tmp_path / "publish_queue.db", tmp_path / "banners", now=lambda: NOW)

    def go(provider=None, request="Launch a campaign", **kwargs):
        client = ToolLLMClient(provider or search_script(), sleep=lambda s: None)
        options = dict(output_dir=tmp_path, queue=queue, now=lambda: NOW, tz=timezone.utc,
                       start_date=START, searcher=fake_search)
        return run_campaign(client, request, **{**options, **kwargs})

    return go, queue, tmp_path


def test_full_run_creates_every_deliverable(env):
    go, queue, out = env
    result = go()
    assert (out / "copy_deck.md").exists() and (out / "schedule.csv").exists()
    assert json.loads((out / "campaign_blueprint.json").read_text("utf-8"))["duration_days"] == 14
    assert sorted(result.banners) == ["instagram", "linkedin", "youtube"]
    assert all(Path(p).is_file() for p in result.banners.values())
    posts = queue.list_posts()
    assert len(posts) == 8  # linkedin 3 + instagram 3 + youtube 2
    assert {p["status"] for p in posts} == {"pending_approval"}  # never auto-approved


def test_copy_deck_is_honest(env):
    go, _, out = env
    go()
    deck = (out / "copy_deck.md").read_text("utf-8")
    assert "Optimize Your Business Operations" in deck
    assert "unverified" in deck and "https://example.com/a" in deck
    assert "No product citations" in deck
    assert "Nothing has been published" in deck
    assert "placeholder background" in deck  # the warning about non-real art


def test_schedule_times_follow_the_start_date(env):
    go, queue, _ = env
    go(post_hour=9)
    linkedin = [p for p in queue.list_posts() if p["platform"] == "linkedin"]
    assert [p["scheduled_at"][:16] for p in linkedin] == [
        "2030-01-02T09:00", "2030-01-04T09:00", "2030-01-06T09:00"]


def test_default_start_is_tomorrow(env):
    go, queue, _ = env
    go(start_date=None)
    assert min(p["scheduled_at"] for p in queue.list_posts()).startswith("2030-01-02")


def test_overrides_reach_the_budget(env):
    go, _, out = env
    result = go(budget_usd=1000, duration_days=7)
    rows = list(csv.DictReader((out / "schedule.csv").open(encoding="utf-8")))
    assert sum(round(float(r["spend_usd"]) * 100) for r in rows) == 100000
    assert max(int(r["day"]) for r in rows) == 7
    assert result.blueprint.total_budget_usd == 1000


def test_research_can_be_switched_off(env):
    go, _, _ = env
    provider = Scripted()
    result = go(provider, do_research=False)
    assert provider.calls == 0 and result.research_notes == ""
    assert "Research was skipped" in result.copy_deck.read_text("utf-8")


def test_research_failure_is_not_fatal(env):
    go, _, _ = env
    result = go(Scripted(LLMError("quota")))
    assert any("Research unavailable" in w for w in result.warnings)
    assert result.copy_deck.exists()


def test_research_stuck_in_a_loop_is_stopped(env):
    go, _, _ = env
    result = go(Scripted(*[turn(call=True) for _ in range(7)]))
    assert any("step limit" in w for w in result.warnings)


def test_one_failed_banner_does_not_stop_the_run(env):
    go, queue, _ = env
    result = go(image_provider=BadImages(), do_research=False)
    assert result.banners == {}
    assert sum("banner failed" in w for w in result.warnings) == 3
    statuses = {p["platform"]: p["status"] for p in queue.list_posts()}
    assert statuses["instagram"] == statuses["youtube"] == "needs_banner"
    assert statuses["linkedin"] == "pending_approval"


def test_provider_fallback_is_flagged(env):
    class Flaky:
        name = "flux"

        def generate(self, prompt, width, height):
            raise ImageProviderError("HTTP 429")

    go, _, _ = env
    result = go(image_provider=Flaky(), do_research=False)
    assert len(result.banners) == 3
    assert any("fallback: HTTP 429" in w for w in result.warnings)


def test_rerunning_does_not_duplicate_posts(env):
    go, queue, _ = env
    go(do_research=False)
    go(do_research=False)
    assert len(queue.list_posts()) == 8


def test_past_start_date_queues_nothing_and_says_why(env):
    go, queue, _ = env
    result = go(start_date=date(2020, 1, 1), do_research=False)
    assert queue.list_posts() == [] and result.posts == []
    assert sum("not queued" in w for w in result.warnings) == 8


def test_unusable_blueprint_is_a_clear_error(env, monkeypatch):
    go, _, _ = env
    # Bypasses validation. Code now replaces a bad duration or budget itself (Phase C fix 11), so the
    # request is one whose amount it cannot read (euros): the blueprint's own figure is used.
    bad = CampaignBlueprint.model_validate(BLUEPRINT).model_copy(update={"total_budget_usd": -1.0})
    monkeypatch.setattr(orchestrator, "generate_blueprint", lambda c, r: StructuredResult(bad, []))
    with pytest.raises(CampaignError, match="budget step failed"):
        go(request="Launch a campaign with \u20ac5,000 for 1 week or 2 weeks", do_research=False)


@pytest.mark.parametrize(
    "kwargs",
    [{"budget_usd": 0}, {"budget_usd": -5}, {"duration_days": 0}, {"duration_days": 91},
     {"max_posts_per_platform": 0}, {"max_posts_per_platform": 11},
     {"post_hour": 24}, {"post_hour": -1}],
)
def test_bad_options_fail_before_any_model_call(env, kwargs):
    go, _, out = env
    provider = Scripted()
    with pytest.raises(CampaignError):
        go(provider, **kwargs)
    assert provider.calls == 0 and not (out / "copy_deck.md").exists()


@pytest.mark.parametrize("request_text", ["", "   ", "x" * 4001])
def test_bad_requests_are_rejected(env, request_text):
    _, queue, out = env
    client = ToolLLMClient(Scripted())
    with pytest.raises(CampaignError):
        run_campaign(client, request_text, output_dir=out, queue=queue)
