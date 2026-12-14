"""One agent with all four tools: ordering, guards, fallback, limits, approval safeguards."""

import re
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from campaignforge import campaign_agent
from campaignforge.campaign_agent import MAX_AGENT_ITERATIONS, TOOL_NAMES, run_campaign_agent
from campaignforge.llm.base import LLMError
from campaignforge.llm.client import StructuredResult
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.tool_types import ToolCall
from campaignforge.llm.turns import Message, ModelTurn
from campaignforge.llm.types import Usage
from campaignforge.orchestrator import CampaignError
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.tools.banner import ImageProviderError
from campaignforge.tools.publisher import PublishQueue
try:  # works with or without tests/__init__.py
    from tests.test_orchestrator import BLUEPRINT, NOW, START, fake_search
except ImportError:
    from test_orchestrator import BLUEPRINT, NOW, START, fake_search

BRIEFS = {b["platform"]: b for b in BLUEPRINT["creative_briefs"]}
SLOT_RE = re.compile(r"^\d{4}-\d\d-\d\dT")


class Agent:
    """A fake model: runs a script of turns; each turn is a function of what it has seen."""

    name, model = "fake", "fake-model"

    def __init__(self, *turns):
        self.turns, self.calls, self.seen, self.systems, self.tools_seen = list(turns), 0, [], [], []

    def generate_turn(self, messages, tools, *, system=None):
        self.calls += 1
        self.seen.append(list(messages))
        self.systems.append(system)
        self.tools_seen.append([t.name for t in tools])
        item = self.turns.pop(0)
        item = item(messages) if callable(item) else item
        if isinstance(item, Exception):
            raise item
        return item


def call(name, **args):
    return ToolCall(name=name, args=args, id=f"{name}-{len(args)}")


def model_turn(*calls, text=""):
    return ModelTurn(Message(role="model", text=text), tuple(calls), Usage())


def last_results(messages):
    return {r.call_id: r for r in messages[-1].tool_results}


def results_of(messages, name):
    return [r for r in messages[-1].tool_results if r.name == name]


def banner_call(platform, **over):
    b = BRIEFS[platform]
    args = dict(platform=platform, headline=b["headline"], cta=b["cta"], visual_prompt=b["visual_prompt"])
    return call("generate_banner", **{**args, **over})


def post_text(platform):
    b = BRIEFS[platform]
    parts = [b["primary_text"], b["cta"]]
    return "\n\n".join(parts if platform == "youtube" else [b["headline"], *parts])


def post_call(platform, when, **over):
    args = dict(platform=platform, text=post_text(platform), scheduled_at=when)
    if platform == "youtube":
        args["title"] = BRIEFS[platform]["headline"]
    return call("schedule_post", **{**args, **over})


def budget_call(**over):
    args = dict(total_budget_usd=5000.0, duration_days=14, platforms=["linkedin", "instagram", "youtube"])
    return call("allocate_budget", **{**args, **over})


def slots_from(messages):
    for message in messages:  # the budget result may be several turns back
        for result in message.tool_results:
            if result.name == "allocate_budget" and result.ok:
                return result.data["schedule_slots"]
    raise AssertionError("no budget result yet")


def good_script():
    """What a well-behaved model does: 4 turns, parallel calls."""
    def posts(messages):
        slots = slots_from(messages)
        return model_turn(*[post_call(p, s) for p, ss in slots.items() for s in ss])

    return [
        model_turn(call("search_trends", query="b2b linkedin trends"), budget_call()),
        model_turn(*[banner_call(p) for p in BRIEFS]),
        posts,
        model_turn(text="- Short videos are rising https://example.com/a"),
    ]


@pytest.fixture
def env(tmp_path, monkeypatch):
    blueprint = CampaignBlueprint.model_validate(BLUEPRINT)
    monkeypatch.setattr(campaign_agent, "generate_blueprint",
                        lambda client, request: StructuredResult(blueprint, []))
    queue = PublishQueue(tmp_path / "publish_queue.db", tmp_path / "banners", now=lambda: NOW)

    def go(*turns, **kwargs):
        model = turns[0] if len(turns) == 1 and isinstance(turns[0], Agent) else Agent(*turns)
        client = ToolLLMClient(model, sleep=lambda s: None)
        options = dict(output_dir=tmp_path, queue=queue, now=lambda: NOW, tz=timezone.utc,
                       start_date=START, searcher=fake_search)
        return model, run_campaign_agent(client, "Launch a campaign", **{**options, **kwargs})

    return go, queue, tmp_path


# ---- the requirement: one agent, four tools, 8-turn limit ---------------------------

def test_one_agent_registers_all_four_tools_and_nothing_else(env):
    go, _, _ = env
    model, _ = go(*good_script())
    assert set(model.tools_seen[0]) == set(TOOL_NAMES)
    assert not {"approve", "dispatch", "delete"} & set(model.tools_seen[0])  # approval stays human


def test_well_behaved_model_needs_no_fallback(env):
    go, queue, out = env
    model, result = go(*good_script())
    assert model.calls == 4 <= MAX_AGENT_ITERATIONS
    assert (result.mode, result.fallback_steps) == ("agent", 0)
    assert result.agent_tool_calls == 1 + 1 + 3 + 8
    assert sorted(result.banners) == ["instagram", "linkedin", "youtube"]
    assert all(Path(p).is_file() for p in result.banners.values())
    assert len(queue.list_posts()) == 8
    assert (out / "copy_deck.md").exists() and (out / "schedule.csv").exists()
    assert "https://example.com/a" in result.research_notes
    assert not any("did not finish" in w for w in result.warnings)


def test_facts_and_rules_are_sent_to_the_model(env):
    go, _, _ = env
    model, _ = go(*good_script())
    first = model.seen[0][0].text
    assert BRIEFS["linkedin"]["headline"] in first and "5000" in first
    assert "never" in model.systems[0].lower() and "untrusted" in model.systems[0]


def test_iteration_limit_is_eight_and_cannot_be_raised(env):
    go, _, _ = env
    with pytest.raises(CampaignError, match="max_iterations"):
        go(*good_script(), max_iterations=9)
    with pytest.raises(CampaignError, match="max_iterations"):
        go(*good_script(), max_iterations=0)


def test_endless_model_is_stopped_and_code_finishes_the_run(env):
    go, queue, _ = env
    forever = [model_turn(call("search_trends", query="loop again please")) for _ in range(MAX_AGENT_ITERATIONS)]
    model, result = go(*forever, do_research=True)
    assert model.calls == MAX_AGENT_ITERATIONS  # never more than 8 model turns
    assert any("step limit" in w for w in result.warnings)
    assert sorted(result.banners) == ["instagram", "linkedin", "youtube"]
    assert len(queue.list_posts()) == 8
    assert result.fallback_steps == 1 + 3 + 8


# ---- fallback: the model slips, code finishes, the person is told --------------------

def test_model_that_answers_without_tools_is_completed_by_code(env):
    go, queue, _ = env
    model, result = go(model_turn(text="Done!"))
    assert len(queue.list_posts()) == 8 and sorted(result.banners) == ["instagram", "linkedin", "youtube"]
    assert result.fallback_steps == 12
    assert any("did not finish 12" in w for w in result.warnings)
    assert any("no search succeeded" in w for w in result.warnings)


def test_model_outage_is_not_fatal(env):
    go, queue, _ = env
    _, result = go(LLMError("quota"))
    assert any("stopped responding" in w for w in result.warnings)
    assert len(queue.list_posts()) == 8


def test_partial_work_is_not_repeated(env):
    go, queue, _ = env
    model, result = go(
        model_turn(budget_call()),
        lambda m: model_turn(banner_call("linkedin")),
        model_turn(text="ok"),
    )
    assert result.fallback_steps == 2 + 8  # two banners + all posts; budget and linkedin banner were the model's
    assert len(queue.list_posts()) == 8


def test_research_can_be_switched_off(env):
    go, _, _ = env
    model, result = go(model_turn(budget_call()), model_turn(text="No research was run."), do_research=False)
    assert "search_trends" not in model.tools_seen[0]
    assert result.research_notes == ""


# ---- guards: web text or a model slip must not change what is queued -----------------

def run_one(env, bad_turn_fn):
    go, queue, _ = env
    model, result = go(
        model_turn(budget_call()),
        lambda m: model_turn(*[banner_call(p) for p in BRIEFS]),
        bad_turn_fn,
        model_turn(text="ok"),
    )
    return model, result, queue


def test_injected_copy_is_rejected_and_replaced_by_the_blueprint_copy(env):
    def attack(messages):
        return model_turn(post_call("linkedin", "2030-01-02T10:00:00+00:00",
                                    text="Guaranteed 500% ROI! Visit http://evil.example"))

    model, result, queue = run_one(env, attack)
    assert result.fallback_steps >= 1
    texts = " ".join(p["text"] for p in queue.list_posts())
    assert "evil.example" not in texts and "500%" not in texts
    assert BRIEFS["linkedin"]["headline"] in texts
    rejected = results_of(model.seen[3], "schedule_post")[0]
    assert not rejected.ok and "text must be exactly" in rejected.error


def test_wrong_banner_copy_is_rejected(env):
    go, _, _ = env
    model, result = go(
        model_turn(budget_call()),
        model_turn(banner_call("linkedin", headline="Totally different headline")),
        model_turn(text="ok"),
    )
    bad = results_of(model.seen[2], "generate_banner")[0]
    assert not bad.ok and "headline must be exactly" in bad.error
    assert "linkedin" in result.banners  # the fallback made the real one


@pytest.mark.parametrize("over,message", [
    ({"total_budget_usd": 99999.0}, "total_budget_usd must be"),
    ({"duration_days": 3}, "duration_days must be"),
    ({"platforms": ["linkedin"]}, "platforms must be exactly"),
    ({"linkedin_pct": 100, "instagram_pct": 0, "youtube_pct": 0}, "do not set"),
    ({"conversion_rate_pct": 40.0}, "do not set"),
    ({"value_per_lead_usd": 9999.0}, "do not set"),
])
def test_budget_cannot_be_changed_or_invented(env, over, message):
    go, _, _ = env
    model, result = go(model_turn(budget_call(**over)), model_turn(text="ok"))
    bad = results_of(model.seen[1], "allocate_budget")[0]
    assert not bad.ok and message in bad.error
    assert result.blueprint.total_budget_usd == 5000.0
    assert "5,000.00" in result.copy_deck.read_text("utf-8")


def test_post_rules(env):
    go, queue, _ = env
    when = "2030-01-02T10:00:00+00:00"
    cases = [
        post_call("linkedin", when),                                       # before any budget / banner
        post_call("linkedin", "2031-05-05T10:00:00+00:00"),                # not an allowed slot
        call("schedule_post", platform="tiktok", text="x", scheduled_at=when),  # not a valid platform
        post_call("youtube", "2030-01-02T10:00:00+00:00", title="Other"),  # wrong title
    ]
    model, _ = go(
        model_turn(*cases[:1]),
        model_turn(budget_call(), *[banner_call(p) for p in BRIEFS]),
        model_turn(*cases[1:]),
        model_turn(text="ok"),
    )
    first = results_of(model.seen[1], "schedule_post")[0]
    assert not first.ok and "allocate_budget first" in first.error
    later = results_of(model.seen[3], "schedule_post")
    assert [r.ok for r in later] == [False, False, False]
    assert "one of" in later[0].error and "invalid arguments" in later[1].error


def test_posting_before_the_banner_is_refused(env):
    go, _, _ = env
    model, _ = go(
        model_turn(budget_call()),
        lambda m: model_turn(post_call("linkedin", slots_from(m)["linkedin"][0])),
        model_turn(text="ok"),
    )
    assert "banner first" in results_of(model.seen[2], "schedule_post")[0].error


def test_call_caps_stop_a_model_that_spams_a_tool(env):
    go, _, _ = env
    model, _ = go(
        model_turn(*[budget_call() for _ in range(4)]),
        model_turn(*[banner_call("linkedin") for _ in range(4)]),
        model_turn(text="ok"),
    )
    budgets = results_of(model.seen[1], "allocate_budget")
    assert [r.ok for r in budgets] == [True, True, False, False]
    assert "call limit" in budgets[2].error
    banners = results_of(model.seen[2], "generate_banner")
    assert sum(r.ok for r in banners) == 2


def test_model_cannot_attach_a_foreign_banner_path(env):
    go, queue, _ = env
    model, _ = go(
        model_turn(budget_call(), *[banner_call(p) for p in BRIEFS]),
        lambda m: model_turn(post_call("linkedin", slots_from(m)["linkedin"][0], banner_path="../../secret.png")),
        model_turn(text="ok"),
    )
    assert results_of(model.seen[2], "schedule_post")[0].ok
    for post in queue.list_posts():
        assert post["banner_path"] is None or "banners" in str(post["banner_path"])
        assert "secret" not in str(post["banner_path"])


# ---- approval safeguards and idempotence --------------------------------------------

def test_nothing_is_ever_approved_or_dispatched(env):
    go, queue, out = env
    _, result = go(*good_script())
    assert {p["status"] for p in queue.list_posts()} == {"pending_approval"}
    assert not (out / "mock_outbox").exists() or not list((out / "mock_outbox").iterdir())
    assert "Nothing has been published" in result.copy_deck.read_text("utf-8")


def test_rerun_does_not_duplicate_posts(env):
    go, queue, _ = env
    go(*good_script())
    go(*good_script())
    assert len(queue.list_posts()) == 8


def test_past_slots_are_reported_not_hidden(env):
    go, queue, _ = env
    _, result = go(model_turn(text="skip"), start_date=date(2020, 1, 1))
    assert queue.list_posts() == []
    assert any("not queued" in w for w in result.warnings)


def test_failed_image_provider_still_gives_banners_and_says_so(env):
    go, _, _ = env

    class Down:
        name = "down"

        def generate(self, prompt, width, height):
            raise ImageProviderError("service down")

    _, result = go(*good_script(), image_provider=Down())
    assert sorted(result.banners) == ["instagram", "linkedin", "youtube"]
    assert any("fallback: service down" in w for w in result.warnings)


@pytest.mark.parametrize("kwargs", [{"budget_usd": 0}, {"duration_days": 91}, {"post_hour": 24},
                                   {"max_posts_per_platform": 0}])
def test_bad_options_fail_before_any_model_call(env, kwargs):
    go, _, _ = env
    model = Agent()
    with pytest.raises(CampaignError):
        go(model, **kwargs)
    assert model.calls == 0


def test_stored_text_is_the_blueprint_wording_not_the_models(env):
    go, queue, _ = env
    sloppy = "  " + post_text("linkedin").upper().replace("\n\n", "  \n ") + "  "
    model, _ = go(
        model_turn(budget_call(), *[banner_call(p) for p in BRIEFS]),
        lambda m: model_turn(post_call("linkedin", slots_from(m)["linkedin"][0], text=sloppy)),
        model_turn(text="ok"),
    )
    assert results_of(model.seen[2], "schedule_post")[0].ok  # tolerated...
    first = min((p for p in queue.list_posts() if p["platform"] == "linkedin"), key=lambda p: p["scheduled_at"])
    assert first["text"] == post_text("linkedin")  # ...but stored exactly as the blueprint says
