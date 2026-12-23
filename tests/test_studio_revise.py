"""Revising a studio run: `studio run --session s1`, then a change request.

The bug: `campaignforge.revise` on a studio folder rewrote the copy but left kit.zip,
state.json and critique_report.json as they were, dropped the studio sections from
copy_deck.md and never called the critic. The commands are the real ones; only the LLM and the
embedding model are fakes (PDFs, FAISS, Pillow, SQLite and the copy checks are real).
"""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaignforge import revise as plain_revise
from campaignforge.config import Settings
from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.memory.short_term import ConversationMemory
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex
from campaignforge.schemas.blueprint import CampaignBlueprint, Platform
from campaignforge.studio import cli as studio_cli
from campaignforge.studio.graph import strip_unsupported
from campaignforge.studio.state import CampaignState
from campaignforge.tools.publisher import PublishQueue
from tests.conftest import VALID_BLUEPRINT
from tests.rag_fakes import FakeEmbedder, FakeGemini, writer_reply
from tests.test_studio_graph import FakeCritic

REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
CHANGE = "Make the LinkedIn tone more executive and regenerate the banner"
NEW_HEADLINE = "Make clearer decisions sooner"
STUDIO_SECTIONS = ("## Campaign plan (Campaign Planner)", "## Platform deliverables",
                   "## Creative & brand critique", "### Score history")


class StudioModel(FakeGemini):
    """One fake for every LLM role. The writer changes LinkedIn only when the session tone asks
    for executive copy; the critic is the scripted FakeCritic."""

    def __init__(self):
        super().__init__()
        self.critic, self.payloads = FakeCritic(), []

    def stream(self, prompt, *, system=None, **kwargs):
        if "QA reviewer" in (system or ""):
            yield from self.critic.stream(prompt)
            return
        if "marketing strategist" in (system or ""):
            yield from super().stream(prompt, system=system, **kwargs)
            return
        payload = json.loads(prompt.split("\n\nYour previous")[0])
        self.payloads.append(payload)
        reply = writer_reply([f["id"] for f in payload["facts"]][:2])
        for copy in reply["copies"]:
            if "executive" in payload.get("tone_by_platform", {}).get(copy["platform"], ""):
                copy["headline"] = NEW_HEADLINE
                copy["body"] = ["Are decisions waiting on manual work?", "See how your week could look."]
        reply["copies"] = [c for c in reply["copies"] if c["platform"] in payload["platforms"]]
        yield StreamChunk(text=json.dumps(reply), usage=Usage())


@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    root = tmp_path_factory.mktemp("brand")
    write_samples(root / "docs")
    HybridIndex.build(load_folder(root / "docs"), FakeEmbedder()).save(root / "index.npz")
    return root / "docs", root / "index.npz"


@pytest.fixture
def world(tmp_path, brand, monkeypatch):
    model = StudioModel()
    settings = Settings(_env_file=None, gemini_api_key="key", campaignforge_logo="")
    monkeypatch.setattr(studio_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(studio_cli, "build_tool_provider", lambda *a: model)
    monkeypatch.setattr(studio_cli, "build_embedder", lambda *a: FakeEmbedder())
    monkeypatch.setattr("campaignforge.config.get_settings", lambda: settings)
    monkeypatch.setattr("campaignforge.llm.factory.build_tool_provider", lambda *a: model)
    monkeypatch.setattr("campaignforge.llm.factory.build_embedder", lambda *a: FakeEmbedder())
    out, sessions = tmp_path / "out", tmp_path / "sessions"
    common = ["--docs", str(brand[0]), "--rag-index", str(brand[1]), "--no-memory",
              "--session", "s1", "--sessions-dir", str(sessions)]

    def run(*extra):
        assert studio_cli.main(["run", "--no-research", "--output-dir", str(out), *common, *extra, REQUEST]) == 0
        return load(out)

    return SimpleNamespace(
        model=model, out=out, sessions=sessions, run=run,
        plain=lambda text: plain_revise.main([*common, text]),
        revise=lambda text, *extra: studio_cli.main(["revise", *common, *extra, text]),
        queue=PublishQueue(out / "publish_queue.db", out / "banners"),
        session=lambda: ConversationMemory("s1", sessions).state)


def load(out: Path) -> CampaignState:
    return CampaignState.model_validate_json((out / "state.json").read_text("utf-8"))


def read_json(path: Path):
    return json.loads(path.read_text("utf-8"))


def kit(out: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(out / "kit.zip") as z:
        return {name: z.read(name) for name in z.namelist()}


def headline(state: CampaignState, platform: str) -> str:
    return next(b.headline for b in state.blueprint.creative_briefs if b.platform.value == platform)


# ---------- the four symptoms ------------------------------------------------------------
def test_kit_zip_has_the_revised_copy_and_banner(world):
    world.run()
    before = kit(world.out)
    assert world.revise(CHANGE) == 0
    after = kit(world.out)
    assert NEW_HEADLINE in after["copy_deck.md"].decode("utf-8")
    assert after["copy_deck.md"] == (world.out / "copy_deck.md").read_bytes()
    new = {n for n in after if n.startswith("banners/linkedin")}
    assert len(new) == 1 and not new & set(before)
    posted = {Path(p["banner_path"]).name for p in world.queue.list_posts() if p["platform"] == "linkedin"}
    assert new == {f"banners/{name}" for name in posted}


def test_the_deck_keeps_the_studio_sections(world):
    world.run()
    assert world.revise(CHANGE) == 0
    deck = (world.out / "copy_deck.md").read_text("utf-8")
    assert NEW_HEADLINE in deck
    assert [s for s in STUDIO_SECTIONS if s not in deck] == []


def test_the_critic_scores_only_the_revised_platform(world):
    world.run()
    assert world.model.critic.calls == 1
    assert world.revise(CHANGE) == 0
    assert world.model.critic.platforms[1:] == [["linkedin"]]


def test_state_and_critique_report_describe_the_revision(world):
    old = world.run()
    assert world.revise(CHANGE) == 0
    state, report = load(world.out), read_json(world.out / "critique_report.json")
    assert headline(state, "linkedin") == NEW_HEADLINE != headline(old, "linkedin")
    assert state.blueprint.model_dump(mode="json") == read_json(world.out / "campaign_blueprint.json")
    assert state.banners["linkedin"] != old.banners["linkedin"] and state.banners["linkedin"].is_file()
    assert len(report["history"]) == 4 and report["history"][-1]["platform"] == "linkedin"
    assert report["critiques"]["linkedin"] == state.critiques["linkedin"].model_dump(mode="json")


# ---------- untouched platforms ----------------------------------------------------------
def test_untouched_platforms_stay_byte_identical(world):
    old = world.run()
    kit_before, posts_before = kit(world.out), world.queue.list_posts()
    schedule = (world.out / "schedule.csv").read_bytes()
    raw_before = read_json(world.out / "state.json")
    assert world.revise(CHANGE) == 0
    raw, kit_after = read_json(world.out / "state.json"), kit(world.out)
    for p in ("instagram", "youtube"):
        for part in ("banners", "banner_logos", "deliverables", "critiques"):
            assert json.dumps(raw[part][p]) == json.dumps(raw_before[part][p])
        for part in ("cited_lines_by_platform", "claims_by_platform", "descriptions_by_platform"):
            assert json.dumps(raw["grounding"][part][p]) == json.dumps(raw_before["grounding"][part][p])
        name = f"banners/{old.banners[p].name}"
        assert kit_after[name] == kit_before[name]

    def others(items):
        return [json.dumps(i) for i in items if i["platform"] != "linkedin"]
    assert others(raw["blueprint"]["creative_briefs"]) == others(raw_before["blueprint"]["creative_briefs"])
    assert others(world.queue.list_posts()) == others(posts_before)
    assert (world.out / "schedule.csv").read_bytes() == schedule == kit_after["schedule.csv"]


def test_the_writer_gets_the_studio_guidance_and_only_the_named_platform(world):
    world.run()
    assert world.revise(CHANGE) == 0
    last = world.model.payloads[-1]
    context = " ".join(last["conversation_context"])
    assert last["platforms"] == ["linkedin"]
    assert "LinkedIn format:" in context and "Instagram format:" not in context
    assert "Headlines already used on the other platforms" in context


# ---------- approval ---------------------------------------------------------------------
def linkedin_posts(world):
    return [p for p in world.queue.list_posts() if p["platform"] == "linkedin"]


def fail_linkedin(world):
    world.model.critic.policy = lambda platform, call: 5 if platform == "linkedin" else 10


def test_a_passing_revision_needs_approval_again_and_can_be_approved(world):
    world.run()
    world.queue.approve(linkedin_posts(world)[0]["id"])
    assert world.revise(CHANGE) == 0
    posts = linkedin_posts(world)
    assert {p["status"] for p in posts} == {"pending_approval"}
    assert all(p["text"].startswith(NEW_HEADLINE) for p in posts)
    world.queue.approve(posts[0]["id"])


def test_a_failing_revision_is_marked_needs_review_and_cannot_be_approved(world, capsys):
    from campaignforge import review
    world.run()
    world.queue.approve(linkedin_posts(world)[0]["id"])   # an earlier approval is withdrawn too
    fail_linkedin(world)
    capsys.readouterr()
    assert world.revise(CHANGE) == 0
    assert "NEEDS HUMAN REVIEW" in capsys.readouterr().out
    posts = linkedin_posts(world)
    assert posts and {p["status"] for p in posts} == {"needs_review"}
    for post in posts:
        assert review.main(["--output-dir", str(world.out), "approve", str(post["id"])]) == 1
    assert "needs review" in capsys.readouterr().out
    assert world.queue.dispatch_approved(include_future=True)["dispatched"] == []
    state, report = load(world.out), read_json(world.out / "critique_report.json")
    assert state.needs_review == ["linkedin"] == report["needs_review"]
    assert not {p["id"] for p in posts} & set(state.queued_post_ids)
    deck = kit(world.out)["copy_deck.md"].decode("utf-8")
    assert "### Needs human review: linkedin" in deck and "posts are held" in deck and "[needs_review]" in deck


def test_a_later_passing_revision_releases_the_held_posts(world):
    world.run()
    fail_linkedin(world)
    assert world.revise(CHANGE) == 0
    ids = [p["id"] for p in linkedin_posts(world)]
    world.model.critic.policy = lambda platform, call: 10
    assert world.revise("Make the LinkedIn tone more casual") == 0
    assert [(p["id"], p["status"]) for p in linkedin_posts(world)] == [(i, "pending_approval") for i in ids]
    state = load(world.out)
    assert state.needs_review == [] and set(ids) <= set(state.queued_post_ids)
    assert not [w for w in state.warnings if w.startswith("linkedin: needs human review")]


def test_a_platform_that_was_never_queued_is_queued_once_it_passes(world):
    fail_linkedin(world)
    first = world.run("--max-rounds", "0")
    assert first.needs_review == ["linkedin"] and linkedin_posts(world) == []
    world.model.critic.policy = lambda platform, call: 10
    assert world.revise(CHANGE) == 0
    posts = linkedin_posts(world)
    assert len(posts) == 3 and {p["status"] for p in posts} == {"pending_approval"}
    assert {p["id"] for p in posts} <= set(world.session().campaign.post_ids)   # the next revise finds them
    assert load(world.out).needs_review == []


def test_a_dispatched_post_is_never_changed(world):
    world.run()
    sent = linkedin_posts(world)[0]["id"]
    world.queue.approve(sent)
    world.queue.dispatch_approved(include_future=True)
    row = next(p for p in linkedin_posts(world) if p["id"] == sent)
    fail_linkedin(world)
    assert world.revise(CHANGE) == 0
    assert next(p for p in linkedin_posts(world) if p["id"] == sent) == row


# ---------- failures ---------------------------------------------------------------------
def snapshot(out: Path) -> dict[str, bytes]:
    names = ("copy_deck.md", "campaign_blueprint.json", "grounding_report.json", "critique_report.json",
             "kit.zip", "state.json", "schedule.csv")
    return {n: (out / n).read_bytes() for n in names}


def test_an_unscored_revision_is_held(world):
    world.run()
    world.model.critic.raw = "not json"
    assert world.revise(CHANGE) == 0
    assert {p["status"] for p in linkedin_posts(world)} == {"needs_review"}
    assert load(world.out).critiques["linkedin"].error


def test_an_interruption_in_the_critic_leaves_the_posts_held_and_can_be_repeated(world, monkeypatch):
    world.run()
    before = snapshot(world.out)

    def interrupted(prompt, **kwargs):
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(world.model.critic, "stream", interrupted)
        with pytest.raises(KeyboardInterrupt):
            world.revise(CHANGE)
    assert snapshot(world.out) == before
    assert {p["status"] for p in linkedin_posts(world)} == {"needs_review"}
    assert world.revise(CHANGE) == 0
    assert {p["status"] for p in linkedin_posts(world)} == {"pending_approval"}
    assert headline(load(world.out), "linkedin") == NEW_HEADLINE


def test_a_locked_kit_puts_the_old_files_back_and_can_be_repeated(world, monkeypatch, capsys):
    """Windows: kit.zip open in another program."""
    world.run()
    before = snapshot(world.out)

    def locked(*args):
        raise PermissionError("kit.zip is in use")
    with monkeypatch.context() as m:
        m.setattr("campaignforge.studio.graph.write_kit", locked)
        assert world.revise(CHANGE) == 1
    assert "kit.zip is in use" in capsys.readouterr().err
    assert snapshot(world.out) == before
    assert {p["status"] for p in linkedin_posts(world)} == {"needs_review"}
    assert world.revise(CHANGE) == 0
    assert NEW_HEADLINE in kit(world.out)["copy_deck.md"].decode("utf-8")


def test_a_failed_redraw_does_not_ship_a_banner_with_the_old_headline(world, monkeypatch):
    old = world.run()

    def broken(*args, **kwargs):
        raise OSError("disk")
    monkeypatch.setattr("campaignforge.tools.banner.Image.Image.save", broken)
    assert world.revise("Make the LinkedIn tone more executive") == 0
    state = load(world.out)
    assert "linkedin" not in state.banners and "dims" in state.critiques["linkedin"].hard_failures
    assert f"banners/{old.banners['linkedin'].name}" not in kit(world.out)
    assert {p["status"] for p in linkedin_posts(world)} == {"needs_review"}


def test_a_revision_that_changes_nothing_touches_nothing(world, capsys):
    world.run()
    before, posts, calls = snapshot(world.out), world.queue.list_posts(), world.model.critic.calls
    assert world.revise("Regenerate the YouTube thumbnail") == 0   # placeholder: the same image
    assert snapshot(world.out) == before and world.queue.list_posts() == posts
    assert world.model.critic.calls == calls
    assert "No visible change" in capsys.readouterr().out


# ---------- the plain command ------------------------------------------------------------
def test_plain_revise_refuses_a_studio_folder_and_names_the_command(world, capsys):
    world.run()
    before, posts, session = snapshot(world.out), world.queue.list_posts(), world.session()
    writes = len(world.model.payloads)
    assert world.plain(CHANGE) == 1
    assert "python -m campaignforge.studio revise --session s1" in capsys.readouterr().err
    assert snapshot(world.out) == before and world.queue.list_posts() == posts
    assert world.session() == session and len(world.model.payloads) == writes


def test_studio_revise_refuses_a_plain_folder(world, capsys):
    world.run()
    (world.out / "state.json").unlink()
    assert world.revise(CHANGE) == 1
    assert "use python -m campaignforge.revise" in capsys.readouterr().err


def test_a_folder_the_old_command_already_broke_is_refused(world, capsys):
    world.run()
    path = world.out / "campaign_blueprint.json"
    path.write_text(path.read_text("utf-8").replace("Rethink your team handoffs", "Changed elsewhere"), "utf-8")
    assert world.revise(CHANGE) == 1
    assert "disagree" in capsys.readouterr().err


def test_unknown_session_is_an_error(world, capsys):
    assert world.revise(CHANGE) == 1
    assert "no campaign yet" in capsys.readouterr().err


def test_plain_revise_does_not_load_the_studio():
    code = ("import sys, campaignforge.revise; "
            "sys.exit(any(m.startswith(('langgraph', 'campaignforge.studio')) for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_strip_unsupported_leaves_other_platforms_image_prompts_alone():
    data = json.loads(json.dumps(VALID_BLUEPRINT))
    for b in data["creative_briefs"]:
        b["visual_prompt"] = "A person recording audio at a desk"
    blueprint = CampaignBlueprint.model_validate(data)
    clean, _ = strip_unsupported(blueprint, ["audio"], {}, only=[Platform.LINKEDIN])
    prompts = {b.platform.value: b.visual_prompt for b in clean.creative_briefs}
    assert "audio" not in prompts["linkedin"]
    assert prompts["instagram"] == prompts["youtube"] == "A person recording audio at a desk"
