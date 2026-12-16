"""Pillar 4 end to end: the spec's multi-turn example through the real command lines.

Turn 1: run_campaign --session  (long-term rules saved earlier, in another "process")
Turn 2: revise "Make the LinkedIn tone more executive and regenerate the banner"
Turn 3: revise "Regenerate the YouTube thumbnail"
Fakes replace only the LLM and the embedding model; PDFs, FAISS, BM25, Pillow, SQLite are real.
"""
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from campaignforge import revise as revise_cli
from campaignforge import run_campaign as cli
from campaignforge.config import Settings
from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.memory.long_term import BrandMemory
from campaignforge.memory.rules import BrandRule
from campaignforge.memory.short_term import CampaignRef, ConversationMemory
from campaignforge.orchestrator import CampaignError
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex
from campaignforge.revise import parse_edit, revise_campaign
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.tools.publisher import PublishQueue

try:
    from tests.rag_fakes import FakeEmbedder, FakeGemini, writer_reply
except ImportError:
    from rag_fakes import FakeEmbedder, FakeGemini, writer_reply

REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
BLUEPRINT = {
    "campaign_name": "Zentrova launch", "objective": "lead_generation", "duration_days": 14,
    "total_budget_usd": 5000, "target_audience": {"persona": "Operations leaders", "industry": "B2B SaaS",
    "company_size": "50-500 employees", "pain_points": ["Manual work"]},
    "channel_split": {"youtube_pct": 30, "instagram_pct": 30, "linkedin_pct": 40},
    "creative_briefs": [
        {"platform": p, "headline": "Draft headline", "primary_text": "Draft text for the post.",
         "cta": "Book a demo", "visual_prompt": "Abstract navy gradient with soft light"}
        for p in ("linkedin", "instagram", "youtube")],
    "assumptions": [],
}


class ToneAwareWriter(FakeGemini):
    """Writes executive copy only when the session tone asks for it."""

    def __init__(self):
        super().__init__(blueprint=BLUEPRINT)
        self.payloads = []

    def stream(self, prompt, *, system=None, **kwargs):
        if "marketing strategist" in (system or ""):
            yield from super().stream(prompt, system=system, **kwargs)
            return
        payload = json.loads(prompt.split("\n\nYour previous")[0])
        self.payloads.append(payload)
        facts = [f["id"] for f in payload["facts"]]
        reply = writer_reply(facts[:2])
        for copy in reply["copies"]:
            if "executive" in payload.get("tone_by_platform", {}).get(copy["platform"], ""):
                if not getattr(self, "keep_headline", False):
                    copy["headline"] = "Make clearer decisions sooner"
                copy["body"] = ["Are decisions waiting on manual work?", "Book a demo today."]
        reply["copies"] = [c for c in reply["copies"] if c["platform"] in payload["platforms"]]
        yield StreamChunk(text=json.dumps(reply), usage=Usage())


@pytest.fixture
def world(tmp_path, monkeypatch):
    docs, index = tmp_path / "docs", tmp_path / "index.npz"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    model = ToneAwareWriter()
    settings = Settings(_env_file=None, gemini_api_key="key")
    for module in (cli, "campaignforge.llm.factory"):
        monkeypatch.setattr(module if module is cli else module + ".build_tool_provider",
                            *([ "build_tool_provider", lambda *a: model] if module is cli else [lambda *a: model]))
    monkeypatch.setattr(cli, "build_embedder", lambda *a: FakeEmbedder())
    monkeypatch.setattr("campaignforge.llm.factory.build_embedder", lambda *a: FakeEmbedder())
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("campaignforge.config.get_settings", lambda: settings)
    common = ["--docs", str(docs), "--rag-index", str(index), "--memory", str(tmp_path / "mem.db"),
              "--sessions-dir", str(tmp_path / "sessions")]
    out = tmp_path / "out"
    return SimpleNamespace(tmp=tmp_path, model=model, common=common, out=out,
                           queue=lambda: PublishQueue(out / "publish_queue.db", out / "banners"))


def posts_by_platform(queue):
    rows = {}
    for post in queue.list_posts():
        rows.setdefault(post["platform"], []).append(post)
    return rows


def test_spec_multi_turn_example_end_to_end(world, capsys):
    # long-term rules saved in an earlier "session" (separate store instance)
    early = BrandMemory(world.tmp / "mem.db")
    early.remember(BrandRule(key="accent_color", value="#22C55E", statement="Accent colour is #22C55E"))
    early.remember(BrandRule(key="no_emoji", platform="linkedin", value=True, statement="Never use emojis on LinkedIn"))
    early.remember(BrandRule(key="hook_seconds", platform="youtube", value=5,
                             statement="YouTube videos must open with a 5-second hook"))

    # turn 1: the campaign
    assert cli.main(["--mode", "pipeline", "--no-research", "--session", "launch1",
                     "--output-dir", str(world.out), *world.common, REQUEST]) == 0
    before = CampaignBlueprint.model_validate_json((world.out / "campaign_blueprint.json").read_text("utf-8"))
    old = {b.platform.value: b for b in before.creative_briefs}
    old_posts = posts_by_platform(world.queue())
    assert old["youtube"].primary_text.startswith("Hook (first 5 seconds): ")  # long-term rule
    report = json.loads((world.out / "grounding_report.json").read_text("utf-8"))
    assert any("[Brand memory #1]" in r for r in report["brand_rules_applied"])
    # approve one LinkedIn post and dispatch-proof another, to test both paths
    queue = world.queue()
    li = old_posts["linkedin"]
    queue.approve(li[0]["id"])

    # turn 2: the spec's example
    capsys.readouterr()
    assert revise_cli.main(["--session", "launch1", *world.common,
                            "Make the LinkedIn tone more executive and regenerate the banner"]) == 0
    out = capsys.readouterr().out
    assert "platforms=linkedin; copy=yes; banner=yes; tone='more executive'" in out
    after = CampaignBlueprint.model_validate_json((world.out / "campaign_blueprint.json").read_text("utf-8"))
    new = {b.platform.value: b for b in after.creative_briefs}
    assert new["linkedin"].headline == "Make clearer decisions sooner" != old["linkedin"].headline
    assert "[Product Fact Sheet, Page" in new["linkedin"].primary_text  # still cited
    for p in ("instagram", "youtube"):
        assert new[p] == old[p]  # untouched
    # only LinkedIn was rewritten, with the session tone and the change request as data
    last = world.model.payloads[-1]
    assert last["platforms"] == ["linkedin"]
    assert last["tone_by_platform"]["linkedin"] == "more executive"
    assert any("Make the LinkedIn tone more executive" in c for c in last["conversation_context"])
    # banner redrawn at the right size; posts updated in place and back to approval
    posts = posts_by_platform(world.queue())
    for post in posts["linkedin"]:
        assert post["text"].startswith("Make clearer decisions sooner")
        assert post["status"] == "pending_approval"  # the approved one needs approval again
        assert post["banner_path"] != li[0]["banner_path"]
        assert Image.open(post["banner_path"]).size == (1200, 628)
    assert [p["text"] for p in posts["instagram"]] == [p["text"] for p in old_posts["instagram"]]
    deck = (world.out / "copy_deck.md").read_text("utf-8")
    assert "Make clearer decisions sooner" in deck and "## Product claims" in deck
    # short-term memory holds the decision, tone and the exchange
    session = ConversationMemory("launch1", world.tmp / "sessions").state
    assert "linkedin tone: more executive" in session.decisions
    assert session.tone == {"linkedin": "more executive"}
    assert session.turns[-1].text.startswith("Revised linkedin: linkedin headline")

    # turn 3: banner only; copy untouched
    yt_before = posts_by_platform(world.queue())["youtube"]
    assert revise_cli.main(["--session", "launch1", *world.common, "Regenerate the YouTube thumbnail"]) == 0
    final = {b.platform.value: b for b in CampaignBlueprint.model_validate_json(
        (world.out / "campaign_blueprint.json").read_text("utf-8")).creative_briefs}
    assert final["youtube"] == new["youtube"] and final["linkedin"] == new["linkedin"]
    yt_after = posts_by_platform(world.queue())["youtube"]
    # placeholder backgrounds are deterministic: same inputs, same image, nothing to re-approve
    assert yt_after == yt_before
    out = capsys.readouterr().out
    assert "same image" in out and "Changed:" not in out.split("WARNING")[0].replace("Changed: No visible change.", "")
    assert Image.open(yt_after[0]["banner_path"]).size == (1280, 720)
    deck = (world.out / "copy_deck.md").read_text("utf-8")
    assert "[Product Fact Sheet, Page" in deck.split("## Product claims")[1]  # evidence kept
    assert "No product citations" not in deck and "## Brand guidelines applied" in deck
    assert "- Description: " in deck  # descriptions kept too

    # a real new background (FLUX-like provider) does count as a change
    class NewBackground:
        name = "flux"

        def generate(self, prompt, width, height):
            return Image.new("RGB", (width, height), (10, 20, 30))
    from campaignforge.revise import revise_campaign
    conv = ConversationMemory("launch1", world.tmp / "sessions")
    result = revise_campaign(world.model, conv, "Regenerate the YouTube thumbnail", grounder=None,
                             image_provider=NewBackground(), memory=BrandMemory(world.tmp / "mem.db"),
                             queue=world.queue())
    assert any(c.startswith("youtube banner redrawn") for c in result.changes)
    assert sorted(result.updated_posts) == sorted(p["id"] for p in yt_before)
    assert all(p["status"] == "pending_approval" for p in posts_by_platform(world.queue())["youtube"])


def test_banner_only_revision_keeps_the_saved_brand_colour(world):
    memory = BrandMemory(world.tmp / "mem.db")
    memory.remember(BrandRule(key="accent_color", value="#22C55E", statement="Accent colour is #22C55E"))
    assert cli.main(["--mode", "pipeline", "--no-research", "--session", "c1",
                     "--output-dir", str(world.out), *world.common, REQUEST]) == 0
    before = posts_by_platform(world.queue())["linkedin"]
    assert revise_cli.main(["--session", "c1", *world.common, "Regenerate the LinkedIn banner"]) == 0
    # same colour + same text + placeholder background = the same file, untouched posts
    assert posts_by_platform(world.queue())["linkedin"] == before


def test_display_paths_are_relative_to_the_working_folder(tmp_path, monkeypatch):
    from campaignforge.revise import _display
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs").mkdir()
    assert _display(str(tmp_path / "outputs" / "b.png")) == "outputs/b.png"
    assert _display("") == ""


def test_dispatched_posts_are_never_changed(world, capsys):
    assert cli.main(["--mode", "pipeline", "--no-research", "--session", "s2",
                     "--output-dir", str(world.out), *world.common, REQUEST]) == 0
    queue = world.queue()
    first = posts_by_platform(queue)["linkedin"][0]
    queue.approve(first["id"])
    import sqlite3
    with sqlite3.connect(world.out / "publish_queue.db") as db:  # as if the mock dispatch ran
        db.execute("UPDATE posts SET status='dispatched' WHERE id=?", (first["id"],))
    capsys.readouterr()
    assert revise_cli.main(["--session", "s2", *world.common, "Make the LinkedIn tone more executive"]) == 0
    assert f"post #{first['id']} was already dispatched" in capsys.readouterr().out
    kept = next(p for p in world.queue().list_posts() if p["id"] == first["id"])
    assert kept["text"] == first["text"] and kept["status"] == "dispatched"


def test_standing_instruction_is_saved_to_long_term_memory(world):
    assert cli.main(["--mode", "pipeline", "--no-research", "--session", "s3",
                     "--output-dir", str(world.out), *world.common, REQUEST]) == 0
    assert revise_cli.main(["--session", "s3", *world.common,
                            "From now on never use emojis on Instagram and rewrite the Instagram caption"]) == 0
    rules = BrandMemory(world.tmp / "mem.db").active()  # a new session sees it
    assert any(r.key == "no_emoji" and r.platform == "instagram" for r in rules)


def test_follow_up_run_in_session_keeps_claims_without_repeating_the_product(world):
    assert cli.main(["--mode", "pipeline", "--no-research", "--session", "s4",
                     "--output-dir", str(world.out), *world.common, REQUEST]) == 0
    assert cli.main(["--mode", "pipeline", "--no-research", "--session", "s4",
                     "--output-dir", str(world.tmp / "out2"), *world.common,
                     "Same campaign with a shorter LinkedIn post"]) == 0
    report = json.loads((world.tmp / "out2" / "grounding_report.json").read_text("utf-8"))
    assert any(report["claims_by_platform"].values())


# ---------- edit parsing and errors ----------
CAMPAIGN = ["linkedin", "instagram", "youtube"]


@pytest.mark.parametrize("text, platforms, copy, banner, tone", [
    ("Make the LinkedIn tone more executive and regenerate the banner", ["linkedin"], True, True, "more executive"),
    ("Regenerate the YouTube thumbnail", ["youtube"], False, True, ""),
    ("Shorter Instagram caption", ["instagram"], True, False, ""),
    ("Make it more formal", CAMPAIGN, True, False, "more formal"),
    ("New banners for LinkedIn and Instagram", ["linkedin", "instagram"], False, True, ""),
    ("make the tone a bit more confident on youtube", ["youtube"], True, False, "a bit more confident"),
])
def test_parse_edit(text, platforms, copy, banner, tone):
    plan = parse_edit(text, CAMPAIGN)
    assert (plan.platforms, plan.copy, plan.banner) == (platforms, copy, banner)
    assert set(plan.tone.values()) == ({tone} if tone else set())


@pytest.mark.parametrize("text, message", [
    ("", "empty"), ("Do something nice", "say what to change"),
    ("Regenerate the TikTok banner for youtube and instagram", None),
])
def test_parse_edit_errors(text, message):
    if message is None:
        assert parse_edit(text, CAMPAIGN).platforms == ["instagram", "youtube"]
        return
    with pytest.raises(CampaignError, match=message):
        parse_edit(text, CAMPAIGN)


def test_platform_not_in_campaign_is_an_error():
    with pytest.raises(CampaignError, match="youtube is not in this campaign"):
        parse_edit("New YouTube banner", ["linkedin"])


def test_model_reads_unusual_wording_when_patterns_fail():
    class Client:
        def generate_structured(self, prompt, schema, **kwargs):
            return SimpleNamespace(parsed=schema(platforms=["linkedin"], copy_change=True,
                                                 banner_change=False, tone="punchier"))
    plan = parse_edit("Give the LinkedIn one more oomph", CAMPAIGN, Client())
    assert plan.copy and plan.tone == {"linkedin": "punchier"} and plan.notes


def test_revise_needs_a_campaign_and_its_files(tmp_path):
    conv = ConversationMemory("empty", tmp_path)
    with pytest.raises(CampaignError, match="no campaign yet"):
        revise_campaign(None, conv, "New banner", grounder=None)
    conv.set_campaign(CampaignRef(request="x", output_dir=str(tmp_path / "gone"), platforms=["linkedin"]))
    with pytest.raises(CampaignError, match="cannot read"):
        revise_campaign(None, conv, "New banner", grounder=None)


def test_revise_cli_errors_are_one_line(world, capsys):
    assert revise_cli.main(["--session", "nothing", *world.common, "New banner"]) == 1
    assert "no campaign yet" in capsys.readouterr().err
    assert revise_cli.main(["--session", "../bad", *world.common, "New banner"]) == 1


def test_explicit_decisions_survive_summary_compaction(tmp_path):
    class Forgetful:
        def generate_structured(self, prompt, schema, **kwargs):
            return SimpleNamespace(parsed=schema(summary="short", decisions=["Something else"]))
    conv = ConversationMemory("c", tmp_path, client=Forgetful(), keep_last=1, budget_chars=200)
    conv.decide("linkedin tone: more executive")
    for i in range(4):
        conv.add("user", f"turn {i} " + "x" * 120)
    assert conv.state.decisions[:1] == ["linkedin tone: more executive"]
    assert "Something else" in conv.state.decisions


def test_rejected_tone_wording_is_reported_not_passed_off_as_a_change(world, capsys):
    """Pillar 3's copy gate still rules: wording outside it is reported, never published."""
    class Strict(ToneAwareWriter):
        def stream(self, prompt, *, system=None, **kwargs):
            for chunk in super().stream(prompt, system=system, **kwargs):
                yield StreamChunk(text=chunk.text.replace("Make clearer decisions sooner",
                                                          "Lead with clearer decisions"), usage=Usage())
    strict = Strict()
    import campaignforge.llm.factory as factory
    factory.build_tool_provider = lambda *a: strict
    cli.build_tool_provider = lambda *a: strict
    assert cli.main(["--mode", "pipeline", "--no-research", "--session", "s5", "--copy-mode", "strict",
                     "--output-dir", str(world.out), *world.common, REQUEST]) == 0
    capsys.readouterr()
    assert revise_cli.main(["--session", "s5", "--copy-mode", "strict", *world.common,
                            "Make the LinkedIn tone more executive"]) == 0
    out = capsys.readouterr().out
    assert "failed the copy checks" in out and "Lead with clearer decisions" in out
    deck = (world.out / "copy_deck.md").read_text("utf-8")
    linkedin = deck.split("### Linkedin")[1].split("###")[0].split("## ")[0]
    assert "Lead with clearer decisions" not in linkedin  # never in the copy to publish
    assert all("Lead with" not in p["text"] for p in world.queue().list_posts())


def test_next_step_hint_points_at_this_runs_queue(world, capsys):
    from pathlib import Path
    from campaignforge.run_campaign import review_command
    assert review_command(Path("outputs")) == "python -m campaignforge.review"
    assert review_command(Path("outputs/demo2")).endswith("--output-dir " + str(Path("outputs/demo2")))
    assert cli.main(["--mode", "pipeline", "--no-research", "--session", "h1",
                     "--output-dir", str(world.out), *world.common, REQUEST]) == 0
    assert f"review --output-dir {world.out}" in capsys.readouterr().out
    assert revise_cli.main(["--session", "h1", *world.common, "Regenerate the YouTube thumbnail"]) == 0
    out = capsys.readouterr().out
    assert f"review --output-dir {world.out}" in out and "(no posts changed)" in out


def test_rewrite_that_keeps_the_headline_reports_the_new_text_and_telemetry(world, capsys):
    """outputs\\wk1check: the writer kept the headline and rewrote the text, and revise
    reported "linkedin headline: 'X' -> 'X'" with no telemetry."""
    assert cli.main(["--mode", "pipeline", "--no-research", "--session", "keep1",
                     "--output-dir", str(world.out), *world.common, REQUEST]) == 0
    old = {b.platform.value: b for b in CampaignBlueprint.model_validate_json(
        (world.out / "campaign_blueprint.json").read_text("utf-8")).creative_briefs}["linkedin"]
    world.model.keep_headline = True
    calls_before = len(world.model.payloads)
    capsys.readouterr()
    assert revise_cli.main(["--session", "keep1", *world.common, "Make the LinkedIn tone more executive"]) == 0
    out = capsys.readouterr().out
    new = {b.platform.value: b for b in CampaignBlueprint.model_validate_json(
        (world.out / "campaign_blueprint.json").read_text("utf-8")).creative_briefs}["linkedin"]
    writer_calls = len(world.model.payloads) - calls_before
    assert writer_calls >= 1                                     # the writer was called (+1 fix retry)
    assert new.headline == old.headline and new.primary_text != old.primary_text
    assert "Are decisions waiting on manual work?" in new.primary_text
    assert "Changed: linkedin post text rewritten" in out and f"headline kept: {old.headline!r}" in out
    assert f"headline: {old.headline!r} -> {old.headline!r}" not in out
    assert "--- telemetry ---" in out and f"LLM calls      : {writer_calls}\n" in out  # parse_edit used no LLM
