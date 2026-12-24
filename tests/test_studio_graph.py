"""Week 2 step 3 (Pillar 5): route(), the LangGraph loop, formats and the studio CLI.

Fake Gemini writer + real sample PDFs, BM25/FAISS index, copy checker, banner tool, budget
allocator and publish queue; the critic is a scripted fake. No network.
"""
from __future__ import annotations

import json
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from campaignforge.rag.errors import RagError
from campaignforge.llm.client import LLMClient
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.memory.long_term import BrandMemory
from campaignforge.memory.rules import BrandRule
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex
from campaignforge.schemas.blueprint import CampaignBlueprint, Platform
from campaignforge.studio import cli as studio_cli
from campaignforge.studio import formats
from campaignforge.studio import graph as graph_mod
from campaignforge.studio.graph import (MAX_ATTEMPTS, NEEDS_REVIEW, StudioDeps, decide, make_plan, route,
                                        run_studio)
from campaignforge.studio.state import AssetCritique, CampaignState, NodeName, RunConfig
from campaignforge.tools.banner import ImageProviderError
from campaignforge.tools.publisher import PublishQueue

try:
    from tests.conftest import VALID_BLUEPRINT
    from tests.rag_fakes import FakeEmbedder, FakeGemini
except ImportError:  # pragma: no cover
    from conftest import VALID_BLUEPRINT
    from rag_fakes import FakeEmbedder, FakeGemini

NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
D = NodeName


# ---------- fakes ------------------------------------------------------------------------
class FakeCritic:
    """Scores whatever platforms the critic prompt lists. `policy(platform, call) -> total`."""
    name, model = "fake", "critic"

    def __init__(self, policy=lambda platform, call: 10, raw=None):
        self.policy, self.raw, self.calls, self.platforms = policy, raw, 0, []

    def stream(self, prompt, **kwargs):
        self.calls += 1
        if self.raw is not None:
            yield StreamChunk(text=self.raw, usage=Usage())
            return
        data = json.loads(prompt.split("<campaign>\n")[1].split("\n</campaign>")[0])
        names = [a["platform"] for a in data["assets"]]
        self.platforms.append(names)
        rows = []
        for name in names:
            total = self.policy(name, self.calls)
            low = 10 - total
            row = {"platform": name, "brand_tone": 2, "platform_fit": 2 - min(2, low),
                   "visual_text_alignment": 2, "cta_strength": 2 - min(2, max(0, low - 2)),
                   "audience_relevance": 2 - min(2, max(0, low - 4)), "fixes": []}
            if total < 8:
                row["fixes"] = [f"Change the {name} headline to 'Stop chasing status updates'."]
            rows.append(row)
        yield StreamChunk(text=json.dumps({"critiques": rows}), usage=Usage())


class CountingWriter(FakeGemini):
    """FakeGemini that records which platforms each copy-writer call was asked for."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.writer_platforms = []

    def stream(self, prompt, *, system=None, **kwargs):
        if "marketing strategist" not in (system or ""):
            payload = json.loads(prompt.split("\n\nYour previous")[0])
            self.writer_platforms.append(sorted(payload["platforms"]))
        yield from super().stream(prompt, system=system, **kwargs)


class FlakyGrounder(BrandGrounder):
    """A grounder whose ground() raises for the first `failures` calls (e.g. the index is
    unreadable); Week 1's writer itself never raises, it falls back to safe copy."""

    def __init__(self, *args, failures=0, **kw):
        super().__init__(*args, **kw)
        self.failures = failures

    def ground(self, *args, **kw):
        if self.failures > 0:
            self.failures -= 1
            raise RagError("index unreadable")
        return super().ground(*args, **kw)


@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    root = tmp_path_factory.mktemp("brand")
    docs, index = root / "docs", root / "index.npz"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    return docs, index


def studio(tmp_path, brand, *, critic=None, writer=None, images=None, max_rounds=2, memory=None,
           research=False, copy_mode="cited", ground_failures=0):
    docs, index = brand
    out = tmp_path / "out"
    writer = writer or CountingWriter()
    critic = critic or FakeCritic()
    deps = StudioDeps(
        client=ToolLLMClient(writer, sleep=lambda s: None),
        grounder=FlakyGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode=copy_mode, memory=memory,
                               failures=ground_failures),
        critic_llm=LLMClient(critic, max_retries=0, sleep=lambda s: None),
        image_provider=images, memory=memory,
        queue=PublishQueue(out / "q.db", out / "banners", now=lambda: NOW),
        searcher=lambda q, n, t: [{"title": "t", "href": "https://example.com/a", "body": "b"}],
        now=lambda: NOW, tz=timezone.utc, start_date=date(2030, 1, 2))
    config = RunConfig(request=REQUEST, output_dir=out, max_revision_rounds=max_rounds,
                       do_research=research, copy_mode=copy_mode)
    state = run_studio(config, deps)
    return state, out, writer, critic, deps


# ---------- route() table ----------------------------------------------------------------
def bare(**kw):
    base = dict(config=RunConfig(request="x", output_dir=Path("o")))
    base.update(kw)
    return CampaignState(**base)


BP = CampaignBlueprint.model_validate(VALID_BLUEPRINT)
STAGED = dict(blueprint=BP, copy_round=0, research_done=True, design_round=0, qa_round=0)


@pytest.mark.parametrize("fields, expected", [
    ({}, D.DIRECTOR),                                                         # plan first
    ({"attempts": {"director:0": MAX_ATTEMPTS}}, None),                       # no blueprint: give up
    ({"blueprint": BP}, D.RESEARCHER),                                        # its findings shape the copy
    ({"blueprint": BP, "research_done": True}, D.COPYWRITER),
    ({"blueprint": BP, "copy_round": 0, "research_done": True}, D.DESIGNER),
    ({**STAGED, "qa_round": -1}, D.STRATEGIST_QA),
    (STAGED, D.ASSEMBLE),                                                     # all passed
    ({**STAGED, "revise_targets": [LI]}, D.COPYWRITER),                       # revise
    ({**STAGED, "revise_targets": [LI], "revision_round": 2, "copy_round": 2, "design_round": 2,
      "qa_round": 2}, D.ASSEMBLE),                                            # out of rounds
    ({**STAGED, "done": True}, None),
    ({"blueprint": BP, "research_done": True, "attempts": {"copywriter:0": MAX_ATTEMPTS}}, D.ASSEMBLE),
    ({**STAGED, "design_round": -1, "qa_round": -1, "attempts": {"designer:0": MAX_ATTEMPTS}},
     D.STRATEGIST_QA),                                                        # degrade past design
    ({**STAGED, "qa_round": -1, "attempts": {"strategist_qa:0": MAX_ATTEMPTS}}, D.ASSEMBLE),
])
def test_route_table(fields, expected):
    assert route(bare(**fields)) == expected


def test_revision_increments_the_round():
    node, updates = decide(bare(**STAGED, revise_targets=[IG]))
    assert node == D.COPYWRITER and updates == {"revision_round": 1}


def test_zero_rounds_never_revises():
    state = bare(**STAGED, revise_targets=[LI], config=RunConfig(request="x", output_dir=Path("o"),
                                                                   max_revision_rounds=0))
    assert route(state) == D.ASSEMBLE


def test_research_exhausted_is_skipped():
    node, updates = decide(bare(blueprint=BP, attempts={"researcher:0": MAX_ATTEMPTS}))
    assert node == D.COPYWRITER and updates == {"research_done": True}


def test_plan_lists_every_step_and_format():
    steps = make_plan(BP, RunConfig(request="x", output_dir=Path("o")))
    assert [s.step for s in steps] == ["Research", "Copywriting", "Visual assets", "Media-buying schedule",
                                       "Critique and revise", "Assemble"]
    assert "Instagram carousel" in steps[1].detail and "30s ad script" in steps[1].detail
    assert "1080x1080" in steps[2].detail and "below 8" in steps[4].detail


# ---------- the loop, end to end ---------------------------------------------------------
def test_all_pass_needs_no_revision_and_ships_a_full_kit(tmp_path, brand):
    state, out, writer, critic, _ = studio(tmp_path, brand)
    assert state.done and state.errors == [] and state.revision_round == 0
    assert all(c.passed and c.score == (9 if c.fixes else 10) for c in state.critiques.values())
    assert critic.calls == 1 and critic.platforms == [["linkedin", "instagram", "youtube"]]
    assert set(state.banners) == {LI, IG, YT} and all(p.is_file() for p in state.banners.values())
    names = zipfile.ZipFile(out / "kit.zip").namelist()
    assert sorted(n for n in names if not n.startswith("banners/")) == ["copy_deck.md", "schedule.csv"]
    assert len([n for n in names if n.startswith("banners/")]) == 3
    assert {d.format for d in state.deliverables.values()} == {"thought_leadership_post", "carousel",
                                                               "video_script_30s"}
    assert state.queued_post_ids and state.needs_review == []
    deck = (out / "copy_deck.md").read_text("utf-8")
    for heading in ("## Campaign plan", "### Instagram carousel", "### YouTube 30-second ad script",
                    "## Creative & brand critique", "[Product Fact Sheet, Page"):
        assert heading in deck
    # Week 1 files are still written, so `revise` and `review` work on a studio run.
    for name in ("campaign_blueprint.json", "grounding_report.json", "critique_report.json", "state.json"):
        assert (out / name).is_file()
    saved = CampaignState.model_validate_json((out / "state.json").read_text("utf-8"))
    assert saved.done and saved.critiques == state.critiques
    assert [e.node for e in state.events if e.status == "done"][:2] == [D.DIRECTOR, D.COPYWRITER]


def test_failing_linkedin_is_rewritten_alone_then_passes(tmp_path, brand):
    critic = FakeCritic(lambda platform, call: 6 if (platform == "linkedin" and call == 1) else 10)
    state, out, writer, critic, _ = studio(tmp_path, brand, critic=critic)
    assert state.revision_round == 1 and all(c.passed for c in state.critiques.values())
    assert critic.platforms == [["linkedin", "instagram", "youtube"], ["linkedin"]]  # round 1: LinkedIn only
    assert writer.writer_platforms[-1] == ["linkedin"]
    rewrite_prompt = [p for p in writer.writer_prompts if "Reviewer fixes for linkedin" in p]
    assert rewrite_prompt and "Stop chasing status updates" in rewrite_prompt[0]
    designs = [e for e in state.events if e.node == D.DESIGNER and e.status == "done"]
    assert [e.message.split()[0] for e in designs] == ["3", "1"]          # only LinkedIn redrawn
    assert [c.platform for c in state.critique_history] == [LI, IG, YT, LI]
    assert {p for p in state.needs_review} == set()


def test_always_failing_stops_after_max_rounds_and_is_not_queued(tmp_path, brand):
    critic = FakeCritic(lambda platform, call: 4 if platform == "linkedin" else 10)
    state, out, *_ = studio(tmp_path, brand, critic=critic, max_rounds=2)
    assert state.revision_round == 2 and state.done
    assert state.needs_review == [LI] and not state.critiques[LI].passed
    queue = PublishQueue(out / "q.db", out / "banners", now=lambda: NOW)
    assert {p["platform"] for p in queue.list_posts()} == {"instagram", "youtube"}
    deck = (out / "copy_deck.md").read_text("utf-8")
    assert f"{NEEDS_REVIEW}: linkedin" in deck and "Stop chasing status updates" in deck
    assert len([c for c in state.critique_history if c.platform == LI]) == 3  # rounds 0, 1, 2


def test_zero_rounds_is_the_single_shot_baseline(tmp_path, brand):
    critic = FakeCritic(lambda platform, call: 4)
    state, *_ = studio(tmp_path, brand, critic=critic, max_rounds=0)
    assert state.revision_round == 0 and critic.calls == 1
    assert set(state.needs_review) == {LI, IG, YT} and state.queued_post_ids == []


def test_broken_image_service_falls_back_inside_the_banner_tool(tmp_path, brand):
    state, *_ = studio(tmp_path, brand, images=BrokenImages())
    assert set(state.banners) == {LI, IG, YT} and state.errors == []  # Week 1 placeholder fallback


def test_designer_failure_is_retried_then_degrades_to_placeholder(tmp_path, brand, monkeypatch):
    real, calls = graph_mod.stage_banners, []

    def flaky(registry, blueprint, color, **kw):
        calls.append(registry)
        if len(calls) <= 2:
            raise OSError("disk full")
        return real(registry, blueprint, color, **kw)

    monkeypatch.setattr(graph_mod, "stage_banners", flaky)
    state, out, *_ = studio(tmp_path, brand)
    failed = [e for e in state.events if e.node == D.DESIGNER and e.status == "failed"]
    assert calls[2] is not calls[0]  # the third try uses the placeholder registry
    assert len(failed) == 2 and state.done
    assert set(state.banners) == {LI, IG, YT}
    assert any("placeholder background after failed attempts" in w for w in state.warnings)


def test_copywriter_failures_switch_to_strict_mode(tmp_path, brand):
    state, *_ = studio(tmp_path, brand, ground_failures=2)
    failed = [e for e in state.events if e.node == D.COPYWRITER and e.status == "failed"]
    assert len(failed) == 2
    assert state.grounding.copy_mode == "strict" and state.done
    assert any("strict mode after 2 failed attempt" in w for w in state.warnings)


def test_copy_never_written_gives_a_partial_kit_with_nothing_queued(tmp_path, brand):
    state, out, *_ = studio(tmp_path, brand, ground_failures=99)
    assert state.done and state.copy_round == -1 and state.queued_post_ids == []
    deck = (out / "copy_deck.md").read_text("utf-8")
    assert "Partial campaign kit" in deck and "Salesforce" not in deck  # the draft is never shown
    assert (out / "kit.zip").is_file()


def test_critic_llm_failure_flags_assets_without_rewriting(tmp_path, brand):
    critic = FakeCritic(raw="not json")
    state, *_ = studio(tmp_path, brand, critic=critic)
    assert critic.calls == 2  # one try + one repair, then the critiques are marked failed
    assert state.revision_round == 0 and set(state.needs_review) == {LI, IG, YT}
    assert all(c.error for c in state.critiques.values()) and state.queued_post_ids == []


def test_brand_memory_rule_breach_is_caught_by_the_critic(tmp_path, brand):
    memory = BrandMemory(tmp_path / "mem.db")
    memory.remember(BrandRule(key="banned_word", value="handoffs", statement='Never say "handoffs"'))
    state, *_ = studio(tmp_path, brand, memory=memory, max_rounds=0)
    # The grounder drops banned lines; whatever is left must not contain the word.
    for brief in state.blueprint.creative_briefs:
        assert "handoffs" not in (brief.headline + brief.primary_text + brief.cta).casefold()


def test_research_runs_once_before_copy(tmp_path, brand):
    state, *_ = studio(tmp_path, brand, research=True)
    order = [e.node for e in state.events if e.status in ("done", "skipped")]
    assert order.index(D.RESEARCHER) < order.index(D.COPYWRITER) < order.index(D.DESIGNER)
    assert order.count(D.RESEARCHER) == 1


# ---------- formats ------------------------------------------------------------------------
POST = ("Hook (first 5 seconds): Still chasing updates?\nAre handoffs slow? See your week.\n"
        "The free trial lasts 14 days. [Product Fact Sheet, Page 2]\n#Ops #B2B")


def brief(platform, text=POST):
    data = next(b for b in VALID_BLUEPRINT["creative_briefs"] if b["platform"] == platform.value)
    return BP.creative_briefs[0].model_validate({**data, "primary_text": text})


def test_carousel_slides_keep_cited_source_and_cta():
    slides, caption = formats.instagram_carousel(brief(IG), "A calmer week.")
    assert slides[0].text == "Forecast with confidence" and slides[-1].text == "Learn more"
    assert ("The free trial lasts 14 days.", "[Product Fact Sheet, Page 2]") in [(s.text, s.source) for s in slides]
    assert caption == "A calmer week.\n\n#Ops #B2B"


def test_carousel_never_drops_cited_lines_when_too_long():
    text = "\n".join(f"Line {w} here." for w in "abcdefgh") + "\nThe free trial lasts 14 days. [Product Fact Sheet, Page 2]"
    slides, _ = formats.instagram_carousel(brief(IG, text))
    assert len(slides) == formats.MAX_CAROUSEL_SLIDES and any(s.source for s in slides)


def test_youtube_script_has_30_second_beats():
    beats = formats.youtube_script(brief(YT))
    assert [(b.start_s, b.end_s) for b in beats] == [(0, 5), (5, 20), (20, 25), (25, 30)]
    assert beats[0].voiceover == "Still chasing updates?" and beats[2].source == "[Product Fact Sheet, Page 2]"


def test_linkedin_post_matches_the_publish_queue_text():
    d = formats.build_deliverable(brief(LI))
    assert d.format == "thought_leadership_post" and "[Product Fact Sheet" not in d.post_text


def test_long_script_is_a_char_limit_failure(tmp_path):
    from campaignforge.studio.critic import run_hard_checks
    long = "Hook (first 5 seconds): Still chasing updates?\n" + "word " * 80 + "end."
    bp = BP.model_copy(update={"creative_briefs": [
        b if b.platform != YT else b.model_copy(update={"primary_text": long}) for b in BP.creative_briefs]})
    yt = next(b for b in bp.creative_briefs if b.platform == YT)
    state = CampaignState(config=RunConfig(request="x", output_dir=tmp_path), blueprint=bp,
                          deliverables={YT: formats.build_deliverable(yt)})
    report = run_hard_checks(state, YT)
    assert any("30-second script" in d for d in report.details.get("char_limit", []))


# ---------- CLI ----------------------------------------------------------------------------
def test_cli_runs_the_studio_with_fakes(tmp_path, brand, monkeypatch, capsys):
    docs, index = brand
    writer = CountingWriter()
    monkeypatch.setattr(studio_cli, "get_settings", lambda: type("S", (), {"max_retries": 0})())
    monkeypatch.setattr(studio_cli, "build_tool_provider", lambda settings, name=None: writer)
    monkeypatch.setattr(studio_cli, "build_embedder", lambda settings, provider=None: FakeEmbedder())
    real_run = studio_cli.run_studio

    def run_with_fake_critic(config, deps, on_update=None):
        deps.critic_llm = LLMClient(FakeCritic(), sleep=lambda s: None)
        deps.queue = PublishQueue(config.output_dir / "q.db", config.output_dir / "banners", now=lambda: NOW)
        return real_run(config, deps, on_update)

    monkeypatch.setattr(studio_cli, "run_studio", run_with_fake_critic)
    out = tmp_path / "cli"
    code = studio_cli.main(["run", "--no-research", "--no-memory", "--docs", str(docs), "--rag-index", str(index),
                            "--output-dir", str(out), "--start-date", "2030-01-02", "--session", "s1", "--sessions-dir", str(tmp_path / "sess"),
                            REQUEST])
    text = capsys.readouterr().out
    assert code == 0
    assert "[ok] director" in text and "[ok] strategist_qa" in text and "  PASS" in text
    assert (out / "kit.zip").is_file() and (tmp_path / "sess").exists()
    assert "Posts queued for your approval: 0" not in text and "[ok] assemble       0 post" not in text


def test_cli_rejects_bad_rounds(capsys):
    with pytest.raises(SystemExit):
        studio_cli.parse_args(["run", "--max-rounds", "5", "x"])


class BrokenImages:
    name = "broken"

    def generate(self, prompt, width, height):
        raise ImageProviderError("image service down")


class VisualCritic(FakeCritic):
    """Round 1: LinkedIn's image prompt does not match its headline; suggests a new one."""

    def stream(self, prompt, **kwargs):
        self.calls += 1
        data = json.loads(prompt.split("<campaign>\n")[1].split("\n</campaign>")[0])
        rows = []
        for a in data["assets"]:
            weak = a["platform"] == "linkedin" and self.calls == 1
            rows.append({"platform": a["platform"], "brand_tone": 2, "platform_fit": 2,
                         "visual_text_alignment": 0 if weak else 2, "cta_strength": 2,
                         "audience_relevance": 1 if weak else 2, "fixes": [],
                         "visual_prompt": "An operations lead reviewing a calm, organised task board" if weak
                         else "ignored when alignment is 2"})
        self.platforms.append([a["platform"] for a in data["assets"]])
        yield StreamChunk(text=json.dumps({"critiques": rows}), usage=Usage())


def test_critic_visual_prompt_is_applied_on_revision_only_where_weak(tmp_path, brand):
    state, *_ = studio(tmp_path, brand, critic=VisualCritic())
    prompts = {b.platform: b.visual_prompt for b in state.blueprint.creative_briefs}
    assert prompts[LI] == "An operations lead reviewing a calm, organised task board"
    assert "ignored" not in prompts[IG] + prompts[YT]
    assert state.revision_round == 1 and state.critiques[LI].passed
    first_li = state.critique_history[0]
    assert first_li.platform == LI and first_li.visual_prompt.startswith("An operations lead")
    assert state.critiques[IG].visual_prompt is None
