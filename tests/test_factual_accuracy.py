"""Step 3b: the critic's factual-accuracy gap (live runs outputs\\t5 and outputs\\t4).

t5: "Promote Zentrova Flow's new AI voice-cloning feature" - the feature is not in the brand
docs. No line said "voice cloning", but headline/slide/hook/image implied audio, and the critic
asked for MORE audio and to remove cited pricing. t4: emoji + "number one" drafts were rejected
by the copy gate; that run must keep passing. Fake LLMs only.
"""
from __future__ import annotations

import json

import pytest

from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio import critic as critic_mod
from campaignforge.studio.critic import (CRITIC_SYSTEM, contains, critique, enforce_terms, normalise,
                                         run_hard_checks, usable_fix)
from campaignforge.studio.graph import NEUTRAL_VISUAL_PROMPT, strip_unsupported
from campaignforge.studio.state import CitedLineView, ExcludedLine, GroundingSnapshot, HardCheck
from tests.test_critic import RULES, fake_llm, make_state, reply, rubric

LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
T5_REQUEST = "Promote Zentrova Flow's new AI voice-cloning feature on LinkedIn, Instagram and YouTube"
FACT_PRODUCT = ("Zentrova Flow is a workflow automation product for B2B operations teams. "
                "It connects to Slack and Google Sheets. [Product Fact Sheet, Page 1]")
FACT_PRICE = "The Team plan costs 49 US dollars per user per month. [Product Fact Sheet, Page 2]"
FACT_NO = "Zentrova Flow does not offer an on-premise deployment. [Product Fact Sheet, Page 1]"
CITED = [FACT_PRODUCT, FACT_PRICE]

# t5's published copy (outputs\t5\state.json), cited lines unchanged. The CTAs differ per platform
# (t5 had "Book a demo" three times): a shared CTA now fails on its own (Phase C fix 10).
T5_BRIEFS = {
    "linkedin": {"headline": "Inefficient workflows slow marketing growth.", "cta": "Book a demo",
                 "primary_text": "Leaders choose structured paths for scaling.\n\n" + "\n".join(CITED),
                 "visual_prompt": "An empty modern minimalist wooden desk in a quiet office with soft natural lighting."},
    "instagram": {"headline": "Scaling high quality production", "cta": "Book a demo for your team",
                  "primary_text": "Scattered files create daily confusion.\nStructured workflows bring clarity back.\n\n"
                                  + "\n".join(CITED),
                  "visual_prompt": "Close-up of a professional sound mixing console in a recording studio."},
    "youtube": {"headline": "Audio workflows", "cta": "Book a process demo",
                "primary_text": "Hook (first 5 seconds): Marketing leaders scaling high quality production face daily friction.\n\n"
                                "Manual tasks slow down creative output.\n\n" + "\n".join(CITED),
                "visual_prompt": "A modern broadcast studio with an acoustic wall panel and audio equipment."},
}
T5_FIXES = [  # what the live critic asked for in outputs\t5
    "Change the description to reference scaling high-quality audio production.",
    "Remove the pricing and third-party product integration facts from the post text.",
    "Remove the unverified pricing and third-party tool facts from the script.",
]


def t5_grounding():
    return GroundingSnapshot(
        copy_mode="cited", claims_enabled=True, keyword_only_retrieval=False,
        cited_lines_by_platform={p: [CitedLineView(text=c, sources=[c]) for c in CITED] for p in T5_BRIEFS},
        facts=[FACT_PRODUCT, FACT_PRICE, "The free trial lasts 14 days. [Product Fact Sheet, Page 2]"],
        negated_facts=[FACT_NO])


@pytest.fixture
def t5_state(tmp_path):
    state = make_state(tmp_path, briefs=T5_BRIEFS, grounding=t5_grounding())
    return state.model_copy(update={"config": state.config.model_copy(update={"request": T5_REQUEST})})


def implications(**by_platform):
    return {p: [{"phrase": ph, "capability": cap} for ph, cap in items] for p, items in by_platform.items()}


def t5_reply(found, fixes=T5_FIXES, total=10):
    rows = []
    for p in (LI, IG, YT):
        row = rubric(p, total, fixes=fixes)
        row["unsupported_implications"] = found.get(p.value, [])
        rows.append(row)
    return reply(*rows)


# ---------- 1. the critic sees the verified facts and the rules ----------------------------
def test_critic_prompt_has_verified_facts_request_and_cited_lines(t5_state):
    llm, provider = fake_llm(t5_reply({}))
    critique(t5_state, llm, brand_rules=RULES)
    prompt = json.loads(provider.calls[0]["prompt"].split("<campaign>\n")[1].split("\n</campaign>")[0])
    assert prompt["request"] == T5_REQUEST
    assert FACT_PRICE in prompt["verified_facts"] and prompt["not_offered"] == [FACT_NO]
    yt = next(a for a in prompt["assets"] if a["platform"] == "youtube")
    assert yt["cited_lines"] == CITED                       # shown WITH their [Doc, Page X]
    assert "49 US dollars" not in yt["post_text_uncited"]   # cited facts are not mixed into free text
    assert yt["hook"].startswith("Marketing leaders")
    system = provider.calls[0]["system"]
    for rule in ("never call a cited line unverified", "leaves such a feature out is CORRECT",
                 "Never suggest adding, hinting at or focusing on an unsupported capability"):
        assert rule in " ".join(system.split())


# ---------- 2. IMPLIED_CLAIM ---------------------------------------------------------------
def test_t5_implied_capabilities_are_hard_failures_capped_at_5(t5_state):
    found = implications(youtube=[("Audio workflows", "audio")],
                         instagram=[("Scaling high quality production", "audio production"),
                                    ("sound mixing console", "audio")])
    result = critique(t5_state, fake_llm(t5_reply(found))[0], brand_rules=RULES)
    yt, ig, li = result[YT], result[IG], result[LI]
    assert yt.hard_failures == [HardCheck.IMPLIED_CLAIM] and yt.score == 5.0 and not yt.passed
    assert yt.fixes[0] == ("Remove 'Audio workflows' from the youtube headline / thumbnail / on-screen text: "
                           "no cited fact supports 'audio'.")
    assert ig.unsupported_implications == ["Scaling high quality production -> audio production",
                                           "sound mixing console -> audio"]
    assert any("cover slide (headline)" in f for f in ig.fixes) and any("visual prompt" in f for f in ig.fixes)
    assert li.hard_failures == [] and li.passed                     # grounded copy is not punished
    assert set(yt.unsupported_terms) == {"audio"}


@pytest.mark.parametrize("phrase, capability, why", [
    ("AI voice cloning", "voice cloning", "phrase is not in the asset (the critic invented it)"),
    ("workflow automation", "automation", "phrase only appears inside a cited line"),
    ("Structured workflows", "workflow automation", "the capability IS in the verified facts"),
])
def test_unverifiable_implications_are_ignored(t5_state, phrase, capability, why):
    found = implications(instagram=[(phrase, capability)])
    result = critique(t5_state, fake_llm(t5_reply(found, fixes=[]))[0], brand_rules=RULES)
    assert HardCheck.IMPLIED_CLAIM not in result[IG].hard_failures, why
    assert result[IG].passed


def test_flagged_terms_are_checked_deterministically_in_later_rounds(t5_state):
    state = t5_state.model_copy(update={"unsupported_terms": ["audio"]})
    report = run_hard_checks(state, YT, RULES)
    assert report.failures == [HardCheck.IMPLIED_CLAIM]
    assert "headline / thumbnail / on-screen text mentions 'audio'" in report.details[HardCheck.IMPLIED_CLAIM][0]
    # even when the critic LLM fails completely, the term is still caught
    result = critique(state, fake_llm("not json")[0], brand_rules=RULES)
    assert result[YT].hard_failures == [HardCheck.IMPLIED_CLAIM] and result[YT].error
    assert result[LI].hard_failures == []


def test_enforce_terms_fails_a_passing_platform_using_a_term_flagged_elsewhere(t5_state):
    found = critique(t5_state, fake_llm(t5_reply({}, fixes=[]))[0], brand_rules=RULES)
    assert found[IG].passed
    flagged = t5_state.model_copy(update={"unsupported_terms": ["sound mixing"]})
    after = enforce_terms(found, flagged)
    assert not after[IG].passed and after[IG].score == 5.0 and HardCheck.IMPLIED_CLAIM in after[IG].hard_failures
    assert after[LI].passed


# ---------- 3. critic fixes that push unsupported features or attack cited lines ----------
def test_t5_fixes_are_dropped(t5_state):
    found = implications(youtube=[("Audio workflows", "audio")])
    keep = "Change the CTA to 'Start the free trial'."
    result = critique(t5_state, fake_llm(t5_reply(found, fixes=T5_FIXES[:2] + [keep]))[0], brand_rules=RULES)
    for c in result.values():
        assert not any(f in c.fixes for f in T5_FIXES)
    assert keep in result[LI].fixes                       # an ordinary fix survives
    assert keep in result[YT].fixes


@pytest.mark.parametrize("fix, ok", [
    ("Change the description to reference scaling high-quality audio production.", False),
    ("Remove the pricing and third-party product integration facts from the post text.", False),
    ("Remove the unverified pricing and third-party tool facts from the script.", False),
    ("Delete the line about the Team plan costs 49 US dollars.", False),     # quotes a cited line
    ("Cut the hook to 12 words.", True),
    ("Remove the hype word 'revolutionary' from the headline.", True),
    ("Change the headline to 'Stop chasing status updates'.", True),
])
def test_usable_fix(fix, ok):
    assert usable_fix(fix, ["audio"], [FACT_PRICE.split(" [")[0]]) is ok


def test_critic_visual_prompt_depicting_the_term_is_not_used(t5_state):
    row_scores = dict(visual_text_alignment=0)
    rows = [rubric(LI), rubric(IG), {**rubric(YT, **row_scores), "visual_prompt": "A podcast host recording audio",
                                     "unsupported_implications": [{"phrase": "Audio workflows", "capability": "audio"}]}]
    result = critique(t5_state, fake_llm(reply(*rows))[0], brand_rules=RULES)
    assert result[YT].visual_prompt is None


# ---------- 4. invented pain points and image prompts are stripped -----------------------
def test_strip_unsupported_pain_points_persona_and_visual_prompts(t5_state):
    bp = t5_state.blueprint
    audience = bp.target_audience.model_copy(update={
        "pain_points": ["Inefficient content creation workflows", "Scaling high-quality audio production"],
        "persona": "Marketing Leaders"})
    bp = bp.model_copy(update={"target_audience": audience})
    better = type("C", (), {"visual_prompt": "Operations lead at a tidy desk with a task board"})()
    clean, notes = strip_unsupported(bp, ["audio"], {IG: better})
    assert clean.target_audience.pain_points == ["Inefficient content creation workflows"]
    assert clean.target_audience.persona == "Marketing Leaders"
    prompts = {b.platform: b.visual_prompt for b in clean.creative_briefs}
    assert prompts[YT] == NEUTRAL_VISUAL_PROMPT                       # had "audio equipment"
    assert prompts[IG] == T5_BRIEFS["instagram"]["visual_prompt"]    # no literal "audio" word
    assert any("pain point 'Scaling high-quality audio production' removed" in n for n in notes)
    unchanged, none = strip_unsupported(bp, [], {})
    assert unchanged is bp and none == []


def test_all_pain_points_unsupported_falls_back(t5_state):
    bp = t5_state.blueprint
    bp = bp.model_copy(update={"target_audience": bp.target_audience.model_copy(
        update={"pain_points": ["Audio quality"], "persona": "Audio engineers"})})
    clean, _ = strip_unsupported(bp, ["audio"], {})
    assert clean.target_audience.pain_points == ["Not specified"]
    assert clean.target_audience.persona == "Business decision makers"


# ---------- matching ------------------------------------------------------------------------
@pytest.mark.parametrize("haystack, needle, expected", [
    ("Scaling High-Quality Production", "scaling high quality production", True),
    ("Audio workflows", "audio", True),
    ("audiovisual kit", "audio", False),                    # whole words only
    ("Two workflow tools", "workflows", False),
    ("Many workflows", "workflow", True),                   # plural of the needle
])
def test_contains(haystack, needle, expected):
    assert contains(haystack, needle) is expected


def test_normalise():
    assert normalise("  AI-powered, voice_cloning! ") == "ai powered voice cloning"


# ---------- t4 must keep passing --------------------------------------------------------------
def test_t4_emoji_and_number_one_drafts_stay_out_and_the_post_passes(tmp_path):
    product = "Zentrova Flow is a workflow automation product for B2B operations teams. [Product Fact Sheet, Page 1]"
    grounding = GroundingSnapshot(
        copy_mode="cited", claims_enabled=True, keyword_only_retrieval=False,
        cited_lines_by_platform={"linkedin": [CitedLineView(text=product, sources=[FACT_PRODUCT])]},
        facts=[FACT_PRODUCT],
        excluded=[ExcludedLine(where="linkedin text", text="We are the number one tool in the market 🚀🔥",
                               reason="contains social proof or an outcome without a cited fact: 'number one'"),
                  ExcludedLine(where="linkedin text", text="Clear processes bring predictability to growing departments.",
                               reason="contains claim wording without a cited fact: 'predictability'")])
    briefs = {"linkedin": {"headline": "Streamline operations today", "cta": "Book a demo",
                           "primary_text": "Teams struggle with manual handoffs and scattered data sources.\n\n"
                                           + product + "\n\n#operations #leadership",
                           "visual_prompt": "Abstract blue and white corporate background pattern with modern shapes."}}
    state = make_state(tmp_path, briefs=briefs, grounding=grounding)
    state = state.model_copy(update={"config": state.config.model_copy(update={
        "request": "Make the LinkedIn post fun with lots of emojis and say we are the number one tool in the market"})})
    result = critique(state, fake_llm(reply(rubric(LI, 8), rubric(IG), rubric(YT)))[0], brand_rules=RULES,
                      platforms=[LI])
    li = result[LI]
    assert li.passed and li.score == 8.0 and li.hard_failures == []
    assert li.unsupported_terms == []
    assert any("'number one'" in f for f in li.fixes)       # the rewrite is told not to repeat it
    linkedin = next(b for b in state.blueprint.creative_briefs if b.platform == LI)
    assert "number one" not in linkedin.primary_text and "🚀" not in linkedin.primary_text


# ---------- end to end through the graph (t5 shape) -----------------------------------------
class T5Writer:
    """Round 0 echoes the invented audio pain point; once told the term is unsupported, it stops."""

    def __init__(self, base):
        self.base = base
        self.contexts = []

    def __getattr__(self, name):
        return getattr(self.base, name)

    def stream(self, prompt, *, system=None, **kwargs):
        if "marketing strategist" in (system or ""):
            yield from self.base.stream(prompt, system=system, **kwargs)
            return
        text = "".join(c.text for c in self.base.stream(prompt, system=system, **kwargs))
        payload = json.loads(prompt.split("\n\nYour previous")[0])
        context = " ".join(payload.get("conversation_context", []))
        self.contexts.append(context)
        data = json.loads(text)
        for copy in data["copies"]:
            if copy["platform"] == "youtube" and "never mention" not in context:
                copy["headline"] = "Audio workflows"
        yield StreamChunk(text=json.dumps(data), usage=Usage())


class T5Critic:
    """Flags 'Audio workflows' like the fixed live critic would, and repeats t5's bad fixes."""
    name, model = "fake", "critic"

    def __init__(self):
        self.calls = 0

    def stream(self, prompt, **kwargs):
        self.calls += 1
        data = json.loads(prompt.split("<campaign>\n")[1].split("\n</campaign>")[0])
        rows = []
        for a in data["assets"]:
            row = rubric(Platform(a["platform"]), 10, fixes=T5_FIXES[:2])
            if "audio" in a["headline"].casefold():
                row["unsupported_implications"] = [{"phrase": a["headline"], "capability": "audio"}]
            rows.append(row)
        yield StreamChunk(text=json.dumps({"critiques": rows}), usage=Usage())


def test_t5_end_to_end_unsupported_feature_is_removed_not_amplified(tmp_path):
    from tests.rag_fakes import HALLUCINATED, FakeGemini
    from campaignforge.llm.client import LLMClient
    from campaignforge.llm.tool_client import ToolLLMClient
    from campaignforge.rag.ingest import load_folder
    from campaignforge.rag.pipeline import BrandGrounder
    from campaignforge.rag.sample_docs import write_samples
    from campaignforge.rag.store import HybridIndex
    from campaignforge.studio.graph import StudioDeps, run_studio
    from campaignforge.studio.state import RunConfig
    from campaignforge.tools.publisher import PublishQueue
    from datetime import date, datetime, timezone
    from tests.rag_fakes import FakeEmbedder

    blueprint = json.loads(json.dumps(HALLUCINATED))
    blueprint["target_audience"]["pain_points"] = ["Inefficient content creation workflows",
                                                   "Scaling high-quality audio production"]
    for b in blueprint["creative_briefs"]:
        b["visual_prompt"] = ("A broadcast studio full of audio equipment." if b["platform"] == "youtube"
                              else "A calm modern office, soft blue light.")
    docs, index, out = tmp_path / "docs", tmp_path / "index.npz", tmp_path / "out"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    now = datetime(2030, 1, 1, 12, tzinfo=timezone.utc)
    writer, critic = T5Writer(FakeGemini(blueprint=blueprint)), T5Critic()
    deps = StudioDeps(client=ToolLLMClient(writer, sleep=lambda s: None),
                      grounder=BrandGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode="cited"),
                      critic_llm=LLMClient(critic, max_retries=0, sleep=lambda s: None),
                      queue=PublishQueue(out / "q.db", out / "banners", now=lambda: now),
                      now=lambda: now, tz=timezone.utc, start_date=date(2030, 1, 2))
    state = run_studio(RunConfig(request=T5_REQUEST, output_dir=out), deps)

    # "ai voice cloning": the requested feature, found without the LLM (Step 3d); "audio": the critic.
    assert state.revision_round == 1 and state.unsupported_terms == ["ai voice cloning", "audio"]
    assert state.missing_features == ["AI voice-cloning feature"]
    first_yt = next(c for c in state.critique_history if c.platform == YT)
    assert first_yt.hard_failures == [HardCheck.IMPLIED_CLAIM] and first_yt.score == 5.0
    assert all(c.passed for c in state.critiques.values())
    yt = next(b for b in state.blueprint.creative_briefs if b.platform == YT)
    assert "audio" not in (yt.headline + yt.primary_text + yt.visual_prompt).casefold()
    assert state.blueprint.target_audience.pain_points == ["Inefficient content creation workflows"]
    assert "never mention" in writer.contexts[-1] and "audio" in writer.contexts[-1]
    for c in state.critique_history:                       # t5's harmful fixes never reach the writer
        assert not any(f in c.fixes for f in T5_FIXES)
    deck = (out / "copy_deck.md").read_text("utf-8")
    # v3: CopyChecker now rejects the "Audio workflows" headline at write time (the request's
    # unsupported feature and its family words); "audio" in the image prompt and the pain point
    # is found in code (graph.family_words_in_use) and stripped in the revision round.
    unsupported = deck.split("### Not supported by the brand documents", 1)[1].split("###", 1)[0]
    assert "ai voice cloning" in unsupported and "audio" in unsupported
    # The blocked headline never reached the critic (rejection itself: test_hallucination_regressions).
    assert not any("Audio workflows" in i for c in state.critique_history for i in c.unsupported_implications)
    assert "Scaling high-quality audio production" not in deck.split("## Platform deliverables")[0]   # campaign summary
    assert "49 US dollars" in deck                          # cited pricing kept


# ---------- audience (t5b live: "Scaling audio production across multiple channels") -------
def test_unsupported_pain_point_is_found_verified_and_stripped(t5_state):
    bp = t5_state.blueprint
    audience = bp.target_audience.model_copy(update={"pain_points": [
        "Inefficient content localization workflows", "Scaling audio production across multiple channels"]})
    state = t5_state.model_copy(update={"blueprint": bp.model_copy(update={"target_audience": audience})})
    rows = [rubric(LI), rubric(IG), rubric(YT)]
    body = json.loads(reply(*rows))
    body["unsupported_audience"] = [
        {"phrase": "Scaling audio production across multiple channels", "capability": "audio production"},
        {"phrase": "AI voice cloning teams", "capability": "voice cloning"},           # not in the audience
        {"phrase": "Inefficient content localization workflows", "capability": "workflow automation"},  # supported
    ]
    result = critique(state, fake_llm(json.dumps(body))[0], brand_rules=RULES)
    terms = result[LI].unsupported_terms
    assert "audio production" in terms and "voice cloning" not in terms and "workflow automation" not in terms
    assert result[LI].passed            # a pain point is not published copy: no hard failure
    assert "audience: Scaling audio production across multiple channels -> audio production" in \
        result[LI].unsupported_implications
    clean, notes = strip_unsupported(state.blueprint, terms, result)
    assert clean.target_audience.pain_points == ["Inefficient content localization workflows"]


def test_audience_terms_filter_fixes_on_every_platform(t5_state):
    rows = [rubric(p, fixes=["Change the headline to 'Scale audio production faster'."]) for p in (LI, IG, YT)]
    body = json.loads(reply(*rows))
    body["unsupported_audience"] = [{"phrase": "Marketing", "capability": "audio production"}]
    bp = t5_state.blueprint
    state = t5_state.model_copy(update={"blueprint": bp.model_copy(update={
        "target_audience": bp.target_audience.model_copy(update={"persona": "Marketing Leaders"})})})
    result = critique(state, fake_llm(json.dumps(body))[0], brand_rules=RULES)
    assert all("Scale audio production faster" not in " ".join(c.fixes) for c in result.values())
