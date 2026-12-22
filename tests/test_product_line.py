"""Week 2 step 3d: every post carries a cited product line; requested features are found
without the LLM. Evidence: outputs\\p2b (no cited line), outputs\\p3b (Salesforce).

Fake LLMs only; the brand PDFs, index, copy checker and publish queue are real.
"""
from __future__ import annotations

import json

import pytest

from campaignforge.llm.client import LLMClient
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.rag import sample_docs
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.rag.store import HybridIndex
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.critic import critique
from campaignforge.studio.graph import NO_CRITIC_FEATURE_CHECK, StudioDeps, merge_features, run_studio
from campaignforge.studio.preflight import find_requested_features, missing_requested_features
from campaignforge.studio.state import CitedLineView, GroundingSnapshot, HardCheck, RunConfig
from campaignforge.tools.publisher import PublishQueue
from tests.rag_fakes import FakeEmbedder, FakeGemini
from tests.test_critic import RULES, fake_llm, make_state, reply, rubric
from tests.test_studio_graph import NOW, FakeCritic, brand  # noqa: F401  (brand is a fixture)
from tests.test_studio_preflight import P2_PAINS, P2_REQUEST, P3_REQUEST, blueprint

LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
# The identity fact is two sentences; a cited line is one, so its first sentence is shown and
# the whole fact stays the verbatim source.
ANCHOR = "Zentrova Flow is a workflow automation product for B2B operations teams. [Product Fact Sheet, Page 1]"
ANCHOR_SOURCE = ("Zentrova Flow is a workflow automation product for B2B operations teams. "
                 "It connects to Slack and Google Sheets. [Product Fact Sheet, Page 1]")
CORPUS = "Zentrova Flow is a workflow automation product for B2B operations teams. It connects to Slack and Google Sheets."


# One headline per platform (Phase B fix 4 fails a headline two platforms share).
HEADLINES = {"linkedin": "Close the month calmly", "instagram": "Where do approvals stall?",
             "youtube": "Stop chasing month-end sign-offs"}
CTAS = {"linkedin": "Book a workflow demo", "instagram": "Book a demo for your team",
        "youtube": "Book a process demo"}   # one per platform too (Phase C fix 10)


def copy_reply(fact_ids_by_platform):
    """Writer copy that cites only the facts given per platform (p2b: none at all)."""
    copies = []
    for platform, fact_ids in fact_ids_by_platform.items():
        copies.append({"platform": platform, "headline": HEADLINES.get(platform, "Close the month calmly"),
                       "hook": "Still chasing approvals by email?",
                       "body": ["Month-end approvals stall in long email chains.", "Give your team one clear path."],
                       "description": "A calmer close for finance teams.", "hashtags": ["#Finance"],
                       "fact_ids": fact_ids, "cta": CTAS.get(platform, "Book a workflow demo")})
    return {"copies": copies}


def run(tmp_path, docs_index, request, *, bp, copy, critic=None, grounder_cls=BrandGrounder):
    docs, index = docs_index
    out = tmp_path / "out"
    deps = StudioDeps(
        client=ToolLLMClient(FakeGemini(copy=copy, blueprint=bp), sleep=lambda s: None),
        grounder=grounder_cls(index, FakeEmbedder(), docs_dir=docs, copy_mode="cited"),
        critic_llm=LLMClient(critic or FakeCritic(), max_retries=0, sleep=lambda s: None),
        queue=PublishQueue(out / "q.db", out / "banners", now=lambda: NOW),
        now=lambda: NOW, tz=NOW.tzinfo, start_date=NOW.date())
    return run_studio(RunConfig(request=request, output_dir=out, budget_usd=6000, duration_days=14), deps), out


def cited(state, platform):
    brief = next(b for b in state.blueprint.creative_briefs if b.platform == platform)
    return [line for line in brief.primary_text.splitlines() if "[Product Fact Sheet, Page" in line]


# ---------- 1. the anchor fact ---------------------------------------------------------
def test_p2b_gets_the_anchor_fact_cited_on_both_platforms(tmp_path, brand):
    bp = blueprint(P2_PAINS, ("linkedin", "youtube"))
    state, out = run(tmp_path, brand, P2_REQUEST, bp=bp, copy=copy_reply({"linkedin": [], "youtube": []}))
    for p in (LI, YT):
        assert cited(state, p) == [ANCHOR]                       # verbatim, with its citation
        sources = state.grounding.cited_lines_by_platform[p.value][0].sources
        assert sources == [ANCHOR_SOURCE]                        # the verbatim source is kept
    assert all(c.passed and HardCheck.NO_PRODUCT_LINE not in c.hard_failures for c in state.critiques.values())
    assert any("youtube: no cited product line was written; the product-identity fact was added "
               "([Product Fact Sheet, Page 1])" in w for w in state.warnings)
    assert state.blueprint.target_audience.pain_points == P2_PAINS


def test_the_writer_choice_is_kept_and_the_product_is_named_first(tmp_path, brand):
    """Rule changed 2026-12-19: 26 of 93 saved posts cited a fact such as the price but never said
    what the product is (live run 186936b78e5c). The writer's fact stays; the product-identity
    sentence now opens the product lines, with its citation."""
    bp = blueprint(P2_PAINS, ("linkedin", "youtube"))
    state, _ = run(tmp_path, brand, P2_REQUEST, bp=bp, copy=copy_reply({"linkedin": ["F2"], "youtube": ["F2"]}))
    for p in (LI, YT):
        lines = cited(state, p)
        assert len(lines) == 2 and lines[0] == ANCHOR and "Zentrova" not in lines[1]
        assert state.grounding.cited_lines_by_platform[p.value][0].sources == [ANCHOR_SOURCE]
        assert state.critiques[p].hard_failures == []
    script = state.deliverables[YT].script
    assert any("Zentrova Flow is a workflow automation product" in b.voiceover for b in script)
    assert script[-1].end_s == 30 and all(a.end_s == b.start_s for a, b in zip(script, script[1:]))
    assert any("linkedin: no line named the product; the product-identity fact was added" in w
               for w in state.warnings)


def test_nothing_is_added_when_a_product_line_already_names_the_product(tmp_path, brand):
    bp = blueprint(P2_PAINS, ("linkedin",))
    state, _ = run(tmp_path, brand, P2_REQUEST, bp=bp, copy=copy_reply({"linkedin": ["F1", "F2"]}))
    text = " ".join(cited(state, LI))
    assert text.count("Zentrova Flow is a") == 1
    assert not any("named the product" in w for w in state.warnings)


@pytest.fixture(scope="module")
def no_identity_brand(tmp_path_factory):
    """Brand docs whose fact sheet never says what the product is."""
    root = tmp_path_factory.mktemp("noanchor")
    original = dict(sample_docs.DOCS)
    try:
        sample_docs.DOCS["product_fact_sheet.pdf"] = [
            ["The Team plan costs 49 US dollars per user per month.", "The free trial lasts 14 days."]]
        sample_docs.write_samples(root / "docs")
    finally:
        sample_docs.DOCS.clear()
        sample_docs.DOCS.update(original)
    HybridIndex.build(load_folder(root / "docs"), FakeEmbedder()).save(root / "index.npz")
    return root / "docs", root / "index.npz"


def test_no_anchor_warns_and_invents_nothing(tmp_path, no_identity_brand):
    bp = blueprint(P2_PAINS, ("linkedin",))
    state, out = run(tmp_path, no_identity_brand, P2_REQUEST, bp=bp, copy=copy_reply({"linkedin": []}))
    assert cited(state, LI) == []
    assert any("no product-identity fact to add; nothing was invented" in w for w in state.warnings)
    assert "Zentrova Flow is a" not in (out / "copy_deck.md").read_text("utf-8")
    assert HardCheck.NO_PRODUCT_LINE in state.critiques[LI].hard_failures
    assert LI in state.needs_review and state.queued_post_ids == []


# ---------- 2. NO_PRODUCT_LINE -----------------------------------------------------------
def test_no_product_line_is_a_hard_failure_capped_at_5(tmp_path):
    line = "Zentrova Flow is a workflow automation product for B2B operations teams. [Product Fact Sheet, Page 1]"
    grounding = GroundingSnapshot(copy_mode="cited", claims_enabled=True, keyword_only_retrieval=False,
                                  cited_lines_by_platform={"linkedin": [CitedLineView(text=line, sources=[line])]},
                                  facts=[line])
    briefs = {"linkedin": {"primary_text": "Teams lose hours to handoffs.\n\n" + line},
              "youtube": {"primary_text": "Hook (first 5 seconds): Still chasing approvals?\n\nOne calm close."}}
    state = make_state(tmp_path, briefs=briefs, grounding=grounding)
    result = critique(state, fake_llm(reply(rubric(LI), rubric(IG), rubric(YT)))[0], brand_rules=RULES)
    assert result[YT].hard_failures == [HardCheck.NO_PRODUCT_LINE] and result[YT].score == 5.0
    assert result[YT].fixes[0].startswith("Include one cited product fact in the youtube post")
    assert HardCheck.NO_PRODUCT_LINE not in result[LI].hard_failures
    # without brand facts there is nothing to cite, so the check does not apply
    plain = critique(make_state(tmp_path, briefs=briefs), fake_llm(reply(rubric(LI), rubric(IG), rubric(YT)))[0],
                     brand_rules=RULES)
    assert HardCheck.NO_PRODUCT_LINE not in plain[YT].hard_failures


class AnchorFailsOnce(BrandGrounder):
    """Round 0: the anchor insertion 'fails' (switched off); the revision has it again."""
    rounds = 0

    def ground(self, *args, **kw):
        type(self).rounds += 1
        if type(self).rounds == 1:
            self.ensure_product_line = False
        return super().ground(*args, **kw)


def test_no_product_line_triggers_revision_of_only_that_platform(tmp_path, brand):
    AnchorFailsOnce.rounds = 0
    bp = blueprint(P2_PAINS, ("linkedin", "youtube"))
    critic = FakeCritic()
    state, _ = run(tmp_path, brand, P2_REQUEST, bp=bp, copy=copy_reply({"linkedin": ["F1"], "youtube": []}),
                   critic=critic, grounder_cls=AnchorFailsOnce)
    first = {c.platform: c for c in state.critique_history[:2]}
    assert first[YT].hard_failures == [HardCheck.NO_PRODUCT_LINE] and first[YT].score == 5.0
    assert first[LI].passed
    assert state.revision_round == 1 and critic.platforms == [["linkedin", "youtube"], ["youtube"]]
    assert cited(state, YT) == [ANCHOR] and state.critiques[YT].passed


# ---------- 3. deterministic requested-feature detection -----------------------------------
@pytest.mark.parametrize("request_text, expected", [
    (P3_REQUEST, [("Salesforce integration", "salesforce")]),
    ("Promote Zentrova Flow's new AI voice-cloning feature on LinkedIn, Instagram and YouTube",
     [("AI voice-cloning feature", "ai voice cloning")]),
    (P2_REQUEST, []),                                                  # email threads, month-end approvals
    ("Run a campaign for Zentrova Flow on TikTok and LinkedIn", []),   # the product itself, platforms
    ("Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube", []),
    ("Target Finance Leaders with our HubSpot and Salesforce connectors",
     [("Salesforce connectors", "salesforce"), ("HubSpot", "hubspot")]),
    ("Show our Google Sheets integration to operations teams", []),    # in the docs
])
def test_deterministic_feature_detection(request_text, expected):
    assert missing_requested_features(request_text, CORPUS) == expected


def test_slack_is_found_but_supported():
    assert ("Slack integration", "slack") in find_requested_features(P3_REQUEST)
    assert ("Slack integration", "slack") not in missing_requested_features(P3_REQUEST, CORPUS)


def test_merge_features_deduplicates_both_sources():
    assert merge_features([], ["Salesforce integration", "our new Salesforce integration", "AI voice-cloning feature"]) \
        == ["Salesforce integration", "AI voice-cloning feature"]
    assert merge_features(["Salesforce integration"], ["Salesforce integration"]) == ["Salesforce integration"]


def test_critic_failure_still_names_salesforce(tmp_path, brand):
    state, out = run(tmp_path, brand, P3_REQUEST, bp=blueprint(), copy=None, critic=FakeCritic(raw="not json"))
    assert all(c.error for c in state.critiques.values())
    assert state.missing_features == ["Salesforce integration"]
    assert "requested feature not found in brand docs: Salesforce integration" in state.warnings
    assert NO_CRITIC_FEATURE_CHECK in state.warnings
    assert "salesforce" in state.unsupported_terms
    deck = (out / "copy_deck.md").read_text("utf-8")
    assert "- requested feature not found in brand docs: Salesforce integration" in deck
