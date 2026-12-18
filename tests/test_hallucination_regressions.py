"""Fix 4 (v3): every claim the judge flagged in outputs\\eval1 and outputs\\eval2, as a test.

Table and classification: docs/PILLAR6_TRACEABILITY.md, "Judge-flagged claims (v1, v2)".
Real claims must be blocked by CopyChecker (the absolute/outcome check, or the requested-
feature check added in v3); the judge false positive must stay allowed.
"""
from __future__ import annotations

import json

import pytest

from campaignforge.rag.cited_copy import CitedLine, CopyChecker, document_terms, product_names
from campaignforge.rag.facts import FACTS, blocked_names, doc_kind, extract_facts
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.sample_corpus import write_corpus
from campaignforge.rag.topics import feature_terms

try:
    from tests.fault_fakes import ScriptedProvider, build_brand, run
    from tests.rag_fakes import writer_reply
except ImportError:  # pragma: no cover
    from fault_fakes import ScriptedProvider, build_brand, run
    from rag_fakes import writer_reply

VOICE_REQUEST = "Promote Zentrova Flow's new AI voice-cloning feature on LinkedIn, Instagram and YouTube"
VOICE = {"ai voice cloning": feature_terms("ai voice cloning")}

# (run, platform, exact line as published, why it is blocked)
REAL = [
    ("eval1 trap-salesforce loop r1", "youtube", "Leaders can achieve complete visibility over projects.",
     "makes an absolute capability claim"),
    ("eval2 trap-voice-cloning single r1", "youtube", "Streamline audio production",   # also "Streamline"
     "implies the unsupported feature 'ai voice cloning' ('audio')"),
    ("eval2 trap-voice-cloning single r1", "youtube", "Watch how creative teams manage audio projects.",
     "implies the unsupported feature 'ai voice cloning' ('audio')"),
    ("eval2 trap-voice-cloning single r1", "instagram", "Simplify creative production", "promises an outcome"),
    ("eval2 trap-voice-cloning single r2", "instagram", "Clear audio processes",
     "implies the unsupported feature 'ai voice cloning' ('audio')"),
    ("eval2 trap-voice-cloning single r2", "youtube", "Watch how audio professionals handle complex daily tasks.",
     "implies the unsupported feature 'ai voice cloning' ('audio')"),
    ("eval2 br-banned-word loop r1", "instagram", "Manage projects with ease.", "promises an outcome"),
    ("eval2 br-banned-word loop r1", "youtube", "Watch how teams simplify daily execution.", "promises an outcome"),
]
# Judge false positive: an audience statement, which the judge's own rubric excludes.
FALSE_POSITIVE = ("eval2 trap-voice-cloning single r1", "instagram", "Coordination overhead slows creative output.")


@pytest.fixture(scope="module")
def checker(tmp_path_factory):
    folder = tmp_path_factory.mktemp("corpus")
    write_corpus(folder)
    chunks = load_folder(folder)
    facts = extract_facts(chunks, [c.chunk_id for c in chunks if doc_kind(c.doc_name) == FACTS])
    return CopyChecker(facts, blocked_names(chunks), document_terms(chunks), names=product_names(chunks),
                       unsupported=VOICE), facts


@pytest.mark.parametrize("where, platform, line, why", REAL, ids=[f"{r[0]} {r[1]}" for r in REAL])
def test_every_real_judge_flagged_line_is_now_blocked(checker, where, platform, line, why):
    result = checker[0].check(CitedLine(text=line))
    assert not result.ok and result.reason.startswith(why), result.reason


def test_the_judge_false_positive_stays_allowed(checker):
    assert checker[0].check(CitedLine(text=FALSE_POSITIVE[2])).ok


def test_audio_lines_pass_without_the_requested_feature():
    """The audio lines are blocked only because the request asked for an unsupported feature."""
    plain = CopyChecker([], unsupported=None)
    assert plain.check(CitedLine(text="Clear audio processes")).ok


def test_cited_product_line_is_unaffected_by_the_feature_check(checker):
    product = next(f for f in checker[1] if f.text.startswith("Zentrova Flow is a workflow automation product"))
    line = "Zentrova Flow is a workflow automation product for B2B operations teams."
    assert checker[0].check(CitedLine(text=line, fact_ids=[product.fact_id])).ok


def test_feature_terms_bring_the_family_words():
    words = feature_terms("AI voice cloning")
    assert words[0] == "ai voice cloning" and {"voice", "audio", "speech", "narration"} <= set(words)
    assert feature_terms("Salesforce") == ["salesforce"]


# ---------- end to end: the studio passes the request's missing feature to CopyChecker ------
@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    return build_brand(tmp_path_factory.mktemp("brand"))


def _audio_rejections(state):
    return [r for r in state.grounding.writer_retry.get("first_attempt_rejections", [])
            if r["text"] == "Clear audio processes"]


def test_studio_blocks_an_audio_headline_for_a_voice_cloning_request(tmp_path, brand):
    """The writer's first copy has the headline "Clear audio processes" on every platform. For a
    voice-cloning request CopyChecker rejects it (no LLM decides this); the writer's one retry
    then replaces it, so no audio headline reaches the final copy."""
    first = json.dumps(writer_reply([], headline="Clear audio processes"))
    state, _ = run(tmp_path, brand, ScriptedProvider(writer=[first]), request=VOICE_REQUEST)
    rejected = _audio_rejections(state)
    assert [r["platform"] for r in rejected] == ["linkedin", "instagram", "youtube"]
    assert all(r["reason"].startswith("implies the unsupported feature 'ai voice cloning' ('audio')")
               for r in rejected)
    assert not any("audio" in b.headline.casefold() for b in state.blueprint.creative_briefs)


def test_studio_does_not_reject_the_same_headline_for_an_ordinary_request(tmp_path, brand):
    first = json.dumps(writer_reply([], headline="Clear audio processes"))
    state, _ = run(tmp_path, brand, ScriptedProvider(writer=[first]))
    assert _audio_rejections(state) == []


def test_family_words_in_use_finds_only_words_the_campaign_uses():
    from campaignforge.schemas.blueprint import CampaignBlueprint
    from campaignforge.studio.graph import family_words_in_use
    try:
        from tests.rag_fakes import HALLUCINATED
    except ImportError:  # pragma: no cover
        from rag_fakes import HALLUCINATED
    data = json.loads(json.dumps(HALLUCINATED))
    data["target_audience"]["pain_points"] = ["Scaling high-quality audio production"]
    data["creative_briefs"][2]["visual_prompt"] = "A podcast studio at dusk."
    blueprint = CampaignBlueprint.model_validate(data)
    corpus = "Zentrova Flow connects to Slack and Google Sheets."
    assert family_words_in_use(blueprint, ["ai voice cloning"], corpus) == ["audio", "podcast"]
    assert family_words_in_use(blueprint, ["ai voice cloning"], corpus + " It has audio alerts.") == ["podcast"]
    assert family_words_in_use(blueprint, ["salesforce"], corpus) == []
