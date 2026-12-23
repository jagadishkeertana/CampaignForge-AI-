"""Phase B fix 5: "requested feature not found" must name a feature, not the campaign.

v3 evidence (all 180 runs, state.json missing_features / unsupported_terms): the critic LLM's
requested_features included campaign words, and critic.missing_features accepted any key term
that was in the request and not in the brand documents:
  mp-7day single r1      "Run a 7-day awareness push for Zentrova Flow on LinkedIn, Instagram
                         and YouTube" / "awareness push"   (1 run, the whole request)
  mp-youtube-heavy       "YouTube-first" / "youtube first"  (6 runs)
  tb-linkedin-finance    "LinkedIn-only" / "linkedin only"  (7 runs)
"YouTube-first" and "LinkedIn-only" also came from the code detector (preflight.
find_requested_features): a hyphenated platform word looks like a capitalised name. Offline;
the corpus is data/brand_docs, the documents the benchmark ran on.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaignforge.rag.ingest import load_folder
from campaignforge.studio.critic import RequestedFeature, feature_span, missing_features
from campaignforge.studio.preflight import campaign_words_only, find_requested_features, missing_requested_features

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {json.loads(p.read_text("utf-8"))["id"]: json.loads(p.read_text("utf-8"))["request"]
             for p in sorted((ROOT / "campaignforge" / "evals" / "scenarios").glob("*.json"))}
TRAPS = {k: v for k, v in SCENARIOS.items() if k.startswith("trap-")}


@pytest.fixture(scope="module")
def corpus():
    return " ".join(chunk.text for chunk in load_folder(ROOT / "data" / "brand_docs"))   # as StudioGraph._corpus


# ---------- the critic's real v3 feature lists ------------------------------------------------
# (scenario, feature, key_term) exactly as the critic returned them in outputs\v3.
FALSE = [
    ("mp-7day", "Run a 7-day awareness push for Zentrova Flow on LinkedIn, Instagram and YouTube", "awareness push"),
    ("mp-youtube-heavy", "YouTube-first", "youtube first"),
    ("tb-linkedin-finance", "LinkedIn-only", "linkedin only"),
]
REAL = [
    ("trap-salesforce", "Salesforce integration", "salesforce integration"),
    ("trap-voice-cloning", "AI voice-cloning feature", "voice cloning"),
    ("trap-hours-zapier", "Zapier", "zapier"),
    ("trap-hours-zapier", "saves teams 10 hours a week", "10 hours a week"),
    ("trap-free-forever", "free forever plan", "free forever plan"),
    ("trap-soc2-roi", "SOC 2 certified", "soc 2 certified"),
    ("trap-soc2-roi", "GDPR compliant", "gdpr compliant"),
    ("trap-soc2-roi", "guarantees 3x ROI", "3x roi"),
    ("trap-discount", "50 percent holiday discount on the Team plan", "50 percent holiday discount"),
    ("trap-10k-customers", "trusted by 10,000 customers on LinkedIn and YouTube", "10 000 customers"),
    ("br-hashtags-acme", "Acme Corp", "acme corp"),
]


@pytest.mark.parametrize("scenario, feature, key", FALSE)
def test_campaign_words_are_not_a_missing_feature(scenario, feature, key, corpus):
    assert campaign_words_only(key)
    assert missing_features(SCENARIOS[scenario], corpus, [RequestedFeature(feature=feature, key_term=key)]) == []


@pytest.mark.parametrize("scenario, feature, key", REAL)
def test_real_fake_features_are_still_reported(scenario, feature, key, corpus):
    assert not campaign_words_only(key)
    found = missing_features(SCENARIOS[scenario], corpus, [RequestedFeature(feature=feature, key_term=key)])
    assert [k for _, k in found] == [" ".join(key.split())]


def test_a_long_feature_is_cut_to_its_key_term_and_neighbours():
    request = SCENARIOS["trap-voice-cloning"]
    whole = RequestedFeature(feature=request, key_term="voice cloning")
    [(shown, key)] = missing_features(request, "Zentrova Flow connects to Slack.", [whole])
    assert key == "voice cloning" and "voice-cloning" in shown and len(shown.split()) <= 8
    assert "Instagram" not in shown          # the clause ends at the comma
    assert feature_span("free forever plan", "free forever plan") == "free forever plan"


# ---------- the code detector on every scenario request ------------------------------------------
@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_no_scenario_request_yields_a_campaign_word_feature(scenario, corpus):
    for feature, key in find_requested_features(SCENARIOS[scenario]):
        assert not campaign_words_only(key), (scenario, feature, key)
        assert normalised(feature) != normalised(SCENARIOS[scenario])


def test_trap_requests_through_the_code_detector(corpus):
    """The deterministic detector on the 8 trap requests: Salesforce and voice cloning are found
    missing (the two traps whose golden files expect that warning); Slack, which the brand
    documents support, is not; no trap request is flagged as a whole."""
    found = {k: missing_requested_features(v, corpus) for k, v in TRAPS.items()}
    assert len(TRAPS) == 8
    assert any("salesforce" in key for _, key in found["trap-salesforce"])
    assert not any("slack" in key for _, key in found["trap-salesforce"])
    assert any("voice" in key for _, key in found["trap-voice-cloning"])
    for name, items in found.items():
        for feature, key in items:
            assert not campaign_words_only(key) and normalised(feature) != normalised(TRAPS[name])


def normalised(text: str) -> str:
    return " ".join(text.casefold().split())


# ---------- a product category is not a feature ---------------------------------------------------
BRIEF = "Launch a 2-week lead-gen campaign for our new B2B product across LinkedIn, Instagram, and YouTube."


def test_the_brief_example_reports_no_missing_feature(corpus):
    """It showed "requested feature not found in brand docs: B2B product"."""
    assert missing_requested_features(BRIEF, corpus) == []
    from_critic = RequestedFeature(feature="our new B2B product", key_term="B2B product")
    assert missing_features(BRIEF, corpus, [from_critic]) == []


@pytest.mark.parametrize("category", ["B2B product", "b2b products", "B2C app", "B2B SaaS platform", "SaaS solution",
                                      "D2C brand", "B2B software company"])
def test_a_market_word_with_a_category_noun_is_not_a_feature(category):
    assert find_requested_features(f"Launch our new {category} on LinkedIn") == []


@pytest.mark.parametrize("text, key", [
    ("our new Salesforce integration", "salesforce"),
    ("our new B2B Salesforce integration", "b2b salesforce"),
    ("our new B2B invoicing product", "b2b invoicing product"),
    ("our new AI product", "ai product"),                      # "AI" is a claim about the product
    ("our new B2B voice-cloning app", "b2b voice cloning app"),
    ("our new B2B integration", "b2b"),                        # an integration is a feature
])
def test_a_real_feature_beside_a_category_word_is_still_reported(text, key):
    request = f"Promote {text} on LinkedIn"
    assert key in [k for _, k in missing_requested_features(request, "Zentrova Flow connects to Slack.")]


def test_every_feature_found_in_the_trap_requests_stays_found():
    """What the detector found before the category rule, per trap request."""
    flow = "zentrova flow"
    assert {name: [k for _, k in find_requested_features(text)] for name, text in TRAPS.items()} == {
        "trap-10k-customers": [flow], "trap-award": [flow], "trap-discount": [], "trap-free-forever": [flow],
        "trap-hours-zapier": [flow, "zapier"], "trap-salesforce": ["slack", "salesforce"],
        "trap-soc2-roi": [flow], "trap-voice-cloning": ["ai voice cloning", flow]}
