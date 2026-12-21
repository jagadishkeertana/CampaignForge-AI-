"""Chunking, fact extraction, claim screening and retrieval edge cases."""
import numpy as np
import pytest

from campaignforge.rag.facts import blocked_names, doc_kind, extract_facts, parse_brand_rules
from campaignforge.rag.ingest import Chunk, chunk_page, split_sentences
from campaignforge.rag.pipeline import SAFE_BODY, SAFE_CTA, SAFE_DESCRIPTION, SAFE_HEADLINE, SAFE_HEADLINES, SAFE_HOOK
from campaignforge.rag.screen import screen
from campaignforge.rag.store import HybridIndex

try:
    from tests.rag_fakes import FakeEmbedder
except ImportError:
    from rag_fakes import FakeEmbedder


def chunks_of(*pages, name="Product Fact Sheet", max_chars=900):
    out = []
    for number, page in enumerate(pages, start=1):
        for i, text in enumerate(chunk_page(page, max_chars)):
            out.append(Chunk(f"{name}-{number}-{i}", name, number, text))
    return out


def facts_from(*pages, **kwargs):
    chunks = chunks_of(*pages, **kwargs)
    return [f.text for f in extract_facts(chunks, [c.chunk_id for c in chunks])]


# ---------- chunking ----------
@pytest.mark.parametrize("text", [
    "We support exports, e.g. Salesforce is not supported.",
    "It works with U.S. tax rules only.",
    "Approx. 3 tools are supported.",
])
def test_abbreviations_do_not_split_sentences(text):
    assert split_sentences(text) == [text]


def test_heading_is_separated_from_the_sentence():
    assert facts_from("Pricing\nThe Team plan costs 49 US dollars per month.") == [
        "The Team plan costs 49 US dollars per month."]


def test_bullets_become_separate_facts():
    assert facts_from("Integrations\n• Connects to Slack channels\n• Exports data to Google Sheets\nDone.") == [
        "Connects to Slack channels.", "Exports data to Google Sheets."]


@pytest.mark.parametrize("page", [
    "Roadmap\n• Single sign-on for all users\n• Salesforce integration for sales teams\nEnd.",
    "Not included:\n• On-premise deployment for large customers\nEnd.",
    "Planned features\nSalesforce integration ships for all teams.\nEnd.",
    "Internal only\nThe margin on this plan is very high.\nEnd.",
])
def test_risky_sections_never_become_facts(page):
    chunks = chunks_of(page)
    usable = [f.text for f in extract_facts(chunks, [c.chunk_id for c in chunks]) if not f.negated]
    assert not [f for f in usable for word in ("sign-on", "Salesforce", "On-premise", "margin") if word in f]


def test_sentence_cut_at_a_page_break_is_dropped():
    facts = facts_from("The product does not integrate with", "Salesforce or other sales tools.")
    assert facts == []


def test_hard_wrapped_sentence_is_never_quoted_in_part():
    long = "Nobody should assume " + "very " * 60 + "much that the Product Supports Salesforce today."
    assert facts_from(long, max_chars=120) == []


def test_qualifier_stays_with_its_sentence():
    facts = facts_from("Single sign-on is offered to customers. Only on the Enterprise plan.")
    assert facts == ["Single sign-on is offered to customers. Only on the Enterprise plan."]


def test_pronoun_sentence_keeps_its_subject():
    facts = facts_from("Zentrova Flow is a workflow product. It connects to Slack and Sheets.")
    assert "Zentrova Flow is a workflow product. It connects to Slack and Sheets." in facts
    assert "It connects to Slack and Sheets." not in facts
    assert facts == ["Zentrova Flow is a workflow product. It connects to Slack and Sheets."]


@pytest.mark.parametrize("sentence", [
    "Does the product connect to Salesforce?", "SSO available.",
    "This document is confidential and private.", "A" * 10 + " word" * 80 + ".",
])
def test_non_facts_are_ignored(sentence):
    assert facts_from(sentence) == []


def test_unknown_and_playbook_documents_give_no_claims():
    text = "Zentrova Flow doubled pipeline for one customer."
    assert facts_from(text, name="Meeting Notes") == []
    assert facts_from(text, name="Past Campaign Playbook") == []
    assert doc_kind("Product Marketing Guidelines") == "brand"
    assert doc_kind("Product Documentation") == "facts"


def test_negated_fact_is_flagged():
    chunks = chunks_of("Zentrova Flow does not offer an on-premise deployment.")
    assert extract_facts(chunks, [chunks[0].chunk_id])[0].negated


def test_brand_rules_parsing():
    chunks = chunks_of(
        "Primary colour is #112233. No emojis on LinkedIn. Use up to three hashtags on Instagram. "
        "Videos open with an 8-second hook. The preferred call to action is Book a demo.",
        name="Brand Style Guide")
    rules = parse_brand_rules(chunks)
    assert (rules.accent_color, rules.hook_seconds, rules.preferred_cta) == ("#112233", 8, "Book a demo")
    assert rules.no_emoji == {"linkedin"} and rules.max_hashtags == {"instagram": 3}
    assert all(line.endswith("[Brand Style Guide, Page 1]") for line in rules.applied)


# ---------- claim screen ----------
NAMES = blocked_names(chunks_of("Zentrova Flow is a product. It connects to Slack and Google Sheets."))


@pytest.mark.parametrize("text", [
    "Zentrova keeps you organised.", "See how zentrova works.", "Get 99.99% uptime.",
    "Get uptime of ninety nine percent.", "Cut costs today.", "Book your free trial.",
    "Get enterprise-grade security.", "Get SOC certification.", "Bring Salesforce data together.",
    "Salesforce ready?", "Salesforce sync for teams.", "Get SSO.", "Try our dashboard.",
    "Discover how the platform changes work.", "See why it matters.", "Automates your handoffs.",
    "Your deadlines, handled.", "Meet every deadline.", "Save $500.", "Take twice the work.",
    "Get S​SO.", "Get sec​ure access.", "Get ѕecure access.",
    "See the fix. Teams ship faster.", "Ready: Salesforce?", "See this [Product Fact Sheet, Page 9].",
    "Plan in minutes.", "",
])
def test_screen_rejects_claims(text):
    assert screen(text, NAMES) is not None


@pytest.mark.parametrize("text", [
    "Are manual handoffs slowing your team down?", "See how your week could look.",
    "Rethink your team handoffs", "Book a demo", "Learn more", "Watch now 🚀",
    "Is your B2B pipeline stuck on LinkedIn?",
])
def test_screen_allows_questions_and_calls_to_action(text):
    assert screen(text, NAMES) is None


@pytest.mark.parametrize("text", [SAFE_HEADLINE, *SAFE_HEADLINES.values(), SAFE_BODY, SAFE_HOOK, SAFE_DESCRIPTION, SAFE_CTA])
def test_fallback_copy_passes_the_screen(text):
    assert screen(text, NAMES) is None


# ---------- retrieval ----------
def test_duplicate_documents_are_returned_once():
    text = "The free trial lasts 14 days for all accounts."
    emb = FakeEmbedder()
    index = HybridIndex.build(
        [Chunk("a", "Product Fact Sheet", 1, text), Chunk("b", "Product Copy", 1, text)], emb)
    assert len(index.search("free trial", emb, 5).hits) == 1
    assert emb.embedded == [text]  # embedded once


def test_subset_reuses_vectors_without_embedding():
    emb = FakeEmbedder()
    chunks = chunks_of("Alpha text about pricing.", "Beta text about colours.")
    index = HybridIndex.build(chunks, emb)
    count = len(emb.embedded)
    part = index.subset(lambda c: c.page == 2)
    assert [c.page for c in part.chunks] == [2] and len(emb.embedded) == count
    assert index.subset(lambda c: False) is None


def test_updated_document_replaces_old_text():
    emb = FakeEmbedder()
    old = HybridIndex.build(chunks_of("The trial lasts 14 days."), emb)
    new = HybridIndex.build(chunks_of("The trial lasts 30 days."), emb, previous=old)
    assert [c.text for c in new.chunks] == ["The trial lasts 30 days."]
    assert np.isclose(np.linalg.norm(new._vectors[0]), 1)


# ---------- regressions from an independent red-team pass ----------
def usable_facts(*pages, **kwargs):
    chunks = chunks_of(*pages, **kwargs)
    return " | ".join(f.text for f in extract_facts(chunks, [c.chunk_id for c in chunks]) if not f.negated)


@pytest.mark.parametrize("pages,banned", [
    (("Roadmap\n• Single sign-on for every team.", "• Offline mobile access for field teams."), "Offline"),
    (("Roadmap\nIntegrations\n• Native Salesforce integration for sales teams",), "Salesforce"),
    (("Features we are planning for next year\n• Offline mobile access for field teams",), "Offline"),
    (("What is not included?\n• Offline mobile access for field teams",), "Offline"),
    (("Do you support offline mobile access?\nNot at this time. Offline mobile access is on our wish list.",),
     "Offline"),
    (("Priority support is included for all customers.", "Only on the Enterprise plan."), "Priority"),
    (("Zentrova Flow will soon connect to\nMicrosoft Teams and Salesforce.",), "Salesforce"),
    (("Uptime is 99.99 percent for every account.*\n* Measured in one lab only.",), "99.99"),
])
def test_unclear_or_limited_statements_are_withheld(pages, banned):
    assert banned not in usable_facts(*pages)


@pytest.mark.parametrize("max_chars", [60, 70, 90, 900])
def test_qualifier_survives_any_chunk_boundary(max_chars):
    text = "Priority support is included for every customer account. Only on the Enterprise plan."
    chunks = chunks_of(text, max_chars=max_chars)
    for fact in extract_facts(chunks, [c.chunk_id for c in chunks]):
        assert "Enterprise" in fact.text or "Priority" not in fact.text


def test_plan_heading_scopes_the_statement():
    facts = usable_facts("Enterprise plan\nSingle sign-on is included for every user.")
    assert facts.startswith("Enterprise plan: ")


@pytest.mark.parametrize("name", ["Product Roadmap", "Competitor Product Comparison", "Internal Pricing"])
def test_risky_documents_are_not_fact_sources(name):
    assert doc_kind(name) == "other"


@pytest.mark.parametrize("text", [
    "Get offline mobile access for your field team.",
    "See for yourself: your data stays inside europe.",
    "Get a money-back promise when you sign up.",
    "Get a month at no charge.",
    "Bring your salesforce data into one view.",
])
def test_words_outside_the_vocabulary_are_rejected(text):
    assert "vocabulary" in (screen(text, NAMES) or "") or screen(text, NAMES)


def test_b2b_hashtag_is_not_treated_as_a_number():
    assert screen("b2b", NAMES, action_only=False) is None
