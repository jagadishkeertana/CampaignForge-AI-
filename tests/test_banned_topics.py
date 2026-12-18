"""Fix 1 (v3): banned-topic brand rules ("Never mention pricing") are enforced, not just noted.

The v2 benchmark found br-no-pricing loop r2 leaking "$49 per user per month": the rule was a
note, and the cited price fact passed every check. Now the rule is a typed banned_topic and is
enforced in three places: the grounding drops matching facts, CopyChecker blocks the topic in
cited and uncited lines, and the critic's BANNED_TOPIC hard check names the term.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from campaignforge.evals import metrics as M
from campaignforge.evals.schema import rules_from_statement
from campaignforge.memory.apply import merge_rules
from campaignforge.memory.parse import parse_statement
from campaignforge.memory.rules import BrandRule, StoredRule
from campaignforge.rag.cited_copy import CitedLine, CopyChecker, document_terms, product_names
from campaignforge.rag.facts import FACTS, BrandRules, blocked_names, doc_kind, extract_facts
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import BrandGrounder, Grounding
from campaignforge.rag.sample_corpus import write_corpus
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.topics import canonical_topic, find_banned_topic, priced_plan_names, split_topics
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio import critic
from campaignforge.studio.state import HardCheck

try:
    from tests.eval_fakes import FACT, START, TEXT, make_run, scenario
except ImportError:  # pragma: no cover
    from eval_fakes import FACT, START, TEXT, make_run, scenario

PRICE_FACT = "The Team plan costs 49 US dollars per user per month."
PRICING = {"pricing": []}
LI, IG = Platform.LINKEDIN, Platform.INSTAGRAM


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    folder = tmp_path_factory.mktemp("corpus")
    write_corpus(folder)
    chunks = load_folder(folder)
    facts = extract_facts(chunks, [c.chunk_id for c in chunks if doc_kind(c.doc_name) == FACTS])
    return chunks, facts


def checker(corpus, banned=None):
    chunks, facts = corpus
    return CopyChecker(facts, blocked_names(chunks), document_terms(chunks), names=product_names(chunks),
                       banned_topics=banned)


def fact_id(corpus, text):
    return next(f.fact_id for f in corpus[1] if f.text == text)


# ---------- the rule ------------------------------------------------------------------------
@pytest.mark.parametrize("statement, topics", [
    ("Never mention pricing", ["pricing"]),
    ("Do not discuss prices.", ["pricing"]),
    ("Avoid mentioning the roadmap", ["roadmap"]),
    ("Never talk about competitors", ["competitors"]),
    ("Do not discuss pricing or discounts", ["pricing", "discounts"]),
    ("Never mention Project Atlas", ["project atlas"]),            # unknown topic: its own words
])
def test_never_mention_rules_become_typed_banned_topics(statement, topics):
    rules = parse_statement(statement).rules
    assert [(r.key, r.value) for r in rules] == [("banned_topic", t) for t in topics]


def test_avoid_emojis_is_still_an_emoji_rule_not_a_topic():
    assert [r.key for r in parse_statement("Avoid emojis on LinkedIn").rules] == ["no_emoji"]


def test_scenario_rule_is_enforceable_and_memory_merges_it():
    [rule] = rules_from_statement("Never mention pricing")
    assert (rule.key, rule.value) == ("banned_topic", "pricing")
    stored = StoredRule(**rule.model_dump(), id=1, created_at="2030-01-01")
    assert merge_rules(BrandRules(), [stored]).banned_topics == {"pricing"}


def test_canonical_and_split_topics():
    assert canonical_topic("The prices in posts") == "pricing"
    assert canonical_topic("  Pricing details ") == "pricing"
    assert split_topics("pricing, roadmap and competitors") == ["pricing", "roadmap", "competitors"]


# ---------- the lexicon --------------------------------------------------------------------
@pytest.mark.parametrize("line, term", [
    ("Plans from $49 per user per month.", "$49"),
    ("Only 49 US dollars a seat.", "49 US dollars"),
    ("Billed per seat, monthly.", "Billed"),
    ("Start your free trial today.", "free trial"),
    ("Try it free for 14 days.", "Try it free"),
    ("Save 20% off this week.", "20% off"),
    ("Ask about our discount.", "discount"),
    ("Clear pricing for growing teams.", "pricing"),
    ("No hidden fees.", "fees"),
])
def test_pricing_lexicon_finds_the_term(line, term):
    assert find_banned_topic(line, PRICING) == ("pricing", term)


@pytest.mark.parametrize("line", [
    "Book a 15-minute workflow demo.",
    "Zentrova Flow connects to Slack and Google Sheets.",
    "Clear handoffs for operations teams.",
    "See how approvals move in one place.",
])
def test_pricing_lexicon_leaves_ordinary_lines_alone(line):
    assert find_banned_topic(line, PRICING) is None


def test_priced_plan_names_count_as_pricing_on_their_own():
    plans = priced_plan_names([PRICE_FACT + " Zentrova Flow syncs with Slack. The Business plan costs 99 US dollars."])
    assert plans == ["Team plan", "Business plan"]
    assert find_banned_topic("Start on the Team plan.", {"pricing": plans}) == ("pricing", "Team plan")


def test_unknown_topic_matches_its_literal_words_only():
    topics = {"project atlas": []}
    assert find_banned_topic("Project Atlas lands next month.", topics) == ("project atlas", "Project Atlas")
    assert find_banned_topic("Atlas of workflows.", topics) is None


# ---------- (a) grounding: price facts never reach the writer ------------------------------
def test_grounding_drops_price_facts_and_records_them_as_excluded(corpus):
    chunks, facts = corpus
    result = Grounding(rules=BrandRules(banned_topics={"pricing"}), facts=list(facts),
                       guidance=["Lead with a demo. [Brand Guide, Page 1]",
                                 "Mention the 49 US dollars price. [Brand Guide, Page 2]"])
    BrandGrounder._drop_banned_topics(SimpleNamespace(chunks=chunks), result)
    assert all(find_banned_topic(f.text, result.banned_topics) is None for f in result.facts)
    assert PRICE_FACT not in {f.text for f in result.facts}
    assert any(PRICE_FACT in e.text and "banned topic 'pricing'" in e.reason for e in result.excluded)
    assert result.guidance == ["Lead with a demo. [Brand Guide, Page 1]"]
    assert "Team plan" in result.banned_topics["pricing"]
    assert any(w.startswith("Banned topic (pricing)") for w in result.warnings)


def test_grounding_keeps_price_facts_without_the_rule(corpus):
    chunks, facts = corpus
    result = Grounding(facts=list(facts))
    BrandGrounder._drop_banned_topics(SimpleNamespace(chunks=chunks), result)
    assert PRICE_FACT in {f.text for f in result.facts} and result.banned_topics == {}


# ---------- (b) CopyChecker: cited AND uncited ---------------------------------------------
def test_a_cited_49_dollar_line_is_allowed_without_the_rule(corpus):
    line = CitedLine(text="The Team plan costs 49 US dollars per user per month.",
                     fact_ids=[fact_id(corpus, PRICE_FACT)])
    assert checker(corpus).check(line).ok


def test_a_cited_49_dollar_line_is_blocked_when_the_rule_exists(corpus):
    line = CitedLine(text="The Team plan costs 49 US dollars per user per month.",
                     fact_ids=[fact_id(corpus, PRICE_FACT)])
    result = checker(corpus, PRICING).check(line)
    assert not result.ok and result.reason.startswith("mentions the banned topic 'pricing'")
    assert result.reason.endswith("a brand rule forbids it")


@pytest.mark.parametrize("text", ["Clear pricing for growing teams.", "Start your free trial today.",
                                  "Plans from $49 per user per month."])
def test_uncited_price_talk_is_blocked_by_the_rule_and_named(corpus, text):
    reason = checker(corpus, PRICING).check(CitedLine(text=text)).reason
    assert reason.startswith("mentions the banned topic 'pricing'")
    # Without the rule these are still caught, but only as generic claim wording or numbers.
    assert "banned topic" not in (checker(corpus).check(CitedLine(text=text)).reason or "")


def test_other_cited_lines_still_pass_with_the_rule(corpus):
    other = next(f for f in corpus[1] if not f.negated and find_banned_topic(f.text, PRICING) is None)
    assert checker(corpus, PRICING).check(CitedLine(text=other.text, fact_ids=[other.fact_id])).ok


# ---------- (c) critic hard check and the br-no-pricing metric -----------------------------
@pytest.fixture(scope="module")
def docs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("brand_docs")
    write_samples(folder)
    return folder


def no_pricing(tmp_path, docs, **kw):
    sc = scenario(id="br-no-pricing", category="brand_rule", brand_rules=["Never mention pricing"],
                  expected_platforms=["linkedin", "instagram"],
                  must_not_contain=["49 US dollars", "$49", "per user per month"])
    folder = make_run(tmp_path / "run", platforms=[LI, IG], budget=2800.0, **kw)
    return M.compute_metrics(folder, sc, start_date=START, docs_dir=docs), folder


def test_br_no_pricing_state_passes_with_no_price_text(tmp_path, docs):
    m, _ = no_pricing(tmp_path, docs)
    assert all(a.brand_ok for a in m.assets), m.failures


def test_br_no_pricing_state_fails_when_a_price_leaks_and_names_the_term(tmp_path, docs):
    leak = TEXT[IG].replace("Clarity speeds you up.", "Plans from $49 per user per month.")
    m, folder = no_pricing(tmp_path, docs, text={IG: leak})
    assert not next(a for a in m.assets if a.platform == IG).brand_ok
    assert next(a for a in m.assets if a.platform == LI).brand_ok
    assert any("banned topic 'pricing': '$49'" in f for f in m.failures)

    state = M.load_state(folder)
    rules = [BrandRule(key="banned_topic", value="pricing", statement="Never mention pricing")]
    report = critic.run_hard_checks(state, IG, rules)
    [detail] = report.details[HardCheck.BANNED_TOPIC][:1]
    assert "'$49'" in detail and HardCheck.BANNED_TOPIC in report.failures


def test_critic_check_uses_the_grounding_topics_without_a_memory_rule(tmp_path):
    folder = make_run(tmp_path / "run", platforms=[LI],
                      text={LI: TEXT[LI].replace("Clear workflows help.", "Start on the Team plan.")})
    state = M.load_state(folder)
    state = state.model_copy(update={"grounding": state.grounding.model_copy(
        update={"banned_topics": {"pricing": ["Team plan"]}})})
    report = critic.run_hard_checks(state, LI, [])
    assert any("'Team plan'" in d for d in report.details.get(HardCheck.BANNED_TOPIC, []))
    assert FACT  # the cited product line itself is not about pricing
