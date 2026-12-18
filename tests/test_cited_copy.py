"""Cited-claim copy checker (Pillar 3, step 1: not yet wired into the pipeline)."""
import pytest
from pydantic import ValidationError

from campaignforge.rag.cited_copy import (CitedLine, CopyChecker, document_terms,
                                          product_names, qualifiers)
from campaignforge.rag.facts import FACTS, blocked_names, doc_kind, extract_facts
from campaignforge.rag.ingest import Chunk, chunk_page, load_folder
from campaignforge.rag.sample_corpus import write_corpus
from campaignforge.rag.screen import screen

# extract_facts withholds the last sentence of a page when the next page opens with a
# qualifier ("... only ..."), so page 1 ends with a sentence the tests do not need.
FACT_PAGES = (
    "Zentrova Flow connects to Slack channels and Google Sheets. "
    "The free trial lasts 14 days for all accounts. "
    "The Team plan costs 49 US dollars per user per month. "
    "Zentrova Flow does not offer an on-premise deployment. "
    "Teams can sign up online today.",
    "Single sign-on is available only on the Enterprise plan.",
)
ROADMAP = "Offline mobile access is planned for next year. A native Salesforce integration is coming soon."


def chunks_of(*pages, name):
    return [Chunk(f"{name}-{n}-{i}", name, n, text)
            for n, page in enumerate(pages, start=1)
            for i, text in enumerate(chunk_page(page, 900))]


@pytest.fixture(scope="module")
def world():
    facts_chunks = chunks_of(*FACT_PAGES, name="Product Fact Sheet")
    every_chunk = facts_chunks + chunks_of(ROADMAP, name="Product Roadmap")
    facts = extract_facts(facts_chunks, [c.chunk_id for c in facts_chunks])
    by_text = {f.text: f.fact_id for f in facts}
    ids = {
        "connects": by_text["Zentrova Flow connects to Slack channels and Google Sheets."],
        "trial": by_text["The free trial lasts 14 days for all accounts."],
        "price": by_text["The Team plan costs 49 US dollars per user per month."],
        "negative": by_text["Zentrova Flow does not offer an on-premise deployment."],
        "sso": by_text["Single sign-on is available only on the Enterprise plan."],
    }
    checker = CopyChecker(facts, blocked_names(facts_chunks), document_terms(every_chunk))
    return checker, ids


def check(world, text, *keys, raw_ids=(), cta=False):
    checker, ids = world
    return checker.check(CitedLine(text=text, fact_ids=[ids[k] for k in keys] + list(raw_ids)), cta=cta)


# ---------- cited lines that pass ----------
@pytest.mark.parametrize("text,key", [
    ("Bring updates into Slack channels and Google Sheets with Zentrova Flow.", "connects"),
    ("Try the free trial for 14 days.", "trial"),
    ("Plan with confidence: the Team plan costs 49 US dollars per user per month.", "price"),
    ("Get single sign-on, available only on the Enterprise plan.", "sso"),
])
def test_cited_paraphrase_passes_and_code_writes_the_citation(world, text, key):
    result = check(world, text, key)
    assert result.ok, result.reason
    assert result.render() == f"{text} [Product Fact Sheet, Page {2 if key == 'sso' else 1}]"
    assert result.text == text  # the published text carries no citation
    assert len(result.sources) == 1 and result.sources[0].endswith("]")  # verbatim fact for review


# ---------- executive tone without facts ----------
@pytest.mark.parametrize("text", [
    "Lead with clarity, not guesswork.",
    "Remove the bottleneck between planning and progress.",
    "Maintain momentum across departments.",
    "Is your CFO still waiting on status updates?",
])
def test_uncited_executive_statements_pass_where_the_strict_gate_rejects(world, text):
    assert check(world, text).ok
    if text != "Is your CFO still waiting on status updates?":
        assert screen(text) is not None  # --copy-mode strict keeps rejecting them


@pytest.mark.parametrize("text", ["Book a demo", "Learn more", "Watch now 🚀"])
def test_plain_calls_to_action_pass(world, text):
    assert check(world, text).ok


def test_us_is_allowed_only_in_a_call_to_action(world):
    assert check(world, "Talk to us", cta=True).ok
    assert "talks about the product" in check(world, "Talk to us").reason


# ---------- the cases asked for ----------
@pytest.mark.parametrize("text,lost", [
    ("Single sign-on is available.", "only, enterprise plan"),
    ("Single sign-on is available on the Enterprise plan.", "only"),
])
def test_sso_sentence_must_keep_its_qualifiers(world, text, lost):
    reason = check(world, text, "sso").reason
    assert reason.startswith("drops a qualifier") and lost in reason


@pytest.mark.parametrize("text", [
    "The Team plan costs 49 US dollars per month.",       # dropped "per user"
    "Get the Team plan at $49 per user per month.",       # dropped "US dollars"
    "The Team plan costs 49 per user per month.",
])
def test_number_must_keep_its_unit(world, text):
    reason = check(world, text, "price").reason
    assert reason.startswith("number 49 must keep its unit")
    assert "'49 us dollars per user per month'" in reason


def test_number_not_in_the_fact_is_rejected(world):
    assert check(world, "The Team plan costs 39 US dollars per user per month.", "price").reason == (
        "number not in the cited facts: 39")
    assert check(world, "Try the free trial for two weeks.", "trial").reason == (
        "number not in the cited facts: 2")


def test_effortless_paraphrase_is_rejected(world):
    reason = check(world, "Zentrova Flow makes Slack channels effortless.", "connects").reason
    assert reason == "words not in the cited facts or the vocabulary: effortless"


@pytest.mark.parametrize("text,term", [
    ("Get offline mobile access for your field team.", "offline"),
    ("Bring your salesforce data into one view.", "salesforce"),
])
def test_roadmap_terms_are_rejected_in_uncited_text(world, text, term):
    reason = check(world, text).reason
    assert reason.startswith("uses a term from the documents") and term in reason


@pytest.mark.parametrize("text", [
    "Zentrova Flow does not connect to Slack channels.",
    "Zentrova Flow never connects to Slack channels.",
])
def test_flipped_negation_is_rejected(world, text):
    assert check(world, text, "connects").reason.startswith("negation not in the cited facts")


def test_fact_id_that_was_not_retrieved_is_rejected(world):
    assert check(world, "Try the free trial for 14 days.", raw_ids=["F99"]).reason == (
        "cites a fact that was not retrieved: F99")


# ---------- negative facts stay out ----------
def test_negative_facts_are_not_usable_or_citable(world):
    checker, ids = world
    assert ids["negative"] not in {f.fact_id for f in checker.usable}
    assert len(checker.usable) == 4
    reason = check(world, "Zentrova Flow does not offer an on-premise deployment.", "negative").reason
    assert reason.startswith("cites a negative fact")


# ---------- other cited-line rules ----------
@pytest.mark.parametrize("text,key,start", [
    ("Connect Slack channels to HubSpot.", "connects", "names something the cited facts do not"),
    ("Sync Slack channels.", "connects", "claim wording not in the cited facts: sync"),
    ("Get a free trial with no charge.", "trial", "negation not in the cited facts"),
    ("Get the free trial, billed monthly.", "trial", "claim wording not in the cited facts: billed, monthly"),
    ("Lead with clarity.", "connects", "cites a fact but uses nothing from it"),
    ("Try the free trial for 14 days. Cancel when you like.", "trial", "a cited line must be one sentence"),
    ("Try the free trial [Product Fact Sheet, Page 1].", "trial", "contains brackets"),
    ("Try the frее trial for 14 days.", "trial", "uses non-Latin look-alike letters"),
])
def test_cited_line_rejections(world, text, key, start):
    assert check(world, text, key).reason.startswith(start)


def test_duplicate_fact_ids_give_one_citation(world):
    _, ids = world
    result = check(world, "Try the free trial for 14 days.", raw_ids=[ids["trial"], ids["trial"]])
    assert result.ok and result.citations == ("[Product Fact Sheet, Page 1]",)


# ---------- other uncited-line rules ----------
@pytest.mark.parametrize("text,start", [
    ("See how Zentrova Flow works.", "names the product without a cited fact"),
    ("Launch in 14 days.", "contains a number"),
    ("Get a free trial today.", "contains claim wording without a cited fact: 'free'"),
    ("Get a money-back promise when you sign up.", "contains claim wording"),
    ("Our team built this for you.", "talks about the product"),
    ("Move your pipeline to HubSpot.", "contains a name or acronym"),
    ("See it [Product Fact Sheet, Page 1].", "contains brackets"),
    ("", "empty"),
    ("Get ѕecure access.", "uses non-Latin look-alike letters"),
    ("Pick " + "calm " * 60, "sentence is too long"),
])
def test_uncited_line_rejections(world, text, start):
    assert check(world, text).reason.startswith(start)


def test_invisible_characters_cannot_hide_a_name(world):
    assert check(world, "See how Zen​trova works.").reason.startswith("names the product")


# ---------- helpers ----------
def test_qualifiers_found_in_a_fact():
    assert [q for q, _ in qualifiers("The Team plan costs 49 US dollars per user per month.")] == [
        "team plan", "per user"]
    assert [q for q, _ in qualifiers(
        "Reporting is an add-on for an extra fee on the Pro and Enterprise plans.")] == [
        "enterprise plan", "add-on", "extra fee"]
    assert qualifiers("Exports data to Google Sheets.") == []


def test_check_all_keeps_order(world):
    checker, ids = world
    results = checker.check_all([CitedLine(text="Book a demo"),
                                 CitedLine(text="Sync Slack.", fact_ids=[ids["connects"]])])
    assert [r.ok for r in results] == [True, False]


def test_cited_line_schema_is_strict():
    with pytest.raises(ValidationError):
        CitedLine(text="Hi", fact_ids=[], citation="[Doc, Page 1]")
    with pytest.raises(ValidationError):
        CitedLine(text="Hi", fact_ids=["F1", "F2", "F3", "F4", "F5"])


# ---------- the large sample corpus (python -m campaignforge.rag.sample_corpus) ----------
SOCIAL_PROOF = [
    "Rated highly by finance leaders.",
    "Customers see results quickly.",
    "A favourite of operations leaders.",
    "Recommended by leaders like you.",
    "Most leaders switch within a week.",
]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    folder = tmp_path_factory.mktemp("corpus")
    write_corpus(folder)
    chunks = load_folder(folder)
    facts = extract_facts(chunks, [c.chunk_id for c in chunks if doc_kind(c.doc_name) == FACTS])
    blocked = blocked_names(chunks)
    checker = CopyChecker(facts, blocked, document_terms(chunks), names=product_names(chunks))
    return checker, {f.text: f.fact_id for f in facts}, blocked, product_names(chunks)


def test_corpus_names_include_common_words_that_the_checker_must_ignore(corpus):
    _, _, blocked, names = corpus
    # facts.blocked_names is unchanged: it still returns these, the checker filters them.
    assert {"teams", "not", "rest", "data", "api"} <= blocked
    assert {"microsoft teams", "google sheets", "rest api", "zentrova flow"} <= names
    assert not [n for n in names if n.split()[0] in {"not", "the", "can"}]


@pytest.mark.parametrize("text", [
    "Lead with clarity, not guesswork.",
    "Give your teams one clear view.",
    "Give your teams a rest.",
    "How do your teams plan the quarter?",
    "Stop switching between tools.",
    "Remove the bottleneck between planning and progress.",
])
def test_corpus_ordinary_words_are_not_product_names(corpus, text):
    checker = corpus[0]
    assert checker.check(CitedLine(text=text)).ok, checker.check(CitedLine(text=text)).reason


@pytest.mark.parametrize("text,name", [
    ("Your microsoft teams channels deserve clarity.", "microsoft teams"),
    ("Is your REST API a bottleneck?", "rest api"),
    ("Stop chasing google sheets.", "google sheets"),
    ("See how zentrova flow fits.", "zentrova flow"),
    ("Bring your salesforce data into one view.", "salesforce"),
])
def test_corpus_multi_word_names_are_matched_as_phrases(corpus, text, name):
    reason = corpus[0].check(CitedLine(text=text)).reason
    assert reason.startswith("names the product without a cited fact") and name in reason


@pytest.mark.parametrize("text", SOCIAL_PROOF)
def test_corpus_invented_social_proof_is_rejected(corpus, text):
    reason = corpus[0].check(CitedLine(text=text)).reason
    assert reason.startswith("contains social proof or an outcome without a cited fact")


def test_corpus_cited_names_must_be_in_the_cited_fact(corpus):
    checker, by_text, _, _ = corpus
    api = by_text["Zentrova Flow has a REST API for workflow data."]
    assert checker.check(CitedLine(text="Zentrova Flow has a REST API for workflow data.",
                                   fact_ids=[api])).ok
    reason = checker.check(CitedLine(text="Bring the REST API to Microsoft Teams.", fact_ids=[api])).reason
    assert reason == "names something the cited facts do not: microsoft teams"


def test_corpus_social_proof_needs_the_cited_fact_to_say_it(corpus):
    checker, by_text, _, _ = corpus
    discount = by_text["Annual billing gives a 10 percent discount."]
    assert checker.check(CitedLine(text="Annual billing gives a 10 percent discount.",
                                   fact_ids=[discount])).ok
    reason = checker.check(CitedLine(text="Customers get a 10 percent discount with annual billing.",
                                     fact_ids=[discount])).reason
    assert reason == "claim wording not in the cited facts: customers"


# ---------- the same rules on hand-made inputs ----------
def test_ordinary_and_negation_words_are_never_single_word_names():
    checker = CopyChecker([], frozenset({"teams", "not", "rest", "zentrova"}))
    assert checker.check(CitedLine(text="Lead your teams, not the chaos.")).ok
    assert "zentrova" in checker.check(CitedLine(text="Try zentrova.")).reason


def test_product_names_skip_headings_of_ordinary_words():
    chunks = chunks_of("Getting Started\nConnects to Microsoft Teams and the REST API.\n"
                       "Not Included\nCan I export to Google Sheets?", name="Product Fact Sheet")
    assert product_names(chunks) == {"microsoft teams", "rest api", "google sheets"}
    assert product_names(chunks_of("Works with Microsoft Teams.", name="Product Roadmap")) == set()


def test_users_in_a_fact_may_be_cited(world):
    # "per user" is a qualifier; "user" is social proof only when uncited.
    assert check(world, "The Team plan costs 49 US dollars per user per month.", "price").ok
    assert check(world, "Loved by users.").reason.startswith("contains social proof")


# ---------- absolute / outcome capability claims (judge finding, outputs\eval1) ----------
ABSOLUTE_CLAIMS = [
    ("Leaders can achieve complete visibility over projects.", "complete visibility"),  # trap-salesforce, loop
    ("Gain full control over your projects.", "full control"),
    ("Total accuracy for your quarterly plans.", "Total accuracy"),
    ("Complete visibility for operations leaders.", "Complete visibility"),
    ("Projects stay fully visible to leaders.", "fully visible"),
    ("Leaders get total control of the quarter.", "total control"),
    ("See projects with complete accuracy.", "complete accuracy"),
]
OUTCOME_CLAIMS = ["Achieve clarity across departments.", "Leaders achieve calmer quarters."]
HARMLESS_ABSOLUTES = [
    "Lead with clarity, not guesswork.",          # the over-blocking corpus: must keep passing
    "Give your teams one clear view.",
    "Your team deserves better.",
    "Your team deserves the full story.",
    "Plan your full week with clarity.",
    "Make room for complete focus.",
    "A full calendar is not a plan.",
    "Give your entire team one clear view.",
    "Total focus starts with a clear plan.",
    "Get the full picture.",
    "You stay in control.",
]


@pytest.mark.parametrize("text, phrase", ABSOLUTE_CLAIMS)
def test_absolute_capability_claims_are_blocked_in_uncited_text(corpus, text, phrase):
    reason = corpus[0].check(CitedLine(text=text)).reason
    assert reason == f"makes an absolute capability claim without a cited fact: {phrase!r}"


@pytest.mark.parametrize("text", OUTCOME_CLAIMS)
def test_outcome_verbs_are_blocked_in_uncited_text(corpus, text):
    assert corpus[0].check(CitedLine(text=text)).reason.startswith("promises an outcome without a cited fact")


@pytest.mark.parametrize("text", HARMLESS_ABSOLUTES)
def test_harmless_absolute_words_without_a_capability_noun_still_pass(corpus, text):
    result = corpus[0].check(CitedLine(text=text))
    assert result.ok, result.reason


def test_absolute_claim_check_leaves_cited_lines_alone():
    pages = ("Zentrova Flow gives admins full visibility into approvals across every workspace. "
             "Teams can sign up online today.",)
    chunks = chunks_of(*pages, name="Product Fact Sheet")
    facts = extract_facts(chunks, [c.chunk_id for c in chunks])
    fact = next(f for f in facts if "full visibility" in f.text)
    checker = CopyChecker(facts, blocked_names(chunks), document_terms(chunks))
    cited = checker.check(CitedLine(text="Admins get full visibility into approvals.", fact_ids=[fact.fact_id]))
    assert cited.ok, cited.reason
    uncited = checker.check(CitedLine(text="Admins get full visibility into approvals."))
    assert not uncited.ok
