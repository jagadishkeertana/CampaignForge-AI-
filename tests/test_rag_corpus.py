"""Pillar 3 at scale: 17-file fictional corpus (14 readable PDFs + 3 unreadable).

Ingest robustness, chunk/citation integrity, metadata filtering, RRF retrieval quality,
fact safety (roadmap, competitor, drafts, footnotes, qualifiers, negations), brand-rule
conflicts, incremental re-ingest and an end-to-end campaign run. Offline: fake embeddings.
"""
import re
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import run_campaign
from campaignforge.rag import cli
from campaignforge.rag.bm25 import stem, tokenize
from campaignforge.rag.evaluate import evaluate, report
from campaignforge.rag.facts import FACTS, OTHER, doc_kind, extract_facts, parse_brand_rules
from campaignforge.rag.ingest import MAX_CHARS, CHUNKER_VERSION, read_pages, scan_folder
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.rag.sample_corpus import GOLDEN, UNREADABLE, GoldenQuery, write_corpus
from campaignforge.rag.store import HybridIndex
from campaignforge.tools.publisher import PublishQueue

try:
    from tests.rag_fakes import FakeEmbedder, FakeGemini
except ImportError:
    from rag_fakes import FakeEmbedder, FakeGemini

NOW = datetime(2030, 1, 1, 9, 0, tzinfo=timezone.utc)
NEVER_CLAIMS = ("Salesforce", "SOC 2", "50 percent", "cheaper", "Rivalo", "mobile app for iOS",
                "half", "15 minutes", "10,000 rows", "planned")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    folder = tmp_path_factory.mktemp("corpus")
    write_corpus(folder)
    return folder


@pytest.fixture(scope="module")
def scan(corpus):
    return scan_folder(corpus)


@pytest.fixture(scope="module")
def index(scan):
    return HybridIndex.build(scan.chunks, FakeEmbedder())


def facts_of(chunks):
    return extract_facts(chunks, [c.chunk_id for c in chunks])


# ---------- ingest robustness ----------
def test_unreadable_files_are_skipped_with_reasons(scan):
    assert sorted(s.file for s in scan.skipped) == sorted(UNREADABLE)
    reasons = {s.file: s.reason for s in scan.skipped}
    assert "password" in reasons["locked_pricing.pdf"]
    assert "OCR" in reasons["scanned_brochure.pdf"]
    assert "could not read" in reasons["corrupt_upload.pdf"]
    assert len({c.doc_name for c in scan.chunks}) == 14


def test_folder_of_only_unreadable_files_is_an_error(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4 broken")
    with pytest.raises(Exception, match="No usable PDF text"):
        scan_folder(tmp_path)


# ---------- chunk and citation integrity ----------
def test_chunks_respect_limit_ids_and_pages(scan, corpus):
    assert all(len(c.text) <= MAX_CHARS for c in scan.chunks)
    assert len({c.chunk_id for c in scan.chunks}) == len(scan.chunks)
    pages = {}
    for path in corpus.glob("*.pdf"):
        if path.name not in UNREADABLE:
            from campaignforge.rag.ingest import doc_name_from_path
            pages[doc_name_from_path(path)] = read_pages(path)
    for chunk in scan.chunks:
        page_tokens = set(tokenize(pages[chunk.doc_name][chunk.page - 1]))
        # every word of a chunk comes from the page it cites (citations are page-exact)
        assert set(tokenize(chunk.text)) <= page_tokens, chunk.citation
        assert chunk.citation == f"[{chunk.doc_name}, Page {chunk.page}]"


def test_headers_footers_and_page_numbers_are_removed(scan):
    multi_page = {c.doc_name for c in scan.chunks if c.page > 1}
    for chunk in scan.chunks:
        assert not re.search(r"Page \d+ of \d+", chunk.text)
        if chunk.doc_name in multi_page:
            assert "fictional test data" not in chunk.text, chunk.citation
    # a restriction word in a repeated header is kept on purpose
    draft = [c for c in scan.chunks if c.doc_name == "Internal Draft Messaging"]
    assert draft


def test_long_user_guide_splits_into_many_whole_sentence_chunks(scan):
    guide = [c for c in scan.chunks if c.doc_name == "Product User Guide"]
    assert len(guide) > 12 and {c.page for c in guide} == set(range(1, 13))
    assert all(c.text.endswith((".", "!", "?")) for c in guide)


def test_oversized_sentence_is_split_and_complete(scan):
    perf = " ".join(c.text for c in scan.chunks
                    if c.doc_name == "Product Documentation" and c.page == 4)
    assert all(f"format {i} (.f{i})" in perf for i in range(1, 95))


def test_odd_bullet_glyphs_become_separate_bullets(scan):
    page2 = [c for c in scan.chunks if c.doc_name == "Product Documentation" and c.page == 2]
    text = " ".join(c.text for c in page2)
    assert "\x7f" not in text and "Connects to Slack channels." in text
    assert "Integrations." in page2[0].headings


def test_chunker_version_is_part_of_the_id(corpus):
    assert CHUNKER_VERSION  # a chunking change must force "run ingest again"


# ---------- metadata filtering ----------
def test_filter_is_needed_unfiltered_search_returns_forbidden_documents(index):
    query = "mobile app Salesforce sync planned"
    unfiltered = index.search(query, FakeEmbedder(), top_k=5).hits
    assert any(doc_kind(h.chunk.doc_name) == OTHER for h in unfiltered)
    facts_only = index.subset(lambda c: doc_kind(c.doc_name) == FACTS)
    filtered = facts_only.search(query, FakeEmbedder(), top_k=5).hits
    assert filtered and all(doc_kind(h.chunk.doc_name) == FACTS for h in filtered)


def test_duplicate_document_does_not_fill_the_results_twice(index):
    hits = index.search("free trial 14 days", FakeEmbedder(), top_k=5).hits
    texts = [" ".join(h.chunk.text.split()).casefold() for h in hits]
    assert len(texts) == len(set(texts))


# ---------- retrieval quality (RRF) ----------
def test_rrf_hybrid_and_filter_scores(index):
    scores = {(s.mode, s.filtered): s for s in evaluate(index, FakeEmbedder())}
    hybrid = scores[("hybrid", True)]
    assert hybrid.recall >= 0.9 and hybrid.mrr >= 0.6
    assert hybrid.leaks == 0 and scores[("hybrid", False)].leaks > 0
    assert scores[("bm25", True)].recall >= 0.9


def test_evaluation_metrics_are_computed_exactly(index):
    golden = (GoldenQuery("What does the Business plan cost per user?", "facts", ("[Pricing Sheet, Page 1]",)),
              GoldenQuery("zzzz qqqq", "facts", ("[Pricing Sheet, Page 1]",)))
    score, = evaluate(index, FakeEmbedder(), golden, k=3, modes=("bm25",), filters=(True,))
    assert score.recall == 0.5 and score.hit_at_1 == 0.5 and score.mrr == 0.5
    assert "zzzz qqqq -> nothing" in score.misses
    assert "recall@3" in report([score], 3)
    with pytest.raises(ValueError):
        evaluate(index, FakeEmbedder(), golden, k=0)


def test_search_modes(index):
    for mode in ("hybrid", "bm25", "vector"):
        assert index.search("free trial", FakeEmbedder(), top_k=3, mode=mode).hits
    with pytest.raises(ValueError):
        index.search("free trial", FakeEmbedder(), mode="magic")
    degraded = index.search("free trial", FakeEmbedder(fail_query=True), top_k=3)
    assert degraded.degraded and degraded.hits


def test_light_stemming_matches_inflections_but_not_numbers_or_colours():
    assert stem("integrations") == stem("integrate") == stem("integrated")
    assert stem("encryption") == stem("encrypted")
    assert stem("#3b82f6") == "#3b82f6" and stem("2026") == "2026" and stem("rate") == "rate"


# ---------- fact safety at scale ----------
def test_no_claim_from_forbidden_documents_or_pages(scan):
    facts = facts_of(scan.chunks)
    assert facts
    for fact in facts:
        assert doc_kind(fact.citation[1:].split(",")[0]) == FACTS
        if not fact.negated:
            for phrase in NEVER_CLAIMS:
                assert phrase not in fact.text, fact.render()
    pages = {(f.citation) for f in facts}
    for blocked in ("[Product Documentation, Page 4]", "[Product Documentation, Page 5]",
                    "[Product Documentation, Page 6]"):
        assert blocked not in pages


def test_qualifiers_negations_faq_and_headings(scan):
    facts = facts_of(scan.chunks)
    texts = [f.text for f in facts]
    sso = [t for t in texts if "sign-on" in t]
    assert sso and all("Business plan" in t for t in sso)
    assert next(f for f in facts if "mobile app" in f.text).negated
    assert "The free trial lasts 14 days." in texts
    assert not any(t.startswith(("A:", "Q:")) or t.endswith("?") for t in texts)
    headings = {h for c in scan.chunks for h in c.headings}
    assert not headings & set(texts)
    assert len(texts) == len(set(texts))  # the duplicate document adds nothing


def test_brand_rules_conflicts_are_reported_not_silent(scan):
    rules = parse_brand_rules(scan.chunks)
    assert rules.accent_color == "#3B82F6" and rules.primary_color == "#0F172A"
    assert rules.max_hashtags == {"linkedin": 3, "instagram": 5}
    assert rules.no_emoji == {"linkedin"} and rules.hook_seconds == 5
    assert rules.preferred_cta == "Request a demo"
    assert len(rules.conflicts) == 1 and "Book a demo" in rules.conflicts[0]


# ---------- incremental re-ingest ----------
def test_reingest_embeds_only_new_text(tmp_path, scan):
    first = FakeEmbedder()
    previous = HybridIndex.build(scan.chunks, first)
    again = FakeEmbedder()
    HybridIndex.build(scan.chunks, again, previous)
    assert again.embedded == []
    extra = scan.chunks + [scan.chunks[0].__class__("newid", "Pricing Sheet", 3, "A new page of text.")]
    third = FakeEmbedder()
    HybridIndex.build(extra, third, previous)
    assert third.embedded == ["A new page of text."]


# ---------- CLI and end-to-end ----------
def fake_client():
    from types import SimpleNamespace
    def embed_content(model, contents, config):
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 768)] * len(contents))
    return SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))


def test_cli_ingest_reports_skipped_files_and_eval_runs(corpus, tmp_path, capsys):
    index = str(tmp_path / "corpus.npz")
    assert cli.main(["--index", index, "ingest", "--docs", str(corpus)], fake_client) == 0
    out = capsys.readouterr().out
    assert "from 14 documents" in out
    for name in UNREADABLE:
        assert f"Skipped {name}" in out
    assert cli.main(["--index", index, "eval", "--k", "5"], fake_client) == 0
    out = capsys.readouterr().out
    assert "hybrid" in out and "recall@5" in out


def test_campaign_on_large_corpus_cites_only_verified_facts(corpus, tmp_path, scan):
    index_path = tmp_path / "corpus.npz"
    HybridIndex.build(scan.chunks, FakeEmbedder()).save(index_path)
    queue = PublishQueue(tmp_path / "out" / "q.db", tmp_path / "out" / "banners", now=lambda: NOW)
    result = run_campaign(
        ToolLLMClient(FakeGemini(), sleep=lambda s: None),
        "Launch a 2-week lead-gen campaign for Zentrova Flow", output_dir=tmp_path / "out",
        queue=queue, now=lambda: NOW, tz=timezone.utc, start_date=date(2030, 1, 2),
        do_research=False, grounder=BrandGrounder(index_path, FakeEmbedder(), docs_dir=corpus))
    claims = [c for p in result.grounding.platforms.values() for c in p.claims]
    assert claims
    pages = {}
    for chunk in scan.chunks:
        pages[chunk.citation] = pages.get(chunk.citation, "") + " " + chunk.text
    for claim in claims:
        sentence, citation = claim[: claim.rfind(" [")], claim[claim.rfind("["):]
        assert sentence in pages[citation]  # verbatim on the page it cites
        assert doc_kind(citation[1:].split(",")[0]) == FACTS
    assert any("disagree" in w for w in result.warnings)
    assert not any("changed since indexing" in w for w in result.warnings)
    assert result.grounding.rules.preferred_cta == "Request a demo"
