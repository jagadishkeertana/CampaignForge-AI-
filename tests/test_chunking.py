"""Chunking: sentence boundaries, overlap, long sentences, headings, PDF pages, running
headers/footers, citations and the CLI output. Offline: no network, no API key."""
import re
from types import SimpleNamespace

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from campaignforge.rag import cli
from campaignforge.rag.facts import extract_facts
from campaignforge.rag.ingest import (
    MAX_CHARS, OVERLAP_MAX_SHARE, chunk_page, find_boilerplate, folder_boilerplate,
    load_folder, load_pdf, split_sentences, strip_boilerplate)
from campaignforge.rag.sample_docs import NOTICE, write_samples

TERMINAL = (".", "!", "?")


def sentences(n, words=10, start=0):
    return [f"Sentence {i} " + " ".join(["detail"] * (words - 3)) + " here."
            for i in range(start, start + n)]


def write_pdf(path, pages):
    """One PDF page per list of lines, drawn top to bottom (keeps extraction order exact)."""
    c = canvas.Canvas(str(path), pagesize=A4)
    for lines in pages:
        y = 800
        for line in lines:
            c.drawString(40, y, line)
            y -= 14
        c.showPage()
    c.save()
    return path


def all_sentences(chunks):
    out = []
    for chunk in chunks:
        out += split_sentences(chunk)
    return out


# ---------- sentence boundaries ----------
def test_long_paragraph_chunks_start_and_end_on_sentence_boundaries():
    text = " ".join(sentences(40))
    chunks = chunk_page(text, 300)
    assert len(chunks) > 3
    for chunk in chunks:
        assert len(chunk) <= 300
        assert chunk.endswith(TERMINAL)
        assert chunk.startswith("Sentence ")
    # nothing lost, nothing invented, order kept (overlap aside)
    unique = list(dict.fromkeys(all_sentences(chunks)))
    assert unique == sentences(40)


@pytest.mark.parametrize("text, expected", [
    ("Acme Corp. builds tools. Ask Dr. Lee about it.", ["Acme Corp. builds tools.", "Ask Dr. Lee about it."]),
    ("It ships approx. three times a year.", ["It ships approx. three times a year."]),
    ("Billing starts Jan. 5 each year.", ["Billing starts Jan. 5 each year."]),
    ('He said "Book a demo." Then he left.', ['He said "Book a demo."', "Then he left."]),
    ("Version 2.5 is out. It is stable!", ["Version 2.5 is out.", "It is stable!"]),
    ("Plans (see p. 4) vary. Ask us.", ["Plans (see p. 4) vary.", "Ask us."]),
])
def test_sentence_splitting(text, expected):
    assert split_sentences(text) == expected


def test_pdf_line_wraps_and_hyphenation_are_rejoined():
    page = "The Team plan costs 49 US dollars per user per\nmonth. The free trial lasts four-\nteen days."
    assert chunk_page(page) == [
        "The Team plan costs 49 US dollars per user per month. The free trial lasts fourteen days."]


# ---------- overlap ----------
def test_overlap_is_one_short_sentence_within_a_section():
    chunks = chunk_page(" ".join(sentences(30)), 300)
    for before, after in zip(chunks, chunks[1:]):
        last = split_sentences(before)[-1]
        first = split_sentences(after)[0]
        assert first == last  # exactly one sentence repeated
        assert split_sentences(after)[1] != split_sentences(before)[-2] if len(split_sentences(before)) > 1 else True
        assert len(first) <= 300 * OVERLAP_MAX_SHARE


def test_total_duplication_stays_small():
    text = " ".join(sentences(60))
    chunks = chunk_page(text, MAX_CHARS)
    duplicated = sum(len(c) for c in chunks) - len(text)
    assert duplicated <= 0.15 * len(text)


def test_long_sentences_are_not_used_as_overlap():
    long_sentence = "This one is long " + "and wordy " * 12 + "today."  # > 30% of 300
    text = " ".join(sentences(4) + [long_sentence] + sentences(4, start=4))
    chunks = chunk_page(text, 300)
    assert sum(long_sentence in c for c in chunks) == 1


def test_no_overlap_into_a_new_section():
    page = "Overview\n" + " ".join(sentences(5)) + "\nPricing\n" + " ".join(sentences(5, start=5))
    chunks = chunk_page(page, 320)
    pricing = next(c for c in chunks if c.startswith("Pricing."))
    assert pricing.startswith("Pricing. Sentence 5 ")  # no sentence from Overview leaks in


# ---------- headings and bullets ----------
def test_a_heading_never_ends_a_chunk():
    for size in range(120, 400, 20):
        page = "\n".join(["Overview", " ".join(sentences(4)), "Integrations",
                          "• Connects to Slack channels", "• Exports data to Google Sheets",
                          "Pricing", " ".join(sentences(3, start=4))])
        chunks = chunk_page(page, size)
        for chunk in chunks[:-1]:
            assert not chunk.endswith(("Overview.", "Integrations.", "Pricing.")), (size, chunk)


def test_heading_after_a_paragraph_is_recognised():
    page = "Overview\nThe product is fast.\nRoadmap\nSalesforce sync ships next year.\nEnd."
    assert chunk_page(page) == [
        "Overview. The product is fast. Roadmap. Roadmap: Salesforce sync ships next year. End."]


def test_wrapped_sentence_ending_in_short_line_is_not_a_heading():
    page = "Our product connects every team to\nGoogle Sheets\nand Slack in minutes."
    assert chunk_page(page) == ["Our product connects every team to Google Sheets and Slack in minutes."]


def test_bullets_stay_whole_and_keep_their_lead_in():
    page = "Not included:\n• On-premise deployment for large customers\n• Phone support\nEnd of list."
    chunk, = chunk_page(page)
    assert "Not included: On-premise deployment for large customers." in chunk
    assert "Not included: Phone support." in chunk


# ---------- oversized sentences ----------
def test_oversized_sentence_is_split_at_clause_punctuation_and_loses_nothing():
    sentence = ("The Team plan costs 49 US dollars per user per month; the Business plan costs "
                "99 US dollars per user per month, billed annually, with a minimum of ten seats, "
                "and includes priority support and onboarding sessions for every new workspace.")
    chunks = chunk_page(sentence, 120)
    assert all(len(c) <= 120 for c in chunks)
    assert chunks[0].endswith(";") or chunks[0].endswith(",")
    assert " ".join(chunks).split() == sentence.split()


def test_unbroken_text_is_hard_wrapped_without_loss():
    chunks = chunk_page("x" * 250, 100)
    assert "".join(chunks) == "x" * 250 and all(len(c) <= 100 for c in chunks)


# ---------- balanced sizes ----------
def test_no_tiny_tail_chunk():
    chunks = chunk_page(" ".join(sentences(13)), 300)  # greedy packing leaves a 1-sentence tail
    sizes = [len(c) for c in chunks]
    assert min(sizes) >= 0.5 * max(sizes), sizes


def test_short_page_is_one_chunk():
    assert chunk_page("Short page. Two sentences.") == ["Short page. Two sentences."]


# ---------- PDF pages, citations, running headers ----------
def test_pdf_pages_and_citations_are_exact(tmp_path):
    page1 = ["ACME HANDBOOK", *[" ".join(sentences(2, start=i)) for i in range(0, 40, 2)], "Page 1 of 2"]
    page2 = ["ACME HANDBOOK", "The free trial lasts 14 days.", "Page 2 of 2"]
    pdf = write_pdf(tmp_path / "product_fact_sheet.pdf", [page1, page2])
    chunks = load_pdf(pdf, max_chars=400)
    assert {c.page for c in chunks} == {1, 2}
    assert len([c for c in chunks if c.page == 1]) > 1
    assert all(c.citation == f"[Product Fact Sheet, Page {c.page}]" for c in chunks)
    page2_chunks = [c for c in chunks if c.page == 2]
    assert [c.text for c in page2_chunks] == ["The free trial lasts 14 days."]
    assert not any("ACME HANDBOOK" in c.text or "Page 1 of 2" in c.text for c in chunks)
    assert not any("Sentence" in c.text for c in page2_chunks)  # no text crosses a page
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert [c.chunk_id for c in load_pdf(pdf, max_chars=400)] == [c.chunk_id for c in chunks]


def test_sample_notice_is_removed_from_every_chunk(tmp_path):
    write_samples(tmp_path)
    chunks = load_folder(tmp_path)
    assert chunks and not any(NOTICE in c.text for c in chunks)
    assert folder_boilerplate(tmp_path) == [NOTICE]
    price = next(c for c in chunks if "49 US dollars" in c.text)
    assert price.text.startswith("The Team plan costs") and price.page == 2


def test_repeated_body_sentence_and_single_page_doc_are_kept(tmp_path):
    write_pdf(tmp_path / "product_fact_sheet.pdf", [
        ["Overview", "The product is fast.", "It syncs hourly.", "The product is fast.", "End."]])
    chunk, = load_folder(tmp_path)
    assert chunk.text.count("The product is fast.") == 2 and chunk.text.startswith("Overview.")


def test_confidential_footer_is_kept_so_claims_stay_blocked(tmp_path):
    pages = [["Zentrova Flow syncs every hour with Slack.", "CONFIDENTIAL - internal use only"],
             ["The Team plan costs 49 US dollars per month.", "CONFIDENTIAL - internal use only"]]
    write_pdf(tmp_path / "product_fact_sheet.pdf", pages)
    chunks = load_folder(tmp_path)
    assert all("CONFIDENTIAL" in c.text for c in chunks)
    assert extract_facts(chunks, [c.chunk_id for c in chunks]) == []


def test_boilerplate_detection_rules():
    docs = [["Header\nBody one.\nPage 1", "Header\nBody two.\nPage 2", "Header\nBody three.\nPage 3"]]
    found = find_boilerplate(docs)
    assert "header" in found
    assert strip_boilerplate(docs[0][1], found) == "Body two."
    assert strip_boilerplate("Body.\n- 7 -", set()) == "Body."  # bare page numbers always go
    assert find_boilerplate([["Draft\nA.", "Draft\nB."]]) == set()


# ---------- CLI ----------
LONG = ("The Team plan costs 49 US dollars per user per month and includes priority "
        "support, onboarding and an uptime commitment for every workspace.")


def embed_client():
    def embed_content(model, contents, config):
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 768)] * len(contents))
    return SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))


@pytest.fixture
def indexed(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    write_pdf(docs / "product_fact_sheet.pdf", [["Pricing", LONG], ["The free trial lasts 14 days."]])
    index = str(tmp_path / "i.npz")
    assert cli.main(["--index", index, "ingest", "--docs", str(docs)], embed_client) == 0
    capsys.readouterr()
    return index, docs


def test_search_prints_the_complete_chunk(indexed, capsys):
    index, _ = indexed
    assert cli.main(["--index", index, "search", "Team plan price", "--no-wrap"], embed_client) == 0
    out = capsys.readouterr().out
    assert len(LONG) > 100 and LONG in out
    assert "[Product Fact Sheet, Page 1]" in out and "score" in out


def test_wrapped_search_output_still_has_every_word(indexed, capsys):
    index, _ = indexed
    assert cli.main(["--index", index, "search", "Team plan price"], embed_client) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert LONG in out


def test_search_top_k(indexed, capsys):
    index, _ = indexed
    assert cli.main(["--index", index, "search", "plan trial", "--top-k", "1"], embed_client) == 0
    assert len(re.findall(r"^#\d+ ", capsys.readouterr().out, re.M)) == 1
    assert cli.main(["--index", index, "search", "plan", "--top-k", "0"], embed_client) == 1


def test_ingest_reports_removed_headers(tmp_path, capsys):
    write_samples(tmp_path / "docs")
    assert cli.main(["--index", str(tmp_path / "i.npz"), "ingest", "--docs", str(tmp_path / "docs")],
                    embed_client) == 0
    out = capsys.readouterr().out
    assert "Indexed 5 chunks from 3 documents" in out and NOTICE in out


def test_chunks_command_needs_no_api_key(tmp_path, capsys):
    write_samples(tmp_path / "docs")

    def no_key():
        raise AssertionError("chunks must not create an API client")

    assert cli.main(["chunks", "--docs", str(tmp_path / "docs"), "--no-wrap"], no_key) == 0
    out = capsys.readouterr().out
    assert "3 documents, 5 chunks" in out and "Zentrova Flow does not offer an on-premise deployment." in out
    assert "not ending in punctuation (sentence continues on next page, or an oversized sentence was split): 0" in out
