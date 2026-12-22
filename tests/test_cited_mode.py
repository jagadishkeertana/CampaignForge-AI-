"""Pillar 3, step 2: cited-claim copy inside the campaign runner, and --copy-mode.

Fake writer, real PDFs, BM25/FAISS, checker, deck and publish queue.
"""
import json
import re
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from campaignforge import revise as revise_cli
from campaignforge import run_campaign as cli
from campaignforge.config import Settings
from campaignforge.llm.base import LLMError
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.orchestrator import run_campaign
from campaignforge.rag.cited_copy import CitedLine, CopyChecker, document_terms, product_names
from campaignforge.rag.facts import FACTS, blocked_names, doc_kind, extract_facts
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import (SAFE_BODY, SAFE_HEADLINE, SAFE_HEADLINES, WRITER_SYSTEM, WRITER_SYSTEM_CITED,
                                        BrandGrounder, end_sentence)
from campaignforge.rag.sample_corpus import write_corpus
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex
from campaignforge.rag.vocabulary import VOCABULARY
from campaignforge.tools.publisher import PublishQueue

try:
    from tests.rag_fakes import FakeEmbedder, FakeGemini, writer_reply
except ImportError:
    from rag_fakes import FakeEmbedder, FakeGemini, writer_reply

NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow"
GOOD_PRICE = "Plan with confidence: the Team plan costs 49 US dollars per user per month."
BAD_PRICE = "The Team plan costs 49 US dollars per month."  # drops "per user"


class ScriptedWriter(FakeGemini):
    """Answers each copy-writer call with the next scripted reply.

    A reply is a function of {fact text: fact id} returning the JSON reply, or an exception."""

    def __init__(self, *replies):
        super().__init__()
        self.replies = list(replies)
        self.payloads, self.systems = [], []

    def stream(self, prompt, *, system=None, **kwargs):
        if "marketing strategist" in (system or ""):
            yield from super().stream(prompt, system=system, **kwargs)
            return
        payload = json.loads(prompt.split("\n\nYour previous")[0])
        self.payloads.append(payload)
        self.systems.append(system)
        reply = self.replies.pop(0) if self.replies else (lambda ids: writer_reply([]))
        if isinstance(reply, Exception):
            raise reply
        facts = {f["text"]: f["id"] for f in payload["facts"]}
        yield StreamChunk(text=json.dumps(reply(facts)), usage=Usage())


def fact(facts, needle):
    return next(i for text, i in facts.items() if needle in text)


def copy_with(claims, **override):
    """writer_reply plus a `claims` list for every platform (cited mode schema). Hashtags
    default to one that passes, so a test retries only when it means to."""
    override.setdefault("hashtags", ["#Operations"])

    def build(facts):
        reply = writer_reply([], **override)
        for copy in reply["copies"]:
            copy["claims"] = [{"text": text, "fact_ids": [fact(facts, needle)]} for text, needle in claims]
        return reply
    return build


@pytest.fixture
def brand(tmp_path):
    docs, index = tmp_path / "docs", tmp_path / "index.npz"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    return docs, index


def run(tmp_path, brand, model, copy_mode="cited"):
    docs, index = brand
    out = tmp_path / f"out_{copy_mode}"
    queue = PublishQueue(out / "q.db", out / "banners", now=lambda: NOW)
    result = run_campaign(
        ToolLLMClient(model, sleep=lambda s: None), REQUEST, output_dir=out, queue=queue,
        now=lambda: NOW, tz=timezone.utc, start_date=date(2030, 1, 2), do_research=False,
        grounder=BrandGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode=copy_mode))
    report = json.loads((out / "grounding_report.json").read_text("utf-8"))
    deck = result.copy_deck.read_text("utf-8")
    posts = "\n".join(p["text"] for p in queue.list_posts())
    return result, report, deck, posts


def approved_part(deck):
    return deck.split("## Excluded as unverified")[0]


# ---------- writer prompt ----------
def test_cited_writer_prompt_explains_the_rules(tmp_path, brand):
    model = ScriptedWriter(copy_with([(GOOD_PRICE, "Team plan")]))
    run(tmp_path, brand, model)
    payload, system = model.payloads[0], model.systems[0]
    assert system == WRITER_SYSTEM_CITED
    for rule in ("MUST list in fact_ids", "social proof or outcomes", "unit words", '"only"',
                 "product or integration names", "numbers, prices or percentages", "claim words"):
        assert rule in system
    assert "approved_words" not in payload and "ordinary_words" in payload
    assert "zentrova" in payload["product_names"] and "zentrova flow" in payload["product_names"]
    assert all("does not" not in f["text"] for f in payload["facts"])  # negative facts stay out
    assert "previous_rejections" not in payload


# ---------- retry ----------
def test_retry_then_pass(tmp_path, brand):
    model = ScriptedWriter(
        copy_with([(BAD_PRICE, "Team plan")], body=["Customers love the calm."],
                  hashtags=["#Operations", "#B2B", "#FreeForever"]),
        copy_with([(GOOD_PRICE, "Team plan")], body=["Lead with clarity, not guesswork."]),
    )
    result, report, deck, posts = run(tmp_path, brand, model)
    assert len(model.payloads) == 2
    reasons = {(r["field"], r["reason"].split(":")[0]) for r in model.payloads[1]["previous_rejections"]}
    assert ("claim", "number 49 must keep its unit as in the fact") in reasons
    assert ("text", "contains social proof or an outcome without a cited fact") in reasons
    assert ("hashtag", "contains claim wording without a cited fact") in reasons  # #FreeForever
    assert report["writer_retry"]["retried"] and report["writer_retry"]["rewrite_used"]
    assert not [e for e in report["excluded_unverified"] if "still failing" in e["reason"]]
    # the cited line is published without its citation, and reviewed with it and its source
    assert GOOD_PRICE in posts and "[Product Fact Sheet" not in posts
    cited = report["cited_lines_by_platform"]["linkedin"][0]
    assert cited["text"] == f"{GOOD_PRICE} [Product Fact Sheet, Page 2]"
    assert cited["sources"] == ["The Team plan costs 49 US dollars per user per month. "
                                "[Product Fact Sheet, Page 2]"]
    assert "Writer retry: 9 line(s) rejected on the first attempt" in deck


def test_retry_then_drop(tmp_path, brand):
    model = ScriptedWriter(copy_with([(BAD_PRICE, "Team plan")]), copy_with([(BAD_PRICE, "Team plan")]))
    result, report, deck, posts = run(tmp_path, brand, model)
    dropped = [e for e in report["excluded_unverified"] if e["text"] == BAD_PRICE]
    assert {e["where"] for e in dropped} == {"linkedin claim", "instagram claim", "youtube claim"}
    assert all("must keep its unit" in e["reason"] and e["reason"].endswith(
        "(still failing after one rewrite)") for e in dropped)
    assert BAD_PRICE not in posts and BAD_PRICE not in approved_part(deck)
    review = deck.split("## Excluded as unverified")[1]
    assert f"- linkedin claim: {BAD_PRICE!r}" in review
    assert report["cited_lines_by_platform"] == {"linkedin": [], "instagram": [], "youtube": []}


def test_failed_retry_keeps_first_copy_without_its_rejected_lines(tmp_path, brand):
    model = ScriptedWriter(copy_with([(GOOD_PRICE, "Team plan"), (BAD_PRICE, "Team plan")]),
                           LLMError("quota"))
    result, report, deck, posts = run(tmp_path, brand, model)
    assert report["writer_retry"] == {**report["writer_retry"], "retried": True, "rewrite_used": False}
    assert GOOD_PRICE in posts and BAD_PRICE not in posts
    assert any("retry unavailable" in w for w in result.warnings)
    assert "The rewrite failed; the first copy was kept" in deck


def test_platform_left_with_no_usable_lines(tmp_path, brand):
    nothing_usable = copy_with(
        [(BAD_PRICE, "Team plan")], headline="Customers love Zentrova Flow",
        body=["Rated highly by finance leaders."], hook="Most leaders switch within a week.",
        description="A favourite of operations leaders.", cta="Get it free", hashtags=["#Zentrova"])
    model = ScriptedWriter(nothing_usable, nothing_usable)
    result, report, deck, posts = run(tmp_path, brand, model)  # never crashes
    linkedin = {b.platform.value: b for b in result.blueprint.creative_briefs}["linkedin"]
    assert linkedin.headline == SAFE_HEADLINE and linkedin.primary_text.startswith(SAFE_BODY)
    # Phase C fix 10: a specific version of the brand's preferred "Book a demo", never the bare one
    assert linkedin.cta == "Book a workflow demo"
    assert any(w.startswith("linkedin: no written line passed the copy checks") for w in result.warnings)
    for text in ("Customers love", "Rated highly", "favourite", "Most leaders", "Get it free", BAD_PRICE):
        assert text not in posts and text not in approved_part(deck)
    assert any(p["platform"] == "linkedin" for p in result.posts)  # still queued, with safe text


# ---------- deck ----------
def test_deck_shows_the_verbatim_source_next_to_each_cited_line(tmp_path, brand):
    model = ScriptedWriter(copy_with([(GOOD_PRICE, "Team plan")]))
    _, _, deck, _ = run(tmp_path, brand, model)
    linkedin = deck.split("### Linkedin")[1].split("###")[0]
    assert f"- Cited line: {GOOD_PRICE} [Product Fact Sheet, Page 2]" in linkedin
    assert ('  - Verbatim source: "The Team plan costs 49 US dollars per user per month. '
            '[Product Fact Sheet, Page 2]"') in linkedin
    assert "## Cited lines and their verbatim sources" in deck


# ---------- switching modes ----------
EXECUTIVE = dict(headline="Lead with clearer decisions", body=["Clarity beats guesswork."])


def test_switching_between_strict_and_cited_mode(tmp_path, brand):
    cited_model = ScriptedWriter(copy_with([], **EXECUTIVE))
    cited, cited_report, cited_deck, _ = run(tmp_path, brand, cited_model, "cited")
    strict_model = ScriptedWriter(lambda facts: writer_reply(list(facts.values())[:1], **EXECUTIVE))
    strict, strict_report, strict_deck, _ = run(tmp_path, brand, strict_model, "strict")

    assert cited_model.systems == [WRITER_SYSTEM_CITED] and strict_model.systems == [WRITER_SYSTEM]
    assert "approved_words" in strict_model.payloads[0] and "ordinary_words" not in strict_model.payloads[0]
    headlines = {m: {b.headline for b in r.blueprint.creative_briefs} for m, r in
                 (("cited", cited), ("strict", strict))}
    # strict mode rejects the headline everywhere; each platform gets its own template (Phase B fix 4)
    platforms = {b.platform.value for b in strict.blueprint.creative_briefs}
    assert headlines == {"cited": {"Lead with clearer decisions"}, "strict": {SAFE_HEADLINES[p] for p in platforms}}
    assert len(headlines["strict"]) == len(platforms)
    assert "Clarity beats guesswork." in cited.blueprint.creative_briefs[0].primary_text
    assert any(e["text"] == "Lead with clearer decisions" for e in strict_report["excluded_unverified"])
    # strict mode keeps its exact report shape; only cited mode adds its keys
    assert not {"copy_mode", "cited_lines_by_platform", "writer_retry"} & set(strict_report)
    assert cited_report["copy_mode"] == "cited" and cited_report["writer_retry"] == {"retried": False}
    assert "Cited lines and their verbatim sources" not in strict_deck
    assert "Writer retry" not in strict_deck and len(strict_model.payloads) == 1


def test_strict_mode_never_retries_or_reads_claims(tmp_path, brand):
    model = ScriptedWriter(lambda facts: writer_reply([], headline="Customers love it"))
    result, report, _, _ = run(tmp_path, brand, model, "strict")
    assert len(model.payloads) == 1 and "writer_retry" not in report


def test_unknown_copy_mode_is_refused(brand):
    with pytest.raises(ValueError, match="copy_mode"):
        BrandGrounder(brand[1], FakeEmbedder(), copy_mode="loose")


# ---------- command lines ----------
class Stop(ValueError):
    pass


@pytest.fixture
def capture(monkeypatch):
    seen = {}

    def grounder(*args, **kwargs):
        seen.update(kwargs)
        raise Stop("captured")

    settings = Settings(_env_file=None, gemini_api_key="key")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_tool_provider", lambda *a: FakeGemini())
    monkeypatch.setattr(cli, "build_embedder", lambda *a: FakeEmbedder())
    monkeypatch.setattr(cli, "BrandGrounder", grounder)
    monkeypatch.setattr("campaignforge.config.get_settings", lambda: settings)
    monkeypatch.setattr("campaignforge.llm.factory.build_tool_provider", lambda *a: FakeGemini())
    monkeypatch.setattr("campaignforge.llm.factory.build_embedder", lambda *a: FakeEmbedder())
    monkeypatch.setattr(revise_cli, "BrandGrounder", grounder)
    return seen


@pytest.mark.parametrize("flag,mode", [([], "cited"), (["--copy-mode", "strict"], "strict"),
                                       (["--copy-mode", "cited"], "cited")])
def test_run_campaign_copy_mode_flag(capture, tmp_path, flag, mode):
    assert cli.main([*flag, "--no-memory", "--no-research", "--output-dir", str(tmp_path), REQUEST]) == 1
    assert capture["copy_mode"] == mode


@pytest.mark.parametrize("flag,mode", [([], "cited"), (["--copy-mode", "strict"], "strict")])
def test_revise_copy_mode_flag(capture, tmp_path, flag, mode):
    args = ["--session", "s1", "--sessions-dir", str(tmp_path), "--no-memory", *flag, "New banner"]
    assert revise_cli.main(args) == 1
    assert capture["copy_mode"] == mode


def test_copy_mode_rejects_other_values(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--copy-mode", "loose", REQUEST])


# ---------- allowed_words.txt ----------
ALLOWED = Path(__file__).resolve().parents[1] / "data" / "brand_docs"


@pytest.fixture(scope="module")
def corpus_checkers(tmp_path_factory):
    folder = tmp_path_factory.mktemp("corpus")
    write_corpus(folder)
    chunks = load_folder(folder)
    facts = extract_facts(chunks, [c.chunk_id for c in chunks if doc_kind(c.doc_name) == FACTS])
    extra = BrandGrounder(folder / "none.npz", FakeEmbedder(), docs_dir=ALLOWED)._extra_words()

    def checker(vocabulary):
        return CopyChecker(facts, blocked_names(chunks), document_terms(chunks), vocabulary,
                           names=product_names(chunks, vocabulary))
    return checker(VOCABULARY), checker(VOCABULARY | extra), {f.text: f.fact_id for f in facts}


def test_allowed_words_file_lists_the_three_words():
    words = (ALLOWED / "allowed_words.txt").read_text("utf-8").split()
    assert words == ["data", "exports", "approvals"]


def test_allowed_word_data(corpus_checkers):
    before, after, _ = corpus_checkers
    line = CitedLine(text="Is your data scattered?")
    assert "data" in before.check(line).reason
    assert after.check(line).ok


def test_allowed_word_approvals(corpus_checkers):
    before, after, _ = corpus_checkers
    line = CitedLine(text="Where do approvals get stuck?")
    assert "approvals" in before.check(line).reason
    assert after.check(line).ok


def test_allowed_word_exports(corpus_checkers):
    """"exports" is no longer a product name, but it is still a claim word: uncited text may
    not use it, and a sentence citing a fact that says it may."""
    before, after, facts = corpus_checkers
    line = CitedLine(text="Who checks the exports each week?")
    assert before.check(line).reason.startswith("names the product without a cited fact: exports")
    assert after.check(line).reason == "contains claim wording without a cited fact: 'exports'"
    assert "exports" not in after.blocked
    cited = CitedLine(text="Exports data to Google Sheets.",
                      fact_ids=[facts["Exports data to Google Sheets."]])
    assert after.check(cited).ok


# ---------- live-run reporting fixes (shaped like outputs\cited1) ----------
LIVE_CLAIMS = {
    "linkedin": ("Zentrova Flow is a workflow automation product for B2B operations teams.", "workflow automation"),
    "instagram": ("The free trial lasts 14 days.", "free trial"),
    "youtube": ("The Team plan costs 49 US dollars per user per month.", "Team plan"),
}
LIVE_BODY = {"linkedin": ["Bring clarity to daily tasks", "Move past constant friction"],
             "instagram": ["Stop juggling messy projects"],
             "youtube": ["Watch this quick overview now"]}


def live_reply(facts):
    reply = writer_reply([], hashtags=["#growth", "#business"],
                         description="Discover a practical path forward today")
    for copy in reply["copies"]:
        text, needle = LIVE_CLAIMS[copy["platform"]]
        copy["body"] = LIVE_BODY[copy["platform"]]
        copy["claims"] = [{"text": text, "fact_ids": [fact(facts, needle)]}]
    return reply


class LiveWriter(ScriptedWriter):
    """Always answers like the live run; in strict mode it leaves out the cited-only field."""

    def __init__(self):
        super().__init__()

    def stream(self, prompt, *, system=None, **kwargs):
        if system == WRITER_SYSTEM:
            self.replies = [lambda facts: {"copies": [
                {k: v for k, v in c.items() if k != "claims"} for c in live_reply(facts)["copies"]]}]
        else:
            self.replies = [live_reply]
        yield from super().stream(prompt, system=system, **kwargs)


@pytest.fixture
def live(tmp_path, brand, monkeypatch, capsys):
    docs, index = brand
    model = LiveWriter()
    settings = Settings(_env_file=None, gemini_api_key="key")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_tool_provider", lambda *a: model)
    monkeypatch.setattr(cli, "build_embedder", lambda *a: FakeEmbedder())

    def go(*flags):
        out = tmp_path / ("live_" + "_".join(f.strip("-") for f in flags) if flags else "live")
        code = cli.main(["--mode", "pipeline", "--no-research", "--no-memory", *flags, "--docs", str(docs),
                         "--rag-index", str(index), "--output-dir", str(out), REQUEST])
        assert code == 0
        stdout = capsys.readouterr().out
        report = json.loads((out / "grounding_report.json").read_text("utf-8"))
        blueprint = json.loads((out / "campaign_blueprint.json").read_text("utf-8"))
        queue = PublishQueue(out / "publish_queue.db", out / "banners")
        posts = {p["platform"]: p["text"] for p in queue.list_posts()}
        return stdout, report, (out / "copy_deck.md").read_text("utf-8"), blueprint, posts, model
    return go


def summary_line(stdout):
    return next(l for l in stdout.splitlines() if l.startswith("Cited product claims in copy"))


def test_fix1_summary_counts_cited_lines(live):
    stdout, report, *_ = live()
    assert summary_line(stdout) == (
        "Cited product claims in copy: 3 (3 cited line(s), 0 verbatim fact(s)); "
        f"excluded as unverified: {len(report['excluded_unverified'])}; "
        f"replaced blueprint drafts: {len(report['replaced_blueprint_drafts'])} (see the copy deck)")


def test_fix1_strict_summary_keeps_its_wording(live):
    stdout, report, *_ = live("--copy-mode", "strict")
    assert re.fullmatch(r"Cited product claims in copy: \d+; excluded as unverified: "
                        rf"{len(report['excluded_unverified'])} \(see the copy deck\)", summary_line(stdout))


def test_fix2_product_claims_section_points_to_cited_lines(live):
    _, _, deck, *_ = live()
    section = deck.split("## Product claims (quoted from brand documents)")[1].split("\n## ")[0]
    assert "none" not in section
    assert "- 3 cited line(s): see 'Cited lines and their verbatim sources" in section


def test_fix3_first_drafts_are_listed_as_replaced_not_excluded(live):
    _, report, deck, *_ = live()
    writer_fields = {"headline", "text", "cta", "description", "hook", "claim", "hashtag"}
    for item in report["excluded_unverified"]:
        assert item["where"] in {"campaign name", "assumption"} or (
            item["where"].split(" ", 1)[1] in writer_fields), item
    replaced = {(e["where"], e["text"]) for e in report["replaced_blueprint_drafts"]}
    assert ("linkedin first draft text", "Zentrova Flow integrates with Salesforce. "
            "It reduces operational costs by 40%.") in replaced
    assert ("pain point", "Our tool cuts costs by 40%") in replaced  # audience draft, cited checks
    excluded, replaced_section = deck.split("## Excluded as unverified")[1].split(
        "## Replaced blueprint drafts (not used)")
    assert "first draft" not in excluded and "campaign name" in excluded
    assert "linkedin first draft headline" in replaced_section


def test_fix3_strict_mode_still_screens_first_drafts(live):
    _, report, deck, *_ = live("--copy-mode", "strict")
    assert any("first draft" in e["where"] for e in report["excluded_unverified"])
    assert "replaced_blueprint_drafts" not in report and "Replaced blueprint drafts" not in deck


def test_fix4_lines_end_with_punctuation_on_their_own_lines(live):
    _, report, deck, blueprint, posts, model = live()
    briefs = {b["platform"]: b for b in blueprint["creative_briefs"]}
    assert briefs["linkedin"]["primary_text"].startswith(
        "Bring clarity to daily tasks.\nMove past constant friction.\n\nZentrova Flow is")
    assert "Watch this quick overview now.\n" in briefs["youtube"]["primary_text"]
    assert "Bring clarity to daily tasks.\nMove past constant friction." in posts["linkedin"]
    assert set(report["descriptions_by_platform"].values()) == {"Discover a practical path forward today."}
    assert "- Description: Discover a practical path forward today.\n" in deck
    assert "full sentence in\nsentence case" in model.systems[0]


def test_fix4_strict_body_is_unchanged(live):
    _, _, _, blueprint, _, _ = live("--copy-mode", "strict")
    text = {b["platform"]: b for b in blueprint["creative_briefs"]}["linkedin"]["primary_text"]
    assert "\n" not in text.split("\n\n")[0]  # strict still joins body sentences with spaces


@pytest.mark.parametrize("text,expected", [
    ("Move past constant friction", "Move past constant friction."), ("Ready?", "Ready?"),
    ("Done.", "Done."), ("Watch now \U0001F680", "Watch now. \U0001F680"), ("", "")])
def test_fix4_end_sentence(text, expected):
    assert end_sentence(text) == expected


def test_fix5_corpus_folder_has_the_same_allowed_words():
    """Chosen: a copy per folder, kept in sync here (no hidden fallback between folders)."""
    root = Path(__file__).resolve().parents[1] / "data"
    main = (root / "brand_docs" / "allowed_words.txt").read_bytes()
    assert (root / "brand_corpus" / "allowed_words.txt").read_bytes() == main
    grounder = BrandGrounder(root / "none.npz", FakeEmbedder(), docs_dir=root / "brand_corpus")
    assert grounder._extra_words() == frozenset(main.decode("utf-8").split())
