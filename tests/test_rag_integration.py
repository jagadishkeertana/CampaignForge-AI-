"""Pillar 3 inside the real campaign runners. Fake Gemini, real PDFs, FAISS and BM25."""
import json
from datetime import date, datetime, timezone

import pytest

from campaignforge import run_campaign as cli
from campaignforge.campaign_agent import run_campaign_agent
from campaignforge.config import Settings
from campaignforge.llm.base import LLMError
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import CampaignError, run_campaign
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex
from campaignforge.tools.publisher import PublishQueue

try:
    from tests.rag_fakes import HALLUCINATED, FakeEmbedder, FakeGemini, tool_turn, writer_reply
except ImportError:
    from rag_fakes import HALLUCINATED, FakeEmbedder, FakeGemini, tool_turn, writer_reply

NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
INVENTED = ("Salesforce", "99.99", "40%", "FreeForever")
RUNNERS = [run_campaign, run_campaign_agent]


@pytest.fixture
def brand(tmp_path):
    docs, index = tmp_path / "docs", tmp_path / "index.npz"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    return docs, index


def run(tmp_path, runner, grounder, model=None, **kwargs):
    model = model or FakeGemini()
    client = ToolLLMClient(model, sleep=lambda s: None)
    queue = PublishQueue(tmp_path / "out" / "q.db", tmp_path / "out" / "banners", now=lambda: NOW)
    result = runner(
        client, "Launch a 2-week lead-gen campaign for Zentrova Flow", output_dir=tmp_path / "out",
        queue=queue, now=lambda: NOW, tz=timezone.utc, start_date=date(2030, 1, 2),
        do_research=False, grounder=grounder, **kwargs)
    return result, model, queue


def published_text(result, queue):
    """Everything that could reach the public: posts, headlines, CTAs and blueprint copy."""
    briefs = [f"{b.headline} {b.primary_text} {b.cta}" for b in result.blueprint.creative_briefs]
    posts = [f"{p['title']} {p['text']}" for p in queue.list_posts()]
    return "\n".join([result.blueprint.campaign_name, *briefs, *posts,
                      *result.blueprint.target_audience.pain_points])


@pytest.mark.parametrize("runner", RUNNERS)
def test_only_cited_claims_reach_posts_and_deck(tmp_path, brand, runner):
    docs, index = brand
    result, _, queue = run(tmp_path, runner, BrandGrounder(index, FakeEmbedder(), docs_dir=docs))
    text = published_text(result, queue)
    for invented in INVENTED:
        assert invented not in text
    assert queue.list_posts()
    claims = [c[: c.rfind(" [")] for p in result.grounding.platforms.values() for c in p.claims]
    assert claims
    for post in queue.list_posts():
        # The verified claim is posted; its citation stays in the deck for reviewers only.
        assert any(claim in post["text"] for claim in claims)
        assert ", Page " not in post["text"]
        assert post["status"] == "pending_approval"  # approval workflow unchanged
    deck = result.copy_deck.read_text("utf-8")
    approved, excluded = deck.split("## Excluded as unverified")
    for invented in INVENTED:
        assert invented not in approved
    assert "Salesforce" in excluded
    assert "## Sources used" in deck and "- [Product Fact Sheet, Page " in deck
    assert "## Brand guidelines applied" in deck and "- Description: " in deck
    assert result.blueprint.total_budget_usd == 5000 and result.blueprint.duration_days == 14


def test_every_claim_line_is_verbatim_from_the_cited_page(tmp_path, brand):
    docs, index = brand
    result, _, _ = run(tmp_path, run_campaign, BrandGrounder(index, FakeEmbedder(), docs_dir=docs))
    pages = {}
    for chunk in load_folder(docs):
        pages.setdefault(chunk.citation, "")
        pages[chunk.citation] += " " + chunk.text
    claims = [c for p in result.grounding.platforms.values() for c in p.claims]
    assert claims
    for claim in claims:
        sentence, citation = claim[: claim.rfind(" [")], claim[claim.rfind("["):]
        assert sentence in pages[citation]
    report = json.loads((tmp_path / "out" / "grounding_report.json").read_text("utf-8"))
    assert report["claims_enabled"] and report["excluded_unverified"]


@pytest.mark.parametrize("runner", RUNNERS)
def test_brand_rules_are_applied(tmp_path, brand, runner):
    docs, index = brand
    model = FakeGemini(copy=writer_reply(
        ["F1"], body=["See your week differently 🚀"], hashtags=[f"#Ops{c}" for c in "abcdefgh"]))
    result, model, _ = run(tmp_path, runner, BrandGrounder(index, FakeEmbedder()), model)
    briefs = {b.platform.value: b for b in result.blueprint.creative_briefs}
    assert "🚀" not in briefs["linkedin"].primary_text and "🚀" in briefs["instagram"].primary_text
    assert briefs["youtube"].primary_text.startswith("Hook (first 5 seconds): ")
    assert briefs["instagram"].primary_text.count("#Ops") <= 5
    assert "Never use emojis on LinkedIn" in model.writer_prompts[0]  # context reaches the model
    assert result.grounding.rules.accent_color == "#3B82F6"


def test_agent_sees_grounded_copy_and_guards_reject_the_draft(tmp_path, brand):
    bad = tool_turn("generate_banner", platform="linkedin", cta="Book a demo",
                    headline="Salesforce sync with 99.99% uptime",
                    visual_prompt="A calm modern office, soft blue light.")
    result, model, _ = run(tmp_path, run_campaign_agent,
                           BrandGrounder(brand[1], FakeEmbedder()), FakeGemini(turns=[bad]))
    first = model.agent_messages[0][0].text
    claims = [c[: c.rfind(" [")] for p in result.grounding.platforms.values() for c in p.claims]
    assert "brand_rules" in first and claims and all(c in first for c in claims)
    assert "Salesforce" not in first
    rejected = model.agent_messages[1][-1].tool_results[0]
    assert not rejected.ok and "headline must be exactly" in rejected.error


@pytest.mark.parametrize("reply", [LLMError("quota"), "not json", '{"copies": [{}]}'])
def test_writer_failure_uses_safe_copy(tmp_path, brand, reply):
    result, _, queue = run(tmp_path, run_campaign, BrandGrounder(brand[1], FakeEmbedder()),
                           FakeGemini(copy=reply))
    assert any("Copy writer unavailable" in w for w in result.warnings)
    assert "Salesforce" not in published_text(result, queue)
    assert "[Product Fact Sheet, Page " in result.blueprint.creative_briefs[0].primary_text


def test_unknown_fact_ids_are_not_cited(tmp_path, brand):
    result, _, _ = run(tmp_path, run_campaign, BrandGrounder(brand[1], FakeEmbedder()),
                       FakeGemini(copy=writer_reply(["F99", "Product Fact Sheet, Page 7"])))
    assert all(not p.claims for p in result.grounding.platforms.values())
    assert "Page 7" not in result.blueprint.creative_briefs[0].primary_text
    assert any(e.text == "F99" for e in result.grounding.excluded)


@pytest.mark.parametrize("state", ["missing", "corrupt", "stale", "wrong_model"])
def test_unusable_rag_never_produces_claims(tmp_path, brand, state):
    docs, index = brand
    embedder = FakeEmbedder()
    if state == "missing":
        index = tmp_path / "none.npz"
    elif state == "corrupt":
        index.write_bytes(b"junk")
    elif state == "stale":
        (docs / "past_campaign_playbook.pdf").unlink()
    else:
        embedder.name = "other-model"
    result, _, queue = run(tmp_path, run_campaign, BrandGrounder(index, embedder, docs_dir=docs))
    assert result.warnings and not result.grounding.enabled_claims
    text = published_text(result, queue)
    assert "[Product" not in text and "Zentrova" not in result.blueprint.creative_briefs[0].primary_text
    for invented in INVENTED:
        assert invented not in text


def test_require_rag_stops_the_run(tmp_path):
    grounder = BrandGrounder(tmp_path / "none.npz", FakeEmbedder(), require_claims=True)
    with pytest.raises(CampaignError, match="run ingest"):
        run(tmp_path, run_campaign, grounder)
    assert not (tmp_path / "out" / "copy_deck.md").exists()


def test_keyword_only_fallback_still_grounds(tmp_path, brand):
    result, _, _ = run(tmp_path, run_campaign,
                       BrandGrounder(brand[1], FakeEmbedder(fail_query=True)))
    assert result.grounding.degraded and result.grounding.enabled_claims


def test_no_fact_documents_means_no_claims(tmp_path):
    docs, index = tmp_path / "docs", tmp_path / "i.npz"
    write_samples(docs)
    (docs / "product_fact_sheet.pdf").unlink()
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    result, _, _ = run(tmp_path, run_campaign, BrandGrounder(index, FakeEmbedder()))
    assert not result.grounding.enabled_claims and result.warnings


def test_retrieval_uses_the_brief(tmp_path, brand):
    embedder = FakeEmbedder()
    run(tmp_path, run_campaign, BrandGrounder(brand[1], embedder))
    assert "Operations leaders" in embedder.queries[0] and "Zentrova Flow" in embedder.queries[0]


def test_run_without_grounder_removes_an_old_report(tmp_path, brand):
    run(tmp_path, run_campaign, BrandGrounder(brand[1], FakeEmbedder()))
    result, _, _ = run(tmp_path, run_campaign, None)
    assert not (tmp_path / "out" / "grounding_report.json").exists()
    assert "No product citations" in result.copy_deck.read_text("utf-8")


def test_cli_grounds_by_default(monkeypatch, tmp_path):
    seen = {}

    def fake(client, request, **kwargs):
        seen.update(kwargs)
        raise CampaignError("stop here")

    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None, gemini_api_key="key"))
    monkeypatch.setattr(cli, "run_campaign_agent", fake)
    assert cli.main(["--require-rag", "--docs", str(tmp_path), "hello"]) == 1
    assert isinstance(seen["grounder"], BrandGrounder)


def test_metadata_tags_and_long_copy_cannot_carry_claims(tmp_path, brand):
    blueprint = json.loads(json.dumps(HALLUCINATED))
    blueprint["campaign_name"] = "The $9 per seat launch"
    blueprint["target_audience"].update(
        company_size="Customers save 40% with us", persona="Teams wanting 99.99% uptime",
        industry="Offline mobile access")
    blueprint["assumptions"] = ["The product is SOC 2 certified and costs $9 <confirmed>."]
    model = FakeGemini(blueprint=blueprint, copy=writer_reply(
        ["F1"], hashtags=["#HIPAA", "#OnPremise"], body=["See " + "your week " * 400 + "today."]))
    result, _, queue = run(tmp_path, run_campaign, BrandGrounder(brand[1], FakeEmbedder()), model)
    approved = result.copy_deck.read_text("utf-8").split("## Excluded as unverified")[0]
    for invented in ("$9", "save 40%", "99.99", "SOC", "HIPAA", "OnPremise", "Offline"):
        assert invented not in approved + published_text(result, queue)


def test_team_can_approve_extra_words(tmp_path, brand):
    docs, index = brand
    model = FakeGemini(copy=writer_reply(["F1"], headline="Rethink warehouse handoffs"))
    grounder = BrandGrounder(index, FakeEmbedder(), docs_dir=docs)
    first, _, _ = run(tmp_path, run_campaign, grounder, model)
    assert "warehouse" not in first.blueprint.creative_briefs[0].headline
    (docs / "allowed_words.txt").write_text("warehouse\n", encoding="utf-8")
    second, _, _ = run(tmp_path, run_campaign, grounder,
                       FakeGemini(copy=writer_reply(["F1"], headline="Rethink warehouse handoffs")))
    assert second.blueprint.creative_briefs[0].headline == "Rethink warehouse handoffs"


def test_strip_citations_only_removes_citation_markers():
    from campaignforge.orchestrator import strip_citations

    text = "Syncs nightly. [Product Fact Sheet, Page 2]\nSee [this] guide. [Brand Style Guide, Page 10]"
    assert strip_citations(text) == "Syncs nightly.\nSee [this] guide."


def test_writer_choosing_no_facts_falls_back_to_top_verified_facts(tmp_path, brand):
    model = FakeGemini(copy=writer_reply([]))
    result, _, _ = run(tmp_path, run_campaign, BrandGrounder(brand[1], FakeEmbedder()), model)
    assert all(p.claims for p in result.grounding.platforms.values())
    assert any("top" in w and "verified facts were used" in w for w in result.warnings)


def test_no_fallback_when_the_request_does_not_name_the_product(tmp_path, brand):
    model = FakeGemini(copy=writer_reply([]))
    queue = PublishQueue(tmp_path / "out" / "q.db", tmp_path / "out" / "banners", now=lambda: NOW)
    result = run_campaign(
        ToolLLMClient(model, sleep=lambda s: None),
        "Launch a 2-week lead-gen campaign for our accounting app", output_dir=tmp_path / "out",
        queue=queue, now=lambda: NOW, tz=timezone.utc, start_date=date(2030, 1, 2),
        do_research=False, grounder=BrandGrounder(brand[1], FakeEmbedder()))
    assert not any(p.claims for p in result.grounding.platforms.values())
