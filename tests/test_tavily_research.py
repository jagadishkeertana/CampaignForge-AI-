"""Tavily as the first search provider, DuckDuckGo as the backup; empty-section warnings; the
competitor source check. Fakes only: no network, no LLM, never the real key.

Tavily API (read 2026-12-18): https://docs.tavily.com/documentation/api-reference/endpoint/search
POST https://api.tavily.com/search, "Authorization: Bearer <key>", basic depth = 1 credit.
"""
from __future__ import annotations

import io
import json
import logging
import urllib.error
from datetime import date
from pathlib import Path

import pytest
from pydantic import SecretStr

import campaignforge.tools.search as search_mod
from campaignforge import orchestrator
from campaignforge.config import Settings
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import (NO_RESULTS, NO_RESULTS_WARNING, RESEARCH_TOPICS, ProductCategory,
                                        bullet_names, category_phrase, competitor_source_ok, research,
                                        stage_research)
from campaignforge.rag.facts import Fact
from campaignforge.rag.pipeline import Grounding
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.tools.registry import ToolError
from campaignforge.tools.search import (TAVILY_URL, choose_searcher, ddgs_search, searcher_from_settings,
                                        tavily_search, with_backup)

try:
    from tests.test_orchestrator import BLUEPRINT
    from tests.test_research_fallback import IDENTITY, PRODUCT, studio_run
    from tests.test_research_sections import (INJECTION, REQUEST, CountingWriter, Recording,  # noqa: F401
                                              brand, eager_turns, search, turn)
    from tests.test_studio_graph import FakeCritic
    from tests.rag_fakes import FakeGemini
except ImportError:  # pragma: no cover
    from test_orchestrator import BLUEPRINT
    from test_research_fallback import IDENTITY, PRODUCT, studio_run
    from test_research_sections import (INJECTION, REQUEST, CountingWriter, Recording,  # noqa: F401
                                        brand, eager_turns, search, turn)
    from test_studio_graph import FakeCritic
    from rag_fakes import FakeGemini

KEY = "tvly-TESTONLY-0123456789abcdef"     # a made-up key; the real one is never read
TODAY = date(2031, 3, 4)


def blueprint() -> CampaignBlueprint:
    return CampaignBlueprint.model_validate(BLUEPRINT)


def reply(*items, **extra) -> bytes:
    return json.dumps({"query": "q", "results": list(items), "images": [], "response_time": 0.5,
                       **extra}).encode("utf-8")


def item(title="Zapier vs Make", url="https://example.com/z", content="workflow automation compared"):
    return {"title": title, "url": url, "content": content, "score": 0.9}


class Opener:
    """Fake Tavily transport: records each request, then replies, or raises, from a script."""

    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def __call__(self, request, timeout):
        self.requests.append((request, timeout))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer


def http_error(code: int) -> urllib.error.HTTPError:
    body = io.BytesIO(json.dumps({"detail": {"error": f"code {code} for {KEY}"}}).encode())
    return urllib.error.HTTPError(TAVILY_URL, code, "error", {}, body)


class Backup:
    def __init__(self, results=None):
        self.results, self.queries = results or [], []

    def __call__(self, query, n, t):
        self.queries.append(query)
        return list(self.results)


# ---------- the Tavily request -----------------------------------------------------------------
def test_success_sends_one_basic_request_with_the_bearer_header_and_maps_the_results():
    opener = Opener(reply(item(), item("Second", "https://example.com/y", "text")))
    raw = tavily_search(KEY, opener=opener)("workflow automation tools", 5, None)
    assert len(opener.requests) == 1                             # one request per search
    request, timeout = opener.requests[0]
    assert request.full_url == TAVILY_URL and request.get_method() == "POST" and timeout == 20.0
    assert request.get_header("Authorization") == f"Bearer {KEY}"
    body = json.loads(request.data)
    assert body["query"] == "workflow automation tools" and body["search_depth"] == "basic"
    assert body["max_results"] == 5 and body["include_raw_content"] is False
    assert "api_key" not in body and KEY not in request.data.decode()   # the key is only in the header
    assert raw == [{"title": "Zapier vs Make", "href": "https://example.com/z",
                    "body": "workflow automation compared"},
                   {"title": "Second", "href": "https://example.com/y", "body": "text"}]
    assert [r["url"] for r in search_mod.clean_results(raw, 5)] == ["https://example.com/z", "https://example.com/y"]


def test_freshness_filter_maps_to_time_range():
    opener = Opener(reply())
    tavily_search(KEY, opener=opener)("ops trends", 3, "w")
    assert json.loads(opener.requests[0][0].data)["time_range"] == "week"


def test_empty_result_is_an_empty_list():
    assert tavily_search(KEY, opener=Opener(reply()))("ops trends", 5, None) == []


@pytest.mark.parametrize("code, words", [(401, "rejected the API key"), (429, "rate limit"),
                                         (432, "plan limit"), (433, "pay-as-you-go"), (500, "HTTP 500")])
def test_http_errors_become_tool_errors_without_the_key(code, words):
    with pytest.raises(ToolError) as info:
        tavily_search(KEY, opener=Opener(http_error(code)))("ops trends", 5, None)
    assert words in str(info.value) and KEY not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__   # no chained request


@pytest.mark.parametrize("error", [TimeoutError("read timed out"), urllib.error.URLError(TimeoutError())])
def test_timeout_is_a_tool_error(error):
    with pytest.raises(ToolError, match="Tavily search timed out"):
        tavily_search(KEY, opener=Opener(error))("ops trends", 5, None)


@pytest.mark.parametrize("raw", [b"<html>not json</html>", b'{"answer": "x"}', b'{"results": "x"}', b"\xff\xfe"])
def test_garbage_reply_is_a_tool_error(raw):
    with pytest.raises(ToolError, match="could not be read"):
        tavily_search(KEY, opener=Opener(raw))("ops trends", 5, None)


def test_network_error_message_never_carries_the_key():
    with pytest.raises(ToolError) as info:
        tavily_search(KEY, opener=Opener(OSError(f"connection reset while sending {KEY}")))("q q q", 5, None)
    assert str(info.value) == "Tavily search failed (OSError)" and KEY not in str(info.value)


def test_empty_key_is_refused():
    with pytest.raises(ValueError):
        tavily_search("   ")


# ---------- Tavily first, DuckDuckGo as the backup ---------------------------------------------
def test_tavily_answer_is_used_and_duckduckgo_is_not_called():
    backup, answered = Backup([{"title": "d", "href": "https://ddg.example/a", "body": "b"}]), []
    searcher = with_backup(tavily_search(KEY, opener=Opener(reply(item()))), backup,
                           on_answer=lambda p, q, n: answered.append((p, n)))
    assert searcher("ops tools", 5, None)[0]["href"] == "https://example.com/z"
    assert backup.queries == [] and answered == [("Tavily", 1)]


@pytest.mark.parametrize("answer", [reply(), http_error(401), http_error(429), TimeoutError(), b"garbage",
                                    reply({"title": "x", "url": "javascript:alert(1)", "content": "y"})])
def test_failure_or_nothing_usable_falls_back_to_duckduckgo_once(answer, caplog):
    opener = Opener(answer)
    backup, answered = Backup([{"title": "d", "href": "https://ddg.example/a", "body": "b"}]), []
    searcher = with_backup(tavily_search(KEY, opener=opener), backup,
                           on_answer=lambda p, q, n: answered.append((p, n)))
    with caplog.at_level(logging.DEBUG):
        raw = searcher("ops tools", 5, None)
    assert raw[0]["href"] == "https://ddg.example/a"
    assert len(opener.requests) == 1 and backup.queries == ["ops tools"]   # no Tavily retry
    assert answered == [("DuckDuckGo", 1)]
    assert "trying DuckDuckGo" in caplog.text and KEY not in caplog.text


def test_a_crash_inside_tavily_also_falls_back():
    def broken(request, timeout):
        raise RuntimeError(f"bug with {KEY}")

    backup = Backup([{"title": "d", "href": "https://ddg.example/a", "body": "b"}])
    assert with_backup(tavily_search(KEY, opener=broken), backup)("q q q", 5, None)
    assert backup.queries == ["q q q"]


def test_both_providers_failing_raise_the_backup_error_and_research_continues():
    def ddg_down(query, n, t):
        raise ToolError("search is rate limited; try again in a few minutes")

    searcher = with_backup(tavily_search(KEY, opener=Opener(http_error(429))), ddg_down)
    with pytest.raises(ToolError, match="rate limited"):
        searcher("q q q", 5, None)
    model = Recording(turn("", search("workflow automation tools")), turn("## Competitors\nNothing."))
    notes = research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST, searcher,
                     today=TODAY, sleep=lambda s: None)
    assert notes.count(NO_RESULTS) == 3


# ---------- selection: one helper, no key = today's behaviour ---------------------------------
@pytest.mark.parametrize("key", [None, "", "   ", SecretStr(""), SecretStr("  ")])
def test_no_key_is_exactly_todays_duckduckgo_searcher(key):
    assert choose_searcher(key) is ddgs_search


def test_settings_without_the_key_give_todays_searcher():
    class Old:   # a settings object from before the setting existed
        pass

    assert searcher_from_settings(Old()) is ddgs_search
    assert searcher_from_settings(Settings(_env_file=None)) is ddgs_search


def test_no_key_with_a_reporter_still_calls_ddgs_search_once(monkeypatch):
    calls, answered = [], []
    monkeypatch.setattr(search_mod, "ddgs_search",
                        lambda q, n, t: calls.append((q, n, t)) or [{"title": "t", "href": "https://a.example", "body": ""}])
    searcher = choose_searcher(None, on_answer=lambda p, q, n: answered.append((p, n)))
    searcher("ops trends", 4, "m")
    assert calls == [("ops trends", 4, "m")] and answered == [("DuckDuckGo", 1)]


def test_a_key_gives_tavily_first_then_duckduckgo(monkeypatch):
    calls = []
    monkeypatch.setattr(search_mod, "ddgs_search", lambda q, n, t: calls.append(q) or [])
    opener = Opener(reply())
    searcher = choose_searcher(SecretStr(KEY), opener=opener)
    assert searcher is not ddgs_search
    searcher("ops trends", 5, None)
    assert len(opener.requests) == 1 and calls == ["ops trends"]


def test_every_entry_point_uses_the_one_helper():
    root = Path(__file__).resolve().parents[1]
    for path in ("campaignforge/studio/cli.py", "campaignforge/api/app.py", "campaignforge/run_campaign.py",
                 "scripts/check_research.py"):
        text = (root / path).read_text(encoding="utf-8")
        assert "searcher_from_settings(" in text, path
        assert "tavily_search(" not in text and "TavilyOpener" not in text, path


# ---------- the real key never reaches a test or an output ------------------------------------
def test_the_suite_never_sees_the_real_key():
    # conftest.py sets TAVILY_API_KEY="" in the environment, which wins over .env.
    assert Settings().tavily_api_key is None or Settings().tavily_api_key.get_secret_value() == ""
    assert searcher_from_settings(Settings()) is ddgs_search


def test_a_real_tavily_request_fails_the_test_and_cannot_be_swallowed():
    """conftest's guard replaces the only function that sends a real request. pytest.fail raises
    a BaseException, so even the backup searcher's `except Exception` cannot hide it."""
    with pytest.raises(pytest.fail.Exception, match="real Tavily request attempted"):
        tavily_search(KEY)("ops trends", 5, None)
    backup = Backup()
    with pytest.raises(pytest.fail.Exception):
        with_backup(tavily_search(KEY), backup)("ops trends", 5, None)
    assert backup.queries == []


def test_key_never_reaches_warnings_logs_state_or_output_files(tmp_path, brand, monkeypatch, caplog):
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    opener = Opener(http_error(401))
    searcher = with_backup(tavily_search(KEY, opener=opener), Backup())
    writer = FakeGemini(turns=[turn("", search("workflow automation tools"), search("ops pain points", 2),
                                    search("LinkedIn content trends", 3)), turn("## Competitors\nNone.")])
    with caplog.at_level(logging.DEBUG):
        state, out = studio_run(tmp_path, brand, writer, searcher)
    assert state.done and len(opener.requests) == 6              # 3 searches + 3 fallbacks, all 401
    assert KEY not in caplog.text and "tvly-" not in caplog.text
    assert all(KEY not in w for w in state.warnings)
    assert all(KEY not in json.dumps(e.model_dump(mode="json")) for e in state.events)
    files = [p for p in out.rglob("*") if p.is_file()]
    assert any(p.name == "state.json" for p in files)
    for path in files:
        assert KEY.encode() not in path.read_bytes(), path


# ---------- request budget and LLM calls -------------------------------------------------------
def test_at_most_eight_tavily_requests_per_research_step():
    opener = Opener(reply())                                     # Tavily always empty
    backup = Backup()                                            # DuckDuckGo always empty too
    model = Recording(turn("", *(search(f"topic number {i}", i) for i in range(9))), turn("done"))
    research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST,
             with_backup(tavily_search(KEY, opener=opener), backup), today=TODAY, sleep=lambda s: None)
    assert len(opener.requests) == 8 and len(backup.queries) == 8   # 5 model + 3 fallback searches


@pytest.mark.parametrize("research_on, llm_calls, tavily", [(False, 5, 0), (True, 8, 5)])
def test_llm_calls_per_run_are_unchanged_with_tavily(tmp_path, brand, monkeypatch, research_on, llm_calls, tavily):
    monkeypatch.setitem(search_mod.build_search_tool.__kwdefaults__, "min_interval_s", 0.0)
    opener = Opener(reply(item("Ops tools", "https://example.com/a", "workflow automation")))
    writer, critic = CountingWriter(turns=eager_turns()), FakeCritic()
    state, _ = studio_run(tmp_path, brand, writer, with_backup(tavily_search(KEY, opener=opener), Backup()),
                          critic=critic, research_on=research_on)
    assert state.done
    assert writer.calls + critic.calls == llm_calls
    assert len(opener.requests) == tavily


# ---------- empty sections give a visible warning ---------------------------------------------
def test_empty_searches_give_a_warning_per_empty_section_and_never_invent_a_trend():
    warnings = []
    model = Recording(turn("", search("LinkedIn content trends")), turn("## Platform trends\n- Reels win (https://x.example)"))
    notes = research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST, Backup(),
                     today=TODAY, sleep=lambda s: None, warn=warnings.append)
    assert "## Platform trends\nNo reliable results found." in notes and "Reels" not in notes
    assert warnings == [NO_RESULTS_WARNING.format(topic="Platform trends")]
    assert warnings[0] == ("Research: no results for Platform trends; the search engines may be "
                           "blocking requests.")


def test_no_warning_when_the_search_found_something():
    warnings = []
    web = Backup([{"title": "LinkedIn trends", "href": "https://example.com/t", "body": "carousels"}])
    model = Recording(turn("", search("LinkedIn content trends")), turn("## Platform trends\nNothing useful."))
    research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST, web,
             today=TODAY, sleep=lambda s: None, warn=warnings.append)
    assert warnings == []                                        # results came back: not a block


def test_failed_search_counts_as_empty_and_stage_research_returns_the_warning():
    def down(query, n, t):
        raise ToolError("search is rate limited; try again in a few minutes")

    model = Recording(turn("", search("ops software competitors")), turn("## Competitors\nNone."))
    notes, warnings = stage_research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST,
                                     down, True, None)
    assert warnings == [NO_RESULTS_WARNING.format(topic="Competitors")]


def test_studio_shows_the_warning_and_completes_when_every_search_is_empty(tmp_path, brand, monkeypatch):
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    writer = FakeGemini(turns=[turn("", search("workflow automation tools"), search("ops pain points", 2),
                                    search("LinkedIn content trends", 3)), turn("## Competitors\nNone.")])
    state, out = studio_run(tmp_path, brand, writer, Backup())
    assert state.done and (out / "kit.zip").is_file()
    for topic in RESEARCH_TOPICS:
        assert NO_RESULTS_WARNING.format(topic=topic) in state.warnings
    assert NO_RESULTS_WARNING.format(topic="Platform trends") in state.copy_deck.read_text("utf-8")


# ---------- competitor source check -----------------------------------------------------------
ZAPIER = ("Best Workflow Automation Tools for B2B Service Agencies This guide compares three workflow "
          "automation platforms: Make.com, Zapier and n8n")
HUBSPOT = ("Best B2B marketing automation platforms HubSpot Marketing Hub provides visual workflows, "
           "email, ads, and CRM")


def test_category_phrase_is_derived_from_the_verified_category():
    assert category_phrase(PRODUCT) == "workflow automation"
    assert category_phrase(ProductCategory("Beta Co", "help desk software for support teams")) == "help desk"
    assert category_phrase(ProductCategory("Acme", "Acme scheduling tool")) == "scheduling"


def test_bullet_names_are_the_capitalised_names_outside_links():
    assert bullet_names("Zapier and Make.com are workflow automation tools for B2B teams "
                        "(https://Example.com/Zapier)") == ["Zapier", "Make.com"]
    assert bullet_names("The Moxo tool supports operations (https://source/5)") == ["Moxo"]


@pytest.mark.parametrize("bullet, source, kept", [
    ("Zapier and Make.com are workflow automation tools for agencies", ZAPIER, True),        # correct
    ("HubSpot Marketing Hub offers visual workflows and CRM", HUBSPOT, False),               # marketing automation
    ("Moxo is a workflow automation tool for operations", ZAPIER, False),                    # not in the source
    ("Zapier and Moxo automate operations work", ZAPIER, False),                             # one name missing
    ("Workflow-automations from Zapier lead the list", "Zapier leads workflow-automation picks", True),
    ("Teams compare tools on price", ZAPIER, False),                                          # names no company
    # Ordinary opening words, as in real answers ("Companies like HubSpot ..."), are not names ...
    ("Popular tools such as Zapier lead the market", ZAPIER, True),
    ("Companies like Zapier and Make.com sell automation", ZAPIER, True),
    ("Competitors such as Zapier use comparison ads", ZAPIER, True),
    ("**Platforms** like Make.com target agencies", ZAPIER, True),
    # ... but every name after them is still checked, and an opening word alone is no company.
    ("Companies like HubSpot compete on price", ZAPIER, False),
    ("Companies like Zapier and Moxo sell automation", ZAPIER, False),
    ("Companies like HubSpot offer workflows", HUBSPOT, False),
    ("Companies sell automation to agencies", ZAPIER, False),
    # Known strict limit: any other capitalised word missing from the source drops the bullet.
    ("Zapier leads the Nordic market", ZAPIER, False),
])
def test_competitor_source_ok(bullet, source, kept):
    assert competitor_source_ok(bullet, source, "workflow automation") is kept


def competitors_run(product, results, answer):
    web = Backup(results)
    model = Recording(turn("", search("workflow automation software")), turn(answer))
    return research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST, web, product=product,
                    today=TODAY, sleep=lambda s: None)


RESULTS = [{"title": "Workflow automation tools compared", "href": "https://example.com/zap",
            "body": "Make.com, Zapier and n8n compared for B2B teams"},
           {"title": "Best B2B marketing automation platforms", "href": "https://example.com/hub",
            "body": "HubSpot Marketing Hub and ActiveCampaign for email and ads"}]
ANSWER = ("## Competitors\n"
          "- ActiveCampaign offers enterprise automation for B2B companies (https://source/2)\n"
          "- HubSpot Marketing Hub provides visual workflows and CRM (https://source/2)\n"
          "- Zapier and Make.com are workflow automation tools (https://source/1)\n"
          "- Moxo is a workflow automation tool for operations (https://source/1)\n")


def test_research_keeps_only_competitors_whose_source_shows_the_category():
    notes = competitors_run(PRODUCT, RESULTS, ANSWER)
    lines = notes.split("## Audience pain points")[0]
    assert "Zapier and Make.com are workflow automation tools (https://example.com/zap)" in lines
    assert "ActiveCampaign" not in lines and "HubSpot" not in lines   # marketing automation source
    assert "Moxo" not in lines                                        # its cited source never names it


def test_every_competitor_dropped_gives_no_reliable_results():
    notes = competitors_run(PRODUCT, RESULTS, ANSWER.split("- Zapier")[0])
    assert notes.startswith(f"## Competitors\n{NO_RESULTS}")


def test_without_a_verified_category_competitors_are_not_filtered():
    notes = competitors_run(None, RESULTS, ANSWER)
    assert "ActiveCampaign" in notes and "HubSpot" in notes   # today's behaviour: the first 2 kept


def test_the_check_applies_to_competitors_only():
    answer = "## Audience pain points\n- Teams lose hours to manual status updates (https://source/2)\n"
    assert "manual status updates" in competitors_run(PRODUCT, RESULTS, answer)


def test_stage_research_filters_with_the_grounding_category():
    fact = Fact("F1", IDENTITY.rsplit(" [", 1)[0], "[Product Fact Sheet, Page 1]", "c1", False)
    model = Recording(turn("", search("workflow automation software")), turn(ANSWER))
    notes, _ = stage_research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST,
                              Backup(RESULTS), True, Grounding(facts=[fact]))
    assert "Zapier" in notes and "HubSpot" not in notes and "ActiveCampaign" not in notes


# ---------- web text still never reaches the ad copy -------------------------------------------
def test_tavily_research_text_never_reaches_the_ad_copy(tmp_path, brand, monkeypatch):
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    opener = Opener(reply(item("LinkedIn trends", "https://example.com/t", INJECTION)))
    answer = (f"## Competitors\n{NO_RESULTS}\n## Audience pain points\n{NO_RESULTS}\n"
              f"## Platform trends\n- A post says: {INJECTION} (https://source/1)\n")
    writer = FakeGemini(turns=[turn("", search("LinkedIn content trends")), turn(answer)])
    critic = FakeCritic(policy=lambda platform, call: 6 if call == 1 else 10)   # forces a rewrite
    state, _ = studio_run(tmp_path, brand, writer, with_backup(tavily_search(KEY, opener=opener), Backup()),
                          critic=critic, max_rounds=1)
    assert "FREEFOREVER99" in state.research_notes and state.revision_round == 1
    assert all("FREEFOREVER99" not in p for p in writer.writer_prompts)
    copy = [t for b in state.blueprint.creative_briefs for t in (b.headline, b.primary_text, b.cta)]
    copy += [d.post_text for d in state.deliverables.values()]
    copy += [s.text for d in state.deliverables.values() for s in d.slides]
    copy += [b.voiceover for d in state.deliverables.values() for b in d.script]
    assert copy and all("FREEFOREVER99" not in t for t in copy)


def test_prompt_asks_for_spare_competitor_bullets_one_company_each():
    """Live run 186936b78e5c: two bullets naming several companies each were both dropped."""
    from campaignforge.orchestrator import ProductCategory
    model = Recording(turn("## Competitors"))
    research(ToolLLMClient(model, sleep=lambda s: None), CampaignBlueprint.model_validate(BLUEPRINT), "Launch it",
             lambda q, n, t: [], product=ProductCategory("Zentrova Flow", "workflow automation product"))
    assert "up to 4 Competitors bullets, one company per bullet" in model.prompts[0]


def competitor_notes(answer, results):
    """One research run with a verified category; returns (notes, warnings)."""
    warnings = []
    model = Recording(turn("", search("workflow automation alternatives")), turn(answer))
    notes = research(ToolLLMClient(model, sleep=lambda s: None), CampaignBlueprint.model_validate(BLUEPRINT),
                     "Launch it", lambda q, n, t: results, warn=warnings.append,
                     product=ProductCategory("Zentrova Flow", "workflow automation product for B2B teams"))
    return notes, warnings


GUIDE = {"title": "What is workflow automation?", "href": "https://example.com/guide", "body": "A guide for teams."}
LIST = {"title": "Top workflow automation tools", "href": "https://example.com/list",
        "body": "Intro. " * 70 + "Zapier from 20 dollars, Make and UiPath compared."}


def test_wrongly_cited_competitor_is_moved_to_the_result_that_supports_it():
    notes, warnings = competitor_notes("## Competitors\n- Zapier uses price ads (https://source/1).", [GUIDE, LIST])
    assert "- Zapier uses price ads (https://example.com/list)." in notes    # named 490 characters in
    assert "example.com/guide" not in notes and not any("left out" in w for w in warnings)


@pytest.mark.parametrize("bullet", ["HubSpot uses price ads", "Zapier starts at 99 dollars"])
def test_unsupported_company_or_number_is_dropped_with_a_visible_reason(bullet):
    notes, warnings = competitor_notes(f"## Competitors\n- {bullet} (https://source/1)", [GUIDE, LIST])
    assert bullet not in notes
    assert any("1 competitor finding(s) left out" in w and bullet.split()[0] in w for w in warnings)
