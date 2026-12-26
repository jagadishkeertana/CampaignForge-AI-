"""Research fixes (Pillar 7, live check 2026-12-18): empty "Platform trends" and wrong competitors.

Evidence: a live search returned 0 results when every search engine ddgs picked answered with a
block or error (HTTP 202/403/429/500); the same query returned 5 results on a later try. So an
empty search is retried ONCE with a short query built in code (no LLM call), after a pause.
The researcher also gets the product category from a verified product fact, so competitors are
asked for in that category, and the product's name never goes into a web query.
Fakes only: no network, no LLM.
"""
from __future__ import annotations

from datetime import date, timezone

import pytest

from campaignforge import orchestrator
from campaignforge.llm.client import LLMClient
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import (NO_RESULTS, RESEARCH_FALLBACK_PAUSE_S, RESEARCH_MAX_FALLBACKS,
                                        RESEARCH_MAX_SEARCHES, RESEARCH_SYSTEM, RESEARCH_TOPICS,
                                        ProductCategory, fallback_query, grounding_category,
                                        product_category, research, stage_research)
from campaignforge.rag.facts import Fact
from campaignforge.rag.pipeline import BrandGrounder, Grounding
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.studio.graph import StudioDeps, run_studio
from campaignforge.studio.state import NodeName, RunConfig
from campaignforge.tools.publisher import PublishQueue
from campaignforge.tools.registry import ToolError

try:
    from tests.rag_fakes import FakeEmbedder, FakeGemini
    from tests.test_orchestrator import BLUEPRINT
    from tests.test_research_sections import (INJECTION, NOW, REQUEST, CountingWriter, Recording,  # noqa: F401
                                              brand, eager_turns, search, turn)
    from tests.test_studio_graph import FakeCritic
except ImportError:  # pragma: no cover
    from rag_fakes import FakeEmbedder, FakeGemini
    from test_orchestrator import BLUEPRINT
    from test_research_sections import (INJECTION, NOW, REQUEST, CountingWriter, Recording,  # noqa: F401
                                        brand, eager_turns, search, turn)
    from test_studio_graph import FakeCritic

TODAY = date(2031, 3, 4)
IDENTITY = ("Zentrova Flow is a workflow automation product for B2B operations teams. "
            "It connects to Slack and Google Sheets. [Product Fact Sheet, Page 1]")
PRODUCT = ProductCategory("Zentrova Flow", "workflow automation product for B2B operations teams")
TRENDS_QUERY = "LinkedIn Instagram YouTube content trends formats 2026"
HIT = "https://example.com/trend"
TRENDS_ANSWER = (f"## Competitors\n{NO_RESULTS}\n## Audience pain points\n{NO_RESULTS}\n"
                 "## Platform trends\n- Short native videos lead on LinkedIn (https://source/1)\n")


def blueprint() -> CampaignBlueprint:
    return CampaignBlueprint.model_validate(BLUEPRINT)


class Web:
    """Fake web: queries in `empty` (or all, if empty is None) return nothing; records every call."""

    def __init__(self, empty=None, fail=(), body="snippet"):
        self.empty, self.fail, self.body, self.queries = empty, fail, body, []

    def __call__(self, query, n, t):
        self.queries.append(query)
        if query in self.fail:
            raise ToolError("search is rate limited; try again in a few minutes")
        if self.empty is None or query in self.empty:
            return []
        return [{"title": f"About {query}", "href": HIT, "body": self.body}]


def run(model, web, *, product=None, pauses=None, trace=None, today=TODAY):
    pauses = [] if pauses is None else pauses
    return research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST, web,
                    product=product, today=today, sleep=pauses.append, trace=trace)


def section(notes: str, topic: str) -> list[str]:
    lines = notes.splitlines()
    start = lines.index(f"## {topic}") + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return [line for line in lines[start:end] if line]


# ---------- one fallback per empty search -----------------------------------------------------
def test_empty_search_triggers_exactly_one_fallback_whose_result_reaches_trends():
    expected = fallback_query(RESEARCH_TOPICS[2], TRENDS_QUERY, blueprint(), None, TODAY.year)
    web, pauses, traced = Web(empty={TRENDS_QUERY}), [], []
    notes = run(Recording(turn("", search(TRENDS_QUERY)), turn(TRENDS_ANSWER)), web,
                pauses=pauses, trace=traced.append)
    assert web.queries == [TRENDS_QUERY, expected] and expected == "LinkedIn content trends 2031"
    assert pauses == [RESEARCH_FALLBACK_PAUSE_S]                 # a short pause before the retry
    assert section(notes, "Platform trends") == [f"- Short native videos lead on LinkedIn ({HIT})"]
    assert section(notes, "Competitors") == [NO_RESULTS]
    assert traced == [f"FALLBACK after 0 results for {TRENDS_QUERY!r}: {expected!r}"]


def test_empty_search_is_retried_even_when_the_model_already_wrote_the_fallback_query():
    """An empty answer is often a temporary block, so the same words can work a moment later."""
    query = f"LinkedIn content trends {TODAY.year}"
    asked, pauses = [], []

    def blocked_once(q, n, t):
        asked.append(q)
        return [] if len(asked) == 1 else [{"title": "Trends", "href": HIT, "body": "b"}]

    notes = run(Recording(turn("", search(query)), turn(TRENDS_ANSWER)), blocked_once, pauses=pauses)
    assert asked == [query, query] and pauses == [RESEARCH_FALLBACK_PAUSE_S]
    assert section(notes, "Platform trends") == [f"- Short native videos lead on LinkedIn ({HIT})"]


def test_a_search_with_results_gets_no_fallback():
    web, pauses = Web(empty=set()), []
    run(Recording(turn("", search(TRENDS_QUERY)), turn(TRENDS_ANSWER)), web, pauses=pauses)
    assert web.queries == [TRENDS_QUERY] and pauses == []


def test_fallback_results_go_through_the_same_cleaning_and_source_check():
    def web(query, n, t):
        if query == TRENDS_QUERY:
            return []
        return [{"title": "bad", "href": "javascript:alert(1)", "body": "x"},
                {"title": "ok", "href": HIT, "body": "x"}, {"title": "dup", "href": HIT + "/", "body": "x"}]

    answer = ("## Platform trends\n- Real one (https://source/1)\n"
              "- Invented one (https://source/9)\n")
    notes = run(Recording(turn("", search(TRENDS_QUERY)), turn(answer)), web)
    assert section(notes, "Platform trends") == [f"- LinkedIn: Real one ({HIT})"]   # real URL; the
    # fallback searched LinkedIn, so a bullet that names no platform is filed there
    assert "javascript" not in notes and "source/9" not in notes


def test_two_empty_searches_keep_no_reliable_results():
    web = Web()                                                  # everything is empty
    notes = run(Recording(turn("", search(TRENDS_QUERY)), turn(TRENDS_ANSWER)), web)
    assert len(web.queries) == 2
    assert section(notes, "Platform trends") == [NO_RESULTS]     # nothing invented
    assert notes.count(NO_RESULTS) == 3


@pytest.mark.parametrize("query, topic, words", [
    ("ops software competitors", RESEARCH_TOPICS[0], "workflow automation software competitors"),
    ("operations team challenges", RESEARCH_TOPICS[1], None),     # exact text: next test
    ("YouTube shorts ideas now", RESEARCH_TOPICS[2], "YouTube content trends 2031"),
])
def test_fallback_is_short_and_built_from_topic_platform_and_category(query, topic, words):
    retry = fallback_query(orchestrator._query_topic(query, 0), query, blueprint(), PRODUCT, TODAY.year)
    assert orchestrator._query_topic(query, 0) == topic
    if topic != RESEARCH_TOPICS[1]:
        assert retry == words
    assert 3 <= len(retry.split()) <= 6
    assert "zentrova" not in retry.casefold()


def test_pain_point_fallback_uses_a_short_audience_subject():
    bp = blueprint()
    long_persona = fallback_query(RESEARCH_TOPICS[1], "q", bp, PRODUCT, 2031)
    assert long_persona == f"{bp.target_audience.industry} pain points 2031"   # persona is 5 words
    bp.target_audience.persona = "Operations Leaders"
    assert fallback_query(RESEARCH_TOPICS[1], "q", bp, PRODUCT, 2031) == "Operations Leaders pain points 2031"


def test_year_comes_from_the_current_date_never_hardcoded():
    model = Recording(turn("", search(TRENDS_QUERY)), turn(TRENDS_ANSWER))
    web = Web(empty={TRENDS_QUERY})
    run(model, web, today=date(2040, 1, 1))
    assert "Current year: 2040" in model.prompts[0] and web.queries[1].endswith(" 2040")
    model = Recording(turn("all done"))
    research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST, Web())
    assert f"Current year: {date.today().year}" in model.prompts[0]


# ---------- failures never stop the run -----------------------------------------------------
def test_rate_limited_model_search_is_not_fatal_and_is_not_retried():
    web = Web(fail={TRENDS_QUERY})
    notes = run(Recording(turn("", search(TRENDS_QUERY)), turn(TRENDS_ANSWER)), web)
    assert web.queries == [TRENDS_QUERY] and notes.count(NO_RESULTS) == 3


def test_failing_fallback_is_not_fatal():
    retry = fallback_query(RESEARCH_TOPICS[2], TRENDS_QUERY, blueprint(), None, TODAY.year)
    web, traced = Web(empty={TRENDS_QUERY}, fail={retry}), []
    notes = run(Recording(turn("", search(TRENDS_QUERY)), turn(TRENDS_ANSWER)), web, trace=traced.append)
    assert web.queries == [TRENDS_QUERY, retry] and notes.count(NO_RESULTS) == 3
    assert traced[-1] == f"FALLBACK {retry!r} failed: ToolError"


# ---------- limits ------------------------------------------------------------------------------
def test_at_most_five_model_searches_plus_three_fallbacks():
    web = Web()
    model = Recording(turn("", *(search(f"topic number {i}", i) for i in range(9))), turn(TRENDS_ANSWER))
    run(model, web)
    assert (RESEARCH_MAX_SEARCHES, RESEARCH_MAX_FALLBACKS) == (5, 3)
    assert len(web.queries) == 8
    model_queries = [q for q in web.queries if q.startswith("topic number")]
    assert len(model_queries) == 5 and len(web.queries) - len(model_queries) == 3


@pytest.mark.parametrize("research_on, llm_calls, searches", [(False, 6, 0), (True, 9, 8)])
def test_llm_calls_per_run_are_unchanged_when_every_search_is_empty(
        tmp_path, brand, monkeypatch, research_on, llm_calls, searches):
    import campaignforge.tools.search as search_mod
    monkeypatch.setitem(search_mod.build_search_tool.__kwdefaults__, "min_interval_s", 0.0)
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    web, writer, critic = Web(), CountingWriter(turns=eager_turns()), FakeCritic()
    state, _ = studio_run(tmp_path, brand, writer, web, critic=critic, research_on=research_on)
    assert state.done
    assert writer.calls + critic.calls == llm_calls              # fallbacks add no LLM call
    assert len(web.queries) == searches                          # 5 model + 3 fallback searches


# ---------- product category ----------------------------------------------------------------
def test_category_comes_from_the_identity_fact_without_the_name():
    assert product_category([IDENTITY]) == PRODUCT
    assert product_category(["Single sign-on is available.", IDENTITY]) == PRODUCT
    assert product_category(["Single sign-on is available."]) is None
    assert product_category([]) is None
    named = product_category(["Acme Flow is a Flow builder for teams."])
    assert named == ProductCategory("Acme Flow", "builder for teams")   # name words removed


def test_grounding_category_prefers_the_anchor_and_skips_negated_facts():
    fact = Fact("F1", IDENTITY.rsplit(" [", 1)[0], "[Product Fact Sheet, Page 1]", "c1", False)
    negated = Fact("F2", "Zentrova Flow is not a CRM.", "[Product FAQ, Page 1]", "c2", True)
    assert grounding_category(None) is None
    assert grounding_category(Grounding()) is None
    assert grounding_category(Grounding(facts=[negated, fact])) == PRODUCT
    other = Fact("F3", "Beta Desk is a help desk tool.", "[X, Page 1]", "c3", False)
    assert grounding_category(Grounding(facts=[other], anchor=fact)) == PRODUCT


def competitor_line(prompt: str) -> str:
    return next(line for line in prompt.splitlines() if line.startswith("1. Competitors"))


def test_category_is_in_the_prompt_and_the_name_is_not_in_the_search_instruction():
    model = Recording(turn("done"))
    run(model, Web(), product=PRODUCT)
    line = competitor_line(model.prompts[0])
    assert PRODUCT.category in line and "leave out every other company" in line
    assert "zentrova" not in line.casefold()
    assert "never put the product's own name in a query" in RESEARCH_SYSTEM
    assert "3 to 6 plain words" in RESEARCH_SYSTEM and "only one platform" in RESEARCH_SYSTEM


def test_missing_category_keeps_the_old_competitor_line():
    model = Recording(turn("done"))
    notes = run(model, Web(), product=None)
    assert competitor_line(model.prompts[0]) == (
        "1. Competitors: who else sells to this audience and which ad angles they use.")
    assert notes.count(NO_RESULTS) == 3


def test_product_name_never_reaches_a_web_query():
    web = Web()
    model = Recording(turn("", search("Zentrova Flow competitors", 1), search("zentrova flow", 2)),
                      turn(TRENDS_ANSWER))
    run(model, web, product=PRODUCT)
    assert web.queries and all("zentrova" not in q.casefold() for q in web.queries)
    assert web.queries[0] == "competitors"


def test_stage_research_passes_the_category_from_grounding():
    fact = Fact("F1", IDENTITY.rsplit(" [", 1)[0], "[Product Fact Sheet, Page 1]", "c1", False)
    model = Recording(turn("done"))
    stage_research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST, Web(), True,
                   Grounding(facts=[fact]))
    assert PRODUCT.category in competitor_line(model.prompts[0])
    model = Recording(turn("done"))
    notes, warnings = stage_research(ToolLLMClient(model, sleep=lambda s: None), blueprint(), REQUEST,
                                     Web(), True, None)
    assert "who else sells" in competitor_line(model.prompts[0]) and warnings == []


# ---------- inside the studio ---------------------------------------------------------------
def studio_run(tmp_path, brand, writer, searcher, critic=None, max_rounds=0, research_on=True):
    docs, index = brand
    out = tmp_path / "out"
    deps = StudioDeps(
        client=ToolLLMClient(writer, sleep=lambda s: None),
        grounder=BrandGrounder(index, FakeEmbedder(), docs_dir=docs),
        critic_llm=LLMClient(critic or FakeCritic(), max_retries=0, sleep=lambda s: None),
        queue=PublishQueue(out / "q.db", out / "banners", now=lambda: NOW),
        searcher=searcher, now=lambda: NOW, tz=timezone.utc, start_date=date(2030, 1, 2))
    config = RunConfig(request=REQUEST, output_dir=out, do_research=research_on, max_revision_rounds=max_rounds)
    return run_studio(config, deps), out


def test_studio_gives_the_researcher_the_category_from_the_brand_facts(tmp_path, brand, monkeypatch):
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    writer = FakeGemini(turns=[turn("", search("Zentrova Flow rivals")), turn(TRENDS_ANSWER)])
    web = Web()
    state, out = studio_run(tmp_path, brand, writer, web)
    prompt = writer.agent_messages[0][0].text
    assert PRODUCT.category in competitor_line(prompt) and "zentrova" not in competitor_line(prompt).casefold()
    assert all("zentrova" not in q.casefold() for q in web.queries)
    assert state.done and (out / "kit.zip").is_file()


def test_studio_completes_when_every_search_is_empty_or_rate_limited(tmp_path, brand, monkeypatch):
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)

    class Limited(Web):
        def __call__(self, query, n, t):
            self.queries.append(query)
            if len(self.queries) == 1:
                return []
            raise ToolError("search is rate limited; try again in a few minutes")

    writer = FakeGemini(turns=[turn("", search(TRENDS_QUERY), search("ops competitors", 2)), turn(TRENDS_ANSWER)])
    web = Limited()
    state, out = studio_run(tmp_path, brand, writer, web)
    assert state.done and state.errors == [] and (out / "kit.zip").is_file()
    assert state.research_notes.count(NO_RESULTS) == 3
    assert [e.status for e in state.events if e.node == NodeName.RESEARCHER] == ["done"]


def test_fallback_research_text_never_reaches_the_ad_copy(tmp_path, brand, monkeypatch):
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    answer = (f"## Competitors\n{NO_RESULTS}\n## Audience pain points\n{NO_RESULTS}\n"
              f"## Platform trends\n- A post says: {INJECTION} (https://source/1)\n")
    writer = FakeGemini(turns=[turn("", search(TRENDS_QUERY)), turn(answer)])
    critic = FakeCritic(policy=lambda platform, call: 6 if call == 1 else 10)   # forces a rewrite
    web = Web(empty={TRENDS_QUERY}, body=INJECTION)
    state, _ = studio_run(tmp_path, brand, writer, web, critic=critic, max_rounds=1)
    assert len(web.queries) == 2                                 # the fallback ran and found it
    assert "FREEFOREVER99" in state.research_notes               # it is in the research notes...
    assert state.revision_round == 1 and len(writer.writer_prompts) >= 2
    assert all("FREEFOREVER99" not in p for p in writer.writer_prompts)   # ...never in the writer
    copy = [t for b in state.blueprint.creative_briefs for t in (b.headline, b.primary_text, b.cta)]
    copy += [d.post_text for d in state.deliverables.values()]
    copy += [s.text for d in state.deliverables.values() for s in d.slides]
    copy += [b.voiceover for d in state.deliverables.values() for b in d.script]
    assert copy and all("FREEFOREVER99" not in t for t in copy)
