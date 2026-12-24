"""Research brings trends and hashtags for EACH campaign platform.

Before: one trends search naming one platform, so in every saved run the notes covered LinkedIn
only, and no hashtags. Offline: fake model, fake search.
"""
from __future__ import annotations

import json
from datetime import date

import pytest

from campaignforge import orchestrator
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import NO_RESULTS, research
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.studio.findings import HEADER
from tests.rag_fakes import FakeGemini
from tests.test_orchestrator import BLUEPRINT
from tests.test_research_sections import REQUEST, FakeCritic, Recording, brand, search, studio_run, turn  # noqa: F401

PAGES = {
    "linkedin": ("https://li.example/a", "LinkedIn document posts lead. Use #OpsLeaders and #B2BMarketing."),
    "instagram": ("https://ig.example/a", "Instagram carousels keep people swiping. Popular: #opslife #smallbusiness"),
    "youtube": ("https://yt.example/a", "YouTube Shorts under 30 seconds do well. Tags: #Shorts"),
}
SEARCHES = [search("ops software competitors", 1), search("operations leaders pain points", 2),
            *(search(f"{p} trends hashtags 2031", i) for i, p in enumerate(("LinkedIn", "Instagram", "YouTube"), 3))]
ANSWER = f"""## Competitors
{NO_RESULTS}
## Audience pain points
{NO_RESULTS}
## Platform trends
- LinkedIn trend: document posts lead (https://source/1)
- LinkedIn hashtags: #OpsLeaders #B2BMarketing #MadeUpTag (https://source/1)
- Instagram trend: carousels keep people swiping (https://source/2)
- Instagram hashtags: #opslife #smallbusiness (https://source/2)
- YouTube trend: Shorts under 30 seconds do well (https://source/3)
- YouTube hashtags: #Shorts (https://source/3)
"""


def web(query, n, t):
    page = next((v for k, v in PAGES.items() if k in query.casefold()), None)
    return [{"title": "t", "href": page[0], "body": page[1]}] if page else []


def blueprint(*platforms):
    bp = CampaignBlueprint.model_validate(BLUEPRINT)
    if platforms:
        bp = bp.model_copy(update={"creative_briefs": [b for b in bp.creative_briefs if b.platform.value in platforms]})
    return bp


def run(answer=ANSWER, *, searcher=web, bp=None, calls=SEARCHES):
    warnings, model = [], Recording(turn("", *calls), turn(answer))
    notes = research(ToolLLMClient(model, sleep=lambda s: None), bp or blueprint(), REQUEST, searcher,
                     today=date(2031, 3, 4), sleep=lambda s: None, warn=warnings.append)
    return notes.split("## Platform trends\n")[1].splitlines(), warnings, model


def test_every_platform_gets_a_trend_and_its_hashtags():
    trends, warnings, _ = run()
    assert trends == [
        "- LinkedIn trend: document posts lead (https://li.example/a)",
        "- LinkedIn hashtags: #OpsLeaders #B2BMarketing (https://li.example/a)",       # #MadeUpTag: not in the source
        "- Instagram trend: carousels keep people swiping (https://ig.example/a)",
        "- Instagram hashtags: #opslife #smallbusiness (https://ig.example/a)",
        "- YouTube trend: Shorts under 30 seconds do well (https://yt.example/a)",
        "- YouTube hashtags: #Shorts (https://yt.example/a)"]
    assert not any("trends for" in w for w in warnings)


def test_the_prompt_asks_for_one_search_per_platform():
    _, _, model = run()
    prompt = model.prompts[0]
    assert "5 searches" in prompt and "hashtags" in prompt
    for name in ("LinkedIn", "Instagram", "YouTube"):
        assert f"{name} trends and hashtags" in prompt


def test_hashtags_no_source_shows_and_invented_links_are_dropped():
    trends, warnings, _ = run("## Platform trends\n"
                              "- LinkedIn hashtags: #Invented #AlsoInvented (https://source/1)\n"
                              "- Instagram trend: carousels (https://invented.example/x)\n"
                              "- YouTube trend: Shorts do well (https://source/3)\n")
    assert trends == ["- YouTube trend: Shorts do well (https://yt.example/a)"]
    [gap] = [w for w in warnings if "no trends for" in w]
    assert "no trends for LinkedIn, Instagram" in gap and "no hashtags for LinkedIn, Instagram, YouTube" in gap


def test_one_platform_cannot_use_up_the_room_of_the_others():
    many = "".join(f"- LinkedIn trend: idea {w} (https://source/1)\n" for w in ("one", "two", "three", "four"))
    trends, _, _ = run("## Platform trends\n" + many + "- YouTube trend: Shorts do well (https://source/3)\n")
    assert len(trends) == 3 and trends[-1].startswith("- YouTube")


def test_a_bullet_that_names_no_platform_gets_it_from_its_search():
    trends, _, _ = run("## Platform trends\n- Carousels keep people swiping (https://source/2)\n")
    assert trends == ["- Instagram: Carousels keep people swiping (https://ig.example/a)"]


@pytest.mark.parametrize("platforms, limit", [(("linkedin",), 3), (("linkedin", "youtube"), 4), ((), 5)])
def test_searches_and_model_turns_stay_within_their_caps(platforms, limit):
    """2 topics + 1 search per platform; at most 3 fallbacks; at most 8 model turns."""
    seen = []
    calls = [search(f"topic number {i}", i) for i in range(12)]
    run(searcher=lambda q, n, t: seen.append(q) or [], bp=blueprint(*platforms), calls=calls)
    assert len([q for q in seen if q.startswith("topic number")]) == limit
    assert len(seen) == limit + 3 <= 8
    stuck = Recording(*[turn("", search(f"loop query {i}", i)) for i in range(20)])
    research(ToolLLMClient(stuck, sleep=lambda s: None), blueprint(*platforms), REQUEST, web, sleep=lambda s: None)
    assert stuck.calls == limit + 2 <= 8


def test_web_hashtags_reach_the_writer_only_as_labelled_findings(tmp_path, brand, monkeypatch):  # noqa: F811
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    import campaignforge.tools.search as search_mod
    monkeypatch.setitem(search_mod.build_search_tool.__kwdefaults__, "min_interval_s", 0.0)
    writer = FakeGemini(turns=[turn("", *SEARCHES), turn(ANSWER)])
    critic = FakeCritic(policy=lambda platform, call: 6 if call == 1 else 10)      # and a revision round
    state, _ = studio_run(tmp_path, brand, writer, web, critic=critic, max_rounds=1)
    assert state.revision_round == 1 and "#OpsLeaders" in state.research_notes
    for prompt in writer.writer_prompts:
        payload = json.loads(prompt.split("\n\nYour previous")[0])
        findings = [c for c in payload.pop("conversation_context") if c.startswith(HEADER)]
        assert len(findings) == 1 and "https://" not in findings[0]
        assert "opsleaders" not in json.dumps(payload).casefold()       # nowhere else in the request
    assert "#OpsLeaders" in writer.writer_prompts[0]
    assert all("#OpsLeaders" not in b.primary_text for b in state.blueprint.creative_briefs)


def test_the_session_keeps_the_longer_notes():
    from campaignforge.memory.short_term import CampaignRef
    CampaignRef(request="x", output_dir="o", platforms=["linkedin"], research_notes="n" * 8000)
