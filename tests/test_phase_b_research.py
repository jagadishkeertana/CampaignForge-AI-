"""Phase B fix 3: empty Competitors sections, split company names, empty sections without a reason.

Evidence: live outputs\\api\\20261221-085846-548bf4d79e1e dropped "Apollo.io, Offers; Workato,
Focuses"; 20261218-192935 dropped "Tray.io, Provides, API-first"; v3 dropped "Make, Listed" and
"Microsoft, Power, ...". The opening verb of the description ("Workato: Focuses on ...") counted
as a company the source had to name. In the other direction, outputs\\research_check.txt kept
"Hidden operational bottlenecks ..." as a Competitors bullet: its opening word matched "hidden".
v3 mp-60day single r3 and tb-linkedin-finance loop r1 had empty sections and no warning: only
"searched and got 0 results" was ever explained. Offline: fake model and fake search.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from campaignforge import orchestrator
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.orchestrator import (GAP_FILTERED, GAP_NO_NOTE, GAP_NO_RESULTS, GAP_NOT_SEARCHED, GAP_WARNING,
                                        NO_RESULTS, RESEARCH_TOPICS, ProductCategory, bullet_names,
                                        company_names, competitor_drop_reason, competitor_source_ok, research,
                                        stage_research)
from campaignforge.rag.pipeline import Grounding
from campaignforge.schemas.blueprint import CampaignBlueprint

try:
    from tests.test_orchestrator import BLUEPRINT
    from tests.test_research_fallback import studio_run
    from tests.test_research_sections import Recording, brand, search, turn  # noqa: F401
    from tests.rag_fakes import FakeGemini
except ImportError:  # pragma: no cover
    from test_orchestrator import BLUEPRINT
    from test_research_fallback import studio_run
    from test_research_sections import Recording, brand, search, turn  # noqa: F401
    from rag_fakes import FakeGemini

PHRASE = "workflow automation"
PRODUCT = ProductCategory("Zentrova Flow", "workflow automation product for B2B operations teams")
SOURCE = ("Top workflow automation tools for 2026: Workato for enterprise integration, Make for agencies, "
          "Tray.io for API-first teams and Microsoft Power Automate for Microsoft 365 shops.")


# ---------- names: the live and v3 strings ----------------------------------------------------
@pytest.mark.parametrize("bullet, names", [
    ("Workato: Focuses on enterprise automation (https://source/1)", ["Workato"]),
    ("Apollo.io: Offers sales intelligence (https://source/1)", ["Apollo.io"]),
    ("Tray.io: Provides API-first automation (https://source/1)", ["Tray.io"]),
    ("Make: Listed as a workflow automation tool (https://source/1)", ["Make"]),
    ("Zapier and Make.com are workflow automation tools (https://Example.com/Zapier)", ["Zapier", "Make.com"]),
])
def test_a_verb_opening_the_description_is_not_a_company(bullet, names):
    assert bullet_names(bullet) == names


def test_adjacent_capitalised_words_are_one_company_in_the_report():
    assert company_names("UiPath and Power Automate are featured (https://x.example)") == ["UiPath", "Power Automate"]
    assert company_names("Microsoft Power Automate - Builds flows for teams") == ["Microsoft Power Automate"]


@pytest.mark.parametrize("bullet", [
    "Workato: Focuses on enterprise integration for operations teams",
    "Make: Listed as a workflow automation tool for agencies",
    "Tray.io: Provides API-first automation",
    "Microsoft Power Automate - Builds flows for Microsoft 365 shops",
])
def test_supported_companies_are_kept_now(bullet):
    assert competitor_source_ok(bullet, SOURCE, PHRASE)


@pytest.mark.parametrize("bullet, source", [
    ("Apollo.io: Offers sales intelligence", SOURCE),                         # not in the source
    ("Workato: Also compared with HubSpot", SOURCE),                          # HubSpot is not named
    ("Workato: Focuses on enterprise integration", "Workato connects enterprise apps."),   # no category
    # Not a company at all (outputs\research_check.txt, kept before this fix):
    ("Hidden operational bottlenecks persist despite workflow automation tools",
     "Operations transformation: hidden operational bottlenecks persist despite investments in "
     "enterprise resource planning and workflow automation tools."),
    ("Teams compare tools on price", SOURCE),
    ("Zapier leads the Nordic market", "zapier leads the nordic workflow automation market"),  # plain names keep their capital
])
def test_unsupported_or_non_company_bullets_are_still_dropped(bullet, source):
    assert not competitor_source_ok(bullet, source, PHRASE)


def test_drop_reasons_say_which_condition_failed():
    sources = {"a": SOURCE, "b": "HubSpot Marketing Hub for email and ads"}
    assert competitor_drop_reason("Apollo.io: Offers sales tools", sources, PHRASE) == "no search result names Apollo.io"
    assert (competitor_drop_reason("HubSpot: Offers marketing automation", sources, PHRASE)
            == "the results that name it do not say 'workflow automation'")
    assert competitor_drop_reason("Hidden costs persist", {"a": "hidden costs of workflow automation"},
                                  PHRASE) == "names no company"


# ---------- every empty section gets its reason -----------------------------------------------
def run(answer, results, *searches, product=PRODUCT):
    reasons, warnings = {}, []
    model = Recording(turn("", *searches), turn(answer))
    notes = research(ToolLLMClient(model, sleep=lambda s: None), CampaignBlueprint.model_validate(BLUEPRINT),
                     "Launch it", lambda q, n, t: list(results), product=product, today=None,
                     sleep=lambda s: None, warn=warnings.append, explain=reasons.__setitem__)
    return notes, reasons, warnings


RESULT = {"title": "Top workflow automation tools", "href": "https://example.com/list", "body": SOURCE}


def test_each_kind_of_empty_section_is_explained():
    answer = ("## Competitors\n- Apollo.io: Offers sales tools (https://source/1)\n"
              "## Platform trends\n- Carousels lead on LinkedIn (https://invented.example/x)\n")
    notes, reasons, _ = run(answer, [RESULT], search("workflow automation alternatives"),
                            search("LinkedIn content trends", 1))
    assert set(reasons) == set(RESEARCH_TOPICS) and notes.count(NO_RESULTS) == 3
    assert reasons["Competitors"].startswith("1 company finding(s) were left out")
    assert "Apollo.io (no search result names Apollo.io)" in reasons["Competitors"]
    assert reasons["Audience pain points"] == GAP_NOT_SEARCHED                      # never searched
    assert reasons["Platform trends"].endswith("did not cite a link that a search returned")


def test_searched_with_results_but_no_note_and_no_results_are_told_apart():
    _, reasons, warnings = run("## Platform trends\nNothing useful.", [RESULT], search("LinkedIn content trends"))
    assert reasons["Platform trends"] == GAP_NO_NOTE.format(hits=1)
    assert warnings == []   # unchanged: no "blocked" warning when results came back
    _, reasons, _ = run("## Platform trends\nNothing.", [], search("LinkedIn content trends"))
    assert reasons["Platform trends"] == GAP_NO_RESULTS


def test_filled_sections_have_no_reason():
    answer = "## Competitors\n- Workato: Focuses on enterprise integration (https://source/1)\n"
    notes, reasons, _ = run(answer, [RESULT], search("workflow automation alternatives"))
    assert "Workato" in notes and "Competitors" not in reasons


def test_stage_research_reports_sections_emptied_by_the_product_filter():
    grounding = Grounding()
    grounding.blocked = {"zentrova"}
    answer = ("## Competitors\n- Workato: Focuses on enterprise integration (https://source/1)\n"
              "## Audience pain points\n- Zentrova users ask for reports (https://source/1)\n")
    model = Recording(turn("", search("workflow automation alternatives"), search("ops pain points", 1)), turn(answer))
    gaps = {}
    notes, warnings = stage_research(ToolLLMClient(model, sleep=lambda s: None),
                                     CampaignBlueprint.model_validate(BLUEPRINT), "Launch it",
                                     lambda q, n, t: [RESULT], True, grounding, gaps=gaps)
    assert gaps["Audience pain points"] == GAP_FILTERED and "Competitors" not in gaps


def test_stage_research_without_gaps_argument_is_unchanged():
    model = Recording(turn("", search("LinkedIn content trends")), turn("## Platform trends\nNothing."))
    notes, warnings = stage_research(ToolLLMClient(model, sleep=lambda s: None),
                                     CampaignBlueprint.model_validate(BLUEPRINT), "Launch it",
                                     lambda q, n, t: [RESULT], True, None)
    assert warnings == [] and notes.count(NO_RESULTS) == 3


# ---------- the studio: a warning and a reason the UI can show -----------------------------------
def test_studio_records_the_reasons_and_warns_when_nothing_else_did(tmp_path, brand, monkeypatch):  # noqa: F811
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    answer = "## Platform trends\nNothing useful."
    writer = FakeGemini(turns=[turn("", search("LinkedIn content trends")), turn(answer)])
    state, _ = studio_run(tmp_path, brand, writer, lambda q, n, t: [RESULT])
    assert set(state.research_gaps) == set(RESEARCH_TOPICS)
    for topic in ("Competitors", "Audience pain points"):
        assert GAP_WARNING.format(topic=topic, reason=GAP_NOT_SEARCHED) in state.warnings
    assert GAP_WARNING.format(topic="Platform trends", reason=GAP_NO_NOTE.format(hits=1)) in state.warnings


def test_studio_does_not_repeat_the_no_results_warning(tmp_path, brand, monkeypatch):  # noqa: F811
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    writer = FakeGemini(turns=[turn("", search("LinkedIn content trends")), turn("## Platform trends\nNone.")])
    state, _ = studio_run(tmp_path, brand, writer, lambda q, n, t: [])
    assert state.research_gaps["Platform trends"] == GAP_NO_RESULTS
    assert sum("Platform trends" in w for w in state.warnings) == 1


def test_api_returns_the_reason_for_each_empty_section(tmp_path):
    from tests import test_pillar7_requirements as p7
    from campaignforge.rag.ingest import load_folder
    from campaignforge.rag.sample_docs import write_samples
    from campaignforge.rag.store import HybridIndex
    from tests.rag_fakes import FakeEmbedder
    docs, index = tmp_path / "docs", tmp_path / "index.npz"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    client = p7.api(tmp_path, (docs, index), research=True)
    body = p7.wait(client, p7.start(client, research=True, max_rounds=0)["id"])
    assert body["status"] == "done"
    # The fake researcher searched once (competitors) and wrote "No reliable results found." for trends.
    assert body["research_gaps"] == [{"topic": "Platform trends", "reason": GAP_NOT_SEARCHED}]
    assert GAP_WARNING.format(topic="Platform trends", reason=GAP_NOT_SEARCHED) in body["warnings"]


def test_both_uis_show_the_reason():
    root = Path(__file__).resolve().parents[1]
    details = (root / "ui" / "web" / "js" / "views" / "details.js").read_text("utf-8")
    assert "research_gaps" in details and "Why: " in details
    assert "research_gaps" in (root / "ui" / "streamlit_app.py").read_text("utf-8")
