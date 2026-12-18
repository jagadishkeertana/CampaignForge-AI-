"""scripts/check_research.py traces one research step (offline, with fakes)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from campaignforge import orchestrator
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.schemas.blueprint import CampaignBlueprint

try:
    from tests.test_orchestrator import BLUEPRINT
    from tests.test_research_sections import Recording, results, search, turn
except ImportError:  # pragma: no cover
    from test_orchestrator import BLUEPRINT
    from test_research_sections import Recording, results, search, turn

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_research.py"


def load():
    spec = importlib.util.spec_from_file_location("check_research", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_trace_shows_searches_raw_answer_and_notes_and_restores_the_module():
    before = orchestrator.shape_research_notes
    model = Recording(turn("", search("ops competitors")), turn("## Competitors\n- Acme (https://source/1)"))
    text = load().trace_research(ToolLLMClient(model, sleep=lambda s: None),
                                 CampaignBlueprint.model_validate(BLUEPRINT), results("https://example.com/a"))
    assert "SEARCH 'ops competitors'" in text and "1 result(s)" in text
    assert "RAW MODEL ANSWER\n## Competitors\n- Acme (https://source/1)" in text
    assert "FINAL NOTES\n## Competitors\n- Acme (https://example.com/a)" in text
    assert orchestrator.shape_research_notes is before


def test_missing_run_folder_is_exit_2(tmp_path, capsys):
    assert load().main([str(tmp_path / "none")]) == 2
    assert "cannot read" in capsys.readouterr().out


def test_category_comes_from_the_saved_grounding_report(tmp_path):
    import json
    source = ("Zentrova Flow is a workflow automation product for B2B operations teams. "
              "It connects to Slack and Google Sheets. [Product Fact Sheet, Page 1]")
    (tmp_path / "grounding_report.json").write_text(json.dumps({
        "facts": [], "claims_by_platform": {"linkedin": []},
        "cited_lines_by_platform": {"linkedin": [{"text": "x", "sources": [source]}]}}), encoding="utf-8")
    product = load().saved_category(tmp_path)
    assert product.category == "workflow automation product for B2B operations teams"
    assert load().saved_category(tmp_path / "missing") is None


def test_trace_shows_the_category_and_the_fallback_search(monkeypatch):
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    product = orchestrator.ProductCategory("Zentrova Flow", "workflow automation product for B2B operations teams")
    model = Recording(turn("", search("Instagram content trends")), turn("## Platform trends\n- X (https://source/1)"))

    def web(query, n, t):
        return [] if query == "Instagram content trends" else [{"title": "Found", "href": "https://example.com/t", "body": "b"}]

    text = load().trace_research(ToolLLMClient(model, sleep=lambda s: None),
                                 CampaignBlueprint.model_validate(BLUEPRINT), web, product=product)
    lines = text.splitlines()
    assert lines[0] == "PRODUCT CATEGORY: workflow automation product for B2B operations teams"
    assert lines[1] == "SEARCH 'Instagram content trends' (timelimit=None): 0 result(s)"
    assert lines[2].startswith("FALLBACK after 0 results for 'Instagram content trends': 'Instagram content trends ")
    assert lines[3].startswith("SEARCH 'Instagram content trends 20") and lines[3].endswith("1 result(s)")
    assert "FINAL NOTES" in text and "https://example.com/t" in text
