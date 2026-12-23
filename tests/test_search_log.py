"""Every web search request of the research step is recorded: state.json, copy deck, CLI output.

outputs\\live_seven could not say how many Tavily credits it used. A Tavily request that failed or
found nothing (DuckDuckGo then answers) is recorded and counted too: it may still cost a credit.
Fakes only: no network, never a real key.
"""
from __future__ import annotations

import json
import logging

import pytest

import campaignforge.tools.search as search_mod
from campaignforge import orchestrator
from campaignforge.config import Settings
from campaignforge.studio import cli as studio_cli
from campaignforge.studio.graph import NodeName, Studio
from campaignforge.studio.state import CampaignState
from campaignforge.tools.registry import ToolError
from campaignforge.tools.search import SearchLog, SearchRecord, searcher_from_settings, tavily_requests_line
from tests.test_research_sections import search, turn
from tests.test_studio_revise import CHANGE, REQUEST, brand, kit, load, world  # noqa: F401
from tests.test_tavily_research import KEY, Backup, Opener, http_error, item, reply

FOUND = {"title": "LinkedIn trends", "href": "https://example.com/t", "body": "carousels"}


def logged(monkeypatch, opener, backup, key=KEY):
    monkeypatch.setattr(search_mod, "_tavily_post", opener)
    monkeypatch.setattr(search_mod, "ddgs_search", backup)
    log = SearchLog()
    return log, searcher_from_settings(Settings(_env_file=None, tavily_api_key=key), log=log)


def rows(log):
    return [(r.provider, r.query, r.results, r.fell_back) for r in log]


# ---------- what is recorded -----------------------------------------------------------------
def test_an_answer_from_tavily_is_one_request(monkeypatch):
    log, searcher = logged(monkeypatch, Opener(reply(item())), Backup())
    searcher("ops trends", 5, None)
    assert rows(log) == [("Tavily", "ops trends", 1, False)]


@pytest.mark.parametrize("answer, error", [(reply(), ""), (http_error(429), "rate limit"), (TimeoutError(), "timed out")])
def test_an_empty_or_failed_tavily_request_is_recorded_before_the_backup(monkeypatch, answer, error):
    log, searcher = logged(monkeypatch, Opener(answer), Backup([FOUND]))
    searcher("ops trends", 5, None)
    assert rows(log) == [("Tavily", "ops trends", 0, True), ("DuckDuckGo", "ops trends", 1, False)]
    assert error in log[0].error and bool(log[0].error) == bool(error)
    assert tavily_requests_line(log) == "Tavily requests sent: 1 (basic search, 1 credit each per Tavily's docs)"


@pytest.mark.parametrize("key, providers", [(KEY, ["Tavily", "DuckDuckGo"]), ("", ["DuckDuckGo"])])
def test_a_failed_duckduckgo_search_is_recorded_too(monkeypatch, key, providers):
    def down(query, n, t):
        raise ToolError("search is rate limited; try again in a few minutes")
    log, searcher = logged(monkeypatch, Opener(reply()), down, key)
    with pytest.raises(ToolError):
        searcher("ops trends", 5, None)
    assert [r.provider for r in log] == providers
    assert "rate limited" in log[-1].error and not log[-1].fell_back


def test_without_a_key_no_tavily_request_is_counted(monkeypatch):
    log, searcher = logged(monkeypatch, Opener(reply()), Backup([FOUND]), "")
    searcher("ops trends", 5, None)
    assert rows(log) == [("DuckDuckGo", "ops trends", 1, False)]
    assert tavily_requests_line(log).startswith("Tavily requests sent: 0 ")


# ---------- a whole run ------------------------------------------------------------------------
@pytest.fixture
def live(world, brand, monkeypatch, tmp_path):  # noqa: F811
    """A CLI run with research: Tavily answers the first search, refuses the second, is empty after."""
    settings = Settings(_env_file=None, gemini_api_key="key", tavily_api_key=KEY, campaignforge_logo="")
    monkeypatch.setattr(studio_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(orchestrator, "RESEARCH_FALLBACK_PAUSE_S", 0.0)
    monkeypatch.setitem(search_mod.build_search_tool.__kwdefaults__, "min_interval_s", 0.0)
    world.opener, world.backup = Opener(reply(item()), http_error(401), reply()), Backup([FOUND])
    monkeypatch.setattr(search_mod, "_tavily_post", world.opener)
    monkeypatch.setattr(search_mod, "ddgs_search", world.backup)
    world.model.turns = [turn("", search("workflow | software", 1), search("ops pain points", 2),
                              search("LinkedIn trends", 3)), turn("## Competitors\nNone.")]
    world.args = ["run", "--output-dir", str(world.out), "--docs", str(brand[0]), "--rag-index", str(brand[1]),
                  "--no-memory", "--session", "s1", "--sessions-dir", str(tmp_path / "sessions"), REQUEST]
    return world


def test_state_deck_kit_and_cli_agree(live, capsys):
    assert studio_cli.main(live.args) == 0
    state, out = load(live.out), capsys.readouterr().out
    assert len(live.opener.requests) == 3 and len(live.backup.queries) == 2
    assert [r.provider for r in state.searches].count("Tavily") == 3
    assert [r.query for r in state.searches if r.provider == "DuckDuckGo"] == live.backup.queries
    line = "Tavily requests sent: 3 (basic search, 1 credit each per Tavily's docs)"
    deck = kit(live.out)["copy_deck.md"].decode("utf-8").replace("\r\n", "\n")
    assert line in out and line in deck
    table = deck.split("## Web searches")[1].split("\n## ")[0]
    assert "| 1 | Tavily | workflow \\| software | 1 | no |" in table
    assert "| 2 | Tavily | ops pain points | 0 | yes" in table and "HTTP 401" in table
    assert "| 3 | DuckDuckGo | ops pain points | 1 | no |" in table


def test_a_revise_keeps_the_log_and_sends_nothing(live, capsys):
    assert studio_cli.main(live.args) == 0
    before = load(live.out).searches
    capsys.readouterr()
    assert live.revise(CHANGE) == 0
    assert load(live.out).searches == before and len(live.opener.requests) == 3
    assert "Tavily requests sent: 3 " in (live.out / "copy_deck.md").read_text("utf-8")
    assert "Tavily requests sent" not in capsys.readouterr().out          # the revise sent none


def test_the_key_is_never_written_or_logged(live, capsys, caplog):
    with caplog.at_level(logging.DEBUG):
        assert studio_cli.main(live.args) == 0
    printed = capsys.readouterr()
    assert KEY not in caplog.text + printed.out + printed.err
    for path in live.out.rglob("*"):
        assert not path.is_file() or KEY.encode() not in path.read_bytes(), path


def test_requests_of_a_research_step_that_crashed_are_kept(live, monkeypatch):
    def crash(client, blueprint, request, searcher, *a, **kw):
        searcher("ops trends", 5, None)
        raise RuntimeError("bug")
    monkeypatch.setattr("campaignforge.studio.graph.stage_research", crash)
    studio_cli.main(live.args)
    sent = [r for r in load(live.out).searches if r.provider == "Tavily"]
    assert len(sent) == len(live.opener.requests) > 0


def test_no_research_and_old_runs_have_no_search_section(world):  # noqa: F811
    state = world.run()
    assert state.searches is None                                       # not recorded, not "0 sent"
    assert "## Web searches" not in (world.out / "copy_deck.md").read_text("utf-8")
    old = json.loads(state.model_dump_json())
    del old["searches"]
    assert CampaignState.model_validate(old).searches is None


def test_the_api_records_searches_too(live, brand, monkeypatch, tmp_path):  # noqa: F811
    from campaignforge.api.app import default_deps_factory
    from campaignforge.studio.state import RunConfig
    settings = Settings(_env_file=None, gemini_api_key="key", tavily_api_key=KEY, campaignforge_logo="")
    monkeypatch.setattr("campaignforge.config.get_settings", lambda: settings)
    monkeypatch.setattr("campaignforge.api.app.get_settings", lambda: settings, raising=False)
    deps = default_deps_factory(brand[1], brand[0], tmp_path / "m.db")(RunConfig(request="x", output_dir=tmp_path))
    deps.searcher("ops trends", 5, None)
    assert rows(deps.search_log) == [("Tavily", "ops trends", 1, False)]


def test_the_record_is_strict():
    with pytest.raises(ValueError):
        SearchRecord(provider="Tavily", query="q", results=0, fell_back=False, key="x")
