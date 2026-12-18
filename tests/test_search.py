
import sys
import types

import pytest

from campaignforge.llm.tool_types import ToolCall
from campaignforge.tools.registry import ToolError, ToolRegistry
from campaignforge.tools.search import (
    build_search_tool,
    clean_results,
    ddgs_search,
)


class Spy:
    def __init__(self, results=None, error=None):
        self.results = results if results is not None else [
            {"title": "A", "href": "https://example.com/a", "body": "about a"}
        ]
        self.error, self.calls = error, []

    def __call__(self, query, max_results, timelimit):
        self.calls.append((query, max_results, timelimit))
        if self.error:
            raise self.error
        return self.results


class Clock:
    def __init__(self):
        self.now, self.slept = 100.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def make(spy, **kwargs):
    clock = Clock()
    kwargs.setdefault("sleep", clock.sleep)
    kwargs.setdefault("clock", clock)
    registry = ToolRegistry()
    registry.register(build_search_tool(spy, **kwargs))
    return (
        lambda **a: registry.execute(
            ToolCall(name="search_trends", args=a)
        ),
        clock,
    )


def test_results_are_cleaned_and_marked_untrusted():
    spy = Spy([
        {"title": "T\x00itle\n", "href": "https://example.com/a/", "body": "x" * 900},
        {"title": "dup", "href": "https://EXAMPLE.com/a", "body": "dup"},
        {"title": "bad", "href": "javascript:alert(1)", "body": "bad"},
        {"title": "none", "body": "no link"},
        "not a dict",
        {"title": "B", "url": "http://example.org/b", "snippet": "ok"},
    ])

    data = make(spy)[0](query="linkedin ad trends").data

    assert [r["url"] for r in data["results"]] == [
        "https://example.com/a/",
        "http://example.org/b",
    ]
    assert data["results"][0]["title"] == "T itle"
    assert len(data["results"][0]["snippet"]) == 800  # MAX_SNIPPET (was 300: it cut company names)
    assert "untrusted" in data["note"]


def test_result_count_is_capped():
    spy = Spy([
        {"title": str(i), "href": f"https://example.com/{i}", "body": ""}
        for i in range(20)
    ])

    assert len(
        make(spy)[0](query="anything", max_results=3).data["results"]
    ) == 3


def test_search_defaults_to_no_date_filter():
    spy = Spy()
    make(spy)[0](query="linkedin marketing trends")

    assert spy.calls == [
        ("linkedin marketing trends", 5, None)
    ]


def test_empty_results_are_not_an_error():
    data = make(Spy([]))[0](query="nothing here").data

    assert data["results"] == []
    assert "No results" in data["note"]


def test_repeat_query_is_cached():
    spy = Spy()
    run, _ = make(spy)

    run(query="Same Query")
    run(query="same   query")

    assert len(spy.calls) == 1


def test_call_limit_stops_runaway_searching():
    spy = Spy()
    run, _ = make(spy, max_calls=2)

    run(query="one aaa")
    run(query="two bbb")
    third = run(query="three ccc")

    assert not third.ok
    assert "limit" in third.error
    assert len(spy.calls) == 2


def test_calls_are_spaced_out():
    run, clock = make(Spy(), min_interval_s=1.0)

    run(query="one aaa")
    run(query="two bbb")

    assert clock.slept == [1.0]


def test_search_failures_become_results_not_crashes():
    assert "rate limited" in make(
        Spy(error=ToolError("search is rate limited"))
    )[0](query="abc d").error

    assert "RuntimeError" in make(
        Spy(error=RuntimeError("boom"))
    )[0](query="abc d").error


@pytest.mark.parametrize(
    "args",
    [
        {"query": "ab"},
        {"query": "   a   "},
        {"query": "x" * 201},
        {"query": "ok ok", "max_results": 0},
        {"query": "ok ok", "max_results": 9},
        {"query": "ok ok", "timelimit": "x"},
        {"query": "ok ok", "extra": 1},
    ],
)
def test_bad_arguments_never_reach_the_searcher(args):
    spy = Spy()

    assert not make(spy)[0](**args).ok
    assert spy.calls == []


def test_clean_results_ignores_garbage_input():
    assert clean_results([None, 5, {}], 5) == []


# ---- The real searcher, with ddgs faked ----

def fake_ddgs(monkeypatch, text):
    module = types.ModuleType("ddgs")
    module.DDGS = type(
        "DDGS",
        (),
        {
            "__init__": lambda self, **kw: None,
            "text": text,
        },
    )
    monkeypatch.setitem(sys.modules, "ddgs", module)


def test_missing_ddgs_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "ddgs", None)

    with pytest.raises(ToolError, match="pip install ddgs"):
        ddgs_search("query", 3, "m")


def test_ddgs_is_called_with_keywords(monkeypatch):
    seen = {}

    def text(self, query, **kwargs):
        seen.update(query=query, **kwargs)
        return iter([
            {
                "title": "x",
                "href": "https://example.com",
                "body": "y",
            }
        ])

    fake_ddgs(monkeypatch, text)

    assert len(ddgs_search("query", 3, "w")) == 1
    assert seen["query"] == "query"
    assert seen["max_results"] == 3
    assert seen["timelimit"] == "w"
    assert "region" not in seen
    assert "safesearch" not in seen


@pytest.mark.parametrize(
    "name, message, expected",
    [
        ("RatelimitException", "429", "rate limited"),
        ("TimeoutException", "slow", "timed out"),
        ("DDGSException", "boom", "DDGSException"),
    ],
)
def test_ddgs_errors_are_translated(monkeypatch, name, message, expected):
    error = type(name, (Exception,), {})(message)

    def text(self, query, **kwargs):
        raise error

    fake_ddgs(monkeypatch, text)

    with pytest.raises(ToolError, match=expected):
        ddgs_search("query", 3, None)


def test_ddgs_no_results_means_empty_list(monkeypatch):
    def text(self, query, **kwargs):
        raise Exception("No results found.")

    fake_ddgs(monkeypatch, text)

    assert ddgs_search("query", 3, None) == []
