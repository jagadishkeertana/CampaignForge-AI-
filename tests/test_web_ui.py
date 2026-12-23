"""Proof Desk (ui/server.py + ui/web), offline: the API is unchanged, the files are served with
types a browser accepts, and the copy-to-source matching works on real API output.

The evidence tests run ui/web/js/evidence.js in Node and are skipped when Node is not installed;
the app itself needs no Node.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from campaignforge.api.app import create_app
from ui.server import create_web_app

try:
    from tests.test_pillar7_requirements import brand, deps_factory, start, wait  # noqa: F401 (brand: fixture)
except ImportError:  # pragma: no cover
    from test_pillar7_requirements import brand, deps_factory, start, wait  # noqa: F401

WEB = Path(__file__).resolve().parents[1] / "ui" / "web"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node is not installed")


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_web_app(outputs_root=tmp_path / "api", rag_index=tmp_path / "none.npz"))


def run_js(tmp_path, module: str, body: str, data=None):
    """Run `body` (which sets `out`) against a copy of a dependency-free module; returns `out`."""
    (tmp_path / "mod.mjs").write_text((WEB / "js" / module).read_text("utf-8"), "utf-8")
    (tmp_path / "data.json").write_text(json.dumps(data), "utf-8")
    (tmp_path / "run.mjs").write_text(
        "import * as m from './mod.mjs';\nimport { readFileSync } from 'node:fs';\n"
        "const data = JSON.parse(readFileSync(new URL('./data.json', import.meta.url), 'utf8'));\nlet out;\n"
        f"{body}\nconsole.log(JSON.stringify(out));\n", "utf-8")
    done = subprocess.run([NODE, str(tmp_path / "run.mjs")], capture_output=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


# ---------- server -----------------------------------------------------------------------
def test_the_api_contract_is_unchanged(client, tmp_path):
    plain = TestClient(create_app(outputs_root=tmp_path / "api2", rag_index=tmp_path / "none.npz"))
    assert client.get("/openapi.json").json() == plain.get("/openapi.json").json()
    assert client.get("/health").json() == plain.get("/health").json()
    assert client.get("/campaigns/nope").status_code == 404


def test_root_opens_the_web_app(client):
    r = client.get("/", follow_redirects=False)
    assert (r.status_code, r.headers["location"]) == (307, "/app/")
    page = client.get("/app/")
    assert page.status_code == 200 and "<title>CampaignForge</title>" in page.text


def test_scripts_and_styles_have_types_the_browser_accepts(client):
    for path, kind in (("js/app.js", "text/javascript"), ("css/app.css", "text/css"), ("icon.svg", "image/svg+xml")):
        r = client.get(f"/app/{path}")
        assert r.status_code == 200 and r.headers["content-type"].startswith(kind), path
        assert r.headers["cache-control"] == "no-cache"


@pytest.mark.parametrize("path", ["/app/../server.py", "/app/%2e%2e/server.py", "/app/..%5cserver.py", "/app/%2e%2e/%2e%2e/.env.example"])
def test_files_outside_the_web_folder_are_not_served(client, path):
    assert client.get(path).status_code == 404


def test_every_local_file_the_page_uses_exists():
    html = (WEB / "index.html").read_text("utf-8")
    used = [WEB / p for p in re.findall(r'(?:href|src)="(?!https?:|#)([^"]+)"', html)]
    for file in (WEB / "js").rglob("*.js"):
        used += [file.parent / p for p in re.findall(r"from '(\.[^']+)'", file.read_text("utf-8"))]
    for file in (WEB / "css").glob("*.css"):
        used += [file.parent / p for p in re.findall(r'@import url\("([^"]+)"\)', file.read_text("utf-8"))]
    assert len(used) > 10
    assert [str(p) for p in used if not p.is_file()] == []


def test_api_text_is_never_parsed_as_html():
    source = "\n".join(p.read_text("utf-8") for p in (WEB / "js").rglob("*.js"))
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(", source)


def test_the_page_calls_only_routes_the_api_has(client):
    source = "\n".join(p.read_text("utf-8") for p in (WEB / "js").rglob("*.js"))
    called = {re.sub(r"\$\{[^}]*\}", "{}", p) for p in re.findall(r"[`'](/(?:campaigns|health)[^`']*)[`']", source)}
    routes = {re.sub(r"\{[^}]*\}", "{}", p) for p in client.get("/openapi.json").json()["paths"]}
    assert called and called <= routes


# ---------- evidence ---------------------------------------------------------------------
@needs_node
def test_a_real_run_shows_every_citation_beside_its_line(tmp_path, brand):  # noqa: F811
    docs, index = brand
    web = TestClient(create_web_app(outputs_root=tmp_path / "api", rag_index=index, docs_dir=docs,
                                    build_deps=deps_factory(brand, research=True)))
    body = wait(web, start(web, max_rounds=0, research=True)["id"])
    assert body["status"] == "done" and len(body["platforms"]) == 3
    out = run_js(tmp_path, "evidence.js", """
      out = { platforms: data.platforms.map((p) => ({ sections: m.copySections(p).map((s) => [s.title,
        s.lines.map((l) => ({ text: l.text, sources: l.citation?.sources ?? [], label: l.label }))]), verdict: m.verdict(p) })),
        facts: m.factsUsed(data.platforms), research: m.researchSections(data.research_notes) };""", body)
    for platform, shown in zip(body["platforms"], out["platforms"]):
        lines = [line for _, section in shown["sections"] for line in section]
        assert platform["citations"]
        for citation in platform["citations"]:
            assert any(line["sources"] == citation["sources"] for line in lines), citation
        for part in [*platform["slides"], *platform["script"]]:
            if part["source"]:  # a line the API labels with a source also shows the quote
                assert any(line["label"] == part["source"] and line["sources"] for line in lines), part
        post = [t.strip() for t in platform["post_text"].split("\n") if t.strip()]
        assert [t for t in post if t not in [line["text"] for line in lines]] == []  # no copy is hidden
        assert shown["verdict"]["score"] == f"{platform['score']:g}/10"
    assert out["facts"] and all(f["refs"] and f["quote"] for f in out["facts"])
    assert [s["title"] for s in out["research"]] == ["Competitors", "Audience pain points", "Platform trends"]
    assert out["research"][0]["items"][0]["urls"] == ["https://example.com/a"]


@needs_node
def test_a_citation_that_matches_no_line_is_still_shown(tmp_path):
    platform = {"slides": [], "script": [], "post_text": "Hello\n\nWorld",
                "citations": [{"text": "It syncs. [Doc, Page 2]", "sources": ["It syncs daily. [Doc, Page 2]"]}]}
    out = run_js(tmp_path, "evidence.js", "out = m.copySections(data);", platform)
    assert [s["title"] for s in out] == ["Post", "Other cited lines"]
    assert [line["citation"] for line in out[0]["lines"]] == [None, None]  # never credited to other copy
    assert out[1]["lines"][0]["citation"]["sources"] == ["It syncs daily. [Doc, Page 2]"]


@needs_node
def test_marking_shared_words_never_changes_the_quote(tmp_path):
    cases = [["Zentrova Flow connects to Slack and Google Sheets.", "Zentrova Flow connects to Slack."],
             ["The Team plan costs 49 US dollars.", "Book a demo"], ["", "x"], ["One two one two.", "one two"]]
    out = run_js(tmp_path, "evidence.js", "out = data.map(([q, l]) => m.markShared(q, l));", cases)
    assert ["".join(p["text"] for p in parts) for parts in out] == [q for q, _ in cases]
    assert [p["text"] for p in out[0] if p["match"]] == ["Zentrova Flow connects to Slack"]
    assert not any(p["match"] for p in out[1])


@needs_node
def test_a_critic_that_could_not_answer_is_not_shown_as_zero(tmp_path):
    base = {"rubric": {}, "hard_failures": [], "passed": False, "needs_review": True}
    cases = [{**base, "score": 0}, {**base, "score": None, "passed": None}, {**base, "score": 0, "hard_failures": ["dims"]},
             {**base, "score": 9, "passed": True, "needs_review": False, "rubric": {"brand_tone": 2}}]
    out = run_js(tmp_path, "evidence.js", "out = data.map(m.verdict);", cases)
    assert [v["score"] for v in out] == [None, None, "0/10", "9/10"]
    assert out[0]["word"] == "Not scored, needs review" and out[3]["word"] == "Passed"


@needs_node
def test_messages_and_schedule_totals(tmp_path):
    rows = [{"day": d, "platform": p, "spend_usd": 1.5, "est_clicks": 2, "est_leads": 0.5, "post": d == 1}
            for d in (2, 1) for p in ("linkedin", "youtube")]
    out = run_js(tmp_path, "format.js", """
      out = { s: m.scheduleSummary(data), both: m.notice('Budget $5 and 7 days were assumed (x); pass --budget/--days to set them.'),
        field: m.fieldError("--budget must be a number"), quota: m.shortError('Gemini API error 429: quota\\nmore') };""", rows)
    assert out["s"]["total"] == 6 and [d["day"] for d in out["s"]["days"]] == [1, 2]
    assert [p["posts"] for p in out["s"]["platforms"]] == [1, 1]
    assert out["both"].endswith("You can set them when you create a campaign.") and out["field"].startswith("Budget must")
    assert "quota is used up" in out["quota"]


@needs_node
def test_a_post_day_says_what_the_queue_holds(tmp_path):
    cells = [{"queue_status": s} for s in ("queued", "held", "planned", "")]
    out = run_js(tmp_path, "format.js", "out = data.map((c) => m.postLabel(c));", cells)
    assert out == ["Queued", "Held", "Planned", "Post"]          # "": a run made before the column


# ---------- lists, filters and form checks -------------------------------------------------
def platform_result(score, **more):
    """One platform as job_view reports it. Score 0 with an empty rubric is a critic that never answered."""
    return {"score": score, "rubric": {"brand_tone": 1} if score else {}, "hard_failures": [], "passed": bool(score),
            "needs_review": not score, **more}


@needs_node
def test_a_campaign_is_ranked_by_its_lowest_real_score(tmp_path):
    silent, waiting = platform_result(0), platform_result(None)
    real_zero = platform_result(0, hard_failures=["dims"])
    cases = [[platform_result(9), platform_result(8)], [platform_result(9), silent, platform_result(7)], [silent, silent],
             [platform_result(9), real_zero], [], [platform_result(9), waiting]]
    out = run_js(tmp_path, "evidence.js", """
      out = { done: data.map((p) => m.campaignScore(p)), running: m.campaignScore(data[5], true), none: m.campaignScore([data[5][1]], true) };""", cases)
    assert [(c["lowest"], c["scoring"]) for c in out["done"]] == [
        (8, "all"), (7, "partly"), (None, "none"), (0, "all"), (None, "pending"), (9, "partly")]
    assert (out["running"]["lowest"], out["running"]["scoring"]) == (9, "all")  # still being scored is not "not scored"
    assert out["none"] == {"lowest": None, "scoring": "pending"}


ENTRIES = [{"id": i, "created": f"2026-12-{day}T10:00:00+00:00", "text": text, "status": status, "scoring": scoring, "lowest": lowest}
           for i, day, text, status, scoring, lowest in (
               ("nine", 10, "Launch Flow\nStop manual work", "done", "all", 9), ("zero", 11, "Launch Café", "done", "all", 0),
               ("none", 12, "Launch Flow\nWhere do approvals get stuck?", "done", "none", None),
               ("partly", 13, "Launch Flow", "partial", "partly", 7), ("queued", 14, "Launch Flow", "queued", "pending", None),
               ("gone", 15, "Old brief", None, "pending", None))]


@needs_node
@pytest.mark.parametrize("view, ids", [
    ({}, ["gone", "queued", "partly", "none", "zero", "nine"]),
    ({"sort": "oldest"}, ["nine", "zero", "none", "partly", "queued", "gone"]),
    ({"sort": "lowest"}, ["zero", "partly", "nine", "gone", "queued", "none"]),  # a real 0 first, no score last
    ({"status": "unscored"}, ["partly", "none"]),
    ({"status": "done"}, ["none", "zero", "nine"]),
    ({"status": "running"}, ["queued"]),
    ({"query": "  STUCK approvals "}, ["none"]),
    ({"query": "cafe"}, ["zero"]),
    ({"query": "flow", "status": "failed"}, []),
])
def test_search_status_and_sort(tmp_path, view, ids):
    body = "const copy = JSON.stringify(data.entries); out = { ids: m.arrange(data.entries, { ...m.DEFAULT_VIEW, ...data.view }).map((e) => e.id), same: copy === JSON.stringify(data.entries) };"
    assert run_js(tmp_path, "listing.js", body, {"entries": ENTRIES, "view": view}) == {"ids": ids, "same": True}


@needs_node
def test_the_score_sort_says_what_it_sorts_by(tmp_path):
    out = run_js(tmp_path, "listing.js", "out = [Object.fromEntries(m.SORTS), Object.fromEntries(m.STATUS_FILTERS)];")
    assert out[0]["lowest"] == "Lowest platform score" and out[1]["unscored"] == "Not scored"


@needs_node
def test_a_hidden_or_moved_line_gets_a_sensible_selection(tmp_path):
    lines = [{"id": "line-0", "text": "a"}, {"id": "line-1", "text": "b"}, {"id": "line-2", "text": "c"}]
    cases = [[lines, None], [lines, lines[1]], [lines[1:], lines[0]], [[], lines[0]], [lines, {"id": "line-0", "text": "c"}],
             [lines, {"id": "line-1", "text": "rewritten"}]]
    out = run_js(tmp_path, "listing.js", "out = data.map(([v, c]) => m.keepSelection(v, c)?.id ?? null);", cases)
    assert out == ["line-0", "line-1", "line-1", None, "line-2", "line-1"]


@needs_node
def test_shared_wording_is_marked_in_the_copy_line_too(tmp_path):
    quotes = ["The free trial lasts 14 days.", "The Team plan costs 49 US dollars per user per month."]
    cases = [["Try it: the free trial lasts 14 days, then 49 US dollars per user.", quotes], ["Book a demo", quotes], ["", quotes],
             ["trial lasts The Team", ["The free trial lasts", "The Team plan"]]]
    out = run_js(tmp_path, "evidence.js", "out = data.map(([l, q]) => m.markLine(l, q));", cases)
    assert ["".join(p["text"] for p in parts) for parts in out] == [line for line, _ in cases]  # the copy never changes
    assert [p["text"] for p in out[0] if p["match"]] == ["the free trial lasts 14 days", "49 US dollars per user"]
    assert not any(p["match"] for p in out[1])


@needs_node
def test_the_form_never_refuses_what_the_api_accepts(tmp_path):
    from campaignforge.studio.preflight import (MAX_DAYS, MAX_REQUEST_CHARS, MIN_DAYS, PreflightError, check_options,
                                                check_request, parse_budget)

    def accepted(check, *values):
        try:
            check(*values)
        except PreflightError:
            return False
        return True

    budgets = ["4000", "$4,000", " 1250.50 ", "1e3", "1_000", "٤٠٠", "4k", "4000 USD", "four thousand", "$", "nan", "0", "-5", "12.505", ""]
    days = [str(d) for d in (MIN_DAYS - 1, MIN_DAYS, 14, MAX_DAYS, MAX_DAYS + 1)]
    briefs = ["", "  ", "one two", "Launch a campaign", "Lancez une campagne", "x" * 10, "ab cd ef " * 223,
              ("ab cd ef " * 300)[:MAX_REQUEST_CHARS], ("ab cd ef " * 300)[:MAX_REQUEST_CHARS - 1] + "gh", "ab cd ef " + "\U0001F680" * 1500]
    out = run_js(tmp_path, "checks.js", """
      out = { budgets: data.budgets.map(m.checkBudget), days: data.days.map((d) => m.checkDays(d)), briefs: data.briefs.map(m.checkRequest), bad: m.checkDays('', true) };""",
                 {"budgets": budgets, "days": days, "briefs": briefs})
    for text, error in zip(budgets, out["budgets"]):
        assert not (error and text.strip() and accepted(parse_budget, text)), text
    assert [b for b, e in zip(budgets, out["budgets"]) if e] == ["4k", "4000 USD", "four thousand", "$", "nan"]
    assert [not e for e in out["days"]] == [accepted(check_options, None, int(d)) for d in days]
    assert [not e for e in out["briefs"]] == [accepted(check_request, b) for b in briefs]
    assert out["bad"]


def test_scripted_motion_is_off_when_reduced_motion_is_set():
    """CSS motion is switched off once in base.css; every scripted animation must ask first."""
    assert "prefers-reduced-motion: reduce" in (WEB / "css" / "base.css").read_text("utf-8")
    for file in (WEB / "js").rglob("*.js"):
        code = file.read_text("utf-8")
        assert code.count(".animate(") == 0 or "reducedMotion()" in code, file.name


# ---------- the settings panel of the new campaign form ---------------------------------------
# Just enough of a page for views/create.js to draw itself in Node (no browser, no packages).
FAKE_PAGE = """
class El {
  constructor(tag) { this.tagName = tag; this.kids = []; this.attrs = {}; this.on = {}; this.className = ''; this.validity = {};
    this.classList = { toggle() {} }; this.isConnected = true; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(k, f) { (this.on[k] ??= []).push(f); }
  append(...kids) { this.kids.push(...kids); }
  replaceChildren(...kids) { this.kids = kids; }
  focus() {}
  get textContent() { return this.kids.map((k) => (typeof k === 'string' ? k : k.textContent)).join(''); }
  set textContent(text) { this.kids = [String(text)]; }
  all(test) { return this.kids.filter((k) => k instanceof El).flatMap((k) => [...(test(k) ? [k] : []), ...k.all(test)]); }
  async fire(kind) { for (const f of this.on[kind] ?? []) await f({ target: this, preventDefault() {} }); }
}
const kept = new Map(), sent = [];
const storage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => kept.set(k, v), removeItem: (k) => kept.delete(k) };
const announcer = new El('div');
Object.assign(globalThis, { localStorage: storage, sessionStorage: storage, matchMedia: () => ({ matches: true }),
  document: { createElement: (tag) => new El(tag), getElementById: () => announcer },
  fetch: async (url, options) => { sent.push(options?.method ?? 'GET');
    return { ok: true, status: 200, json: async () => data.health, text: async () => JSON.stringify(data.health) }; } });
const { createView } = await import('./js/views/create.js');
const view = createView();
const settle = () => new Promise((r) => setTimeout(r, 20));
const byId = (id) => view.all((e) => e.attrs.id === id)[0];
const type = async (id, text) => { byId(id).value = text; await byId(id).fire('input'); };
const panel = () => ({ ...Object.fromEntries(view.all((e) => e.className === 'plan')[0].kids.map((d) => d.kids.map((k) => k.textContent))),
  note: view.all((e) => e.className === 'system')[0].textContent });
"""
HEALTHY = {"status": "ok", "rag_index": True, "busy": False}
WAITING = "Waiting for your brief"
CLAIMS = "Product claims come only from your indexed brand documents."


def run_form(tmp_path, body: str, health=HEALTHY):
    shutil.copytree(WEB / "js", tmp_path / "js")
    (tmp_path / "package.json").write_text('{"type": "module"}', "utf-8")
    return run_js(tmp_path, "checks.js", FAKE_PAGE + body, {"health": health})


@needs_node
def test_the_form_waits_for_a_brief_before_it_says_anything_is_ready(tmp_path):
    out = run_form(tmp_path, """
      out = [panel()]; await settle(); out.push(panel());
      await type('request', '   '); out.push(panel());
      await type('request', 'Launch Zentrova Flow, budget $8,000 for 3 weeks'); out.push(panel());
      await type('request', ''); out.push(panel());""")
    first, empty, blank, written, cleared = out
    assert first["note"] == "Checking the API…"
    for state in (first, empty, blank, cleared):
        assert [state[k] for k in ("Platforms", "Budget", "Length")] == [WAITING] * 3
        assert "Ready to start" not in state["note"]
    assert empty["note"] == blank["note"] == cleared["note"] == f"Write a brief to start. {CLAIMS}"
    assert written["note"] == f"Ready to start. {CLAIMS}"
    # The brief is not read in the browser: the panel says where the values will come from.
    assert [written[k] for k in ("Platforms", "Budget", "Length")] == [
        "Taken from your brief", "From your brief, else $5,000", "From your brief, else 14 days"]
    assert empty["Revisions"] == "Up to 2" and empty["Web research"] == "On"


@needs_node
def test_settings_filled_in_on_the_form_are_shown_without_a_brief(tmp_path):
    out = run_form(tmp_path, """await settle();
      const box = view.all((e) => e.attrs.name === 'platforms' && e.value === 'LinkedIn')[0];
      box.checked = true; await box.fire('change');
      await type('budget', '8000'); out = [panel()];
      await type('days', '21'); out.push(panel());""")
    assert (out[0]["Platforms"], out[0]["Budget"], out[0]["Length"]) == ("LinkedIn", "$8000", WAITING)
    assert out[1]["Length"] == "21 days" and out[1]["note"].startswith("Write a brief to start.")


@needs_node
def test_the_example_brief_makes_the_form_ready(tmp_path):
    out = run_form(tmp_path, """await settle();
      await view.all((e) => e.textContent === 'Use an example brief')[0].fire('click'); out = panel();""")
    assert out["note"].startswith("Ready to start.") and out["Platforms"] == "Taken from your brief"


@needs_node
@pytest.mark.parametrize("health, says", [({**HEALTHY, "rag_index": False}, "index is missing"),
                                          ({**HEALTHY, "busy": True}, "Another campaign is running")])
def test_a_server_problem_is_still_said_with_and_without_a_brief(tmp_path, health, says):
    out = run_form(tmp_path, "await settle(); out = [panel().note]; await type('request', 'Launch a campaign'); out.push(panel().note);", health)
    assert all(says in note and "Ready to start" not in note and "Write a brief" not in note for note in out)


@needs_node
def test_the_defaults_stay_explained_under_the_fields_and_an_empty_brief_is_not_sent(tmp_path):
    out = run_form(tmp_path, """await settle();
      out = { budget: byId('budget-help').textContent, days: byId('days-help').textContent };
      await view.all((e) => e.tagName === 'form')[0].fire('submit');
      out.error = byId('request-help').textContent; out.sent = sent;""")
    assert out["budget"] == "In US dollars. Blank = amount in your request, else $5,000."
    assert out["days"] == "From 1 to 90. Blank = length in your request, else 14 days."
    assert out["error"] == "Write a brief first." and out["sent"] == ["GET"]     # only the health check
