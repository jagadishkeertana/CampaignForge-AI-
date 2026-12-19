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
