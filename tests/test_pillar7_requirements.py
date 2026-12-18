"""Pillar 7 requirements, end to end through the API (and the Streamlit page), offline.

The real LangGraph studio runs with fake LLMs (FakeGemini writer and researcher, scripted
FakeCritic), the sample brand PDFs, a fake embedder and the placeholder image provider.
No network, no keys, no .env.
"""
from __future__ import annotations

import io
import threading
import time
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient
from PIL import Image

from campaignforge.api.app import create_app
from campaignforge.llm.client import LLMClient
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.tool_types import ToolCall
from campaignforge.llm.turns import Message, ModelTurn
from campaignforge.llm.types import Usage
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex
from campaignforge.studio.graph import StudioDeps, run_studio
from campaignforge.studio.state import NodeName
from campaignforge.tools.banner import BANNER_SIZES
from campaignforge.tools.publisher import PublishQueue

try:
    from tests.rag_fakes import FakeEmbedder, FakeGemini
    from tests.test_studio_graph import FakeCritic, FlakyGrounder
except ImportError:  # pragma: no cover
    from rag_fakes import FakeEmbedder, FakeGemini
    from test_studio_graph import FakeCritic, FlakyGrounder

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
RESEARCH_ANSWER = ("## Competitors\n- Acme Ops runs webinar ads for ops leads (https://example.com/a)\n"
                   "## Audience pain points\n- Ops teams lose hours to status updates (https://example.com/a)\n"
                   "## Platform trends\nNo reliable results found.\n")


def research_turns():
    search = ToolCall(name="search_trends", args={"query": "ops automation competitors"}, id="s1")
    return [ModelTurn(Message(role="model"), (search,), Usage()),
            ModelTurn(Message(role="model", text=RESEARCH_ANSWER), (), Usage())]


@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    root = tmp_path_factory.mktemp("p7_brand")
    docs, index = root / "docs", root / "index.npz"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    return docs, index


def deps_factory(brand, *, critic=None, ground_failures=0, research=False):
    docs, index = brand

    def build(config):
        writer = FakeGemini(turns=research_turns() if research else ())
        return StudioDeps(
            client=ToolLLMClient(writer, sleep=lambda s: None),
            grounder=FlakyGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode=config.copy_mode,
                                   failures=ground_failures),
            critic_llm=LLMClient(critic or FakeCritic(), max_retries=0, sleep=lambda s: None),
            # The source says the category and names the company, as the competitor check needs.
            searcher=lambda q, n, t: [{"title": "Acme", "href": "https://example.com/a",
                                       "body": "Acme Ops is a workflow automation tool; ads for ops leads"}],
            queue=PublishQueue(Path(config.output_dir) / "publish_queue.db", Path(config.output_dir) / "banners",
                               now=lambda: NOW),
            now=lambda: NOW, tz=timezone.utc, start_date=date(2030, 1, 2))
    return build


def api(tmp_path, brand, **kw):
    docs, index = brand
    runner = kw.pop("runner", run_studio)
    build = kw.pop("build_deps", None) or deps_factory(brand, **kw)
    return TestClient(create_app(outputs_root=tmp_path / "api", rag_index=index, docs_dir=docs,
                                 build_deps=build, runner=runner))


def start(client, **body):
    r = client.post("/campaigns", json={"request": REQUEST, **body})
    assert r.status_code == 202, r.text
    return r.json()


def wait(client, job_id, timeout=120.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/campaigns/{job_id}").json()
        if body["status"] not in ("queued", "running"):
            return body
        time.sleep(0.05)
    raise AssertionError("run did not finish")


# ---------- 1. Creative Director: failures ----------------------------------------------------
def test_worker_failing_once_is_retried_and_recovers(tmp_path, brand):
    client = api(tmp_path, brand, ground_failures=1)
    body = wait(client, start(client, max_rounds=0)["id"])
    copy_events = [e["status"] for e in body["events"] if e["agent"] == "copywriter"]
    assert copy_events == ["failed", "done"]                     # one retry, no degraded try
    assert body["status"] == "done" and body["incomplete"] == [] and body["kit_ready"]
    assert not any("strict mode" in w for w in body["warnings"])
    assert any("index unreadable" in e for e in body["errors"])  # the failure is reported, not hidden


def test_permanent_failure_gives_a_partial_kit_and_a_clear_status(tmp_path, brand):
    client = api(tmp_path, brand, ground_failures=99)
    job = start(client, max_rounds=0)
    body = wait(client, job["id"])
    assert body["status"] == "partial" and body["kit_ready"] is True
    assert body["incomplete"] and "copy (copywriter)" in body["incomplete"]
    assert len([e for e in body["events"] if e["agent"] == "copywriter" and e["status"] == "failed"]) == 3
    assert body["queued_posts"] == 0
    names = zipfile.ZipFile(io.BytesIO(client.get(f"/campaigns/{job['id']}/kit").content)).namelist()
    assert "copy_deck.md" in names
    deck = (Path(job["output_dir"]) / "copy_deck.md").read_text("utf-8")
    assert "Partial campaign kit" in deck


# ---------- 5. Strategist & QA: schedule, budget, approval queue ------------------------------
@pytest.mark.parametrize("budget, cents", [("4000", 400000), ("1234.57", 123457)])
def test_14_day_schedule_covers_days_1_to_14_and_spends_the_budget_exactly(tmp_path, brand, budget, cents):
    client = api(tmp_path, brand)
    job = start(client, budget=budget, days=14, max_rounds=0)
    body = wait(client, job["id"])
    rows = body["schedule"]
    platforms = {r["platform"] for r in rows}
    assert platforms == {"linkedin", "instagram", "youtube"}
    for p in platforms:
        assert sorted(r["day"] for r in rows if r["platform"] == p) == list(range(1, 15))
    assert sum(round(r["spend_usd"] * 100) for r in rows) == cents
    with zipfile.ZipFile(io.BytesIO(client.get(f"/campaigns/{job['id']}/kit").content)) as z:
        assert z.read("schedule.csv").decode("utf-8").startswith("day,")


def test_only_passing_posts_are_queued_and_they_wait_for_approval(tmp_path, brand):
    critic = FakeCritic(policy=lambda platform, call: 4 if platform == "instagram" else 10)
    client = api(tmp_path, brand, critic=critic)
    job = start(client, max_rounds=0)
    body = wait(client, job["id"])
    verdict = {p["platform"]: (p["passed"], p["needs_review"]) for p in body["platforms"]}
    assert verdict == {"linkedin": (True, False), "instagram": (False, True), "youtube": (True, False)}
    out = Path(job["output_dir"])
    posts = PublishQueue(out / "publish_queue.db", out / "banners").list_posts()
    assert posts and {p["platform"] for p in posts} == {"linkedin", "youtube"}
    assert {p["status"] for p in posts} == {"pending_approval"}  # nothing is approved or sent
    assert body["queued_posts"] == len(posts)
    assert not (out / "outbox").exists() or not any((out / "outbox").iterdir())


# ---------- 6. UI: kit, progress ----------------------------------------------------------------
def test_zip_has_three_banners_at_platform_sizes_plus_deck_and_schedule(tmp_path, brand):
    client = api(tmp_path, brand)
    job_id = start(client, max_rounds=0)["id"]
    wait(client, job_id)
    with zipfile.ZipFile(io.BytesIO(client.get(f"/campaigns/{job_id}/kit").content)) as z:
        names = z.namelist()
        banners = [n for n in names if n.startswith("banners/")]
        assert sorted(n for n in names if n not in banners) == ["copy_deck.md", "schedule.csv"]
        sizes = {Path(n).name.split("_", 1)[0]: Image.open(io.BytesIO(z.read(n))).size for n in banners}
    assert sizes == {"linkedin": (1200, 628), "instagram": (1080, 1080), "youtube": (1280, 720)}
    assert sizes == {k: BANNER_SIZES[k] for k in sizes}


def test_api_reports_agent_progress_while_the_run_is_still_going(tmp_path, brand):
    paused, release = threading.Event(), threading.Event()

    def pausing_runner(config, deps, on_update=None):
        def hook(state):
            on_update(state)
            copied = any(e.node == NodeName.COPYWRITER and e.status == "done" for e in state.events)
            if copied and not paused.is_set():
                paused.set()
                release.wait(30)
        return run_studio(config, deps, on_update=hook)

    client = api(tmp_path, brand, runner=pausing_runner)
    job_id = start(client, max_rounds=0)["id"]
    try:
        assert paused.wait(60)
        live = client.get(f"/campaigns/{job_id}").json()
        assert live["status"] == "running" and live["kit_ready"] is False
        done_agents = [e["agent"] for e in live["events"] if e["status"] == "done"]
        assert done_agents[:2] == ["director", "copywriter"]
        assert live["current_agent"] == "director"              # the copywriter reported back
        assert client.get(f"/campaigns/{job_id}/kit").status_code == 409
    finally:
        release.set()
    assert wait(client, job_id)["status"] == "done"


# ---------- 6. UI: the Streamlit page ----------------------------------------------------------
def to_requests(resp) -> requests.Response:
    out = requests.Response()
    out.status_code, out._content = resp.status_code, resp.content
    out.headers.update(resp.headers)
    out.url = str(resp.url)
    return out


def test_ui_shows_slides_script_research_and_schedule_and_caches_banners(tmp_path, brand, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    client = api(tmp_path, brand, research=True)
    calls: list[str] = []

    def get(url, timeout=None):
        path = url.replace("http://localhost:8000", "")
        calls.append(path)
        return to_requests(client.get(path))

    def post(url, json=None, timeout=None):
        return to_requests(client.post(url.replace("http://localhost:8000", ""), json=json))

    monkeypatch.delenv("CAMPAIGNFORGE_API_URL", raising=False)
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    st.cache_data.clear()

    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=60).run()
    assert at.checkbox[0].value is True                          # web research is on by default
    at.text_input[0].set_value("4000")
    at.number_input[0].set_value(14)
    at.button[0].click().run()
    for _ in range(60):
        if any("· done" in s.value for s in at.subheader):
            break
        at.run()
    assert not at.exception
    assert any("· done" in s.value for s in at.subheader)

    texts = [t.value for t in at.text]
    markdown = " ".join(m.value for m in at.markdown)
    captions = [c.value for c in at.caption]
    assert "Carousel slides" in captions and any(t.startswith("1. ") for t in texts)        # slides
    assert "30-second ad script" in captions and any(t.startswith("0-") for t in texts)     # script
    assert "Acme Ops runs webinar ads" in markdown and "Competitors" in markdown            # research
    assert any(s.value == "14-day schedule" for s in at.subheader) and len(at.dataframe) == 1
    assert len(at.metric) >= 3 + 4                               # 3 critic scores + 3 platforms + total

    banner_calls = [c for c in calls if "/banners/" in c]
    assert len(banner_calls) == 3
    at.run()
    at.run()                                                     # two more reruns: nothing re-downloaded
    assert len([c for c in calls if "/banners/" in c]) == 3
    assert len([c for c in calls if c.endswith("/kit")]) == 1


def test_current_agent_is_the_worker_the_director_picked_until_it_reports_back():
    from campaignforge.api.app import Job, current_agent
    from campaignforge.studio.state import CampaignState, NodeEvent, RunConfig

    def job(events, next_node):
        state = CampaignState(config=RunConfig(request="x y z", output_dir=Path("o")),
                              events=[NodeEvent(node=n, status=st, at=NOW) for n, st in events],
                              next_node=next_node)
        return Job(id="j", request="x", output_dir=Path("o"), created_at=NOW, status="running", state=state)

    D = NodeName
    assert current_agent(job([], None)) == "director"
    assert current_agent(job([(D.DIRECTOR, "done")], D.COPYWRITER)) == "copywriter"
    assert current_agent(job([(D.DIRECTOR, "done"), (D.COPYWRITER, "done")], D.COPYWRITER)) == "director"
    assert current_agent(job([(D.COPYWRITER, "done"), (D.DESIGNER, "failed")], D.DESIGNER)) == "director"
    assert current_agent(job([(D.COPYWRITER, "done")], D.DESIGNER)) == "designer"
