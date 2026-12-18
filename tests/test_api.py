"""Pillar 7: the FastAPI service (campaignforge/api/app.py).

The real run_studio graph runs with fake LLMs (FakeGemini writer, scripted FakeCritic), a fake
embedder and the sample brand PDFs, exactly like tests/test_studio_graph.py. No network, no keys.
"""
from __future__ import annotations

import io
import threading
import time
import zipfile
from datetime import timezone

import pytest
from fastapi.testclient import TestClient

from campaignforge.api.app import create_app, default_deps_factory, request_with_platforms, schedule_rows
from campaignforge.llm.client import LLMClient
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.rag.sample_docs import write_samples
from campaignforge.rag.store import HybridIndex
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.graph import StudioDeps

try:
    from tests.rag_fakes import FakeEmbedder, FakeGemini
    from tests.test_studio_graph import FakeCritic
except ImportError:  # pragma: no cover
    from rag_fakes import FakeEmbedder, FakeGemini
    from test_studio_graph import FakeCritic

REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"


@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    root = tmp_path_factory.mktemp("api_brand")
    docs, index = root / "docs", root / "index.npz"
    write_samples(docs)
    HybridIndex.build(load_folder(docs), FakeEmbedder()).save(index)
    return docs, index


def fake_deps(docs, index, critic=None):
    def build(config):
        return StudioDeps(
            client=ToolLLMClient(FakeGemini(), sleep=lambda s: None),
            grounder=BrandGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode=config.copy_mode),
            critic_llm=LLMClient(critic or FakeCritic(), max_retries=0, sleep=lambda s: None),
            searcher=lambda q, n, t: [], tz=timezone.utc)  # real clock: the queue refuses dates > 365 days
    return build


def make_client(tmp_path, brand, **kw):
    docs, index = brand
    kw.setdefault("build_deps", fake_deps(docs, index))
    app = create_app(outputs_root=tmp_path / "api", rag_index=index, docs_dir=docs,
                     memory_path=tmp_path / "mem.db", **kw)
    return TestClient(app)


def wait(client, job_id, until=("done", "partial", "failed"), timeout=120.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/campaigns/{job_id}").json()
        if body["status"] in until:
            return body
        time.sleep(0.05)
    raise AssertionError(f"campaign {job_id} still {body['status']} after {timeout}s")


# ---------- happy path ---------------------------------------------------------------------
def test_create_poll_to_done_and_download_the_kit(tmp_path, brand):
    client = make_client(tmp_path, brand)
    r = client.post("/campaigns", json={"request": REQUEST, "budget": "4000", "days": 14, "max_rounds": 1})
    assert r.status_code == 202, r.text
    job_id = r.json()["id"]
    body = wait(client, job_id)

    assert body["status"] == "done", body["errors"]
    assert body["error"] is None and body["errors"] == [] and body["incomplete"] == []
    assert body["current_agent"] is None and body["kit_ready"] is True
    agents = {e["agent"] for e in body["events"] if e["status"] == "done"}
    assert {"director", "copywriter", "designer", "strategist_qa", "assemble"} <= agents
    assert [p["platform"] for p in body["platforms"]] == ["linkedin", "instagram", "youtube"]
    for p in body["platforms"]:
        assert p["banner"] and p["post_text"] and p["score"] >= 8 and p["passed"] is True
        assert p["citations"] and all("[Product Fact Sheet, Page" in s
                                      for c in p["citations"] for s in c["sources"])

    by_name = {p["platform"]: p for p in body["platforms"]}
    assert by_name["instagram"]["slides"][0]["number"] == 1 and len(by_name["instagram"]["slides"]) >= 3
    assert by_name["youtube"]["script"][0]["start_s"] == 0 and by_name["youtube"]["script"][-1]["end_s"] == 30
    assert by_name["linkedin"]["slides"] == [] and by_name["linkedin"]["script"] == []
    assert {r["day"] for r in body["schedule"]} == set(range(1, 15)) and len(body["schedule"]) == 14 * 3
    assert round(sum(r["spend_usd"] for r in body["schedule"]), 2) == 4000.00
    assert body["queued_posts"] > 0

    kit = client.get(f"/campaigns/{job_id}/kit")
    assert kit.status_code == 200 and kit.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(io.BytesIO(kit.content)).namelist()
    assert "copy_deck.md" in names and "schedule.csv" in names
    assert len([n for n in names if n.startswith("banners/")]) == 3

    png = client.get(f"/campaigns/{job_id}/banners/{body['platforms'][0]['banner']}")
    assert png.status_code == 200 and png.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_each_run_has_its_own_output_dir(tmp_path, brand):
    client = make_client(tmp_path, brand)
    first = client.post("/campaigns", json={"request": REQUEST, "max_rounds": 0}).json()
    wait(client, first["id"])
    second = client.post("/campaigns", json={"request": REQUEST, "max_rounds": 0}).json()
    wait(client, second["id"])
    assert first["output_dir"] != second["output_dir"]
    assert client.get("/health").json() == {"ok": True, "busy": False, "rag_index": True}


# ---------- preflight: the CLI's errors, as 422 with the message -------------------------------
@pytest.mark.parametrize("budget, message", [
    ("abc", "--budget must be a number of US dollars"),
    (-5, "--budget must be more than 0"),
    (0, "--budget must be more than 0"),
    ("12.345", "more than 2 decimal places"),
    ("1e9", "at most 10,000,000"),
    ("inf", "finite"),
])
def test_bad_budget_is_422_with_the_cli_message(tmp_path, brand, budget, message):
    client = make_client(tmp_path, brand)
    r = client.post("/campaigns", json={"request": REQUEST, "budget": budget})
    assert r.status_code == 422 and message in r.json()["detail"]
    assert client.app.state.jobs == {}  # nothing started


@pytest.mark.parametrize("payload, message", [
    ({"request": REQUEST, "days": 0}, "--days must be between 1 and 90"),
    ({"request": REQUEST, "days": 91}, "--days must be between 1 and 90"),
    ({"request": "campaign"}, "word"),
    ({"request": REQUEST, "platforms": ["TikTok"]}, "'TikTok' is not supported"),
    ({"request": REQUEST, "max_rounds": 5}, "max_rounds"),
    ({"request": REQUEST, "colour": "red"}, "colour"),
    ({}, "request"),
])
def test_bad_input_is_422_with_one_line(tmp_path, brand, payload, message):
    r = make_client(tmp_path, brand).post("/campaigns", json=payload)
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)
    assert message in r.json()["detail"]


def test_missing_rag_index_is_422_before_any_llm_call(tmp_path, brand):
    docs, _ = brand
    calls = []
    app = create_app(outputs_root=tmp_path / "api", rag_index=tmp_path / "missing.npz", docs_dir=docs,
                     build_deps=lambda config: calls.append(config))
    r = TestClient(app).post("/campaigns", json={"request": REQUEST})
    assert r.status_code == 422 and "RAG index" in r.json()["detail"] and "ingest" in r.json()["detail"]
    assert calls == []


# ---------- 404 / 409 / failures ---------------------------------------------------------------
def test_unknown_id_is_404(tmp_path, brand):
    client = make_client(tmp_path, brand)
    for path in ("/campaigns/nope", "/campaigns/nope/kit", "/campaigns/nope/banners/x.png"):
        r = client.get(path)
        assert r.status_code == 404 and "nope" in r.json()["detail"]


def test_banner_names_are_matched_never_joined_into_a_path(tmp_path, brand):
    client = make_client(tmp_path, brand)
    job_id = client.post("/campaigns", json={"request": REQUEST, "max_rounds": 0}).json()["id"]
    wait(client, job_id)
    for name in ("state.json", "..%2Fstate.json", "kit.zip"):
        assert client.get(f"/campaigns/{job_id}/banners/{name}").status_code == 404


def test_second_run_while_busy_is_409_and_kit_not_ready_is_409(tmp_path, brand):
    release, started = threading.Event(), threading.Event()

    def slow_runner(config, deps, on_update=None):
        started.set()
        release.wait(30)
        raise RuntimeError("stopped by the test")

    client = make_client(tmp_path, brand, build_deps=lambda config: None, runner=slow_runner)
    job_id = client.post("/campaigns", json={"request": REQUEST}).json()["id"]
    assert started.wait(10)
    running = client.get(f"/campaigns/{job_id}").json()
    assert running["status"] == "running" and running["current_agent"] == "director"
    assert client.post("/campaigns", json={"request": REQUEST}).status_code == 409
    assert client.get(f"/campaigns/{job_id}/kit").status_code == 409
    release.set()
    failed = wait(client, job_id)
    assert failed["status"] == "failed" and "stopped by the test" in failed["error"]
    # the lock is released after a failure: a new run is accepted
    assert client.post("/campaigns", json={"request": REQUEST}).status_code == 202


def test_dependency_error_fails_the_run_with_its_message(tmp_path, brand):
    def no_key(config):
        raise ValueError("GEMINI_API_KEY is not set")

    client = make_client(tmp_path, brand, build_deps=no_key)
    job_id = client.post("/campaigns", json={"request": REQUEST}).json()["id"]
    body = wait(client, job_id)
    assert body["status"] == "failed" and "GEMINI_API_KEY" in body["error"] and body["kit_ready"] is False


def test_critic_failures_are_reported_as_needs_review(tmp_path, brand):
    docs, index = brand
    client = make_client(tmp_path, brand,
                         build_deps=fake_deps(docs, index, FakeCritic(policy=lambda p, call: 4)))
    job_id = client.post("/campaigns", json={"request": REQUEST, "max_rounds": 0}).json()["id"]
    body = wait(client, job_id)
    assert body["status"] == "done" and body["kit_ready"]
    assert all(p["needs_review"] and p["passed"] is False and p["fixes"] for p in body["platforms"])
    assert any("needs human review" in w for w in body["warnings"])


# ---------- image provider and schedule ---------------------------------------------------------
def test_unknown_image_provider_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("CAMPAIGNFORGE_IMAGES", "dalle")
    with pytest.raises(ValueError, match="placeholder or flux"):
        default_deps_factory(tmp_path / "i.npz", tmp_path, tmp_path / "m.db")(None)


def test_unreadable_schedule_is_an_empty_list(tmp_path):
    bad = tmp_path / "schedule.csv"
    bad.write_text("day,platform\n1,linkedin\n", encoding="utf-8")
    assert schedule_rows(None) == schedule_rows(tmp_path / "none.csv") == schedule_rows(bad) == []


# ---------- platforms -------------------------------------------------------------------------
def test_platform_choice_is_added_to_the_request():
    assert request_with_platforms("Launch Zentrova Flow for teams", None) == "Launch Zentrova Flow for teams"
    assert request_with_platforms("Launch X now.", [Platform.LINKEDIN, Platform.YOUTUBE]) == \
        "Launch X now. Platforms: LinkedIn and YouTube only."
