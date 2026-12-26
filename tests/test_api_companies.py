"""Company workspaces over HTTP: every endpoint, the upload checks, ingest, the one job slot, restarts,
and two companies that never see each other. The app builds its own dependencies here (the real
default factory); only the LLM and the embeddings are fakes."""
from __future__ import annotations

import asyncio
import io
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from campaignforge.api.app import create_app
from campaignforge.api.guard import DISCARD, FORM_BYTES
from campaignforge.company import workspace
from campaignforge.company.uploads import MAX_LOGO_BYTES, MAX_PDF_BYTES, MAX_WORDS_BYTES, remove_document
from campaignforge.config import Settings
from campaignforge.memory import cli as memory_cli
from campaignforge.memory.long_term import BrandMemory
from campaignforge.rag.errors import EmbeddingError
from campaignforge.rag.sample_corpus import write_corpus
from campaignforge.rag.store import HybridIndex
from campaignforge.store import AppStore
from campaignforge.studio import cli as studio_cli
from campaignforge.studio.graph import run_studio
from campaignforge.tools.publisher import PublishQueue
from tests.company_fakes import (ALDER, BRANDS, ZENTROVA_MARKS, RecordingModel, pdf, read_json, use_model,
                                 zentrova_defaults)
from tests.rag_fakes import FakeEmbedder
from tests.test_company_isolation import everything_in, snapshot
from tests.test_store_v2 import together
from tests.test_studio_revise import CHANGE, NEW_HEADLINE

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REQUEST = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
PDF = "application/pdf"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return write_corpus(tmp_path_factory.mktemp("corpus"))


def fake_llm(patch, model) -> None:
    """What default_deps_factory imports when a run starts: no key, no .env, no network."""
    import google.genai

    settings = Settings(_env_file=None, gemini_api_key="key")
    patch.setattr("campaignforge.config.get_settings", lambda: settings)
    patch.setattr("campaignforge.llm.factory.build_tool_provider", lambda *a: model)
    patch.setattr("campaignforge.llm.factory.build_embedder", lambda *a: FakeEmbedder())
    patch.setattr(google.genai, "Client", lambda *a, **k: pytest.fail("a real Gemini client was made"))
    for name in ("CAMPAIGNFORGE_IMAGES", "CAMPAIGNFORGE_LOGO", "CAMPAIGNFORGE_API_OUTPUTS", "CAMPAIGNFORGE_RAG_INDEX",
                 "CAMPAIGNFORGE_DOCS", "CAMPAIGNFORGE_MEMORY"):
        patch.delenv(name, raising=False)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_llm(monkeypatch, RecordingModel())
    return tmp_path


def make_client(**options) -> TestClient:
    return TestClient(create_app(**{"build_embedder": FakeEmbedder, **options}))


@pytest.fixture
def client(home):
    return make_client()


@pytest.fixture
def cedar(client):
    assert client.post("/companies", json={"name": "Cedar Loft"}).status_code == 201
    return "/companies/cedar-loft"


def send(client, url, name, data, content_type=PDF, **form):
    return client.post(url, files={"file": (name, data, content_type)}, data=form)


def add(client, url, name, data, kind="facts"):
    r = send(client, f"{url}/documents", name, data, type=kind)
    assert r.status_code == 201, r.text
    return r.json()["document"]


def until(check, timeout=120.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (found := check()) is not None:
            return found
        time.sleep(0.03)
    raise AssertionError("still waiting")


def ingest(client, url) -> dict:
    r = client.post(f"{url}/ingest")
    assert r.status_code == 202, r.text

    def ended():
        index = client.get(url).json()["index"]
        return index if index["job"]["status"] != "running" else None
    return until(ended)


def run(client, **body) -> dict:
    r = client.post("/campaigns", json={"request": DEFAULT_REQUEST, **body})
    assert r.status_code == 202, r.text

    def ended():
        view = client.get(f"/campaigns/{r.json()['id']}").json()
        return view if view["status"] != "running" else None
    return until(ended)


# ---------- companies --------------------------------------------------------------------------
def test_create_list_and_show(client):
    assert client.get("/companies").json() == {"companies": []}
    made = client.post("/companies", json={"name": "  Cedar   Loft "})
    assert made.status_code == 201 and made.json()["id"] == "cedar-loft" and made.json()["name"] == "Cedar Loft"
    assert made.json()["index"]["state"] == "no_documents" and made.json()["index"]["job"] is None
    assert client.get("/companies/cedar-loft").json() == made.json()
    [row] = client.get("/companies").json()["companies"]
    assert (row["id"], row["documents"], row["campaigns"], row["index"]) == ("cedar-loft", 0, 0, "no_documents")


@pytest.mark.parametrize("body, status", [({"name": "CEDAR loft"}, 409), ({"name": " "}, 422), ({"name": "x" * 101}, 422),
                                          ({}, 422), ({"name": "New", "id": "../x"}, 422)])
def test_a_refused_company_leaves_nothing(client, cedar, body, status):
    r = client.post("/companies", json=body)
    assert r.status_code == status and isinstance(r.json()["detail"], str)
    assert [c["id"] for c in client.get("/companies").json()["companies"]] == ["cedar-loft"]


@pytest.mark.parametrize("bad", ["nobody", "..", "%2e%2e", "..%5ccedar-loft", "..%2Fcedar-loft", "CEDAR-LOFT", "con"])
def test_an_unknown_company_is_404_everywhere(client, cedar, bad):
    before = everything_in(Path("outputs"))
    for method, path in (("GET", ""), ("POST", "/ingest"), ("GET", "/logo"), ("GET", "/documents/1"), ("DELETE", "/documents/1")):
        assert client.request(method, f"/companies/{bad}{path}").status_code in (404, 405), (method, path)
    for path in ("documents", "logo", "allowed-words"):
        assert send(client, f"/companies/{bad}/{path}", "a.pdf", b"%PDF-", type="facts").status_code in (404, 405), path
    r = client.post("/campaigns", json={"request": DEFAULT_REQUEST, "company": bad})
    assert r.status_code == 404 and "cedar" not in r.json()["detail"].casefold().replace(bad.casefold(), "")
    assert client.get("/campaigns", params={"company": bad}).status_code == 404
    assert everything_in(Path("outputs")) == before


# ---------- documents ---------------------------------------------------------------------------
def test_a_document_is_stored_shown_and_removed(client, cedar, corpus):
    data = corpus["product_faq.pdf"].read_bytes()
    made = send(client, f"{cedar}/documents", "product_faq.pdf", data, "text/plain", type="brand")    # the type sent is not read
    assert made.status_code == 201
    d = made.json()["document"]
    assert (d["file_name"], d["cited_as"], d["type"], d["pages"], d["status"]) == (
        "product_faq.pdf", "Product Faq", "brand", 3, "not_indexed")
    assert client.get(cedar).json()["documents"] == [d] and made.json()["index"]["state"] == "not_indexed"
    got = client.get(f"{cedar}/documents/{d['id']}")
    assert got.content == data and got.headers["content-type"] == PDF
    assert got.headers["x-content-type-options"] == "nosniff" and 'filename="product_faq.pdf"' in got.headers["content-disposition"]
    assert client.delete(f"{cedar}/documents/{d['id']}").json()["index"]["state"] == "no_documents"
    assert client.get(f"{cedar}/documents/{d['id']}").status_code == 404
    assert client.delete(f"{cedar}/documents/{d['id']}").status_code == 404
    assert list(Path("outputs/companies/cedar-loft/docs").iterdir()) == []


@pytest.mark.parametrize("name, data, kind, message", [
    ("page.pdf", b"<html>%PDF-1.7</html>", "facts", "not a PDF"),           # %PDF- later on does not count
    ("page.pdf", b" %PDF-1.7", "facts", "not a PDF"),
    ("word.pdf", b"PK\x03\x04 a docx", "facts", "not a PDF"),
    ("empty.pdf", b"", "facts", "is empty"),
    ("huge.pdf", b"%PDF-" + b"0" * MAX_PDF_BYTES, "facts", "over the 20 MB limit"),
    ("faq.txt", "product_faq.pdf", "facts", "only PDFs"),
    ("a.pdf", "corrupt_upload.pdf", "facts", "could not read PDF"),
    ("a.pdf", "locked_pricing.pdf", "facts", "password-protected"),
    ("a.pdf", "scanned_brochure.pdf", "facts", "Scanned PDFs are not supported"),
    ("[](),.pdf", "product_faq.pdf", "facts", "no usable letters"),
    ("a.pdf", "product_faq.pdf", "secret", "unknown document type"),
])
def test_a_refused_document_leaves_nothing(client, cedar, corpus, name, data, kind, message):
    data = corpus[data].read_bytes() if isinstance(data, str) else data
    r = send(client, f"{cedar}/documents", name, data, type=kind)
    assert r.status_code == 422 and message in r.json()["detail"]
    assert client.get(cedar).json()["documents"] == [] and list(Path("outputs/companies/cedar-loft/docs").iterdir()) == []


def test_a_form_without_a_file_or_type_is_one_line(client, cedar):
    for r in (client.post(f"{cedar}/documents", data={"type": "facts"}), send(client, f"{cedar}/documents", "a.pdf", b"%PDF-")):
        assert r.status_code == 422 and isinstance(r.json()["detail"], str)


@pytest.mark.parametrize("sent, stored", [("../../evil.pdf", "evil.pdf"), ("..\\..\\evil.pdf", "evil.pdf"),
                                          ("C:\\docs\\a[1], Page 9.PDF", "a_1_ Page 9.pdf"), ("CON.pdf", "doc_CON.pdf"),
                                          ("/etc/passwd.pdf", "passwd.pdf")])
def test_a_file_name_is_cleaned_and_never_a_path(client, cedar, corpus, home, sent, stored):
    before = {p for p in home.rglob("*") if p.is_file()}
    assert add(client, cedar, sent, corpus["product_faq.pdf"].read_bytes())["file_name"] == stored
    new = {p for p in home.rglob("*") if p.is_file()} - before
    assert new == {home / "outputs/companies/cedar-loft/docs" / stored}


def test_duplicates_are_409(client, cedar, corpus):
    faq, prices = corpus["product_faq.pdf"].read_bytes(), corpus["pricing_sheet.pdf"].read_bytes()
    add(client, cedar, "product_faq.pdf", faq)
    for name, data, message in (("product_faq.pdf", prices, "would be cited as"),       # the same name
                                ("x/Product-FAQ.pdf", prices, "would be cited as"),     # the same name in a citation
                                ("other.pdf", faq, "already here as product_faq.pdf")):  # the same file
        r = send(client, f"{cedar}/documents", name, data, type="facts")
        assert r.status_code == 409 and message in r.json()["detail"]
    assert len(client.get(cedar).json()["documents"]) == 1
    assert client.post("/companies", json={"name": "Other"}).status_code == 201
    add(client, "/companies/other", "product_faq.pdf", faq)                             # another company may have it


def test_a_documents_file_is_found_through_app_db_only(client, cedar, corpus):
    d = add(client, cedar, "product_faq.pdf", corpus["product_faq.pdf"].read_bytes())
    Path("outputs/companies/cedar-loft/docs/unrecorded.pdf").write_bytes(b"%PDF-secret")
    for which in ("unrecorded.pdf", "product_faq.pdf", "..%2F..%2Fapp.db", "0", "-1", str(d["id"] + 1), "9" * 30):
        assert client.get(f"{cedar}/documents/{which}").status_code in (404, 422), which
    (Path("outputs/companies/cedar-loft/docs") / d["file_name"]).unlink()
    r = client.get(f"{cedar}/documents/{d['id']}")
    assert r.status_code == 404 and "missing" in r.json()["detail"]
    assert client.get(cedar).json()["documents"][0]["status"] == "missing"


# ---------- logo and allowed words ----------------------------------------------------------------
def png(colour=(255, 0, 0), kind="PNG") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (300, 300), colour).save(out, format=kind)
    return out.getvalue()


def test_the_logo_goes_by_its_first_bytes(client, cedar):
    assert client.get(f"{cedar}/logo").status_code == 404
    assert send(client, f"{cedar}/logo", "a.png", png(), "image/png").json() == {"logo": True}
    assert client.get(f"{cedar}/logo").content == png() and client.get(cedar).json()["logo"] is True
    for data, message in ((b"%PDF-1.4", "not a PNG or JPEG"), (png(kind="GIF"), "not a PNG or JPEG"), (png()[:60], "damaged"),
                          (b"", "is empty"), (png() + b"0" * MAX_LOGO_BYTES, "over the 5 MB limit")):
        r = send(client, f"{cedar}/logo", "logo.png", data, "image/png")
        assert r.status_code == 422 and message in r.json()["detail"]
    assert client.get(f"{cedar}/logo").content == png()                     # a refused file changes nothing
    assert send(client, f"{cedar}/logo", "../../x.png", png(kind="JPEG"), "image/png").status_code == 200
    got = client.get(f"{cedar}/logo")
    assert got.headers["content-type"] == "image/jpeg"
    assert [p.name for p in Path("outputs/companies/cedar-loft").glob("logo*")] == ["logo.jpg"]


def test_allowed_words_replace_the_list(client, cedar):
    facts = pdf(Path("handbook.pdf"), [ALDER.facts[0]]).read_bytes()
    add(client, cedar, "handbook.pdf", facts)
    url = f"{cedar}/allowed-words"
    assert send(client, url, "w.txt", b"molars\noffice free", "text/plain").json() == {
        "allowed_words": ["free", "molars", "office"], "no_effect": ["free"]}
    assert send(client, url, "w.txt", b"\xef\xbb\xbfclinic", "text/plain").status_code == 200
    assert client.get(cedar).json()["allowed_words"] == ["clinic"]
    for data, message in ((b"alder", "product or plan names"), (b"50%", "plain words"), (b"\xff\xfe", "UTF-8"), (b" ", "no words"),
                          (b"a " * MAX_WORDS_BYTES, "over the 64 KB limit")):
        r = send(client, url, "w.txt", data, "text/plain")
        assert r.status_code == 422 and message in r.json()["detail"]
    assert client.get(cedar).json()["allowed_words"] == ["clinic"]


# ---------- the guard: size while arriving, and other websites ---------------------------------------
def raw_post(app, path: str, headers: dict[str, str], size: float = float("inf")) -> tuple[int, int]:
    """POST a body of `size` bytes, or one that never ends, as a server hands it to the app: (status, bytes taken)."""
    taken, sent, chunk = 0, [], b"0" * 65536
    head = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n\r\n%PDF-'

    async def receive():
        nonlocal taken
        body = chunk if taken else head
        taken += len(body)
        assert taken < 6 * MAX_PDF_BYTES, "the body was never cut off"
        return {"type": "http.request", "body": body, "more_body": taken < size}

    async def send_(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http", "path": path,
             "raw_path": path.encode(), "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1),
             "server": ("127.0.0.1", 8000), "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}
    asyncio.run(app(scope, receive, send_))
    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]
    assert b"limit" in sent[1]["body"]
    return sent[0]["status"], taken


@pytest.mark.parametrize("path, limit", [("documents", MAX_PDF_BYTES), ("logo", MAX_LOGO_BYTES), ("allowed-words", MAX_WORDS_BYTES)])
def test_an_oversized_upload_is_told_so_and_an_endless_one_is_cut_off(client, cedar, path, limit, monkeypatch):
    headers = {"host": "x", "content-type": "multipart/form-data; boundary=x"}
    kept, real = [], tempfile.SpooledTemporaryFile.write
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "write", lambda f, data: (kept.append(len(data)), real(f, data))[1])
    status, taken = raw_post(client.app, f"{cedar}/{path}", headers)
    assert status == 422 and DISCARD * limit < taken <= DISCARD * limit + 2 * FORM_BYTES
    assert 0 < sum(kept) <= limit + 2 * FORM_BYTES                          # the rest was never written anywhere
    size = limit + 4 * FORM_BYTES                                          # a little too big: read to its end, then told
    for more in ({}, {"content-length": str(size)}):
        status, taken = raw_post(client.app, f"{cedar}/{path}", {**headers, **more}, size)
        assert status == 422 and size <= taken < size + FORM_BYTES
    status, taken = raw_post(client.app, f"{cedar}/{path}", {**headers, "content-length": str(10**12)})
    assert status == 422 and taken == 0                                    # refused before a byte is read


def test_changes_from_another_website_are_refused(client, cedar, corpus):
    d = add(client, cedar, "product_faq.pdf", corpus["product_faq.pdf"].read_bytes())
    for origin in ("https://evil.example", "http://testserver.evil.example", "http://testserver:81", "null"):
        theirs = {"Origin": origin}
        assert client.post(f"{cedar}/ingest", headers=theirs).status_code == 403
        assert client.post("/companies", json={"name": "X"}, headers=theirs).status_code == 403
        assert client.delete(f"{cedar}/documents/{d['id']}", headers=theirs).status_code == 403
        assert client.post(f"{cedar}/logo", files={"file": ("a.png", png())}, headers=theirs).status_code == 403
    assert client.get(cedar).json()["logo"] is False and client.get(cedar).json()["index"]["job"] is None
    assert client.post("/companies", json={"name": "Y"}, headers={"Origin": "http://testserver"}).status_code == 201


def test_a_campaign_cannot_be_started_from_another_website(client):
    """It spends API money. GET stays open, and a program that sends no Origin still works."""
    zentrova_defaults()
    body = {"request": DEFAULT_REQUEST, "research": False}
    for origin in ("https://evil.example", "http://testserver:81", "null"):
        r = client.post("/campaigns", json=body, headers={"Origin": origin})
        assert r.status_code == 403 and r.json()["detail"] == "this request cannot be sent from another website"
        assert client.get("/campaigns", headers={"Origin": origin}).json() == {"campaigns": [], "total": 0}
    assert client.get("/health").json()["busy"] is False
    for headers in ({}, {"Origin": "http://testserver"}):
        r = client.post("/campaigns", json=body, headers=headers)
        assert r.status_code == 202, r.text
        until(lambda: client.get("/health").json()["busy"] is False or None)
    assert client.get("/campaigns").json()["total"] == 2


# ---------- ingest ------------------------------------------------------------------------------
def test_ingest_without_documents_is_422(home):
    calls = []
    client = make_client(build_embedder=lambda: calls.append(1))
    client.post("/companies", json={"name": "Cedar Loft"})
    r = client.post("/companies/cedar-loft/ingest")
    assert r.status_code == 422 and r.json()["detail"] == "Cedar Loft has no documents. Add a PDF first."
    assert calls == [] and client.get("/health").json()["busy"] is False
    assert client.get("/companies/cedar-loft").json()["index"]["job"] is None


def test_ingest_builds_the_index_and_shows_its_progress(client, cedar, corpus, monkeypatch):
    steps, real = [], AppStore.set_ingest_progress
    monkeypatch.setattr(AppStore, "set_ingest_progress", lambda self, c, d, t: (steps.append((d, t)), real(self, c, d, t))[1])
    monkeypatch.setattr(workspace, "EMBED_BATCH", 1)
    add(client, cedar, "style.pdf", corpus["brand_style_guide.pdf"].read_bytes(), "brand")
    index = ingest(client, cedar)
    total = steps[0][1]
    assert index["state"] == "ready" and index["message"] == "" and index["job"]["status"] == "done"
    assert steps == [(n, total) for n in range(total + 1)] and total > 1
    assert (index["job"]["chunks_done"], index["job"]["chunks_total"]) == (total, total)
    assert any("no product claims" in n for n in index["job"]["notes"])      # the only document is of type brand
    whole = HybridIndex.build(HybridIndex.load(Path("outputs/companies/cedar-loft/rag/index.npz")).chunks, FakeEmbedder())
    built = HybridIndex.load(Path("outputs/companies/cedar-loft/rag/index.npz"))
    assert (whole._vectors == built._vectors).all()                          # small steps give the same vectors
    assert client.get(cedar).json()["documents"][0]["status"] == "indexed"


class Broken(FakeEmbedder):
    def embed_documents(self, texts):
        raise EmbeddingError("Embedding request failed: 503")


def test_a_failed_ingest_leaves_the_old_index_usable(home, corpus):
    embedder = [FakeEmbedder]
    client = make_client(build_embedder=lambda: embedder[0]())
    client.post("/companies", json={"name": "Cedar Loft"})
    url, index_file = "/companies/cedar-loft", Path("outputs/companies/cedar-loft/rag/index.npz")
    add(client, url, "facts.pdf", corpus["product_fact_sheet.pdf"].read_bytes())
    assert ingest(client, url)["state"] == "ready"
    old = index_file.read_bytes()
    second = add(client, url, "prices.pdf", corpus["pricing_sheet.pdf"].read_bytes())
    embedder[0] = Broken
    index = ingest(client, url)
    assert index["job"]["status"] == "failed" and "503" in index["job"]["error"] and index["state"] == "out_of_date"
    assert index_file.read_bytes() == old and [p.name for p in index_file.parent.iterdir()] == ["index.npz"]
    r = client.post("/campaigns", json={"request": DEFAULT_REQUEST, "company": "cedar-loft"})
    assert r.status_code == 422 and "out of date (added: prices.pdf)" in r.json()["detail"]
    client.delete(f"{url}/documents/{second['id']}")
    assert client.get(url).json()["index"]["state"] == "ready"               # the old index fits again, no ingest needed
    assert run(client, company="cedar-loft", max_rounds=0)["status"] == "done"


@pytest.fixture
def ws(home, corpus):
    ws = workspace.create_company(AppStore(), "Cedar Loft")
    workspace.add_document(ws.store, ws.paths, corpus["product_fact_sheet.pdf"], "facts")
    workspace.ingest(ws, FakeEmbedder)
    return ws


def test_a_locked_index_file_is_left_as_it_was(ws, corpus, monkeypatch):
    old, real = ws.paths.index.read_bytes(), workspace.os.replace

    def replace(source, target):
        if Path(target) == ws.paths.index:
            raise PermissionError(13, "in use")
        real(source, target)
    monkeypatch.setattr(workspace.os, "replace", replace)
    with pytest.raises(workspace.CompanyError, match="the old index is unchanged"):
        workspace.ingest(ws, FakeEmbedder)
    assert ws.paths.index.read_bytes() == old and [p.name for p in ws.paths.index.parent.iterdir()] == ["index.npz"]
    assert workspace.index_state(ws).state == "ready"


def test_a_stop_right_after_the_swap_never_passes_as_the_older_documents(ws, corpus, monkeypatch):
    """Otherwise, once the new document is removed again, an index that still holds it would look current."""
    added = workspace.add_document(ws.store, ws.paths, corpus["pricing_sheet.pdf"], "facts").document
    real = AppStore.set_index_sources

    def stop(self, company_id, sources):
        if sources:
            raise KeyboardInterrupt
        real(self, company_id, sources)
    with monkeypatch.context() as patch:
        patch.setattr(AppStore, "set_index_sources", stop)
        with pytest.raises(KeyboardInterrupt):
            workspace.ingest(ws, FakeEmbedder)
    remove_document(ws.store, ws.paths, str(added.id))
    assert workspace.index_state(ws).state == "not_indexed"


def test_reading_an_index_never_keeps_the_file_open(ws):
    """Windows cannot replace a file that is open."""
    good = ws.paths.index.read_bytes()
    keep = HybridIndex.load(ws.paths.index)
    fresh = ws.paths.index.with_name("fresh")
    for content in (good[: len(good) // 2], b"not an index", good):
        fresh.write_bytes(content)
        fresh.replace(ws.paths.index)                       # fails on Windows if a read left it open
        try:
            HybridIndex.load(ws.paths.index)
        except workspace.RagError:
            pass
    assert keep.chunks and HybridIndex.load(ws.paths.index).chunks == keep.chunks


# ---------- one job at a time ---------------------------------------------------------------------
class Held:
    """A runner that waits until it is released, then fails."""

    def __init__(self):
        self.started, self.release = threading.Event(), threading.Event()

    def __call__(self, config, deps, on_update=None):
        self.started.set()
        self.release.wait(60)
        raise RuntimeError("stopped by the test")


def ready_company(client, corpus, name="Cedar Loft") -> str:
    url = "/companies/" + client.post("/companies", json={"name": name}).json()["id"]
    add(client, url, "facts.pdf", corpus["product_fact_sheet.pdf"].read_bytes())
    assert ingest(client, url)["state"] == "ready"
    return url


def test_a_companys_files_do_not_change_while_its_job_runs(home, corpus):
    held = Held()
    client = make_client(runner=held)
    url, other = ready_company(client, corpus), ready_company(client, corpus, "Other")
    job = client.post("/campaigns", json={"request": DEFAULT_REQUEST, "company": "cedar-loft"}).json()
    assert held.started.wait(30) and job["status"] == "running" and client.get("/health").json()["busy"] is True
    before = client.get(url).json()
    doc = before["documents"][0]["id"]
    more = corpus["pricing_sheet.pdf"].read_bytes()
    busy = "a campaign is already running; try again when it finishes"
    for r in (send(client, f"{url}/documents", "b.pdf", more, type="facts"), client.delete(f"{url}/documents/{doc}"),
              send(client, f"{url}/logo", "a.png", png()), send(client, f"{url}/allowed-words", "w.txt", b"office"),
              client.post(f"{url}/ingest"), client.post(f"{other}/ingest"), client.post("/campaigns", json={
                  "request": DEFAULT_REQUEST, "company": "other"})):
        assert (r.status_code, r.json()["detail"]) == (409, busy)
    assert client.get(url).json() == before
    add(client, other, "b.pdf", more)                                       # another company's files are free
    held.release.set()
    view = until(lambda: v if (v := client.get(f"/campaigns/{job['id']}").json())["status"] != "running" else None)
    assert view["status"] == "failed" and "stopped by the test" in view["error"]
    add(client, url, "b.pdf", more)                                         # and so are these, at once


@pytest.mark.parametrize("company", [None, "cedar-loft"])
def test_simultaneous_requests_start_one_job(home, corpus, company):
    """Default campaigns, or campaigns and ingests of one company. Whichever job wins holds the slot."""
    zentrova_defaults()
    held = Held()
    embedder = [FakeEmbedder]
    app = create_app(build_embedder=lambda: embedder[0](), runner=held)
    ready_company(TestClient(app), corpus)
    embedder[0] = lambda: held(None, None)

    def post(i: int) -> int:
        mine = TestClient(app)
        if company and i % 2:
            return mine.post(f"/companies/{company}/ingest").status_code
        return mine.post("/campaigns", json={"request": DEFAULT_REQUEST, "company": company}).status_code
    try:
        assert sorted(together(8, post)) == [202] + [409] * 7
        assert len(AppStore().campaigns(company)) == (AppStore().slot().kind == "campaign")
    finally:
        held.release.set()
        until(lambda: True if AppStore().slot() is None else None)


# ---------- after a restart -------------------------------------------------------------------------
def test_a_finished_campaign_is_the_same_after_a_restart(home, corpus):
    zentrova_defaults()
    client = make_client()
    ready_company(client, corpus)
    views = [run(client, max_rounds=0), run(client, max_rounds=0, company="cedar-loft")]
    assert [v["status"] for v in views] == ["done", "done"] and [v["company"] for v in views] == [None, "cedar-loft"]
    kits = [client.get(f"/campaigns/{v['id']}/kit").content for v in views]
    with make_client() as again:
        for view, kit in zip(views, kits):
            url = f"/campaigns/{view['id']}"
            assert again.get(url).json() == view and view["kit_ready"] and len(view["platforms"]) == 3
            assert again.get(f"{url}/kit").content == kit
            assert again.get(f"{url}/banners/{view['platforms'][0]['banner']}").content[:4] == b"\x89PNG"
            assert again.get(f"{url}/banners/state.json").status_code == 404
        for company, view in zip((None, "cedar-loft"), views):
            listed = again.get("/campaigns", params={"company": company} if company else {}).json()
            assert listed["total"] == 1 and [c["id"] for c in listed["campaigns"]] == [view["id"]]


def test_a_failed_campaign_keeps_its_reason(home):
    zentrova_defaults()

    def no_key(config):
        raise ValueError("GEMINI_API_KEY is not set")
    view = run(make_client(build_deps=no_key))
    assert view["status"] == "failed" and "GEMINI_API_KEY" in view["error"]
    assert make_client().get(f"/campaigns/{view['id']}").json() == view


KILLED = """
import os, threading
from pathlib import Path
from fastapi.testclient import TestClient
from campaignforge.api.app import create_app
from campaignforge.store import AppStore
from campaignforge.studio.graph import save_state
from campaignforge.studio.state import CampaignState
Path("outputs/rag").mkdir(parents=True)
Path("outputs/rag/index.npz").write_bytes(b"x")
started = threading.Event()
def runner(config, deps, on_update=None):
    save_state(CampaignState(config=config, warnings=["half way"]), config.output_dir / "state.json")
    started.set()
    threading.Event().wait()
store = AppStore()
store.add_company("cedar", "Cedar")
store.add_campaign("cedar", "from the command line", Path("outputs/companies/cedar/runs/x"))
with TestClient(create_app(build_deps=lambda config: None, runner=runner)) as client:
    made = client.post("/campaigns", json={"request": "Launch a campaign for our teams on LinkedIn"})
    assert made.status_code == 202 and started.wait(30)
    print(made.json()["id"], flush=True)
    os._exit(7)          # as if the process was killed: nothing is cleaned up
"""


def test_a_killed_apis_campaign_is_interrupted_and_the_slot_is_free(home):
    Path("killed.py").write_text(KILLED, "utf-8")
    done = subprocess.run([sys.executable, "killed.py"], capture_output=True, encoding="utf-8", timeout=120,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert done.returncode == 7, done.stderr
    job_id = done.stdout.strip()
    assert AppStore().campaign(job_id).status == "running" and AppStore().slot() is not None
    before = make_client()                                  # an app that is only made, not started, changes nothing
    assert before.get(f"/campaigns/{job_id}").json()["status"] == "running"
    with make_client(build_deps=lambda config: None, runner=Held()) as client:
        view = client.get(f"/campaigns/{job_id}").json()
        assert view["status"] == "interrupted" and "Start it again" in view["error"]
        assert view["warnings"] == ["half way"] and view["current_agent"] is None and view["kit_ready"] is False
        assert [c["status"] for c in client.get("/campaigns").json()["campaigns"]] == ["interrupted"]
        [cli] = client.get("/campaigns", params={"company": "cedar"}).json()["campaigns"]
        assert cli["status"] == "running"                   # known limit: a crashed command-line run stays so
        assert client.get(f"/campaigns/{cli['id']}").json()["current_agent"] is None
        assert client.get("/health").json()["busy"] is False
        r = client.post("/campaigns", json={"request": DEFAULT_REQUEST})
        assert r.status_code == 202
        assert client.get(f"/campaigns/{r.json()['id']}").json()["status"] == "running"


def test_results_are_only_read_from_the_campaigns_own_company(home, corpus):
    client = make_client()
    ready_company(client, corpus)
    client.post("/companies", json={"name": "Other"})
    view = run(client, company="cedar-loft", max_rounds=0)
    store = AppStore()
    wrong = store.add_campaign("other", "x", Path(view["output_dir"]))
    store.set_campaign_status("other", wrong, "done")
    for row in store.campaigns("other"):
        shown = client.get(f"/campaigns/{row.public_id}").json()
        assert shown["platforms"] == [] and "does not belong" in shown["notices"][0] and not shown["kit_ready"]


def test_the_list_is_newest_first_and_says_how_many_there_are(home):
    store = AppStore()
    for n in range(4):
        store.start_campaign(f"id{n}", None, f"r{n}", Path("outputs/api") / str(n), [], f"2026-12-27T00:00:0{n}+00:00")
        store.finish_campaign(f"id{n}", "done", None, "2026-12-27T00:01:00+00:00")
    client = make_client()
    got = client.get("/campaigns", params={"limit": 3}).json()
    assert got["total"] == 4 and [c["id"] for c in got["campaigns"]] == ["id3", "id2", "id1"]
    assert client.get("/campaigns", params={"limit": 0}).status_code == 422
    gone = client.get("/campaigns/id3").json()
    assert gone["status"] == "done" and "no longer in" in gone["notices"][0] and gone["platforms"] == []


# ---------- where a run keeps its files ---------------------------------------------------------------
def files() -> dict[str, bytes]:
    return {p.as_posix(): p.read_bytes() for p in Path(".").rglob("*") if p.is_file()}


class Recorder:
    """The real studio, and what it was given."""

    def __init__(self):
        self.runs = []

    def __call__(self, config, deps, on_update=None):
        self.runs.append((config, deps))
        return run_studio(config, deps, on_update=on_update)


def test_a_companys_run_keeps_everything_in_its_own_folder(home, monkeypatch):
    zentrova_defaults()
    before, seen = files(), Recorder()
    client = make_client(runner=seen)
    fill(client, ALDER, home)
    view = run(client, company="alder", request=ALDER.request, max_rounds=0)
    config, deps = seen.runs[0]
    mine = Path("outputs/companies/alder")
    assert deps.grounder.index_path == mine / "rag" / "index.npz" and deps.grounder._docs_dir == mine / "docs"
    assert deps.memory.path == mine / "brand_memory.db" and deps.logo_path == mine / "logo.png"
    assert deps.fallback_color == "#475569" and deps.critic_system is not studio_cli.StudioDeps.critic_system
    assert config.output_dir.parent == mine / "runs" and (config.output_dir / "publish_queue.db").is_file()
    assert re.fullmatch(rf"\d{{8}}-\d{{6}}-{view['id']}", config.output_dir.name)
    state = read_json(config.output_dir / "state.json")
    assert (state["grounding"]["accent_color"], state["grounding"]["primary_color"]) == (ALDER.accent, ALDER.primary)
    # Sessions: a revision of this run by its folder, and a run with a named session.
    use_model(monkeypatch, RecordingModel())
    assert studio_cli.main(["revise", "--company", "alder", "--output-dir", str(config.output_dir), CHANGE]) == 0
    assert (config.output_dir / "session.json").is_file()
    assert studio_cli.main(["run", "--company", "alder", "--no-research", "--session", "s", ALDER.request]) == 0
    assert (mine / "sessions" / "s.json").is_file()
    changed = {p for p, data in files().items() if before.get(p) != data and not p.startswith("source/")}
    assert {p for p in changed if not p.startswith("outputs/companies/alder/")} == {"outputs/app.db"}
    assert set(before) <= set(files())
    assert NEW_HEADLINE in client.get(f"/campaigns/{view['id']}").text       # the API shows the revision
    assert NEW_HEADLINE not in str(view)


def test_a_run_without_a_company_uses_todays_paths_exactly(home, monkeypatch):
    zentrova_defaults()
    before, seen = files(), Recorder()
    view = run(make_client(runner=seen), max_rounds=0)
    config, deps = seen.runs[0]
    assert (deps.grounder.index_path, deps.grounder._docs_dir) == (Path("outputs/rag/index.npz"), Path("data/brand_docs"))
    assert deps.memory.path == Path("outputs/memory/brand_memory.db") and deps.logo_path == Path("data/brand/logo.png")
    assert deps.fallback_color is None and deps.describe_product is False and deps.brand_color == "#3B82F6"
    assert deps.critic_system == studio_cli.StudioDeps.critic_system
    assert deps.grounder._doc_types == {} and deps.grounder._neutral_ctas is False
    assert config.output_dir.parent == Path("outputs/api")
    assert re.fullmatch(rf"\d{{8}}-\d{{6}}-{view['id']}", config.output_dir.name)
    use_model(monkeypatch, RecordingModel())
    assert studio_cli.main(["revise", "--output-dir", str(config.output_dir), CHANGE]) == 0
    assert (config.output_dir / "publish_queue.db").is_file() and (config.output_dir / "session.json").is_file()
    changed = {p for p, data in files().items() if before.get(p) != data}
    assert {p for p in changed if not p.startswith(config.output_dir.as_posix() + "/")} == {"outputs/app.db"}
    assert not Path("outputs/companies").exists()


# ---------- two companies -------------------------------------------------------------------------------
def fill(client, brand, home) -> None:
    """The company through the API. Both companies use the same file names on purpose."""
    source = home / "source" / brand.id
    url = "/companies/" + client.post("/companies", json={"name": brand.id.capitalize()}).json()["id"]
    assert url == f"/companies/{brand.id}"
    for name, kind, pages in (
            ("handbook.pdf", "facts", ([brand.facts[0]], list(brand.facts[1:]))),
            ("looks.pdf", "brand", ([f"Brand colours: the primary colour is {brand.primary} and the accent colour is {brand.accent}.",
                                     f"Instagram captions use at most {brand.hashtags} hashtags."],)),
            ("product_notes.pdf", "other", ([f"{brand.product} includes a {brand.secret} module for every branch office."],))):
        add(client, url, name, pdf(source / name, *pages).read_bytes(), kind)
    assert send(client, f"{url}/logo", "mark.png", png(brand.logo), "image/png").status_code == 200
    assert send(client, f"{url}/allowed-words", "w.txt", brand.allowed.encode(), "text/plain").status_code == 200
    index = ingest(client, url)
    assert index["state"] == "ready" and index["job"]["error"] is None
    # Brand rules are still added on the command line.
    assert memory_cli.main(["--db", f"outputs/companies/{brand.id}/brand_memory.db", "add", f"Never use the word '{brand.banned}'"]) == 0


@pytest.fixture(scope="module", params=[("alder", "birch"), ("birch", "alder")], ids="-then-".join)
def world(request, tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        home = tmp_path_factory.mktemp("api_companies")
        patch.chdir(home)
        zentrova_defaults()
        before = snapshot()
        with make_client() as client:
            fake_llm(patch, RecordingModel())
            for cid in request.param:
                fill(client, BRANDS[cid], home)
            models, views = {}, {}
            for cid in (request.param[0], None, request.param[1]):       # a default campaign in between
                models[cid] = RecordingModel()
                fake_llm(patch, models[cid])
                body = {"company": cid, "request": BRANDS[cid].request} if cid else {}
                views[cid] = run(client, max_rounds=1, **body)
            yield SimpleNamespace(client=client, models=models, views=views, before=before)


@pytest.fixture(params=["alder", "birch"])
def pair(request, world):
    mine = BRANDS[request.param]
    return mine, next(b for b in BRANDS.values() if b is not mine)


def foreign(text: str, other) -> list[str]:
    return [m for m in (*other.marks, *ZENTROVA_MARKS) if m in text.casefold()]


def test_a_company_sees_its_own_facts_only(world, pair):
    mine, other = pair
    view = world.views[mine.id]
    assert view["status"] == "done" and view["company"] == mine.id and view["error"] is None
    sources = {s for p in view["platforms"] for c in p["citations"] for s in c["sources"]}
    assert sources and all("[Handbook, Page " in s for s in sources)
    assert all(any(fact in s for fact in mine.facts) for s in sources)
    text = world.client.get(f"/campaigns/{view['id']}").text + world.client.get(f"/companies/{mine.id}").text
    assert foreign(text, other) == [] and mine.secret.casefold() not in text.casefold()


def test_a_company_sees_its_own_rules_and_words_only(world, pair):
    mine, other = pair
    prompts = "\n".join(world.models[mine.id].prompts)
    assert mine.banned in prompts.casefold() and mine.facts[0] in prompts and foreign(prompts, other) == []
    assert [r.value for r in BrandMemory(Path(f"outputs/companies/{mine.id}/brand_memory.db")).active()] == [mine.banned]
    assert world.client.get(f"/companies/{mine.id}").json()["allowed_words"] == [mine.allowed]


def test_a_company_sees_its_own_logo_and_colours_only(world, pair):
    mine, _ = pair
    view = world.views[mine.id]
    assert world.client.get(f"/companies/{mine.id}/logo").content == png(mine.logo)
    own, accent = mine.logo.index(255), tuple(bytes.fromhex(mine.accent[1:]))
    for p in view["platforms"]:
        with Image.open(io.BytesIO(world.client.get(f"/campaigns/{view['id']}/banners/{p['banner']}").content)) as image:
            image = image.convert("RGB")
        w, h = image.size
        corner = image.crop((w * 3 // 4, 0, w, h // 4)).getcolors(2**24)      # the watermark, slightly transparent
        seen = [sum(n for n, c in corner if c[i] > 170 and sum(c) - c[i] < 120) for i in range(3)]
        assert sum(seen) == seen[own] > 0.8 * min(w * 0.16, h * 0.12) ** 2, seen
        assert accent in {c for _, c in image.getcolors(2**24)}


def test_a_company_has_its_own_queue_and_folder(world, pair):
    mine, other = pair
    folder = Path(world.views[mine.id]["output_dir"])
    posts = PublishQueue(folder / "publish_queue.db", folder / "banners").list_posts()
    assert {p["platform"] for p in posts} == {"linkedin", "instagram", "youtube"}
    assert any(mine.facts[0] in p["text"] for p in posts) and foreign("".join(p["text"] for p in posts), other) == []
    text = everything_in(Path("outputs/companies") / mine.id)
    assert [m for m in mine.marks if m not in text] == [] and foreign(text, other) == []
    with zipfile.ZipFile(io.BytesIO(world.client.get(f"/campaigns/{world.views[mine.id]['id']}/kit").content)) as kit:
        assert mine.facts[0] in kit.read("copy_deck.md").decode()


def test_a_company_has_its_own_campaign_list(world, pair):
    mine, other = pair
    r = world.client.get("/campaigns", params={"company": mine.id})
    assert [c["id"] for c in r.json()["campaigns"]] == [world.views[mine.id]["id"]] and foreign(r.text, other) == []
    default = world.client.get("/campaigns")
    assert [c["id"] for c in default.json()["campaigns"]] == [world.views[None]["id"]]
    assert not [m for b in BRANDS.values() for m in b.marks if m in default.text.casefold()]


def test_another_companys_document_is_404(world, pair):
    mine, other = pair
    theirs = [d["id"] for d in world.client.get(f"/companies/{other.id}").json()["documents"]]
    assert len(theirs) == 3
    for d in theirs:
        assert world.client.get(f"/companies/{mine.id}/documents/{d}").status_code == 404
        assert world.client.delete(f"/companies/{mine.id}/documents/{d}").status_code == 404
        assert world.client.get(f"/companies/{other.id}/documents/{d}").status_code == 200


def test_the_default_campaign_and_files_are_todays(world):
    view = world.views[None]
    assert view["status"] == "done" and view["company"] is None
    assert Path(view["output_dir"]).parent == Path("outputs/api") and "[Product Fact Sheet, Page" in str(view["platforms"])
    sent = "\n".join(world.models[None].prompts).casefold()
    assert "paradigm" in sent and not [m for b in BRANDS.values() for m in b.marks if m in sent]
    assert snapshot() == world.before


def test_public_ids_are_random(world):
    ids = [v["id"] for v in world.views.values()]
    assert len(set(ids)) == 3 and all(re.fullmatch(r"[0-9a-f]{12}", i) for i in ids)
    assert world.client.get("/campaigns/1").status_code == 404              # the row number is not an id
    assert datetime.fromisoformat(world.views[None]["created_at"]).tzinfo is not None
