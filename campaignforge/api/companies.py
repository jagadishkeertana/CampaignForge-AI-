"""/companies: the company workspaces over HTTP. Every check is the one the command line uses
(campaignforge/company); this file only turns requests into those calls and their results into JSON.

No login: anyone who can reach the API can use every company. For a demo or internal use only.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from campaignforge.company.uploads import (MAX_LOGO_BYTES, MAX_PDF_BYTES, MAX_WORDS_BYTES, CompanyError, NotFound,
                                           read_words, remove_document, save_document, save_logo, save_words)
from campaignforge.company.workspace import (IndexState, Workspace, check_documents, create_company, index_state, ingest,
                                             ingest_warnings, open_workspace)
from campaignforge.config import ConfigError
from campaignforge.llm.base import LLMError
from campaignforge.rag.embeddings import Embedder
from campaignforge.rag.errors import RagError
from campaignforge.store import AppStore, Document, Ingest, SlotBusy, StoreError


class Backend:
    """What the routes share: app.db, and one lock for "look, then change".

    A company's files may not change while a job uses them. `changes` is held while files are changed
    and while a company's job is started, so neither can slip in between the other's check and act."""

    def __init__(self, root: Path) -> None:
        self.root, self.changes = Path(root), threading.Lock()
        self._store: AppStore | None = None
        self._opening = threading.Lock()

    @property
    def store(self) -> AppStore:
        """Opened on first use, so importing the API neither creates nor upgrades app.db."""
        with self._opening:
            if self._store is None:
                self._store = AppStore(self.root)
            return self._store

    def workspace(self, company_id: str) -> Workspace:
        try:
            return open_workspace(company_id, self.root)
        except NotFound:
            raise NotFound(f"no company with id {company_id!r}") from None

    def check_idle(self, ws: Workspace) -> None:
        slot = self.store.slot()
        if slot is not None and slot.company_id == ws.company.id:
            raise SlotBusy(slot.kind)


class CompanyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str


def index_message(ws: Workspace, found: IndexState) -> str:
    """What stops this company from running, in words for a web page; "" when nothing does."""
    return {"no_documents": f"{ws.company.name} has no documents. Add a PDF first.",
            "not_indexed": f"The documents of {ws.company.name} are not indexed yet. Build the index first.",
            "out_of_date": f"The index of {ws.company.name} is out of date ({found.changes}). Build the index again.",
            }.get(found.state, "")


def look(ws: Workspace) -> tuple[Ingest | None, IndexState]:
    """The latest ingest, then the index. In this order: an ingest seen as done has its index in place."""
    job = ws.store.ingest(ws.company.id)
    return job, index_state(ws)


def index_view(ws: Workspace, job: Ingest | None, found: IndexState) -> dict[str, Any]:
    return {"state": found.state, "message": index_message(ws, found), "job": None if job is None else {
        "status": job.status, "chunks_done": job.chunks_done, "chunks_total": job.chunks_total, "error": job.error,
        "notes": job.notes, "started_at": job.started_at, "finished_at": job.finished_at}}


def document_view(d: Document, found: IndexState) -> dict[str, Any]:
    return {"id": d.id, "file_name": d.file_name, "cited_as": d.doc_name, "type": d.doc_type, "pages": d.pages,
            "uploaded_at": d.uploaded_at, "status": found.documents.get(d.file_name, "not_indexed")}


def company_view(ws: Workspace) -> dict[str, Any]:
    job, found = look(ws)
    return {"id": ws.company.id, "name": ws.company.name, "created_at": ws.company.created_at,
            "documents": [document_view(d, found) for d in ws.store.documents(ws.company.id)],
            "logo": ws.paths.logo is not None, "allowed_words": sorted(read_words(ws.paths)),
            "index": index_view(ws, job, found)}


def company_routes(backend: Backend, build_embedder: Callable[[], Embedder]) -> APIRouter:
    routes = APIRouter(prefix="/companies", tags=["companies"])

    @routes.get("")
    def list_companies() -> dict[str, Any]:
        rows = []
        for c in backend.store.companies():
            ws = backend.workspace(c.id)
            rows.append({"id": c.id, "name": c.name, "created_at": c.created_at, "index": index_state(ws).state,
                         "documents": len(ws.store.documents(c.id)), "campaigns": len(ws.store.campaigns(c.id))})
        return {"companies": rows}

    @routes.post("", status_code=201)
    def create(body: CompanyCreate) -> dict[str, Any]:
        with backend.changes:
            return company_view(create_company(backend.store, body.name))

    @routes.get("/{company_id}")
    def show(company_id: str) -> dict[str, Any]:
        return company_view(backend.workspace(company_id))

    # ---- documents ----
    @routes.post("/{company_id}/documents", status_code=201)
    def add_document(company_id: str, file: Annotated[UploadFile, File()], type: Annotated[str, Form()]) -> dict[str, Any]:
        """One PDF and its type: facts, brand, playbook or other."""
        ws = backend.workspace(company_id)
        data = file.file.read(MAX_PDF_BYTES + 1)
        with backend.changes:
            backend.check_idle(ws)
            added = save_document(ws.store, ws.paths, file.filename or "", data, type)
            job, found = look(ws)
            return {"document": document_view(added.document, found), "empty_pages": added.empty_pages,
                    "index": index_view(ws, job, found)}

    def document(ws: Workspace, document_id: int) -> Document:
        found = next((d for d in ws.store.documents(ws.company.id) if d.id == document_id), None)
        if found is None:
            raise NotFound(f"{ws.company.id} has no document {document_id}")
        return found

    @routes.get("/{company_id}/documents/{document_id}")
    def get_document(company_id: str, document_id: int) -> FileResponse:
        """The PDF. Its path comes from the row in app.db; nothing in the request becomes part of it."""
        ws = backend.workspace(company_id)
        d = document(ws, document_id)
        path = ws.paths.docs / d.file_name
        if not path.is_file():
            raise NotFound(f"the file of document {document_id} is missing on the server")
        return FileResponse(path, media_type="application/pdf", filename=d.file_name,
                            content_disposition_type="inline", headers={"X-Content-Type-Options": "nosniff"})

    @routes.delete("/{company_id}/documents/{document_id}")
    def delete_document(company_id: str, document_id: int) -> dict[str, Any]:
        ws = backend.workspace(company_id)
        with backend.changes:
            backend.check_idle(ws)
            remove_document(ws.store, ws.paths, str(document(ws, document_id).id))
            return {"removed": document_id, "index": index_view(ws, *look(ws))}

    # ---- logo and words ----
    @routes.post("/{company_id}/logo")
    def set_logo(company_id: str, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        ws = backend.workspace(company_id)
        data = file.file.read(MAX_LOGO_BYTES + 1)
        with backend.changes:
            backend.check_idle(ws)
            save_logo(ws.paths, file.filename or "the logo", data)
        return {"logo": True}

    @routes.get("/{company_id}/logo")
    def get_logo(company_id: str) -> FileResponse:
        logo = backend.workspace(company_id).paths.logo
        if logo is None:
            raise NotFound(f"{company_id} has no logo")
        return FileResponse(logo, headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"})

    @routes.post("/{company_id}/allowed-words")
    def set_allowed_words(company_id: str, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        """A text file of ordinary words. It replaces the earlier list; no ingest is needed."""
        ws = backend.workspace(company_id)
        data = file.file.read(MAX_WORDS_BYTES + 1)
        with backend.changes:
            backend.check_idle(ws)
            done = save_words(ws.paths, file.filename or "the word list", data, ws.doc_types)
        return {"allowed_words": sorted(done.words), "no_effect": done.no_effect}

    # ---- index ----
    @routes.post("/{company_id}/ingest", status_code=202)
    def start_ingest(company_id: str) -> dict[str, Any]:
        """Build the index in the background (live embedding calls). GET /companies/ID shows how it goes."""
        ws = backend.workspace(company_id)
        with backend.changes:
            found = index_state(ws)
            if found.state == "no_documents":
                raise CompanyError(index_message(ws, found))
            check_documents(ws)
            ws.store.start_ingest(company_id)
        try:
            threading.Thread(target=run_ingest, args=(ws, build_embedder), name=f"ingest-{company_id}",
                             daemon=True).start()
        except BaseException:
            ws.store.finish_ingest(company_id, "failed", "the ingest could not be started", [])
            raise
        return index_view(ws, *look(ws))

    return routes


def run_ingest(ws: Workspace, build_embedder: Callable[[], Embedder]) -> None:
    cid = ws.company.id
    status, error, notes = "failed", "the ingest stopped unexpectedly", []
    try:
        _, scan = ingest(ws, build_embedder, lambda done, total: ws.store.set_ingest_progress(cid, done, total))
        notes = [f"Skipped {s.file}: {s.reason}" for s in scan.skipped] + ingest_warnings(ws)
        status, error = "done", None
    except (CompanyError, StoreError, RagError, ConfigError, LLMError, OSError) as exc:
        error = str(exc)
    except Exception as exc:  # noqa: BLE001 - reported to the caller, never raised in the thread
        error = f"{type(exc).__name__}: {exc}"
    finally:
        ws.store.finish_ingest(cid, status, error, notes)
