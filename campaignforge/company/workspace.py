"""One company's workspace: create it, index its documents, and check it before a run."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from campaignforge.rag.embeddings import Embedder
from campaignforge.rag.errors import RagError
from campaignforge.rag.facts import doc_kind
from campaignforge.rag.ingest import FolderScan, doc_name_from_path, load_folder, scan_folder
from campaignforge.rag.store import HybridIndex
from campaignforge.store import OUTPUTS, AppStore, Company, CompanyPaths, StoreError, company_of, valid_company_id

from .uploads import (ALLOWED_WORDS, AlreadyExists, CompanyError, NotFound, add_document, names_among, read_words,
                      set_logo)

ZENTROVA = "zentrova"
BRAND_DOCS = Path("data/brand_docs")        # what migrate copies; never changed
BRAND_LOGO = Path("data/brand/logo.png")
BRAND_INDEX = Path("outputs/rag/index.npz")
EMBED_BATCH = 20            # texts per step of the ingest progress; also GeminiEmbedder's request size


@dataclass(frozen=True)
class Workspace:
    company: Company
    paths: CompanyPaths
    store: AppStore

    @property
    def doc_types(self) -> dict[str, str]:
        """Document name (as cited) -> the type chosen at upload."""
        return {d.doc_name: d.doc_type for d in self.store.documents(self.company.id)}


def make_id(name: str, taken: set[str]) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().casefold()
    base = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[:40].strip("-") or "company"
    if not valid_company_id(base):
        base = f"company-{base}"
    found, n = base, 2
    while found in taken:
        found, n = f"{base}-{n}", n + 1
    return found


def create_company(store: AppStore, name: str, company_id: str | None = None) -> Workspace:
    name = " ".join(name.split())
    if not 1 <= len(name) <= 100:
        raise CompanyError("a company name must have 1 to 100 characters")
    companies = store.companies()
    same = next((c for c in companies if c.name.casefold() == name.casefold()), None)
    if same is not None:
        raise AlreadyExists(f"{same.name} already exists (id {same.id})")
    company_id = company_id or make_id(name, {c.id for c in companies})
    paths = CompanyPaths(store.root, company_id)
    if paths.folder.exists():      # left by something else: never adopt files nobody recorded
        raise AlreadyExists(f"{paths.folder} already exists but is not a recorded company; move it away first")
    company = store.add_company(company_id, name)
    paths.create()
    return Workspace(company, paths, store)


def open_workspace(company_id: str, root: Path = OUTPUTS) -> Workspace:
    store = AppStore(root)
    company = store.company(company_id)
    if company is None:
        known = ", ".join(c.id for c in store.companies()) or "none yet"
        raise NotFound(f"no company {company_id!r} (known: {known}); see: python -m campaignforge.company list")
    return Workspace(company, CompanyPaths(store.root, company.id), store)


# ---------- the index -------------------------------------------------------------------
def file_hashes(paths: CompanyPaths) -> dict[str, str]:
    """file name -> sha256 of every PDF in docs/ now, read from the disk and not from app.db."""
    if not paths.docs.is_dir():
        return {}
    found = {}
    for p in sorted(paths.docs.iterdir()):
        if p.is_file() and p.suffix.lower() == ".pdf":
            try:
                found[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            except FileNotFoundError:      # removed since the folder was listed
                pass
    return found


@dataclass(frozen=True)
class IndexState:
    state: str                # "no_documents", "not_indexed", "out_of_date" or "ready"
    changes: str              # why it is out of date: "added: a.pdf; removed: b.pdf"
    documents: dict[str, str]     # file name -> "indexed", "not_indexed" or "missing" (no file in docs/)


def index_state(ws: Workspace) -> IndexState:
    """Whether the company can run. The index is out of date when the documents' hashes differ from
    the ones it was built from."""
    now, built = file_hashes(ws.paths), ws.store.index_sources(ws.company.id)
    if not ws.paths.index.is_file():
        built = {}
    documents = {d.file_name: "missing" if d.file_name not in now
                 else "indexed" if built.get(d.file_name) == now[d.file_name] else "not_indexed"
                 for d in ws.store.documents(ws.company.id)}
    if not now:
        return IndexState("no_documents", "", documents)
    if not built:
        return IndexState("not_indexed", "", documents)
    changes = {"added": now.keys() - built.keys(), "removed": built.keys() - now.keys(),
               "changed": {n for n in now.keys() & built.keys() if now[n] != built[n]}}
    what = "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in changes.items() if v)
    return IndexState("out_of_date" if what else "ready", what, documents)


def index_problem(ws: Workspace) -> str | None:
    """Why this company cannot run yet, with the command that fixes it, or None."""
    cid, found = ws.company.id, index_state(ws)
    if found.state == "no_documents":
        return (f"{ws.company.name} has no documents, so nothing was generated. Add one: "
                f"python -m campaignforge.company add-doc {cid} FILE.pdf --type facts")
    run = f"python -m campaignforge.company ingest {cid}"
    if found.state == "not_indexed":
        return f"{ws.company.name}'s documents are not indexed yet; nothing was generated. Run: {run}"
    if found.state == "out_of_date":
        return f"{ws.company.name}'s index is out of date ({found.changes}); nothing was generated. Run: {run}"
    return None


def check_documents(ws: Workspace) -> dict[str, str]:
    """The documents' hashes, or a CompanyError when they cannot be indexed. Calls nothing."""
    before = file_hashes(ws.paths)
    missing = [d.file_name for d in ws.store.documents(ws.company.id) if d.file_name not in before]
    if missing:
        raise CompanyError(f"missing from {ws.paths.docs}: {', '.join(missing)}. Remove the record with "
                           f"remove-doc {ws.company.id} NAME, or put the file back")
    if not before:
        raise CompanyError(index_problem(ws))
    return before


class _Counted:
    """An embedder that reports its progress: on_progress(texts done, texts to do)."""

    def __init__(self, inner: Embedder, on_progress: Callable[[int, int], None]) -> None:
        self.name, self._inner, self._report = inner.name, inner, on_progress

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self._report(0, len(texts))
        parts = []
        for start in range(0, len(texts), EMBED_BATCH):
            parts.append(self._inner.embed_documents(texts[start:start + EMBED_BATCH]))
            self._report(min(start + EMBED_BATCH, len(texts)), len(texts))
        return np.concatenate(parts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._inner.embed_query(text)


def ingest(ws: Workspace, embedder: Callable[[], Embedder],
           on_progress: Callable[[int, int], None] | None = None) -> tuple[HybridIndex, FolderScan]:
    """Build the company's index from its own docs/ only. `embedder` is called once the documents
    have been read, so a problem with them costs no API call. The old index stays in place, and
    usable, until the new one is complete."""
    before = check_documents(ws)
    scan = scan_folder(ws.paths.docs)
    try:
        previous = HybridIndex.load(ws.paths.index)      # this company's own vectors only
    except RagError:
        previous = None
    live = embedder()
    index = HybridIndex.build(scan.chunks, _Counted(live, on_progress) if on_progress else live, previous)
    _swap_in(ws, index, before)
    return index, scan


def _swap_in(ws: Workspace, index: HybridIndex, sources: dict[str, str]) -> None:
    """Write the index beside the old one, then replace it. The record of what the index was built
    from is empty in between: if the program dies there, the index counts as not built, and never as
    built from the older documents."""
    cid, new = ws.company.id, ws.paths.index.with_name("index.new.npz")
    old_sources = ws.store.index_sources(cid)
    try:
        index.save(new)
        ws.store.set_index_sources(cid, {})
        try:
            os.replace(new, ws.paths.index)
        except OSError as exc:       # the old file is still there, so its record is right again
            ws.store.set_index_sources(cid, old_sources)
            raise CompanyError(f"cannot replace {ws.paths.index} ({type(exc).__name__}); the old index is unchanged. "
                               "Close any program that has it open and try again") from exc
        ws.store.set_index_sources(cid, sources)
    finally:
        for left in (new, new.with_name(new.name + ".tmp")):       # .tmp: HybridIndex.save was cut short
            left.unlink(missing_ok=True)


def ingest_warnings(ws: Workspace) -> list[str]:
    """What to know after an ingest that worked."""
    notes = []
    if not any(d.doc_type == "facts" for d in ws.store.documents(ws.company.id)):
        notes.append("no document has the type facts, so campaigns will have no product claims.")
    names = names_among(ws.paths, read_words(ws.paths), ws.doc_types)
    if names:      # the words were set before the document that names the product was added
        notes.append(f"allowed_words.txt holds product or plan names: {', '.join(names)}. Remove them and set the "
                     "words again, or uncited lines may name the product.")
    return notes


# ---------- today's Zentrova documents ----------------------------------------------------
@dataclass(frozen=True)
class Migration:
    workspace: Workspace
    copied: list[str]
    index_copied: bool
    notes: list[str]


def migrate_zentrova(store: AppStore, *, docs: Path = BRAND_DOCS, logo: Path = BRAND_LOGO,
                     index: Path = BRAND_INDEX) -> Migration:
    """Copy the original documents, allowed words, logo and index into the company "zentrova". The
    originals are only read. If anything fails, what was copied is removed again."""
    pdfs = sorted(p for p in docs.glob("*") if p.suffix.lower() == ".pdf") if docs.is_dir() else []
    if not pdfs:
        raise CompanyError(f"no PDF files in {docs}; nothing to copy")
    if store.company(ZENTROVA) is not None:
        raise CompanyError(f"company {ZENTROVA!r} already exists; nothing was copied")
    ws = create_company(store, "Zentrova", ZENTROVA)
    try:
        # The type each file has today, by its name, becomes its stored type.
        copied = [add_document(store, ws.paths, p, doc_kind(doc_name_from_path(p))).document.file_name for p in pdfs]
        notes: list[str] = []
        if (docs / ALLOWED_WORDS).is_file():
            shutil.copyfile(docs / ALLOWED_WORDS, ws.paths.docs / ALLOWED_WORDS)
            copied.append(ALLOWED_WORDS)
        if logo.is_file():
            copied.append(set_logo(ws.paths, logo).name)
        else:
            notes.append(f"No logo at {logo}; add one with set-logo.")
        fits = _index_fits(index, ws.paths.docs)
        if fits:
            shutil.copyfile(index, ws.paths.index)
            store.set_index_sources(ZENTROVA, file_hashes(ws.paths))
        else:
            notes.append(f"{index} is missing or was built from other documents, so it was not copied. Run: "
                         f"python -m campaignforge.company ingest {ZENTROVA}")
    except BaseException:
        store.delete_company(ZENTROVA)
        shutil.rmtree(ws.paths.folder, ignore_errors=True)      # created a moment ago, by this call
        raise
    return Migration(ws, copied, fits, notes)


def _index_fits(index: Path, docs: Path) -> bool:
    try:
        return {c.chunk_id for c in HybridIndex.load(index).chunks} == {c.chunk_id for c in load_folder(docs)}
    except RagError:
        return False


# ---------- whose folder is this? ----------------------------------------------------------
def check_run_folder(ws: Workspace | None, output_dir: Path, root: Path = OUTPUTS) -> None:
    """A company's run lives in its own runs/ folder and is only used with that --company."""
    owner = company_of(output_dir, root)
    if ws is None:
        if owner is not None:
            raise CompanyError(f"{output_dir} belongs to company {owner!r}; add --company {owner}")
    elif not ws.paths.is_run_folder(output_dir):
        whose = f"belongs to company {owner!r}" if owner not in (None, ws.company.id) else "is not one of its run folders"
        raise CompanyError(f"--company {ws.company.id}: {output_dir} {whose}; use a folder directly in {ws.paths.runs}")


__all__ = ["CompanyError", "IndexState", "Migration", "StoreError", "Workspace", "check_documents", "check_run_folder",
           "create_company", "file_hashes", "index_problem", "index_state", "ingest", "ingest_warnings", "make_id",
           "migrate_zentrova", "open_workspace"]
