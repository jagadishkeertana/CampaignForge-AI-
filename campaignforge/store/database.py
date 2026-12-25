"""outputs/app.db: companies, their documents and their campaigns.

Every database statement for app.db is in this file and callers get plain dataclasses, so a
PostgreSQL version can replace AppStore without touching them. Standard sqlite3, no ORM.
Every query about a document or a campaign names the company: an id alone finds nothing.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import DB_NAME, OUTPUTS

SCHEMA_VERSION = 1
DOC_TYPES = ("facts", "brand", "playbook", "other")      # rag/facts.py uses the same names
STATUSES = ("running", "done", "partial", "failed")
_TABLES = (
    "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS companies (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL COLLATE NOCASE UNIQUE,
        created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        company_id TEXT NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
        file_name TEXT NOT NULL COLLATE NOCASE,
        doc_name TEXT NOT NULL COLLATE NOCASE,
        doc_type TEXT NOT NULL CHECK (doc_type IN ('facts', 'brand', 'playbook', 'other')),
        pages INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        uploaded_at TEXT NOT NULL,
        UNIQUE (company_id, file_name), UNIQUE (company_id, doc_name), UNIQUE (company_id, sha256))""",
    # The files the company's index was built from: it is out of date when docs/ differs from this.
    """CREATE TABLE IF NOT EXISTS index_sources (
        company_id TEXT NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
        file_name TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        PRIMARY KEY (company_id, file_name))""",
    """CREATE TABLE IF NOT EXISTS campaigns (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        company_id TEXT NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
        request TEXT NOT NULL,
        output_dir TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('running', 'done', 'partial', 'failed')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL)""",
)


class StoreError(RuntimeError):
    """app.db cannot be read or written, or it refused the change."""


@dataclass(frozen=True)
class Company:
    id: str
    name: str
    created_at: str


@dataclass(frozen=True)
class Document:
    id: int
    company_id: str
    file_name: str
    doc_name: str      # the name citations use
    doc_type: str
    pages: int
    sha256: str
    uploaded_at: str


@dataclass(frozen=True)
class Campaign:
    id: int
    company_id: str
    request: str
    output_dir: str
    status: str
    created_at: str
    updated_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AppStore:
    def __init__(self, root: Path = OUTPUTS, now: Callable[[], str] = _now) -> None:
        """Opens (or creates) <root>/app.db, or raises StoreError. Opening it again is harmless."""
        self.root, self._now = Path(root), now
        self.path = self.root / DB_NAME
        self._run(self._migrate)

    def _run(self, work: Callable[[sqlite3.Connection], Any]) -> Any:
        """One transaction on its own connection: all of `work` is saved, or none of it."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
            try:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys = ON")
                db.execute("BEGIN IMMEDIATE")
                try:
                    result = work(db)
                    db.execute("COMMIT")
                    return result
                except BaseException:
                    db.execute("ROLLBACK")
                    raise
            finally:
                db.close()
        except (sqlite3.Error, OSError) as exc:
            raise StoreError(f"cannot use {self.path} ({type(exc).__name__}: {exc})") from exc

    def _migrate(self, db: sqlite3.Connection) -> None:
        known = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_version'").fetchone()
        version = db.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] if known else None
        if version is not None and version > SCHEMA_VERSION:
            raise StoreError(f"{self.path} has schema version {version}, newer than this program's "
                             f"{SCHEMA_VERSION}; update CampaignForge")
        for table in _TABLES:
            db.execute(table)
        if version is None:
            db.execute("INSERT INTO schema_version VALUES (?, ?)", (SCHEMA_VERSION, self._now()))

    def schema_version(self) -> int:
        return self._run(lambda db: db.execute("SELECT MAX(version) FROM schema_version").fetchone()[0])

    # ---- companies ------------------------------------------------------------------
    def add_company(self, company_id: str, name: str) -> Company:
        company = Company(company_id, name, self._now())
        self._run(lambda db: db.execute("INSERT INTO companies VALUES (?, ?, ?)",
                                        (company.id, company.name, company.created_at)))
        return company

    def companies(self) -> list[Company]:
        return self._run(lambda db: [Company(**r) for r in db.execute("SELECT * FROM companies ORDER BY id")])

    def company(self, company_id: str) -> Company | None:
        return next((c for c in self.companies() if c.id == company_id), None)

    def delete_company(self, company_id: str) -> None:
        """Removes the rows only. Used to undo a migration that failed half way."""
        self._run(lambda db: db.execute("DELETE FROM companies WHERE id=?", (company_id,)))

    # ---- documents ------------------------------------------------------------------
    def add_document(self, company_id: str, *, file_name: str, doc_name: str, doc_type: str, pages: int,
                     sha256: str) -> Document:
        at = self._now()
        new_id = self._run(lambda db: db.execute(
            "INSERT INTO documents (company_id, file_name, doc_name, doc_type, pages, sha256, uploaded_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (company_id, file_name, doc_name, doc_type, pages, sha256, at)).lastrowid)
        return Document(new_id, company_id, file_name, doc_name, doc_type, pages, sha256, at)

    def documents(self, company_id: str) -> list[Document]:
        return self._run(lambda db: [Document(**r) for r in db.execute(
            "SELECT * FROM documents WHERE company_id=? ORDER BY id", (company_id,))])

    def remove_document(self, company_id: str, document_id: int) -> None:
        self._run(lambda db: db.execute(
            "DELETE FROM documents WHERE company_id=? AND id=?", (company_id, document_id)))

    # ---- what the index was built from ----------------------------------------------
    def index_sources(self, company_id: str) -> dict[str, str]:
        """file name -> sha256 at the last ingest; empty when there was none."""
        return self._run(lambda db: {r["file_name"]: r["sha256"] for r in db.execute(
            "SELECT file_name, sha256 FROM index_sources WHERE company_id=?", (company_id,))})

    def set_index_sources(self, company_id: str, sources: dict[str, str]) -> None:
        def work(db: sqlite3.Connection) -> None:
            db.execute("DELETE FROM index_sources WHERE company_id=?", (company_id,))
            rows: Iterable = [(company_id, name, digest) for name, digest in sources.items()]
            db.executemany("INSERT INTO index_sources VALUES (?, ?, ?)", rows)
        self._run(work)

    # ---- campaigns ------------------------------------------------------------------
    def add_campaign(self, company_id: str, request: str, output_dir: Path) -> int:
        at = self._now()
        return self._run(lambda db: db.execute(
            "INSERT INTO campaigns (company_id, request, output_dir, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'running', ?, ?)", (company_id, request, Path(output_dir).as_posix(), at, at)).lastrowid)

    def set_campaign_status(self, company_id: str, campaign_id: int, status: str) -> None:
        changed = self._run(lambda db: db.execute(
            "UPDATE campaigns SET status=?, updated_at=? WHERE company_id=? AND id=?",
            (status, self._now(), company_id, campaign_id)).rowcount)
        if changed != 1:
            raise StoreError(f"campaign {campaign_id} of {company_id} is not in {self.path}")

    def campaigns(self, company_id: str) -> list[Campaign]:
        return self._run(lambda db: [Campaign(**r) for r in db.execute(
            "SELECT * FROM campaigns WHERE company_id=? ORDER BY id", (company_id,))])
