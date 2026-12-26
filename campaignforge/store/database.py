"""outputs/app.db: companies, their documents and campaigns, and the API's one job at a time.

Every database statement for app.db is in this file and callers get plain dataclasses, so a
PostgreSQL version can replace AppStore without touching them. Standard sqlite3, no ORM.
Every query about a document or a list of campaigns names the company: a row number alone finds
nothing. One campaign is also found by its public id, which is random.

Version 2 (2026-12-27): campaigns may have no company (the default documents), and have a public id,
who started them, an error, notes and a finish time; `ingests` and `job_slot` are new. A version 1
file is copied to a new backup file and then upgraded in one transaction (AppStore._upgrade_to_2).
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import DB_NAME, OUTPUTS

SCHEMA_VERSION = 2
DOC_TYPES = ("facts", "brand", "playbook", "other")      # rag/facts.py uses the same names
STATUSES = ("running", "done", "partial", "failed", "interrupted")
INTERRUPTED_CAMPAIGN = "The API stopped while this campaign was running, so it did not finish. Start it again."
INTERRUPTED_INGEST = "The API stopped while the index was being built. Build it again."
_CAMPAIGNS = """CREATE TABLE {name} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        public_id TEXT NOT NULL UNIQUE,
        company_id TEXT REFERENCES companies(id) ON DELETE CASCADE,
        source TEXT NOT NULL CHECK (source IN ('cli', 'api')),
        request TEXT NOT NULL,
        output_dir TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('running', 'done', 'partial', 'failed', 'interrupted')),
        error TEXT,
        notes TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        finished_at TEXT)"""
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
    _CAMPAIGNS.format(name="IF NOT EXISTS campaigns"),
    # The latest ingest the API ran for each company.
    """CREATE TABLE IF NOT EXISTS ingests (
        company_id TEXT PRIMARY KEY REFERENCES companies(id) ON DELETE CASCADE,
        status TEXT NOT NULL CHECK (status IN ('running', 'done', 'failed', 'interrupted')),
        chunks_done INTEGER NOT NULL DEFAULT 0,
        chunks_total INTEGER NOT NULL DEFAULT 0,
        error TEXT,
        notes TEXT NOT NULL DEFAULT '[]',
        started_at TEXT NOT NULL,
        finished_at TEXT)""",
    # At most one row: the job the API is running now. CHECK and PRIMARY KEY make a second impossible.
    """CREATE TABLE IF NOT EXISTS job_slot (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        kind TEXT NOT NULL CHECK (kind IN ('campaign', 'ingest')),
        ref TEXT NOT NULL,
        company_id TEXT,
        taken_at TEXT NOT NULL)""",
)


class StoreError(RuntimeError):
    """app.db cannot be read or written, or it refused the change."""


class SlotBusy(RuntimeError):
    """The API is already running a job; nothing was started."""

    def __init__(self, kind: str) -> None:
        what = "a campaign is already running" if kind == "campaign" else "a document index is being built"
        super().__init__(f"{what}; try again when it finishes")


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
    public_id: str               # random; the id the API and its links use
    company_id: str | None       # None: the default documents
    source: str
    request: str
    output_dir: str
    status: str
    error: str | None
    notes: list[str]
    created_at: str
    updated_at: str
    finished_at: str | None


@dataclass(frozen=True)
class Ingest:
    company_id: str
    status: str
    chunks_done: int
    chunks_total: int
    error: str | None
    notes: list[str]
    started_at: str
    finished_at: str | None


@dataclass(frozen=True)
class Slot:
    kind: str                    # "campaign" or "ingest"
    ref: str                     # the campaign's public id, or the company's id
    company_id: str | None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_public_id() -> str:
    return uuid.uuid4().hex[:12]      # 48 random bits


def _with_notes(kind: type, row: sqlite3.Row) -> Any:
    return kind(**{**dict(row), "notes": json.loads(row["notes"])})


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
        if version == 1:
            self._upgrade_to_2(db)
        for table in _TABLES:
            db.execute(table)
        if version is None:
            db.execute("INSERT INTO schema_version VALUES (?, ?)", (SCHEMA_VERSION, self._now()))

    def _upgrade_to_2(self, db: sqlite3.Connection) -> None:
        """Rebuild `campaigns` (SQLite cannot drop a NOT NULL or change a CHECK). `db` is inside
        BEGIN IMMEDIATE, so nobody else can write from the backup until the commit, and any problem
        leaves the version 1 file as it was."""
        def counts() -> dict[str, int]:
            return {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("companies", "documents", "index_sources", "campaigns")}

        before, backup = counts(), self._backup(1)
        db.execute(_CAMPAIGNS.format(name="campaigns_v2"))
        for r in db.execute("SELECT * FROM campaigns ORDER BY id").fetchall():
            db.execute("INSERT INTO campaigns_v2 (id, public_id, company_id, source, request, output_dir, status, "
                       "created_at, updated_at, finished_at) VALUES (?, ?, ?, 'cli', ?, ?, ?, ?, ?, ?)",
                       (r["id"], new_public_id(), r["company_id"], r["request"], r["output_dir"], r["status"],
                        r["created_at"], r["updated_at"], None if r["status"] == "running" else r["updated_at"]))
        db.execute("DROP TABLE campaigns")
        db.execute("ALTER TABLE campaigns_v2 RENAME TO campaigns")
        after = counts()
        if after != before:
            raise StoreError(f"{self.path} was not upgraded: the row counts differ (before {before}, after {after}). "
                             f"The file is unchanged; a copy is in {backup}")
        db.execute("INSERT INTO schema_version VALUES (?, ?)", (2, self._now()))

    def _backup(self, version: int) -> Path:
        """A copy of app.db in a new file next to it. An existing file is never written to."""
        stamp, n = re.sub(r"\D", "", self._now())[:14], 1
        while True:
            target = self.path.with_name(f"app.v{version}-{stamp}{f'-{n}' if n > 1 else ''}.bak.db")
            try:
                target.open("xb").close()      # x: fails when the name is taken
                break
            except FileExistsError:
                n += 1
        source, copy = sqlite3.connect(self.path, timeout=10), sqlite3.connect(target)
        try:
            source.backup(copy)
        except BaseException:
            copy.close()
            target.unlink(missing_ok=True)     # ours, and not a complete copy
            raise
        finally:
            copy.close()
            source.close()
        return target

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
        """A run started from the command line. It does not take the API's job slot."""
        return self._run(lambda db: self._insert_campaign(
            db, new_public_id(), company_id, "cli", request, output_dir, [], self._now()))

    def _insert_campaign(self, db: sqlite3.Connection, public_id: str, company_id: str | None, source: str,
                         request: str, output_dir: Path, notes: list[str], at: str) -> int:
        return db.execute(
            "INSERT INTO campaigns (public_id, company_id, source, request, output_dir, status, notes, created_at, "
            "updated_at) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?)",
            (public_id, company_id, source, request, Path(output_dir).as_posix(), json.dumps(notes), at, at)).lastrowid

    def set_campaign_status(self, company_id: str, campaign_id: int, status: str) -> None:
        at = self._now()
        changed = self._run(lambda db: db.execute(
            "UPDATE campaigns SET status=?, updated_at=?, finished_at=? WHERE company_id=? AND id=?",
            (status, at, None if status == "running" else at, company_id, campaign_id)).rowcount)
        if changed != 1:
            raise StoreError(f"campaign {campaign_id} of {company_id} is not in {self.path}")

    def campaigns(self, company_id: str | None) -> list[Campaign]:
        """This company's campaigns only, oldest first. None: only those of the default documents."""
        return self._run(lambda db: [_with_notes(Campaign, r) for r in db.execute(
            "SELECT * FROM campaigns WHERE company_id IS ? ORDER BY id", (company_id,))])

    def campaign(self, public_id: str) -> Campaign | None:
        row = self._run(lambda db: db.execute("SELECT * FROM campaigns WHERE public_id=?", (public_id,)).fetchone())
        return _with_notes(Campaign, row) if row is not None else None

    # ---- the API's jobs: one at a time ------------------------------------------------
    def _take_slot(self, db: sqlite3.Connection, kind: str, ref: str, company_id: str | None, at: str) -> None:
        """The insert either takes the slot or changes nothing, so two requests cannot both get it."""
        if db.execute("INSERT INTO job_slot VALUES (1, ?, ?, ?, ?) ON CONFLICT (id) DO NOTHING",
                      (kind, ref, company_id, at)).rowcount != 1:
            raise SlotBusy(db.execute("SELECT kind FROM job_slot").fetchone()["kind"])

    def slot(self) -> Slot | None:
        row = self._run(lambda db: db.execute("SELECT kind, ref, company_id FROM job_slot").fetchone())
        return Slot(**row) if row is not None else None

    def start_campaign(self, public_id: str, company_id: str | None, request: str, output_dir: Path,
                       notes: list[str], created_at: str) -> None:
        """Take the slot and record the campaign, both or neither. Raises SlotBusy."""
        def work(db: sqlite3.Connection) -> None:
            self._take_slot(db, "campaign", public_id, company_id, created_at)
            self._insert_campaign(db, public_id, company_id, "api", request, output_dir, notes, created_at)
        self._run(work)

    def finish_campaign(self, public_id: str, status: str, error: str | None, finished_at: str) -> None:
        """How the campaign ended, and the slot is free again."""
        def work(db: sqlite3.Connection) -> None:
            db.execute("UPDATE campaigns SET status=?, error=?, updated_at=?, finished_at=? WHERE public_id=?",
                       (status, error, finished_at, finished_at, public_id))
            db.execute("DELETE FROM job_slot WHERE kind='campaign' AND ref=?", (public_id,))
        self._run(work)

    def start_ingest(self, company_id: str) -> None:
        """Take the slot and record the ingest, both or neither. Raises SlotBusy."""
        at = self._now()

        def work(db: sqlite3.Connection) -> None:
            self._take_slot(db, "ingest", company_id, company_id, at)
            db.execute("DELETE FROM ingests WHERE company_id=?", (company_id,))
            db.execute("INSERT INTO ingests (company_id, status, started_at) VALUES (?, 'running', ?)", (company_id, at))
        self._run(work)

    def set_ingest_progress(self, company_id: str, done: int, total: int) -> None:
        self._run(lambda db: db.execute(
            "UPDATE ingests SET chunks_done=?, chunks_total=? WHERE company_id=?", (done, total, company_id)))

    def finish_ingest(self, company_id: str, status: str, error: str | None, notes: list[str]) -> None:
        def work(db: sqlite3.Connection) -> None:
            db.execute("UPDATE ingests SET status=?, error=?, notes=?, finished_at=? WHERE company_id=?",
                       (status, error, json.dumps(notes), self._now(), company_id))
            db.execute("DELETE FROM job_slot WHERE kind='ingest' AND ref=?", (company_id,))
        self._run(work)

    def ingest(self, company_id: str) -> Ingest | None:
        row = self._run(lambda db: db.execute("SELECT * FROM ingests WHERE company_id=?", (company_id,)).fetchone())
        return _with_notes(Ingest, row) if row is not None else None

    def interrupt_api_jobs(self) -> int:
        """For an API that has just started: its earlier jobs died with the earlier process. Marks them
        interrupted (finished now: nobody knows when they stopped), frees the slot and returns how many
        there were. A run started from the command
        line is left alone, because it may still be going; one that crashed stays "running"."""
        def work(db: sqlite3.Connection) -> int:
            at = self._now()
            n = db.execute("UPDATE campaigns SET status='interrupted', error=?, updated_at=?, finished_at=? "
                           "WHERE source='api' AND status='running'", (INTERRUPTED_CAMPAIGN, at, at)).rowcount
            n += db.execute("UPDATE ingests SET status='interrupted', error=?, finished_at=? "
                            "WHERE status='running'", (INTERRUPTED_INGEST, at)).rowcount
            db.execute("DELETE FROM job_slot")
            return n
        return self._run(work)
