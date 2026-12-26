"""app.db version 2: the upgrade from version 1, its backup, the one job slot and interrupted jobs."""
from __future__ import annotations

import re
import shutil
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

from campaignforge.store import AppStore, SlotBusy, StoreError, database

AT = "2026-12-27T10:20:30+00:00"
# The schema as version 1 wrote it (commit ea92e3c), with rows like the real ones: a gap in the ids,
# a run still marked running, and text that is not ASCII.
VERSION_1 = """
CREATE TABLE schema_version (version INTEGER NOT NULL, applied_at TEXT NOT NULL);
CREATE TABLE companies (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL COLLATE NOCASE UNIQUE,
        created_at TEXT NOT NULL);
CREATE TABLE documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        company_id TEXT NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
        file_name TEXT NOT NULL COLLATE NOCASE,
        doc_name TEXT NOT NULL COLLATE NOCASE,
        doc_type TEXT NOT NULL CHECK (doc_type IN ('facts', 'brand', 'playbook', 'other')),
        pages INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        uploaded_at TEXT NOT NULL,
        UNIQUE (company_id, file_name), UNIQUE (company_id, doc_name), UNIQUE (company_id, sha256));
CREATE TABLE index_sources (
        company_id TEXT NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
        file_name TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        PRIMARY KEY (company_id, file_name));
CREATE TABLE campaigns (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        company_id TEXT NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
        request TEXT NOT NULL,
        output_dir TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('running', 'done', 'partial', 'failed')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL);
INSERT INTO schema_version VALUES (1, '2026-12-25T07:00:00+00:00');
INSERT INTO companies VALUES ('alder', 'Alder', 't1'), ('birch', 'Birch', 't2');
INSERT INTO documents VALUES (3, 'alder', 'a.pdf', 'A', 'facts', 2, 'x', 't3'), (4, 'birch', 'a.pdf', 'A', 'brand', 1, 'x', 't4');
INSERT INTO index_sources VALUES ('alder', 'a.pdf', 'x');
INSERT INTO campaigns VALUES
  (1, 'alder', 'Café launch', 'outputs/companies/alder/runs/r1', 'done', 'c1', 'u1'),
  (2, 'birch', 'two', 'outputs/companies/birch/runs/r2', 'partial', 'c2', 'u2'),
  (5, 'birch', 'three', 'outputs/companies/birch/runs/r3', 'failed', 'c3', 'u3'),
  (6, 'alder', 'four', 'outputs/companies/alder/runs/r4', 'running', 'c4', 'u4');
"""


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    path = tmp_path_factory.mktemp("v1") / "original.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(VERSION_1)
    return path


@pytest.fixture
def home(tmp_path, original):
    """A folder with a copy of the version 1 file."""
    shutil.copyfile(original, tmp_path / "app.db")
    return tmp_path


def dump(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as db:
        return list(db.iterdump())


def rows(path: Path, sql: str) -> list[tuple]:
    with closing(sqlite3.connect(path)) as db:
        return db.execute(sql).fetchall()


def backups(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if ".bak" in p.name)


# ---------- the upgrade -----------------------------------------------------------------------
def test_the_upgrade_keeps_every_row(home, original):
    store = AppStore(home, now=lambda: AT)
    assert store.schema_version() == 2
    for table in ("companies", "documents", "index_sources"):
        assert rows(home / "app.db", f"SELECT * FROM {table}") == rows(original, f"SELECT * FROM {table}")
    old = "SELECT id, company_id, request, output_dir, status, created_at, updated_at FROM campaigns ORDER BY id"
    assert rows(home / "app.db", old) == rows(original, old) and len(rows(original, old)) == 4
    runs = store.campaigns("alder") + store.campaigns("birch")
    assert {c.source for c in runs} == {"cli"} and store.campaigns(None) == []
    assert len({c.public_id for c in runs}) == 4 and all(re.fullmatch(r"[0-9a-f]{12}", c.public_id) for c in runs)
    assert {c.id: c.finished_at for c in runs} == {1: "u1", 2: "u2", 5: "u3", 6: None}
    assert store.campaign(runs[0].public_id) == runs[0]
    assert store.add_campaign("alder", "new", Path("x")) == 7               # numbers are not used again


def test_the_backup_is_the_version_1_file(home, original):
    AppStore(home, now=lambda: AT)
    assert backups(home) == ["app.v1-20261227102030.bak.db"]
    assert dump(home / backups(home)[0]) == dump(original)
    AppStore(home, now=lambda: AT)                                          # already version 2: no more backups
    assert len(backups(home)) == 1


def test_a_backup_never_overwrites_a_file(home, original):
    for name in ("app.v1-20261227102030.bak.db", "app.v1-20261227102030-2.bak.db"):
        (home / name).write_bytes(b"someone's file")
    AppStore(home, now=lambda: AT)
    assert (home / "app.v1-20261227102030.bak.db").read_bytes() == b"someone's file"
    assert (home / "app.v1-20261227102030-2.bak.db").read_bytes() == b"someone's file"
    assert dump(home / "app.v1-20261227102030-3.bak.db") == dump(original)


def test_a_lost_row_stops_the_upgrade(home, original, monkeypatch):
    """Rows that replace each other: every statement works, and only the counts can tell."""
    with monkeypatch.context() as patch:
        patch.setattr(database, "new_public_id", lambda: "same")
        patch.setattr(database, "_CAMPAIGNS", database._CAMPAIGNS.replace("NOT NULL UNIQUE", "NOT NULL UNIQUE ON CONFLICT REPLACE"))
        with pytest.raises(StoreError, match="row counts differ.*'campaigns': 4.*'campaigns': 1"):
            AppStore(home)
    assert dump(home / "app.db") == dump(original) and len(backups(home)) == 1
    assert AppStore(home).schema_version() == 2                             # nothing is stuck


def test_an_error_half_way_changes_nothing(home, original, monkeypatch):
    monkeypatch.setattr(database, "new_public_id", lambda: "same")          # breaks UNIQUE at the second row
    with pytest.raises(StoreError, match="cannot use"):
        AppStore(home)
    assert dump(home / "app.db") == dump(original)


def test_no_backup_no_upgrade(home, original, monkeypatch):
    def full(self, version):
        raise OSError("disk full")
    monkeypatch.setattr(AppStore, "_backup", full)
    with pytest.raises(StoreError, match="disk full"):
        AppStore(home)
    assert dump(home / "app.db") == dump(original)


def test_programs_that_open_it_together_upgrade_it_once(home):
    assert sorted(together(6, lambda i: AppStore(home).schema_version())) == [2] * 6
    assert len(backups(home)) == 1


def test_a_new_file_needs_no_backup(tmp_path):
    AppStore(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["app.db"]


# ---------- one job at a time -------------------------------------------------------------------
def together(n: int, work) -> list:
    """work(0..n-1) in n threads that start at the same moment; an exception is returned as a result."""
    gate, out = threading.Barrier(n), [None] * n

    def run(i: int) -> None:
        gate.wait()
        try:
            out[i] = work(i)
        except Exception as exc:  # noqa: BLE001
            out[i] = exc
    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    return out


@pytest.fixture
def store(tmp_path):
    store = AppStore(tmp_path)
    store.add_company("a", "Alder")
    store.add_company("b", "Birch")
    return store


def start(store: AppStore, public_id: str, company: str | None = None) -> None:
    store.start_campaign(public_id, company, "request", Path("outputs/api/x"), [], AT)


def test_only_one_of_many_simultaneous_jobs_gets_the_slot(store, tmp_path):
    for n in range(5):
        def job(i: int) -> str:
            mine = AppStore(tmp_path)                 # its own object, as another process would have
            if i % 2:
                mine.start_ingest("ab"[i % 4 // 2])
                return "ingest"
            start(mine, f"run{n}-{i}", None)
            return f"run{n}-{i}"
        out = together(8, job)
        won = [x for x in out if isinstance(x, str)]
        assert len(won) == 1 and sum(isinstance(x, SlotBusy) for x in out) == 7, out
        running = [c for c in store.campaigns(None) if c.status == "running"]
        ingests = [i for i in map(store.ingest, "ab") if i is not None and i.status == "running"]
        assert len(running) + len(ingests) == 1       # the losers left no row
        slot = store.slot()
        if slot.kind == "campaign":
            store.finish_campaign(slot.ref, "done", None, AT)
        else:
            store.finish_ingest(slot.ref, "done", None, [])
        assert store.slot() is None


def test_a_busy_slot_says_what_is_running_and_names_no_company(store):
    start(store, "one", "a")
    with pytest.raises(SlotBusy, match="^a campaign is already running; try again when it finishes$"):
        store.start_ingest("b")
    assert store.ingest("b") is None
    store.finish_campaign("another", "done", None, AT)       # only its own job frees the slot
    assert store.slot().ref == "one"
    store.finish_campaign("one", "failed", "no key", AT)
    store.start_ingest("b")
    with pytest.raises(SlotBusy, match="index is being built"):
        start(store, "two")
    assert store.campaign("two") is None
    assert (store.campaign("one").status, store.campaign("one").error) == ("failed", "no key")


def test_after_a_restart_only_the_apis_own_jobs_are_interrupted(store):
    cli = store.add_campaign("a", "from the command line", Path("x"))
    start(store, "old")
    store.finish_campaign("old", "done", None, AT)
    start(store, "mine", "a")
    assert store.interrupt_api_jobs() == 1 and store.slot() is None
    mine = store.campaign("mine")
    assert mine.status == "interrupted" and mine.finished_at == mine.updated_at != AT       # the restart
    assert store.campaign("old").finished_at == AT           # a finished campaign keeps its own time
    assert "Start it again" in store.campaign("mine").error and store.campaign("old").status == "done"
    assert [c.status for c in store.campaigns("a") if c.id == cli] == ["running"]
    store.start_ingest("b")
    assert store.interrupt_api_jobs() == 1
    job = store.ingest("b")
    assert job.status == "interrupted" and job.finished_at and job.finished_at >= job.started_at
    assert store.interrupt_api_jobs() == 0 and store.ingest("b") == job
    assert [c.finished_at for c in store.campaigns("a") if c.id == cli] == [None]


def test_the_default_campaigns_and_each_companys_are_separate_lists(store):
    for name, company in (("d", None), ("e", "a"), ("f", "b")):
        start(store, name, company)
        store.finish_campaign(name, "done", None, AT)
    assert [[c.public_id for c in store.campaigns(x)] for x in (None, "a", "b")] == [["d"], ["e"], ["f"]]
