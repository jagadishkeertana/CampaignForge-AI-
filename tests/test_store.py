"""outputs/app.db: schema, versions, and rows that are only found through their company."""
from __future__ import annotations

import ast
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from campaignforge.store import SCHEMA_VERSION, AppStore, CompanyPaths, StoreError, company_of, valid_company_id

DOC = {"file_name": "a.pdf", "doc_name": "A", "doc_type": "facts", "pages": 1, "sha256": "x"}


@pytest.fixture
def store(tmp_path):
    store = AppStore(tmp_path)
    store.add_company("a", "Alder")
    store.add_company("b", "Birch")
    return store


def test_opening_twice_keeps_the_rows_and_one_version(store, tmp_path):
    store.add_document("a", **DOC)
    again = AppStore(tmp_path)
    assert [c.id for c in again.companies()] == ["a", "b"] and len(again.documents("a")) == 1
    assert again.schema_version() == SCHEMA_VERSION
    with closing(sqlite3.connect(tmp_path / "app.db")) as db:
        assert db.execute("SELECT COUNT(*) FROM schema_version").fetchone() == (1,)


def test_a_newer_database_is_refused_and_left_alone(store, tmp_path):
    with closing(sqlite3.connect(tmp_path / "app.db")) as db, db:
        db.execute("INSERT INTO schema_version VALUES (99, 'later')")
    with pytest.raises(StoreError, match="schema version 99"):
        AppStore(tmp_path)


@pytest.mark.parametrize("spoil", [lambda p: p.mkdir(), lambda p: p.write_bytes(b"not a database" * 100)])
def test_an_unusable_file_is_one_clear_error(tmp_path, spoil):
    spoil(tmp_path / "app.db")
    with pytest.raises(StoreError, match="cannot use"):
        AppStore(tmp_path)


def test_documents_and_campaigns_belong_to_one_company(store):
    doc = store.add_document("a", **DOC)
    store.add_document("b", **DOC)                       # the same file in another company is fine
    run = store.add_campaign("a", "request", Path("outputs") / "x")
    store.remove_document("b", doc.id)                    # a's number, asked for as b
    assert len(store.documents("a")) == len(store.documents("b")) == 1
    with pytest.raises(StoreError):
        store.set_campaign_status("b", run, "done")
    assert [c.status for c in store.campaigns("a")] == ["running"] and store.campaigns("b") == []
    store.set_campaign_status("a", run, "partial")
    assert [(c.status, c.output_dir) for c in store.campaigns("a")] == [("partial", "outputs/x")]


@pytest.mark.parametrize("change", [{"sha256": "x"}, {"doc_name": "a", "sha256": "y", "file_name": "b.pdf"},
                                    {"file_name": "A.PDF", "sha256": "y", "doc_name": "B"},
                                    {"doc_type": "secret", "sha256": "y", "doc_name": "B", "file_name": "b.pdf"}])
def test_the_database_itself_refuses_duplicates_and_unknown_types(store, change):
    store.add_document("a", **DOC)
    with pytest.raises(StoreError):
        store.add_document("a", **{**DOC, **change})
    assert len(store.documents("a")) == 1


def test_a_document_needs_a_company(store):
    with pytest.raises(StoreError):
        store.add_document("nobody", **DOC)


def test_index_sources_are_replaced(store):
    store.set_index_sources("a", {"a.pdf": "1", "b.pdf": "2"})
    store.set_index_sources("a", {"c.pdf": "3"})
    assert store.index_sources("a") == {"c.pdf": "3"} and store.index_sources("b") == {}


@pytest.mark.parametrize("bad", ["", "..", "../b", "a/b", "a\\b", "A", "con", "lpt1", "-a", "a.b", "a" * 49, "a\n"])
def test_only_a_checked_id_becomes_a_path(bad, tmp_path):
    assert not valid_company_id(bad)
    with pytest.raises(ValueError):
        CompanyPaths(tmp_path, bad)


def test_company_of_a_path(tmp_path):
    assert company_of(tmp_path / "companies" / "a" / "runs" / "x", tmp_path) == "a"
    assert company_of(tmp_path / "companies" / "a" / ".." / "b", tmp_path) == "b"
    assert company_of(tmp_path / "studio", tmp_path) is None and company_of(tmp_path / "companies", tmp_path) is None


def test_only_the_store_names_app_db():
    """The database can only be replaced later if nothing else opens it."""
    package = Path(__file__).resolve().parents[1] / "campaignforge"
    found = [p.relative_to(package).as_posix() for p in package.rglob("*.py")
             if "pillar3_update" not in p.parts and p.parent.name != "store"
             for node in ast.walk(ast.parse(p.read_text("utf-8")))
             if isinstance(node, ast.Constant) and node.value == "app.db"]
    assert found == []
