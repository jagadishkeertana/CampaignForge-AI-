"""Long-term brand memory: typed rules in SQLite, kept across sessions.

Why SQLite: one local file, transactions (two runs cannot half-write a rule), queryable
history, already used by the publish queue, and no server or extra dependency.
Rules are never hard-deleted by `forget`: they become inactive, so history shows who
changed what and when (an audit trail a brand team expects).
"""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .rules import MULTI_VALUE, BrandRule, StoredRule

DEFAULT_PATH = Path("outputs/memory/brand_memory.db")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL,
    platform TEXT NOT NULL,
    value TEXT NOT NULL,
    statement TEXT NOT NULL,
    created_at TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    replaced_by INTEGER
);
CREATE INDEX IF NOT EXISTS rules_active ON rules (active, key, platform);
"""


class MemoryError_(RuntimeError):
    """The memory store cannot be read or written."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BrandMemory:
    def __init__(self, path: Path = DEFAULT_PATH, now: Callable[[], str] = _now) -> None:
        self.path, self._now = Path(path), now

    def _run(self, work: Callable[[sqlite3.Connection], Any], write: bool = False) -> Any:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
            try:
                db.row_factory = sqlite3.Row
                db.executescript(_SCHEMA)
                if write:
                    db.execute("BEGIN IMMEDIATE")  # lock before check-then-write
                    try:
                        result = work(db)
                        db.execute("COMMIT")
                        return result
                    except BaseException:
                        db.execute("ROLLBACK")
                        raise
                return work(db)
            finally:
                db.close()
        except sqlite3.Error as exc:
            raise MemoryError_(f"brand memory problem ({type(exc).__name__}: {exc})") from exc

    @staticmethod
    def _row(row: sqlite3.Row) -> StoredRule:
        return StoredRule(id=row["id"], key=row["key"], platform=row["platform"],
                          value=json.loads(row["value"]), statement=row["statement"],
                          created_at=row["created_at"], active=bool(row["active"]),
                          replaced_by=row["replaced_by"])

    def remember(self, rule: BrandRule) -> tuple[StoredRule, list[StoredRule]]:
        """Save a rule. Returns (the active rule, rules it replaced). Same value = no-op."""
        rule = BrandRule.model_validate(rule.model_dump())  # re-validate, normalise

        def work(db: sqlite3.Connection):
            same = db.execute(
                "SELECT * FROM rules WHERE active=1 AND key=? AND platform=?",
                (rule.key, rule.platform)).fetchall()
            current = [self._row(r) for r in same]
            for old in current:
                if old.value == rule.value:
                    return old, []  # already remembered
            replaced = [] if rule.key in MULTI_VALUE else current
            cur = db.execute(
                "INSERT INTO rules (key, platform, value, statement, created_at) VALUES (?,?,?,?,?)",
                (rule.key, rule.platform, json.dumps(rule.value), rule.statement, self._now()))
            new_id = cur.lastrowid
            for old in replaced:
                db.execute("UPDATE rules SET active=0, replaced_by=? WHERE id=?", (new_id, old.id))
            row = db.execute("SELECT * FROM rules WHERE id=?", (new_id,)).fetchone()
            return self._row(row), replaced

        return self._run(work, write=True)

    def active(self) -> list[StoredRule]:
        return self._run(lambda db: [self._row(r) for r in db.execute(
            "SELECT * FROM rules WHERE active=1 ORDER BY id")])

    def history(self) -> list[StoredRule]:
        return self._run(lambda db: [self._row(r) for r in db.execute(
            "SELECT * FROM rules ORDER BY id")])

    def forget(self, rule_id: int) -> StoredRule:
        def work(db: sqlite3.Connection):
            row = db.execute("SELECT * FROM rules WHERE id=?", (rule_id,)).fetchone()
            if row is None:
                raise KeyError(f"no rule with id {rule_id}")
            if not row["active"]:
                raise KeyError(f"rule {rule_id} is already inactive")
            db.execute("UPDATE rules SET active=0 WHERE id=?", (rule_id,))
            return self._row(row)

        return self._run(work, write=True)
