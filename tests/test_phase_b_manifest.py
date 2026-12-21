"""Phase B fix 7: the eval manifest records which files were uncommitted and a hash of the code.

v3 evidence: 73 of 180 runs carry dirty=True with commit 5e1f5e0 and nothing else, so Phase A
had to prove from mtimes and diffs that campaignforge was unchanged. Recording only, no scoring.
"""
from __future__ import annotations

import json
from pathlib import Path

from campaignforge.evals import run as runner
from campaignforge.evals.run import PACKAGE_DIR, changed_files, code_info, folder_hash, write_manifest


class Done:
    def __init__(self, out, code=0):
        self.stdout, self.returncode = out, code


def test_changed_files_lists_modified_untracked_and_renamed_paths():
    calls = []

    def fake(args, **kw):
        calls.append((args, kw))
        return Done(" M campaignforge/studio/critic.py\n?? tests/test_new.py\n"
                    "R  old/name.py -> new/name.py\nA  \"docs/with space.md\"\n")

    assert changed_files(fake) == ["campaignforge/studio/critic.py", "docs/with space.md", "new/name.py",
                                   "tests/test_new.py"]
    args, kw = calls[0]
    assert args[:3] == ["git", "status", "--porcelain"] and not kw.get("shell")   # argument list, no shell
    assert changed_files(lambda a, **k: Done("")) == []


def test_changed_files_is_none_without_git():
    def broken(args, **kw):
        raise FileNotFoundError("git not installed")
    assert changed_files(broken) is None
    assert changed_files(lambda a, **k: Done("", 128)) is None


def test_folder_hash_changes_with_content_and_ignores_bytecode(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    first = folder_hash(tmp_path / "pkg")
    assert len(first) == 64 and folder_hash(tmp_path / "pkg") == first           # stable
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "__pycache__" / "a.cpython-311.pyc").write_bytes(b"\x00junk")
    (tmp_path / "pkg" / "b.pyc").write_bytes(b"junk")
    assert folder_hash(tmp_path / "pkg") == first                                # bytecode ignored
    (tmp_path / "pkg" / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert folder_hash(tmp_path / "pkg") != first                                # content counts
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "a.py").rename(tmp_path / "pkg" / "c.py")
    assert folder_hash(tmp_path / "pkg") != first                                # names count


def test_manifest_records_files_and_hash_next_to_commit(tmp_path):
    write_manifest(tmp_path, {"modes": ["single"]}, git=lambda: {"commit": "abc123", "dirty": True},
                   code=lambda: {"changed_files": ["campaignforge/x.py"], "campaignforge_sha256": "f" * 64})
    entry = json.loads((tmp_path / "manifest.jsonl").read_text(encoding="utf-8"))
    assert entry["commit"] == "abc123" and entry["dirty"] is True and entry["modes"] == ["single"]
    assert entry["changed_files"] == ["campaignforge/x.py"] and entry["campaignforge_sha256"] == "f" * 64


def test_code_info_hashes_the_real_package_folder():
    info = code_info(lambda a, **k: Done(" M campaignforge/evals/run.py\n"))
    assert PACKAGE_DIR.name == "campaignforge" and (PACKAGE_DIR / "evals" / "run.py").is_file()
    assert info == {"changed_files": ["campaignforge/evals/run.py"], "campaignforge_sha256": folder_hash()}


def test_scoring_does_not_read_the_new_fields():
    """Fix 7 is recording only: no scoring or report module mentions the new keys."""
    root = Path(runner.__file__).resolve().parent
    for name in ("metrics.py", "judge.py", "report.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "changed_files" not in text and "campaignforge_sha256" not in text, name
