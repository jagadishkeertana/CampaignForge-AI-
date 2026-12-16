"""docs/PILLAR5_TRACEABILITY.md must map every Pillar 5 clause to tests that exist."""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "PILLAR5_TRACEABILITY.md"
REF = re.compile(r"(tests/[\w/]+\.py)::(\w+)")


def rows():
    out = []
    for line in DOC.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0].isdigit():
            out.append((int(cells[0]), cells[1], REF.findall(cells[2])))
    return out


def test_table_covers_the_spec_clauses():
    found = rows()
    assert [n for n, _, _ in found] == list(range(1, len(found) + 1))
    text = " ".join(clause.casefold() for _, clause, _ in found)
    for words in ("plan -> create -> critique -> revise", "campaign planner", "thought-leadership post",
                  "carousel", "30-second ad script", "thumbnail", "image prompts", "brand memory",
                  "rag documents", "tone", "character limits", "visual-text alignment",
                  "factual accuracy", "< 8/10", "only the weak assets"):
        assert words in text, words


def test_every_clause_has_tests_and_every_test_exists():
    defined: dict[str, set[str]] = {}
    for number, clause, refs in rows():
        assert refs, f"clause {number} ({clause}) has no tests"
        for path, name in refs:
            if path not in defined:
                tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
                defined[path] = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            assert name in defined[path], f"clause {number}: {path}::{name} does not exist"
