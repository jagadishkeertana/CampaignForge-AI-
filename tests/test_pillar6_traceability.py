"""docs/PILLAR6_TRACEABILITY.md must map every requirement, Pillar 6 clause and Phase B fault to
tests that exist, and cite only docs/BENCHMARK.md sections that exist."""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "PILLAR6_TRACEABILITY.md"
BENCHMARK = ROOT / "docs" / "BENCHMARK.md"
REF = re.compile(r"(tests/[\w/]+\.py)::(\w+)")
SECTION = re.compile(r"§ ([A-Za-z][A-Za-z -]*?)(?=:|;|,|$| \()")   # every § in an evidence cell is BENCHMARK.md
ROW_ID = re.compile(r"^([RPF])(\d+)$")


def rows():
    out = []
    for line in DOC.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and ROW_ID.match(cells[0]):
            out.append(cells)
    return out


def test_ids_are_complete_and_in_order():
    ids: dict[str, list[int]] = {}
    for cells in rows():
        kind, number = ROW_ID.match(cells[0]).groups()
        ids.setdefault(kind, []).append(int(number))
    assert ids["R"] == list(range(1, 7))                       # the six product requirements
    for kind in "PF":
        assert ids[kind] == list(range(1, len(ids[kind]) + 1)), kind


def test_spec_clauses_are_all_present():
    text = " ".join(f"{c[1]} {c[2]}".casefold() for c in rows())
    for words in ("25-30 scenarios", "4 categories", "image dimensions", "character limits", "budget maths",
                  "copy quality", "cta strength", "zero hallucinated claims", "brand compliance",
                  "spec accuracy", "latency", "cost", "research", "cited copy", "banners", "queued posts",
                  "503", "429", "timeout", "401", "invalid json", "extra fields", "truncated", "split not 100",
                  "out of range", "corrupt pdf", "rag index", "state.json", "results.jsonl", "schedule.csv",
                  "image provider"):
        assert words in text, words


def test_every_row_has_tests_and_every_test_exists():
    defined: dict[str, set[str]] = {}
    for cells in rows():
        refs = REF.findall(cells[3])
        assert refs, f"{cells[0]} has no tests"
        for path, name in refs:
            if path not in defined:
                tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
                defined[path] = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            assert name in defined[path], f"{cells[0]}: {path}::{name} does not exist"


def test_evidence_cites_only_benchmark_sections_that_exist():
    headings = {line[3:].strip() for line in BENCHMARK.read_text(encoding="utf-8").splitlines()
                if line.startswith("## ")}
    headings |= {h.split(" (")[0] for h in headings}           # "Notes" for "Notes (generated from the data)"
    cited = [(cells[0], s.strip()) for cells in rows() for s in SECTION.findall(cells[4])]
    assert cited
    for row_id, section in cited:
        assert section in headings, f"{row_id}: BENCHMARK.md has no section {section!r}"


def test_known_gaps_name_the_benchmark_findings_and_every_bug_xfail():
    text = DOC.read_text(encoding="utf-8")
    gaps = text.split("## Known gaps", 1)[1]
    for words in ("Leaders can achieve complete visibility over projects.", "trap-salesforce", "CTA score is 1",
                  "0/8 single vs 3/8 loop", "Self-grading bias", "Placeholder banners"):
        assert words in gaps, words
    bugs = set()
    for path in (ROOT / "tests").glob("test_*.py"):
        source = path.read_text(encoding="utf-8")
        for match in re.finditer(r'xfail\(strict=True, reason="BUG:.*?\ndef (\w+)', source, re.S):
            bugs.add(match.group(1))
    assert all(name in gaps for name in bugs), bugs - {n for n in bugs if n in gaps}
    # The four Phase B BUG xfails were fixed after the benchmark commit: Known gaps must say so
    # and name each test, which now runs as a normal test.
    fixed = ("test_auth_error_is_not_retried_by_the_graph",
             "test_studio_cli_rejects_an_infinite_budget_before_any_llm_call",
             "test_evals_run_with_a_missing_docs_folder_stops_before_any_llm_call",
             "test_rejudge_survives_a_corrupt_state_json")
    for name in fixed:
        assert name in gaps and name not in bugs, name
    assert gaps.count("fixed after the benchmark commit") >= len(fixed)
    assert "code_snapshot_pre_fixes.zip" in text and "8f4e841" in text
