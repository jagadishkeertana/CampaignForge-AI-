"""docs/PILLAR7_TRACEABILITY.md must map every Pillar 7 requirement to code and tests that exist."""
import ast
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "PILLAR7_TRACEABILITY.md"
REF = re.compile(r"(tests/[\w/]+\.py)::(\w+)")
CODE = re.compile(r"((?:campaignforge|ui|scripts)/[\w/]+\.py|Dockerfile|\.dockerignore|docker-compose\.yml)")
DOCKER_STATUS = "NOT VERIFIED (build planned after live testing)"
STATUSES = {"verified offline", "needs live check", DOCKER_STATUS}
LIVE = re.compile(r"verified live \((\d{4}-\d{2}-\d{2})\)")  # a dated live run, explained in the doc


def rows():
    out = []
    for line in DOC.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0].isdigit():
            number, clause, code, tests, status = cells
            out.append((int(number), clause, CODE.findall(code), REF.findall(tests), status))
    return out


def test_table_covers_every_pillar7_requirement():
    found = rows()
    assert [n for n, *_ in found] == list(range(1, len(found) + 1))
    text = " ".join(clause.casefold() for _, clause, *_ in found)
    for words in ("creative director interprets the brief", "typed shared state", "tool/api failures",
                  "permanent failure", "assembles the kit",
                  "competitors", "audience pain points", "platform trends",
                  "linkedin post", "instagram caption + carousel", "youtube script", "brand rag with citations",
                  "image prompts", "image generation api", "pillow overlay", "platform-sized banners",
                  "14-day calendar", "budget split", "audits every asset", "queues only approved",
                  "fastapi", "live agent progress", "streamlit", "side by side",
                  "banners/, copy_deck.md, schedule.csv", "dockerfile builds and runs",
                  "short links", "campaignforge_images is read from .env", "empty headline",
                  "flux provider returns a real image", "full run with flux banners"):
        assert words in text, words


def test_every_row_names_existing_code_and_existing_tests():
    defined: dict[str, set[str]] = {}
    for number, clause, code, refs, status in rows():
        live = LIVE.fullmatch(status)
        assert status in STATUSES or live, f"row {number}: unknown status {status!r}"
        if live:
            date.fromisoformat(live.group(1))  # a real date, not a placeholder
        assert code, f"row {number} ({clause}) names no code"
        for path in code:
            assert (ROOT / path).is_file(), f"row {number}: {path} does not exist"
        assert refs, f"row {number} ({clause}) has no tests"
        for path, name in refs:
            if path not in defined:
                tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
                defined[path] = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            assert name in defined[path], f"row {number}: {path}::{name} does not exist"


def docker_problem(number: int, status: str, doc: str) -> str | None:
    """Why a Docker row may not have this status. It may say NOT VERIFIED, or name a dated live run
    whose evidence entry has the date, the build and a container check without failures."""
    if status == DOCKER_STATUS:
        return None
    live = LIVE.fullmatch(status)
    if live is None:
        return f"row {number} claims Docker is {status!r}"
    entries = re.split(r"^- ", doc.split("## Live evidence", 1)[-1].split("\n## ", 1)[0], flags=re.MULTILINE)
    entry = " ".join(next((e for e in entries if e.startswith(f"Row {number},")), "").split())
    missing = [w for w in (live.group(1), "docker build", "check_docker.py") if w not in entry]
    if not re.search(r"\b[1-9]\d* passed, 0 failed\b", entry):
        missing.append("N passed, 0 failed")
    return f"row {number}: evidence lacks {missing}" if missing else None


def test_docker_is_not_claimed_verified_without_a_run():
    text = DOC.read_text(encoding="utf-8")
    docker = [r for r in rows() if "dockerfile builds and runs" in r[1].casefold()]
    assert len(docker) == 1
    for number, clause, code, _, status in rows():
        if any(c in ("Dockerfile", ".dockerignore", "docker-compose.yml") for c in code):
            assert docker_problem(number, status, text) is None


def test_docker_claims_without_full_evidence_are_refused():
    live = "verified live (2026-12-22)"
    good = '## Live evidence\n\n- Row 25, Docker (2026-12-22): `docker build`, check_docker.py: "14 passed, 0 failed"\n'
    assert docker_problem(25, live, good) is None and docker_problem(25, DOCKER_STATUS, "") is None
    assert docker_problem(25, "verified offline", good)
    assert docker_problem(25, "verified live (2026-12-23)", good)
    for bad in ("", good.replace("Row 25", "Row 26"), good.replace("docker build", "read the file"),
                good.replace("0 failed", "1 failed"), good.replace("14 passed", "0 passed")):
        assert docker_problem(25, live, bad), bad


def test_live_rows_have_evidence_in_the_doc():
    text = DOC.read_text(encoding="utf-8")
    live = [(n, s) for n, _, _, _, s in rows() if LIVE.fullmatch(s)]
    assert live, "no live evidence listed"
    for number, _ in live:
        assert f"Row {number}," in text.split("## Live evidence", 1)[1], f"row {number}: no evidence entry"
