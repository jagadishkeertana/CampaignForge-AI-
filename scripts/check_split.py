"""Does the scheduled spend follow the split the request states? Reads a benchmark folder only:
no LLM call, no key, no change to any file.

    .venv\\Scripts\\python scripts\\check_split.py outputs\\v3

For every scenario with expect_top_platform (campaignforge/evals/scenarios), applies the eval
metric split_follows_request (evals/metrics.check_split) to each run's schedule.csv, and prints
the scheduled shares beside the blueprint's channel_split and the recorded split method.
Runs are found as outputs\\check_fixes.py finds them: results.jsonl (the last record per run).
Exit codes: 0 done (whatever the result), 2 the folder has no results.jsonl.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from campaignforge.evals.metrics import check_split, read_schedule, spend_shares  # noqa: E402
from campaignforge.evals.schema import load_scenarios                           # noqa: E402


def runs(folder: Path) -> list[tuple[str, str, int, Path]]:
    """(scenario, mode, repeat, run folder): the last record per run in results.jsonl."""
    last: dict[tuple[str, str, int], dict] = {}
    for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            last[(r["scenario"], r["mode"], r["repeat"])] = r
    out = []
    for (scenario, mode, repeat), r in sorted(last.items()):
        path = Path(r["run_dir"].replace("\\", "/"))
        out.append((scenario, mode, repeat, path if path.is_absolute() else ROOT / path))
    return out


def shares_text(shares: dict[str, float]) -> str:
    return " / ".join(f"{p} {v:.1f}%" for p, v in sorted(shares.items(), key=lambda kv: -kv[1])) or "-"


def main(argv: list[str]) -> int:
    folder = Path(argv[1]) if len(argv) > 1 else ROOT / "outputs" / "v3"
    folder = folder if folder.is_absolute() else ROOT / folder
    if not (folder / "results.jsonl").is_file():
        print(f"no results.jsonl in {folder}")
        return 2
    wanted = {s.id: s.expect_top_platform.value for s in load_scenarios() if s.expect_top_platform is not None}
    passed = total = 0
    print(f"split_follows_request in {folder.name} (scenarios: {', '.join(f'{k} -> {v}' for k, v in wanted.items())})")
    for scenario, mode, repeat, run_dir in runs(folder):
        if scenario not in wanted:
            continue
        total += 1
        schedule = run_dir / "schedule.csv"
        rows = read_schedule(schedule) if schedule.is_file() else None
        problems = check_split(rows, wanted[scenario])
        passed += not problems
        state_path = run_dir / "state.json"
        blueprint, method = "-", "-"
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            split = (state.get("blueprint") or {}).get("channel_split") or {}
            blueprint = shares_text({k.removesuffix("_pct"): float(v) for k, v in split.items()})
            method = ((state.get("budget") or {}).get("split_method") or "-")[:60]
        print(f"{'PASS' if not problems else 'FAIL'}  {scenario:20} {mode:6} r{repeat}  "
              f"schedule {shares_text(spend_shares(rows or []))}  | blueprint {blueprint}  | {method}")
    print(f"{passed}/{total} runs follow the request's split")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
