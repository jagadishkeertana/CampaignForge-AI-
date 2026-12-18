"""python -m campaignforge.evals run|report|rejudge|judge-check|list

  run          --modes single,loop --repeats 3 --scenarios all|ids|category --out outputs\\eval1
               [--sleep 4] [--judge/--no-judge] [--judge-provider gemini|anthropic] [--retry-errors]
  report       --in outputs\\eval1 [--md docs\\BENCHMARK.md] [--csv outputs\\eval1\\benchmark.csv]
  rejudge      --in outputs\\eval1 [--judge-provider gemini|anthropic] [--sleep 4]
               judge again only the runs whose judge is missing, pending or failed, from their
               saved state.json (no writer or critic calls)
  judge-check  [--judge-provider gemini|anthropic] [--sleep 4]
               the judge on 8 hand-written assets with expected score bands (8 LLM calls)
  list         the golden scenarios with their category

Rerunning the same `run` command resumes: finished runs are skipped, degraded runs are redone
(at most twice more). Temporary rate limits wait 60/120/300/600 s; a daily quota or 30 minutes
of continuous failures stops with "quota reached" (exit code 3). A key or request the provider
rejects (400/401/403/404) stops at once with exit code 4 and records nothing. Before any LLM
call, `run` checks the brand PDFs, the RAG index and the API key (exit code 2 on a problem).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from campaignforge.evals.run import (MODES, LiveExecutor, LiveJudge, StartupError, rejudge_suite, run_suite,
                                     startup_check, write_manifest)
from campaignforge.evals.schema import ScenarioError, load_scenarios, select
from campaignforge.llm.factory import PROVIDERS

EXIT = {"complete": 0, "quota": 3, "rejected": 4, "interrupted": 130}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m campaignforge.evals", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the golden suite (resumable)")
    run.add_argument("--modes", default="single,loop", help="comma-separated: single, loop")
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--scenarios", default="all", help="all, a category, or comma-separated ids/categories")
    run.add_argument("--out", type=Path, default=Path("outputs/eval1"))
    run.add_argument("--sleep", type=float, default=4.0, help="seconds between runs (free-tier rate limits)")
    run.add_argument("--judge", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--judge-provider", choices=PROVIDERS, default=None, help="default: the run's provider")
    run.add_argument("--provider", choices=PROVIDERS, default=None)
    run.add_argument("--retry-errors", action="store_true", help="redo runs recorded with status error")
    run.add_argument("--docs", type=Path, default=Path("data/brand_docs"))
    run.add_argument("--rag-index", type=Path, default=Path("outputs/rag/index.npz"))
    run.add_argument("--scenario-dir", type=Path, default=None)
    report = sub.add_parser("report", help="write docs/BENCHMARK.md and benchmark.csv")
    report.add_argument("--in", dest="in_dir", type=Path, default=Path("outputs/eval1"))
    report.add_argument("--md", type=Path, default=Path("docs/BENCHMARK.md"))
    report.add_argument("--csv", type=Path, default=None)
    rj = sub.add_parser("rejudge", help="judge again the runs whose judge is missing, pending or failed")
    rj.add_argument("--in", "--out", dest="in_dir", type=Path, default=Path("outputs/eval1"))
    rj.add_argument("--judge-provider", choices=PROVIDERS, default=None, help="default: DEFAULT_PROVIDER")
    rj.add_argument("--sleep", type=float, default=4.0)
    jc = sub.add_parser("judge-check", help="the judge on 8 hand-written assets with expected bands")
    jc.add_argument("--judge-provider", choices=PROVIDERS, default=None, help="default: DEFAULT_PROVIDER")
    jc.add_argument("--sleep", type=float, default=4.0)
    lst = sub.add_parser("list", help="list the golden scenarios")
    lst.add_argument("--scenario-dir", type=Path, default=None)
    return parser.parse_args(argv)


def _scenarios(folder: Path | None):
    return load_scenarios(folder) if folder else load_scenarios()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        # line buffering: progress shows up at once when the output goes to a file or a pipe
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    try:
        if args.command == "list":
            for s in _scenarios(args.scenario_dir):
                extra = " research" if s.research else ""
                print(f"{s.id:<24} {s.category:<19} {', '.join(p.value for p in s.expected_platforms) or '-'}{extra}")
            return 0
        if args.command == "report":
            from campaignforge.evals.report import write_report
            text = write_report(args.in_dir, args.md, args.csv)
            print(text)
            print(f"Wrote {args.md} and {args.csv or args.in_dir / 'benchmark.csv'}")
            return 0
        if args.command == "rejudge":
            return rejudge(args)
        if args.command == "judge-check":
            return judge_check(args)
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        if not modes or any(m not in MODES for m in modes):
            print(f"Error: --modes must list {', '.join(MODES)}", file=sys.stderr)
            return 2
        if args.repeats < 1:
            print("Error: --repeats must be at least 1", file=sys.stderr)
            return 2
        scenarios = select(_scenarios(args.scenario_dir), args.scenarios)
        startup_check(args.docs, args.rag_index,
                      [args.provider] + ([args.judge_provider or args.provider] if args.judge else []))
    except (ScenarioError, FileNotFoundError, StartupError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    try:
        executor = LiveExecutor(provider_name=args.provider, judge_enabled=args.judge,
                                judge_provider=args.judge_provider, docs_dir=args.docs, rag_index=args.rag_index)
    except Exception as exc:  # noqa: BLE001 - config / key / index problems: one line
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Model: {executor.provider.name} / {executor.provider.model}; judge: {executor.judge_label or 'off'}")
    print(f"{len(scenarios)} scenario(s) x {len(modes)} mode(s) x {args.repeats} repeat(s) -> {args.out}")
    write_manifest(args.out, {"command": "run", "modes": modes, "repeats": args.repeats,
                              "scenarios": [s.id for s in scenarios],
                              "model": f"{executor.provider.name}/{executor.provider.model}",
                              "judge": executor.judge_label or None})
    result = run_suite(scenarios, modes, args.repeats, args.out, executor, sleep_s=args.sleep,
                       retry_errors=args.retry_errors)
    print(f"\n{result.status}: {result.recorded} run(s) recorded this time, {result.skipped} skipped "
          f"(already done), {result.errors} error(s), {result.degraded} degraded, "
          f"{result.pending_judges} judge(s) pending.")
    if result.waits:
        print(f"Rate-limit waits: {len(result.waits)}, {sum(w for w, _ in result.waits):g}s in total.")
    if result.degraded:
        print("Degraded runs are redone (at most twice more) when you rerun the same command.")
    if result.pending_judges:
        print(f"Fill pending judges: python -m campaignforge.evals rejudge --in {args.out}")
    print(f"Next: python -m campaignforge.evals report --in {args.out}")
    return EXIT[result.status]


def rejudge(args: argparse.Namespace) -> int:
    if not (args.in_dir / "results.jsonl").is_file():
        print(f"Error: no results.jsonl in {args.in_dir}", file=sys.stderr)
        return 2
    try:
        judge_fn = LiveJudge(judge_provider=args.judge_provider)
    except Exception as exc:  # noqa: BLE001 - config / key problems: one line
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Judge: {judge_fn.label}")
    write_manifest(args.in_dir, {"command": "rejudge", "judge": judge_fn.label})
    result = rejudge_suite(args.in_dir, judge_fn, sleep_s=args.sleep)
    print(f"\n{result.status}: {result.judged} of {result.candidates} run(s) judged, "
          f"{result.still_failed} still without a score"
          + (f" ({result.bad_state} with a missing or corrupt state.json)." if result.bad_state else "."))
    return EXIT[result.status]


def judge_check(args: argparse.Namespace) -> int:
    from campaignforge.evals.judge_check import render, run_judge_check
    try:
        live = LiveJudge(judge_provider=args.judge_provider)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Judge: {live.label}")
    results = run_judge_check(live.client, provider=live.label, sleep_s=args.sleep)
    print(render(results))
    return 0
