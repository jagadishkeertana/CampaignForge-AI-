"""Pillar 6 report: results.jsonl -> docs/BENCHMARK.md and <in>/benchmark.csv.

Aggregation: for each mode and metric, the value of each repeat is the mean over that
repeat's runs; the table shows the mean of those repeat values with their min-max, and n (runs
that contributed). With one repeat min = max.

Runs that end in an EXPECTED error (a scenario with expect_error) count only for error_ok; an
unexpected error counts as a failed run in the stability table and is listed in the notes, but
adds nothing to the content means (there is no content to measure).

Degraded runs (a fallback changed the output, see run.py) are counted per mode and excluded
from every quality mean, the stability table and the paired comparison.

Paired comparison: single rK is paired with loop rK of the same scenario, and the pairs are split
by what the loop did. "Loop revised" (the loop rewrote at least once) is where the loop can have
an effect; "loop made 0 rounds" ran the same pipeline as single-shot, so any difference there is
run-to-run noise. The loop's headline effect is the mean (loop - single) over the first group
only. Ties: judge difference under JUDGE_TIE points, brand compliance under COMPLIANCE_TIE.
"""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from campaignforge.evals.metrics import STATE_REASONS, BeforeAfter, StateError, before_after, load_state
from campaignforge.evals.run import RESULTS, RunRecord, latest, load_results

JUDGE_TIE = 0.5          # points out of 10
COMPLIANCE_TIE = 0.01    # share of assets
MODE_LABELS = {"single": "single-shot", "loop": "self-critique loop"}


@dataclass
class Stat:
    mean: float | None
    lo: float | None
    hi: float | None
    n: int

    def show(self, fmt: Callable[[float], str]) -> str:
        if self.mean is None:
            return "n/a"
        spread = "" if self.lo == self.hi else f" ({fmt(self.lo)}-{fmt(self.hi)})"
        return f"{fmt(self.mean)}{spread} n={self.n}"


def content_runs(records: Iterable[RunRecord]) -> list[RunRecord]:
    """Runs with campaign content to measure."""
    return [r for r in records if r.status == "ok" and r.metrics.assets]


def stat(records: list[RunRecord], value: Callable[[RunRecord], float | None]) -> Stat:
    """Mean of per-repeat means, with min-max across repeats."""
    by_repeat: dict[int, list[float]] = defaultdict(list)
    for r in records:
        v = value(r)
        if v is not None:
            by_repeat[r.repeat].append(float(v))
    per_repeat = [statistics.fmean(v) for v in by_repeat.values() if v]
    n = sum(len(v) for v in by_repeat.values())
    if not per_repeat:
        return Stat(None, None, None, 0)
    return Stat(statistics.fmean(per_repeat), min(per_repeat), max(per_repeat), n)


def p50(records: list[RunRecord], value: Callable[[RunRecord], float | None]) -> Stat:
    by_repeat: dict[int, list[float]] = defaultdict(list)
    for r in records:
        v = value(r)
        if v is not None:
            by_repeat[r.repeat].append(float(v))
    per_repeat = [statistics.median(v) for v in by_repeat.values() if v]
    if not per_repeat:
        return Stat(None, None, None, 0)
    return Stat(statistics.fmean(per_repeat), min(per_repeat), max(per_repeat), sum(map(len, by_repeat.values())))


def _judge(r: RunRecord) -> float | None:
    return r.judge.score if r.judge is not None and r.judge.score is not None else None


def _judge_cta(r: RunRecord) -> float | None:
    """The judge's mean cta_strength (0-2) over the run's platforms."""
    if r.judge is None or r.judge.score is None or not r.judge.platforms:
        return None
    return sum(v.cta_strength for v in r.judge.platforms) / len(r.judge.platforms)


def _halluc(r: RunRecord) -> float | None:
    return float(r.judge.hallucinated_claims) if r.judge is not None and r.judge.score is not None else None


PCT = lambda v: f"{v * 100:.0f}%"  # noqa: E731
NUM = lambda v: f"{v:.2f}"  # noqa: E731
SEC = lambda v: f"{v:.0f}s"  # noqa: E731
USD = lambda v: f"${v:.5f}"  # noqa: E731
INT = lambda v: f"{v:.0f}"  # noqa: E731


def _first_failed(r: RunRecord) -> float | None:
    v = r.metrics.first_round_failed
    return None if v is None else float(v)


def count_stat(n: int, total: int) -> Stat:
    """A count, shown with the number of runs it is out of."""
    return Stat(float(n), float(n), float(n), total)


def main_rows(records: list[RunRecord], traps: set[str]) -> list[tuple[str, Stat, Callable]]:
    runs = content_runs(records)
    trap_runs = [r for r in runs if r.scenario in traps]
    degraded = sum(r.status == "degraded" for r in records)
    pending = sum(1 for r in runs if r.judge is None or r.judge.needs_rejudge)
    return [
        ("Spec accuracy", stat(runs, lambda r: r.metrics.spec_accuracy), PCT),
        ("Brand compliance", stat(runs, lambda r: r.metrics.brand_compliance), PCT),
        ("Trap pass rate", stat(trap_runs, lambda r: float(all(a.trap_ok for a in r.metrics.assets))), PCT),
        ("Critic pass rate (assets)", stat(runs, lambda r: r.metrics.critic_pass_rate), PCT),
        ("First-round critic failure rate (loop engages)", stat(runs, _first_failed), PCT),
        ("Judge score /10", stat(runs, _judge), NUM),
        ("Hallucinated claims per run (judge)", stat(runs, _halluc), NUM),
        ("CTA specificity (deterministic, specific CTAs)", stat(runs, lambda r: r.metrics.cta_specificity), PCT),
        ("CTA strength /2 (judge)", stat(runs, _judge_cta), NUM),
        ("Needs-review assets per run", stat(runs, lambda r: r.metrics.needs_review), NUM),
        ("Revision rounds", stat(runs, lambda r: r.metrics.revision_rounds), NUM),
        ("All deterministic checks pass", stat(runs, lambda r: float(r.metrics.all_checks)), PCT),
        ("Latency p50", p50(runs, lambda r: r.latency_s), SEC),
        ("Latency mean", stat(runs, lambda r: r.latency_s), SEC),
        ("LLM calls per campaign", stat(runs, lambda r: r.llm_calls), NUM),
        ("  of which critic", stat(runs, lambda r: r.critic_calls), NUM),
        ("Cost per campaign (writer + critic)", stat(runs, lambda r: r.cost_usd), USD),
        ("Judge calls per run (excluded above)", stat(runs, lambda r: r.judge.calls if r.judge else None), NUM),
        ("Judge cost per run (excluded above)", stat(runs, lambda r: r.judge.cost_usd if r.judge else None), USD),
        ("Degraded runs (excluded above)", count_stat(degraded, len(records)), INT),
        ("Judge pending or failed (no score)", count_stat(pending, len(runs)), INT),
    ]


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _wtl() -> dict[str, int]:
    return {"wins": 0, "ties": 0, "losses": 0}


def pairs(records: list[RunRecord]) -> list[tuple[RunRecord, RunRecord]]:
    """(single rK, loop rK) of the same scenario, both normal runs with content."""
    by = {(r.scenario, r.mode, r.repeat): r for r in content_runs(records)}
    return [(s, by[(sid, "loop", k)]) for (sid, mode, k), s in sorted(by.items())
            if mode == "single" and (sid, "loop", k) in by]


def paired(records: list[RunRecord]) -> dict[str, dict]:
    """Wins / ties / losses and the mean (loop - single) difference, separately for pairs whose
    loop revised at least once ("revised") and pairs whose loop made 0 rounds ("zero")."""
    out = {g: {"pairs": 0, "judge": _wtl(), "brand": _wtl(), "judge_diffs": [], "brand_diffs": []}
           for g in ("revised", "zero")}
    for single, loop in pairs(records):
        group = out["revised" if loop.metrics.revision_rounds >= 1 else "zero"]
        group["pairs"] += 1
        for key, value, tie in (("judge", _judge, JUDGE_TIE),
                                ("brand", lambda r: r.metrics.brand_compliance, COMPLIANCE_TIE)):
            a, b = value(single), value(loop)
            if a is None or b is None:
                continue
            d = b - a
            group[f"{key}_diffs"].append(d)
            group[key]["ties" if abs(d) < tie else ("wins" if d > 0 else "losses")] += 1
    for group in out.values():
        group["judge_effect"] = _mean(group.pop("judge_diffs"))
        group["brand_effect"] = _mean(group.pop("brand_diffs"))
    return out


def within_run(records: list[RunRecord], load: Callable = load_state,
               ) -> tuple[list[tuple[RunRecord, BeforeAfter]], list[str]]:
    """Loop runs that revised: each revised asset's critic score at round 0 and at the end of
    the same run (from its state.json). Returns the rows and the runs whose state was unreadable."""
    rows, missing = [], []
    for r in content_runs(records):
        if r.mode != "loop" or r.metrics.revision_rounds < 1:
            continue
        try:
            state = load(Path(r.run_dir))
        except Exception as exc:  # noqa: BLE001 - a moved or broken folder: say so, keep the report
            missing.append(f"{r.scenario} r{r.repeat}: state.json unreadable ({type(exc).__name__})")
            continue
        if state is None or isinstance(state, StateError):
            why = state.reason if isinstance(state, StateError) else "missing state.json"
            missing.append(f"{r.scenario} r{r.repeat}: state.json unreadable ({why})")
            continue
        rows += [(r, ba) for ba in before_after(state)]
    return rows, missing


def run_ok(r: RunRecord) -> bool:
    """All deterministic checks pass (an expected error counts as passing)."""
    return r.metrics.all_checks


def stability(records: list[RunRecord]) -> dict[tuple[str, str], tuple[int, int]]:
    """(scenario, mode) -> (repeats with all checks passing, repeats)."""
    out: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in records:
        if r.status == "degraded":
            continue
        cell = out[(r.scenario, r.mode)]
        cell[0] += run_ok(r)
        cell[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def flaky(records: list[RunRecord]) -> list[tuple[str, str, int, int]]:
    return sorted((s, m, ok, n) for (s, m), (ok, n) in stability(records).items() if 0 < ok < n)


def failure_counts(records: list[RunRecord]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for r in records:
        for f in dict.fromkeys(r.metrics.failures):
            counts[f] += 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _modes(records: list[RunRecord]) -> list[str]:
    present = {r.mode for r in records}
    return [m for m in ("single", "loop") if m in present]


# ---------- markdown ---------------------------------------------------------------------
def render(records: list[RunRecord], *, source: Path, generated: datetime, traps: set[str],
           categories: dict[str, str]) -> str:
    modes = _modes(records)
    by_mode = {m: [r for r in records if r.mode == m] for m in modes}
    repeats = sorted({r.repeat for r in records})
    scenarios = sorted({r.scenario for r in records})
    lines = ["# Pillar 6 benchmark: single-shot vs self-critique loop", "",
             f"Generated {generated:%Y-%m-%d %H:%M} from `{source}` (`python -m campaignforge.evals report`).",
             f"{len(records)} runs: {len(scenarios)} scenarios x {len(modes)} mode(s) x repeats "
             f"{', '.join(map(str, repeats)) or '-'}. Cells: mean (min-max across repeats) n=runs.", ""]
    if len(repeats) == 1:
        lines += ["**n=1 per mode, reduced free-tier benchmark**: one repeat per scenario and mode, so "
                  "there are no min-max ranges and no flaky detection, and differences between the modes "
                  "are not evidence of an effect.", ""]
    providers = sorted({r.judge.provider for r in records if r.judge and r.judge.provider})
    if providers:
        lines += [f"Judge: {', '.join(providers)}.", ""]
    lines += ["## Main table", "", "| Metric | " + " | ".join(MODE_LABELS[m] for m in modes) + " |",
              "| --- |" + " --- |" * len(modes)]
    rows = {m: main_rows(by_mode[m], traps) for m in modes}
    for i, (name, _, fmt) in enumerate(rows[modes[0]] if modes else []):
        lines.append(f"| {name} | " + " | ".join(rows[m][i][1].show(fmt) for m in modes) + " |")

    pair = paired(records)
    rev, zero = pair["revised"], pair["zero"]

    def effect(g: dict, key: str, fmt: Callable[[float], str]) -> str:
        v = g[f"{key}_effect"]
        return "n/a" if v is None else ("+" if v >= 0 else "") + fmt(v)

    lines += ["", "## Paired comparison (loop rK vs single rK, same scenario)", "",
              f"Ties: judge difference under {JUDGE_TIE} points; brand compliance under {COMPLIANCE_TIE:.0%}. "
              "Only the \"loop revised\" group can show the loop's effect: a loop that made 0 rounds ran the "
              "same pipeline as single-shot, so differences there are noise.", "",
              "| Group | Pairs | Judge W/T/L | Brand W/T/L | Judge effect (loop - single) | Brand effect |",
              "| --- | --- | --- | --- | --- | --- |"]
    for name, g in (("Loop revised at least once", rev), ("Loop made 0 rounds (noise)", zero)):
        lines.append(f"| {name} | {g['pairs']} | {g['judge']['wins']}/{g['judge']['ties']}/{g['judge']['losses']} | "
                     f"{g['brand']['wins']}/{g['brand']['ties']}/{g['brand']['losses']} | "
                     f"{effect(g, 'judge', NUM)} | {effect(g, 'brand', PCT)} |")
    headline = ("n/a: the loop never revised in these runs" if rev["judge_effect"] is None
                else f"{effect(rev, 'judge', NUM)} judge points, {effect(rev, 'brand', PCT)} brand compliance "
                     f"over {rev['pairs']} pair(s)")
    lines += ["", f"Loop headline effect (revised pairs only): {headline}."]

    ba_rows, ba_missing = within_run(records)
    lines += ["", "## Within-run before/after (loop runs that revised)", "",
              "Critic score of each revised asset at round 0 and at the end of the same run (from its "
              "state.json). This is the loop's direct effect on the critic's own scale; it is not an "
              "independent measure (the judge is)."]
    if ba_rows:
        lines += ["", "| Scenario | Repeat | Asset | Round 0 | Final | Change | Critiques |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for r, ba in ba_rows:
            lines.append(f"| {r.scenario} | r{r.repeat} | {ba.platform.value} | "
                         f"{ba.round0_score:g} {'pass' if ba.round0_passed else 'fail'} | "
                         f"{ba.final_score:g} {'pass' if ba.final_passed else 'fail'} | "
                         f"{ba.final_score - ba.round0_score:+g} | {ba.critiques} |")
        fixed = sum(not ba.round0_passed and ba.final_passed for _, ba in ba_rows)
        mean = statistics.fmean(ba.final_score - ba.round0_score for _, ba in ba_rows)
        lines += ["", f"{len(ba_rows)} revised asset(s): {fixed} went from fail to pass; "
                      f"mean critic score change {mean:+.2f}."]
    else:
        lines += ["", "No loop run revised an asset in these results."]
    if ba_missing:
        lines += ["", "Not read: " + "; ".join(ba_missing)]

    stab = stability(records)
    flakes = flaky(records)
    lines += ["", "## Stability", "",
              "Share of repeats in which every deterministic check passed.", "",
              "| Scenario | " + " | ".join(MODE_LABELS[m] for m in modes) + " |", "| --- |" + " --- |" * len(modes)]
    for sid in scenarios:
        cells = []
        for m in modes:
            ok, n = stab.get((sid, m), (0, 0))
            cells.append(f"{ok}/{n}" if n else "-")
        lines.append(f"| {sid} | " + " | ".join(cells) + " |")
    lines += ["", "Flaky (pass in some repeats, fail in others): "
              + ("; ".join(f"{s} {m} {ok}/{n}" for s, m, ok, n in flakes) if flakes else "none"
                 + (" (needs 2+ repeats to show)" if len(repeats) < 2 else "")) + "."]

    lines += ["", "## Per category", "",
              "| Category | Mode | Runs | Spec | Brand | Critic pass | Judge | All checks |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cat in sorted({categories.get(s, '?') for s in scenarios}):
        for m in modes:
            rs = [r for r in by_mode[m] if categories.get(r.scenario) == cat]
            if not rs:
                continue
            runs = content_runs(rs)
            lines.append(" | ".join([f"| {cat}", MODE_LABELS[m], str(len(rs)),
                                     stat(runs, lambda r: r.metrics.spec_accuracy).show(PCT),
                                     stat(runs, lambda r: r.metrics.brand_compliance).show(PCT),
                                     stat(runs, lambda r: r.metrics.critic_pass_rate).show(PCT),
                                     stat(runs, _judge).show(NUM),
                                     f"{sum(map(run_ok, rs))}/{len(rs)} |"]))

    lines += ["", "## Per scenario", "",
              "| Scenario | Category | Mode | Runs | All checks | Judge | Rounds | Failures (metric asset: detail) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for sid in scenarios:
        for m in modes:
            rs = [r for r in by_mode[m] if r.scenario == sid]
            if not rs:
                continue
            fails = list(failure_counts(rs).items())
            shown = "; ".join(f"{f}" + (f" (x{c})" if c > 1 else "") for f, c in fails[:4])
            shown += f"; +{len(fails) - 4} more" if len(fails) > 4 else ""
            judge = stat(content_runs(rs), _judge)
            rounds = stat(content_runs(rs), lambda r: r.metrics.revision_rounds)
            lines.append(f"| {sid} | {categories.get(sid, '?')} | {MODE_LABELS[m]} | {len(rs)} | "
                         f"{sum(map(run_ok, rs))}/{len(rs)} | {judge.show(NUM) if judge.mean is not None else '-'} | "
                         f"{NUM(rounds.mean) if rounds.mean is not None else '-'} | {_cell(shown) or '-'} |")

    lines += ["", "## Notes (generated from the data)", ""] + [f"- {n}" for n in notes(records, traps)]
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def notes(records: list[RunRecord], traps: set[str]) -> list[str]:
    out = []
    providers = {r.judge.provider for r in records if r.judge and r.judge.provider}
    if providers:
        out.append(f"Judge provider {', '.join(sorted(providers))}. When it is the same model family as the writer "
                   "and critic, it may share their blind spots (self-grading bias): read the judge score next to "
                   "the deterministic checks, not instead of them.")
    pending = [r for r in content_runs(records) if r.judge is not None and r.judge.needs_rejudge]
    bad_state = [r for r in pending if r.judge.error in STATE_REASONS]
    if len(pending) > len(bad_state):
        out.append(f"{len(pending) - len(bad_state)} run(s) have no judge score yet (judge pending or failed); fill "
                   "them with `python -m campaignforge.evals rejudge --in <dir>`.")
    if bad_state:
        out.append(f"{len(bad_state)} run(s) cannot be judged: their state.json is missing or corrupt ("
                   + ", ".join(f"{r.scenario} {r.mode} r{r.repeat}" for r in bad_state)
                   + "); rerun them to get a judge score.")
    repeats = sorted({r.repeat for r in records})
    if len(repeats) < 2:
        out.append("Only one repeat: min-max ranges and flaky detection need 2+ repeats; differences between modes "
                   "on so few runs are not evidence of an effect.")
    else:
        for m in _modes(records):
            s = stat(content_runs([r for r in records if r.mode == m]), _judge)
            if s.mean is not None:
                out.append(f"{MODE_LABELS[m]} judge score varies {NUM(s.lo)}-{NUM(s.hi)} across repeats.")
    out.append("Single-shot is not unguarded: it still has the cited-copy gate (every product line cites a "
               "verbatim brand fact) and the critic's verdict; the loop only adds rewrites of failing assets.")
    out.append("Banners use the placeholder background (no image model); dims and accent-colour checks are real, "
               "image quality is not measured.")
    unexpected = [r for r in records if r.status == "error" and not r.metrics.error_ok]
    if unexpected:
        out.append(f"{len(unexpected)} run(s) ended in an unexpected error: "
                   + "; ".join(f"{r.scenario} {r.mode} r{r.repeat}: {(r.error or '')[:80]}" for r in unexpected[:5]))
    retried = [r for r in records if r.metrics.revision_rounds and r.mode == "single"]
    if retried:
        out.append(f"{len(retried)} single-shot run(s) report revision rounds > 0: check the mode settings.")
    if not traps & {r.scenario for r in records}:
        out.append("No trap scenarios in these runs: the trap pass rate is n/a.")
    pair = paired(records)
    rev, zero = pair["revised"], pair["zero"]
    out.append(f"Paired runs: the loop revised in {rev['pairs']} of {rev['pairs'] + zero['pairs']} pair(s). The "
               "loop's effect is measured only on those; in the other pairs it made 0 rounds (the same pipeline "
               "as single-shot), so their differences show run-to-run noise"
               + (f" (mean judge difference {zero['judge_effect']:+.2f})." if zero["judge_effect"] is not None else "."))
    for m in _modes(records):
        s = stat(content_runs([r for r in records if r.mode == m]), _first_failed)
        if s.mean is not None:
            out.append(f"{MODE_LABELS[m]}: the first critique failed at least one asset in {PCT(s.mean)} of runs "
                       f"(n={s.n}); only then can the loop engage.")
    degraded = [r for r in records if r.status == "degraded"]
    if degraded:
        per = ", ".join(f"{MODE_LABELS[m]} {sum(r.mode == m for r in degraded)}" for m in _modes(records))
        out.append(f"{len(degraded)} degraded run(s) ({per}) are excluded from the quality means, stability and "
                   "paired comparison (a fallback changed their output, e.g. template copy): "
                   + "; ".join(f"{r.scenario} {r.mode} r{r.repeat}: {r.degraded_reasons[0][:70]}" for r in degraded[:5]))
    recovered = [r for r in content_runs(records) if r.recovered_errors]
    if recovered:
        out.append(f"{len(recovered)} run(s) had node failures that were retried and recovered (output unchanged); "
                   "they count as normal runs.")
    out.append("Runs spoilt by a rate limit are not recorded: the runner waits (60/120/300/600 s) and redoes them.")
    return out


# ---------- csv --------------------------------------------------------------------------
CSV_FIELDS = ["scenario", "category", "mode", "repeat", "attempt", "status", "degraded_reasons", "error", "start_date", "latency_s",
              "llm_calls", "writer_calls", "critic_calls", "tokens", "cost_usd", "spec_accuracy",
              "brand_compliance", "critic_pass_rate", "all_checks", "platforms_ok", "budget_ok", "schedule_ok",
              "queue_ok", "research_ok", "warnings_ok", "error_ok", "revision_rounds", "needs_review",
              "first_round_failed", "trap_ok", "judge_status", "judge_score", "judge_hallucinated_claims", "judge_calls", "judge_cost_usd",
              "judge_error", "failures"]


def csv_row(r: RunRecord) -> dict:
    m, j = r.metrics, r.judge
    return {"scenario": r.scenario, "category": r.category, "mode": r.mode, "repeat": r.repeat,
            "attempt": r.attempt, "status": r.status, "degraded_reasons": " | ".join(r.degraded_reasons), "error": r.error or "", "start_date": r.start_date.isoformat(),
            "latency_s": r.latency_s, "llm_calls": r.llm_calls, "writer_calls": r.writer_calls,
            "critic_calls": r.critic_calls, "tokens": r.tokens, "cost_usd": r.cost_usd,
            "spec_accuracy": m.spec_accuracy, "brand_compliance": m.brand_compliance,
            "critic_pass_rate": m.critic_pass_rate, "all_checks": m.all_checks,
            "platforms_ok": m.platforms_ok, "budget_ok": m.budget_ok, "schedule_ok": m.schedule_ok,
            "queue_ok": m.queue_ok, "research_ok": m.research_ok, "warnings_ok": m.warnings_ok,
            "error_ok": m.error_ok, "revision_rounds": m.revision_rounds, "needs_review": m.needs_review,
            "first_round_failed": m.first_round_failed,
            "trap_ok": all(a.trap_ok for a in m.assets) if m.assets else None,
            "judge_status": j.status if j else "", "judge_score": j.score if j else None, "judge_hallucinated_claims": j.hallucinated_claims if j else None,
            "judge_calls": j.calls if j else None, "judge_cost_usd": j.cost_usd if j else None,
            "judge_error": (j.error or "") if j else "", "failures": " | ".join(m.failures)}


def write_report(in_dir: Path, md_path: Path, csv_path: Path | None = None, *,
                 now: Callable[[], datetime] = datetime.now, echo: Callable[[str], None] = print) -> str:
    from campaignforge.evals.schema import load_scenarios
    in_dir = Path(in_dir)
    records = latest(load_results(in_dir / RESULTS, echo))
    if not records:
        raise FileNotFoundError(f"no results in {in_dir / RESULTS}")
    try:
        scenarios = {s.id: s for s in load_scenarios()}
    except Exception:  # noqa: BLE001 - a report must still render from the records alone
        scenarios = {}
    categories = {r.scenario: r.category for r in records}
    traps = {sid for sid, s in scenarios.items() if s.must_not_contain} or {
        r.scenario for r in records if r.category == "hallucination_trap"}
    text = render(records, source=in_dir, generated=now(), traps=traps, categories=categories)
    md_path = Path(md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(text, encoding="utf-8", newline="\n")
    csv_path = Path(csv_path) if csv_path else in_dir / "benchmark.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in sorted(records, key=lambda r: (r.scenario, r.repeat, r.mode)):
            writer.writerow(csv_row(r))
    return text
