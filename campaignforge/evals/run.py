"""Pillar 6 runner: every scenario x mode x repeat, one studio run each, one JSON line each.

single = max_revision_rounds 0 (the critic still scores, so the comparison is fair); loop = 2.
Everything else is identical: same provider and model, cited copy mode, placeholder banners,
same start date, UTC posting times, a fresh temporary brand memory holding only the scenario's
rules.

Order interleaves the modes: s1-single-r1, s1-loop-r1, s1-single-r2, ... so rate limits and
time-of-day effects hit both modes equally.

Statuses of a recorded run:
* ok        a normal run;
* degraded  a fallback changed the output (template copy, writer retry unavailable, a node
            degraded or gave up, critic unscored, requested research missing; see
            metrics.degradation). Recorded with its reasons; on resume it is redone up to
            MAX_DEGRADED_ATTEMPTS - 1 more times (each attempt in its own folder, r1-attempt2, ...);
            if it stays degraded it is kept but excluded from the quality means.
* error     the run raised (an expected preflight error included).
Never recorded: a run where the provider rejected the key or the request (LLMPermanentError,
400/401/403/404). The suite stops at once with REJECTED_MESSAGE and exit code 4.
A judge failure never redoes the campaign: the run is recorded with judge status "pending"
(rate limit) or "failed", and `python -m campaignforge.evals rejudge --in DIR` fills it later.

Rate limits (ratelimit.py): a run spoilt by a temporary limit (429, 503 "high demand") is not
recorded; the runner waits 60/120/300/600 s and redoes it. A daily quota, or 30 minutes of
continuous failures, stops the suite with the resume message. Every wait is logged.

Resume: (scenario, mode, repeat) already finished in results.jsonl is skipped. A folder left by
an interrupted (unrecorded) run is renamed .partial-<time>, never deleted. Ctrl+C stops cleanly.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from campaignforge.evals.judge import JudgeResult, judge
from campaignforge.evals.metrics import (DOCS_DIR, STATE_REASONS, RunMetrics, StateError, StateFileError,
                                         call_shortfall, compute_metrics, degradation, load_state, recovered_errors)
from campaignforge.evals.ratelimit import (QUOTA_MESSAGE, REJECTED_MESSAGE, Backoff, LimitHit,  # noqa: F401
                                           ProviderRejected, classify, limit_from_exception,
                                           rejected_from_exception, rejected_in_text)
from campaignforge.evals.schema import GoldenScenario
from campaignforge.llm.client import client_options

_STRICT = ConfigDict(extra="forbid")
Mode = Literal["single", "loop"]
MODES: dict[str, int] = {"single": 0, "loop": 2}   # max_revision_rounds
RESULTS = "results.jsonl"
MAX_DEGRADED_ATTEMPTS = 3   # the first try + 2 redos on resume


class RunRecord(BaseModel):
    model_config = _STRICT
    scenario: str
    category: str
    mode: Mode
    repeat: int = Field(ge=1)
    attempt: int = Field(default=1, ge=1)
    status: Literal["ok", "degraded", "error"]
    error: str | None = None
    degraded_reasons: list[str] = Field(default_factory=list)
    recovered_errors: list[str] = Field(default_factory=list)   # retried node failures, output unchanged
    started_at: datetime
    start_date: date
    run_dir: str
    latency_s: float = 0.0
    llm_calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    cost_complete: bool = True
    writer_calls: int = 0
    writer_tokens: int = 0
    writer_cost_usd: float = 0.0
    critic_calls: int = 0
    critic_tokens: int = 0
    critic_cost_usd: float = 0.0
    metrics: RunMetrics
    judge: JudgeResult | None = None

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.scenario, self.mode, self.repeat)


# ---------- plan, results, resume --------------------------------------------------------
def plan_runs(scenarios: list[GoldenScenario], modes: list[str], repeats: int) -> list[tuple[GoldenScenario, str, int]]:
    """Scenario outer, repeat middle, mode inner: s1-single-r1, s1-loop-r1, s1-single-r2, ..."""
    for m in modes:
        if m not in MODES:
            raise ValueError(f"unknown mode {m!r} (use {', '.join(MODES)})")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    return [(s, m, r) for s in scenarios for r in range(1, repeats + 1) for m in modes]


def load_results(path: Path, warn: Callable[[str], None] | None = None) -> list[RunRecord]:
    """Every valid line; a broken line (e.g. cut by a crash) is reported and skipped."""
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(RunRecord.model_validate_json(line))
        except ValidationError as exc:
            if warn:
                warn(f"{path.name} line {number} skipped: {exc.errors()[0].get('msg', 'invalid')}")
    return records


def latest(records: list[RunRecord]) -> list[RunRecord]:
    """One record per (scenario, mode, repeat): the last one written wins."""
    out: dict[tuple[str, str, int], RunRecord] = {}
    for r in records:
        out[r.key] = r
    return list(out.values())


def attempts_so_far(records: list[RunRecord]) -> dict[tuple[str, str, int], int]:
    counts: dict[tuple[str, str, int], int] = {}
    for r in records:
        counts[r.key] = counts.get(r.key, 0) + 1
    return counts


def to_redo(records: list[RunRecord], *, retry_errors: bool = False) -> set[tuple[str, str, int]]:
    """Recorded runs to run again: degraded with attempts left (and errors with --retry-errors)."""
    counts = attempts_so_far(records)
    return {r.key for r in latest(records)
            if (r.status == "degraded" and counts[r.key] < MAX_DEGRADED_ATTEMPTS)
            or (retry_errors and r.status == "error")}


def append_record(path: Path, record: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(record.model_dump_json() + "\n")
        handle.flush()


def run_dir_for(out: Path, scenario_id: str, mode: str, repeat: int, attempt: int = 1) -> Path:
    name = f"r{repeat}" if attempt == 1 else f"r{repeat}-attempt{attempt}"
    return Path(out) / scenario_id / mode / name


def set_aside(run_dir: Path, now: datetime) -> Path | None:
    """A folder left by an interrupted (never recorded) run is renamed, never deleted."""
    if not run_dir.exists():
        return None
    target = run_dir.with_name(f"{run_dir.name}.partial-{now.strftime('%Y%m%d-%H%M%S')}")
    run_dir.rename(target)
    return target


def _fmt(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


@dataclass
class SuiteResult:
    status: Literal["complete", "quota", "interrupted", "rejected"]
    planned: int
    skipped: int
    recorded: int
    errors: int
    degraded: int = 0
    pending_judges: int = 0
    waits: list[tuple[float, str]] = field(default_factory=list)


Executor = Callable[[GoldenScenario, str, int, Path], RunRecord]


def record_limit(record: RunRecord) -> tuple[str, str] | None:
    """(kind, message) when a recorded run shows the service is rate limiting: a degraded run
    whose reason is a limit, or a judge left pending. The runner then waits (or stops)."""
    for reason in record.degraded_reasons:
        kind = classify(reason)
        if kind:
            return kind, reason
    if record.judge is not None and record.judge.status == "pending":
        return classify(record.judge.error) or "temporary", f"judge: {record.judge.error}"
    return None


def run_suite(scenarios: list[GoldenScenario], modes: list[str], repeats: int, out: Path, execute: Executor, *,
              sleep_s: float = 4.0, retry_errors: bool = False, backoff: Backoff | None = None,
              sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
              now: Callable[[], datetime] = datetime.now, echo: Callable[[str], None] = print) -> SuiteResult:
    out = Path(out)
    results = out / RESULTS
    backoff = backoff or Backoff(sleep=sleep, clock=clock, echo=echo)
    plan = plan_runs(scenarios, modes, repeats)
    existing = load_results(results, echo)
    finished = {r.key for r in latest(existing)} - to_redo(existing, retry_errors=retry_errors)
    attempts = attempts_so_far(existing)
    todo = [(s, m, r) for s, m, r in plan if (s.id, m, r) not in finished]
    skipped = len(plan) - len(todo)
    redo = sum((s.id, m, r) in attempts for s, m, r in todo)
    if skipped or redo:
        echo(f"Resuming: {skipped} of {len(plan)} runs already done" + (f"; redoing {redo} degraded/error run(s)" if redo else ""))
    result = SuiteResult("complete", len(plan), skipped, 0, 0, waits=backoff.log)
    started = clock()
    try:
        for i, (scenario, mode, repeat) in enumerate(todo, start=1):
            attempt = attempts.get((scenario.id, mode, repeat), 0) + 1
            run_dir = run_dir_for(out, scenario.id, mode, repeat, attempt)
            extra = f" (attempt {attempt})" if attempt > 1 else ""
            echo(f"[{skipped + i}/{len(plan)}] {scenario.id} {mode} r{repeat}{extra} ...")
            while True:
                moved = set_aside(run_dir, now())
                if moved is not None:
                    echo(f"  an earlier unfinished run was kept as {moved.name}")
                try:
                    record = execute(scenario, mode, repeat, run_dir)
                except LimitHit as exc:
                    if not backoff.hit(exc.kind, str(exc)):
                        result.status = "quota"
                        return result
                    continue
                except ProviderRejected as exc:   # waiting cannot fix a refused key: stop now
                    echo(f"{REJECTED_MESSAGE} ({str(exc)[:200]})")
                    result.status = "rejected"
                    return result
                except KeyboardInterrupt:
                    raise
                except Exception as exc:  # noqa: BLE001 - one failed run must not stop the suite
                    record = error_record(scenario, mode, repeat, run_dir, exc, now())
                break
            record = record.model_copy(update={"attempt": attempt})
            append_record(results, record)
            result.recorded += 1
            result.errors += record.status == "error"
            result.degraded += record.status == "degraded"
            result.pending_judges += bool(record.judge and record.judge.needs_rejudge)
            elapsed = clock() - started
            left = elapsed / i * (len(todo) - i)
            echo(f"  {short_summary(record)} | elapsed {_fmt(elapsed)}, est. {_fmt(left)} left")
            limit = record_limit(record)
            if limit is not None:
                if not backoff.hit(*limit):
                    result.status = "quota"
                    return result
            elif record.status == "ok":
                backoff.ok()
            if sleep_s and i < len(todo):
                sleep(sleep_s)
    except KeyboardInterrupt:
        result.status = "interrupted"
        echo("Stopped (Ctrl+C). The run in progress was not recorded; rerun the same command to resume.")
    return result


def short_summary(record: RunRecord) -> str:
    m = record.metrics
    if record.status == "error":
        expected = " (expected)" if m.error_ok else ""
        return f"error{expected}: {(record.error or '')[:120]}"
    parts = [f"spec {m.spec_accuracy:.0%}" if m.spec_accuracy is not None else "spec -",
             f"brand {m.brand_compliance:.0%}" if m.brand_compliance is not None else "brand -",
             f"critic pass {m.critic_pass_rate:.0%}" if m.critic_pass_rate is not None else "critic -",
             f"rounds {m.revision_rounds}", f"{record.llm_calls} calls", f"{record.latency_s:.0f}s"]
    if record.judge is not None:
        parts.append(f"judge {record.judge.score:.1f}" if record.judge.score is not None
                     else f"judge {record.judge.status}")
    parts.append("all checks ok" if m.all_checks else f"{len(m.failures)} failure(s)")
    if record.status == "degraded":
        parts.append("DEGRADED: " + "; ".join(r[:80] for r in record.degraded_reasons))
    return ", ".join(parts)


def error_record(scenario: GoldenScenario, mode: str, repeat: int, run_dir: Path, exc: BaseException,
                 started: datetime, start_date: date | None = None) -> RunRecord:
    message = f"{type(exc).__name__}: {exc}"[:1000]
    start = start_date or effective_start(scenario, started)
    try:
        metrics = compute_metrics(run_dir, scenario, start_date=start, error=message)
    except Exception as inner:  # noqa: BLE001 - a broken folder must not stop the suite either
        metrics = RunMetrics(finished=False, error_ok=False,
                             failures=[f"error_ok run: {message}", f"metrics failed: {inner}"]).summarise()
    return RunRecord(scenario=scenario.id, category=scenario.category, mode=mode, repeat=repeat,
                     status="error", error=message, started_at=started, start_date=start,
                     run_dir=str(run_dir), metrics=metrics)


def effective_start(scenario: GoldenScenario, started: datetime) -> date:
    return scenario.start_date or (started.astimezone(timezone.utc).date() + timedelta(days=1))


# ---------- rate limits inside a run -------------------------------------------------------
def spoilt_by_limit(state) -> LimitHit | None:
    """A LimitHit when a rate limit left the run without a usable result (unfinished, no
    blueprint or copy, or a critique without a score); None when the run recovered or failed
    for another reason. Such a run is redone, not recorded."""
    texts = list(state.errors) + [c.error for c in state.critiques.values() if c.error]
    hit = next((t for t in texts if classify(t)), None)
    if hit is None:
        return None
    damaged = (not state.done or state.blueprint is None or state.copy_round < 0
               or any(c.error for c in state.critiques.values()))
    return LimitHit(classify(hit), hit[:300]) if damaged else None


def build_record(scenario: GoldenScenario, mode: str, repeat: int, run_dir: Path, *, started: datetime,
                 start: date, latency: float, usage: dict[str, Any], docs_dir: Path,
                 judge_fn: Callable[[Any], JudgeResult] | None) -> RunRecord:
    """The record of a finished run: metrics, degradation, and (unless degraded) the judge."""
    state = load_state(run_dir)
    if isinstance(state, StateError):
        raise StateFileError(state)   # recorded by run_suite as an error run
    metrics = compute_metrics(run_dir, scenario, start_date=start, docs_dir=docs_dir)
    reasons = degradation(state, scenario.research)
    short = call_shortfall(state, usage.get("writer_calls", 0), usage.get("critic_calls", 0),
                           usage.get("llm_calls", 0))
    if short:
        reasons.append(short)
    verdict = None
    if judge_fn is not None and not reasons:   # degraded runs are redone: do not spend a judge call
        verdict = judge_fn(state)
        if rejected_in_text([verdict.error]):
            raise ProviderRejected(f"judge: {verdict.error}"[:300])
    recovered = [] if reasons else recovered_errors(state)
    return RunRecord(scenario=scenario.id, category=scenario.category, mode=mode, repeat=repeat,
                     status="degraded" if reasons else "ok", degraded_reasons=reasons, recovered_errors=recovered,
                     started_at=started, start_date=start, run_dir=str(run_dir), latency_s=round(latency, 2),
                     metrics=metrics, judge=verdict, **usage)


# ---------- startup check ----------------------------------------------------------------
class StartupError(RuntimeError):
    """`evals run` cannot start: one line for the user, exit code 2, no LLM call made."""


def ingest_command(rag_index: Path, docs_dir: Path) -> str:
    return f"python -m campaignforge.rag.cli --index {Path(rag_index)} ingest --docs {Path(docs_dir)}"


def startup_check(docs_dir: Path, rag_index: Path, providers: list[str | None]) -> None:
    """Everything the suite needs, checked before the first LLM call: the brand PDFs, a RAG
    index that loads, and an API key for each provider (presence only; values never shown)."""
    from campaignforge import config
    from campaignforge.rag.errors import RagError
    from campaignforge.rag.store import HybridIndex
    docs, index = Path(docs_dir), Path(rag_index)
    if not docs.is_dir():
        raise StartupError(f"brand docs folder {docs} not found; pass --docs with the folder of brand PDFs")
    if not any(p.suffix.casefold() == ".pdf" for p in docs.iterdir() if p.is_file()):
        raise StartupError(f"no PDF files in the brand docs folder {docs}")
    if not index.is_file():
        raise StartupError(f"RAG index {index} not found; build it: {ingest_command(index, docs)}")
    try:
        HybridIndex.load(index)
    except RagError as exc:
        raise StartupError(f"RAG index {index} does not load ({exc}); rebuild it: {ingest_command(index, docs)}") from exc
    try:
        settings = config.get_settings()
    except Exception as exc:  # noqa: BLE001 - a settings error can echo the bad value: name the field only
        fields = ", ".join(".".join(str(x) for x in e.get("loc", ())) for e in getattr(exc, "errors", list)()[:3])
        raise StartupError(f"settings could not be read ({type(exc).__name__}"
                           + (f": check {fields} in .env" if fields else "") + ")") from None
    for name in dict.fromkeys(p or settings.default_provider for p in providers):
        try:
            settings.require_key(name)
        except config.ConfigError:
            raise StartupError(f"provider {name} is not configured: {name.upper()}_API_KEY is missing from .env "
                               "(see .env.example)") from None


# ---------- the live executor ------------------------------------------------------------
def _usage(tracker) -> dict[str, Any]:
    s = tracker.summary()
    critic = s.by_label.get("critic")
    c_calls, c_tokens, c_cost = (critic.calls, critic.total_tokens, critic.cost_usd) if critic else (0, 0, 0.0)
    return {"llm_calls": s.calls, "tokens": s.total_tokens, "cost_usd": round(s.cost_usd, 8),
            "cost_complete": s.cost_complete,
            "writer_calls": s.calls - c_calls, "writer_tokens": s.total_tokens - c_tokens,
            "writer_cost_usd": round(s.cost_usd - c_cost, 8),
            "critic_calls": c_calls, "critic_tokens": c_tokens, "critic_cost_usd": round(c_cost, 8)}


def build_judge_client(settings, judge_provider: str | None, default_provider,
                       echo: Callable[[str], None] = print) -> tuple[Any, str]:
    """(client, "provider/model") or (None, "") when the judge provider is not available."""
    from campaignforge.llm.factory import build_tool_provider
    from campaignforge.llm.tool_client import ToolLLMClient
    from campaignforge.llm.tracker import CostTracker
    name = judge_provider or default_provider.name
    try:
        provider = default_provider if name == default_provider.name else build_tool_provider(settings, name)
    except Exception as exc:  # noqa: BLE001 - the judge is optional
        echo(f"Judge disabled: provider {name!r} is not available ({exc}).")
        return None, ""
    return (ToolLLMClient(provider, **client_options(settings), tracker=CostTracker()),
            f"{provider.name}/{provider.model}")


@dataclass
class LiveExecutor:
    """Runs the real studio graph. Built once per suite (one SDK client, one embedder)."""
    provider_name: str | None = None
    judge_enabled: bool = True
    judge_provider: str | None = None
    docs_dir: Path = DOCS_DIR
    rag_index: Path = Path("outputs/rag/index.npz")
    echo: Callable[[str], None] = print
    # Banners get the logo watermark as in the API (Phase C fix 9). Fixed, not read from .env,
    # so a benchmark run does not depend on a local setting; a missing logo is a run warning.
    logo_path: Path | None = Path("data/brand/logo.png")   # tools/banner.DEFAULT_LOGO

    def __post_init__(self) -> None:
        from campaignforge.config import get_settings
        from campaignforge.llm.factory import build_embedder, build_tool_provider
        if not Path(self.rag_index).is_file():
            raise FileNotFoundError(f"RAG index {self.rag_index} not found; run: python -m campaignforge.rag.cli ingest")
        self.settings = get_settings()
        self.provider = build_tool_provider(self.settings, self.provider_name)
        self.embedder = build_embedder(self.settings, self.provider)
        self.judge_client, self.judge_label = (None, "")
        if self.judge_enabled:
            self.judge_client, self.judge_label = build_judge_client(self.settings, self.judge_provider,
                                                                     self.provider, self.echo)

    def judge_fn(self, state) -> JudgeResult:
        return judge(state, self.judge_client, provider=self.judge_label)

    def __call__(self, scenario: GoldenScenario, mode: str, repeat: int, run_dir: Path) -> RunRecord:
        from campaignforge.llm.tool_client import ToolLLMClient
        from campaignforge.llm.tracker import CostTracker
        from campaignforge.memory.long_term import BrandMemory
        from campaignforge.rag.pipeline import BrandGrounder
        from campaignforge.studio.graph import StudioDeps, run_studio
        from campaignforge.studio.preflight import PreflightError, check_options, check_request
        from campaignforge.studio.state import RunConfig
        from campaignforge.tools.banner import PlaceholderImageProvider, resolve_logo

        started = datetime.now(timezone.utc)
        start = effective_start(scenario, started)
        t0 = time.monotonic()
        try:
            check_options(scenario.budget_usd, scenario.days)
            check_request(scenario.request)
        except PreflightError as exc:
            return error_record(scenario, mode, repeat, run_dir, exc, started, start)
        tracker = CostTracker()
        client = ToolLLMClient(self.provider, **client_options(self.settings), tracker=tracker)
        config = RunConfig(request=scenario.request, budget_usd=scenario.budget_usd, duration_days=scenario.days,
                           do_research=scenario.research, max_revision_rounds=MODES[mode],
                           copy_mode="cited", output_dir=run_dir)
        with tempfile.TemporaryDirectory(prefix="cf-eval-memory-", ignore_cleanup_errors=True) as tmp:
            memory = BrandMemory(Path(tmp) / "brand_memory.db")   # never the user's own memory
            for rule in scenario.rules:
                memory.remember(rule)
            grounder = BrandGrounder(self.rag_index, self.embedder, docs_dir=self.docs_dir, memory=memory,
                                     copy_mode="cited")
            deps = StudioDeps(client=client, grounder=grounder, image_provider=PlaceholderImageProvider(),
                              memory=memory, start_date=start, tz=timezone.utc,
                              logo_path=resolve_logo(self.logo_path))
            try:
                state = run_studio(config, deps)
            except PreflightError as exc:
                return error_record(scenario, mode, repeat, run_dir, exc, started, start)
            except Exception as exc:
                rejected = rejected_from_exception(exc)
                if rejected is not None:
                    raise rejected from exc
                limit = limit_from_exception(exc)
                if limit is not None:
                    raise limit from exc
                raise
        rejected = rejected_in_text(list(state.errors) + list(state.warnings)
                                    + [c.error for c in state.critiques.values() if c.error])
        if rejected is not None:   # checked before limits: "403" must never be waited on
            raise ProviderRejected(rejected[:300])
        spoilt = spoilt_by_limit(state)
        if spoilt is not None:
            raise spoilt
        return build_record(scenario, mode, repeat, run_dir, started=started, start=start,
                            latency=time.monotonic() - t0, usage=_usage(tracker), docs_dir=self.docs_dir,
                            judge_fn=self.judge_fn if self.judge_client is not None else None)


# ---------- manifest -----------------------------------------------------------------------
def git_info(run: Callable[..., Any] = subprocess.run, cwd: Path | None = None) -> dict[str, Any]:
    """{"commit": HEAD hash or None, "dirty": bool or None}. Argument lists only, never a shell."""
    def git(*args: str) -> str | None:
        try:
            done = run(["git", *args], capture_output=True, text=True, timeout=10, check=False, cwd=cwd)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout if done.returncode == 0 else None
    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {"commit": (head.strip() or None) if head is not None else None,
            "dirty": None if status is None else bool(status.strip())}


PACKAGE_DIR = Path(__file__).resolve().parents[1]          # the campaignforge folder


def changed_files(run: Callable[..., Any] = subprocess.run, cwd: Path | None = None) -> list[str] | None:
    """Paths `git status --porcelain` lists (modified, added, untracked; a rename as its new path),
    sorted; None when git is unavailable. Phase B fix 7: v3 recorded only dirty=True for 73 runs,
    which did not say WHAT was uncommitted."""
    try:
        done = run(["git", "status", "--porcelain", "--untracked-files=all"], capture_output=True, text=True,
                   timeout=10, check=False, cwd=cwd)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    paths = {line[3:].split(" -> ")[-1].strip().strip('"') for line in done.stdout.splitlines() if len(line) > 3}
    return sorted(paths)


def folder_hash(folder: Path = PACKAGE_DIR) -> str:
    """SHA-256 over every file in `folder` (relative path and raw bytes, in sorted path order),
    without __pycache__ and .pyc: the same code gives the same hash, committed or not."""
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()
                       and "__pycache__" not in p.parts and p.suffix != ".pyc"):
        digest.update(path.relative_to(folder).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def code_info(run: Callable[..., Any] = subprocess.run, folder: Path = PACKAGE_DIR) -> dict[str, Any]:
    """{"changed_files": [...] or None, "campaignforge_sha256": hex}; recorded only, never scored."""
    return {"changed_files": changed_files(run, cwd=folder.parent), "campaignforge_sha256": folder_hash(folder)}


def write_manifest(out: Path, args: dict[str, Any], *, git: Callable[[], dict[str, Any]] = git_info,
                   code: Callable[[], dict[str, Any]] = code_info) -> None:
    """What the suite was run with (appended per invocation, for the report's notes), including
    the code version: the commit hash, whether the working tree had uncommitted changes, which
    files those were and a hash of the campaignforge folder as it ran."""
    path = Path(out) / "manifest.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"at": datetime.now(timezone.utc).isoformat(), **git(), **code(), **args}
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


# ---------- rejudge ------------------------------------------------------------------------
@dataclass
class RejudgeResult:
    status: Literal["complete", "quota", "interrupted", "rejected"]
    candidates: int
    judged: int
    still_failed: int
    bad_state: int = 0   # judged "failed" because state.json was missing or corrupt


def needs_judge(record: RunRecord) -> bool:
    """A normal run with content whose judge is missing, pending or failed. Degraded runs are
    left alone: they are redone by `run`, and excluded from the quality means."""
    return (record.status == "ok" and bool(record.metrics.assets)
            and (record.judge is None or record.judge.needs_rejudge))


def replace_judges(path: Path, judges: dict[tuple[str, str, int], JudgeResult]) -> None:
    """Rewrite results.jsonl with only the judge field changed, on the LAST line of each run
    (the one the report reads). Other lines, broken ones included, are kept as they are.
    Written to a temporary file and swapped in, so a crash cannot cut the file."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    last: dict[tuple[str, str, int], int] = {}
    parsed: dict[int, RunRecord] = {}
    for i, line in enumerate(lines):
        try:
            rec = RunRecord.model_validate_json(line)
        except ValidationError:
            continue
        parsed[i] = rec
        last[rec.key] = i
    for key, verdict in judges.items():
        i = last.get(key)
        if i is not None:
            lines[i] = parsed[i].model_copy(update={"judge": verdict}).model_dump_json()
    temp = path.with_suffix(".jsonl.tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    os.replace(temp, path)


def rejudge_suite(in_dir: Path, judge_fn: Callable[[RunRecord], JudgeResult], *, sleep_s: float = 4.0,
                  backoff: Backoff | None = None, sleep: Callable[[float], None] = time.sleep,
                  clock: Callable[[], float] = time.monotonic, echo: Callable[[str], None] = print) -> RejudgeResult:
    """Judge again every run whose judge is missing, pending or failed, from its saved state.json
    (no writer or critic calls). A pending verdict (rate limit) waits and retries the same run; a
    daily quota stops. Each verdict is saved as soon as it arrives."""
    backoff = backoff or Backoff(sleep=sleep, clock=clock, echo=echo)
    path = Path(in_dir) / RESULTS
    todo = [r for r in latest(load_results(path, echo)) if needs_judge(r)]
    echo(f"{len(todo)} run(s) need a judge verdict")
    judged = failed = bad_state = 0
    try:
        for i, record in enumerate(todo, start=1):
            label = f"[{i}/{len(todo)}] {record.scenario} {record.mode} r{record.repeat}"
            while True:
                try:
                    verdict = judge_fn(record)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:  # noqa: BLE001 - one broken run must not stop the rest
                    verdict = JudgeResult(status="failed", error=f"judge failed ({type(exc).__name__}: {exc})"[:500])
                if rejected_in_text([verdict.error]):
                    echo(f"{REJECTED_MESSAGE} ({verdict.error[:200]})")
                    return RejudgeResult("rejected", len(todo), judged, failed, bad_state)
                if verdict.status != "pending":
                    break
                if not backoff.hit(classify(verdict.error) or "temporary", f"judge: {verdict.error}"):
                    return RejudgeResult("quota", len(todo), judged, failed, bad_state)
            replace_judges(path, {record.key: verdict})
            backoff.ok()
            judged += 1
            failed += verdict.status != "ok"
            bad_state += verdict.error in STATE_REASONS
            score = f"judge {verdict.score:.1f}" if verdict.score is not None else f"judge failed: {verdict.error}"
            echo(f"{label}: {score}")
            if sleep_s and i < len(todo):
                sleep(sleep_s)
    except KeyboardInterrupt:
        echo("Stopped (Ctrl+C). Verdicts so far are saved; rerun the same command to continue.")
        return RejudgeResult("interrupted", len(todo), judged, failed, bad_state)
    return RejudgeResult("complete", len(todo), judged, failed, bad_state)


@dataclass
class LiveJudge:
    """A judge client on its own (rejudge, judge-check): no embedder, no RAG index needed."""
    judge_provider: str | None = None
    echo: Callable[[str], None] = print

    def __post_init__(self) -> None:
        from campaignforge.config import get_settings
        from campaignforge.llm.factory import build_tool_provider
        settings = get_settings()
        main = build_tool_provider(settings, self.judge_provider)
        self.client, self.label = build_judge_client(settings, None, main, self.echo)
        if self.client is None:
            raise RuntimeError("no judge provider available")

    def __call__(self, record: RunRecord) -> JudgeResult:
        state = load_state(Path(record.run_dir))
        if isinstance(state, StateError):   # never raises: the verdict says why
            return JudgeResult(status="failed", error=state.reason, provider=self.label)
        return judge(state, self.client, provider=self.label)
