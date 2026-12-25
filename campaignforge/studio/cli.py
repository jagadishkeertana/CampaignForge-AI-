"""python -m campaignforge.studio run [options] "your campaign request"
python -m campaignforge.studio revise --session NAME "what to change"
python -m campaignforge.studio revise --output-dir FOLDER "what to change"

The Week 2 multi-agent studio: plan, create, critique and revise, then a kit for review.
`revise` changes a finished run, named by its --session or by its folder (--output-dir, for runs
started from the API or a UI; the folder then keeps the memory for later turns). Only what you name is rewritten, the critic
scores it again, and the deck, reports and kit.zip are rebuilt.
`--company ID` uses that company's own documents, rules, logo, sessions and runs, and nothing else
(python -m campaignforge.company).
Nothing is published: passing posts wait in the publish queue for your approval.
"""
from __future__ import annotations

import argparse
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

from pydantic import ValidationError

from campaignforge.company.uploads import CompanyError
from campaignforge.company.workspace import Workspace, check_run_folder, index_problem, open_workspace
from campaignforge.config import ConfigError, get_settings
from campaignforge.llm.base import LLMError
from campaignforge.llm.client import client_options
from campaignforge.llm.factory import PROVIDERS, build_embedder, build_tool_provider
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.tracker import CostTracker
from campaignforge.memory.long_term import DEFAULT_PATH as MEMORY_PATH
from campaignforge.memory.long_term import BrandMemory, MemoryError_
from campaignforge.memory.short_term import DEFAULT_DIR as SESSIONS_DIR
from campaignforge.memory.short_term import MAX_NOTES_CHARS, CampaignRef, ConversationMemory
from campaignforge.orchestrator import CampaignError
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.run_campaign import image_provider, review_command
from campaignforge.store import StoreError
from campaignforge.studio.critic import COMPANY_CRITIC_SYSTEM, CRITIC_SYSTEM
from campaignforge.studio.graph import StudioDeps, incomplete_stages, run_studio
from campaignforge.studio.preflight import (PreflightError, check_options, check_rag_index, check_request,
                                            parse_budget, prepare_output_dir)
from campaignforge.studio.revise import open_conversation, revise_studio
from campaignforge.studio.state import CampaignState, RunConfig
from campaignforge.tools.banner import DEFAULT_BRAND_COLOR, DEFAULT_LOGO, resolve_logo
from campaignforge.tools.registry import ToolError
from campaignforge.tools.search import SearchLog, searcher_from_settings, tavily_requests_line

# The banner colour of a company whose documents and memory name none. Not DEFAULT_BRAND_COLOR,
# which is the sample brand's accent.
COMPANY_FALLBACK_COLOR = "#475569"
# Paths a company decides itself: option -> its default without --company.
PATH_DEFAULTS = {"docs": Path("data/brand_docs"), "rag_index": Path("outputs/rag/index.npz"),
                 "memory": MEMORY_PATH, "sessions_dir": SESSIONS_DIR, "logo": None}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m campaignforge.studio", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the plan -> create -> critique -> revise loop")
    run.add_argument("request", nargs="+", help="the campaign request, in plain English")
    run.add_argument("--budget", help="total budget in USD, at most 2 decimals, e.g. 4000 or 1250.50 "
                                       "(overrides the model)")
    run.add_argument("--days", type=int, help="duration in days (overrides the model)")
    run.add_argument("--no-research", action="store_true", help="skip web search")
    run.add_argument("--max-rounds", type=int, default=2, choices=range(0, 4), metavar="0-3",
                     help="revision rounds after the first critique (0 = single shot)")
    run.add_argument("--pass-score", type=float, default=8.0, help="score out of 10 an asset needs")
    run.add_argument("--copy-mode", choices=["strict", "cited"], default="cited")
    run.add_argument("--output-dir", type=Path,
                     help="default: outputs\\studio, or with --company a new folder in the company's runs")
    run.add_argument("--overwrite", action="store_true",
                     help="reuse an output dir that already has a run (its publish queue is kept as a .bak.db)")
    run.add_argument("--session", help="record this campaign in a session, so "
                                       "'python -m campaignforge.studio revise --session NAME' can change it")
    _shared_options(run)
    revise = sub.add_parser("revise", help="change a finished run: rewrite, critique, rebuild the kit")
    revise.add_argument("instruction", nargs="+", help="what to change, in plain English")
    which = revise.add_mutually_exclusive_group(required=True)
    which.add_argument("--session", help="the --session name of the run")
    which.add_argument("--output-dir", type=Path,
                       help="the folder of a finished studio run, e.g. outputs\\api\\RUN (no session needed)")
    _shared_options(revise)
    args = parser.parse_args(argv)
    given = ["--" + name.replace("_", "-") for name in PATH_DEFAULTS if getattr(args, name) is not None]
    if args.company is not None and given:
        parser.error(f"--company uses the company's own files; remove {', '.join(given)}")
    if args.company is None:
        for name, default in PATH_DEFAULTS.items():
            if getattr(args, name) is None:
                setattr(args, name, default)
        if args.command == "run" and args.output_dir is None:
            args.output_dir = Path("outputs/studio")
    return args


def use_company(args: argparse.Namespace) -> Workspace | None:
    """Point every path at the company's own files; None without --company. The company id goes no
    further: the grounder, memory, sessions, logo and outputs only ever see paths."""
    if args.company is None:
        if args.output_dir is not None:
            check_run_folder(None, args.output_dir)
        return None
    ws = open_workspace(args.company)
    args.docs, args.rag_index, args.logo = ws.paths.docs, ws.paths.index, ws.paths.logo
    args.memory, args.sessions_dir = ws.paths.memory, ws.paths.sessions
    if args.command == "run" and args.output_dir is None:
        args.output_dir = ws.paths.runs / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    if args.output_dir is not None:
        check_run_folder(ws, args.output_dir)
    problem = index_problem(ws)
    if problem is not None:
        raise CompanyError(problem)
    return ws


@contextmanager
def campaign_row(ws: Workspace | None, request: str, output_dir: Path) -> Iterator[dict[str, str]]:
    """The company's campaign in app.db: "running" before any LLM call, then how the run ended. The
    caller sets ["status"]; a run that raises or is interrupted is "failed". Nothing without --company."""
    outcome = {"status": "failed"}
    if ws is None:
        yield outcome
        return
    campaign_id = ws.store.add_campaign(ws.company.id, request, output_dir)
    try:
        yield outcome
    finally:
        try:
            ws.store.set_campaign_status(ws.company.id, campaign_id, outcome["status"])
        except StoreError as exc:      # the run is over and its files are written: only warn
            print(f"WARNING: the campaign's status could not be saved as {outcome['status']}: {exc}", file=sys.stderr)


def _shared_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--company", metavar="ID", help="use this company's documents, rules, logo, sessions and "
                                                        "runs (python -m campaignforge.company list)")
    parser.add_argument("--provider", choices=PROVIDERS, default=None)
    parser.add_argument("--images", choices=["placeholder", "flux"], default="placeholder")
    parser.add_argument("--logo", type=Path)
    parser.add_argument("--brand-color", default=DEFAULT_BRAND_COLOR, help="#RRGGBB")
    parser.add_argument("--start-date", type=date.fromisoformat, help="YYYY-MM-DD (default: tomorrow)")
    parser.add_argument("--max-posts", type=int, default=3, choices=range(1, 11), metavar="1-10")
    parser.add_argument("--post-hour", type=int, default=10, choices=range(0, 24), metavar="0-23")
    # None = not given: parse_args fills in PATH_DEFAULTS, or --company its own paths.
    parser.add_argument("--docs", type=Path)
    parser.add_argument("--rag-index", type=Path)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--no-memory", action="store_true", help="ignore saved brand rules")
    parser.add_argument("--sessions-dir", type=Path)


class Progress:
    """Prints each node event once, as the graph runs."""

    def __init__(self, out=None) -> None:
        self.seen, self.out = 0, out

    def __call__(self, state: CampaignState) -> None:
        for e in state.events[self.seen:]:
            mark = {"done": "ok", "skipped": "--", "failed": "!!", "started": ".."}[e.status]
            print(f"[{mark}] {e.node.value:<14} {e.message}", file=self.out or sys.stdout, flush=True)
        self.seen = len(state.events)


def summary(state: CampaignState) -> list[str]:
    lines = [f"NOTE: {n}" for n in state.notices]
    lines += [f"Revision rounds: {state.revision_round} of {state.config.max_revision_rounds}"]
    for p, c in state.critiques.items():
        flag = "PASS" if c.passed else ("NEEDS HUMAN REVIEW" if p in state.needs_review else "FAIL")
        hard = f" hard: {', '.join(h.value for h in c.hard_failures)}" if c.hard_failures else ""
        lines.append(f"  {p.value:<10} {c.score:>4g}/10  {flag}{hard}")
    lines += [f"Copy deck: {state.copy_deck}", f"Kit:       {state.kit_zip}",
              f"Schedule:  {state.schedule_csv}", f"Posts queued for your approval: {len(state.queued_post_ids)}"]
    lines += [f"ERROR: {e}" for e in state.errors]
    lines += [f"WARNING: {w}" for w in dict.fromkeys(state.warnings) if w not in state.notices]
    return lines


def friendly(exc: ValidationError) -> str:
    """One line from a Pydantic error, without its URL and type codes."""
    first = exc.errors()[0]
    where = ".".join(str(x) for x in first.get("loc", ())) or "input"
    return f"{where}: {first.get('msg', 'invalid value')}"


def make_deps(args: argparse.Namespace, copy_mode: str, ws: Workspace | None = None) -> StudioDeps:
    """The live objects for a run or a revision, from the command line and the settings."""
    if args.logo and not args.logo.is_file():
        raise CampaignError(f"logo not found: {args.logo}")
    settings = get_settings()
    provider = build_tool_provider(settings, args.provider)
    client = ToolLLMClient(provider, **client_options(settings), tracker=CostTracker())
    memory = None if args.no_memory else BrandMemory(args.memory)
    grounder = BrandGrounder(args.rag_index, build_embedder(settings, provider), docs_dir=args.docs,
                             memory=memory, copy_mode=copy_mode, doc_types=ws.doc_types if ws else None,
                             neutral_ctas=ws is not None)
    if ws is not None and args.logo is None:
        print(f"NOTE: {ws.company.name} has no logo, so banners have no watermark (company set-logo "
              f"{ws.company.id} FILE).")
    # --logo, else CAMPAIGNFORGE_LOGO (environment or .env); a missing default is a run warning
    # (graph designer step), not an error. A company uses its own logo or none.
    logo = args.logo if ws or args.logo else resolve_logo(getattr(settings, "campaignforge_logo", DEFAULT_LOGO))
    print(f"Model: {provider.name} / {provider.model}")
    log = SearchLog()
    return StudioDeps(client=client, grounder=grounder, image_provider=image_provider(args.images, settings),
                      memory=memory, brand_color=args.brand_color,
                      logo_path=logo, fallback_color=COMPANY_FALLBACK_COLOR if ws else None,
                      critic_system=COMPANY_CRITIC_SYSTEM if ws else CRITIC_SYSTEM, describe_product=ws is not None,
                      max_posts_per_platform=args.max_posts, post_hour=args.post_hour,
                      start_date=args.start_date, search_log=log,
                      searcher=searcher_from_settings(settings, log=log))


def print_telemetry(tracker: CostTracker) -> None:
    s = tracker.summary()
    print("\n--- telemetry ---")
    print(f"LLM calls      : {s.calls}")
    print(f"tokens         : prompt={s.prompt_tokens} completion={s.completion_tokens} total={s.total_tokens}")
    cost = f"${s.cost_usd:.6f}" if s.cost_complete else f"${s.cost_usd:.6f}+ (some prices unknown)"
    print(f"equivalent cost: {cost}")


def revise_main(args: argparse.Namespace) -> int:
    try:
        ws = use_company(args)
        check_rag_index(args.rag_index, args.docs)
    except (PreflightError, CompanyError, StoreError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    try:
        deps = make_deps(args, "cited", ws)   # revise_studio uses the run's own copy mode
        conversation = (ConversationMemory(args.session, args.sessions_dir, client=deps.client) if args.session
                        else open_conversation(args.output_dir, args.sessions_dir, deps.client))
        if conversation.state.campaign is not None:      # the run a session names must be this company's
            check_run_folder(ws, Path(conversation.state.campaign.output_dir))
        revision = revise_studio(deps, conversation, " ".join(args.instruction).strip())
    except (CampaignError, ConfigError, LLMError, ValueError, MemoryError_, ToolError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    result, state = revision.result, revision.state
    for change in result.changes or ["No visible change."]:
        print(f"Changed: {change}")
    for item in result.removed:
        print(f"Removed: {item}")
    for rule in result.saved_rules:
        print(f"Saved to brand memory: {rule}")
    if revision.changed:
        print()
        print("\n".join(summary(state)))
    else:   # nothing was rewritten, so the critic was not called and no file was touched
        print("\n".join(f"WARNING: {w}" for w in result.warnings))
    print_telemetry(deps.client.tracker)
    print(f"\nNext: {review_command(result.copy_deck.parent)}   (then approve ID, then dispatch)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    if args.command == "revise":
        return revise_main(args)
    request = " ".join(args.request).strip()
    try:  # input problems: one line, exit code 2, before any LLM call
        budget = parse_budget(args.budget) if args.budget is not None else None
        check_options(budget, args.days)
        check_request(request)
        ws = use_company(args)
        check_rag_index(args.rag_index, args.docs)
        config = RunConfig(request=request, budget_usd=float(budget) if budget is not None else None,
                           duration_days=args.days,
                           do_research=not args.no_research, max_revision_rounds=args.max_rounds,
                           pass_score=args.pass_score, copy_mode=args.copy_mode, output_dir=args.output_dir)
        overwrite_notes = prepare_output_dir(args.output_dir, overwrite=args.overwrite, now=datetime.now())
    except (PreflightError, CompanyError, StoreError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"Error: {friendly(exc)}", file=sys.stderr)
        return 2
    for note in overwrite_notes:
        print(note)
    try:
        with campaign_row(ws, request, args.output_dir) as outcome:    # app.db first, then the LLM
            deps = make_deps(args, args.copy_mode, ws)
            state = run_studio(config, deps, on_update=Progress())
            outcome["status"] = "partial" if incomplete_stages(state) else "done"
            if args.session and state.blueprint is not None and state.done:
                conversation = ConversationMemory(args.session, args.sessions_dir, client=deps.client)
                conversation.add("user", request)
                conversation.add("assistant", f"Studio run: {state.revision_round} revision round(s); "
                                 + "; ".join(f"{p.value} {c.score:g}/10" for p, c in state.critiques.items()))
                conversation.set_campaign(CampaignRef(
                    request=request, output_dir=str(args.output_dir),
                    platforms=[b.platform.value for b in state.blueprint.creative_briefs],
                    post_ids=state.queued_post_ids, research_notes=state.research_notes[:MAX_NOTES_CHARS]))
    except (CampaignError, ConfigError, LLMError, ValueError, MemoryError_, StoreError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print()
    print("\n".join(summary(state)))
    if state.searches is not None:   # not in summary(): a revise prints that too, and searches nothing
        print(tavily_requests_line(state.searches))
    print_telemetry(deps.client.tracker)
    missing = incomplete_stages(state)
    if missing:  # exit 0 only for a complete kit
        print(f"\nERROR: campaign kit incomplete: {', '.join(missing)} failed; see the errors above.",
              file=sys.stderr)
        return 1
    print(f"\nNext: {review_command(args.output_dir)}   (then approve ID, then dispatch)")
    return 0
