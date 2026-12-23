"""Command line: python -m campaignforge.run_campaign "your campaign request" """

import argparse
import sys
from datetime import date
from pathlib import Path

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
from campaignforge.campaign_agent import run_campaign_agent
from campaignforge.orchestrator import CampaignError, run_campaign
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.tools.banner import (
    DEFAULT_BRAND_COLOR,
    CloudflareFluxProvider,
    PlaceholderImageProvider,
)
from campaignforge.tools.search import searcher_from_settings


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="run_campaign", description=__doc__)
    parser.add_argument("request", nargs="+", help="the campaign request, in plain English")
    parser.add_argument("--budget", type=float, help="total budget in USD (overrides the model)")
    parser.add_argument("--days", type=int, help="duration in days (overrides the model)")
    parser.add_argument(
        "--mode", choices=["agent", "pipeline"], default="agent",
        help="agent: the model calls all four tools (default); pipeline: fixed code steps",
    )
    parser.add_argument(
        "--provider", choices=PROVIDERS, default=None,
        help="LLM that writes the campaign (default: DEFAULT_PROVIDER in .env)",
    )
    parser.add_argument("--no-research", action="store_true", help="skip web search")
    parser.add_argument("--images", choices=["placeholder", "flux"], default="placeholder")
    parser.add_argument("--logo", type=Path, help="logo image for the watermark")
    parser.add_argument("--brand-color", default=DEFAULT_BRAND_COLOR, help="#RRGGBB")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--start-date", type=date.fromisoformat, help="YYYY-MM-DD (default: tomorrow)")
    parser.add_argument("--max-posts", type=int, default=3, help="posts queued per platform")
    parser.add_argument("--post-hour", type=int, default=10, help="local hour, 0-23")
    parser.add_argument("--docs", type=Path, default=Path("data/brand_docs"), help="brand PDF folder")
    parser.add_argument("--rag-index", type=Path, default=Path("outputs/rag/index.npz"))
    parser.add_argument("--memory", type=Path, default=MEMORY_PATH,
                        help="brand memory database (saved brand rules)")
    parser.add_argument("--no-memory", action="store_true", help="ignore saved brand rules")
    parser.add_argument("--session", help="name of a conversation to continue, e.g. launch1")
    parser.add_argument("--sessions-dir", type=Path, default=SESSIONS_DIR)
    parser.add_argument("--copy-mode", choices=["strict", "cited"], default="cited",
                        help="cited (default): natural copy, product sentences cite facts and are "
                             "checked against them; strict: questions and calls to action only")
    parser.add_argument("--require-rag", action="store_true",
                        help="stop instead of writing claim-free copy when no facts are available")
    return parser.parse_args(argv)


def image_provider(choice: str, settings):
    if choice == "placeholder":
        return PlaceholderImageProvider()
    account, token = settings.require_cloudflare()  # ConfigError if missing
    try:
        return CloudflareFluxProvider(account, token, timeout_s=settings.request_timeout_s)
    except ValueError as exc:
        raise CampaignError(str(exc)) from exc


def review_command(output_dir: Path) -> str:
    """The exact review command for this run's queue (it lives in the output folder)."""
    if Path(output_dir) == Path("outputs"):
        return "python -m campaignforge.review"
    return f"python -m campaignforge.review --output-dir {output_dir}"


def describe(result) -> str:
    """What this run produced, in one line, for the session's short-term memory."""
    bp = result.blueprint
    parts = [f"Created '{bp.campaign_name}' ({bp.duration_days} days, ${bp.total_budget_usd:,.0f})"]
    for brief in bp.creative_briefs:
        parts.append(f"{brief.platform.value}: headline '{brief.headline}', CTA '{brief.cta}'"
                     + (", banner made" if brief.platform.value in result.banners else ", no banner"))
    parts.append(f"{len(result.posts)} posts queued for approval")
    return "; ".join(parts)


def claims_summary(grounding) -> str:
    """One line for the console. Strict mode keeps its original wording."""
    platforms = grounding.platforms.values()
    verbatim = sum(len(p.claims) for p in platforms)
    if grounding.copy_mode != "cited":
        return (f"Cited product claims in copy: {verbatim}; excluded as unverified: "
                f"{len(grounding.excluded)} (see the copy deck)")
    lines = sum(len(p.cited) for p in platforms)
    return (f"Cited product claims in copy: {lines + verbatim} ({lines} cited line(s), "
            f"{verbatim} verbatim fact(s)); excluded as unverified: {len(grounding.excluded)}; "
            f"replaced blueprint drafts: {len(grounding.replaced)} (see the copy deck)")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to a narrow encoding
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        if args.logo and not args.logo.is_file():
            raise CampaignError(f"logo not found: {args.logo}")
        settings = get_settings()
        tracker = CostTracker()
        provider = build_tool_provider(settings, args.provider)
        client = ToolLLMClient(provider, **client_options(settings), tracker=tracker)
        runner = run_campaign_agent if args.mode == "agent" else run_campaign
        memory = None if args.no_memory else BrandMemory(args.memory)
        request = " ".join(args.request)
        extra = {}
        conversation = None
        if args.session:
            conversation = ConversationMemory(args.session, args.sessions_dir, client=client)
            extra["context"] = conversation.context()  # earlier turns, not this request
            conversation.add("user", request)
        grounder = BrandGrounder(
            args.rag_index, build_embedder(settings, provider),
            docs_dir=args.docs, require_claims=args.require_rag, memory=memory,
            tone_overrides=conversation.state.tone if conversation else None,
            copy_mode=args.copy_mode,
        )
        result = runner(
            client,
            request,
            output_dir=args.output_dir,
            budget_usd=args.budget,
            duration_days=args.days,
            do_research=not args.no_research,
            max_posts_per_platform=args.max_posts,
            start_date=args.start_date,
            post_hour=args.post_hour,
            image_provider=image_provider(args.images, settings),
            logo_path=args.logo,
            brand_color=args.brand_color,
            grounder=grounder,
            searcher=searcher_from_settings(settings),
            **extra,
        )
        if conversation is not None:
            conversation.add("assistant", describe(result))
            conversation.set_campaign(CampaignRef(
                request=request, output_dir=str(args.output_dir),
                platforms=[b.platform.value for b in result.blueprint.creative_briefs],
                post_ids=[p["post_id"] for p in result.posts],
                research_notes=(getattr(result, "research_notes", "") or "")[:MAX_NOTES_CHARS]))
    except (CampaignError, ConfigError, LLMError, ValueError, MemoryError_) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    bp = result.blueprint
    print(f"\nModel: {provider.name} / {provider.model}")
    print(f"Campaign: {bp.campaign_name}")
    print(f"Budget: ${bp.total_budget_usd:,.2f} over {bp.duration_days} days "
          "(from the request or the model: check the copy deck assumptions)")
    print(f"Copy deck: {result.copy_deck}\nSchedule:  {result.schedule_csv}")
    for platform, path in result.banners.items():
        print(f"Banner ({platform}): {path}")
    print(f"Posts queued for your approval: {len(result.posts)}")
    if result.mode == "agent":
        print(f"Agent tool calls: {result.agent_tool_calls}; steps finished by code instead: {result.fallback_steps}")
    if result.grounding is not None:
        print(claims_summary(result.grounding))
    if conversation is not None:
        print(f"Session: {args.session} ({conversation.path})")
        for note in conversation.warnings:
            print(f"WARNING: {note}")
    for warning in result.warnings:
        print(f"WARNING: {warning}")
    s = tracker.summary()
    print("\n--- telemetry ---")
    print(f"LLM calls      : {s.calls}")
    print(f"tokens         : prompt={s.prompt_tokens} completion={s.completion_tokens} total={s.total_tokens}")
    cost = f"${s.cost_usd:.6f}" if s.cost_complete else f"${s.cost_usd:.6f}+ (some prices unknown)"
    print(f"equivalent cost: {cost}")
    print(f"total latency  : {s.latency_s:.2f}s, retries: {s.retries}")
    if conversation is not None:
        print(f"Change it later: python -m campaignforge.revise --session {args.session} "
              '"Make the LinkedIn tone more executive and regenerate the banner"')
    print(f"\nNext: {review_command(args.output_dir)}   (then approve ID, then dispatch)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
