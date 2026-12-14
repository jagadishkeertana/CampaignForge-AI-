"""Command line: python -m campaignforge.run_campaign "your campaign request" """

import argparse
import sys
from datetime import date
from pathlib import Path

from campaignforge.config import ConfigError, get_settings
from campaignforge.llm.base import LLMError
from campaignforge.llm.gemini_tools import GeminiToolProvider
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.tracker import CostTracker
from campaignforge.campaign_agent import run_campaign_agent
from campaignforge.orchestrator import CampaignError, run_campaign
from campaignforge.tools.banner import (
    DEFAULT_BRAND_COLOR,
    CloudflareFluxProvider,
    PlaceholderImageProvider,
)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="run_campaign", description=__doc__)
    parser.add_argument("request", nargs="+", help="the campaign request, in plain English")
    parser.add_argument("--budget", type=float, help="total budget in USD (overrides the model)")
    parser.add_argument("--days", type=int, help="duration in days (overrides the model)")
    parser.add_argument(
        "--mode", choices=["agent", "pipeline"], default="agent",
        help="agent: the model calls all four tools (default); pipeline: fixed code steps",
    )
    parser.add_argument("--no-research", action="store_true", help="skip web search")
    parser.add_argument("--images", choices=["placeholder", "flux"], default="placeholder")
    parser.add_argument("--logo", type=Path, help="logo image for the watermark")
    parser.add_argument("--brand-color", default=DEFAULT_BRAND_COLOR, help="#RRGGBB")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--start-date", type=date.fromisoformat, help="YYYY-MM-DD (default: tomorrow)")
    parser.add_argument("--max-posts", type=int, default=3, help="posts queued per platform")
    parser.add_argument("--post-hour", type=int, default=10, help="local hour, 0-23")
    return parser.parse_args(argv)


def image_provider(choice: str, settings):
    if choice == "placeholder":
        return PlaceholderImageProvider()
    account, token = settings.require_cloudflare()  # ConfigError if missing
    try:
        return CloudflareFluxProvider(account, token, timeout_s=settings.request_timeout_s)
    except ValueError as exc:
        raise CampaignError(str(exc)) from exc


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
        provider = GeminiToolProvider(
            api_key=settings.require_key("gemini"),
            model=settings.gemini_model,
            timeout_s=settings.request_timeout_s,
        )
        client = ToolLLMClient(provider, max_retries=settings.max_retries, tracker=tracker)
        runner = run_campaign_agent if args.mode == "agent" else run_campaign
        result = runner(
            client,
            " ".join(args.request),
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
        )
    except (CampaignError, ConfigError, LLMError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    bp = result.blueprint
    print(f"\nCampaign: {bp.campaign_name}")
    print(f"Budget: ${bp.total_budget_usd:,.2f} over {bp.duration_days} days "
          "(from the request or the model: check the copy deck assumptions)")
    print(f"Copy deck: {result.copy_deck}\nSchedule:  {result.schedule_csv}")
    for platform, path in result.banners.items():
        print(f"Banner ({platform}): {path}")
    print(f"Posts queued for your approval: {len(result.posts)}")
    if result.mode == "agent":
        print(f"Agent tool calls: {result.agent_tool_calls}; steps finished by code instead: {result.fallback_steps}")
    for warning in result.warnings:
        print(f"WARNING: {warning}")
    s = tracker.summary()
    print("\n--- telemetry ---")
    print(f"LLM calls      : {s.calls}")
    print(f"tokens         : prompt={s.prompt_tokens} completion={s.completion_tokens} total={s.total_tokens}")
    cost = f"${s.cost_usd:.6f}" if s.cost_complete else f"${s.cost_usd:.6f}+ (some prices unknown)"
    print(f"equivalent cost: {cost}")
    print(f"total latency  : {s.latency_s:.2f}s, retries: {s.retries}")
    print("\nNext: python -m campaignforge.review   (then approve ID, then dispatch)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
