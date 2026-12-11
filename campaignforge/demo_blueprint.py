"""Manual check: turn a raw request into a validated CampaignBlueprint with real Gemini.

Run:  python -m campaignforge.demo_blueprint "your campaign request"
"""
import sys

from campaignforge.blueprint_generator import generate_blueprint
from campaignforge.llm.client import build_client
from campaignforge.llm.tracker import CostTracker


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    request = " ".join(sys.argv[1:]) or (
        "Launch a 2-week lead-gen campaign for our new B2B product "
        "across LinkedIn, Instagram, and YouTube."
    )
    tracker = CostTracker()
    client = build_client(tracker=tracker)
    result = generate_blueprint(client, request)

    print(result.parsed.model_dump_json(indent=2))
    s = tracker.summary()
    print("\n--- telemetry ---")
    print(f"LLM calls      : {s.calls} (repairs needed: {result.repairs})")
    print(f"tokens         : prompt={s.prompt_tokens} completion={s.completion_tokens} total={s.total_tokens}")
    cost = f"${s.cost_usd:.6f}" if s.cost_complete else f"${s.cost_usd:.6f}+ (some prices unknown)"
    print(f"equivalent cost: {cost}")
    print(f"total latency  : {s.latency_s:.2f}s, retries: {s.retries}")


if __name__ == "__main__":
    main()