"""Real Gemini check of the tool loop. Uses your API key."""

import sys
from datetime import datetime

from campaignforge.config import get_settings
from campaignforge.llm.gemini_tools import GeminiToolProvider
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.tool_agent import run_agent
from campaignforge.tools.budget import build_budget_tool
from campaignforge.tools.publisher import build_publish_tool, default_queue
from campaignforge.tools.registry import ToolRegistry

SYSTEM = (
    "You are a marketing assistant. Use allocate_budget for all budget maths; never "
    "calculate it yourself. If the user gave no total budget, ask for it before "
    "budgeting. State clearly which figures are assumed. Use schedule_post to queue "
    "posts. Never invent product features, offers, speakers, dates or scarcity. "
    "Posts are only queued for approval; never say they were published."
)
DEFAULT_REQUEST = (
    "Write a short LinkedIn post announcing our webinar and schedule it for "
    "tomorrow at 10 am."
)


def main() -> None:
    settings = get_settings()
    provider = GeminiToolProvider(
        api_key=settings.require_key("gemini"),
        model=settings.gemini_model,
        timeout_s=settings.request_timeout_s,
    )
    client = ToolLLMClient(provider, max_retries=settings.max_retries)
    registry = ToolRegistry()
    registry.register(build_budget_tool())
    registry.register(build_publish_tool(default_queue()))

    # the model has no clock, so tell it the local time and UTC offset
    now = datetime.now().astimezone().isoformat(timespec="minutes")
    request = " ".join(sys.argv[1:]) or DEFAULT_REQUEST
    result = run_agent(
        client, registry, request, system=f"{SYSTEM} The current time is {now}."
    )

    for call, outcome in result.steps:
        detail = outcome.data if call.name == "schedule_post" else "ok"
        print(f"TOOL {call.name} {call.args} -> {detail if outcome.ok else outcome.error}")
    print(f"\n{result.text}\n")
    print(f"model calls: {result.model_calls}, completed: {result.completed}")


if __name__ == "__main__":
    main()
