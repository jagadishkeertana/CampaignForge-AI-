"""Offline check of the budget tool. No API key needed."""

import json

from campaignforge.llm.tool_types import ToolCall
from campaignforge.tools.budget import build_budget_tool
from campaignforge.tools.registry import ToolRegistry


def main() -> None:
    registry = ToolRegistry()
    registry.register(build_budget_tool())
    # No percentages: the tool decides the split from the benchmarks.
    call = ToolCall(
        name="allocate_budget",
        args={"total_budget_usd": 5000, "duration_days": 14},
    )
    print(json.dumps(registry.execute(call).to_response(), indent=2))


if __name__ == "__main__":
    main()