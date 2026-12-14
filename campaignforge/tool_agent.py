"""The tool loop: ask the model, run what it requests, send results back."""

from dataclasses import dataclass

from campaignforge.llm.base import LLMError
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.tool_types import ToolCall, ToolResult
from campaignforge.llm.turns import Message
from campaignforge.tools.registry import ToolRegistry


@dataclass(frozen=True)
class AgentResult:
    text: str
    steps: tuple[tuple[ToolCall, ToolResult], ...]
    model_calls: int
    completed: bool  # False if the iteration limit stopped the run


def run_agent(
    client: ToolLLMClient,
    registry: ToolRegistry,
    request: str,
    *,
    system: str | None = None,
    max_iterations: int = 8,
) -> AgentResult:
    messages = [Message(role="user", text=request)]
    steps: list[tuple[ToolCall, ToolResult]] = []

    for iteration in range(1, max_iterations + 1):
        turn = client.generate_turn(messages, registry.specs(), system=system)
        if not turn.tool_calls:
            if not turn.message.text.strip():
                raise LLMError("Model returned neither text nor a tool call.")
            return AgentResult(turn.message.text, tuple(steps), iteration, True)
        if iteration == max_iterations:
            break  # no turn left to report results, so do not run more tools

        results = []
        for call in turn.tool_calls:
            result = registry.execute(call)
            results.append(result)
            steps.append((call, result))
        messages.append(turn.message)
        messages.append(Message(role="tool", tool_results=tuple(results)))

    return AgentResult(
        "Stopped: reached the iteration limit.", tuple(steps), max_iterations, False
    )