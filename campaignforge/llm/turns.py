"""Provider-neutral conversation types for tool calling."""

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from campaignforge.llm.tool_types import ToolCall, ToolResult, ToolSpec
from campaignforge.llm.types import Usage


@dataclass(frozen=True)
class Message:
    """One entry of conversation history."""

    role: Literal["user", "model", "tool"]
    text: str = ""
    tool_results: tuple[ToolResult, ...] = ()
    provider_raw: Any = None  # the model's reply exactly as received


@dataclass(frozen=True)
class ModelTurn:
    """What the model answered: text, tool calls, or both."""

    message: Message
    tool_calls: tuple[ToolCall, ...]
    usage: Usage


class ToolProvider(Protocol):
    name: str
    model: str

    def generate_turn(
        self, messages: list[Message], tools: list[ToolSpec], *, system: str | None = None
    ) -> ModelTurn: ...