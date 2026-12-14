"""Define tools and execute the model's requests safely."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from campaignforge.llm.tool_types import ToolCall, ToolResult, ToolSpec

logger = logging.getLogger(__name__)


class ToolError(Exception):
    """An expected failure. Its message IS shown to the model."""


def discard(path) -> None:
    """Delete a leftover temporary file. Never raises: this runs inside error handlers."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


class ToolArgs(BaseModel):
    """Base class for every tool's arguments."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


ArgsT = TypeVar("ArgsT", bound=ToolArgs)


@dataclass(frozen=True)
class Tool(Generic[ArgsT]):
    name: str
    description: str
    args_model: type[ArgsT]
    handler: Callable[[ArgsT], dict[str, Any]]

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.args_model.model_json_schema(),
        )


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any]] = {}

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        tool.spec  # fail now, not mid-conversation, if name/description is bad
        self._tools[tool.name] = tool

    def specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    def execute(self, call: ToolCall) -> ToolResult:
        """Run one requested call. Tool problems come back as results, not crashes."""
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(sorted(self._tools)) or "none"
            return self._failure(call, f"unknown tool. Available tools: {available}")

        try:
            args = tool.args_model.model_validate(call.args)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
                for e in exc.errors(include_url=False, include_input=False)
            )
            return self._failure(call, f"invalid arguments: {problems}")

        try:
            data = tool.handler(args)
            if not isinstance(data, dict):
                raise TypeError("handler must return a dict")
            json.dumps(data, allow_nan=False)  # must be sendable as JSON
        except ToolError as exc:
            return self._failure(call, str(exc))
        except Exception as exc:  # a bug or outage inside the tool
            logger.exception("tool %s crashed", call.name)
            return self._failure(call, f"tool failed internally ({type(exc).__name__})")

        return ToolResult(name=call.name, ok=True, data=data, call_id=call.id)

    @staticmethod
    def _failure(call: ToolCall, message: str) -> ToolResult:
        return ToolResult(name=call.name, ok=False, error=message, call_id=call.id)
