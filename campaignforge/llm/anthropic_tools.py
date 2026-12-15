"""Adds tool calling to the Claude provider.

Conversation mapping (provider-neutral Message -> Claude Messages API):
- user  -> {"role": "user", "content": text}
- model -> {"role": "assistant", "content": <the reply's content blocks, unchanged>}
  Thinking blocks carry a signature and must be sent back exactly as received, or the
  API rejects the follow-up request; keeping the raw blocks guarantees that.
- tool  -> {"role": "user", "content": [tool_result blocks]} (one per tool_use id)

Tool choice is left on "auto": forcing a tool is rejected by current Claude models, and
the registry validates every argument with Pydantic anyway.
"""

import json
from typing import Any

from campaignforge.llm.anthropic_provider import (
    AnthropicProvider,
    check_stop,
    translate,
    usage_from,
)
from campaignforge.llm.base import LLMError
from campaignforge.llm.tool_types import ToolCall, ToolSpec
from campaignforge.llm.turns import Message, ModelTurn


def _block_to_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    to_dict = getattr(block, "to_dict", None)  # anthropic BaseModel (drops unset fields)
    if callable(to_dict):
        return to_dict()
    return block.model_dump(exclude_none=True)


def _to_message(message: Message) -> dict[str, Any]:
    if message.role == "user":
        return {"role": "user", "content": message.text}
    if message.role == "model":
        return {"role": "assistant", "content": message.provider_raw}
    blocks = []
    for r in message.tool_results:
        if not r.call_id:
            raise LLMError(f"tool result for {r.name} has no tool_use id")
        blocks.append({
            "type": "tool_result",
            "tool_use_id": r.call_id,
            "content": json.dumps(r.to_response(), ensure_ascii=False, default=str),
            "is_error": not r.ok,
        })
    return {"role": "user", "content": blocks}


def to_tool_param(spec: ToolSpec) -> dict[str, Any]:
    schema = dict(spec.parameters) or {"type": "object", "properties": {}}
    schema.setdefault("type", "object")
    return {"name": spec.name, "description": spec.description, "input_schema": schema}


class AnthropicToolProvider(AnthropicProvider):
    def generate_turn(
        self, messages: list[Message], tools: list[ToolSpec], *, system: str | None = None
    ) -> ModelTurn:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._default_max_tokens,
            "messages": [_to_message(m) for m in messages],
        }
        if tools:
            kwargs["tools"] = [to_tool_param(t) for t in tools]
        if system:
            kwargs["system"] = system
        try:
            response = self._client.messages.create(**kwargs)
        except Exception as exc:
            translated = translate(exc)
            if translated is None:
                raise
            raise translated from exc

        check_stop(getattr(response, "stop_reason", None))
        blocks = list(response.content or [])
        if not blocks:
            raise LLMError(f"Claude returned an empty reply ({response.stop_reason}).")
        text = "".join(b.text for b in blocks if getattr(b, "type", "") == "text" and b.text)
        calls = tuple(
            ToolCall(name=b.name, args=dict(b.input or {}), id=b.id)
            for b in blocks
            if getattr(b, "type", "") == "tool_use"
        )
        return ModelTurn(
            message=Message(
                role="model", text=text, provider_raw=[_block_to_dict(b) for b in blocks]
            ),
            tool_calls=calls,
            usage=usage_from(response.usage),
        )
