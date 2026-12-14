"""Adds tool calling to the Gemini provider."""

from google.genai import types

from campaignforge.llm.base import LLMError
from campaignforge.llm.gemini_provider import GeminiProvider, _extract_usage, _translate
from campaignforge.llm.tool_types import ToolCall, ToolSpec
from campaignforge.llm.turns import Message, ModelTurn
from campaignforge.llm.types import Usage


def _to_content(message: Message) -> types.Content:
    if message.role == "user":
        return types.Content(role="user", parts=[types.Part(text=message.text)])
    if message.role == "model":
        return message.provider_raw  # unchanged, so thought signatures survive
    parts = [
        types.Part(
            function_response=types.FunctionResponse(
                id=r.call_id, name=r.name, response=r.to_response()
            )
        )
        for r in message.tool_results
    ]
    return types.Content(role="user", parts=parts)


class GeminiToolProvider(GeminiProvider):
    def generate_turn(
        self, messages: list[Message], tools: list[ToolSpec], *, system: str | None = None
    ) -> ModelTurn:
        declarations = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.parameters,
            )
            for t in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,
            tools=[types.Tool(function_declarations=declarations)],
        )
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=[_to_content(m) for m in messages],
                config=config,
            )
        except Exception as exc:
            translated = _translate(exc)
            if translated is None:
                raise
            raise translated from exc

        candidate = response.candidates[0] if response.candidates else None
        content = candidate.content if candidate else None
        if content is None or not content.parts:
            reason = candidate.finish_reason if candidate else "no candidates"
            raise LLMError(f"Gemini returned an empty reply ({reason}).")

        text = "".join(p.text for p in content.parts if p.text and not p.thought)
        calls = tuple(
            ToolCall(
                name=p.function_call.name,
                args=dict(p.function_call.args or {}),
                id=p.function_call.id,
            )
            for p in content.parts
            if p.function_call
        )
        return ModelTurn(
            message=Message(role="model", text=text, provider_raw=content),
            tool_calls=calls,
            usage=_extract_usage(response) or Usage(),
        )