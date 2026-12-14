from types import SimpleNamespace

from google.genai import types

from campaignforge.llm.base import LLMTransientError
from campaignforge.llm.gemini_tools import GeminiToolProvider
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.tool_agent import run_agent
from campaignforge.tools.budget import build_budget_tool
from campaignforge.tools.registry import ToolRegistry

ARGS = {"total_budget_usd": 5000, "duration_days": 14}


def reply(*parts):
    content = types.Content(role="model", parts=list(parts))
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


def call_part():
    return types.Part(
        function_call=types.FunctionCall(id="c1", name="allocate_budget", args=ARGS),
        thought_signature=b"signature",
    )


class FakeSDK:
    """Stands in for genai.Client; replays scripted replies."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        self.requests.append(kwargs)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def setup(tmp_path, *replies):
    sdk = FakeSDK(*replies)
    provider = GeminiToolProvider(api_key="x", model="m", client=sdk)
    registry = ToolRegistry()
    registry.register(build_budget_tool(output_dir=tmp_path))
    return sdk, provider, registry


def test_loop_runs_tool_and_returns_signature(tmp_path):
    sdk, provider, registry = setup(
        tmp_path, reply(call_part()), reply(types.Part(text="Done."))
    )
    result = run_agent(ToolLLMClient(provider), registry, "plan")

    assert (result.text, result.model_calls, result.completed) == ("Done.", 2, True)
    assert result.steps[0][1].ok
    _, model_turn, tool_turn = sdk.requests[1]["contents"]
    assert model_turn.parts[0].thought_signature == b"signature"
    assert tool_turn.parts[0].function_response.id == "c1"
    assert (tmp_path / "schedule.csv").exists()


def test_loop_stops_at_limit(tmp_path):
    sdk, provider, registry = setup(tmp_path, *[reply(call_part()) for _ in range(3)])
    result = run_agent(ToolLLMClient(provider), registry, "plan", max_iterations=3)

    assert not result.completed
    assert len(sdk.requests) == 3
    assert len(result.steps) == 2  # the last request is not executed


def test_retry_repeats_the_model_call_not_the_tool(tmp_path):
    sdk, provider, registry = setup(
        tmp_path,
        reply(call_part()),
        LLMTransientError("busy"),
        reply(types.Part(text="Done.")),
    )
    client = ToolLLMClient(provider, sleep=lambda s: None)
    result = run_agent(client, registry, "plan")

    assert len(sdk.requests) == 3
    assert len(result.steps) == 1
