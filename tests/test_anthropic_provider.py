"""Claude provider, tool turns and provider factory. Fake SDK clients: no network, no key."""

import json
from types import SimpleNamespace as NS

import anthropic
import httpx2 as httpx
import numpy as np
import pytest

from campaignforge.config import ConfigError, Settings
from campaignforge.llm.anthropic_provider import AnthropicProvider, translate
from campaignforge.llm.anthropic_tools import AnthropicToolProvider
from campaignforge.llm.base import LLMError, LLMTransientError
from campaignforge.llm.client import LLMClient, build_client
from campaignforge.llm.factory import build_embedder, build_tool_provider
from campaignforge.llm.pricing import estimate_cost
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.llm.tool_types import ToolResult, ToolSpec
from campaignforge.llm.turns import Message
from campaignforge.llm.types import Usage
from campaignforge.rag.embeddings import UnavailableEmbedder
from campaignforge.rag.ingest import Chunk
from campaignforge.rag.store import HybridIndex
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.tool_agent import run_agent
from campaignforge.tools.budget import build_budget_tool
from campaignforge.tools.registry import ToolRegistry

REQ = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


# ---- fakes -----------------------------------------------------------------------

def start(inp=10, cache_write=0, cache_read=0):
    usage = NS(input_tokens=inp, output_tokens=1, cache_creation_input_tokens=cache_write,
               cache_read_input_tokens=cache_read)
    return NS(type="message_start", message=NS(usage=usage))


def text(t):
    return NS(type="content_block_delta", index=0, delta=NS(type="text_delta", text=t))


def thinking(t):
    return NS(type="content_block_delta", index=0, delta=NS(type="thinking_delta", thinking=t))


def end(out, stop="end_turn"):
    return NS(type="message_delta", delta=NS(stop_reason=stop), usage=NS(output_tokens=out))


class FakeMessages:
    def __init__(self, replies):
        self.replies = list(replies)  # event lists (stream) or Message-like objects
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return iter(reply) if kwargs.get("stream") else reply


def provider(replies, cls=AnthropicProvider, **kw):
    messages = FakeMessages(replies)
    return cls(api_key="unused", model="claude-test", client=NS(messages=messages), **kw), messages


def status_error(code):
    response = httpx.Response(code, request=REQ, json={"error": {"message": f"boom {code}"}})
    return anthropic.APIStatusError(f"boom {code}", response=response,
                                    body={"error": {"message": f"boom {code}"}})


# ---- streaming and structured output -------------------------------------------

def test_streams_text_only_and_reports_cumulative_usage_with_cache_tokens():
    p, _ = provider([[start(10, cache_write=5, cache_read=7), thinking("hmm"), text("Hello "),
                      text("world"), end(42)]])
    chunks = list(p.stream("hi"))
    assert "".join(c.text for c in chunks) == "Hello world"
    final = [c.usage for c in chunks if c.usage][-1]
    assert final == Usage(prompt_tokens=22, completion_tokens=42)


def test_request_never_sends_temperature_and_sets_max_tokens_and_system():
    p, sdk = provider([[start(), text("x"), end(1)]], default_max_tokens=9000)
    list(p.stream("the prompt", system="sys", temperature=0.2))
    call = sdk.calls[0]
    assert "temperature" not in call and "top_p" not in call
    assert call["max_tokens"] == 9000 and call["system"] == "sys" and call["model"] == "claude-test"
    assert call["messages"] == [{"role": "user", "content": "the prompt"}]
    assert "output_config" not in call
    list(provider([[start(), text("x"), end(1)]])[0].stream("p", max_output_tokens=77))


def test_structured_output_sends_a_claude_compatible_schema():
    p, sdk = provider([[start(), text("{}"), end(1)]])
    list(p.stream("p", response_schema=CampaignBlueprint.model_json_schema()))
    fmt = sdk.calls[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    dumped = json.dumps(fmt["schema"])
    for unsupported in ('"minLength"', '"maxLength"', '"minimum"', '"maximum"'):
        assert unsupported not in dumped
    assert fmt["schema"]["additionalProperties"] is False


def test_generate_structured_validates_and_repairs_with_claude(valid_blueprint):
    bad = dict(valid_blueprint, channel_split={"youtube_pct": 50, "instagram_pct": 50,
                                                "linkedin_pct": 50})
    p, sdk = provider([
        [start(), text(json.dumps(bad)), end(5)],
        [start(), text(json.dumps(valid_blueprint)), end(5)],
    ])
    result = LLMClient(p, sleep=lambda _: None).generate_structured("req", CampaignBlueprint)
    assert result.repairs == 1 and result.parsed.total_budget_usd == 12000
    assert "add up to 100" in sdk.calls[1]["messages"][0]["content"]


@pytest.mark.parametrize("stop, match", [("refusal", "declined"), ("max_tokens", "max_tokens")])
def test_incomplete_answers_fail_loudly(stop, match):
    p, _ = provider([[start(), text('{"half": '), end(3, stop)]])
    with pytest.raises(LLMError, match=match):
        list(p.stream("p"))


@pytest.mark.parametrize("exc, transient", [
    (status_error(429), True), (status_error(529), True), (status_error(503), True),
    (status_error(400), False), (status_error(401), False),
    (anthropic.APITimeoutError(request=REQ), True),
    (anthropic.APIConnectionError(request=REQ), True),
])
def test_errors_are_translated(exc, transient):
    out = translate(exc)
    assert isinstance(out, LLMTransientError) is transient and isinstance(out, LLMError)


def test_client_retries_overloaded_then_succeeds():
    p, sdk = provider([status_error(529), [start(), text("ok"), end(1)]])
    waits = []
    resp = LLMClient(p, sleep=waits.append, jitter=lambda a, b: b).generate("p")
    assert resp.text == "ok" and resp.attempts == 2 and len(waits) == 1


def test_unknown_exceptions_are_not_hidden():
    p, _ = provider([ValueError("bug")])
    with pytest.raises(ValueError):
        list(p.stream("p"))


def test_sdk_client_has_its_own_retries_disabled():
    p = AnthropicProvider(api_key="sk-test", model="m", timeout_s=12)
    assert p.sdk_client.max_retries == 0


# ---- tool turns ------------------------------------------------------------------

def block(**kw):
    return NS(**kw, to_dict=lambda: {k: v for k, v in kw.items()})


def message(blocks, stop="tool_use", inp=20, out=8):
    return NS(content=blocks, stop_reason=stop, usage=NS(
        input_tokens=inp, output_tokens=out, cache_creation_input_tokens=0, cache_read_input_tokens=0))


SPEC = ToolSpec(name="lookup", description="Looks something up.",
                parameters={"type": "object", "properties": {"q": {"type": "string"}}})


def test_tool_turn_parses_calls_and_keeps_raw_blocks_including_thinking():
    raw = [block(type="thinking", thinking="plan", signature="sig=="),
           block(type="text", text="Checking."),
           block(type="tool_use", id="toolu_1", name="lookup", input={"q": "x"})]
    p, sdk = provider([message(raw)], cls=AnthropicToolProvider)
    turn = p.generate_turn([Message(role="user", text="go")], [SPEC], system="sys")
    assert turn.message.text == "Checking."
    assert [(c.name, c.args, c.id) for c in turn.tool_calls] == [("lookup", {"q": "x"}, "toolu_1")]
    assert turn.message.provider_raw[0] == {"type": "thinking", "thinking": "plan", "signature": "sig=="}
    assert turn.usage == Usage(prompt_tokens=20, completion_tokens=8)
    call = sdk.calls[0]
    assert call["tools"][0]["input_schema"]["type"] == "object"
    assert "tool_choice" not in call and "temperature" not in call and call["system"] == "sys"


def test_history_is_mapped_to_claude_messages():
    raw = [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}]
    history = [
        Message(role="user", text="go"),
        Message(role="model", provider_raw=raw),
        Message(role="tool", tool_results=(
            ToolResult(name="lookup", ok=True, data={"v": 1}, call_id="toolu_1"),
            ToolResult(name="lookup", ok=False, error="bad args", call_id="toolu_2"),
        )),
    ]
    p, sdk = provider([message([block(type="text", text="done")], stop="end_turn")],
                      cls=AnthropicToolProvider)
    p.generate_turn(history, [SPEC])
    sent = sdk.calls[0]["messages"]
    assert sent[0] == {"role": "user", "content": "go"}
    assert sent[1] == {"role": "assistant", "content": raw}
    ok, err = sent[2]["content"]
    assert sent[2]["role"] == "user"
    assert ok["tool_use_id"] == "toolu_1" and not ok["is_error"]
    assert json.loads(ok["content"]) == {"result": {"v": 1}}
    assert err["is_error"] and json.loads(err["content"]) == {"error": "bad args"}


def test_tool_result_without_id_is_rejected():
    p, _ = provider([], cls=AnthropicToolProvider)
    bad = Message(role="tool", tool_results=(ToolResult(name="x", ok=True, data={}),))
    with pytest.raises(LLMError, match="no tool_use id"):
        p.generate_turn([Message(role="user", text="go"), bad], [SPEC])


def test_empty_or_truncated_tool_replies_fail():
    p, _ = provider([message([], stop="end_turn")], cls=AnthropicToolProvider)
    with pytest.raises(LLMError, match="empty"):
        p.generate_turn([Message(role="user", text="go")], [SPEC])
    p, _ = provider([message([block(type="text", text="x")], stop="max_tokens")],
                    cls=AnthropicToolProvider)
    with pytest.raises(LLMError, match="max_tokens"):
        p.generate_turn([Message(role="user", text="go")], [SPEC])


def test_full_tool_loop_runs_the_real_budget_tool(tmp_path):
    args = {"total_budget_usd": 3000, "duration_days": 14, "platforms": ["linkedin", "youtube"]}
    p, sdk = provider([
        message([block(type="tool_use", id="toolu_b", name="allocate_budget", input=args)]),
        message([block(type="text", text="Budget allocated.")], stop="end_turn"),
    ], cls=AnthropicToolProvider)
    registry = ToolRegistry()
    registry.register(build_budget_tool(output_dir=tmp_path))
    result = run_agent(ToolLLMClient(p, sleep=lambda _: None), registry, "plan it")
    assert result.completed and result.text == "Budget allocated."
    assert result.steps[0][1].ok and (tmp_path / "schedule.csv").exists()
    reply = sdk.calls[1]["messages"][2]["content"][0]
    assert reply["tool_use_id"] == "toolu_b" and not reply["is_error"]


# ---- factory, settings, pricing ---------------------------------------------------

def no_env(monkeypatch):
    for name in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_factory_builds_claude_and_needs_its_key(monkeypatch):
    no_env(monkeypatch)
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        build_tool_provider(Settings(_env_file=None, default_provider="anthropic"))
    built = build_client(Settings(_env_file=None, default_provider="anthropic",
                                  anthropic_api_key="sk-test", anthropic_model="claude-x"))
    assert isinstance(built._provider, AnthropicToolProvider) and built._provider.model == "claude-x"


def test_claude_api_key_alias_is_accepted(monkeypatch):
    no_env(monkeypatch)
    monkeypatch.setenv("CLAUDE_API_KEY", "sk-alias")
    assert Settings(_env_file=None).require_key("anthropic") == "sk-alias"
    assert "sk-alias" not in repr(Settings(_env_file=None))


def test_explicit_provider_overrides_the_default(monkeypatch):
    no_env(monkeypatch)
    settings = Settings(_env_file=None, gemini_api_key="g", anthropic_api_key="a")
    assert build_tool_provider(settings, "anthropic").name == "anthropic"
    assert build_tool_provider(settings).name == "gemini"
    with pytest.raises(LLMError, match="not implemented"):
        build_tool_provider(settings, "openai")


def test_embeddings_without_a_gemini_key_degrade_to_keyword_search(monkeypatch):
    no_env(monkeypatch)
    embedder = build_embedder(Settings(_env_file=None, anthropic_api_key="a"))
    assert isinstance(embedder, UnavailableEmbedder)
    chunks = [Chunk("c1", "Product Fact Sheet", 1, "Exports reports to CSV every night."),
              Chunk("c2", "Product Fact Sheet", 2, "Brand colours are navy and blue.")]
    index = HybridIndex(chunks, np.eye(2, dtype="float32"), embedder.name)
    found = index.search("csv reports", embedder, top_k=1)
    assert found.degraded and found.hits[0].chunk.chunk_id == "c1"


def test_claude_with_a_gemini_key_still_uses_gemini_embeddings(monkeypatch):
    no_env(monkeypatch)
    settings = Settings(_env_file=None, anthropic_api_key="a", gemini_api_key="g")
    assert build_embedder(settings, build_tool_provider(settings, "anthropic")).name.startswith(
        "gemini-embedding")


def test_claude_price_is_known():
    cost = estimate_cost("anthropic", "claude-sonnet-5-5",
                         Usage(prompt_tokens=1_000_000, completion_tokens=100_000))
    assert cost == pytest.approx(3.0)
