import pytest

from campaignforge.config import ConfigError, Settings
from campaignforge.llm.base import LLMError
from campaignforge.llm.client import LLMClient, build_client
from campaignforge.llm.gemini_provider import GeminiProvider
from campaignforge.llm.types import StreamChunk, Usage


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, chunks):
        self._chunks = chunks
        self.last_kwargs = None

    def stream(self, prompt, **kwargs):
        self.last_kwargs = {"prompt": prompt, **kwargs}
        yield from self._chunks


def test_joins_chunks_and_reports_usage():
    chunks = [
        StreamChunk(text="Hello "),
        StreamChunk(text="world", usage=Usage(prompt_tokens=4, completion_tokens=2)),
    ]
    resp = LLMClient(FakeProvider(chunks)).generate("hi")
    assert resp.text == "Hello world"
    assert resp.usage.total_tokens == 6
    assert resp.provider == "fake" and resp.model == "fake-1"
    assert resp.latency_s >= 0
    assert resp.time_to_first_token_s is not None


def test_on_token_called_for_each_nonempty_chunk_in_order():
    seen = []
    chunks = [StreamChunk(text="a"), StreamChunk(text=""), StreamChunk(text="b")]
    LLMClient(FakeProvider(chunks)).generate("x", on_token=seen.append)
    assert seen == ["a", "b"]


def test_usage_arriving_on_an_empty_final_chunk_is_kept():
    chunks = [StreamChunk(text="ok"), StreamChunk(usage=Usage(prompt_tokens=9, completion_tokens=1))]
    resp = LLMClient(FakeProvider(chunks)).generate("x")
    assert resp.usage.prompt_tokens == 9


def test_empty_answer_raises_llm_error():
    with pytest.raises(LLMError):
        LLMClient(FakeProvider([StreamChunk(text="  ")])).generate("x")


def test_generation_parameters_are_forwarded():
    p = FakeProvider([StreamChunk(text="ok")])
    LLMClient(p).generate("hello", system="be brief", temperature=0.1, max_output_tokens=50)
    assert p.last_kwargs == {
        "prompt": "hello", "system": "be brief", "temperature": 0.1,
        "max_output_tokens": 50, "response_schema": None,
    }


def test_build_client_requires_a_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        build_client(Settings(_env_file=None))


def test_build_client_gemini_with_key_makes_a_gemini_provider(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = build_client(Settings(_env_file=None, gemini_api_key="fake-key"))
    assert isinstance(client._provider, GeminiProvider)


def test_build_client_unsupported_provider_is_explicit():
    with pytest.raises(LLMError, match="not implemented"):
        build_client(Settings(_env_file=None, default_provider="openai"))