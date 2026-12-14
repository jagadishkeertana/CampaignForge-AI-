from types import SimpleNamespace

from campaignforge.llm.gemini_provider import GeminiProvider


class FakeModels:
    def __init__(self, chunks):
        self._chunks = chunks
        self.calls = []

    def generate_content_stream(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return iter(self._chunks)


def make_provider(chunks):
    models = FakeModels(chunks)
    provider = GeminiProvider(
        api_key="unused", model="test-model", client=SimpleNamespace(models=models)
    )
    return provider, models


def usage(prompt, cand, thoughts=None):
    return SimpleNamespace(
        prompt_token_count=prompt, candidates_token_count=cand, thoughts_token_count=thoughts
    )


def test_streams_text_and_extracts_usage_including_thinking_tokens():
    chunks = [
        SimpleNamespace(text="Hello ", usage_metadata=None),
        SimpleNamespace(text="world", usage_metadata=usage(10, 5, 3)),
    ]
    provider, _ = make_provider(chunks)
    out = list(provider.stream("hi"))
    assert [c.text for c in out] == ["Hello ", "world"]
    assert out[0].usage is None
    assert out[1].usage.prompt_tokens == 10
    assert out[1].usage.completion_tokens == 8  # 5 answer + 3 thinking


def test_none_token_counts_are_treated_as_zero_and_none_text_as_empty():
    chunks = [SimpleNamespace(text=None, usage_metadata=usage(None, None, None))]
    provider, _ = make_provider(chunks)
    (c,) = list(provider.stream("hi"))
    assert c.text == "" and c.usage.total_tokens == 0


def test_model_prompt_and_config_are_passed_to_the_sdk():
    provider, models = make_provider([SimpleNamespace(text="x", usage_metadata=None)])
    list(provider.stream("the prompt", system="sys", temperature=0.2, max_output_tokens=77))
    call = models.calls[0]
    assert call["model"] == "test-model"
    assert call["contents"] == "the prompt"
    assert call["config"].system_instruction == "sys"
    assert call["config"].temperature == 0.2
    assert call["config"].max_output_tokens == 77


def test_exposes_underlying_sdk_client():
    sdk_client = SimpleNamespace(models=FakeModels([]))
    provider = GeminiProvider(
        api_key="unused",
        model="test-model",
        client=sdk_client,
    )

    assert provider.sdk_client is sdk_client