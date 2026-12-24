"""campaignforge.demo_stream shows a streamed answer as it arrives. Offline: a fake provider."""
import pytest

from campaignforge import demo_stream
from campaignforge.llm.client import LLMClient
from campaignforge.llm.types import StreamChunk, Usage

TOKENS = ["Calmer ", "operations ", "start ", "here."]


class SlowProvider:
    """Before each token it notes what is already on screen, so a script that waited for the
    whole answer would be caught."""
    name, model = "fake", "fake-stream"

    def __init__(self, on_screen):
        self.on_screen, self.seen, self.prompts = on_screen, [], []

    def stream(self, prompt, **_):
        self.prompts.append(prompt)
        for token in TOKENS:
            self.seen.append(self.on_screen())
            yield StreamChunk(text=token)
        yield StreamChunk(usage=Usage(prompt_tokens=5, completion_tokens=4))


@pytest.fixture
def screen(monkeypatch, capsys):
    shown = []

    def on_screen():
        shown.append(capsys.readouterr().out)
        return "".join(shown)

    provider = SlowProvider(on_screen)
    monkeypatch.setattr(demo_stream, "build_client", lambda: LLMClient(provider, sleep=lambda s: None))
    return provider, on_screen


def test_each_token_is_printed_in_order_before_the_next_one_arrives(monkeypatch, screen):
    provider, on_screen = screen
    monkeypatch.setattr("sys.argv", ["demo_stream", "Write", "a post"])
    demo_stream.main()
    assert provider.prompts == ["Write a post"]
    assert provider.seen == ["", "Calmer ", "Calmer operations ", "Calmer operations start "]
    out = on_screen()
    assert out.startswith("".join(TOKENS) + "\n--- telemetry ---")
    assert "provider/model : fake / fake-stream" in out
    assert "prompt=5 completion=4 total=9" in out


def test_without_a_prompt_the_default_one_is_sent(monkeypatch, screen):
    provider, _ = screen
    monkeypatch.setattr("sys.argv", ["demo_stream"])
    demo_stream.main()
    assert "LinkedIn post" in provider.prompts[0]
