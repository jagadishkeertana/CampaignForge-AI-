import pytest

from campaignforge.llm.client import LLMClient
from campaignforge.llm.pricing import PRICES, ModelPrice, estimate_cost
from campaignforge.llm.tracker import CostTracker
from campaignforge.llm.types import StreamChunk, Usage

PRICES_FOR_TEST = {("fake", "f-1"): ModelPrice(input_per_million=2.0, output_per_million=10.0, source="test")}


class FakeProvider:
    name = "fake"
    model = "f-1"

    def __init__(self, usage):
        self._usage = usage

    def stream(self, prompt, **kwargs):
        yield StreamChunk(text="hello", usage=self._usage)


def test_cost_math_is_per_million_tokens():
    usage = Usage(prompt_tokens=500_000, completion_tokens=100_000)
    # 0.5M * $2 + 0.1M * $10 = $1 + $1 = $2
    assert estimate_cost("fake", "f-1", usage, PRICES_FOR_TEST) == pytest.approx(2.0)


def test_unknown_model_has_no_cost():
    assert estimate_cost("fake", "nope", Usage(prompt_tokens=10), PRICES_FOR_TEST) is None


def test_default_table_contains_the_model_we_use():
    assert ("gemini", "gemini-3.5-flash-lite") in PRICES


def test_client_attaches_cost_and_records_into_tracker():
    tracker = CostTracker()
    client = LLMClient(
        FakeProvider(Usage(prompt_tokens=1_000_000, completion_tokens=0)),
        tracker=tracker, prices=PRICES_FOR_TEST,
    )
    resp = client.generate("hi", label="planner")
    assert resp.cost_usd == pytest.approx(2.0)
    (rec,) = tracker.records
    assert rec.label == "planner" and rec.cost_usd == pytest.approx(2.0)


def test_summary_totals_and_per_label_breakdown():
    tracker = CostTracker()
    client = LLMClient(
        FakeProvider(Usage(prompt_tokens=1_000_000, completion_tokens=100_000)),
        tracker=tracker, prices=PRICES_FOR_TEST,
    )
    client.generate("a", label="planner")
    client.generate("b", label="planner")
    client.generate("c", label="critic")
    s = tracker.summary()
    assert s.calls == 3
    assert s.prompt_tokens == 3_000_000 and s.completion_tokens == 300_000
    assert s.total_tokens == 3_300_000
    assert s.cost_usd == pytest.approx(9.0)  # 3 * (2 + 1)
    assert s.cost_complete is True
    assert s.by_label["planner"].calls == 2 and s.by_label["critic"].calls == 1


def test_summary_flags_incomplete_cost_when_a_price_is_missing():
    tracker = CostTracker()
    client = LLMClient(FakeProvider(Usage(prompt_tokens=10, completion_tokens=5)), tracker=tracker, prices={})
    resp = client.generate("x")
    assert resp.cost_usd is None
    s = tracker.summary()
    assert s.cost_complete is False and s.cost_usd == 0.0 and s.total_tokens == 15


def test_reset_clears_records():
    tracker = CostTracker()
    LLMClient(FakeProvider(Usage()), tracker=tracker).generate("x")
    assert tracker.summary().calls == 1
    tracker.reset()
    assert tracker.summary().calls == 0