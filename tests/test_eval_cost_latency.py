"""Pillar 6 benchmark columns "latency" and "cost": how they are measured and reported.

Added in Phase B for traceability (docs/PILLAR6_TRACEABILITY.md): cost per campaign is the
writer + critic calls of the run (the judge is reported apart), and latency is per run.
"""
from __future__ import annotations

import pytest

from campaignforge.evals import report as R
from campaignforge.evals.run import _usage
from campaignforge.llm.tracker import CostTracker
from campaignforge.llm.types import LLMResponse, Usage

try:
    from tests.eval_fakes import record
except ImportError:  # pragma: no cover
    from eval_fakes import record


def response(cost: float, tokens: int = 100) -> LLMResponse:
    return LLMResponse(text="x", provider="fake", model="m", usage=Usage(prompt_tokens=tokens, completion_tokens=0),
                       latency_s=0.1, cost_usd=cost)


def test_usage_splits_writer_and_critic_and_sums_to_the_campaign_cost():
    tracker = CostTracker()
    for label, cost in (("blueprint", 0.002), ("writer", 0.003), ("critic", 0.001), ("critic", 0.0005)):
        tracker.record(response(cost), label)
    u = _usage(tracker)
    assert u["llm_calls"] == 4 and u["critic_calls"] == 2 and u["writer_calls"] == 2
    assert u["cost_usd"] == pytest.approx(0.0065)
    assert u["writer_cost_usd"] + u["critic_cost_usd"] == pytest.approx(u["cost_usd"])
    assert u["critic_tokens"] == 200 and u["tokens"] == 400 and u["cost_complete"] is True


def test_unknown_price_marks_the_cost_incomplete():
    tracker = CostTracker()
    tracker.record(LLMResponse(text="x", provider="fake", model="m", usage=Usage(), latency_s=0.1), "writer")
    assert _usage(tracker)["cost_complete"] is False


def test_latency_and_cost_rows_per_mode_exclude_the_judge_and_degraded_runs():
    runs = [record("s1", "loop", 1, latency=10, cost=0.004, calls=6, judge=8.0),
            record("s2", "loop", 1, latency=30, cost=0.002, calls=4, judge=7.0),
            record("s3", "loop", 1, latency=99, cost=0.900, calls=50, judge=9.0, status="degraded")]
    rows = {name: s for name, s, _ in R.main_rows(runs, set())}
    assert rows["Latency p50"].mean == 20 and rows["Latency mean"].mean == 20
    assert rows["Cost per campaign (writer + critic)"].mean == pytest.approx(0.003)
    assert rows["LLM calls per campaign"].mean == 5
    assert rows["Judge calls per run (excluded above)"].mean == 1
