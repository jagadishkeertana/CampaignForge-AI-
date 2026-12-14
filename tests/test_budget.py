import csv

import pytest

from campaignforge.llm.tool_types import ToolCall
from campaignforge.tools.budget import build_budget_tool, split_cents
from campaignforge.tools.registry import ToolRegistry

BASE = {"total_budget_usd": 5000, "duration_days": 14}
FIXED = {"linkedin_pct": 50, "instagram_pct": 30, "youtube_pct": 20}


def run(tmp_path, **changes):
    registry = ToolRegistry()
    registry.register(build_budget_tool(output_dir=tmp_path))
    return registry.execute(ToolCall(name="allocate_budget", args={**BASE, **changes}))


def read_rows(tmp_path):
    with (tmp_path / "schedule.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_split_cents_never_loses_money():
    parts = split_cents(100, {"a": 1, "b": 1, "c": 1, "d": 0})
    assert sum(parts.values()) == 100
    assert parts["d"] == 0


def test_split_follows_cost_per_lead(tmp_path):
    channels = run(tmp_path).data["channels"]
    assert channels["youtube"]["split_pct"] == 10.0
    assert channels["instagram"]["split_pct"] == 53.5
    assert channels["linkedin"]["split_pct"] == 36.5


def test_single_platform_gets_everything(tmp_path):
    channels = run(tmp_path, platforms=["linkedin"]).data["channels"]
    assert list(channels) == ["linkedin"]
    assert channels["linkedin"]["spend_usd"] == 5000


def test_supplied_percentages_win(tmp_path):
    data = run(tmp_path, **FIXED).data
    assert data["channels"]["linkedin"]["spend_usd"] == 2500
    assert "supplied" in data["split_method"]


def test_csv_adds_up_and_names_sources(tmp_path):
    run(tmp_path, total_budget_usd=1000.01, duration_days=7)
    rows = read_rows(tmp_path)
    assert sum(round(float(r["spend_usd"]) * 100) for r in rows) == 100001
    assert all(r["benchmark_source"].startswith("https://") for r in rows)


def test_missing_roi_inputs_are_labelled_assumed(tmp_path):
    data = run(tmp_path).data
    assert "ASSUMED" in data["roi"]["value_per_lead_basis"]
    assert "ASSUMED" in data["channels"]["youtube"]["leads_basis"]
    assert "published" in data["channels"]["linkedin"]["leads_basis"]


def test_user_figures_replace_assumptions(tmp_path):
    data = run(
        tmp_path,
        platforms=["linkedin"],
        duration_days=1,
        conversion_rate_pct=10,
        value_per_lead_usd=100,
    ).data
    assert data["total_est_leads"] == 53.25  # 5000 / 9.39 * 10%
    assert data["roi"]["est_value_usd"] == 5325.0
    assert data["roi"]["roi_pct"] == 6.5
    assert "ASSUMED" not in str(data["roi"])


@pytest.mark.parametrize(
    "changes",
    [
        {"linkedin_pct": 100},
        {**FIXED, "linkedin_pct": 60},
        {"total_budget_usd": 0},
        {"total_budget_usd": float("inf")},
        {"duration_days": 0},
        {"platforms": []},
        {"platforms": ["tiktok"]},
        {"value_per_lead_usd": -1},
        {"output_dir": "C:/Windows"},
    ],
)
def test_bad_arguments_write_nothing(tmp_path, changes):
    assert not run(tmp_path, **changes).ok
    assert not (tmp_path / "schedule.csv").exists()