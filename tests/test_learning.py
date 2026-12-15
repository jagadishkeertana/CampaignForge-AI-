import pytest

from campaignforge.llm.tool_types import ToolCall
from campaignforge.tools.budget import build_budget_tool, proportional_with_floor
from campaignforge.tools.registry import ToolRegistry

HEADER = "platform,spend_usd,leads\n"


def run(tmp_path, rows=None, header=HEADER, **changes):
    if rows is not None:
        (tmp_path / "results.csv").write_text(header + rows, encoding="utf-8-sig")
    registry = ToolRegistry()
    registry.register(build_budget_tool(output_dir=tmp_path))
    args = {"total_budget_usd": 5000, "duration_days": 14, **changes}
    return registry.execute(ToolCall(name="allocate_budget", args=args))


def share(result, platform):
    return result.data["channels"][platform]["split_pct"]


@pytest.mark.parametrize("rows", [None, "", "\n\n", "linkedin,0,0\n"])
def test_no_results_means_benchmark_split(tmp_path, rows):
    assert share(run(tmp_path, rows), "linkedin") == 36.5


def test_good_results_raise_a_share(tmp_path):
    result = run(tmp_path, "linkedin,2000,40\n")  # $50 a lead
    assert share(result, "linkedin") > 36.5
    assert "learned" in result.data["channels"]["linkedin"]["leads_basis"]


def test_spend_without_leads_lowers_a_share(tmp_path):
    assert share(run(tmp_path, "instagram,3000,0\n"), "instagram") < 53.5


def test_repeated_rows_are_added_together(tmp_path):
    one = share(run(tmp_path, "linkedin,2000,40\n"), "linkedin")
    two = share(run(tmp_path, " LinkedIn ,1000,20\nlinkedin,1000,20\n"), "linkedin")
    assert one == two


def test_tiny_results_do_not_move_an_unsourced_channel(tmp_path):
    assert share(run(tmp_path, "youtube,20,1\n"), "youtube") == 10.0
    assert share(run(tmp_path, "youtube,2000,40\n"), "youtube") > 10.0


def test_terrible_channel_keeps_the_minimum_share(tmp_path):
    assert share(run(tmp_path, "linkedin,100000,0\n"), "linkedin") == 10.0


def test_floor_shares_still_total_the_pool():
    shares = proportional_with_floor({"a": 100, "b": 1, "c": 1}, 100)
    assert sum(shares.values()) == pytest.approx(100)
    assert shares["b"] == shares["c"] == 10.0


@pytest.mark.parametrize(
    "rows",
    [
        "tiktok,10,1\n",
        "linkedin,-5,1\n",
        "linkedin,nan,1\n",
        "linkedin,$500,1\n",
        "linkedin,500\n",
        "linkedin,0,5\n",
    ],
)
def test_bad_rows_are_reported_not_ignored(tmp_path, rows):
    result = run(tmp_path, rows)
    assert not result.ok
    assert "line 2" in result.error
    assert not (tmp_path / "schedule.csv").exists()


def test_wrong_columns_are_reported(tmp_path):
    assert "columns" in run(tmp_path, "a,1\n", header="x,y\n").error


def test_unreadable_file_is_reported(tmp_path):
    (tmp_path / "results.csv").mkdir()
    assert "cannot read" in run(tmp_path).error


def test_locked_schedule_gives_a_clear_message(tmp_path):
    (tmp_path / "schedule.csv").mkdir()
    assert "could not write" in run(tmp_path).error


@pytest.mark.parametrize(
    "changes",
    [
        {"total_budget_usd": 0.001},
        {"platforms": ["linkedin"], "linkedin_pct": 0,
         "instagram_pct": 100, "youtube_pct": 0},
    ],
)
def test_contradictory_or_tiny_inputs_rejected(tmp_path, changes):
    assert not run(tmp_path, **changes).ok
