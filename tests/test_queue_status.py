"""schedule.csv says which post days really have a post in the queue.

Live evidence: outputs\\api\\20261221-205338-fd07642a275a marked 16 post days but queued 8 posts
(the limit is 3 per platform), and nothing in the file, deck or UI said which.
"""
from __future__ import annotations

import csv
import io
import re
from collections import Counter
from pathlib import Path

import pytest

from campaignforge.api.app import schedule_rows
from campaignforge.evals.metrics import read_schedule, spend_shares
from tests.test_studio_revise import CHANGE, brand, fail_linkedin, kit, load, world  # noqa: F401  (fixtures)

LI_DAYS, IG_DAYS, YT_DAYS = [1, 3, 5, 8, 10, 12], [1, 2, 4, 6, 8, 9, 11, 13], [1, 8]


def rows(out: Path) -> list[dict[str, str]]:
    text = (out / "schedule.csv").read_bytes()
    assert text == kit(out)["schedule.csv"]                       # the folder and the zip agree
    return list(csv.DictReader(io.StringIO(text.decode("utf-8"))))


def days(plan, platform, status):
    return [int(r["day"]) for r in plan if r["platform"] == platform and r["queue_status"] == status]


def test_a_run_marks_the_queued_and_the_planned_days(world):  # noqa: F811
    state = world.run()
    plan = rows(world.out)
    assert days(plan, "linkedin", "queued") == LI_DAYS[:3] and days(plan, "linkedin", "planned") == LI_DAYS[3:]
    assert days(plan, "instagram", "queued") == IG_DAYS[:3] and days(plan, "instagram", "planned") == IG_DAYS[3:]
    assert days(plan, "youtube", "queued") == YT_DAYS
    assert Counter(r["queue_status"] for r in plan) == {"empty": 26, "queued": 8, "planned": 8}
    assert all((r["post"] == "yes") == (r["queue_status"] != "empty") for r in plan)     # post is unchanged
    assert len(state.queued_post_ids) == 8
    assert round(sum(float(r["spend_usd"]) for r in plan), 2) == state.blueprint.total_budget_usd


def test_a_failed_revision_shows_held_and_a_later_pass_shows_queued(world):  # noqa: F811
    world.run()
    fail_linkedin(world)
    assert world.revise(CHANGE) == 0
    plan = rows(world.out)
    assert days(plan, "linkedin", "held") == LI_DAYS[:3] and days(plan, "linkedin", "queued") == []
    assert days(plan, "instagram", "queued") == IG_DAYS[:3]
    world.model.critic.policy = lambda platform, call: 10
    assert world.revise("Make the LinkedIn tone more casual") == 0
    assert days(rows(world.out), "linkedin", "queued") == LI_DAYS[:3]


def test_a_platform_queued_only_by_a_revision(world):  # noqa: F811
    fail_linkedin(world)
    world.run("--max-rounds", "0")
    assert days(rows(world.out), "linkedin", "planned") == LI_DAYS       # failed: nothing in the queue
    world.model.critic.policy = lambda platform, call: 10
    assert world.revise(CHANGE) == 0
    assert days(rows(world.out), "linkedin", "queued") == LI_DAYS[:3]


def test_a_run_saved_before_the_column_existed_gets_it_on_revise(world):  # noqa: F811
    """state.json then has no post_days: the day comes from the post's date."""
    world.run()
    path = world.out / "state.json"
    path.write_text(re.sub(r'"post_days": \{[^}]*\},?\s*', "", path.read_text("utf-8")), "utf-8")
    assert load(world.out).post_days == {}
    assert world.revise(CHANGE) == 0
    plan = rows(world.out)
    assert days(plan, "linkedin", "queued") == LI_DAYS[:3] and days(plan, "youtube", "queued") == YT_DAYS


def test_the_deck_explains_the_status_and_counts_it(world):  # noqa: F811
    world.run()
    deck = kit(world.out)["copy_deck.md"].decode("utf-8")
    section = deck.split("## Posting schedule")[1].split("\n## ")[0]
    for word in ("queued", "held", "planned", "empty", "3 posts per platform"):
        assert word in section
    assert "| linkedin | 6 | 3 | 0 | 3 |" in section


def test_readers_of_the_schedule_still_work(world):  # noqa: F811
    world.run()
    path = world.out / "schedule.csv"
    assert set(spend_shares(read_schedule(path))) == {"linkedin", "instagram", "youtube"}
    api = schedule_rows(path)
    assert api[0]["post"] is True and api[0]["queue_status"] == "queued"


def test_an_old_schedule_without_the_column_is_still_shown(tmp_path):
    path = tmp_path / "schedule.csv"
    path.write_text("day,platform,spend_usd,est_impressions,est_clicks,est_leads,post,benchmark_source\n"
                    "1,linkedin,10.00,1,1.0,0.1,yes,x\n", "utf-8")
    [row] = schedule_rows(path)
    assert row["post"] is True and row["queue_status"] == ""


@pytest.mark.parametrize("name", ["ui/web/js/views/details.js", "ui/streamlit_app.py"])
def test_both_uis_show_the_status(name):
    assert "queue_status" in (Path(__file__).resolve().parents[1] / name).read_text("utf-8")
