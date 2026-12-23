"""grounding_report.json's writer_retry survives a studio run, a revise and a from_report round trip.

The live run outputs\\live_seven asked the writer for one rewrite, but its report said
{"retried": false}: the snapshot dropped the field and from_report() never read it.
"""
from __future__ import annotations

import json

import pytest

from campaignforge.rag.pipeline import Grounding
from tests.test_studio_revise import CHANGE, brand, load, read_json, world  # noqa: F401

RETRY = {"retried": True, "rewrite_used": True, "first_attempt_rejections": [
    {"platform": "youtube", "field": "text", "text": "Every day.", "reason": "claim wording"}]}


def report(out):
    return read_json(out / "grounding_report.json")["writer_retry"]


def test_a_studio_run_reports_its_rewrite(world):  # noqa: F811
    state = world.run()
    assert any("asked once to fix" in w for w in state.warnings)          # a rewrite did happen
    assert report(world.out)["retried"] is True
    assert report(world.out) == state.grounding.writer_retry
    assert any(r["field"] == "hashtag" and "free" in r["text"] for r in report(world.out)["first_attempt_rejections"])


@pytest.mark.parametrize("change", [CHANGE, "Regenerate the LinkedIn banner"])
def test_a_studio_revise_keeps_it(world, change):  # noqa: F811
    world.run()
    assert world.revise(change) == 0
    assert report(world.out)["retried"] is True and report(world.out) == load(world.out).grounding.writer_retry


def test_a_week_1_banner_revise_keeps_it(world):  # noqa: F811
    """No copy changes, so the report is rebuilt with from_report()."""
    world.run()
    data = read_json(world.out / "grounding_report.json")
    (world.out / "grounding_report.json").write_text(json.dumps({**data, "writer_retry": RETRY}), "utf-8")
    (world.out / "state.json").unlink()
    assert world.plain("Regenerate the LinkedIn banner") == 0
    assert report(world.out) == RETRY


@pytest.mark.parametrize("saved, expected", [
    (RETRY, RETRY), ({"retried": False}, {"retried": False}), (None, {"retried": False})])
def test_from_report_round_trip(saved, expected):
    data = {"copy_mode": "cited", **({"writer_retry": saved} if saved is not None else {})}
    again = json.loads(Grounding.from_report(data).to_json())
    assert again["writer_retry"] == expected
    assert json.loads(Grounding.from_report(again).to_json()) == again


def test_a_strict_report_keeps_its_shape():
    assert "writer_retry" not in json.loads(Grounding.from_report({"copy_mode": "strict"}).to_json())
