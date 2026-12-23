"""kit.zip's copy_deck.md: each asset once, and nothing that was rejected.

Before (outputs\\final1): every platform appeared under "Copy", again under "Platform
deliverables", its cited lines a third time, and the kit handed over two lists of unapproved text.
"""
from __future__ import annotations

import pytest

from tests.test_studio_revise import CHANGE, brand, kit, read_json, world  # noqa: F401

BODY = "Are manual handoffs slowing your team down?"
FACT = "It connects to Slack and Google Sheets."


def deck(out):
    data = kit(out)["copy_deck.md"]
    assert data == (out / "copy_deck.md").read_bytes()            # one deck: the folder and the kit agree
    return data.decode("utf-8").replace("\r\n", "\n")


def asset(text, title):
    return text.split(f"### {title}")[1].split("\n### ")[0].split("\n## ")[0]


TITLES = {"linkedin": "LinkedIn thought-leadership post", "instagram": "Instagram carousel",
          "youtube": "YouTube 30-second ad script"}


@pytest.fixture(params=["run", "revised"])
def finished(request, world):  # noqa: F811
    world.run()
    if request.param == "revised":
        assert world.revise(CHANGE) == 0
    return world.out


def test_each_asset_is_shown_once(finished):
    text = deck(finished)
    assert "\n## Copy\n" not in text and "### Linkedin" not in text
    for title in TITLES.values():
        assert text.count(f"### {title}") == 1
    instagram = asset(text, TITLES["instagram"])
    assert instagram.count(BODY) == 1
    assert "Cited lines and their verbatim sources" not in text and "## Product claims" not in text


def test_an_asset_has_everything_a_reviewer_needs(finished):
    text, blueprint = deck(finished), read_json(finished / "campaign_blueprint.json")
    descriptions = read_json(finished / "grounding_report.json")["descriptions_by_platform"]
    for brief in blueprint["creative_briefs"]:
        part = asset(text, TITLES[brief["platform"]])
        assert brief["headline"] in part and brief["cta"] in part and "banners" in part
        assert descriptions[brief["platform"]] in part
        for tag in ("#Operations", "#B2B"):
            assert tag in part
        assert f"{FACT} [Product Fact Sheet, Page 1]" in part        # the verbatim source, next to the copy


def test_rejected_text_is_only_in_the_grounding_report(finished):
    text, report = deck(finished), read_json(finished / "grounding_report.json")
    assert "Excluded as unverified" not in text and "Replaced blueprint drafts" not in text
    excluded, replaced = report["excluded_unverified"], report["replaced_blueprint_drafts"]
    assert any(e["text"] == "#FreeForever" for e in excluded) and replaced
    assert "FreeForever" not in text and all(r["text"] not in text for r in replaced if "first draft text" in r["where"])


def test_the_deck_says_where_the_rejected_text_is(finished):
    assert "grounding_report.json" in deck(finished)


def test_the_week_1_deck_is_unchanged(world):  # noqa: F811
    """No kit there: the deck is the only file a Week 1 reviewer reads."""
    world.run()
    (world.out / "state.json").unlink()
    assert world.plain(CHANGE) == 0
    text = (world.out / "copy_deck.md").read_text("utf-8")
    assert "\n## Copy\n" in text and "## Excluded as unverified" in text
