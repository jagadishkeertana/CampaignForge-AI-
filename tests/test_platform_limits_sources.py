"""Fix 6 (v3): platform limits confirmed against official documentation (2026-12-17).

Confirmed: Instagram Graph API (caption 2200, 30 hashtags, 20 @ tags); YouTube Data API (title
100, description 5,000, tags 500 in total, no < or >). Not confirmed by any official page: the
LinkedIn limits and every "see more" truncation point; those stay in UNVERIFIED_LIMITS.
"""
from __future__ import annotations

import inspect

import pytest

from campaignforge.schemas.blueprint import Platform
from campaignforge.studio import critic
from campaignforge.studio import limits as L
from campaignforge.studio.state import HardCheck

try:
    from tests.test_critic import IG, YT, make_state
except ImportError:  # pragma: no cover
    from test_critic import IG, YT, make_state

DOCS = {
    "instagram": "https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/media",
    "youtube": "https://developers.google.com/youtube/v3/docs/videos",
    "linkedin": "https://learn.microsoft.com/en-us/linkedin/marketing/community-management/shares/posts-api",
}


@pytest.mark.parametrize("platform, name, value, unit", [
    (Platform.INSTAGRAM, "post_text", 2200, "chars"),
    (Platform.INSTAGRAM, "hashtags_platform_max", 30, "items"),
    (Platform.INSTAGRAM, "mentions", 20, "items"),
    (Platform.YOUTUBE, "title", 100, "chars"),
    (Platform.YOUTUBE, "description", 5000, "bytes"),
    (Platform.YOUTUBE, "tags_total_chars", 500, "chars"),
])
def test_confirmed_limits_have_the_documented_value_and_say_where_from(platform, name, value, unit):
    found = L.PLATFORM_LIMITS[platform][name]
    assert (found.value, found.unit) == (value, unit)
    assert "API" in found.source and name not in L.UNVERIFIED_LIMITS.get(platform, {})


def test_every_documentation_url_is_recorded_in_the_module():
    source = inspect.getsource(L)
    assert all(url in source for url in DOCS.values())


def test_what_could_not_be_confirmed_stays_marked_unverified():
    assert set(L.UNVERIFIED_LIMITS[Platform.LINKEDIN]) == {"text_before_see_more", "hashtags", "headline_in_feed"}
    assert set(L.UNVERIFIED_LIMITS[Platform.INSTAGRAM]) == {"caption_before_more"}
    assert set(L.UNVERIFIED_LIMITS[Platform.YOUTUBE]) == {"description_visible"}
    assert all(v is None for p in L.UNVERIFIED_LIMITS.values() for v in p.values())
    assert "not in LinkedIn docs" in L.PLATFORM_LIMITS[Platform.LINKEDIN]["post_text"].source


def _brief(state, platform):
    return next(b for b in state.blueprint.creative_briefs if b.platform == platform)


def _with(state, platform, **update):
    briefs = [b.model_copy(update=update) if b.platform == platform else b for b in state.blueprint.creative_briefs]
    return state.model_copy(update={"blueprint": state.blueprint.model_copy(update={"creative_briefs": briefs})})


def test_more_than_20_instagram_mentions_fail(tmp_path):
    state = make_state(tmp_path)
    text = _brief(state, IG).primary_text + "\n" + " ".join(f"@team{i}" for i in range(21))
    report = critic.run_hard_checks(_with(state, IG, primary_text=text), IG)
    assert any("@ mentions is 21 items, limit 20" in d for d in report.details.get(HardCheck.CHAR_LIMIT, []))


def test_youtube_title_with_angle_brackets_fails(tmp_path):
    state = make_state(tmp_path)
    report = critic.run_hard_checks(_with(state, YT, headline="Ops <faster> handoffs"), YT)
    assert any("video title contains < >" in d for d in report.details.get(HardCheck.CHAR_LIMIT, []))


def test_clean_assets_skip_only_the_unverified_names(tmp_path):
    state = make_state(tmp_path)
    for platform in (IG, YT):
        report = critic.run_hard_checks(state, platform)
        assert HardCheck.CHAR_LIMIT not in report.details
        unverified = [s for s in report.skipped if "unverified" in s]
        assert len(unverified) == len(L.UNVERIFIED_LIMITS[platform])
