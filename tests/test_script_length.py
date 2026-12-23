"""YouTube 30-second scripts averaged 33-37 spoken words of a 75-word budget.

Two causes: only the first cited line was spoken (8 checked words a script were left out), and the
writer was told a maximum but no target, so it wrote two body lines of six words.
"""
from __future__ import annotations

from campaignforge.schemas.blueprint import Platform
from campaignforge.studio import formats
from campaignforge.studio.critic import critique
from campaignforge.llm.client import LLMClient
from tests.test_critic import make_state
from tests.test_studio_graph import YT, FakeCritic, brief

CITE = "[Product Fact Sheet, Page 1]"
HOOK = "Hook (first 5 seconds): Where does your team lose time each week?"
IDENTITY = f"Zentrova Flow is a workflow automation product for B2B operations teams. {CITE}"
SLACK = f"It connects to Slack and Google Sheets. {CITE}"
TRIAL = "The free trial lasts 14 days. [Product Fact Sheet, Page 2]"
BODY = ("Requests wait in one inbox while people chase updates.", "Someone copies the same details by hand.",
        "The next step sits with nobody.", "What would your week look like without the chase?")


def script(*lines):
    return formats.youtube_script(brief(YT, "\n".join((HOOK, *lines))))


def words(beats):
    return sum(len(b.voiceover.split()) for b in beats)


def test_every_cited_line_is_spoken_with_its_own_source():
    beats = script(BODY[0], IDENTITY, SLACK, TRIAL)
    assert [b.source for b in beats if b.source] == [CITE, CITE, "[Product Fact Sheet, Page 2]"]
    assert "It connects to Slack and Google Sheets." in [b.voiceover for b in beats]


def test_a_full_script_fits_the_30_seconds():
    beats = script(*BODY, IDENTITY, SLACK)
    assert 55 <= words(beats) <= formats.SCRIPT_MAX_WORDS
    assert beats[0].start_s == 0 and beats[0].end_s == 5 and beats[-1].end_s == 30
    assert all(a.end_s == b.start_s for a, b in zip(beats, beats[1:]))
    for b in beats:                                       # what scripts/check_run.py checks
        assert len(b.voiceover.split()) <= (b.end_s - b.start_s) * formats.SPOKEN_WORDS_PER_SECOND, b


def test_an_extra_cited_line_never_breaks_the_budget():
    """The first cited line is always spoken; the next ones only while they fit."""
    long = [f"{line} {line}" for line in BODY[:2]]
    beats = script(*long, BODY[2], IDENTITY, SLACK, TRIAL, IDENTITY)
    assert words(beats) <= formats.SCRIPT_MAX_WORDS
    assert sum(1 for b in beats if b.source) >= 1
    d = formats.build_deliverable(brief(YT, "\n".join((HOOK, *long, BODY[2], IDENTITY, SLACK, TRIAL, IDENTITY))))
    assert "14 days" in d.post_text                       # still in the video description


def test_the_writer_gets_a_target_not_only_a_maximum():
    text = formats.FORMAT_GUIDANCE[Platform.YOUTUBE]
    assert "55" in text and "75" in text and "4 body lines" in text


def review(tmp_path, *lines):
    """The YouTube post of an otherwise healthy campaign (real banners, schedule and critic)."""
    text = "\n".join((HOOK, *lines))
    state = make_state(tmp_path, briefs={"youtube": {"primary_text": text}})
    b = next(x for x in state.blueprint.creative_briefs if x.platform == YT)
    state = state.model_copy(update={"deliverables": {YT: formats.build_deliverable(b)}})
    found = critique(state, LLMClient(FakeCritic(), max_retries=0, sleep=lambda s: None), platforms=[YT])
    return found[YT], state.deliverables[YT].script_words


def test_a_script_below_45_words_gets_a_reviewer_fix_not_a_hard_failure(tmp_path):
    result, count = review(tmp_path, BODY[0])
    assert count < formats.SCRIPT_MIN_WORDS == 45
    [fix] = [f for f in result.fixes if "voiceover" in f]
    assert str(count) in fix and "55" in fix and "cite" in fix
    assert result.hard_failures == [] and result.score == 9 and result.passed     # advice, not a failure


def test_a_script_of_45_words_or_more_gets_no_such_fix(tmp_path):
    result, count = review(tmp_path, *BODY, BODY[0])
    assert count >= 45 and result.fixes == [] and result.score == 10
