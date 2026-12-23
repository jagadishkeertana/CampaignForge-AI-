"""The hook is spoken once, also when the writer repeats it as a body line.

Live evidence: outputs\\flux2. "Where do your projects get stuck right now?" was the 0-5 s hook and
the first sentence of the 5-17 s voiceover, and script_words counted it twice (64 instead of 56).
"""
from __future__ import annotations

import pytest

from campaignforge.studio import critic, formats
from campaignforge.studio.lengthen import spoken_words
from tests.test_script_extension import LONG, ScriptWriter, spoken, youtube
from tests.test_studio_graph import YT, brand, brief, studio  # noqa: F401

HOOK = "Where do your projects get stuck right now?"
FLUX2 = f"""Hook (first 5 seconds): {HOOK}

{HOOK}
Daily planning meetings bring massive friction to managers.
Manual handoffs create constant delay between teams.
Operations directors deserve clear visibility into tasks.

Zentrova Flow is a workflow automation product for B2B operations teams. [Product Fact Sheet, Page 1]
The Team plan costs 49 US dollars per user per month. [Product Fact Sheet, Page 2]

#operations #workflow"""


def script(text, **kw):
    b = brief(YT, text).model_copy(update={"cta": "Book a process demo", **kw})
    return formats.youtube_script(b), formats.build_deliverable(b).script_words


def test_the_flux2_script_speaks_and_counts_the_hook_once():
    beats, words = script(FLUX2)
    spoken_text = " ".join(b.voiceover for b in beats)
    assert spoken_text.count(HOOK) == 1 and beats[0].voiceover == HOOK
    assert beats[1].voiceover.startswith("Daily planning meetings")
    assert words == len(spoken_text.split()) == 56
    assert beats[0].start_s == 0 and beats[-1].end_s == 30
    assert all(a.end_s == b.start_s for a, b in zip(beats, beats[1:]))
    assert all(len(b.voiceover.split()) <= (b.end_s - b.start_s) * formats.SPOKEN_WORDS_PER_SECOND for b in beats)


@pytest.mark.parametrize("line", ["where do your projects get stuck right now", "Where do your projects get stuck, right now!"])
def test_case_and_punctuation_do_not_hide_a_repeat(line):
    assert script(FLUX2.replace(f"\n{HOOK}\n", f"\n{line}\n"))[1] == 56


def test_a_repeat_later_in_the_body_is_dropped_and_other_lines_stay():
    beats, _ = script(f"Hook (first 5 seconds): {HOOK}\n\nPlans wait for one person. {HOOK}\nWhere do your projects get stuck?")
    assert beats[1].voiceover == "Plans wait for one person. Where do your projects get stuck?"


def test_a_body_that_only_repeats_the_hook_leaves_no_empty_beat():
    beats, _ = script(f"Hook (first 5 seconds): {HOOK}\n\n{HOOK}\n\nThe free trial lasts 14 days. [Product Fact Sheet, Page 2]")
    assert all(b.voiceover for b in beats) and [b.voiceover for b in beats].count(HOOK) == 1


def test_without_a_hook_line_the_spoken_headline_is_not_repeated():
    beats, _ = script(f"{HOOK}\nPlans wait for one person.", headline=HOOK)
    assert [b.voiceover for b in beats][:2] == [HOOK, "Plans wait for one person."]


def test_the_duplicate_checks_use_the_same_normalisation():
    assert critic.normalise is formats.normalise


def test_the_lengthening_check_sees_the_real_length(tmp_path, brand):  # noqa: F811
    """With the repeat counted this script had 45+ words, so nobody asked for a longer one."""
    hook = "Which of your team handoffs waits for one busy person this week?"
    text = f"{hook} Work waits."
    writer = ScriptWriter({"hook": hook, "body": [text]}, {"hook": hook, "body": [hook, *LONG[:3]]})
    state, *_ = studio(tmp_path, brand, writer=writer)
    assert len(writer.extra) == 1
    assert spoken(state) == spoken_words(youtube(state)) >= formats.SCRIPT_MIN_WORDS
    assert " ".join(b.voiceover for b in state.deliverables[YT].script).count(hook) == 1
