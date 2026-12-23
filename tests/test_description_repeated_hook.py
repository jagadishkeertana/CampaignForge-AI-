"""The YouTube description and the queued post show a repeated hook once, on the "Hook" line.

Live evidence: outputs\\flux2. The writer repeated the hook as its first body line; the script was
fixed in studio/formats.py, but the text people read and approve still had the sentence twice.
"""
from __future__ import annotations

import json

import pytest

from campaignforge.rag import screen
from campaignforge.rag.pipeline import SAFE_BODY
from campaignforge.studio import critic, formats
from tests.test_script_extension import LONG
from tests.test_studio_revise import brand, kit, load, world  # noqa: F401

HOOK = "Where do your projects get stuck right now?"
LINE = f"Hook (first 5 seconds): {HOOK}"


@pytest.fixture
def scripted(world, monkeypatch):  # noqa: F811
    """`world.body`: the body every platform's writer copy gets; the YouTube hook is HOOK."""
    original, world.body = type(world.model).stream, [HOOK, *LONG[:3]]

    def stream(self, prompt, *, system=None, **kwargs):
        for chunk in original(self, prompt, system=system, **kwargs):
            if "QA reviewer" not in (system or "") and "marketing strategist" not in (system or ""):
                reply = json.loads(chunk.text)
                for copy in reply["copies"]:
                    copy.update(hook=HOOK, body=world.body)
                chunk.text = json.dumps(reply)
            yield chunk

    monkeypatch.setattr(type(world.model), "stream", stream)
    return world


def texts(w):
    """The YouTube text everywhere a person reads it: blueprint, description, queued posts."""
    state = load(w.out)
    brief = next(b for b in state.blueprint.creative_briefs if b.platform.value == "youtube")
    queued = [p["text"] for p in w.queue.list_posts() if p["platform"] == "youtube"]
    assert queued
    return [brief.primary_text, state.deliverables[brief.platform].post_text, *queued]


def check(w):
    for text in texts(w):
        assert text.startswith(LINE) and text.count(HOOK) == 1, text
        assert LONG[0] in text and LONG[2] in text


@pytest.mark.parametrize("line", [HOOK, "where do your projects get stuck, right now", f"{HOOK} {LONG[0]}"])
def test_the_hook_is_shown_once_after_a_run_and_a_revise(scripted, line):
    scripted.body = [line, *LONG[:3]]
    scripted.run()
    check(scripted)
    assert all("where do your projects get stuck, right now" not in t for t in texts(scripted))
    description = kit(scripted.out)["copy_deck.md"].decode("utf-8").split("- Video description:")[1].split("```")[1]
    assert description.count(HOOK) == 1 and LINE in description
    assert scripted.revise("Make the YouTube tone more executive") == 0
    check(scripted)


def test_the_other_platforms_keep_the_sentence(scripted):
    """They have no "Hook" line, so there it is not a repeat."""
    scripted.run()
    for brief in load(scripted.out).blueprint.creative_briefs:
        if brief.platform.value != "youtube":
            assert brief.primary_text.count(HOOK) == 1


def test_a_body_that_only_repeats_the_hook_adds_no_template(scripted):
    scripted.body = [HOOK]
    scripted.run()
    for text in texts(scripted):
        assert text.count(HOOK) == 1 and SAFE_BODY not in text and "Zentrova Flow" in text
        assert "\n\n\n" not in text


def test_a_fourth_other_line_is_not_lost_to_the_repeat(scripted):
    scripted.body = [f"{HOOK} {LONG[0]}", *LONG[1:]]          # the writer may send four entries
    scripted.run()
    assert all(line in text for text in texts(scripted) for line in LONG)


def test_there_is_one_normalisation():
    assert screen.normalise is formats.normalise is critic.normalise
