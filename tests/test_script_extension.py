"""A YouTube script under 45 spoken words is written once more, before banners and critique.

Live evidence: outputs\\flux1. The checker dropped two body lines, 42 words were left, and the
critic's "Lengthen the voiceover" fix was never used because the post passed with 8/10.
"""
from __future__ import annotations

import json

import pytest

from campaignforge.llm.base import LLMTransientError
from campaignforge.rag.pipeline import SAFE_HEADLINES
from campaignforge.studio import formats
from campaignforge.studio.state import CampaignState
from tests.test_script_length import BODY
from tests.test_studio_graph import IG, LI, YT, CountingWriter, FakeCritic, brand, studio  # noqa: F401
from tests.test_studio_revise import world  # noqa: F401
from tests.test_studio_revise import brand as revise_brand  # noqa: F401

LONG = list(BODY)
SHORT = ["Does work wait?"]                    # with the hook, facts and CTA: under 45 spoken words


class ScriptWriter(CountingWriter):
    """All platforms: `first` overrides YouTube. YouTube alone: `second` does (an exception: raised)."""

    def __init__(self, first=None, second=None):
        super().__init__()
        self.first, self.second, self.payloads = first or {"body": SHORT}, second, []

    def stream(self, prompt, *, system=None, **kwargs):
        strategist = "marketing strategist" in (system or "")
        payload = {} if strategist else json.loads(prompt.split("\n\nYour previous")[0])
        alone = payload.get("platforms") == ["youtube"]
        if not strategist:
            self.payloads.append(payload)
        for chunk in super().stream(prompt, system=system, **kwargs):
            if not strategist:
                if alone and isinstance(self.second, Exception):
                    raise self.second
                reply = json.loads(chunk.text)
                for copy in reply["copies"]:
                    copy["hashtags"] = ["#Operations", "#B2B"]            # no rejected line, so no rewrite
                    copy["fact_ids"] = copy["fact_ids"][:1]
                    if copy["platform"] == "youtube":
                        copy.update(self.second or {} if alone else self.first)
                reply["copies"] = [c for c in reply["copies"] if c["platform"] in payload["platforms"]]
                chunk.text = json.dumps(reply)
            yield chunk

    @property
    def extra(self):
        return [p for p in self.writer_platforms if p == ["youtube"]]


def youtube(state):
    return next(b for b in state.blueprint.creative_briefs if b.platform == YT)


def spoken(state):
    return state.deliverables[YT].script_words


def go(tmp_path, brand, first=None, second=None, **kw):  # noqa: F811
    writer = ScriptWriter(first, second)
    return *studio(tmp_path, brand, writer=writer, **kw)[:2], writer


def notes(state):
    return [w for w in state.warnings if "spoken words" in w]


def test_a_short_script_is_replaced_by_a_longer_one(tmp_path, brand):  # noqa: F811
    plain, *_ = go(tmp_path / "a", brand, second=LLMTransientError("503"))
    state, out, writer = go(tmp_path / "b", brand, second={"body": LONG, "headline": "Who chases your updates today?"})
    assert spoken(plain) < formats.SCRIPT_MIN_WORDS <= spoken(state) <= formats.SCRIPT_MAX_WORDS
    assert len(writer.extra) == 1
    asked = " ".join(writer.payloads[-1]["conversation_context"])
    assert f"{spoken(plain)} spoken words" in asked and "55" in asked and "75" in asked
    assert LONG[0] in youtube(state).primary_text and youtube(state).headline == "Who chases your updates today?"
    assert any(f"from {spoken(plain)} to {spoken(state)} spoken words" in n for n in notes(state))
    # the evidence belongs to the kept version, and the critic saw it (no "Lengthen" fix)
    lines = state.grounding.cited_lines_by_platform["youtube"] or state.grounding.claims_by_platform["youtube"]
    assert lines and not any("Lengthen" in f for f in state.critiques[YT].fixes)
    assert "who-chases" in str(state.banners[YT])
    report = json.loads((out / "grounding_report.json").read_text("utf-8"))
    assert report["claims_by_platform"]["youtube"] == state.grounding.claims_by_platform["youtube"]
    # the other platforms are untouched
    for p in (LI, IG):
        mine, other = ([b for b in s.blueprint.creative_briefs if b.platform == p] for s in (state, plain))
        assert mine == other
        for name in ("claims_by_platform", "cited_lines_by_platform", "descriptions_by_platform"):
            assert getattr(state.grounding, name)[p.value] == getattr(plain.grounding, name)[p.value]


KEPT = {
    "shorter": {"body": ["Work waits."]},
    "same length": {"body": ["Do tasks wait?"]},
    "every line rejected": {"body": [f"{b} Everyone saves hours." for b in ("Our tool", "The platform")]},
    "headline rejected": {"body": LONG, "headline": "Save hours with automation"},
    "hook rejected": {"body": LONG, "hook": "We save every customer hours"},
    "description rejected": {"body": LONG, "description": "The best tool for everyone."},
    "CTA rejected": {"body": LONG, "cta": "Get 50% off"},
    "CTA missing": {"body": LONG, "cta": " "},
    "headline of another platform": {"body": LONG, "headline": "Rethink your team handoffs"},
    "CTA of another platform": {"body": LONG, "cta": "Book a workflow demo"},
    "too long for 30 seconds": {"body": [f"{a[:-1]} and {b[0].lower()}{b[1:]}" for a, b in zip(LONG * 2, LONG[1:] + LONG)][:4]},
}


@pytest.mark.parametrize("second", KEPT.values(), ids=KEPT.keys())
def test_a_worse_second_version_is_dropped_with_its_evidence(tmp_path, brand, second):  # noqa: F811
    plain, *_ = go(tmp_path / "a", brand, second=LLMTransientError("503"))
    state, _, writer = go(tmp_path / "b", brand, second=second)
    assert len(writer.extra) == 1
    assert state.blueprint == plain.blueprint
    drop = {"warnings"}
    assert state.grounding.model_dump(exclude=drop) == plain.grounding.model_dump(exclude=drop)
    assert any("first version was kept" in n for n in notes(state))


def test_a_long_enough_script_costs_no_extra_call(tmp_path, brand):  # noqa: F811
    state, _, writer = go(tmp_path, brand, first={"body": LONG}, second={"body": LONG})
    assert spoken(state) >= formats.SCRIPT_MIN_WORDS
    assert writer.extra == [] and notes(state) == []


@pytest.mark.parametrize("error", [LLMTransientError("503"), RuntimeError("bug")])
def test_a_writer_error_on_the_second_call_keeps_the_first(tmp_path, brand, error):  # noqa: F811
    state, _, writer = go(tmp_path, brand, second=error)
    assert state.done and state.errors == [] and state.attempts == {}
    assert SHORT[0] in youtube(state).primary_text and state.needs_review == []
    assert len(writer.extra) == 1 and any("first version was kept" in n for n in notes(state))
    assert not any("Copy writer unavailable" in w for w in state.warnings)       # not a template, not degraded


def test_a_template_headline_the_first_version_already_had_is_not_new(tmp_path, brand):  # noqa: F811
    bad = {"headline": "Save hours with automation"}
    state, *_ = go(tmp_path, brand, first={"body": SHORT, **bad}, second={"body": LONG, **bad})
    assert youtube(state).headline == SAFE_HEADLINES["youtube"] and LONG[0] in youtube(state).primary_text


def test_the_second_version_is_checked_and_its_rejections_are_listed(tmp_path, brand):  # noqa: F811
    state, *_ = go(tmp_path, brand, second={"body": [*LONG[:3], "Everyone saves hours."]})
    assert "Everyone saves" not in youtube(state).primary_text and LONG[0] in youtube(state).primary_text
    assert any(e.where == "youtube text" and "Everyone" in e.text for e in state.grounding.excluded)


def test_at_most_one_extra_call_in_a_run_with_revision_rounds(tmp_path, brand):  # noqa: F811
    critic = FakeCritic(policy=lambda p, call: 4 if p == "youtube" else 10)
    state, _, writer = go(tmp_path, brand, second={"body": SHORT}, critic=critic, max_rounds=2)
    assert state.revision_round == 2
    assert len(writer.extra) == 3                                 # two revision rounds + one extra call


def test_no_extra_call_when_the_writer_was_already_unavailable(tmp_path, brand):  # noqa: F811
    class Down(ScriptWriter):
        def stream(self, prompt, *, system=None, **kwargs):
            if "marketing strategist" not in (system or ""):
                self.writer_platforms.append(sorted(json.loads(prompt.split("\n\nYour previous")[0])["platforms"]))
                raise LLMTransientError("503")
            yield from super().stream(prompt, system=system, **kwargs)
    writer = Down()
    studio(tmp_path, brand, writer=writer)
    assert writer.extra == []


# ---------- studio revise ----------------------------------------------------------------------
@pytest.fixture
def revised(world, monkeypatch):  # noqa: F811
    """Short scripts; a YouTube-only call with the length instruction gets the long body."""
    original, world.extra = type(world.model).stream, []

    def stream(self, prompt, *, system=None, **kwargs):
        for chunk in original(self, prompt, system=system, **kwargs):
            if "QA reviewer" not in (system or "") and "marketing strategist" not in (system or ""):
                reply, asked = json.loads(chunk.text), " ".join(self.payloads[-1].get("conversation_context", []))
                for copy in reply["copies"]:
                    if copy["platform"] == "youtube":
                        copy["body"] = ["Is work stuck?"] if "Change request" in asked else SHORT
                        if "Your YouTube script" in asked:
                            world.extra.append(self.payloads[-1]["platforms"])
                            copy["body"] = LONG if "Change request" in asked else SHORT
                chunk.text = json.dumps(reply)
            yield chunk

    monkeypatch.setattr(type(world.model), "stream", stream)
    world.before = world.run()
    world.extra.clear()
    return world


def state_of(w):
    return CampaignState.model_validate_json((w.out / "state.json").read_text("utf-8"))


def test_a_youtube_revise_lengthens_the_script_too(revised):
    assert revised.revise("Make the YouTube tone more executive") == 0
    state = state_of(revised)
    assert revised.extra == [["youtube"]]
    assert spoken(state) >= formats.SCRIPT_MIN_WORDS > spoken(revised.before)
    for p in (LI, IG):
        assert [b for b in state.blueprint.creative_briefs if b.platform == p] == \
               [b for b in revised.before.blueprint.creative_briefs if b.platform == p]


@pytest.mark.parametrize("change", ["Make the LinkedIn tone more executive", "Make the YouTube copy shorter"])
def test_no_extra_call_for_other_platforms_or_a_shorter_script(revised, change):
    revised.revise(change)
    assert revised.extra == []
