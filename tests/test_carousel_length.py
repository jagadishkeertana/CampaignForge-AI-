"""An Instagram carousel with fewer than 3 body lines after the claim checks is written once more.

Live evidence: outputs\\companies\\brightdesk\\runs\\20261225-130941-78a703. The checker dropped one of
three body lines, so the carousel had 2 body lines and 2 claims.
"""
from __future__ import annotations

import json

import pytest

from campaignforge.llm.base import LLMTransientError
from campaignforge.rag.pipeline import SAFE_BODY
from campaignforge.studio import formats
from campaignforge.studio.lengthen import body_lines
from campaignforge.studio.state import CampaignState
from tests.test_copy_length import ARGUMENT
from tests.test_script_extension import LONG as YOUTUBE_LONG
from tests.test_studio_graph import IG, LI, YT, CountingWriter, FakeCritic, brand, brief, studio  # noqa: F401
from tests.test_studio_revise import brand as revise_brand  # noqa: F401
from tests.test_studio_revise import world  # noqa: F401

FULL = ["Requests sit in private messages until noon.", "Your team asks again who owns the next step.",
        "The real work waits until late afternoon."]
FOURTH = "Friday brings the same questions again."
SHORT = FULL[:2]


class CarouselWriter(CountingWriter):
    """`first` overrides Instagram when all platforms are written, `second` when it is asked for
    alone (an exception is raised). LinkedIn and YouTube are long enough."""

    def __init__(self, first=None, second=None):
        super().__init__()
        self.first, self.second, self.payloads = first or {"body": SHORT}, second, []

    def stream(self, prompt, *, system=None, **kwargs):
        if "marketing strategist" in (system or ""):
            yield from super().stream(prompt, system=system, **kwargs)
            return
        payload = json.loads(prompt.split("\n\nYour previous")[0])
        self.payloads.append(payload)
        alone = payload["platforms"] == ["instagram"]
        for chunk in super().stream(prompt, system=system, **kwargs):
            if alone and isinstance(self.second, Exception):
                raise self.second
            reply = json.loads(chunk.text)
            for copy in reply["copies"]:
                copy.update(hashtags=["#Operations", "#B2B"], fact_ids=copy["fact_ids"][:2])
                copy.update({"linkedin": {"body": ARGUMENT}, "youtube": {"body": YOUTUBE_LONG},
                             "instagram": (self.second or {}) if alone else self.first}[copy["platform"]])
            reply["copies"] = [c for c in reply["copies"] if c["platform"] in payload["platforms"]]
            chunk.text = json.dumps(reply)
            yield chunk

    @property
    def extra(self):
        return [p for p in self.writer_platforms if p == ["instagram"]]


def go(tmp_path, brand, first=None, second=None, **kw):  # noqa: F811
    writer = CarouselWriter(first, second)
    return *studio(tmp_path, brand, writer=writer, **kw)[:2], writer


def of(state, platform=IG):
    return next(b for b in state.blueprint.creative_briefs if b.platform == platform)


def slides(state):
    return state.deliverables[IG].slides


def plain_slides(state):
    return [s.text for s in slides(state)[1:-1] if s.source is None]


def notes(state):
    return [w for w in state.warnings if w.startswith("instagram: ") and "body line(s)" in w]


def test_a_short_carousel_is_replaced_by_a_longer_one(tmp_path, brand):  # noqa: F811
    plain, *_ = go(tmp_path / "a", brand, second=LLMTransientError("503"))
    state, out, writer = go(tmp_path / "b", brand, second={"body": FULL})
    assert plain_slides(plain) == SHORT and plain_slides(state) == FULL
    assert len(slides(state)) == formats.MAX_CAROUSEL_SLIDES and len(writer.extra) == 1
    asked = writer.payloads[-1]["conversation_context"][-1]
    assert "only 2 body line(s)" in asked and "3 to 4 body lines" in asked and "at most 5 body lines and claims" in asked
    assert notes(state) == ["instagram: carousel written again once, from 2 to 3 body line(s)."]
    report = json.loads((out / "grounding_report.json").read_text("utf-8"))
    assert report["claims_by_platform"]["instagram"] == state.grounding.claims_by_platform["instagram"] != []
    assert of(state, LI) == of(plain, LI) and of(state, YT) == of(plain, YT)      # untouched


def test_a_line_the_checks_drop_makes_it_short_and_is_named_in_the_request(tmp_path, brand):  # noqa: F811
    bad = "Everyone saves hours."
    state, _, writer = go(tmp_path, brand, first={"body": [*SHORT, bad]}, second={"body": FULL})
    assert len(writer.extra) == 1 and plain_slides(state) == FULL
    assert bad in {r["text"] for r in writer.payloads[-1]["previous_rejections"]}


def test_only_the_template_line_left_counts_as_none(tmp_path, brand):  # noqa: F811
    assert body_lines(brief(IG, SAFE_BODY)) == 0
    state, *_ = go(tmp_path, brand, first={"body": ["Everyone saves hours."]}, second={"body": FULL})
    assert plain_slides(state) == FULL and "from 0 to 3" in notes(state)[0]


@pytest.mark.parametrize("body", [FULL, [*FULL, FOURTH]])
def test_three_body_lines_cost_no_extra_call(tmp_path, brand, body):  # noqa: F811
    state, _, writer = go(tmp_path, brand, first={"body": body})
    assert writer.extra == [] and notes(state) == []


KEPT = {
    "shorter": ({"body": SHORT[:1]}, "the second had 1"),
    "same number": ({"body": [FULL[2], FOURTH]}, "the second had 2"),
    "padded with a repeat": ({"body": [*SHORT, SHORT[0].upper()[:1] + SHORT[0][1:]]}, "the second had 2"),
    "every line rejected": ({"body": ["Everyone saves hours.", "Our tool cuts costs."]}, "the second had 0"),
    "headline rejected": ({"body": FULL, "headline": "Save hours with automation"}, "lost its own headline"),
    "CTA missing": ({"body": FULL, "cta": " "}, "lost its own cta"),
    "fewer facts": ({"body": [*FULL, FOURTH], "fact_ids": ["F1"]}, "cited fewer facts"),
    "headline of another platform": ({"body": FULL, "headline": "Rethink your team handoffs"}, "another platform's"),
    "CTA of another platform": ({"body": FULL, "cta": "Book a process demo"}, "another platform's"),
    "provider error": (LLMTransientError("503"), "no usable answer"),
    "unexpected error": (RuntimeError("bug"), "failed (RuntimeError)"),
}


@pytest.fixture(scope="module")
def first_only(tmp_path_factory, brand):  # noqa: F811
    return go(tmp_path_factory.mktemp("first"), brand, second=LLMTransientError("503"))[0]


@pytest.mark.parametrize("second, why", KEPT.values(), ids=KEPT.keys())
def test_a_second_version_that_is_not_better_is_dropped(tmp_path, brand, first_only, second, why):  # noqa: F811
    state, _, writer = go(tmp_path, brand, second=second)
    assert len(writer.extra) == 1 and state.done and state.errors == []
    assert state.blueprint == first_only.blueprint
    assert state.grounding.model_dump(exclude={"warnings"}) == first_only.grounding.model_dump(exclude={"warnings"})
    [note] = notes(state)
    assert why in note and "first version was kept" in note


def test_more_lines_that_do_not_fit_the_slides_are_not_better(tmp_path, brand):  # noqa: F811
    """4 body lines and 4 product lines: only one body line would get a slide."""
    all_facts = {"fact_ids": ["F1", "F2", "F3", "F4"]}
    state, *_ = go(tmp_path, brand, second={"body": [*FULL, FOURTH], **all_facts})
    assert plain_slides(state) == SHORT and "no more of its lines fit in the slides" in notes(state)[0]


@pytest.mark.parametrize("facts", [["F1"], ["F1", "F2"], ["F1", "F2", "F3"]])
@pytest.mark.parametrize("lines", [3, 4])
def test_the_carousel_never_has_more_than_its_slides(tmp_path, brand, facts, lines):  # noqa: F811
    state, *_ = go(tmp_path, brand, second={"body": [*FULL, FOURTH][:lines], "fact_ids": facts})
    assert len(slides(state)) <= formats.MAX_CAROUSEL_SLIDES


def test_at_most_one_extra_call_in_a_run_with_revision_rounds(tmp_path, brand):  # noqa: F811
    critic = FakeCritic(policy=lambda p, call: 4 if p == "instagram" else 10)
    state, _, writer = go(tmp_path, brand, second={"body": SHORT}, critic=critic, max_rounds=2)
    assert state.revision_round == 2 and len(writer.extra) == 3       # two revision rounds + one extra call


# ---------- studio revise -------------------------------------------------------------------------
@pytest.fixture
def revised(world, monkeypatch):  # noqa: F811
    """Two body lines everywhere; the extra Instagram request gets three once a change is asked for."""
    original, world.extra = type(world.model).stream, []

    def stream(self, prompt, *, system=None, **kwargs):
        for chunk in original(self, prompt, system=system, **kwargs):
            if "QA reviewer" not in (system or "") and "marketing strategist" not in (system or ""):
                reply, asked = json.loads(chunk.text), " ".join(self.payloads[-1].get("conversation_context", []))
                for copy in reply["copies"]:
                    copy["body"] = SHORT
                    if "Your Instagram carousel has" in asked:
                        world.extra.append(self.payloads[-1]["platforms"])
                        copy["body"] = FULL if "Change request" in asked else SHORT
                chunk.text = json.dumps(reply)
            yield chunk

    monkeypatch.setattr(type(world.model), "stream", stream)
    world.run()
    world.extra.clear()
    return world


def lines_now(w):
    return body_lines(of(CampaignState.model_validate_json((w.out / "state.json").read_text("utf-8"))))


def test_an_instagram_revise_lengthens_a_short_carousel(revised):
    assert revised.revise("Make the Instagram tone more formal") == 0
    assert revised.extra == [["instagram"]] and lines_now(revised) == 3


@pytest.mark.parametrize("change", ["Make it shorter", "Make the Instagram copy shorter", "The Instagram post is too long"])
def test_shorter_copy_is_never_lengthened_and_it_is_remembered(revised, change):
    assert revised.revise(change) == 0
    assert revised.extra == [] and lines_now(revised) == 2
    revised.revise("Make the Instagram tone more formal")
    assert revised.extra == [] and lines_now(revised) == 2
    revised.revise("Make the Instagram copy longer")
    assert revised.extra == [["instagram"]] and lines_now(revised) == 3


def test_a_change_to_another_platform_leaves_the_carousel_alone(revised):
    revised.revise("Make the LinkedIn tone more formal")
    assert revised.extra == [] and lines_now(revised) == 2
