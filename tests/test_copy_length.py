"""LinkedIn and Instagram length targets, one extra LinkedIn attempt, and script timing.

LinkedIn under 80 words after the claim checks is written once more (studio/lengthen.py), like a
short YouTube script (tests/test_script_extension.py). Every beat of a script gets the seconds its
words need whenever the script fits in 30 whole seconds; otherwise the critic says so.
"""
from __future__ import annotations

import json
import math

import pytest

from campaignforge.llm.base import LLMTransientError
from campaignforge.llm.client import LLMClient
from campaignforge.rag.pipeline import PlatformCopy
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio import formats
from campaignforge.studio.critic import critique, script_timing_fix
from campaignforge.studio.revise import length_request
from campaignforge.studio.state import CampaignState
from tests.test_critic import make_state
from tests.test_script_extension import LONG as YOUTUBE_LONG
from tests.test_studio_graph import IG, LI, YT, CountingWriter, FakeCritic, brand, brief, studio  # noqa: F401
from tests.test_studio_revise import brand as revise_brand  # noqa: F401
from tests.test_studio_revise import world  # noqa: F401

# Four sentences of 15 to 22 words: the problem, what it does to the team, its cause, a better way.
ARGUMENT = [
    "Requests arrive in private messages, in meetings and in one crowded inbox, so your team starts the week by searching.",
    "People then spend their mornings asking who owns the next step, and the real work waits until late afternoon.",
    "The cause is rarely the people, because the steps between teams live in private messages and old spreadsheets.",
    "Write down who owns the next step, agree on where requests start, and discuss open work together each week.",
]
SHORT = ["Does work wait?"]


# ---------- 1 and 2: what the writer is asked for ----------------------------------------------
def test_linkedin_guidance_asks_for_an_argument_of_100_to_150_words():
    text = formats.FORMAT_GUIDANCE[LI]
    for part in ("100 to 150 words", "clear point of view", "exactly 4 body lines", "15 to 22 words", "2 to 3 claims",
                 "cite a different fact", "never pad", "never repeat"):
        assert part in text, part
    order = [text.index(x) for x in ("the problem, ", "costs the team", "its cause", "a better way")]
    assert order == sorted(order)


def test_linkedin_guidance_fits_the_reply_schema():
    """The schema holds 4 body lines, so the point of view must be asked for in the headline."""
    PlatformCopy(platform=LI, headline="x", body=ARGUMENT, fact_ids=[], cta="x")
    with pytest.raises(ValueError):
        PlatformCopy(platform=LI, headline="x", body=[*ARGUMENT, "One more."], fact_ids=[], cta="x")
    assert "the headline states a clear point of view" in formats.FORMAT_GUIDANCE[LI]


def test_instagram_guidance_stays_within_the_carousel():
    text = formats.FORMAT_GUIDANCE[IG]
    for part in ("3 to 4 body lines", "6 to 12 words", "one idea each", "1 to 2 claims"):
        assert part in text, part
    room = formats.MAX_CAROUSEL_SLIDES - 2
    assert f"holds {formats.MAX_CAROUSEL_SLIDES} slides" in text and f"at most {room} body lines and claims" in text


@pytest.mark.parametrize("body, claims", [(4, 1), (3, 2)])
def test_the_instagram_mixes_we_ask_for_lose_no_line(body, claims):
    lines = [f"Work waits in inbox {c} again today." for c in "abcd"[:body]]
    lines += [f"The plan has part {c}. [Product Fact Sheet, Page 2]" for c in "xy"[:claims]]
    slides, _ = formats.instagram_carousel(brief(IG, "\n".join(lines)))
    assert len(slides) == body + claims + 2 == formats.MAX_CAROUSEL_SLIDES


def test_linkedin_words_leave_out_citations_hashtags_and_repeats():
    b = brief(LI, "Work waits here.\nWork waits here!\nThe free trial lasts 14 days. [Product Fact Sheet, Page 2]\n#Ops #B2B")
    assert formats.linkedin_words(b) == len(b.headline.split()) + 3 + 6 + len(b.cta.split())


# ---------- 3: one more try at a short LinkedIn post -------------------------------------------
class PostWriter(CountingWriter):
    """`first` overrides LinkedIn when all platforms are written, `second` when it is asked for alone
    (an exception is raised, a string is sent as it is). YouTube is long enough unless `script` says so."""

    def __init__(self, first=None, second=None, script=None):
        super().__init__()
        self.first, self.second = first or {"body": SHORT}, second
        self.script, self.payloads = script or YOUTUBE_LONG, []

    def stream(self, prompt, *, system=None, **kwargs):
        if "marketing strategist" in (system or ""):
            yield from super().stream(prompt, system=system, **kwargs)
            return
        payload = json.loads(prompt.split("\n\nYour previous")[0])
        self.payloads.append(payload)
        alone = payload["platforms"] == ["linkedin"]
        for chunk in super().stream(prompt, system=system, **kwargs):
            if alone and isinstance(self.second, Exception):
                raise self.second
            reply = json.loads(chunk.text)
            for copy in reply["copies"]:
                copy.update(hashtags=["#Operations", "#B2B"], fact_ids=copy["fact_ids"][:2])
                if copy["platform"] == "youtube":
                    copy["body"] = self.script
                if copy["platform"] == "linkedin" and not isinstance(self.second, str):
                    copy.update((self.second or {}) if alone else self.first)
                elif copy["platform"] == "linkedin":
                    copy.update(self.first)
            reply["copies"] = [c for c in reply["copies"] if c["platform"] in payload["platforms"]]
            chunk.text = self.second if alone and isinstance(self.second, str) else json.dumps(reply)
            yield chunk

    @property
    def extra(self):
        return [p for p in self.writer_platforms if p == ["linkedin"]]


def post(state):
    return next(b for b in state.blueprint.creative_briefs if b.platform == LI)


def words(state):
    return formats.linkedin_words(post(state))


def notes(state):
    return [w for w in state.warnings if w.startswith("linkedin: ") and "longer" in w or "written again once" in w]


def go(tmp_path, brand, first=None, second=None, script=None, **kw):  # noqa: F811
    writer = PostWriter(first, second, script)
    return *studio(tmp_path, brand, writer=writer, **kw)[:2], writer


def test_a_short_post_is_replaced_by_a_longer_one(tmp_path, brand):  # noqa: F811
    plain, *_ = go(tmp_path / "a", brand, second=LLMTransientError("503"))
    state, out, writer = go(tmp_path / "b", brand, second={"body": ARGUMENT})
    assert words(plain) < formats.POST_MIN_WORDS and 100 <= words(state) <= 150
    assert len(writer.extra) == 1
    asked = writer.payloads[-1]["conversation_context"][-1]
    assert f"only {words(plain)} words" in asked and "100 to 150" in asked and "exactly 4 body lines" in asked
    assert all(line in post(state).primary_text for line in ARGUMENT)
    assert notes(state) == [f"linkedin: post written again once, from {words(plain)} to {words(state)} words."]
    report = json.loads((out / "grounding_report.json").read_text("utf-8"))
    assert report["claims_by_platform"]["linkedin"] == state.grounding.claims_by_platform["linkedin"] != []
    for p in (IG, YT):                                             # the other platforms are untouched
        assert [b for b in state.blueprint.creative_briefs if b.platform == p] == \
               [b for b in plain.blueprint.creative_briefs if b.platform == p]


KEPT = {
    "shorter": ({"body": ["Work waits."]}, "the second had"),
    "same length": ({"body": ["Do tasks wait?"]}, "the second had"),
    "every line rejected": ({"body": ["Everyone saves hours.", "Our tool cuts costs."]}, "lost its own body"),
    "headline rejected": ({"body": ARGUMENT, "headline": "Save hours with automation"}, "lost its own headline"),
    "description rejected": ({"body": ARGUMENT, "description": "The best tool for everyone."}, "lost its own description"),
    "CTA missing": ({"body": ARGUMENT, "cta": " "}, "lost its own cta"),
    "fewer facts": ({"body": ARGUMENT, "fact_ids": ["F1"]}, "cited fewer facts"),
    "padded with a repeat": ({"body": [*ARGUMENT[:3], ARGUMENT[0]]}, "repeated a line"),
    "headline of another platform": ({"body": ARGUMENT, "headline": "Where does work get stuck?"}, "another platform's"),
    "CTA of another platform": ({"body": ARGUMENT, "cta": "Book a process demo"}, "another platform's"),
    "provider error": (LLMTransientError("503"), "no usable answer"),
    "unexpected error": (RuntimeError("bug"), "failed (RuntimeError)"),
    "not JSON": ("sorry", "no usable answer"),
}


@pytest.fixture(scope="module")
def first_only(tmp_path_factory, brand):  # noqa: F811
    return go(tmp_path_factory.mktemp("first"), brand, second=LLMTransientError("503"))[0]


@pytest.mark.parametrize("second, why", KEPT.values(), ids=KEPT.keys())
def test_a_worse_or_failed_second_version_is_dropped_with_its_evidence(tmp_path, brand, first_only, second, why):  # noqa: F811
    state, _, writer = go(tmp_path, brand, second=second)
    assert len(writer.extra) == 1                                  # a failed call is not repeated either
    assert state.done and state.errors == [] and state.blueprint == first_only.blueprint
    assert state.grounding.model_dump(exclude={"warnings"}) == first_only.grounding.model_dump(exclude={"warnings"})
    [note] = notes(state)
    assert why in note and "first version was kept" in note
    assert not any("Copy writer unavailable" in w for w in state.warnings)


def test_rejected_lines_of_the_second_version_never_reach_the_post(tmp_path, brand):  # noqa: F811
    state, *_ = go(tmp_path, brand, second={"body": [*ARGUMENT[:3], "Everyone saves hours."]})
    assert "Everyone saves" not in post(state).primary_text and ARGUMENT[0] in post(state).primary_text
    assert any(e.where == "linkedin text" and "Everyone" in e.text for e in state.grounding.excluded)


def test_rejected_lines_can_make_a_long_draft_short(tmp_path, brand):  # noqa: F811
    """The length is measured after the checks, and the extra request names the rejected lines."""
    bad = [f"Everyone {line[0].lower()}{line[1:]}" for line in ARGUMENT]
    state, _, writer = go(tmp_path, brand, first={"body": bad}, second={"body": ARGUMENT})
    assert len(writer.extra) == 1 and words(state) >= 100
    assert {r["text"] for r in writer.payloads[-1]["previous_rejections"]} == set(bad)


def test_a_post_of_80_words_or_more_costs_no_extra_call(tmp_path, brand):  # noqa: F811
    state, _, writer = go(tmp_path, brand, first={"body": ARGUMENT})
    assert words(state) >= formats.POST_MIN_WORDS and writer.extra == [] and notes(state) == []


def test_one_extra_call_per_platform_when_both_are_short(tmp_path, brand):  # noqa: F811
    state, _, writer = go(tmp_path, brand, second={"body": ARGUMENT}, script=SHORT)
    assert writer.writer_platforms[-2:] == [["linkedin"], ["youtube"]]
    assert writer.writer_platforms.count(["youtube"]) == len(writer.extra) == 1
    assert ARGUMENT[0] in post(state).primary_text                 # not undone by the YouTube attempt


def test_at_most_one_extra_call_in_a_run_with_revision_rounds(tmp_path, brand):  # noqa: F811
    critic = FakeCritic(policy=lambda p, call: 4 if p == "linkedin" else 10)
    state, _, writer = go(tmp_path, brand, second={"body": SHORT}, critic=critic, max_rounds=2)
    assert state.revision_round == 2
    assert len(writer.extra) == 3                                  # two revision rounds + one extra call


# ---------- 3: revise --------------------------------------------------------------------------
@pytest.fixture
def revised(world, monkeypatch):  # noqa: F811
    """Every written post is short; the extra LinkedIn request gets the long body."""
    original, world.extra = type(world.model).stream, []

    def stream(self, prompt, *, system=None, **kwargs):
        for chunk in original(self, prompt, system=system, **kwargs):
            if "QA reviewer" not in (system or "") and "marketing strategist" not in (system or ""):
                reply, asked = json.loads(chunk.text), " ".join(self.payloads[-1].get("conversation_context", []))
                changing = "Change request" in asked
                for copy in reply["copies"]:
                    copy["body"] = [f"Is work stuck again{'?' if changing else ' today?'}"]
                    if "Your LinkedIn post has" in asked:
                        world.extra.append(self.payloads[-1]["platforms"])
                        copy["body"] = ARGUMENT if changing else SHORT
                chunk.text = json.dumps(reply)
            yield chunk

    monkeypatch.setattr(type(world.model), "stream", stream)
    world.run()
    world.extra.clear()
    return world


def length(w):
    return words(CampaignState.model_validate_json((w.out / "state.json").read_text("utf-8")))


def test_a_linkedin_revise_lengthens_a_short_post(revised):
    assert revised.revise("Make the LinkedIn tone more formal") == 0
    assert revised.extra == [["linkedin"]] and length(revised) >= formats.POST_MIN_WORDS


@pytest.mark.parametrize("change", ["Make it shorter", "Make the LinkedIn copy shorter", "The LinkedIn post is too long",
                                    "Shorten the LinkedIn text", "Condense the LinkedIn post"])
def test_shorter_copy_is_never_lengthened(revised, change):
    assert revised.revise(change) == 0
    assert revised.extra == [] and length(revised) < formats.POST_MIN_WORDS
    context = " ".join(revised.model.payloads[-1]["conversation_context"])
    assert "comes before the number of lines and words" in context


def test_shorter_still_holds_for_the_next_revise_until_longer_is_asked_for(revised):
    revised.revise("Make the LinkedIn copy shorter")
    revised.revise("Make the LinkedIn tone more formal")
    assert revised.extra == [] and length(revised) < formats.POST_MIN_WORDS
    revised.revise("Make the LinkedIn copy longer")
    assert revised.extra == [["linkedin"]] and length(revised) >= formats.POST_MIN_WORDS
    assert not any("keep it short" in d for d in revised.session().decisions)


LONGER = ["The LinkedIn post is too short, make it longer", "The LinkedIn post is too short",
          "Expand the LinkedIn post, it feels short", "The LinkedIn post feels short", "The LinkedIn post is short",
          "The LinkedIn post looks short", "The LinkedIn post is not long enough", "Make the LinkedIn post longer",
          "Lengthen the LinkedIn post", "Expand the LinkedIn post"]
SHORTER = ["Make it shorter", "The LinkedIn post is too long", "Keep the LinkedIn post no longer than 80 words"]


def writer_context(w):
    return " ".join(w.model.payloads[-1]["conversation_context"])


@pytest.mark.parametrize("change", LONGER)
def test_a_request_for_longer_copy_gets_the_extra_attempt(revised, change):
    assert length_request(change) == "longer"
    assert revised.revise(change) == 0
    assert revised.extra == [["linkedin"]] and length(revised) >= formats.POST_MIN_WORDS


@pytest.mark.parametrize("change", LONGER)
def test_longer_after_shorter_clears_the_decision_in_the_same_revise(revised, change):
    revised.revise("Make it shorter")                              # all three platforms
    assert revised.extra == [] and "linkedin copy: keep it short" in revised.session().decisions
    seen = len(revised.model.payloads)
    assert revised.revise(change) == 0
    assert revised.extra == [["linkedin"]] and length(revised) >= formats.POST_MIN_WORDS
    for payload in revised.model.payloads[seen:]:                  # every writer call of this revise
        context = " ".join(payload["conversation_context"])
        assert "asked for shorter" not in context and "linkedin copy: keep it short" not in context
    kept = [d for d in revised.session().decisions if "keep it short" in d]
    assert sorted(kept) == ["instagram copy: keep it short", "youtube copy: keep it short"]    # not named


@pytest.mark.parametrize("change", SHORTER)
def test_a_request_for_shorter_copy_blocks_the_extra_attempt_and_is_remembered(revised, change):
    assert length_request(change) == "shorter"
    assert revised.revise(change) == 0
    assert revised.extra == [] and length(revised) < formats.POST_MIN_WORDS
    assert "asked for shorter linkedin" in writer_context(revised)
    assert "linkedin copy: keep it short" in revised.session().decisions


@pytest.mark.parametrize("change, expected", [
    ("The post isn't long enough", "longer"), ("It's a bit short", "longer"), ("It\u2019s short", "longer"),
    ("Make it longer and less formal", "longer"),
    ("Make it shorter, but not too short", "shorter"), ("The post must not be longer than 80 words", "shorter"),
    ("Don't make it longer", "less"), ("Make sure the post is short", "less"), ("Write a short post", "less"),
    ("The post is too short, but make the hook shorter", "less"), ("Use fewer hashtags", "less"),
    ("The post should no longer mention Slack", None), ("Make the tone more executive", None),
])
def test_length_request_on_near_misses(change, expected):
    assert length_request(change) == expected


def test_shorter_on_one_platform_does_not_hold_for_another(revised):
    revised.revise("Make the YouTube copy shorter")
    assert revised.extra == []
    revised.revise("Make the LinkedIn tone more formal")
    assert revised.extra == [["linkedin"]]


# ---------- 4: the 30-second script ------------------------------------------------------------
def line(n):
    return " ".join(["word"] * (n - 1) + ["end."])


def beats_of(hook, body, claims, cta="Book a demo"):
    rows = [f"Hook (first 5 seconds): {line(hook)}", *(f"B{i} {line(n - 1)}" for i, n in enumerate(body)),
            *(f"C{i} {line(n - 1)} [Product Fact Sheet, Page 1]" for i, n in enumerate(claims))]
    return formats.youtube_script(brief(YT, "\n".join(rows)).model_copy(update={"cta": cta}))


def times(beats):
    return [(b.start_s, b.end_s) for b in beats]


def continuous(beats):
    return beats[0].start_s == 0 and beats[-1].end_s == 30 and all(a.end_s == b.start_s for a, b in zip(beats, beats[1:]))


def test_four_lines_of_12_words_and_a_9_word_claim_fit():
    beats = beats_of(8, [12] * 4, [9])
    assert len(beats[1].voiceover.split()) == 48 and beats[1].end_s - beats[1].start_s >= 20
    assert continuous(beats) and formats.unfit_beats(beats) == []


def test_no_body_and_no_claims_leaves_no_gap():
    beats = beats_of(8, [], [])
    assert times(beats) == [(0, 5), (5, 30)] and continuous(beats)


def test_every_beat_fits_whenever_the_script_can():
    checked = 0
    for hook in (1, 4, 8, 12, 14):
        for body in range(0, 61, 3):
            for claims in ([], [3], [9], [20], [5, 10], [9, 9, 9]):
                beats = beats_of(hook, [body] if body else [], claims)
                needed = sum(math.ceil(len(b.voiceover.split()) / formats.SPOKEN_WORDS_PER_SECOND) for b in beats)
                assert continuous(beats), (hook, body, claims)
                assert (formats.unfit_beats(beats) == []) == (needed <= 30), (hook, body, claims, times(beats))
                checked += 1
    assert checked == 630


def review(tmp_path, body, claims, hook=12):
    rows = [f"Hook (first 5 seconds): Q{line(hook)}", *map(line, body),
            *(f"{line(n)} [Product Fact Sheet, Page 1]" for n in claims)]
    state = make_state(tmp_path, briefs={"youtube": {"primary_text": "\n".join(rows)}})
    b = next(x for x in state.blueprint.creative_briefs if x.platform == YT)
    state = state.model_copy(update={"deliverables": {YT: formats.build_deliverable(b)}})
    return state, critique(state, LLMClient(FakeCritic(), max_retries=0, sleep=lambda s: None), platforms=[YT])[YT]


def test_the_critic_reports_a_beat_that_is_too_short(tmp_path):
    """74 words are within the budget, but the parts need 31 whole seconds."""
    state, result = review(tmp_path, [12, 12, 12, 15], [9])
    script = state.deliverables[YT]
    [tight] = formats.unfit_beats(script.script)
    assert script.script_words <= formats.SCRIPT_MAX_WORDS and continuous(script.script)
    [fix] = [f for f in result.fixes if "spoken in its time" in f]
    assert f"{tight.start_s}-{tight.end_s} s has {len(tight.voiceover.split())} words" in fix
    assert result.score <= 9 and "char_limit" not in result.hard_failures


def test_a_script_that_fits_gets_no_timing_fix_and_an_over_budget_one_fails_hard(tmp_path):
    state, result = review(tmp_path, [12] * 4, [9], hook=8)
    assert script_timing_fix(state, YT) is None and not any("in its time" in f for f in result.fixes)
    state, result = review(tmp_path, [20] * 4, [9])
    assert script_timing_fix(state, YT) is None                    # reported once, by the word budget
    assert "char_limit" in result.hard_failures and not result.passed
    assert script_timing_fix(state, Platform.LINKEDIN) is None
