"""One more try at a YouTube script, a LinkedIn post or an Instagram carousel that the claim checks
left too short.

The checks delete lines, so a script can end far below its 30 seconds, a post far below the 100 words
asked for, and a carousel with two body lines, although the writer wrote enough. The critic's "Lengthen the voiceover" fix
does not start a revision when the post passes, so the copywriting step asks once more itself: one
writer call per platform, through the same checks. The new version is used whole or not at all,
each with its own evidence.
"""
from __future__ import annotations

import copy as copying
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from campaignforge.rag.pipeline import (SAFE_BODY, SAFE_CTA, SAFE_DESCRIPTION, SAFE_HEADLINE, SAFE_HEADLINES,
                                        SAFE_HOOK, BrandGrounder, Grounding, cta_key)
from campaignforge.revise import _sub_blueprint
from campaignforge.schemas.blueprint import CampaignBlueprint, CreativeBrief, Platform
from campaignforge.rag.screen import normalise
from campaignforge.studio.formats import (CAROUSEL_MIN_LINES, MAX_CAROUSEL_SLIDES, POST_AIM_WORDS,
                                          POST_MAX_WORDS, POST_MIN_WORDS, POST_STRUCTURE, SCRIPT_AIM_WORDS,
                                          SCRIPT_MAX_WORDS, SCRIPT_MIN_WORDS, build_deliverable, linkedin_words,
                                          split_post)


class _OneCall:
    """The writer's client for exactly one request: neither a provider error nor malformed JSON is
    tried again (this call is optional). A shallow copy, so the shared client keeps its retries and
    both count in the same cost tracker."""

    def __init__(self, client: Any, label: str) -> None:
        self._label = label
        self._client = copying.copy(client)
        self._client._max_retries = 0

    def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
        return self._client.generate_structured(*args, **{**kwargs, "max_repairs": 0, "label": self._label})


def spoken_words(brief: CreativeBrief) -> int:
    return build_deliverable(brief).script_words


def body_lines(brief: CreativeBrief) -> int:
    """The body lines that survived the checks: a repeated line once, the template line never."""
    return len({normalise(line) for line in split_post(brief.primary_text).body} - {normalise(SAFE_BODY)})


def body_slides(brief: CreativeBrief) -> int:
    """The body lines that get a slide: with many product lines, the last ones do not fit."""
    return sum(slide.source is None for slide in build_deliverable(brief).slides[1:-1])   # no cover, no CTA


@dataclass(frozen=True)
class _Target:
    """What "too short" means on one platform, and how the longer version is asked for."""
    what: str                                # "script": the word used in the warnings
    unit: str
    label: str                               # of the request, in the cost tracker
    count: Callable[[CreativeBrief], int]
    minimum: int                             # below this the writer is asked once more
    ask: str
    maximum: int | None = None               # a longer version than this cannot be used


TARGETS = {
    Platform.INSTAGRAM: _Target(
        "carousel", "body line(s)", "longer_carousel", body_lines, CAROUSEL_MIN_LINES,
        "Your Instagram carousel has only {words} body line(s) after the checks, too few to tell a story. Write the "
        "complete Instagram copy again with 3 to 4 body lines, one slide each: one sentence of 6 to 12 words and one "
        "idea each. Add 1 to 2 claims, not fewer than the checked version has. The carousel holds "
        f"{MAX_CAROUSEL_SLIDES} slides with the cover and the call to action, so write at most "
        f"{MAX_CAROUSEL_SLIDES - 2} body lines and claims together; a fact listed in fact_ids takes a slide too. "
        "Never pad and never repeat an idea. A line with a word from never_in_uncited_lines is deleted and makes "
        "the carousel short again."),
    Platform.LINKEDIN: _Target(
        "post", "words", "longer_post", linkedin_words, POST_MIN_WORDS,
        "Your LinkedIn post has only {words} words after the checks, too few to develop an argument. Write the "
        f"complete LinkedIn copy again with {POST_AIM_WORDS} to {POST_MAX_WORDS} words in all: {POST_STRUCTURE}. "
        "Never pad and never repeat an idea. A line with a word from never_in_uncited_lines is deleted and makes "
        "the post short again."),
    Platform.YOUTUBE: _Target(
        "script", "spoken words", "longer_script", spoken_words, SCRIPT_MIN_WORDS,
        "Your YouTube script has only {words} spoken words after the checks, so the narrator would be silent "
        f"for much of the ad. Write the complete YouTube copy again with {SCRIPT_AIM_WORDS} to "
        f"{SCRIPT_MAX_WORDS} spoken words in all (hook, body, claims and call to action): 4 body lines of 7 to "
        "9 words about the reader's day, and 2 claims that each cite a different fact. A line with a word "
        "from never_in_uncited_lines is deleted and makes the script short again.", SCRIPT_MAX_WORDS),
}


def _mine(where: str, name: str) -> bool:
    return where.split(" ", 1)[0] == name


def _facts(grounding: Grounding, name: str) -> set[str]:
    """The sources of the product lines one platform shows."""
    shown = grounding.platforms[name]
    return {*shown.claims, *(source for line in shown.cited for source in line["sources"])}


def _repeats(brief: CreativeBrief) -> int:
    parts = split_post(brief.primary_text)
    lines = [normalise(line) for line in [brief.headline, *parts.body, *(text for text, _ in parts.cited)]]
    return len(lines) - len(set(lines))


def _fallbacks(brief: CreativeBrief, grounding: Grounding, copy: Any = None) -> set[str]:
    """The parts of the post that are a template because the written one was missing or rejected."""
    name = brief.platform.value
    parts = ("headline", "hook", "description", "cta") if brief.platform == Platform.YOUTUBE else (
        "headline", "description", "cta")   # only a video has a hook line
    found = {part for part in parts
             if any(e.where == f"{name} {part}" for e in grounding.excluded)
             or (copy is not None and not getattr(copy, part).strip())}
    shown = {"headline": brief.headline in {SAFE_HEADLINE, *SAFE_HEADLINES.values()},
             "hook": SAFE_HOOK in brief.primary_text, "cta": brief.cta == SAFE_CTA,
             "description": grounding.platforms[name].description == SAFE_DESCRIPTION,
             "body": SAFE_BODY in brief.primary_text}
    return found | {part for part, template in shown.items() if template}


def _instruction(target: _Target, brief: CreativeBrief, words: int, others: Sequence[CreativeBrief]) -> str:
    text = (f"{target.ask.format(words=words)} The checked version, to build on: headline {brief.headline!r}; "
            f"text {brief.primary_text!r}; call to action {brief.cta!r}.")
    if others:
        text += (" The other platforms already use these headlines and calls to action, so do not repeat them: "
                 + "; ".join(f"{b.headline!r}, {b.cta!r}" for b in others) + ".")
    return text


def extend_copy(platform: Platform, grounder: BrandGrounder, client: Any, blueprint: CampaignBlueprint,
                grounding: Grounding, others: Sequence[CreativeBrief], request: str, context: Sequence[str],
                ) -> tuple[CampaignBlueprint, Grounding]:
    """`blueprint` and `grounding`: what BrandGrounder.ground() returned, with this platform's brief.
    `others`: the final briefs of the campaign's other platforms; they are only read.
    Returns both unchanged except for a warning, or with the longer copy and its evidence."""
    target, name = TARGETS[platform], platform.value
    brief = next(b for b in blueprint.creative_briefs if b.platform == platform)
    before = target.count(brief)

    def keep_first(why: str) -> tuple[CampaignBlueprint, Grounding]:
        note = f"{name}: the {target.what} has {before} {target.unit}; asked once for a longer one, but {why}, " \
               "so the first version was kept."
        return blueprint, replace(grounding, warnings=[*grounding.warnings, note])

    trial = replace(grounding, platforms={}, excluded=[], replaced=[], warnings=[], retry={})
    checker = grounder._checker(trial) if grounding.copy_mode == "cited" else None
    rejected = [{"platform": name, "field": e.where.split(" ", 1)[1], "text": e.text, "reason": e.reason}
                for e in grounding.excluded if _mine(e.where, name) and "first draft" not in e.where]
    try:
        written = grounder._write(_OneCall(client, target.label), _sub_blueprint(blueprint, [name]), request, trial,
                                  [*context, _instruction(target, brief, before, others)], rejections=rejected or None)
        copy = written.get(name)
        if copy is None:
            return keep_first("the writer sent no usable answer")
        trial.warnings.clear()
        fields = grounder._platform(brief, copy, trial, checker, {cta_key(b.cta) for b in others})
        new = CreativeBrief.model_validate({**brief.model_dump(mode="json"), **fields})
    except Exception as exc:  # noqa: BLE001 - the first version is complete and checked: never lose it
        return keep_first(f"the second attempt failed ({type(exc).__name__})")

    after = target.count(new)
    templates = _fallbacks(new, trial, copy) - _fallbacks(brief, grounding)
    if after <= before:
        return keep_first(f"the second had {after}")
    if target.maximum is not None and after > target.maximum:
        return keep_first(f"the second had {after}, more than fit in the video")
    if templates:
        return keep_first(f"the second lost its own {', '.join(sorted(templates))} in the checks")
    if platform == Platform.INSTAGRAM and body_slides(new) <= body_slides(brief):
        return keep_first("no more of its lines fit in the slides")
    if platform != Platform.YOUTUBE:   # the whole text is read, so more words may not hide a worse post
        needed = len(_facts(grounding, name))
        if platform == Platform.INSTAGRAM:   # 3 body lines leave room for 2 product lines
            needed = min(needed, MAX_CAROUSEL_SLIDES - 2 - CAROUSEL_MIN_LINES)
        if len(_facts(trial, name)) < needed:
            return keep_first("the second cited fewer facts")
        if _repeats(new) > _repeats(brief):
            return keep_first("the second repeated a line")
    if any(" ".join(b.headline.casefold().split()) == " ".join(new.headline.casefold().split())
           or cta_key(b.cta) == cta_key(new.cta) for b in others):
        return keep_first("the second repeated another platform's headline or call to action")

    note = f"{name}: {target.what} written again once, from {before} to {after} {target.unit}."
    return blueprint.model_copy(update={"creative_briefs": [
        new if b.platform == platform else b for b in blueprint.creative_briefs]}), replace(
        grounding, platforms={**grounding.platforms, name: trial.platforms[name]},
        excluded=[*(e for e in grounding.excluded if not _mine(e.where, name) or "first draft" in e.where),
                  *trial.excluded],
        warnings=[*(w for w in grounding.warnings if not w.startswith(f"{name}: ")), *trial.warnings, note])


def needs_longer_copy(platform: Platform, blueprint: CampaignBlueprint, grounding: Grounding) -> bool:
    """Short, and written by the writer: when it was unavailable, the template is not a length problem."""
    brief = next((b for b in blueprint.creative_briefs if b.platform == platform), None)
    return (brief is not None and platform in TARGETS and TARGETS[platform].count(brief) < TARGETS[platform].minimum
            and not any(w.startswith("Copy writer unavailable") for w in grounding.warnings))
