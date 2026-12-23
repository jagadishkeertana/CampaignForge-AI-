"""One more try at a YouTube script that is too short to fill its 30 seconds.

The claim checks delete lines, so a script can end far below the word budget although the writer
wrote enough. The critic's "Lengthen the voiceover" fix does not start a revision when the post
passes, so the copywriting step asks once more itself: YouTube only, one writer call, through the
same checks. The new version is used whole or not at all, each with its own evidence.
"""
from __future__ import annotations

import copy as copying
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from campaignforge.rag.pipeline import (SAFE_BODY, SAFE_CTA, SAFE_DESCRIPTION, SAFE_HEADLINE, SAFE_HEADLINES,
                                        SAFE_HOOK, BrandGrounder, Grounding, cta_key)
from campaignforge.revise import _sub_blueprint
from campaignforge.schemas.blueprint import CampaignBlueprint, CreativeBrief, Platform
from campaignforge.studio.formats import (SCRIPT_AIM_WORDS, SCRIPT_MAX_WORDS, SCRIPT_MIN_WORDS, build_deliverable)

NAME = Platform.YOUTUBE.value


class _OneCall:
    """The writer's client for exactly one request: neither a provider error nor malformed JSON is
    tried again (this call is optional). A shallow copy, so the shared client keeps its retries and
    both count in the same cost tracker."""

    def __init__(self, client: Any) -> None:
        self._client = copying.copy(client)
        self._client._max_retries = 0

    def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
        return self._client.generate_structured(*args, **{**kwargs, "max_repairs": 0, "label": "longer_script"})


def spoken_words(brief: CreativeBrief) -> int:
    return build_deliverable(brief).script_words


def _mine(where: str) -> bool:
    return where.split(" ", 1)[0] == NAME


def _fallbacks(brief: CreativeBrief, grounding: Grounding, copy: Any = None) -> set[str]:
    """The parts of the post that are a template because the written one was missing or rejected."""
    found = {part for part in ("headline", "hook", "description", "cta")
             if any(e.where == f"{NAME} {part}" for e in grounding.excluded)
             or (copy is not None and not getattr(copy, part).strip())}
    shown = {"headline": brief.headline in {SAFE_HEADLINE, *SAFE_HEADLINES.values()},
             "hook": SAFE_HOOK in brief.primary_text, "cta": brief.cta == SAFE_CTA,
             "description": grounding.platforms[NAME].description == SAFE_DESCRIPTION,
             "body": SAFE_BODY in brief.primary_text}
    return found | {part for part, template in shown.items() if template}


def _instruction(brief: CreativeBrief, words: int, others: Sequence[CreativeBrief]) -> str:
    text = (f"Your YouTube script has only {words} spoken words after the checks, so the narrator would be silent "
            f"for much of the ad. Write the complete YouTube copy again with {SCRIPT_AIM_WORDS} to "
            f"{SCRIPT_MAX_WORDS} spoken words in all (hook, body, claims and call to action): 4 body lines of 7 to "
            f"9 words about the reader's day, and 2 claims that each cite a different fact. A line with a word "
            f"from never_in_uncited_lines is deleted and makes the script short again. The checked version, to "
            f"build on: headline {brief.headline!r}; text {brief.primary_text!r}; call to action {brief.cta!r}.")
    if others:
        text += (" The other platforms already use these headlines and calls to action, so do not repeat them: "
                 + "; ".join(f"{b.headline!r}, {b.cta!r}" for b in others) + ".")
    return text


def extend_script(grounder: BrandGrounder, client: Any, blueprint: CampaignBlueprint, grounding: Grounding,
                  others: Sequence[CreativeBrief], request: str, context: Sequence[str],
                  ) -> tuple[CampaignBlueprint, Grounding]:
    """`blueprint` and `grounding`: what BrandGrounder.ground() returned, with the YouTube brief.
    `others`: the final briefs of the campaign's other platforms; they are only read.
    Returns both unchanged except for a warning, or with the longer YouTube copy and its evidence."""
    brief = next(b for b in blueprint.creative_briefs if b.platform == Platform.YOUTUBE)
    before = spoken_words(brief)

    def keep_first(why: str) -> tuple[CampaignBlueprint, Grounding]:
        note = f"{NAME}: the script has {before} spoken words; asked once for a longer one, but {why}, so the " \
               "first version was kept."
        return blueprint, replace(grounding, warnings=[*grounding.warnings, note])

    trial = replace(grounding, platforms={}, excluded=[], replaced=[], warnings=[], retry={})
    checker = grounder._checker(trial) if grounding.copy_mode == "cited" else None
    rejected = [{"platform": NAME, "field": e.where.split(" ", 1)[1], "text": e.text, "reason": e.reason}
                for e in grounding.excluded if _mine(e.where) and "first draft" not in e.where]
    try:
        written = grounder._write(_OneCall(client), _sub_blueprint(blueprint, [NAME]), request, trial,
                                  [*context, _instruction(brief, before, others)], rejections=rejected or None)
        copy = written.get(NAME)
        if copy is None:
            return keep_first("the writer sent no usable answer")
        trial.warnings.clear()
        fields = grounder._platform(brief, copy, trial, checker, {cta_key(b.cta) for b in others})
        new = CreativeBrief.model_validate({**brief.model_dump(mode="json"), **fields})
    except Exception as exc:  # noqa: BLE001 - the first version is complete and checked: never lose it
        return keep_first(f"the second attempt failed ({type(exc).__name__})")

    after = spoken_words(new)
    templates = _fallbacks(new, trial, copy) - _fallbacks(brief, grounding)
    if after <= before:
        return keep_first(f"the second had {after}")
    if after > SCRIPT_MAX_WORDS:
        return keep_first(f"the second had {after}, more than fit in the video")
    if templates:
        return keep_first(f"the second lost its own {', '.join(sorted(templates))} in the checks")
    if any(" ".join(b.headline.casefold().split()) == " ".join(new.headline.casefold().split())
           or cta_key(b.cta) == cta_key(new.cta) for b in others):
        return keep_first("the second repeated another platform's headline or call to action")

    note = f"{NAME}: script written again once, from {before} to {after} spoken words."
    return blueprint.model_copy(update={"creative_briefs": [
        new if b.platform == Platform.YOUTUBE else b for b in blueprint.creative_briefs]}), replace(
        grounding, platforms={**grounding.platforms, NAME: trial.platforms[NAME]},
        excluded=[*(e for e in grounding.excluded if not _mine(e.where) or "first draft" in e.where), *trial.excluded],
        warnings=[*(w for w in grounding.warnings if not w.startswith(f"{NAME}: ")), *trial.warnings, note])


def needs_longer_script(blueprint: CampaignBlueprint, grounding: Grounding) -> bool:
    """Short, and written by the writer: when it was unavailable, the template is not a length problem."""
    brief = next((b for b in blueprint.creative_briefs if b.platform == Platform.YOUTUBE), None)
    return (brief is not None and spoken_words(brief) < SCRIPT_MIN_WORDS
            and not any(w.startswith("Copy writer unavailable") for w in grounding.warnings))
