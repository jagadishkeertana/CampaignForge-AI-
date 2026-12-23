"""Platform deliverables built from the VERIFIED copy (Pillar 5, Asset & Copy Generator).

LinkedIn  -> thought-leadership post + 1200x628 banner
Instagram -> carousel copy (one slide per line) + caption + 1080x1080 square visual
YouTube   -> 30-second ad script (timed beats) + 1280x720 thumbnail

Why deterministic: every line here already passed the Pillar 3 copy checks (cited lines keep
their [Doc Name, Page X] source for review). Re-wording them with a second LLM call would
bring back the risk the gate removed, and cost quota. The writer is steered towards these
formats with FORMAT_GUIDANCE (passed as context to BrandGrounder.ground), and the critic
judges the result (platform_fit). This module imports no langgraph.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from campaignforge.orchestrator import strip_citations
from campaignforge.rag.screen import normalise, normalise_copy
from campaignforge.schemas.blueprint import CreativeBrief, Platform

SCRIPT_SECONDS = 30
# Assumption, not a platform rule: narration at about 150 words per minute (2.5 words/s).
SPOKEN_WORDS_PER_SECOND = 2.5
SCRIPT_MAX_WORDS = int(SCRIPT_SECONDS * SPOKEN_WORDS_PER_SECOND)  # 75
SCRIPT_AIM_WORDS = 55   # what the writer is asked for: 55 to 75
SCRIPT_MIN_WORDS = 45   # below this the critic asks for more (a fix, not a hard failure)
HOOK_END_S = 5
CTA_START_S = 25        # at the latest a few seconds more, when the lines before it need them
MAX_CAROUSEL_SLIDES = 7  # app choice: cover + up to 5 content slides + CTA slide

FORMAT_GUIDANCE: dict[Platform, str] = {
    Platform.LINKEDIN: ("LinkedIn format: a thought-leadership post. Open the body with a clear point "
                        "of view on the audience's problem, then 2-3 short professional sentences."),
    Platform.INSTAGRAM: ("Instagram format: a carousel. Each body line becomes one slide, so write "
                         "2-4 very short, punchy lines (one idea each)."),
    Platform.YOUTUBE: (f"YouTube format: a {SCRIPT_SECONDS}-second ad script, read aloud: hook, body lines, "
                       f"claims, call to action. Aim for {SCRIPT_AIM_WORDS} to {SCRIPT_MAX_WORDS} spoken words in "
                       f"all and never more; a shorter script leaves silence. Write a hook of 7 to 10 words "
                       f"(spoken in the first {HOOK_END_S} seconds), then 4 body lines of 7 to 9 words each that "
                       f"tell one small story from the reader's working day, each adding something new, then 2 "
                       f"claims that cite different facts if there are any. The body lines follow the same "
                       f"rules as every uncited line."),
}

# Style only: the copy rules (no uncited product claims) stay in the writer's system prompt, and
# no finished example lines are given: in a live run the writer copied three of them word for word.
COPY_GUIDANCE = (
    "Copy quality: the headline is 3 to 8 words and names one concrete problem or situation this audience "
    "knows. It is never a bare topic (\"Operations leadership\") or a channel instruction (\"Watch now\", "
    "\"Read more\"). Each platform gets a different headline and a different call to action. Hook and body speak to the reader as \"you\" or "
    "\"your team\" about a specific moment in their working day; avoid empty truths such as \"Workflows require "
    "clear steps.\" Useful headline shapes, to fill with this audience's own problem: a question about a "
    "tedious task they still do by hand; an instruction to stop one specific annoyance; a question about "
    "where a specific piece of work gets stuck. Use a different shape for each platform, and end a "
    "question with a question mark. No full stop at the end of a headline.")

_CHANNEL_HEADLINE = re.compile(
    r"^(?:(?:watch|swipe|click|tap|scroll)\b.*|(?:read|learn|see|find out|discover) more|get started)[.!]?$", re.I)


def headline_problem(headline: str) -> str | None:
    """"empty": one word or a channel instruction, so it says nothing about the reader's problem.
    "thin": two words, too short to name a problem. None: fine."""
    text = " ".join(headline.split())
    words = len(text.split())
    if words <= 1 or _CHANNEL_HEADLINE.match(text):
        return "empty"
    return "thin" if words == 2 else None


_CITATION = re.compile(r"\[[^\[\]]+, Page \d+\]")
_HOOK_LINE = re.compile(r"^Hook \([^)]*\):\s*(.*)$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_STRICT = ConfigDict(extra="forbid")


class CarouselSlide(BaseModel):
    model_config = _STRICT
    number: int = Field(ge=1)
    text: str
    source: str | None = None  # "[Doc Name, Page X]" for a cited slide (review only)


class ScriptBeat(BaseModel):
    model_config = _STRICT
    start_s: int = Field(ge=0)
    end_s: int = Field(ge=1)
    voiceover: str
    on_screen: str = ""
    source: str | None = None


class PlatformDeliverable(BaseModel):
    model_config = _STRICT
    platform: Platform
    format: Literal["thought_leadership_post", "carousel", "video_script_30s"]
    post_text: str                       # LinkedIn post / Instagram caption / YouTube description
    slides: list[CarouselSlide] = Field(default_factory=list)
    script: list[ScriptBeat] = Field(default_factory=list)
    script_words: int = 0
    visual: Path | None = None
    visual_kind: Literal["banner", "square visual", "thumbnail"]


class _Parts(BaseModel):
    model_config = _STRICT
    hook: str = ""
    body: list[str] = Field(default_factory=list)     # uncited sentences
    cited: list[tuple[str, str]] = Field(default_factory=list)  # (text without citation, citation)
    hashtags: list[str] = Field(default_factory=list)


def split_post(primary_text: str) -> _Parts:
    """Read the parts back out of the verified post text (see rag.pipeline._platform)."""
    parts = _Parts()
    for raw in primary_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        hook = _HOOK_LINE.match(line)
        if hook:
            parts.hook = hook[1].strip()
        elif all(t.startswith("#") for t in line.split()):
            parts.hashtags += line.split()
        elif _CITATION.search(line):
            cite = _CITATION.findall(line)[-1]
            parts.cited.append((strip_citations(line).strip(), cite))
        else:
            parts.body += [s for s in _SENTENCE_SPLIT.split(normalise_copy(line)) if s]
    return parts


def _words(text: str) -> int:
    return len(text.split())


def _seconds(text: str) -> int:
    """Whole seconds needed to speak `text`."""
    return math.ceil(_words(text) / SPOKEN_WORDS_PER_SECOND)


def linkedin_post(brief: CreativeBrief) -> str:
    """Exactly what the publish queue receives (orchestrator._post_args)."""
    return "\n\n".join([brief.headline, strip_citations(brief.primary_text), brief.cta])


def instagram_carousel(brief: CreativeBrief, description: str = "") -> tuple[list[CarouselSlide], str]:
    parts = split_post(brief.primary_text)
    content: list[tuple[str, str | None]] = [(b, None) for b in parts.body]
    content += [(text, cite) for text, cite in parts.cited]
    room = MAX_CAROUSEL_SLIDES - 2
    if len(content) > room:  # keep every cited line; drop the last uncited ones
        cited = [c for c in content if c[1]]
        plain = [c for c in content if not c[1]][:max(0, room - len(cited))]
        content = (plain + cited)[:room]
    texts = [(brief.headline, None), *content, (brief.cta, None)]
    slides = [CarouselSlide(number=i, text=t, source=s) for i, (t, s) in enumerate(texts, start=1)]
    caption = "\n\n".join(x for x in [description, " ".join(parts.hashtags)] if x)
    return slides, caption or brief.headline


def youtube_script(brief: CreativeBrief) -> list[ScriptBeat]:
    """Timed beats: hook 0-5 s, problem 5-20 s, proof 20-25 s, CTA 25-30 s. Longer proof lines
    start earlier, and the CTA later, as far as the spoken lines need it (SPOKEN_WORDS_PER_SECOND).

    Every cited line is spoken, one beat each with its own source. The first always is; the next
    ones only while the script stays within the word budget and the seconds (else they are only in
    the video description). A body sentence that repeats the hook is not spoken a second time."""
    parts = split_post(brief.primary_text)
    hook = parts.hook or brief.headline
    problem = " ".join(s for s in parts.body if normalise(s) != normalise(hook))
    latest = max(CTA_START_S, SCRIPT_SECONDS - max(1, _seconds(brief.cta)))   # when the CTA must start
    proofs = parts.cited[:1]
    for line in parts.cited[1:]:
        texts = [text for text, _ in [*proofs, line]]
        if (sum(map(_words, [hook, problem, brief.cta, *texts])) <= SCRIPT_MAX_WORDS
                and HOOK_END_S + _seconds(problem) + sum(map(_seconds, texts)) <= latest):
            proofs.append(line)
    problem_end = HOOK_END_S + _seconds(problem)
    needed = [_seconds(text) for text, _ in proofs]
    end = min(latest, max(CTA_START_S, problem_end + sum(needed)))

    beats = [ScriptBeat(start_s=0, end_s=HOOK_END_S, voiceover=hook, on_screen=brief.headline)]
    start = HOOK_END_S
    if problem:
        start = min(end - 5, max(end - sum(needed), problem_end)) if proofs else end
        beats.append(ScriptBeat(start_s=HOOK_END_S, end_s=start, voiceover=problem))
    for i, (text, cite) in enumerate(proofs):
        stop = end if i == len(proofs) - 1 else start + needed[i]
        beats.append(ScriptBeat(start_s=start, end_s=stop, voiceover=text, on_screen=text, source=cite))
        start = stop
    beats.append(ScriptBeat(start_s=end if proofs or problem else CTA_START_S, end_s=SCRIPT_SECONDS,
                            voiceover=brief.cta, on_screen=brief.cta))
    return beats


def build_deliverable(brief: CreativeBrief, *, description: str = "",
                      visual: Path | None = None) -> PlatformDeliverable:
    platform = brief.platform
    if platform == Platform.LINKEDIN:
        return PlatformDeliverable(platform=platform, format="thought_leadership_post",
                                   post_text=linkedin_post(brief), visual=visual, visual_kind="banner")
    if platform == Platform.INSTAGRAM:
        slides, caption = instagram_carousel(brief, description)
        return PlatformDeliverable(platform=platform, format="carousel", post_text=caption,
                                   slides=slides, visual=visual, visual_kind="square visual")
    script = youtube_script(brief)
    return PlatformDeliverable(
        platform=platform, format="video_script_30s",
        post_text="\n\n".join([strip_citations(brief.primary_text), brief.cta]),
        script=script, script_words=sum(_words(b.voiceover) for b in script),
        visual=visual, visual_kind="thumbnail")


def render_deliverable(d: PlatformDeliverable, *, title: str = "", description: str = "") -> list[str]:
    """Markdown lines for the copy deck. `title` (the headline) and `description` are shown where
    the asset itself does not contain them."""
    heading = {"thought_leadership_post": "LinkedIn thought-leadership post",
             "carousel": "Instagram carousel", "video_script_30s": "YouTube 30-second ad script"}[d.format]
    lines = [f"### {heading}", f"- {d.visual_kind.capitalize()}: {d.visual or 'NOT CREATED'}"]
    if d.format == "thought_leadership_post":
        lines += [f"- Description: {description}"] if description else []
        lines += ["", "```text", d.post_text, "```"]
    elif d.format == "carousel":
        lines += [f"- Slide {s.number}: {s.text}" + (f" {s.source}" if s.source else "") for s in d.slides]
        lines += ["- Caption:", "", "```text", d.post_text, "```"]
    else:
        lines += [f"- Video title: {title}"] if title else []
        lines += [f"- Short description: {description}"] if description else []
        lines += ["", "| Time | Voiceover | On screen |", "| --- | --- | --- |"]
        lines += [f"| {b.start_s}-{b.end_s}s | {b.voiceover}{(' ' + b.source) if b.source else ''} "
                  f"| {b.on_screen} |" for b in d.script]
        lines.append(f"- Spoken words: {d.script_words} (aim {SCRIPT_AIM_WORDS}-{SCRIPT_MAX_WORDS}, budget {SCRIPT_MAX_WORDS} at "
                     f"{SPOKEN_WORDS_PER_SECOND} words/s, an assumption)")
        lines += ["- Video description:", "", "```text", d.post_text, "```"]
    return lines
