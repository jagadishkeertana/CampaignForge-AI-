"""Platform limits for the critic's `char_limit` check (docs/WEEK2_PLAN.md, section 3).

PLATFORM_LIMITS holds only values already enforced somewhere in this repository, imported
from where they live so there is one source of truth:

* the copy-writer schema (rag.pipeline.PlatformCopy) and blueprint schema (CreativeBrief),
* the publish queue (tools.publisher), which refuses posts over these limits today.

Limits that would have to come from platform documentation are NOT guessed. They are listed
in UNVERIFIED_LIMITS with value None and must be checked against the platform's current
documentation (and the source recorded here) before the demo. The critic must skip a check
whose value is None, never invent one.
"""
from __future__ import annotations

from typing import NamedTuple

from campaignforge.rag.pipeline import MAX_BODY_CHARS, MAX_SENTENCE_CHARS, PlatformCopy
from campaignforge.schemas.blueprint import CreativeBrief, Platform
from campaignforge.tools.publisher import (INSTAGRAM_MAX_HASHTAGS, MAX_CHARS,
                                           YOUTUBE_MAX_DESCRIPTION_BYTES, YOUTUBE_MAX_TITLE_CHARS)


def _max_length(model, field: str) -> int:
    for item in model.model_fields[field].metadata:
        if getattr(item, "max_length", None) is not None:
            return item.max_length
    raise LookupError(f"{model.__name__}.{field} has no max_length")


class Limit(NamedTuple):
    value: int
    unit: str      # "chars", "bytes", "items"
    source: str    # where this repository enforces it


# Copy-writer schema limits: the same for every platform.
COPY_LIMITS: dict[str, Limit] = {
    "headline": Limit(_max_length(PlatformCopy, "headline"), "chars", "rag.pipeline.PlatformCopy"),
    "hook": Limit(_max_length(PlatformCopy, "hook"), "chars", "rag.pipeline.PlatformCopy"),
    "description": Limit(_max_length(PlatformCopy, "description"), "chars", "rag.pipeline.PlatformCopy"),
    "cta": Limit(_max_length(PlatformCopy, "cta"), "chars", "rag.pipeline.PlatformCopy"),
    "body_lines": Limit(_max_length(PlatformCopy, "body"), "items", "rag.pipeline.PlatformCopy"),
    "hashtags_written": Limit(_max_length(PlatformCopy, "hashtags"), "items", "rag.pipeline.PlatformCopy"),
    "sentence": Limit(MAX_SENTENCE_CHARS, "chars", "rag.pipeline.MAX_SENTENCE_CHARS"),
    "post_body": Limit(MAX_BODY_CHARS, "chars", "rag.pipeline.MAX_BODY_CHARS"),
    "brief_primary_text": Limit(_max_length(CreativeBrief, "primary_text"), "chars",
                                "schemas.blueprint.CreativeBrief"),
}

# Per-platform limits the publish queue already enforces (tools/publisher.py).
PLATFORM_LIMITS: dict[Platform, dict[str, Limit]] = {
    Platform.LINKEDIN: {
        "post_text": Limit(MAX_CHARS["linkedin"], "chars", "tools.publisher.MAX_CHARS"),
    },
    Platform.INSTAGRAM: {
        "post_text": Limit(MAX_CHARS["instagram"], "chars", "tools.publisher.MAX_CHARS"),
        # An app limit chosen in publisher.py, not the platform's own maximum.
        "hashtags": Limit(INSTAGRAM_MAX_HASHTAGS, "items", "tools.publisher.INSTAGRAM_MAX_HASHTAGS (app limit)"),
    },
    Platform.YOUTUBE: {
        "title": Limit(YOUTUBE_MAX_TITLE_CHARS, "chars", "tools.publisher.YOUTUBE_MAX_TITLE_CHARS"),
        "description": Limit(YOUTUBE_MAX_DESCRIPTION_BYTES, "bytes",
                             "tools.publisher.YOUTUBE_MAX_DESCRIPTION_BYTES"),
    },
}

# TODO(before demo): confirm each value from current platform documentation, record the
# source URL and date in the comment, then move it into PLATFORM_LIMITS. Until then the
# critic skips these checks. Do not fill in a number from memory.
UNVERIFIED_LIMITS: dict[Platform, dict[str, None]] = {
    Platform.LINKEDIN: {
        "text_before_see_more": None,   # visible characters before the feed truncates a post
        "hashtags": None,               # platform maximum, if any (brand memory may set a lower one)
        "headline_in_feed": None,       # visible headline length on single-image posts
    },
    Platform.INSTAGRAM: {
        "caption_before_more": None,    # visible caption characters before "... more"
        "hashtags_platform_max": None,  # the platform's own maximum (publisher.py uses an app limit)
    },
    Platform.YOUTUBE: {
        "tags_total_chars": None,       # combined length of video tags
        "description_visible": None,    # characters shown above "...more"
    },
}


def limit(platform: Platform, name: str) -> Limit | None:
    """A confirmed limit, or None when it is unknown or still unverified."""
    found = PLATFORM_LIMITS.get(Platform(platform), {}).get(name) or COPY_LIMITS.get(name)
    return found
