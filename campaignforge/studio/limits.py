"""Platform limits for the critic's `char_limit` check (docs/WEEK2_PLAN.md, section 3).

PLATFORM_LIMITS holds only values already enforced somewhere in this repository, imported
from where they live so there is one source of truth:

* the copy-writer schema (rag.pipeline.PlatformCopy) and blueprint schema (CreativeBrief),
* the publish queue (tools.publisher), which refuses posts over these limits today.

Limits that would have to come from platform documentation are NOT guessed. They are listed
in UNVERIFIED_LIMITS with value None; the critic skips a check whose value is None, never
invents one.

Checked against the official developer documentation on 2026-12-17 (v3 fix 6):
* Instagram Graph API, IG User Media (https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/media):
  "Maximum 2200 characters, 30 hashtags, and 20 @ tags." -> confirmed.
* YouTube Data API v3, videos resource (https://developers.google.com/youtube/v3/docs/videos):
  title max 100 characters, description max 5,000 characters, neither may contain < or >;
  tags max 500 characters in total -> confirmed.
* LinkedIn Posts API (https://learn.microsoft.com/en-us/linkedin/marketing/community-management/shares/posts-api):
  states no numeric limit for commentary, hashtags, "see more" or titles. post_text 3000 stays
  an app limit (publisher.py) and is labelled so; nothing LinkedIn-specific was confirmed.
* No page documents where a feed truncates ("see more", "... more", description "...more"):
  those stay in UNVERIFIED_LIMITS.
"""
from __future__ import annotations

from typing import NamedTuple

from campaignforge.rag.pipeline import MAX_BODY_CHARS, MAX_SENTENCE_CHARS, PlatformCopy
from campaignforge.schemas.blueprint import CreativeBrief, Platform
from campaignforge.tools.publisher import (INSTAGRAM_MAX_HASHTAGS, MAX_CHARS,
                                           YOUTUBE_MAX_DESCRIPTION_BYTES, YOUTUBE_MAX_TITLE_CHARS)

INSTAGRAM_PLATFORM_MAX_HASHTAGS = 30
INSTAGRAM_MAX_MENTIONS = 20
YOUTUBE_MAX_TAGS_CHARS = 500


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
        # App limit (publisher.py): the LinkedIn Posts API page states no number. NOT confirmed.
        "post_text": Limit(MAX_CHARS["linkedin"], "chars", "tools.publisher.MAX_CHARS (app limit, not in LinkedIn docs)"),
    },
    Platform.INSTAGRAM: {
        # Confirmed: https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/media
        "post_text": Limit(MAX_CHARS["instagram"], "chars", "Instagram Graph API: max 2200 characters"),
        # An app limit chosen in publisher.py, below the platform's own maximum.
        "hashtags": Limit(INSTAGRAM_MAX_HASHTAGS, "items", "tools.publisher.INSTAGRAM_MAX_HASHTAGS (app limit)"),
        "hashtags_platform_max": Limit(INSTAGRAM_PLATFORM_MAX_HASHTAGS, "items", "Instagram Graph API: max 30 hashtags"),
        "mentions": Limit(INSTAGRAM_MAX_MENTIONS, "items", "Instagram Graph API: max 20 @ tags"),
    },
    Platform.YOUTUBE: {
        # Confirmed: https://developers.google.com/youtube/v3/docs/videos
        "title": Limit(YOUTUBE_MAX_TITLE_CHARS, "chars", "YouTube Data API: title max 100 characters"),
        # The docs say 5,000 characters; counted in UTF-8 bytes here, which is stricter.
        "description": Limit(YOUTUBE_MAX_DESCRIPTION_BYTES, "bytes",
                             "YouTube Data API: description max 5,000 characters (checked in bytes)"),
        # No tags are generated yet; recorded for when they are.
        "tags_total_chars": Limit(YOUTUBE_MAX_TAGS_CHARS, "chars", "YouTube Data API: tags max 500 characters in total"),
    },
}
YOUTUBE_FORBIDDEN_CHARS = "<>"   # title and description, YouTube Data API (source above)

# Not confirmed by any official documentation page (see the module docstring). The critic
# skips these checks. Do not fill in a number from memory.
UNVERIFIED_LIMITS: dict[Platform, dict[str, None]] = {
    Platform.LINKEDIN: {   # the Posts API page states none of these (checked 2026-12-17)
        "text_before_see_more": None,   # visible characters before the feed truncates a post
        "hashtags": None,               # platform maximum, if any (brand memory may set a lower one)
        "headline_in_feed": None,       # visible headline length on single-image posts
    },
    Platform.INSTAGRAM: {
        "caption_before_more": None,    # visible caption characters before "... more" (not documented)
    },
    Platform.YOUTUBE: {
        "description_visible": None,    # characters shown above "...more" (not documented)
    },
}


def limit(platform: Platform, name: str) -> Limit | None:
    """A confirmed limit, or None when it is unknown or still unverified."""
    found = PLATFORM_LIMITS.get(Platform(platform), {}).get(name) or COPY_LIMITS.get(name)
    return found
