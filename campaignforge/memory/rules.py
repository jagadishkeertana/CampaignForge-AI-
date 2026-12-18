"""Typed brand rules. A rule is data the code can ENFORCE, not just text for a prompt."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RuleKey = Literal["primary_color", "accent_color", "no_emoji", "max_hashtags",
                  "hook_seconds", "preferred_cta", "tone", "banned_word", "banned_topic", "note"]
PlatformScope = Literal["all", "linkedin", "instagram", "youtube"]

# One active value per (key, platform). A new value replaces the old one (kept in history).
SINGLE_VALUE: frozenset[str] = frozenset(
    {"primary_color", "accent_color", "no_emoji", "max_hashtags", "hook_seconds",
     "preferred_cta", "tone"})
# Many active values; adding an existing one is a no-op.
MULTI_VALUE: frozenset[str] = frozenset({"banned_word", "banned_topic", "note"})
GLOBAL_ONLY: frozenset[str] = frozenset({"primary_color", "accent_color"})
_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


class BrandRule(BaseModel):
    """One rule. `statement` is the human sentence shown in the copy deck."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    key: RuleKey
    platform: PlatformScope = "all"
    value: str | int | bool
    statement: str = Field(min_length=3, max_length=300)

    @field_validator("statement")
    @classmethod
    def _one_line(cls, v: str) -> str:
        return " ".join(v.split())

    @model_validator(mode="after")
    def _check_value(self) -> "BrandRule":
        k, v = self.key, self.value
        if k in GLOBAL_ONLY and self.platform != "all":
            raise ValueError(f"{k} applies to every platform")
        if k in ("primary_color", "accent_color"):
            if not isinstance(v, str) or not _HEX.match(v):
                raise ValueError(f"{k} must be a #RRGGBB colour")
            self.value = v.upper()
        elif k == "no_emoji":
            if not isinstance(v, bool):
                raise ValueError("no_emoji must be true or false")
        elif k == "max_hashtags":
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 30:
                raise ValueError("max_hashtags must be a whole number from 0 to 30")
        elif k == "hook_seconds":
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 30:
                raise ValueError("hook_seconds must be a whole number from 1 to 30")
        elif k == "preferred_cta":
            if not isinstance(v, str) or not 2 <= len(v) <= 30:
                raise ValueError("preferred_cta must be 2 to 30 characters")
        elif k == "banned_word":
            if not isinstance(v, str) or not 2 <= len(v) <= 40 or not re.search(r"\w", v):
                raise ValueError("banned_word must be a word or short phrase")
            self.value = " ".join(v.casefold().split())
        elif k == "banned_topic":  # "pricing" (a known topic, rag/topics.py) or literal words
            from campaignforge.rag.topics import canonical_topic
            topic = canonical_topic(v) if isinstance(v, str) else ""
            if not 2 <= len(topic) <= 40 or not re.search(r"\w", topic):
                raise ValueError("banned_topic must be a topic of 2 to 40 characters, e.g. pricing")
            self.value = topic
        elif k in ("tone", "note"):
            limit = 120 if k == "tone" else 300
            if not isinstance(v, str) or not 2 <= len(v) <= limit:
                raise ValueError(f"{k} must be text up to {limit} characters")
            self.value = " ".join(v.split())
        return self


class StoredRule(BrandRule):
    model_config = ConfigDict(extra="forbid")

    id: int
    created_at: str
    active: bool = True
    replaced_by: int | None = None
