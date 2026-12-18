"""Merge saved brand memory with the rules read from brand PDFs.

Precedence: a saved rule (the brand owner's explicit, newer decision) overrides a document
rule. Every override is recorded in `overrides` and shown in the copy deck; nothing changes
silently. Within memory, a platform-specific rule overrides an "all platforms" rule.
"""
from __future__ import annotations

import copy
import re

from campaignforge.rag.facts import BrandRules

from .rules import StoredRule

PLATFORMS = ("linkedin", "instagram", "youtube")


def label(rule: StoredRule) -> str:
    return f"{rule.statement} [Brand memory #{rule.id}]"


def merge_rules(documents: BrandRules, stored: list[StoredRule]) -> BrandRules:
    rules = copy.deepcopy(documents)
    ordered = sorted(stored, key=lambda r: (r.platform != "all", r.id))  # specific last = wins
    for rule in ordered:
        source = f"[Brand memory #{rule.id}]"
        targets = list(PLATFORMS) if rule.platform == "all" else [rule.platform]
        key, value = rule.key, rule.value
        if key in ("primary_color", "accent_color", "hook_seconds", "preferred_cta"):
            old = getattr(rules, key)
            if old is not None and old != value and not rules.sources.get(key, "").startswith("[Brand memory"):
                rules.overrides.append(f"{key}: {value!r} {source} replaces {old!r} {rules.sources.get(key, '')}".strip())
            setattr(rules, key, value)
            rules.sources[key] = source
        elif key == "no_emoji":
            if value:
                rules.no_emoji.update(targets)
            else:
                if rules.no_emoji & set(targets):
                    rules.overrides.append(f"emoji allowed on {', '.join(targets)} {source}")
                rules.no_emoji.difference_update(targets)
        elif key == "max_hashtags":
            for p in targets:
                old = rules.max_hashtags.get(p)
                if old is not None and old != value and not rules.sources.get(f"max_hashtags.{p}", "").startswith("[Brand memory"):
                    rules.overrides.append(f"max_hashtags.{p}: {value} {source} replaces {old} "
                                           f"{rules.sources.get(f'max_hashtags.{p}', '')}".strip())
                rules.max_hashtags[p] = int(value)
                rules.sources[f"max_hashtags.{p}"] = source
        elif key == "tone":
            rules.tone[rule.platform] = str(value)
        elif key == "banned_word":
            rules.banned_words.add(str(value))
        elif key == "banned_topic":   # applies to every platform's facts (they are shared)
            rules.banned_topics.add(str(value))
        elif key == "note":
            rules.notes.append(str(value))
        _add_label(rules.applied, rule)
    if rules.primary_color and not rules.accent_color:
        rules.accent_color = rules.primary_color
    return rules


def _add_label(applied: list[str], rule: StoredRule) -> None:
    """One line per statement: "Brand hex colors ... [Brand memory #1, #2]"."""
    prefix = f"{rule.statement} [Brand memory #"
    for i, line in enumerate(applied):
        if line.startswith(prefix):
            applied[i] = f"{line[:-1]}, #{rule.id}]"
            return
    applied.append(label(rule))


def banned_in(text: str, banned: set[str]) -> str | None:
    """The first banned word or phrase the text uses (whole words, any case)."""
    flat = " ".join(text.casefold().split())
    for word in sorted(banned):
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", flat):
            return word
    return None
