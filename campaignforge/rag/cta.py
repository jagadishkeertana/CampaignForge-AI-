"""Is a call to action a complete English phrase? Plain Python, no LLM.

Live evidence: the BrightDesk run of 2026-12-25 shipped "Book a call for department", "Book a call on
goals" and "Book a call for project". The writer had left out "your" ("Book a call for your
department" is 31 characters, one over the limit), and both cta_level and the critic gave them 2 of 2.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9%$-]+(?:'[a-z]+)?")
_LINKS = frozenset("for with about around on to in at of from into".split())
_DETERMINERS = frozenset("a an the your our my their his her its this that these those any each every one another".split())
# One of the reader's own things: after a link word it needs "your" or "the" ("for your project").
# Not listed, because they are correct on their own: plurals that name an audience ("for operations
# teams"), subjects ("about pricing"), "for business", "on schedule", "to plan".
_THINGS = frozenset("""
team department project goal need office company organization organisation workflow process group workspace
workplace site building desk firm agency clinic store school campaign strategy week
""".split())
_VAGUE_PLURALS = {"goals": frozenset({"for", "on", "about", "around"}), "needs": frozenset({"for", "on", "about", "around"})}
_NEVER_LAST = frozenset("a an the your our my their for with about of from".split())


def unfinished_part(cta: str | None) -> str | None:
    """The words that miss "your" or "the" ("for project"), or None when the phrase is complete."""
    words = _WORD.findall((cta or "").casefold())
    if len(words) > 1 and words[-1] in _NEVER_LAST:
        return words[-1]
    links = [i for i, w in enumerate(words) if w in _LINKS]
    for start, end in zip(links, [*links[1:], len(words)]):
        part = words[start + 1:end]
        if not part or any(w in _DETERMINERS or w.endswith("'s") for w in part):
            continue
        if part[-1] in _THINGS or words[start] in _VAGUE_PLURALS.get(part[-1], ()):
            return " ".join(words[start:end])
    return None


def unfinished_reason(cta: str) -> str | None:
    """Why a call to action is rejected for its wording, in words the writer can act on."""
    part = unfinished_part(cta)
    return None if part is None else f'is not complete English: {part!r} needs "your" or "the"'
