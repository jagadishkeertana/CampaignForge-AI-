"""Calls to action: is one complete English, and what could it name from its own post? Plain Python, no LLM.

Live evidence: the BrightDesk run of 2026-12-25 shipped "Book a call for department", "Book a call on
goals" and "Book a call for project". The writer had left out "your" ("Book a call for your
department" is 31 characters, one over the limit), and both cta_level and the critic gave them 2 of 2.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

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


# ---------- a call to action that names something from its own post (--company runs) ----------
@dataclass(frozen=True)
class Topic:
    """Two neighbouring words of the post that stand on their own as a thing: "desk bookings"."""
    text: str                # as written, in lower case
    one: str                 # for "a ... call": "desk booking"
    bare: bool               # correct after "about" without "the": not "about seating plan"


_ACTIVITIES = frozenset("""
booking planning scheduling seating training reporting staffing parking hiring sharing cleaning catering
maintenance onboarding budgeting forecasting tracking monitoring testing recruiting mapping routing sourcing
""".split())
_MASS = frozenset("space usage data storage coverage work equipment".split())
_COUNT_NOUNS = frozenset("""
plan chart schedule request policy layout rota queue shift list approval report record file budget change
review order invoice appointment visit
""".split())
_NOUN_ENDING = re.compile(r"[a-z]{3,}(?:tion|sion|ment|ance|ence|ity|ship)")
# Verbs with a noun's ending, words that say nothing, and troubles nobody books a call for.
_NOT_A_TOPIC = frozenset("""
implement supplement complement enhance advance influence mention question position function condition option
section solution situation attention moment element comment statement improvement performance efficiency
confusion frustration disruption interruption distraction duplication hesitation congestion complication absence
""".split())
_NO_FIELD = frozenset("product products platform software tool solution app service system".split())
_MEETINGS = frozenset("call chat meeting consultation conversation session demo tour visit walkthrough".split())
_TALKS = _MEETINGS - {"demo", "tour", "visit", "walkthrough"}
_TALK_VERBS = frozenset("talk speak chat ask contact".split())
# Words of a call to action that name nothing in particular.
_VAGUE = _LINKS | _DETERMINERS | _MEETINGS | frozenset("""
team goal project need department business company organization organisation group people sales us more started up
today now here it what how fit next step own new work day week thing way
""".split())
_CITATION = re.compile(r"\s*\[[^\[\]]*\]")


def _one(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes")):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith(("ss", "us", "is")) else word


def field_words(allowed: Iterable[str], identity: str = "") -> frozenset[str]:
    """The company's own words: its allowed_words.txt, and what its product is ("a desk booking
    product for hybrid offices")."""
    described = re.split(r"\bis an?\b", identity, maxsplit=1)[1:]
    found = {*allowed, *(w for text in described for w in _WORD.findall(text.casefold()))}
    return frozenset(_one(w) for w in found) - _VAGUE - _NO_FIELD


def topics(texts: Iterable[str], field: frozenset[str]) -> list[Topic]:
    """What a post is about, in reading order: a word of the company's field followed by a noun.
    Rules, not a parser: a pair that is not clearly a thing is left out."""
    found: dict[str, Topic] = {}
    for text in texts:
        for part in re.split(r"[^\w\s'-]+", _CITATION.sub("", text)):
            words = part.split()
            for first, second in zip(words, words[1:]):
                if any(w.isupper() and len(w) > 1 for w in (first, second)):
                    continue
                first, second = first.casefold(), second.casefold()
                noun = _one(second)
                activity = noun in _ACTIVITIES or noun in _MASS or (
                    bool(_NOUN_ENDING.fullmatch(noun)) and noun not in _NOT_A_TOPIC)
                if first not in field or first == noun or not (activity or noun in _COUNT_NOUNS):
                    continue
                found.setdefault(f"{first} {noun}", Topic(f"{first} {second}", f"{first} {noun}",
                                                          activity or second != noun))
    return list(found.values())


def names_part_of(cta: str, texts: Iterable[str]) -> bool:
    """The call to action names something its post is about, not only "your team" or "your goals"."""
    named = {_one(w) for w in _WORD.findall(cta.casefold())[1:]} - _VAGUE       # without its verb
    return bool(named & {_one(w) for text in texts for w in _WORD.findall(_CITATION.sub("", text).casefold())})


def topic_ctas(preferred: str | None, found: Iterable[Topic], verb: str) -> list[str]:
    """The brand's preferred call to action with a topic: "Book a call" -> "Book a call about desk
    booking", "Book a desk booking call". Without a preferred one: "Plan your desk booking". Empty for
    an action that takes no topic ("Sign up"). The caller checks length and rules."""
    base = " ".join((preferred or "").split()).rstrip(".!")
    words = base.casefold().split()
    out: list[str] = []
    for topic in found:
        if not words:
            out.append(f"{verb} your {topic.text}")
        elif topic.one.split()[0].startswith(words[0]):
            continue                                       # "Book a booking request call"
        elif len(words) >= 3 and words[1] in ("a", "an") and words[-1] in _MEETINGS:
            if words[-1] in _TALKS and topic.bare:
                out.append(f"{base} about {topic.text}")
            if len(words) == 3:
                article = "an" if topic.one[0] in "aeio" else "a"
                out.append(f"{base.split()[0]} {article} {topic.one} {words[-1]}")
        elif (words[0] in _TALK_VERBS or words[-1] == "more") and topic.bare:
            out.append(f"{base} about {topic.text}")
        elif words[-1] == "started" and topic.bare:
            out.append(f"{base} with {topic.text}")
    return out
