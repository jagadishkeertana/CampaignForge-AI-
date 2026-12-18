"""Banned topics: brand rules such as "Never mention pricing" made enforceable.

A banned_word rule blocks one literal word. A topic is wider: "pricing" is also "$49",
"per user per month", "free trial" and the name of a plan that carries a price ("Team plan").
TOPICS maps each known topic to regular expressions; an unknown topic ("the roadmap" when it is
not listed, "Project Atlas") falls back to its own words, matched as a whole phrase.

Used in three places (docs/PILLAR6_TRACEABILITY.md, F18): BrandGrounder drops matching facts
and guidance before the writer sees them, CopyChecker blocks a matching line whether it is
cited or not, and the critic's BANNED_TOPIC hard check names the term it found.
Pure functions, no I/O.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

_MONEY = r"(?:[$€£]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:us\s)?(?:dollars?|usd|eur|euros?|gbp|pounds?)\b|\b(?:usd|eur|gbp)\s?\d[\d,]*(?:\.\d+)?)"

# topic -> patterns (case-insensitive). Add a topic by adding an entry; aliases map the
# phrasings brand owners use onto it.
TOPICS: dict[str, tuple[str, ...]] = {
    "pricing": (
        _MONEY,
        r"\bpric(?:e|es|ed|ing)\b",
        r"\bcosts?\b|\bcosting\b",
        r"\bfees?\b",
        r"\bdiscount(?:s|ed)?\b|\b\d+\s?%\s?off\b|\bpromo(?:tion(?:al)?)?\s+codes?\b|\bcoupons?\b",
        r"\bfree\s+trials?\b|\btrial\s+period\b|\bfree\s+for\s+\d+\s+(?:days?|weeks?|months?)\b|\btry\s+(?:it\s+)?(?:for\s+)?free\b",
        r"\bper\s+(?:user|seat|month|year|licen[cs]e)\b|/\s?(?:mo|month|user|seat)\b",
        r"\bbill(?:ed|ing)\b|\bsubscriptions?\b|\bpaid\s+plans?\b",
    ),
    "roadmap": (
        r"\broadmaps?\b",
        r"\bcoming\s+soon\b|\bupcoming\b|\bfuture\s+releases?\b|\bnext\s+(?:quarter|release|version)\b",
        r"\bplanned\s+features?\b|\bin\s+development\b",
    ),
    "competitors": (
        r"\bcompetitors?\b|\bcompetition\b|\brivals?\b",
        r"\bvs\.?\b|\bversus\b|\bcompared\s+(?:to|with)\b",
    ),
}
ALIASES: dict[str, str] = {
    "price": "pricing", "prices": "pricing", "pricing": "pricing", "cost": "pricing", "costs": "pricing",
    "pricing information": "pricing", "pricing details": "pricing", "plan prices": "pricing",
    "plans and pricing": "pricing", "pricing plans": "pricing", "fees": "pricing",
    "roadmap": "roadmap", "the roadmap": "roadmap", "product roadmap": "roadmap", "future features": "roadmap",
    "upcoming features": "roadmap", "unreleased features": "roadmap",
    "competitors": "competitors", "competitor": "competitors", "the competition": "competitors",
    "competition": "competitors", "rival products": "competitors",
}
_FILLER = re.compile(r"^(?:the|our|any|anything about|about|specific|exact|product)\s+")
_TAIL = re.compile(r"\s+(?:in|on|across|anywhere|at all|ever|in any post|in posts|in the copy)\b.*$")


def canonical_topic(text: str) -> str:
    """'Pricing', 'the prices', 'pricing details in posts' -> 'pricing'. An unknown topic is
    kept as its own words (lower case, single spaces): 'Project Atlas' -> 'project atlas'."""
    topic = " ".join(str(text).casefold().replace("’", "'").split()).strip(" .,:;!\"'")
    topic = _TAIL.sub("", topic)
    while (shorter := _FILLER.sub("", topic)) != topic:
        topic = shorter
    return ALIASES.get(topic, topic)


def split_topics(text: str) -> list[str]:
    """'pricing or discounts' -> ['pricing', 'discounts']: one rule per topic."""
    parts = re.split(r"\s*(?:,|\bor\b|\band\b|/)\s*", text)
    return [p for p in (canonical_topic(p) for p in parts) if p] or [canonical_topic(text)]


def _literal(term: str) -> str:
    words = [re.escape(w) for w in term.split()]
    return r"(?<!\w)" + r"\s+".join(words) + r"(?:s|es)?(?!\w)" if words else r"(?!x)x"


def topic_patterns(topic: str, extra: Iterable[str] = ()) -> list[re.Pattern[str]]:
    patterns = list(TOPICS.get(topic, ())) or [_literal(topic)]
    patterns += [_literal(t.casefold()) for t in extra if t.strip()]
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def find_banned_topic(text: str, topics: Mapping[str, Iterable[str]]) -> tuple[str, str] | None:
    """(topic, the matched words) for the earliest mention of any banned topic, or None."""
    flat = " ".join((text or "").split())
    if not flat:
        return None
    best: tuple[int, str, str] | None = None
    for topic in sorted(topics):
        for rx in topic_patterns(topic, topics[topic]):
            m = rx.search(flat)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), topic, m.group(0).strip())
    return (best[1], best[2]) if best else None


# Requested features no brand document supports (v3 fix 4): the key term alone misses the
# copy's paraphrases ("voice cloning" came back as "Streamline audio production"), so a feature
# also brings its family's words. Only words absent from every brand document are used.
FEATURE_FAMILIES: dict[str, tuple[str, ...]] = {
    "voice": ("voice", "voices", "audio", "speech", "narration", "narrate", "voiceover", "podcast",
              "podcasts", "dubbing", "sound"),
    "translat": ("translation", "translate", "translates", "multilingual", "localisation", "localization"),
    "video": ("video editing", "footage", "video production"),
}


def feature_terms(key_term: str) -> list[str]:
    """'voice cloning' -> ['voice cloning', 'voice', 'audio', ...]; unknown -> [key_term]."""
    key = " ".join(key_term.casefold().split())
    family = [w for trigger, words in FEATURE_FAMILIES.items() if trigger in key for w in words]
    return list(dict.fromkeys([key] + family))


_PLAN = re.compile(r"\b((?:[A-Z][\w-]*\s){1,2}(?:plan|tier|edition|package))\b")


def priced_plan_names(texts: Iterable[str]) -> list[str]:
    """Plan names that appear in a sentence with a price ('The Team plan costs 49 US dollars'):
    the name alone then also counts as pricing ('Start on the Team plan')."""
    found: dict[str, None] = {}
    price = [re.compile(p, re.IGNORECASE) for p in TOPICS["pricing"][:3]]
    for text in texts:
        for sentence in re.split(r"(?<=[.!?])\s+", text or ""):
            if any(rx.search(sentence) for rx in price):
                for m in _PLAN.finditer(sentence):
                    name = re.sub(r"^(?:The|Our|A|An)\s+", "", m.group(1)).strip()
                    if name.split()[0][0].isupper() and len(name.split()) >= 2:
                        found[name] = None
    return list(found)
