"""Deterministic gate for model-written marketing text.

Rule: the model may ask questions and invite action, using an approved vocabulary of
general words. It may not state things or name features, terms, places or brands.
Product statements are added by code, verbatim from the brand PDFs, with a citation.
"""
from __future__ import annotations

import re
import unicodedata

from .vocabulary import VOCABULARY

_IMPERATIVES = frozenset(
    "ask bring book compare discover explore find get give join keep learn let let's make "
    "meet move plan put read request rethink save schedule see spend start stop swipe take "
    "talk tell try turn watch contact download register sign view rally map give simplify "
    "reclaim unlock open send share follow comment tap click visit check choose picture "
    "imagine".split()
)
_QUESTION_STARTS = frozenset(
    "what why how when where who which is are do does did can could would will should have "
    "has ready tired still want need looking struggling juggling spending losing wondering "
    "curious what's how's who's".split()
)
_ALLOWED_CAPS = frozenset({"I", "I'm", "LinkedIn", "Instagram", "YouTube"})

_CLAIM_WORDS = re.compile(
    r"\b(integrat\w*|connect\w*|sync\w*|automat\w*|support\w*|offer\w*|includ\w*|provid\w*|"
    r"deliver\w*|featur\w*|built|powered|power[s]?|enabl\w*|ensur\w*|guarantee\w*|encrypt\w*|"
    r"secur\w*|compli\w*|certif\w*|deploy\w*|host\w*|export\w*|imports?|detect\w*|predict\w*|"
    r"generat\w*|analy[sz]\w*|track\w*|eliminat\w*|reduc\w*|cuts?|saves?|saving\w*|boost\w*|"
    r"increas\w*|improv\w*|accelerat\w*|doubl\w*|tripl\w*|halv\w*|half|free|trial\w*|pric\w*|"
    r"cost[s]?|discount\w*|uptime|sla|unlimited|instant\w*|real-time|best|leading|fastest|"
    r"easiest|only|first|award\w*|trusted|proven|never|always|every\w*|all|any\w*|zero|"
    r"faster|cheaper|easier|no-code|native\w*|seamless\w*|ready|compatible|works? with|"
    r"helps?|lets?\s+(?:you|teams?)|allows?|takes?|seconds?|minutes?|hours?|percent|dollars?|"
    r"twice|double|hundred\w*|thousand\w*|million\w*|billion\w*|two|three|four|five|six|seven|"
    r"eight|nine|ten)\b",
    re.I,
)
_SELF_REFERENCE = re.compile(
    r"\b(we|we're|we've|our|ours|us|it|it's|its|(?:this|the|that)\s+(?:\w+\s+)?"
    r"(?:platform|product|tool|software|solution|app|service|system|plan))\b",
    re.I,
)
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️]")


def normalise_copy(text: str) -> str:
    """Fold look-alike forms and drop invisible characters that could hide a word."""
    text = unicodedata.normalize("NFKC", text or "").replace("’", "'")
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return " ".join(text.split())


_PUNCT = re.compile(r"[^\w\s]")


def normalise(text: str) -> str:
    """Casefold, hyphens and punctuation to spaces, single spaces ("High-quality" = "high quality").
    For comparing two lines: the critic's duplicate checks and the repeated YouTube hook."""
    return " ".join(_PUNCT.sub(" ", text.replace("_", " ")).casefold().split())


def strip_emoji(text: str) -> str:
    return " ".join(_EMOJI.sub("", text).split())


def has_emoji(text: str) -> bool:
    return bool(_EMOJI.search(text))


def screen(
    text: str,
    blocked_names: frozenset[str] = frozenset(),
    *,
    action_only: bool = True,
    cta: bool = False,
    vocabulary: frozenset[str] | None = VOCABULARY,
) -> str | None:
    """Return why the text is rejected, or None if it is safe to publish uncited."""
    text = normalise_copy(text)
    plain = strip_emoji(text)
    if not plain:
        return "empty"
    if any(c.isalpha() and not unicodedata.name(c, "").startswith("LATIN") for c in plain):
        return "uses non-Latin look-alike letters"
    if "<" in plain or ">" in plain or "[" in plain or "]" in plain:
        return "contains brackets (citations are written by code only)"
    if re.search(r"[\d%$€£₹]", re.sub(r"\bb2b\b", "", plain, flags=re.I)):
        return "contains a number, percentage or price"
    words = set(re.findall(r"[^\W_]+", plain.casefold()))
    hit = words & blocked_names
    if hit:
        return f"names something from the product documents: {', '.join(sorted(hit))}"
    reference = _SELF_REFERENCE.search(plain)
    if reference and not (cta and reference[0].casefold() == "us"):
        return f"talks about the product ({reference[0]!r}) without a cited source"
    claim = _CLAIM_WORDS.search(plain)
    if claim:
        return f"contains claim wording: {claim[0]!r}"
    for sentence in re.split(r"(?<=[.!?])\s+", plain):
        tokens = [t.strip(".,;:!?\"'()-—–") for t in re.split(r"[\s/—–]+", sentence)]
        tokens = [t for t in tokens if t]
        if not tokens:
            continue
        for position, token in enumerate(tokens):
            if token in _ALLOWED_CAPS or token == "B2B":
                continue
            if any(c.isupper() for c in token[1:]) or (position and token[0].isupper()):
                return f"contains a name or acronym: {token!r} (use sentence case)"
        if action_only:
            first = tokens[0].casefold()
            question = sentence.rstrip("\"' ").endswith("?")
            if not (first in _IMPERATIVES or (question and first in _QUESTION_STARTS)):
                return "is a statement; only questions and calls to action are allowed"
    if vocabulary is not None:
        unknown = [w for w in re.findall(r"[a-z0-9']+(?:-[a-z0-9']+)*", plain.casefold())
                   if w.strip("'") not in vocabulary
                   and not all(part in vocabulary for part in w.strip("'").split("-"))]
        if unknown:
            return f"uses words outside the approved vocabulary: {', '.join(dict.fromkeys(unknown))}"
    return None
