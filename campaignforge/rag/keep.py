"""What a revision must keep: a post's hashtags and its cited product lines.

A rewrite in a new tone starts from an empty page, so the writer can simply leave facts out, and
nothing downstream notices: every line it did write is valid. So the revision says what the old
post had (`Keep`), minus what the request asks to remove or replace (`released`), and the grounder
puts missing items back through the same claim checks. No LLM: plain wording rules, so an unusual
way of asking for a removal is not understood and the line is kept (the safe side).
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

from .cited_copy import _known, _stem, _words
from .vocabulary import EXECUTIVE_WORDS, VOCABULARY

_ORDINARY = VOCABULARY | EXECUTIVE_WORDS | frozenset(   # function words say nothing about a fact
    "a an the it its they their this that these those is are was were be has have to and or of in on at by "
    "for from with as per all any no not only".split())


@dataclass(frozen=True)
class KeptLine:
    text: str                    # without its citation
    sources: tuple[str, ...]     # the verbatim facts behind it, as Fact.render() writes them
    verbatim: bool = False       # the line is the whole fact (strict mode, or fact_ids)


@dataclass(frozen=True)
class Keep:
    hashtags: tuple[str, ...] = ()
    lines: tuple[KeptLine, ...] = ()


# ---------- is a line's fact still in the post? --------------------------------------------
def _specific(text: str) -> set[str]:
    """The words that carry the fact: names, numbers and product terms, without plural s."""
    return {_stem(w) for w in _words(text) if not _known(w, _ORDINARY)}


def covered(line: str, shown: Iterable[str]) -> bool:
    """Do the shown product lines, in any wording, still say what `line` says? Every name and
    number, and two thirds of all its specific words."""
    shown = list(shown)
    if line in shown:
        return True
    need = _specific(line)
    have = set().union(*(_specific(s) for s in shown)) if shown else set()
    exact = {w for token in re.findall(r"\b(?:[A-Z][\w-]*|\d[\w.,]*)", line) for w in _specific(token)}
    return bool(need) and exact <= have and 3 * len(need & have) >= 2 * len(need)


# ---------- what the request lets go -------------------------------------------------------
_CLAUSE = re.compile(r"[.;,!?]+(?:\s+|$)|\s+(?:but|and|then)\s+")
_KEEP = re.compile(r"\b(?:keep|keeping|retain|preserve)\b|\b(?:without|don't|do not|never|not)\s+(?:\w+\s+)?"
                   r"(?:los|remov|drop|delet|chang|replac|cut|touch|swap|omit)\w*")
_DROP = re.compile(r"\b(?:remov(?:e|ing)|drop|delete|omit|cut|strip|lose|fewer|replace|swap|get rid of|leave out|take out|"
                   r"without|no(?! changes?\b)|(?:don't|do not|never|stop) (?:mention|includ|us|show|stat)\w*)\b")
_CHANGE = re.compile(r"\b(?:change|new|different|other|update)\b")
_OTHER_VERB = re.compile(r"\b(?:make|regenerate|redraw|write|rewrite|add|use|include|mention|give|set|turn|show)\b")
_TAGS = r"(?:hash)?tags?"
_FACTS = r"(?:facts|claims|citations|sources|cited \w+|product (?:details?|lines?|sentences?|info\w*))"
_NEW_THING = r"\b(?:change|new|different|other|update)\s+(?:(?:the|all|its|these|linkedin|instagram|youtube)\s+){{0,2}}{}\b"
_ALL_NEW = re.compile(r"\bfrom scratch\b|\bstart over\b|\b(?:completely|entirely|brand)[- ]new\b|"
                      r"\breplace (?:(?:all|the|whole|entire) ){0,2}(?:copy|post|text|everything)\b")
# A request names a kind of fact with other words than the fact does.
_KINDS = ((re.compile(r"\b(?:pric\w*|costs?|fees?)\b"),
           re.compile(r"\b(?:pric\w*|costs?|fees?|dollars?|usd|eur|euros?)\b|[$€£]")),
          (re.compile(r"\bintegrat\w*"), re.compile(r"\b(?:integrat|connect|sync)\w*")))


def released(instruction: str, keep: Keep) -> Keep:
    """`keep` without what the request asks to remove or replace."""
    text = " ".join(instruction.casefold().replace("’", "'").split())
    if _ALL_NEW.search(text) and not _KEEP.search(text):
        return Keep()
    dropping = False
    for clause in _CLAUSE.split(text):
        if _KEEP.search(clause):
            dropping = False
            continue
        if _DROP.search(clause):
            dropping = True
        elif _CHANGE.search(clause) or _OTHER_VERB.search(clause):
            dropping = False      # else "remove the hashtags and the price": the verb carries on
        if re.search(rf"\b{_TAGS}\b" if dropping else _NEW_THING.format(_TAGS), clause):
            keep = replace(keep, hashtags=())
        if re.search(rf"\b{_FACTS}\b" if dropping else _NEW_THING.format(_FACTS), clause):
            keep = replace(keep, lines=())
        if dropping:
            named, kinds = _specific(re.sub(r"#\w+", " ", clause)), [line for ask, line in _KINDS if ask.search(clause)]
            tags = {t.casefold() for t in re.findall(r"#\w+", clause)}
            keep = Keep(tuple(t for t in keep.hashtags if t.casefold() not in tags),
                        tuple(k for k in keep.lines if not named & _specific(k.text)
                              and not any(rx.search(k.text.casefold()) for rx in kinds)))
    return keep


def describe(keep: Keep) -> str:
    """For the writer: what the post has now and must still have."""
    parts = []
    if keep.hashtags:
        parts.append("the hashtags " + " ".join(keep.hashtags))
    if keep.lines:
        parts.append("every product fact it states, as claims that cite the same facts (reword them for the "
                     "tone): " + " | ".join(k.text for k in keep.lines))
    return " and ".join(parts)
