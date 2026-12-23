"""The writer is told, before it writes, which words the checker rejects in uncited lines.

In 235 saved runs 417 of 597 lines dropped after the rewrite failed on one claim word ("tracking" 94,
"hours" 74, "automation" 41, "predictable" 26). The prompt named about 12 of them, and
"ordinary_words" even offered 15 that the checker rejects ("take", "track", "simplify").
"""
from __future__ import annotations

import json
import re
from fnmatch import fnmatchcase

import pytest

from campaignforge.rag import cited_copy
from campaignforge.rag.cited_copy import CitedLine, CopyChecker
from campaignforge.rag.facts import Fact
from campaignforge.rag.vocabulary import EXECUTIVE_WORDS, VOCABULARY
from tests.test_studio_revise import brand, world  # noqa: F401

CHECKER = CopyChecker([Fact("F1", "Zentrova Flow has a REST API.", "[Fact Sheet, Page 1]", "c", False)],
                      blocked=frozenset({"zentrova"}), doc_terms=frozenset({"zentrova", "payroll", "team"}))
LIST = CHECKER.uncited_words()


def rejected(text):
    return CHECKER.check(CitedLine(text=text)).reason is not None


def listed(word):
    return any(fnmatchcase(word, pattern) for pattern in LIST["words"] + LIST["document_terms"])


@pytest.mark.parametrize("word", ["tracking", "hours", "automation", "predictable", "predictability", "every", "connect",
                                  "takes", "simplify", "streamline", "reviews", "many", "delivery", "refund",
                                  "effortlessly", "favorite", "favourites", "analyse", "analyze", "half", "payroll"])
def test_the_words_that_failed_live_are_listed(word):
    assert listed(word) and rejected(f"Your week and {word}.")


def test_every_listed_word_is_really_rejected():
    """No false ban: the list never forbids a word the checker accepts."""
    accepted = [w for w in LIST["words"] + LIST["document_terms"] if not rejected(f"Your week and {w.replace('*', '')}.")
                and not rejected(f"Your week and {w.replace('*', 's')}.")]
    assert accepted == []


def test_the_absolute_claim_words_come_from_the_checker():
    first, second = LIST["never_together"]
    assert "complete" in first and any(w.startswith("visib") for w in second)
    for a in first:
        for b in second:
            assert rejected(f"Get {a.replace('*', '')} {b.replace('*', '')} now."), (a, b)


def test_the_list_is_built_from_the_checkers_own_patterns(monkeypatch):
    longer = cited_copy._CLAIM_WORDS.pattern.replace("integrat", r"zorbl\w*|integrat", 1)
    monkeypatch.setattr(cited_copy, "_CLAIM_WORDS", re.compile(longer, re.I))
    assert "zorbl*" in CopyChecker([]).uncited_words()["words"]


def test_the_checker_is_not_loosened():
    assert rejected("See your week with tracking.") and rejected("Take back your week.")
    assert not rejected("Where does your team lose track?".replace("track", "time"))


def test_the_writer_gets_the_list_and_no_contradicting_ordinary_words(world):  # noqa: F811
    world.run()
    payload = world.model.payloads[0]
    rules = payload["never_in_uncited_lines"]
    assert "track*" in rules["words"] and "hours*" not in rules["words"] and "hour" in rules["words"]
    offered = payload["ordinary_words"].split()
    assert len(offered) > 400
    bad = [w for w in offered if any(fnmatchcase(w, p) for p in rules["words"].split(", "))]
    assert bad == []
    assert not {"take", "track", "simplify", "predictable"} & set(offered)


def test_the_prompt_explains_the_list(world):  # noqa: F811
    from campaignforge.rag.pipeline import WRITER_SYSTEM_CITED
    assert "never_in_uncited_lines" in WRITER_SYSTEM_CITED and "any ending" in WRITER_SYSTEM_CITED


def test_the_vocabulary_itself_is_unchanged():
    """Cited lines may still use these words when the fact does; only the offer to the writer shrinks."""
    assert {"take", "track"} <= VOCABULARY | EXECUTIVE_WORDS
    assert len(json.dumps(LIST)) < 6000                        # it is sent with every writer call
