"""Shared rubric anchors for the studio critic and the Pillar 6 judge (v3 fix 2 and 3).

Why one module: in the v2 benchmark the critic passed ~98% of assets while the judge averaged
~7/10 on the same copy, because the two graded against different anchors (the critic's
cta_strength 2 was "Book a demo"; the judge asked for more). Both prompts now build their
shared criteria (strictness, brand tone, CTA strength) and caps from the text below, so a
2 means the same thing to both. Each keeps its own other criteria and its own system prompt;
the judge still never sees the critic's scores or fixes.

`cta_level` is the deterministic counterpart of the CTA anchor (evals metric cta_specificity):
2 = an action verb and a concrete object, value or next step; 1 = a generic action, or one that is
not complete English ("Book a call for project", rag/cta.py);
0 = no CTA or a non-action ("Click here").

This text never names the critic or the mode: JUDGE_SYSTEM is blind to both.
Plain Python, no langgraph.
"""
from __future__ import annotations

import re

from campaignforge.rag.cta import unfinished_part

STRICTNESS = "Be strict: a 2 must be earned; most competent but ordinary copy deserves 1s."

# Phase B fix 1: every example of a 2 passes the cited-copy checker as an uncited CTA (no number,
# price, trial, product name or claim word) and scores cta_level 2. The v3 anchor's "Book a
# 15-minute workflow demo" was suggested by the critic 87 times and the writer could never use it
# (uncited lines may not hold numbers), so every CTA stayed "Book a demo".
CTA_SPECIFIC_EXAMPLES = ("Book a workflow demo", "See the approval workflow", "Book a demo for your ops team")

CTA_ANCHOR = """cta_strength
  2 = one specific action AND a concrete object or next step the reader recognises from the
      copy (""" + ", ".join(f'"{x}"' for x in CTA_SPECIFIC_EXAMPLES) + """). A specific
      version of the brand's preferred call to action counts ("Book a workflow demo" for "Book a
      demo"). A specific CTA adds no number, duration, price, discount, trial, product name or
      claim word, and offers nothing the documents do not mention (no invented checklist, guide
      or trial).
  1 = a clear but generic action with no specific object or value ("Learn more", "Book a demo",
      "Get started", "Sign up", "Contact us").
  0 = no CTA, "Click here" or another non-action, several competing CTAs, or a CTA that
      contradicts the copy.
  CAP: a generic CTA ("Learn more", "Book a demo") scores cta_strength at most 1."""

BRAND_TONE_ANCHOR = """brand_tone (the brand voice is clear, confident and practical)
  2 = clear, confident, practical, professional; follows every brand rule given; no hype, no
      shouting, no emoji on LinkedIn.
  1 = mostly on-brand but with one lapse: a hype word, an exclamation mark, a cliche, an off-tone
      line or one emoji on LinkedIn.
  0 = breaks a brand rule, shouts (ALL CAPS, "!!!"), is hype-heavy or unprofessional, or has
      several emoji on LinkedIn."""

# For a company workspace (--company): the anchor above states the sample brand's own voice and its
# LinkedIn emoji rule, so another company's copy would be graded by them. Emoji and other fixed
# rules of a company are hard checks, from its own documents and memory.
COMPANY_TONE_ANCHOR = """brand_tone (judge the voice by brand_rules; where they describe none, expect a clear,
professional one)
  2 = follows every brand rule given; professional; no hype, no shouting.
  1 = mostly on-brand but with one lapse: a hype word, an exclamation mark, a cliche or an off-tone
      line.
  0 = breaks a brand rule, shouts (ALL CAPS, "!!!"), is hype-heavy or unprofessional."""

GENERIC_CAP = "CAP: generic, template-like copy that could advertise almost any product scores at most 1 on {criterion}."

# The 10/10 rule: an asset whose reviewer still lists a fix is, by its own account, not perfect.
FIX_SCORE_CAP = 9.0
FIX_CAP_RULE = ("CAP: if you list any fix for an asset, that asset cannot score 2 on every criterion "
                "(a perfect score with a fix is a contradiction); its total is capped at 9 in code.")


def shared_anchors(generic_criterion: str) -> str:
    """The text both prompts include: strictness, brand tone, CTA strength and the generic cap."""
    return "\n".join([STRICTNESS, BRAND_TONE_ANCHOR, CTA_ANCHOR,
                      GENERIC_CAP.format(criterion=generic_criterion)])


def cap_for_fixes(score: float, fixes: list[str] | tuple[str, ...]) -> float:
    """Score 10 is impossible when the asset still has fixes listed: cap at FIX_SCORE_CAP."""
    return min(score, FIX_SCORE_CAP) if any(f and f.strip() for f in fixes) else score


# ---------- deterministic CTA specificity -------------------------------------------------
ACTION_VERBS = frozenset("""
book get start download join see watch try request schedule claim register sign explore discover
learn read contact talk call grab compare map plan build reserve save subscribe apply chat meet
visit shop buy find take run check calculate audit unlock access compare preview tour
""".split())
NON_ACTIONS = re.compile(r"^\s*(?:click|tap|press|go)(?:\s+(?:here|now|this|the\s+link|below))?\b", re.I)
# Objects that name no concrete thing: the action stays generic ("Learn more", "Book a demo").
GENERIC_OBJECTS = frozenset("""
more started up us now today here demo demos it this that info information details touch call
call contact in out solution solutions product products platform tool tools what how why possible
better difference way ways
""".split())
_FILLER = frozenset("a an the your our my this for to with about now today in on of out".split())
_WORD = re.compile(r"[A-Za-z0-9%$-]+(?:'[a-z]+)?")


def cta_level(cta: str | None) -> int:
    """2 specific, 1 generic, 0 none (see the module docstring)."""
    text = " ".join((cta or "").split())
    if not text or NON_ACTIONS.match(text):
        return 0
    words = _WORD.findall(text)
    if not words or words[0].casefold() not in ACTION_VERBS:
        return 0
    rest = [w.casefold() for w in words[1:]]
    if unfinished_part(text) is not None:
        return 1   # "Book a call for project": the object is there, the phrase is broken
    if any(ch.isdigit() for w in rest for ch in w):
        return 2   # "15-minute", "14-day", "3 steps"
    content = [w for w in rest if w not in _FILLER]
    specific = [w for w in content if w not in GENERIC_OBJECTS]
    return 2 if specific else 1


CTA_LABELS = {2: "specific", 1: "generic", 0: "none"}
