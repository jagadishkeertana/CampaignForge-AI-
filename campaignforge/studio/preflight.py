"""Checks on the request and the output folder that run before any LLM call.

Deterministic and cheap: a request that can only fail, or an output folder that would make
the publish queue refuse every post as a duplicate, is stopped before tokens are spent.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from campaignforge.campaign_terms import (MAX_BUDGET_USD, MAX_DAYS, days_notice,  # noqa: F401 (re-exported)
                                          stated_budget, stated_days)

SUPPORTED_NAMES = "LinkedIn, Instagram, YouTube"
_SUPPORTED = re.compile(r"\b(?:linked\s?in|instagram|insta|you\s?tube)\b", re.IGNORECASE)
# Social platforms the kit cannot make assets for. "Threads" and "X" are left out on purpose:
# "email threads" or a lone "X" would be false alarms.
_UNSUPPORTED = {
    "TikTok": r"tik\s?tok", "Facebook": r"facebook", "Twitter": r"twitter", "Pinterest": r"pinterest",
    "Snapchat": r"snap\s?chat", "Reddit": r"reddit", "WhatsApp": r"whats\s?app", "Telegram": r"telegram",
}
MIN_DAYS = 1  # CampaignBlueprint.duration_days; MAX_DAYS is in campaign_terms
# Request length (v3 fix 7). Over the maximum is an error, never a silent truncation: a cut
# request could lose the platform list or a brand constraint. Fewer than MIN_REQUEST_WORDS
# words ("campaign") names no product or goal; the model would invent the whole brief.
MAX_REQUEST_CHARS = 2000
MIN_REQUEST_WORDS = 3
_WORD = re.compile(r"[^\W\d_]+")
# Scripts the claim checks cannot read (CopyChecker refuses non-Latin letters as look-alikes).
_SCRIPTS = {"DEVANAGARI": "Hindi", "BENGALI": "Bengali", "TAMIL": "Tamil", "TELUGU": "Telugu",
            "ARABIC": "Arabic", "CYRILLIC": "Russian", "CJK": "Chinese", "HIRAGANA": "Japanese",
            "KATAKANA": "Japanese", "HANGUL": "Korean", "GREEK": "Greek", "THAI": "Thai"}
# Budget cap: US$10 million for one campaign. A self-serve 1-90 day kit above that is almost
# certainly a typo (extra zeros) or a test of the limits, and the allocator's integer-cent maths
# is exact far beyond it. One constant (campaign_terms.MAX_BUDGET_USD) for the CLI, preflight and
# RunConfig.


class PreflightError(ValueError):
    """The request or the options cannot produce a campaign; nothing was generated."""


@dataclass
class RequestCheck:
    unsupported_platforms: list[str] = field(default_factory=list)
    names_supported_platform: bool = False
    budget_in_request: bool = False
    duration_in_request: bool = False
    language: str | None = None          # None: English / Latin script
    request_days: int | None = None      # the duration the request text states, if any

    @property
    def warnings(self) -> list[str]:
        return [f"unsupported platform ignored: {name} (supported: {SUPPORTED_NAMES})"
                for name in self.unsupported_platforms]


def check_request_text(request: str) -> None:
    """Blank, near-empty or over-long requests stop here (exit 2), before any LLM call."""
    text = request.strip()
    if not text:
        raise PreflightError("The request is empty; describe the product, audience and goal. Nothing was generated.")
    if len(text) > MAX_REQUEST_CHARS:
        raise PreflightError(f"The request is {len(text):,} characters; the limit is {MAX_REQUEST_CHARS:,}. "
                             f"Shorten it (it was not truncated). Nothing was generated.")
    words = _WORD.findall(text)
    if len(words) < MIN_REQUEST_WORDS:
        raise PreflightError(f"The request is too short ({len(words)} word{'s' if len(words) != 1 else ''}); "
                             f"describe the product, audience and goal in at least {MIN_REQUEST_WORDS} words. "
                             f"Nothing was generated.")


def request_language(request: str) -> str | None:
    """The language of a request mostly in a non-Latin script, from its letters (no LLM)."""
    counts: dict[str, int] = {}
    letters = 0
    for c in request:
        if not c.isalpha():
            continue
        letters += 1
        name = unicodedata.name(c, "")
        script = next((s for s in _SCRIPTS if name.startswith(s)), None)
        if script:
            counts[_SCRIPTS[script]] = counts.get(_SCRIPTS[script], 0) + 1
    if not counts:
        return None
    language, n = max(counts.items(), key=lambda kv: kv[1])
    return language if n * 2 >= letters else None


def request_days(request: str) -> int | None:
    """The first campaign length the request states ("2-week" 14, "one-day" 1, "this quarter" 90)."""
    return next(iter(stated_days(request)), None)


def language_notice(language: str) -> str:
    return (f"Your request is in {language}; the copy is written in English, because the brand facts are "
            f"cited verbatim in English and the claim checks (look-alike letters, claim words) read English "
            f"only. Have the approved copy translated.")


def check_request(request: str) -> RequestCheck:
    """Raise PreflightError for a blank, near-empty or over-long request, or one that names
    only platforms the kit cannot serve."""
    check_request_text(request)
    found = [name for name, pattern in _UNSUPPORTED.items()
             if re.search(rf"\b{pattern}\b", request, re.IGNORECASE)]
    check = RequestCheck(unsupported_platforms=found,
                         names_supported_platform=bool(_SUPPORTED.search(request)),
                         budget_in_request=stated_budget(request).any,
                         duration_in_request=bool(stated_days(request)),
                         language=request_language(request), request_days=request_days(request))
    if found and not check.names_supported_platform:
        raise PreflightError(f"{', '.join(found)} {'is' if len(found) == 1 else 'are'} not supported; "
                             f"this studio makes assets for {SUPPORTED_NAMES}. Nothing was generated.")
    return check


def parse_budget(text: str) -> Decimal:
    """--budget as typed: "4000", "1250.50", "$4,000". A Decimal, so "0.1" stays 0.1 and the
    number of decimals can be checked. Range is checked by check_options."""
    cleaned = text.strip().removeprefix("$").replace(",", "").strip()
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        raise PreflightError(f"--budget must be a number of US dollars, e.g. 4000 or 1250.50 (got {text!r}).") from None
    if not value.is_finite():
        raise PreflightError(f"--budget must be a finite number of US dollars (got {text!r}).")
    # "12.50" and "12.500" are whole cents; "12.505" is not. (Above the cap check_options refuses.)
    if abs(value) <= MAX_BUDGET_USD and value != value.quantize(Decimal("0.01")):
        raise PreflightError(f"--budget has more than 2 decimal places (got {text!r}); use whole cents, e.g. "
                             f"{value.quantize(Decimal('0.01'))}.")
    return value


def check_budget(budget_usd: float | Decimal | None) -> None:
    """Finite, more than 0 and at most MAX_BUDGET_USD (NaN and infinity are refused)."""
    if budget_usd is None:
        return
    if isinstance(budget_usd, Decimal) and budget_usd.is_finite() and budget_usd > MAX_BUDGET_USD:
        # 1e309 is a finite Decimal but an infinite float: report the cap, not "finite"
        raise PreflightError(f"--budget must be at most {MAX_BUDGET_USD:,} US dollars (got {budget_usd}).")
    value = float(budget_usd)
    if not math.isfinite(value):
        raise PreflightError(f"--budget must be a finite number of US dollars (got {budget_usd:g}).")
    if not value > 0:
        raise PreflightError(f"--budget must be more than 0 US dollars (got {budget_usd:g}).")
    if value > MAX_BUDGET_USD:
        raise PreflightError(f"--budget must be at most {MAX_BUDGET_USD:,} US dollars (got {value:,.2f}).")


def check_options(budget_usd: float | Decimal | None, duration_days: int | None) -> None:
    if duration_days is not None and not MIN_DAYS <= duration_days <= MAX_DAYS:
        raise PreflightError(f"--days must be between {MIN_DAYS} and {MAX_DAYS} (got {duration_days}).")
    check_budget(budget_usd)


def missing_index_message(rag_index: Path, docs_dir: Path | None) -> str:
    docs = Path(docs_dir) if docs_dir is not None else Path("data/brand_docs")
    return (f"RAG index {Path(rag_index)} not found; nothing was generated. Build it first: "
            f"python -m campaignforge.rag.cli --index {Path(rag_index)} ingest --docs {docs}")


def check_rag_index(rag_index: Path, docs_dir: Path | None = None) -> None:
    """Before any LLM call: without the index every product claim would be dropped."""
    if not Path(rag_index).is_file():
        raise PreflightError(missing_index_message(rag_index, docs_dir))


def assumption_line(budget_usd: float, duration_days: int, *, budget_assumed: bool,
                    duration_assumed: bool) -> str | None:
    """The line shown first in the CLI and the deck when the model chose budget or duration."""
    budget = f"Budget ${budget_usd:,.0f}"
    days = f"duration {duration_days} days"
    if budget_assumed and duration_assumed:
        return f"{budget} and {days} were assumed (not in your request); pass --budget/--days to set them."
    if budget_assumed:
        return f"{budget} was assumed (not in your request); pass --budget to set it."
    if duration_assumed:
        return f"{days[0].upper() + days[1:]} was assumed (not in your request); pass --days to set it."
    return None


def prepare_output_dir(output_dir: Path, *, overwrite: bool, now: datetime) -> list[str]:
    """Refuse a folder that already holds a run, unless `overwrite`: then the old publish
    queue is renamed (never deleted) so the new run starts with an empty queue."""
    output_dir = Path(output_dir)
    if not (output_dir / "state.json").exists():
        return []
    if not overwrite:
        raise PreflightError(f"{output_dir} already has a run; use a new --output-dir or pass --overwrite")
    notes = []
    stamp = now.strftime("%Y%m%d-%H%M%S")
    for suffix in ("", "-wal", "-shm", "-journal"):  # SQLite side files move with the database
        old = output_dir / f"publish_queue.db{suffix}"
        if old.exists():
            backup = output_dir / f"publish_queue.{stamp}.bak.db{suffix}"
            old.rename(backup)
            if not suffix:
                notes.append(f"--overwrite: the old publish queue was kept as {backup.name}")
    memory = output_dir / "session.json"   # turns about the old campaign (studio revise --output-dir)
    if memory.exists():
        backup = output_dir / f"session.{stamp}.bak.json"
        memory.rename(backup)
        notes.append(f"--overwrite: the old revision memory was kept as {backup.name}")
    return notes


# ---------- requested features (deterministic, no LLM) ----------------------------------
_FEATURE_NOUN = re.compile(r"^(?:integrations?|features?|capabilit(?:y|ies)|connectors?)$", re.IGNORECASE)
_STOP = frozenset("""our your the a an new its their his her my this that these those and or with for of to on
in at by from across via about into is are be all any some more most""".split())
_MONTHS = "january february march april may june july august september october november december"
_DAYS = "monday tuesday wednesday thursday friday saturday sunday"
# Never a feature on their own: campaign and audience words, platforms, dates.
GENERIC_WORDS = frozenset(f"""campaign campaigns launch launches team teams workflow workflows product products
platform platforms feature features tool tools app apps software saas solution solutions company companies
brand brands business businesses customer customers client clients lead leads leader leaders manager
managers director directors executive executives head heads founder founders owner owners user users
finance financial marketing sales operations ops hr engineering it support people staff employees
target promote highlight run show highlighting promoting post posts ad ads video videos
linkedin instagram youtube tiktok facebook twitter pinterest snapchat reddit whatsapp telegram
christmas easter holiday holidays black friday cyber week weekend today tomorrow
{_MONTHS} {_DAYS}""".split())
# Words in other scripts are separate tokens, so "Zentrova Flow के लिए LinkedIn" does not run
# "Flow" and "LinkedIn" together into one capitalised name.
_TOKEN = re.compile(r"[A-Za-z][\w'’-]*|[.,;:!?]|[^\x00-\x7f\s’]+")


# Phase B fix 5: words that describe the CAMPAIGN (goal, size, length, platform emphasis), never
# a product capability. v3: "awareness push" (mp-7day; the critic gave the whole request as the
# "feature"), "YouTube-first" (mp-youtube-heavy, 6 runs) and "LinkedIn-only" (tb-linkedin-finance,
# 7 runs) were reported as requested features missing from the brand documents. The last two also
# come from find_requested_features: a hyphenated platform word looks like a capitalised name.
CAMPAIGN_WORDS = frozenset("""awareness push program programme always on lead gen generation demand
first only heavy led focused centric quick small tiny big test pilot budget day days week weeks
month months quarter year daily weekly monthly engagement reach traffic signups sign ups
consideration retargeting organic paid sponsored""".split())
# "our new B2B product" (the brief's own example prompt) names the kind of product, not a feature: a
# market word together with a category noun, and nothing else. A market word on its own does not
# count ("B2B integration"), and "AI" is not one: "AI product" is a claim the documents must support.
MARKET_WORDS = frozenset("b2b b2c d2c dtc".split())
CATEGORY_NOUNS = frozenset("""product products platform platforms tool tools app apps software solution
solutions saas company companies brand brands business businesses""".split())
_KEY_DURATION = re.compile(r"\b\d+\s*(?:-\s*)?(?:day|week|month|year)s?\b", re.IGNORECASE)


def campaign_words_only(key_term: str) -> bool:
    """True when a key term names only the campaign ("awareness push", "LinkedIn-only", "7-day
    program") or the kind of product ("B2B product"), not a product feature: every word is a
    campaign, platform, audience, date or category word."""
    words = re.findall(r"[^\W_]+", _KEY_DURATION.sub(" ", key_term).casefold())
    if any(w in CATEGORY_NOUNS for w in words):
        words = [w for w in words if w not in MARKET_WORDS]
    return all(w in GENERIC_WORDS or w in CAMPAIGN_WORDS or w in _STOP for w in words)


def _clean(token: str) -> str:
    return re.sub(r"['’]s$", "", token)


def _generic(words: list[str]) -> bool:
    return all(w.casefold().replace("-", " ") in GENERIC_WORDS or w.casefold() in GENERIC_WORDS for w in words)


def find_requested_features(request: str) -> list[tuple[str, str]]:
    """Candidate features named in the request: "<X> integration/feature/capability/connector",
    "new <X>", and capitalised product or tool names. Returns (feature, key_term), key terms
    de-duplicated; whether the brand documents support them is checked separately."""
    tokens = _TOKEN.findall(request)
    found: dict[str, str] = {}

    def add(feature_words: list[str], key_words: list[str]) -> None:
        if not key_words or _generic(key_words) or campaign_words_only(" ".join(key_words)):
            return   # campaign_words_only: "YouTube-first", "LinkedIn-only" (Phase B fix 5)
        key = " ".join(key_words).casefold().replace("-", " ")
        if not any(key == k or key in k.split() for k in found.values()):
            found[" ".join(feature_words)] = key

    for i, token in enumerate(tokens):
        if _FEATURE_NOUN.match(token):  # "<X> integration"
            words, j = [], i - 1
            while j >= 0 and len(words) < 3 and re.match(r"[A-Za-z]", tokens[j]):
                if tokens[j].casefold() in _STOP:
                    break
                words.insert(0, _clean(tokens[j]))
                j -= 1
            add(words + [token], words)
    for i, token in enumerate(tokens):
        if token.casefold() == "new":  # "new <X>" (not already "<X> integration")
            words = []
            for nxt in tokens[i + 1:i + 4]:
                if not re.match(r"[A-Za-z]", nxt) or nxt.casefold() in _STOP or _FEATURE_NOUN.match(nxt):
                    break
                words.append(_clean(nxt))
            add(words, words)
    run: list[str] = []
    for i, token in enumerate(tokens + ["."]):  # capitalised names, not sentence-initial
        initial = i == 0 or tokens[i - 1] in ".!?:"
        if re.match(r"^[A-Z][a-z][\w'’-]*$", token) and not initial:
            run.append(_clean(token))
            continue
        if run:
            add(run, run)
            run = []
    return list(found.items())


def missing_requested_features(request: str, corpus: str) -> list[tuple[str, str]]:
    """Requested features whose key term appears in no brand document."""
    from campaignforge.studio.critic import contains  # the same matcher the critic uses
    return [(f, k) for f, k in find_requested_features(request) if not contains(corpus, k)]
