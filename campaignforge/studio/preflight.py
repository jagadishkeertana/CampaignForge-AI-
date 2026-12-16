"""Checks on the request and the output folder that run before any LLM call.

Deterministic and cheap: a request that can only fail, or an output folder that would make
the publish queue refuse every post as a duplicate, is stopped before tokens are spent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

SUPPORTED_NAMES = "LinkedIn, Instagram, YouTube"
_SUPPORTED = re.compile(r"\b(?:linked\s?in|instagram|insta|you\s?tube)\b", re.IGNORECASE)
# Social platforms the kit cannot make assets for. "Threads" and "X" are left out on purpose:
# "email threads" or a lone "X" would be false alarms.
_UNSUPPORTED = {
    "TikTok": r"tik\s?tok", "Facebook": r"facebook", "Twitter": r"twitter", "Pinterest": r"pinterest",
    "Snapchat": r"snap\s?chat", "Reddit": r"reddit", "WhatsApp": r"whats\s?app", "Telegram": r"telegram",
}
_MONEY = re.compile(r"[$€£]\s?\d|\b\d[\d,.]*\s?(?:k|m|usd|eur|gbp|dollars?|euros?|pounds?)\b|\bbudget of\b",
                    re.IGNORECASE)
_NUMBER_WORDS = r"one|two|three|four|five|six|eight|ten|twelve|a|an"
_DURATION = re.compile(rf"\b(?:\d+|{_NUMBER_WORDS})\s*-?\s*(?:days?|weeks?|months?)\b|\b(?:fortnight|quarter)\b",
                       re.IGNORECASE)
MIN_DAYS, MAX_DAYS = 1, 90  # CampaignBlueprint.duration_days


class PreflightError(ValueError):
    """The request or the options cannot produce a campaign; nothing was generated."""


@dataclass
class RequestCheck:
    unsupported_platforms: list[str] = field(default_factory=list)
    names_supported_platform: bool = False
    budget_in_request: bool = False
    duration_in_request: bool = False

    @property
    def warnings(self) -> list[str]:
        return [f"unsupported platform ignored: {name} (supported: {SUPPORTED_NAMES})"
                for name in self.unsupported_platforms]


def check_request(request: str) -> RequestCheck:
    """Raise PreflightError when the request names only platforms the kit cannot serve."""
    found = [name for name, pattern in _UNSUPPORTED.items()
             if re.search(rf"\b{pattern}\b", request, re.IGNORECASE)]
    check = RequestCheck(unsupported_platforms=found,
                         names_supported_platform=bool(_SUPPORTED.search(request)),
                         budget_in_request=bool(_MONEY.search(request)),
                         duration_in_request=bool(_DURATION.search(request)))
    if found and not check.names_supported_platform:
        raise PreflightError(f"{', '.join(found)} {'is' if len(found) == 1 else 'are'} not supported; "
                             f"this studio makes assets for {SUPPORTED_NAMES}. Nothing was generated.")
    return check


def check_options(budget_usd: float | None, duration_days: int | None) -> None:
    if duration_days is not None and not MIN_DAYS <= duration_days <= MAX_DAYS:
        raise PreflightError(f"--days must be between {MIN_DAYS} and {MAX_DAYS} (got {duration_days}).")
    if budget_usd is not None and not budget_usd > 0:  # also catches NaN
        raise PreflightError(f"--budget must be more than 0 US dollars (got {budget_usd:g}).")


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
    return notes


# ---------- requested features (deterministic, no LLM) ----------------------------------
_FEATURE_NOUN = re.compile(r"^(?:integrations?|features?|capabilit(?:y|ies)|connectors?)$", re.IGNORECASE)
_STOP = frozenset("""our your the a an new its their his her my this that these those and or with for of to on
in at by from across via about into is are be all any some more most""".split())
_MONTHS = "january february march april may june july august september october november december"
_DAYS = "monday tuesday wednesday thursday friday saturday sunday"
# Never a feature on their own: campaign and audience words, platforms, dates.
GENERIC_WORDS = frozenset(f"""campaign campaigns launch launches team teams workflow workflows product products
platform platforms feature features tool tools app apps software solution solutions company companies
brand brands business businesses customer customers client clients lead leads leader leaders manager
managers director directors executive executives head heads founder founders owner owners user users
finance financial marketing sales operations ops hr engineering it support people staff employees
target promote highlight run show highlighting promoting post posts ad ads video videos
linkedin instagram youtube tiktok facebook twitter pinterest snapchat reddit whatsapp telegram
christmas easter holiday holidays black friday cyber week weekend today tomorrow
{_MONTHS} {_DAYS}""".split())
_TOKEN = re.compile(r"[A-Za-z][\w'’-]*|[.,;:!?]")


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
        if not key_words or _generic(key_words):
            return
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
