"""The campaign's total budget and length, decided by code (Phase C fix 11). No LLM.

Live run 20261221-210734 ("Launch Zentrova Flow on TikTok and LinkedIn.") got $10,000 over 30
days, invented by the model; other requests without an amount got $5,000. The order is now:
the form (or --budget/--days), else what the request states, else what this session's earlier
turns state, else DEFAULT_BUDGET_USD / DEFAULT_DAYS with a note in the blueprint's assumptions
and in the run's warnings. Decided before the blueprint call, applied to its reply.

The readers below look for a campaign budget or length, not for any number: "10,000 customers",
"49 US dollars per user", "a 14-day trial" and "10 hours a week" are none of them.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_BUDGET_USD = 5000
DEFAULT_DAYS = 14
MAX_DAYS = 90              # CampaignBlueprint.duration_days
MAX_BUDGET_USD = 10_000_000   # the cap on --budget and the form (studio/preflight.py explains it)
BUDGET_DEFAULT_NOTE = f"Budget not given; used the default ${DEFAULT_BUDGET_USD:,}"
DAYS_DEFAULT_NOTE = f"Duration not given; used the default {DEFAULT_DAYS} days"
CODE_NOTES = frozenset({BUDGET_DEFAULT_NOTE, DAYS_DEFAULT_NOTE})   # written by code, never by a model

# ---------- numbers ----------------------------------------------------------------------
_ONES = {w: i for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split(), 1)}
_TENS = {w: i * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_WORD_NUMBER = rf"(?:(?:{'|'.join(_TENS)})(?:[\s-](?:{'|'.join(list(_ONES)[:9])}))?|{'|'.join(sorted(_ONES, key=len, reverse=True))})"
_DIGITS = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_TIMES = {"hundred": 100, "thousand": 1000, "k": 1000, "million": 1_000_000, "mn": 1_000_000, "m": 1_000_000}


def _number(text: str) -> float:
    text = text.casefold()
    if text[0].isdigit():
        return float(text.replace(",", ""))
    if text in ("a", "an"):
        return 1.0
    return float(sum(_TENS.get(w) or _ONES[w] for w in re.split(r"[\s-]", text)))


# ---------- money ------------------------------------------------------------------------
_AMOUNT = re.compile(
    rf"(?P<pre>(?:\bUSD?\s?)?(?<![A-Z])\$\s?|\bUSD\s?|\bUS\$\s?)?"
    rf"(?:(?P<num>{_DIGITS})(?:\s?(?P<mult>k|mn|m|thousand|million|hundred)\b)?"
    rf"|\b(?P<word>{_WORD_NUMBER}|a)\s(?P<wmult>hundred|thousand|million)\b)"
    rf"(?P<post>[\s-]*(?:(?:US|U\.S\.)\s+)?(?:dollars?|USD|bucks)\b)?", re.IGNORECASE)
_BUDGET_AFTER = re.compile(r"^[\s-]*(?:(?:total|overall|ad|ads|media|marketing|campaign|test)\s+){0,2}"
                           r"(?:budget|spend)\b", re.IGNORECASE)
_LEAD_IN = (r"(?:\s|[:=(\u2013-]|\b(?:is|of|at|to|around|about|approximately|roughly|up|under|max|maximum|"
            r"capped|total|the|a|our)\b)*$")
_BUDGET_BEFORE = re.compile(r"\bbudget\b" + _LEAD_IN, re.IGNORECASE)
# The verb gives an amount, but maybe one of several: "Spend $3,000 on LinkedIn and $2,000 on YouTube".
_SPEND_BEFORE = re.compile(r"\b(?:spend|spending|invest|investing)\b" + _LEAD_IN, re.IGNORECASE)
_BUDGET_WORD = re.compile(r"\b(?:budget|spend|spending)\b", re.IGNORECASE)
_NOT_MONEY = re.compile(r"^\s*-?\s*(?:%|percent\b|per\s+cent\b|x\b|(?:second|minute|hour|day|week|month|year|platform|"
                        r"post|people|person|customer|client|user|seat|lead|employee|team|follower|view|click|"
                        r"channel|video|slide|word|compan)[a-z]*\b)", re.IGNORECASE)
_RATE = re.compile(r"^\s*(?:(?:/|per\b|a\b|each\b|every\b)\s*(?:day|week|month)\b|(?:daily|weekly|monthly)\b)", re.IGNORECASE)
# A price, saving or company figure, not the campaign's money.
_PRICE_AFTER = re.compile(r"^\s*(?:/|per\b|(?:a|each)\s+(?:user|seat|head|month|year|day|week)\b|off\b|discount|plans?\b|"
                          r"tiers?\b|fees?\b|prices?\b|subscriptions?\b|savings?\b|revenue\b|ARR\b|"
                          r"in\s+(?:savings|revenue|funding|sales|costs?|ARR)\b|worth\b)", re.IGNORECASE)
_PRICE_BEFORE = re.compile(r"\b(?:costs?|costing|priced?|pricing|saves?|saving|worth|revenue|raised|discount)\b"
                           r"(?:\s|\b(?:at|of|is|up|to|them|teams|you|companies|customers|over|just|about)\b)*$",
                           re.IGNORECASE)
_BARE_K_AFTER = re.compile(r"^\s*(?:$|[.,;:!?)]|(?:on|for|across|over|into|to|in|total)\b)", re.IGNORECASE)
_BARE_K_BEFORE = re.compile(r"\b(?:reach|reaching|hit|get|gain|to|over|than)\s*$", re.IGNORECASE)
_FOREIGN = re.compile(r"[€£₹¥]\s?\d|\b(?:EUR|GBP|INR|CAD|AUD|Rs\.?)\s?\d|\b(?!US\$)[A-Z]{1,2}\$\s?\d|"
                      r"\d\s?(?:k\s?)?(?:EUR|GBP|INR|CAD|AUD|euros?|pounds?|rupees?|lakhs?|crores?)\b", re.IGNORECASE)
_VAGUE = re.compile(r"\b(?:few|several|couple(?:\s+of)?|some)\s+(?:hundred|thousand|k|grand)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Stated:
    """What a text says: `values` in order (repeats removed), or `unclear` = why no single
    figure can be read (another currency, a daily rate, "a few thousand")."""
    values: tuple[float, ...] = ()
    unclear: str | None = None

    @property
    def any(self) -> bool:
        return bool(self.values) or self.unclear is not None


def stated_budget(text: str) -> Stated:
    """US dollar amounts given as the campaign's budget. A number next to "budget" or "spend"
    wins; else amounts with $, USD or dollars; else a lone "5k"."""
    near, money, bare_k = [], [], []
    rate = False
    for m in _AMOUNT.finditer(text):
        before, after = text[:m.start()], text[m.end():]
        currency = bool(m["pre"] or m["post"])
        if not currency and before and (before[-1].isalnum() or before[-1] in ".,$€£₹¥/#"):
            continue
        value = _number(m["num"] or m["word"]) * _TIMES.get((m["mult"] or m["wmult"] or "").casefold(), 1)
        beside = bool(_BUDGET_AFTER.match(after) or _BUDGET_BEFORE.search(before))
        if value <= 0 or (not currency and _NOT_MONEY.match(after)):
            continue
        if _RATE.match(after) and (currency or beside):
            rate = rate or beside or bool(_BUDGET_WORD.search(text))   # "$100 per day budget"
            continue
        if beside:
            near.append(value)
        elif _PRICE_AFTER.match(after) or _PRICE_BEFORE.search(before):
            continue
        elif currency or _SPEND_BEFORE.search(before):
            money.append(value)
        elif (m["mult"] or "").casefold() == "k" and _BARE_K_AFTER.match(after) and not _BARE_K_BEFORE.search(before):
            bare_k.append(value)
    values = tuple(dict.fromkeys(near or money or bare_k))
    if _FOREIGN.search(text) and not (near and money):
        return Stated(unclear="an amount in another currency; budgets are in US dollars")
    if values:
        return Stated(values)
    if rate:
        return Stated(unclear="a daily, weekly or monthly amount, not a total")
    if _VAGUE.search(text):
        return Stated(unclear="no exact amount")
    return Stated()


# ---------- duration ---------------------------------------------------------------------
_UNITS = {"day": 1, "week": 7, "month": 30}
_SPAN = re.compile(rf"(?<![\w.,$])(?P<n>\d+|{_WORD_NUMBER})\s*-?\s*(?P<unit>day|week|month)s?\b", re.IGNORECASE)
# "a week" is a length only after a word that gives one ("for a week"), not in "10 hours a week".
_A_SPAN = re.compile(r"\b(?:for|over|during|across|within|run|runs|running|lasting|lasts|launch)\s+(?:the\s+next\s+|an?\s+)"
                     r"(?P<unit>day|week|month|fortnight|quarter)\b|\ban?\s+(?P<unit2>day|week|month|fortnight|quarter)"
                     r"(?:[\s-]long\b|\s+(?:campaign|push|launch|program(?:me)?|sprint)\b)|"
                     r"\b(?:(?:this|next|one|full)\s+)(?P<unit3>quarter|fortnight)\b|\b(?P<unit4>fortnight)\b", re.IGNORECASE)
_SPAN_NOT_AFTER = re.compile(r"^[\s-]*(?:free\b|(?:free[\s-]+)?trials?\b|(?:money[\s-]+back\s+)?guarantees?\b|notice\b|"
                             r"refunds?\b|returns?\b|old\b|ago\b|earlier\b|faster\b|delays?\b|waits?\b|backlogs?\b|"
                             r"approvals?\b|of\s+free\b)", re.IGNORECASE)
_SPAN_NOT_BEFORE = re.compile(r"\b(?:last|past|previous|every|each|per|first|sav(?:e|es|ing))\s*$", re.IGNORECASE)


def stated_days(text: str) -> tuple[int, ...]:
    """The campaign lengths a text gives, in days ("2-week" 14, "for a month" 30), in order."""
    found: list[tuple[int, int]] = []
    for m in _SPAN.finditer(text):
        if _SPAN_NOT_AFTER.match(text[m.end():]) or _SPAN_NOT_BEFORE.search(text[:m.start()]):
            continue
        found.append((m.start(), int(_number(m["n"])) * _UNITS[m["unit"].casefold()]))
    for m in _A_SPAN.finditer(text):
        unit = next(u for u in (m["unit"], m["unit2"], m["unit3"], m["unit4"]) if u).casefold()
        found.append((m.start(), {"fortnight": 14, "quarter": 90}.get(unit) or _UNITS[unit]))
    return tuple(dict.fromkeys(days for _, days in sorted(found) if days > 0))


# ---------- the decision -----------------------------------------------------------------
@dataclass(frozen=True)
class Terms:
    """Decided before the blueprint call. budget/days None: the model's figure is kept only if
    it is one of `amounts` / `spans` (several were stated) or the request is unclear."""
    budget: float | None = None
    days: int | None = None
    amounts: tuple[float, ...] = ()
    spans: tuple[int, ...] = ()
    notes: tuple[str, ...] = ()          # blueprint.assumptions (defaults only)
    warnings: tuple[str, ...] = ()
    entered: tuple[bool, bool] = (False, False)   # budget, days came from the form or the flags


def usd(value: float) -> str:
    return f"${value:,.0f}" if value == int(value) else f"${value:,.2f}"


def days_notice(flag_days: int, stated: int) -> str:
    return (f"--days {flag_days} was used; your request says {stated} day"
            f"{'s' if stated != 1 else ''}. The option wins.")


def budget_notice(form: float, stated: Sequence[float]) -> str:
    return (f"The budget you entered ({usd(form)}) was used; your request says "
            f"{' and '.join(usd(v) for v in stated)}. The entered budget wins.")


def _fits(value: float, stated: Sequence[float]) -> bool:
    """One of the amounts, or their total ("$3,000 on LinkedIn and $2,000 on YouTube")."""
    return any(abs(value - v) < 0.005 for v in (*stated, sum(stated)))


def decide_terms(request: str, *, budget_usd: float | None = None, duration_days: int | None = None,
                 context: Sequence[str] = ()) -> Terms:
    """The budget and length for this run (see the module docstring). ValueError when the
    request states a budget over the cap."""
    notes: list[str] = []
    warnings: list[str] = []
    said = stated_budget(request)
    budget, amounts = budget_usd, ()
    if budget_usd is not None:
        if said.values and not _fits(budget_usd, said.values):
            warnings.append(budget_notice(budget_usd, said.values))
    else:
        if not said.any:    # a follow-up in a session may rely on an earlier turn's budget (latest wins)
            said = next((s for line in reversed(list(context)) if (s := stated_budget(line)).any), said)
        if said.unclear:
            warnings.append(f"Budget: the request gives {said.unclear}. The planner's reading was used; "
                            "check it, or enter the total in US dollars.")
        elif not said.values:
            budget = float(DEFAULT_BUDGET_USD)
            notes.append(BUDGET_DEFAULT_NOTE)
            warnings.append(BUDGET_DEFAULT_NOTE)
        elif max(said.values) > MAX_BUDGET_USD:
            raise ValueError(f"the request's budget must be at most {MAX_BUDGET_USD:,} US dollars "
                             f"(it says {usd(max(said.values))})")
        elif len(said.values) == 1:
            budget = float(said.values[0])
        else:
            amounts = said.values

    spans_said = stated_days(request)
    days, spans = duration_days, ()
    if duration_days is not None:
        if spans_said and duration_days not in spans_said:
            warnings.append(days_notice(duration_days, spans_said[0]))
    else:
        spans_said = spans_said or next((s for line in reversed(list(context)) if (s := stated_days(line))), ())
        if not spans_said:
            days = DEFAULT_DAYS
            notes.append(DAYS_DEFAULT_NOTE)
            warnings.append(DAYS_DEFAULT_NOTE)
        elif len(spans_said) == 1:
            days = min(spans_said[0], MAX_DAYS)
            if spans_said[0] > MAX_DAYS:
                warnings.append(f"Your request says {spans_said[0]} days; the longest campaign is {MAX_DAYS} days, "
                                f"so {MAX_DAYS} days were used.")
        else:
            spans = tuple(min(s, MAX_DAYS) for s in spans_said)
    return Terms(budget, days, amounts, spans, tuple(notes), tuple(warnings),
                 (budget_usd is not None, duration_days is not None))


_BUDGET_NOTE = re.compile(r"\bbudget\b|\$|\bUSD\b|\bdollars?\b", re.IGNORECASE)
_DAYS_NOTE = re.compile(r"\bduration\b|\b(?:days?|weeks?|months?)\b", re.IGNORECASE)


def settle(blueprint, terms: Terms):
    """(blueprint with the decided budget and length, run warnings). Changed figures are re-validated.
    A model figure that differs from what the request states is replaced, with a warning. The
    model's own notes on a figure code decided are dropped: they may name the wrong one."""
    warnings = list(terms.warnings)
    budget, days = terms.budget, terms.days
    got_budget, got_days = blueprint.total_budget_usd, blueprint.duration_days
    if budget is None and terms.amounts and not _fits(got_budget, terms.amounts):
        budget = max(terms.amounts)
    if days is None and terms.spans and got_days not in terms.spans:
        days = terms.spans[0]
    defaulted = set(terms.notes)
    if (budget is not None and not terms.entered[0] and BUDGET_DEFAULT_NOTE not in defaulted
            and abs(got_budget - budget) >= 0.005):
        warnings.append(f"The blueprint's budget {usd(got_budget)} was replaced by {usd(budget)}, "
                        "the amount your request states.")
    if days is not None and not terms.entered[1] and DAYS_DEFAULT_NOTE not in defaulted and got_days != days:
        warnings.append(f"The blueprint's duration {got_days} days was replaced by {days} days, "
                        "the length your request states.")
    kept = [a for a in blueprint.assumptions if a not in CODE_NOTES
            and not (budget is not None and _BUDGET_NOTE.search(a))
            and not (days is not None and _DAYS_NOTE.search(a))]
    blueprint = blueprint.model_copy(update={"assumptions": [*terms.notes, *kept][:6]})
    update = {}
    if budget is not None:
        update["total_budget_usd"] = float(budget)
    if days is not None:
        update["duration_days"] = int(days)
    if update:
        blueprint = type(blueprint).model_validate({**blueprint.model_dump(), **update})
    return blueprint, warnings
