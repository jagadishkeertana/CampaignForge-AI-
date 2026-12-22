"""Budget and ROI allocator: deterministic arithmetic, no LLM and no eval()."""

import csv
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from campaignforge.tools.registry import Tool, ToolArgs, ToolError
from campaignforge.tools.results import ChannelResult, load_results

PlatformName = Literal["linkedin", "instagram", "youtube"]
PLATFORMS: tuple[PlatformName, ...] = ("linkedin", "instagram", "youtube")

METADATA = (
    "https://www.metadata.io/benchmark/"
    "head-to-head-comparison-of-the-performance-of-the-major-paid-social-channels"
)
YOUTUBE_CPM = "https://improvado.io/benchmarks/youtube-ads/cpm"
YOUTUBE_CPC = "https://www.storegrowers.com/youtube-ads-benchmarks/"


@dataclass(frozen=True)
class Benchmark:
    cpc_usd: float  # cost per click
    cpm_usd: float  # cost per 1,000 impressions
    cpl_usd: float | None  # cost per lead; None = no published figure used
    post_days: tuple[int, ...]  # posting days in each 7-day block (our assumption)
    source: str


# Snapshot looked up on 2026-12-11. Prices change: re-check before relying on them.
DEFAULT_BENCHMARKS: dict[str, Benchmark] = {
    # Metadata: 2025 spend by B2B advertisers
    "linkedin": Benchmark(9.39, 63.19, 202.0, (1, 3, 5), METADATA),
    "instagram": Benchmark(2.82, 18.25, 138.0, (1, 2, 4, 6), METADATA),
    # Mixed industries, NOT B2B-specific. CPC data is from 2023-2024.
    "youtube": Benchmark(3.56, 10.0, None, (1,), f"{YOUTUBE_CPM} ; {YOUTUBE_CPC}"),
}

# Assumptions, used only where there is no user figure and no published one.
ASSUMED_CONVERSION_PCT = 2.0  # click to lead
ASSUMED_VALUE_PER_LEAD_USD = 250.0
TEST_SHARE_PCT = 10.0  # for a channel with no cost per lead to go on
MIN_SHARE_PCT = 10.0  # no chosen channel drops below this, so it keeps learning

# How much to trust your results against the starting figure (also assumptions).
PRIOR_LEADS = 20.0  # the starting figure counts as this many observed leads
MIN_EVIDENCE_LEADS = 10.0  # for a channel with no published figure...
MIN_EVIDENCE_SPEND_IN_CPLS = 5.0  # ...or this many leads' worth of spend


class BudgetArgs(ToolArgs):
    total_budget_usd: float = Field(
        ge=1, le=10_000_000, description="Total budget the user gave or confirmed."
    )
    duration_days: int = Field(ge=1, le=90)
    platforms: list[PlatformName] = Field(default=list(PLATFORMS), min_length=1)
    linkedin_pct: float | None = Field(default=None, ge=0, le=100)
    instagram_pct: float | None = Field(default=None, ge=0, le=100)
    youtube_pct: float | None = Field(default=None, ge=0, le=100)
    conversion_rate_pct: float | None = Field(
        default=None, gt=0, le=100, description="Only if the user stated it."
    )
    value_per_lead_usd: float | None = Field(
        default=None, gt=0, description="Only if the user stated it."
    )
    # Set by code from the request (stated_split / split_for_request), never by the model.
    split_source: Literal["request", "blueprint"] | None = Field(
        default=None, description="Set by code only; omit it."
    )
    lead_platform: PlatformName | None = Field(
        default=None, description="Set by code only; omit it."
    )

    @model_validator(mode="after")
    def check_split(self) -> "BudgetArgs":
        pcts = [getattr(self, f"{p}_pct") for p in PLATFORMS]
        if all(v is None for v in pcts):
            return self
        if any(v is None for v in pcts):
            raise ValueError("give all three percentages or none")
        if abs(sum(pcts) - 100) > 0.01:
            raise ValueError(f"channel percentages must total 100, got {sum(pcts):g}")
        if "platforms" in self.model_fields_set:
            for platform, pct in zip(PLATFORMS, pcts):
                if pct > 0 and platform not in self.platforms:
                    raise ValueError(f"{platform} has budget but is not in platforms")
        if self.lead_platform is not None:
            raise ValueError("lead_platform cannot be combined with percentages")
        return self

    @model_validator(mode="after")
    def check_source(self) -> "BudgetArgs":
        if self.split_source is not None and self.linkedin_pct is None:
            raise ValueError("split_source needs the percentages it describes")
        if self.lead_platform is not None and self.lead_platform not in self.platforms:
            raise ValueError(f"lead_platform {self.lead_platform} is not in platforms")
        return self


@dataclass(frozen=True)
class CostPerLead:
    split_usd: float | None  # used to divide the budget; None = test share only
    estimate_usd: float  # used to estimate leads
    basis: str  # plain-English explanation


def cost_per_lead(bench: Benchmark, result: ChannelResult | None) -> CostPerLead:
    """Start from the published (or assumed) figure and move towards your results.

    blended = (PRIOR_LEADS * start + your spend) / (PRIOR_LEADS + your leads)
    """
    published = bench.cpl_usd
    start = published or bench.cpc_usd / (ASSUMED_CONVERSION_PCT / 100)
    if published is None:
        label = f"ASSUMED {ASSUMED_CONVERSION_PCT:g}% click-to-lead conversion"
    else:
        label = f"published cost per lead ${published:g}"

    if result is None or result.spend_usd == 0:
        return CostPerLead(published, start, label)

    enough = (
        result.leads >= MIN_EVIDENCE_LEADS
        or result.spend_usd >= MIN_EVIDENCE_SPEND_IN_CPLS * start
    )
    if published is None and not enough:
        return CostPerLead(None, start, f"{label}; your results are too few to use yet")

    blended = (PRIOR_LEADS * start + result.spend_usd) / (PRIOR_LEADS + result.leads)
    basis = (
        f"learned cost per lead ${blended:.2f}: your {result.leads:g} leads from "
        f"${result.spend_usd:g}, blended with {label}"
    )
    return CostPerLead(blended, blended, basis)


def proportional_with_floor(weights: dict[str, float], pool: float) -> dict[str, float]:
    """Share `pool` percent by weight, keeping each at MIN_SHARE_PCT or more."""
    floored: set[str] = set()
    while True:
        free = {p: w for p, w in weights.items() if p not in floored}
        left = pool - MIN_SHARE_PCT * len(floored)
        shares = {p: left * w / sum(free.values()) for p, w in free.items()}
        low = {p for p, share in shares.items() if share < MIN_SHARE_PCT}
        if not low:
            return {**shares, **dict.fromkeys(floored, MIN_SHARE_PCT)}
        floored |= low


# ---------- the split the request states (Phase C fix 8) ---------------------------------------
# v3 tb-realloc-linkedin ("move most of the budget to LinkedIn") spent LinkedIn 36.5% and
# mp-youtube-heavy ("put most of the budget into YouTube") spent YouTube 10%: the schedule was
# split by cost per lead whatever the request said. Deterministic, no LLM.
ASSUMED_LEAD_PCT = 60.0      # the named platform's share when the request gives no figure
SPLIT_MATCH_PCT = 0.5        # a stated split is followed when every share is within this
_PLAT = r"(linkedin|instagram|youtube)"
_PCT = r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent\b|per\s+cent\b)"
_PCT_THEN_PLATFORM = re.compile(
    _PCT + r"\s*(?:of\s+(?:the\s+|our\s+)?(?:budget|spend)\s*)?(?:(?:goes\s+)?(?:to|on|for|in|into)\s+)?"
    + _PLAT + r"\b", re.IGNORECASE)
_PLATFORM_THEN_PCT = re.compile(r"\b" + _PLAT + r"\s*(?::|=|-|\u2013|at|gets|getting|with)?\s*" + _PCT,
                                re.IGNORECASE)
# Phase C fix 8b: the live request "Put most of the $5,000 budget into LinkedIn" was missed: the
# old pattern allowed only "the|our" between "most of" and "budget". The words between a
# preference word and its platform may now be anything inside one clause (a clause ends at . ; :
# ! ? or a comma that is not inside a number such as "$5,000"), up to SPLIT_GAP_CHARS.
SPLIT_GAP_CHARS = 60
_GAP = r"(?:[^.,;:!?\n]|[.,](?=\d)){0,%d}?"
# A budget word or an amount: what makes "most ... LinkedIn" about money, not about buyers.
_BUDGET = re.compile(r"\b(?:budget|spend|spending|money|funds?|dollars?|usd|investment|ad\s+spend)\b|"
                     r"\$\s?\d|\b\d[\d,.]*\s?(?:k|K)\b", re.IGNORECASE)
_PLACE_VERB = re.compile(r"\b(?:put|puts|putting|move|shift|allocate|invest|spend|give|direct|send|push|"
                         r"assign|devote|dedicate)\b[^.,;:!?\n]{0,25}$", re.IGNORECASE)
_STRONG = r"(?:most|(?:the\s+)?majority|(?:the\s+)?bulk|lion'?s\s+share|largest|biggest|more)"
_DIRECTIONS = (
    # A. preference word ... to/into/on <platform>: "most of the $5,000 budget into LinkedIn",
    #    "most of our $5k spend on LinkedIn", "put the majority into LinkedIn". Needs a budget
    #    word or amount in between, or a placing verb just before ("put", "move", "allocate").
    ("budget", re.compile(r"\b(?P<pref>" + _STRONG + r")\b(?P<gap>" + _GAP % SPLIT_GAP_CHARS
                          + r")\b(?:to|into|on|onto|for|in|towards?|at)\s+(?:the\s+)?" + _PLAT + r"\b",
                          re.IGNORECASE)),
    # B. a verb of preference right before the platform: "prioritise LinkedIn", "focus on YouTube",
    #    "mainly Instagram". ("Focus on workflow automation" names no platform: no match.)
    ("plain", re.compile(r"\b(?:prioriti[sz](?:e|es|ed|ing)|focus(?:ed|ing|es)?\s+on|concentrat\w*\s+on|mainly|"
                         r"primarily|largely)\s+(?:on\s+)?(?:the\s+)?" + _PLAT + r"\b", re.IGNORECASE)),
    # C. <platform> ... gets most of the budget: "LinkedIn should get most of the budget",
    #    "LinkedIn is the priority". The amount word must follow within the clause (not "gets the
    #    most engagement").
    ("after", re.compile(r"\b" + _PLAT + r"\b(?P<gap>" + _GAP % 30 + r")\b(?:get|gets|getting|receive|receives|"
                         r"take|takes|has|have|is|be)\b(?P<gap2>" + _GAP % 20 + r")\b(?P<pref>" + _STRONG
                         + r"|priority|top\s+priority)\b(?P<tail>" + _GAP % 40 + r")(?=[.,;:!?\n]|$)",
                         re.IGNORECASE)),
    # D. "YouTube-first", "LinkedIn-heavy" (hyphen: "post on LinkedIn first" is about timing)
    ("plain", re.compile(r"\b" + _PLAT + r"-(?:first|heavy|led|focused|centric)\b", re.IGNORECASE)),
    # E. "move the budget to LinkedIn", "shift spend to Instagram"
    ("plain", re.compile(r"\b(?:move|shift|reallocate)\b[^.,;:!?]{0,30}?\b(?:budget|spend|money)\b"
                         r"[^.,;:!?]{0,20}?\b(?:to|into|onto|towards?)\s+(?:the\s+)?" + _PLAT + r"\b",
                         re.IGNORECASE)),
)


@dataclass(frozen=True)
class StatedSplit:
    kind: Literal["explicit", "direction"]
    platform: str | None = None              # direction: the platform the request names
    pcts: dict[str, float] | None = None     # explicit: platform -> percent, totals 100
    phrase: str = ""                         # the request's own words


def _explicit(request: str, platforms: Sequence[str]) -> StatedSplit | None:
    given: dict[str, float] = {}
    words: list[str] = []
    for rx, pct_group, plat_group in ((_PCT_THEN_PLATFORM, 1, 2), (_PLATFORM_THEN_PCT, 2, 1)):
        for m in rx.finditer(request):
            platform, pct = m.group(plat_group).casefold(), float(m.group(pct_group))
            if given.get(platform, pct) != pct:
                return None                   # two different figures for one platform
            given[platform] = pct
            words.append(m.group(0))
    if not given or any(p not in platforms for p in given):
        return None
    missing = [p for p in platforms if p not in given]
    if len(missing) == 1 and sum(given.values()) < 100 and re.search(r"\b(?:rest|remainder|remaining)\b",
                                                                      request, re.IGNORECASE):
        given[missing[0]] = 100 - sum(given.values())   # "70% LinkedIn and the rest on Instagram"
    if any(p not in given for p in platforms) or abs(sum(given.values()) - 100) > SPLIT_MATCH_PCT:
        return None                           # figures that do not make a whole split
    return StatedSplit("explicit", pcts={p: given[p] for p in PLATFORMS if p in given}, phrase="; ".join(words))


def _leads(text: str) -> dict[str, str]:
    """Platform -> the words naming it as the one that gets most of the budget (regex only)."""
    named: dict[str, str] = {}
    for kind, rx in _DIRECTIONS:
        for m in rx.finditer(text):
            if kind == "budget":
                before = text[max(0, m.start() - 30):m.start()]
                if not (_BUDGET.search(m.group("gap")) or _PLACE_VERB.search(before)):
                    continue        # "the most engaged buyers on LinkedIn": not about money
            if kind == "after" and m.group("pref").casefold() not in ("priority", "top priority") \
                    and not _BUDGET.search(m.group("tail")):
                continue            # "LinkedIn gets the most engagement"
            platform = next(g for g in m.groups() if g and g.casefold() in PLATFORMS).casefold()
            named.setdefault(platform, m.group(0).strip())
    return named


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


_SPLIT_WORDS = re.compile(r"\b(?:most|majority|bulk|lion'?s\s+share|largest|biggest|more|prioriti[sz]\w*|"
                          r"priority|focus\w*|mainly|primarily|largely|first|heavy|rest|remaining|remainder|"
                          r"budget|spend|percent)\b|%", re.IGNORECASE)


def verify_quote(request: str, quote: str, platforms: Sequence[str]) -> tuple[StatedSplit | None, str | None]:
    """The blueprint's split_quote, checked against the request: it must appear there (case and
    spacing aside), name a funded platform and say something about dividing the budget. Returns
    (what it states, None) or (None, why it was not used); (None, None) for an empty quote."""
    quote = " ".join((quote or "").split())
    if not quote:
        return None, None
    if _norm(quote) not in _norm(request):
        return None, f"split_quote {quote[:120]!r} is not in the request"
    named = [p for p in platforms if re.search(r"\b" + p + r"\b", quote, re.IGNORECASE)]
    if not named:
        return None, f"split_quote {quote[:120]!r} names no platform of this campaign"
    explicit = _explicit(quote, platforms)
    if explicit is not None:
        return explicit, None
    if not _SPLIT_WORDS.search(quote):
        return None, f"split_quote {quote[:120]!r} does not say how the budget is divided"
    leads = [p for p in _leads(quote) if p in platforms]
    if len(leads) == 1:
        return StatedSplit("direction", platform=leads[0], phrase=quote), None
    if len(named) == 1:
        return StatedSplit("direction", platform=named[0], phrase=quote), None
    return None, f"split_quote {quote[:120]!r} does not say which platform gets most of the budget"


def detect_split(request: str, platforms: Sequence[str], *, quote: str = "",
                 flagged: bool = False) -> tuple[StatedSplit | None, list[str]]:
    """The split the request states, and notes for the run's warnings. The union of (a) explicit
    percentages in the request, (b) the blueprint's split_quote, verified against the request
    (verify_quote), and (c) the regex fallback (_DIRECTIONS). Two different platforms named as
    the main one -> None. `flagged` (blueprint.split_stated) is never trusted alone: it only
    adds a note when no usable quote backs it."""
    platforms = [str(getattr(p, "value", p)).casefold() for p in platforms]
    notes: list[str] = []
    from_quote, problem = verify_quote(request, quote, platforms)
    if problem:
        notes.append(f"Budget split: the blueprint's {problem}; it was not used.")
    elif flagged and from_quote is None:
        notes.append("Budget split: the blueprint says the request states a split but quotes no words "
                     "for it; it was not used.")
    explicit = _explicit(request, platforms)
    if explicit is not None:
        return explicit, notes
    if from_quote is not None and from_quote.kind == "explicit":
        return from_quote, notes
    leads = {p: phrase for p, phrase in _leads(request).items() if p in platforms}
    if from_quote is not None:
        leads.setdefault(from_quote.platform, from_quote.phrase)
    if len(leads) != 1 or len(platforms) < 2:
        if len(leads) > 1:
            notes.append(f"Budget split: the request names {' and '.join(sorted(leads))} as the main "
                         "platform; no split was taken from it.")
        return None, notes
    [(platform, phrase)] = leads.items()
    return StatedSplit("direction", platform=platform, phrase=phrase), notes


def stated_split(request: str, platforms: Sequence[str], quote: str = "") -> StatedSplit | None:
    """What the request says about the split: "explicit" (percentages tied to platform names that
    make a whole split), "direction" (one campaign platform gets most of the budget), or None
    (nothing, figures that do not total 100, or two platforms named as the main one). `quote`:
    the blueprint's split_quote, used only once verified against the request."""
    return detect_split(request, platforms, quote=quote)[0]


@dataclass(frozen=True)
class SplitChoice:
    pcts: dict[str, float] | None             # passed to allocate_budget; None = allocator decides
    source: Literal["request", "blueprint", "assumed"] | None
    lead_platform: str | None = None          # assumed: the platform that gets ASSUMED_LEAD_PCT

    def budget_args(self) -> dict[str, Any]:
        """Extra allocate_budget arguments for this choice."""
        if self.source == "assumed":
            return {"lead_platform": self.lead_platform}
        if self.pcts is None:
            return {}
        return {**{f"{p}_pct": self.pcts.get(p, 0.0) for p in PLATFORMS}, "split_source": self.source}


def split_for_request(stated: StatedSplit | None, blueprint_pcts: Mapping[str, float],
                      platforms: Sequence[str]) -> SplitChoice:
    """explicit -> the request's percentages; direction -> the blueprint's split if the named
    platform has the strictly largest share there, else an ASSUMED split (named platform 60%, the
    rest by cost per lead); None -> the cost-per-lead allocator, unchanged."""
    if stated is None:
        return SplitChoice(None, None)
    if stated.kind == "explicit":
        return SplitChoice(dict(stated.pcts or {}), "request")
    names = [str(getattr(p, "value", p)).casefold() for p in platforms]
    shares = {p: float(blueprint_pcts.get(p, 0.0)) for p in names}
    total = sum(shares.values())
    lead = stated.platform
    if total > 0 and all(shares[lead] > v for p, v in shares.items() if p != lead):
        return SplitChoice({p: shares[p] * 100 / total for p in names}, "blueprint")
    return SplitChoice(None, "assumed", lead)


def assumed_split(args: BudgetArgs, costs: Mapping[str, CostPerLead]) -> tuple[dict[str, float], str]:
    """ASSUMED: lead_platform gets ASSUMED_LEAD_PCT, the others share the rest by cost per lead
    (a channel with no cost per lead gets the usual test share; with none known, equal shares)."""
    lead = args.lead_platform
    others = [p for p in PLATFORMS if p in args.platforms and p != lead]
    split = dict.fromkeys(PLATFORMS, 0.0)
    split[lead] = ASSUMED_LEAD_PCT if others else 100.0
    pool = 100 - split[lead]
    known = [p for p in others if costs[p].split_usd is not None]
    unknown = [p for p in others if p not in known]
    if others and not known:
        for p in others:
            split[p] = pool / len(others)
    elif others:
        for p in unknown:
            split[p] = TEST_SHARE_PCT
        inverse = {p: 1 / costs[p].split_usd for p in known}
        split.update(proportional_with_floor(inverse, pool - TEST_SHARE_PCT * len(unknown)))
    method = (f"ASSUMED split: the request puts most of the budget on {lead} but gives no figures, "
              f"so {lead} gets {split[lead]:g}%")
    if others:
        method += "; the rest is split by cost per lead"
        if unknown and known:
            method += f" ({', '.join(unknown)} gets a {TEST_SHARE_PCT:g}% test share)"
    return split, method


def choose_split(
    args: BudgetArgs, costs: Mapping[str, CostPerLead]
) -> tuple[dict[str, float], str]:
    """Return percentages per platform and how they were decided."""
    if args.linkedin_pct is not None:
        given = {p: getattr(args, f"{p}_pct") for p in PLATFORMS}
        if args.split_source == "blueprint":
            top = max(given, key=given.get)
            return given, (f"the blueprint's split: the request puts most of the budget on {top} "
                           "and the blueprint gives it the largest share")
        return given, "percentages supplied in the request"
    if args.lead_platform is not None:
        return assumed_split(args, costs)

    chosen = [p for p in PLATFORMS if p in args.platforms]
    known = [p for p in chosen if costs[p].split_usd is not None]
    unknown = [p for p in chosen if p not in known]
    split = dict.fromkeys(PLATFORMS, 0.0)

    if not known:
        for p in chosen:
            split[p] = 100 / len(chosen)
        return split, "equal split: no cost per lead to compare these channels"

    for p in unknown:
        split[p] = TEST_SHARE_PCT
    inverse = {p: 1 / costs[p].split_usd for p in known}  # leads per dollar
    split.update(proportional_with_floor(inverse, 100 - TEST_SHARE_PCT * len(unknown)))

    method = "proportional to leads per dollar (see each channel's leads_basis)"
    if unknown:
        method += f"; {', '.join(unknown)} gets a {TEST_SHARE_PCT:g}% test share"
    return split, method


def split_cents(total_cents: int, weights: dict[str, float]) -> dict[str, int]:
    """Split money by weight so the parts add up exactly (largest remainder)."""
    weight_sum = sum(weights.values())
    exact = {k: total_cents * w / weight_sum for k, w in weights.items()}
    parts = {k: int(v) for k, v in exact.items()}
    leftover = total_cents - sum(parts.values())
    funded = [k for k, w in weights.items() if w > 0]
    for k in sorted(funded, key=lambda k: exact[k] - parts[k], reverse=True)[:leftover]:
        parts[k] += 1
    return parts


def platform_cents(total_cents: int, split: dict[str, float], days: int) -> tuple[dict[str, int], bool]:
    """Each platform's total in cents. When the weighted split would leave a funded platform
    under 1 cent a day (a $1 two-week budget), each funded platform first gets 1 cent a day
    and the rest is split by weight, so no scheduled row spends $0. Returns (totals, floored)."""
    totals = split_cents(total_cents, split)
    funded = [p for p, w in split.items() if w > 0]
    floor = len(funded) * days
    if not any(totals[p] < days for p in funded) or total_cents < floor:
        return totals, False
    rest = split_cents(total_cents - floor, split)
    return {p: rest[p] + (days if p in funded else 0) for p in split}, True


def estimate_leads(
    spend: float, bench: Benchmark, cost: CostPerLead, conversion_pct: float | None
) -> float:
    """Your stated conversion rate wins; otherwise use the cost per lead."""
    if conversion_pct is not None:
        return spend / bench.cpc_usd * conversion_pct / 100
    return spend / cost.estimate_usd


def build_schedule(
    args: BudgetArgs,
    split: dict[str, float],
    benchmarks: Mapping[str, Benchmark],
    costs: Mapping[str, CostPerLead],
) -> list[dict[str, Any]]:
    """One row per day per funded platform. Rows add up to the budget to the cent; a row is
    never $0 unless the budget is under 1 cent per platform per day, and then $0 rows are left
    out instead of being scheduled."""
    totals, _ = platform_cents(round(args.total_budget_usd * 100), split, args.duration_days)
    rows: list[dict[str, Any]] = []
    for day in range(1, args.duration_days + 1):
        for platform in PLATFORMS:
            if split[platform] == 0:
                continue
            base, extra = divmod(totals[platform], args.duration_days)
            cents = base + (1 if day <= extra else 0)
            if cents == 0:
                continue
            spend = cents / 100
            bench = benchmarks[platform]
            leads = estimate_leads(
                spend, bench, costs[platform], args.conversion_rate_pct
            )
            rows.append(
                {
                    "day": day,
                    "platform": platform,
                    "spend_usd": spend,
                    "est_impressions": round(spend / bench.cpm_usd * 1000),
                    "est_clicks": round(spend / bench.cpc_usd, 1),
                    "est_leads": round(leads, 2),
                    "post": "yes" if (day - 1) % 7 + 1 in bench.post_days else "no",
                    "benchmark_source": bench.source,
                }
            )
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_roi(args: BudgetArgs, leads: float) -> dict[str, Any]:
    spend = args.total_budget_usd
    value = args.value_per_lead_usd
    if value is None:
        value = ASSUMED_VALUE_PER_LEAD_USD
        basis = (
            f"ASSUMED ${value:g} per lead because you gave none; the real figure "
            "depends on your deal size and close rate"
        )
    else:
        basis = f"your value of ${value:g} per lead"
    return {
        "value_per_lead_basis": basis,
        "est_value_usd": round(leads * value, 2),
        "roi_pct": round((leads * value - spend) / spend * 100, 1),
        "breakeven_value_per_lead_usd": round(spend / leads, 2) if leads else None,
    }


def build_budget_tool(
    output_dir: Path = Path("outputs"),
    benchmarks: Mapping[str, Benchmark] = DEFAULT_BENCHMARKS,
    results_path: Path | None = None,
) -> Tool[BudgetArgs]:
    """The caller (not the model) chooses the files and benchmarks."""
    actuals = results_path or output_dir / "results.csv"

    def handler(args: BudgetArgs) -> dict[str, Any]:
        results = load_results(actuals)  # read on every call, so it stays current
        costs = {p: cost_per_lead(benchmarks[p], results.get(p)) for p in PLATFORMS}
        split, method = choose_split(args, costs)
        if platform_cents(round(args.total_budget_usd * 100), split, args.duration_days)[1]:
            method += "; tiny budget: every platform gets at least $0.01 a day first"
        rows = build_schedule(args, split, benchmarks, costs)
        path = output_dir / "schedule.csv"
        try:
            write_csv(rows, path)
        except OSError as exc:
            raise ToolError(
                "could not write schedule.csv; close it if it is open in Excel"
            ) from exc

        channels: dict[str, dict[str, Any]] = {}
        for row in rows:
            name = row["platform"]
            if name not in channels:
                channels[name] = {
                    "split_pct": round(split[name], 1),
                    "spend_usd": 0,
                    "est_impressions": 0,
                    "est_clicks": 0,
                    "est_leads": 0,
                    "posts": 0,
                    "leads_basis": (
                        costs[name].basis
                        if args.conversion_rate_pct is None
                        else f"your {args.conversion_rate_pct:g}% conversion rate"
                    ),
                    "price_source": benchmarks[name].source,  # prices, not assumptions
                }
            totals = channels[name]
            totals["spend_usd"] = round(totals["spend_usd"] + row["spend_usd"], 2)
            totals["est_impressions"] += row["est_impressions"]
            totals["est_clicks"] = round(totals["est_clicks"] + row["est_clicks"], 1)
            totals["est_leads"] = round(totals["est_leads"] + row["est_leads"], 2)
            totals["posts"] += row["post"] == "yes"

        leads = round(sum(c["est_leads"] for c in channels.values()), 2)
        source = ("assumed" if args.lead_platform is not None
                  else (args.split_source or "request") if args.linkedin_pct is not None
                  else "cost per lead")
        return {
            "split_method": method,
            "split_source": source,     # request / blueprint / assumed / cost per lead
            "split_used": {p: split[p] for p in PLATFORMS if p in args.platforms},
            "channels": channels,
            "total_est_leads": leads,
            "roi": build_roi(args, leads),
            "schedule_csv": path.as_posix(),
            "note": "Estimates from a benchmark snapshot, not live prices or a forecast.",
        }

    return Tool(
        name="allocate_budget",
        description=(
            "Split a campaign budget across LinkedIn, Instagram and YouTube, estimate "
            "leads and ROI, and write a daily schedule CSV. Use only a total budget the "
            "user gave or confirmed. Omit percentages, conversion rate and lead value "
            "unless the user stated them."
        ),
        args_model=BudgetArgs,
        handler=handler,
    )
