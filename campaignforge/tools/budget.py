"""Budget and ROI allocator: deterministic arithmetic, no LLM and no eval()."""

import csv
from collections.abc import Mapping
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


def choose_split(
    args: BudgetArgs, costs: Mapping[str, CostPerLead]
) -> tuple[dict[str, float], str]:
    """Return percentages per platform and how they were decided."""
    if args.linkedin_pct is not None:
        given = {p: getattr(args, f"{p}_pct") for p in PLATFORMS}
        return given, "percentages supplied in the request"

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
        return {
            "split_method": method,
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
