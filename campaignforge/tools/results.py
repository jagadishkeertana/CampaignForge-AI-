"""Reads your actual campaign results from a CSV: platform,spend_usd,leads."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from campaignforge.tools.registry import ToolError

COLUMNS = ("platform", "spend_usd", "leads")
KNOWN_PLATFORMS = ("linkedin", "instagram", "youtube")


@dataclass(frozen=True)
class ChannelResult:
    spend_usd: float = 0.0
    leads: float = 0.0


def _number(text: str | None, column: str, line: int) -> float:
    try:
        value = float((text or "").strip())
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise ToolError(
            f"results file line {line}: {column} must be a plain number, 0 or more"
        )
    return value


def load_results(path: Path) -> dict[str, ChannelResult]:
    """Totals per platform. A missing or empty file means 'no results yet'."""
    if not path.exists():
        return {}
    totals: dict[str, ChannelResult] = {}
    try:
        # utf-8-sig also accepts the hidden marker Excel adds to UTF-8 files
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                return {}
            reader.fieldnames = [name.strip().lower() for name in reader.fieldnames]
            if not set(COLUMNS) <= set(reader.fieldnames):
                raise ToolError(f"results file needs columns: {', '.join(COLUMNS)}")
            for row in reader:
                line = reader.line_num
                platform = (row["platform"] or "").strip().lower()
                if platform not in KNOWN_PLATFORMS:
                    raise ToolError(f"results file line {line}: unknown platform")
                spend = _number(row["spend_usd"], "spend_usd", line)
                leads = _number(row["leads"], "leads", line)
                if leads > 0 and spend == 0:
                    raise ToolError(f"results file line {line}: leads without spend")
                old = totals.get(platform, ChannelResult())
                totals[platform] = ChannelResult(
                    old.spend_usd + spend, old.leads + leads
                )
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ToolError(
            f"cannot read results file ({type(exc).__name__}); save it as CSV UTF-8"
        ) from exc
    return totals
