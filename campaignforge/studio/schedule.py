"""schedule.csv's queue_status column: what the publish queue really holds for each row.

The allocator writes schedule.csv before anything is queued. "post" is its posting cadence (a
plan); at most --max-posts posts per platform are then queued, and the critic can hold them. This
column is added when the kit is written, after a run and after a revision. No LLM, no langgraph.
"""
from __future__ import annotations

import csv
import io
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from campaignforge.tools.publisher import NEEDS_REVIEW

QUEUED, HELD, PLANNED, EMPTY = "queued", "held", "planned", "empty"
COLUMN = "queue_status"


def days_of_posts(posts: Sequence[Mapping[str, Any]], posting_days: Mapping[str, Sequence[int]],
                  known: Mapping[int, int]) -> dict[int, int]:
    """Post id -> campaign day. `known` is what the run recorded; for a run saved before it was
    recorded, a platform's earliest post is its first posting day and the dates give the rest."""
    out = {p["post_id"]: known[p["post_id"]] for p in posts if p["post_id"] in known}
    for platform, days in posting_days.items():
        mine = [p for p in posts if p["platform"] == platform]
        if not days or all(p["post_id"] in out for p in mine):
            continue
        times = {p["post_id"]: datetime.fromisoformat(p["when"]) for p in mine}
        first = min(times.values())
        for post_id, when in times.items():
            out.setdefault(post_id, days[0] + round((when - first).total_seconds() / 86400))
    return out


def write_queue_status(path: Path, posts: Sequence[Mapping[str, Any]], post_days: Mapping[int, int]) -> dict[str, Counter]:
    """Add or refresh the column; every other column is kept as it is. Returns platform ->
    count per status, for the deck."""
    status = {(p["platform"], post_days[p["post_id"]]): HELD if p["status"] == NEEDS_REVIEW else QUEUED
              for p in posts if p["post_id"] in post_days}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, rows = list(reader.fieldnames or []), list(reader)
    if COLUMN not in fields:
        fields.insert(fields.index("post") + 1, COLUMN)
    counts: dict[str, Counter] = {}
    for row in rows:
        row[COLUMN] = status.get((row["platform"], int(row["day"])), PLANNED if row["post"] == "yes" else EMPTY)
        counts.setdefault(row["platform"], Counter())[row[COLUMN]] += 1
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    temp = Path(path).with_suffix(".csv.tmp")
    temp.write_text(text.getvalue(), encoding="utf-8", newline="")
    os.replace(temp, path)
    return counts


def render_schedule_section(counts: Mapping[str, Counter], max_posts: int) -> str:
    lines = ["## Posting schedule",
             f"schedule.csv lists every day. Its `post` column is the planned posting cadence; at most {max_posts} "
             f"posts per platform are put in the queue. Its `{COLUMN}` column says what the queue holds:",
             f"- `{QUEUED}`: a post is in the queue (it still needs your approval)",
             f"- `{HELD}`: the post needs review and cannot be approved yet",
             f"- `{PLANNED}`: a post day with nothing in the queue; write or schedule that post yourself",
             f"- `{EMPTY}`: no post that day (the budget still runs)", "",
             "| Platform | Post days | Queued | Held | Planned |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {p} | {c[QUEUED] + c[HELD] + c[PLANNED]} | {c[QUEUED]} | {c[HELD]} | {c[PLANNED]} |"
              for p, c in counts.items()]
    return "\n".join(lines) + "\n"
