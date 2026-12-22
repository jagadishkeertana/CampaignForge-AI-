"""Check a finished campaign folder, point by point. Reads files only: no LLM call, no key.

    .venv\\Scripts\\python scripts\\check_run.py                 the newest run in outputs\\api
    .venv\\Scripts\\python scripts\\check_run.py outputs\\p7_live  one folder

Prints PASS, WARN (worth a look) or FAIL per check. Exit codes: 0 no FAIL, 1 a FAIL, 2 no run found.
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaignforge.studio.critic import headline_key, split_problems   # noqa: E402  the critic's own rules
from campaignforge.studio.rubric import cta_level         # noqa: E402
from campaignforge.tools.budget import stated_split       # noqa: E402

SIZES = {"linkedin": (1200, 628), "instagram": (1080, 1080), "youtube": (1280, 720)}
TOPICS = ("Competitors", "Audience pain points", "Platform trends")
CITATION = re.compile(r"\[[^\[\]\n]+, Page \d+\]")
IDENTITY = re.compile(r"((?:[A-Z][\w-]*\s){0,3}[A-Z][\w-]*) is an? ")


def check(folder: Path) -> list[tuple[str, str, str]]:
    s = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    rows: list[tuple[str, str, str]] = []
    add = lambda ok, name, detail="", bad="FAIL": rows.append(("PASS" if ok else bad, name, detail))  # noqa: E731
    briefs = (s.get("blueprint") or {}).get("creative_briefs", [])
    add(s.get("done") and not s.get("errors"), "run finished without errors", "; ".join(s.get("errors", []))[:200])

    facts = json.dumps(s.get("grounding") or {}, ensure_ascii=False) + " ".join(b["primary_text"] for b in briefs)
    match = IDENTITY.search(facts)
    product = match[1] if match else None
    for b in briefs:
        cited = [x for x in b["primary_text"].splitlines() if CITATION.search(x)]
        add(bool(cited), f"{b['platform']}: has a cited product line", f"{len(cited)} line(s)")
        add(bool(product) and product in b["primary_text"], f"{b['platform']}: names the product", product or "name not found")
    heads = [b["headline"] for b in briefs]
    add(all(len(h.split()) >= 3 for h in heads) and len(set(heads)) == len(heads),
        "headlines: 3+ words and all different", " | ".join(heads), "WARN")
    ctas = {b["platform"]: b["cta"] for b in briefs}
    generic = [f"{p}: generic {c!r}" for p, c in ctas.items() if cta_level(c) < 2]   # "Book a demo", "Learn more"
    keys = [headline_key(c) for c in ctas.values()]
    repeated = [f"{p}: {c!r} is used on more than one platform" for p, c in ctas.items()
                if keys.count(headline_key(c)) > 1]
    add(not generic and not repeated, "CTAs: specific and all different",
        "; ".join(generic + repeated) or " | ".join(ctas.values()))

    script = (s.get("deliverables", {}).get("youtube") or {}).get("script", [])
    if script:
        slow = [b for b in script if len(b["voiceover"].split()) > (b["end_s"] - b["start_s"]) * 2.5]
        add(script[0]["start_s"] == 0 and script[-1]["end_s"] == 30, "video script covers 0-30 s")
        add(not slow, "video script: every line fits its time", "; ".join(b["voiceover"][:60] for b in slow), "WARN")

    critiques = s.get("critiques", {})
    add(bool(critiques) and all(c["passed"] for c in critiques.values()), "critic passed every post",
        ", ".join(f"{p} {c['score']:g}" for p, c in critiques.items()), "WARN")

    notes = s.get("research_notes") or ""
    if (s.get("config") or {}).get("do_research"):
        for topic in TOPICS:
            part = notes.split(f"## {topic}", 1)[-1].split("\n## ", 1)[0] if f"## {topic}" in notes else ""
            bullets = [x for x in part.splitlines() if x.startswith("- ")]
            add(bool(bullets) and all("http" in x for x in bullets), f"research: {topic}",
                f"{len(bullets)} sourced bullet(s)", "WARN")
            if topic == "Competitors":
                rows.extend(("    ", "  " + x.split("(http")[0][:110], "") for x in bullets)

    with (folder / "schedule.csv").open(newline="", encoding="utf-8") as handle:
        plan = list(csv.DictReader(handle))
    spend = round(sum(float(r["spend_usd"]) for r in plan), 2)
    budget, days = s["blueprint"]["total_budget_usd"], s["blueprint"]["duration_days"]
    add(abs(spend - budget) < 0.005, "budget: daily spend adds up exactly", f"${spend:,.2f} of ${budget:,.2f}")
    add({int(r["day"]) for r in plan} == set(range(1, days + 1)), f"schedule covers days 1-{days}")
    follows, detail = budget_follows_request(s, plan)
    add(follows, "budget follows the request", detail)

    with zipfile.ZipFile(folder / "kit.zip") as kit:
        names = kit.namelist()
        add({"copy_deck.md", "schedule.csv"} <= set(names), "kit.zip has copy_deck.md and schedule.csv")
        for b in briefs:
            found = [n for n in names if n.startswith(f"banners/{b['platform']}_")]
            size = Image.open(io.BytesIO(kit.read(found[0]))).size if found else None
            add(size == SIZES[b["platform"]], f"{b['platform']}: banner size", f"{size}")
    logos = s.get("banner_logos")   # recorded since Phase C; older runs have none
    for b in briefs:
        if logos is None:
            add(False, f"{b['platform']}: banner has logo watermark", "not recorded (run made before this check)", "WARN")
        else:
            reason = next((w for w in s.get("warnings", []) if w.startswith("Logo ")), "no logo set")
            add(bool(logos.get(b["platform"])), f"{b['platform']}: banner has logo watermark",
                "" if logos.get(b["platform"]) else reason)
    fallback = [w for w in s.get("warnings", []) if "placeholder" in w]
    add(not fallback, "banners use real FLUX images", f"{len(fallback)} placeholder warning(s)", "WARN")
    add(len(s.get("queued_post_ids", [])) > 0, "posts queued for approval", f"{len(s.get('queued_post_ids', []))} post(s)")
    return rows


def budget_follows_request(s: dict, plan: list[dict]) -> tuple[bool, str]:
    """(ok, detail): the split the saved request states (tools/budget.stated_split, with the
    blueprint's split_quote) against the schedule, by the critic's rule (studio/critic.
    split_problems): shares within 0.5 points of the split used, the named platform largest.
    PASS when the request states no split."""
    bp = s.get("blueprint") or {}
    platforms = [b["platform"] for b in bp.get("creative_briefs", [])]
    stated = stated_split((s.get("config") or {}).get("request", ""), platforms, quote=bp.get("split_quote", ""))
    cents: dict[str, int] = {}
    for r in plan:
        cents[r["platform"]] = cents.get(r["platform"], 0) + round(float(r["spend_usd"]) * 100)
    total = sum(cents.values()) or 1
    shares = ", ".join(f"{p} {c * 100 / total:.1f}%" for p, c in sorted(cents.items(), key=lambda kv: -kv[1]))
    if stated is None:
        return True, f"the request states no split; schedule {shares}"
    lead = stated.platform or max(stated.pcts or {}, key=(stated.pcts or {}).get)
    said = f"request: {stated.phrase!r}; {lead} gets {cents.get(lead, 0) * 100 / total:.1f}% ({shares})"
    problems = split_problems(stated, cents, s.get("budget"))
    return not problems, said + ("; " + "; ".join(problems) if problems else "")


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = Path("outputs/api")
    runs = sorted(p.parent for p in root.glob("*/state.json")) if root.is_dir() else []
    folder = Path(argv[0]) if argv else (runs[-1] if runs else None)
    if folder is None or not (folder / "state.json").is_file():
        print(f"No finished run found ({folder or root}).")
        return 2
    print(f"Checking {folder}\n")
    try:
        rows = check(folder)
    except (OSError, KeyError, ValueError, TypeError, zipfile.BadZipFile) as exc:
        print(f"FAIL  the folder is incomplete or unreadable: {type(exc).__name__}: {exc}")
        return 1
    for status, name, detail in rows:
        print(f"{status}  {name}" + (f"  [{detail}]" if detail else ""))
    count = {k: sum(r[0] == k for r in rows) for k in ("PASS", "WARN", "FAIL")}
    print(f"\n{count['PASS']} passed, {count['WARN']} to look at, {count['FAIL']} failed")
    return 1 if count["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
