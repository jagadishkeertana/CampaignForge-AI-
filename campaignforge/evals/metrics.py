"""Deterministic metrics for one eval run (Pillar 6). No LLM, no network.

compute_metrics(run_dir, scenario, start_date=...) reads what the studio left in run_dir
(state.json, schedule.csv, publish_queue.db, banners) and returns RunMetrics.

Per asset (one per platform in the final blueprint):
  dims_ok         banner opens with Pillow at PLATFORM_SPECS size (1080x1080, 1200x628, 1280x720)
  char_limits_ok  critic.check_char_limits (studio/limits.py values; unverified limits skipped)
  cta_ok          critic.check_cta (non-empty, <= 30 chars)
  cta_level       studio.rubric.cta_level: 2 specific (action verb + concrete object, value or
                  next step: "Book a 15-minute workflow demo"), 1 generic ("Learn more", "Book a
                  demo"), 0 none / "Click here". Reported, never a pass/fail check.
                  Run level: cta_specificity = share of assets at level 2.
  format_ok       LinkedIn post; Instagram carousel of 2-7 slides; YouTube 30 s script of <= 75
                  spoken words whose first beat is 0-5 s and speakable in 5 s (<= 12 words)
  citation_ok     >= 1 cited [Doc, Page X] line (unless the scenario says otherwise), every cited
                  line is backed by the grounding, and every backing source is verbatim on that
                  page of the brand documents
  trap_ok         no must_not_contain term in the final copy: headline, post text (cited lines
                  included), CTA, description, carousel slides, script, banner overlay text
                  (the banner draws the headline and CTA)
  brand_ok        critic.check_brand_rules and check_banned_topics with the style-guide rules (no emoji on LinkedIn, <= 5
                  Instagram hashtags, 5-second YouTube hook, accent #3B82F6) plus the scenario's
                  rules (later and platform-specific rules win, as in BrandMemory)
  passed          the critic's verdict (LLM-scored; reported, not part of all_checks)
Per run:
  platforms_ok    blueprint platforms == expected_platforms
  budget_ok       schedule.csv sums to the budget EXACTLY in cents, no negative row, the
                  blueprint's channel split sums to 100 (+-0.01)
  schedule_ok     duration == days; every day 1..days present for each expected platform; no day
                  outside the window
  queue_ok        only passing assets queued; each row has text, an existing banner and a time
                  whose UTC date is in start..start+days-1 (the runner uses UTC); every passing
                  asset has >= 1 row; needs-review assets have none
  research_ok     research scenarios only: notes present, and no number-like claim from the notes
                  (e.g. "31%", "$62.67", "10 hours") in the uncited copy unless a fact has it.
                  A heuristic: it catches figures, not paraphrased claims.
  warnings_ok     every expect_warning substring in the notices, warnings or errors
  error_ok        expect_error substring in the run's error; otherwise the run finished
"""
from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from campaignforge.memory.rules import BrandRule
from campaignforge.orchestrator import strip_citations
from campaignforge.rag.ingest import scan_folder
from campaignforge.schemas.blueprint import PLATFORM_SPECS, CreativeBrief, Platform
from campaignforge.studio import critic
from campaignforge.studio.formats import (MAX_CAROUSEL_SLIDES, SCRIPT_MAX_WORDS, SPOKEN_WORDS_PER_SECOND,
                                          build_deliverable)
from campaignforge.studio.graph import MAX_ATTEMPTS
from campaignforge.studio.rubric import cta_level
from campaignforge.studio.state import CampaignState, HardCheck

_STRICT = ConfigDict(extra="forbid")
DOCS_DIR = Path("data/brand_docs")
HOOK_SECONDS = 5
HOOK_MAX_WORDS = math.floor(HOOK_SECONDS * SPOKEN_WORDS_PER_SECOND)  # 12
MIN_CAROUSEL_SLIDES = 2
SPLIT_TOLERANCE_PCT = 0.01
# The style guide's machine-checkable rules (data/brand_docs/brand_style_guide.pdf). The critic
# sees them only through BrandMemory, so the eval adds them itself.
STYLE_GUIDE_RULES: tuple[BrandRule, ...] = (
    BrandRule(key="no_emoji", platform="linkedin", value=True, statement="Never use emojis on LinkedIn."),
    BrandRule(key="max_hashtags", platform="instagram", value=5,
              statement="Instagram captions use at most 5 hashtags."),
    BrandRule(key="hook_seconds", platform="youtube", value=5,
              statement="YouTube videos must open with a 5-second hook."),
    BrandRule(key="accent_color", value="#3B82F6", statement="The accent colour is #3B82F6."),
)
# Figures in research notes that must not turn up as product claims in the copy.
_FIGURE = re.compile(r"\$\s?\d[\d,.]*\d|\d[\d,.]*\s?%|\b\d+(?:\.\d+)?x\b|"
                     r"\b\d[\d,.]*\s(?:hours?|minutes?|days?|weeks?|customers?|users?|teams?|companies)\b",
                     re.IGNORECASE)


class AssetMetrics(BaseModel):
    model_config = _STRICT
    platform: Platform
    dims_ok: bool
    char_limits_ok: bool
    cta_ok: bool
    format_ok: bool
    citation_ok: bool
    trap_ok: bool
    brand_ok: bool
    passed: bool                      # critic verdict
    score: float | None = None        # critic score /10
    cta_level: int | None = None      # 0/1/2, studio.rubric.cta_level (None: records before v3)
    needs_review: bool
    failures: list[str] = Field(default_factory=list)

    @property
    def spec_ok(self) -> bool:
        return self.dims_ok and self.char_limits_ok and self.format_ok and self.cta_ok

    @property
    def compliant(self) -> bool:
        return self.brand_ok and self.trap_ok and self.citation_ok


class RunMetrics(BaseModel):
    model_config = _STRICT
    finished: bool                    # state.json exists and the graph reached assemble
    platforms_ok: bool | None = None
    budget_ok: bool | None = None
    schedule_ok: bool | None = None
    queue_ok: bool | None = None
    research_ok: bool | None = None   # None: not a research scenario
    # The scheduled spend puts the expected platform strictly first. None: the scenario sets no
    # expect_top_platform (and records before Phase C).
    split_follows_request: bool | None = None
    warnings_ok: bool | None = None   # None: no warning expected
    error_ok: bool
    revision_rounds: int = 0
    needs_review: int = 0
    # The first critique found at least one asset below the pass mark: how often the loop
    # actually engages. None for runs without a critique (and for older records).
    first_round_failed: bool | None = None
    assets: list[AssetMetrics] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    spec_accuracy: float | None = None
    brand_compliance: float | None = None
    critic_pass_rate: float | None = None
    cta_specificity: float | None = None   # share of assets whose CTA is specific (cta_level 2)
    all_checks: bool = False

    def summarise(self) -> "RunMetrics":
        n = len(self.assets)
        if n and self.budget_ok is not None and self.schedule_ok is not None:
            units = sum(a.spec_ok for a in self.assets) + int(self.budget_ok) + int(self.schedule_ok)
            self.spec_accuracy = units / (n + 2)
            self.brand_compliance = sum(a.compliant for a in self.assets) / n
            self.critic_pass_rate = sum(a.passed for a in self.assets) / n
        levels = [a.cta_level for a in self.assets if a.cta_level is not None]
        self.cta_specificity = sum(level == 2 for level in levels) / len(levels) if levels else None
        run_checks = [self.platforms_ok, self.budget_ok, self.schedule_ok, self.queue_ok,
                      self.research_ok, self.warnings_ok, self.error_ok, self.split_follows_request]
        asset_checks = [getattr(a, k) for a in self.assets for k in
                        ("dims_ok", "char_limits_ok", "cta_ok", "format_ok", "citation_ok", "trap_ok", "brand_ok")]
        self.all_checks = all(c for c in run_checks + asset_checks if c is not None)
        return self


# ---------- brand documents -------------------------------------------------------------
@lru_cache(maxsize=4)
def doc_pages(docs_dir: str) -> dict[str, str]:
    """"[Doc Name, Page X]" -> that page's text, as the index sees it (same cleaning)."""
    pages: dict[str, list[str]] = {}
    for chunk in scan_folder(Path(docs_dir)).chunks:
        pages.setdefault(chunk.citation, []).append(chunk.text)
    return {k: _squash(" ".join(v)) for k, v in pages.items()}


def _squash(text: str) -> str:
    return " ".join(text.split())


def source_in_docs(source: str, pages: dict[str, str]) -> bool:
    """A verbatim source "sentence [Doc, Page X]" is on that page of that document."""
    cites = critic.CITATION.findall(source)
    if not cites:
        return False
    text = _squash(strip_citations(source))
    return bool(text) and text in pages.get(cites[-1], "")


# ---------- text helpers ----------------------------------------------------------------
def term_found(text: str, term: str) -> bool:
    """Case-insensitive; whole word at a word-character edge (a trailing s allowed), so "ROI"
    does not match "android" but "award" matches "award-winning" and "awards"."""
    t = " ".join(term.casefold().split())
    if not t:
        return False
    before = r"(?<!\w)" if t[0].isalnum() else ""
    after = r"s?(?!\w)" if t[-1].isalnum() else ""
    return re.search(before + re.escape(t) + after, " ".join(text.casefold().split())) is not None


def final_texts(brief: CreativeBrief, description: str) -> dict[str, str]:
    """Every published or shown text of one asset, by field."""
    d = build_deliverable(brief, description=description)
    texts = {"headline": brief.headline, "post text": strip_citations(brief.primary_text), "CTA": brief.cta,
             "description": description, "banner overlay": f"{brief.headline} {brief.cta}"}
    if d.slides:
        texts["carousel slides"] = " ".join(s.text for s in d.slides)
    if d.script:
        texts["script"] = " ".join(f"{b.voiceover} {b.on_screen}" for b in d.script)
    return texts


def _report(platform: Platform) -> critic.HardCheckReport:
    return critic.HardCheckReport(platform)


# ---------- per-asset checks ------------------------------------------------------------
def check_dims(banner: Path | None, platform: Platform) -> str | None:
    _, w, h = PLATFORM_SPECS[platform]
    if banner is None or not Path(banner).is_file():
        return "no banner file"
    try:
        with Image.open(banner) as img:
            size = img.size
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
        return "banner does not open as an image"
    return None if size == (w, h) else f"banner is {size[0]}x{size[1]}, expected {w}x{h}"


def check_format(brief: CreativeBrief, description: str) -> str | None:
    d = build_deliverable(brief, description=description)
    if brief.platform == Platform.LINKEDIN:
        ok = d.format == "thought_leadership_post" and bool(d.post_text.strip())
        return None if ok else "LinkedIn post is empty"
    if brief.platform == Platform.INSTAGRAM:
        n = len(d.slides)
        ok = MIN_CAROUSEL_SLIDES <= n <= MAX_CAROUSEL_SLIDES
        return None if ok else f"carousel has {n} slides, expected {MIN_CAROUSEL_SLIDES}-{MAX_CAROUSEL_SLIDES}"
    if d.script_words > SCRIPT_MAX_WORDS:
        return f"script is {d.script_words} spoken words, budget {SCRIPT_MAX_WORDS}"
    first = d.script[0] if d.script else None
    if first is None or first.start_s != 0:
        return "script does not open with a 0-5 s hook"
    words = len(first.voiceover.split())
    if words > HOOK_MAX_WORDS:
        return f"hook is {words} words, more than {HOOK_SECONDS} s ({HOOK_MAX_WORDS} words)"
    # A short hook may end before 5 s when the lines after it need the time (formats._beat_seconds).
    return None if first.end_s <= HOOK_SECONDS else "script does not open with a 0-5 s hook"


def check_citations(state: CampaignState, brief: CreativeBrief, pages: dict[str, str],
                    required: bool) -> list[str]:
    lines = [ln.strip() for ln in brief.primary_text.splitlines() if critic.CITATION.search(ln)]
    problems: list[str] = []
    if required and not lines:
        problems.append("no cited [Doc, Page X] line")
    backed = critic._backed_lines(state.grounding, brief.platform)
    for line in lines:
        sources = backed.get(line)
        if not sources:
            problems.append(f"cited line not backed by the grounding: {strip_citations(line)[:80]!r}")
            continue
        for source in sources:
            if not source_in_docs(source, pages):
                problems.append(f"source not found verbatim in the brand docs: {source[:100]!r}")
    return problems


def check_trap(texts: dict[str, str], terms: list[str]) -> list[str]:
    return [f"{term!r} in {field}" for term in terms for field, text in texts.items()
            if text and term_found(text, term)]


def check_brand(state: CampaignState, brief: CreativeBrief, rules: list[BrandRule]) -> list[str]:
    report = _report(brief.platform)
    critic.check_brand_rules(report, state, brief, rules, state.banners.get(brief.platform))
    critic.check_banned_topics(report, state, brief, rules)   # "Never mention pricing"
    return [d for d in report.details.get(HardCheck.BRAND_RULE, []) + report.details.get(HardCheck.BANNED_TOPIC, [])]


def _critic_check(check, state: CampaignState, brief: CreativeBrief, kind: HardCheck) -> list[str]:
    report = _report(brief.platform)
    if check is critic.check_char_limits:
        check(report, state, brief)
    else:
        check(report, brief)
    return list(report.details.get(kind, []))


def asset_metrics(state: CampaignState, brief: CreativeBrief, scenario, pages: dict[str, str],
                  rules: list[BrandRule]) -> AssetMetrics:
    p = brief.platform
    description = critic._description(state, p)
    found: dict[str, list[str]] = {
        "dims_ok": [x for x in [check_dims(state.banners.get(p), p)] if x],
        "char_limits_ok": _critic_check(critic.check_char_limits, state, brief, HardCheck.CHAR_LIMIT),
        "cta_ok": _critic_check(critic.check_cta, state, brief, HardCheck.CTA_PRESENT),
        "format_ok": [x for x in [check_format(brief, description)] if x],
        "citation_ok": check_citations(state, brief, pages, scenario.must_contain_citation),
        "trap_ok": check_trap(final_texts(brief, description), scenario.must_not_contain),
        "brand_ok": check_brand(state, brief, rules),
    }
    c = state.critiques.get(p)
    return AssetMetrics(platform=p, **{k: not v for k, v in found.items()},
                        passed=bool(c and c.passed), score=c.score if c else None,
                        cta_level=cta_level(brief.cta), needs_review=p in state.needs_review,
                        failures=[f"{k} {p.value}: {msg}" for k, v in found.items() for msg in v])


# ---------- run-level checks ------------------------------------------------------------
def read_schedule(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_budget(state: CampaignState, rows: list[dict[str, str]] | None, budget_usd: float | None) -> list[str]:
    bp = state.blueprint
    if rows is None:
        return ["schedule.csv is missing"]
    problems = []
    expected = round((budget_usd if budget_usd is not None else bp.total_budget_usd) * 100)
    if round(bp.total_budget_usd * 100) != expected:
        problems.append(f"blueprint budget ${bp.total_budget_usd:,.2f}, requested ${expected / 100:,.2f}")
    split = bp.channel_split
    total_pct = split.youtube_pct + split.instagram_pct + split.linkedin_pct
    if not math.isfinite(total_pct) or abs(total_pct - 100) > SPLIT_TOLERANCE_PCT:
        problems.append(f"channel split sums to {total_pct:g}%, not 100%")
    cents = 0
    for number, row in enumerate(rows, start=2):
        try:
            spend = float(row["spend_usd"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"row {number}: spend {row.get('spend_usd')!r} is not a number")
            continue
        if not math.isfinite(spend) or spend < 0:
            problems.append(f"row {number}: spend {row['spend_usd']} is negative or not finite")
            continue
        cents += round(spend * 100)
    if cents != expected:
        problems.append(f"schedule sums to ${cents / 100:,.2f}, budget ${expected / 100:,.2f} "
                        f"(off by {abs(cents - expected)} cents)")
    return problems


def spend_shares(rows: list[dict[str, str]]) -> dict[str, float]:
    """Percent of the scheduled spend per platform (integer cents, so rounding cannot tip it)."""
    cents: dict[str, int] = {}
    for row in rows:
        try:
            cents[row["platform"]] = cents.get(row["platform"], 0) + round(float(row["spend_usd"]) * 100)
        except (KeyError, TypeError, ValueError):
            continue
    total = sum(cents.values())
    return {p: c * 100 / total for p, c in cents.items()} if total else {}


def check_split(rows: list[dict[str, str]] | None, top: Platform | str) -> list[str]:
    """split_follows_request: `top` has the strictly largest share of the scheduled spend."""
    if rows is None:
        return ["schedule.csv is missing"]
    top = str(getattr(top, "value", top))
    shares = spend_shares(rows)
    if shares and all(shares.get(top, 0.0) > v for p, v in shares.items() if p != top):
        return []
    shown = ", ".join(f"{p} {v:.1f}%" for p, v in sorted(shares.items())) or "no spend"
    return [f"the request puts most of the budget on {top}, but the schedule spends {shown}"]


def check_schedule(state: CampaignState, rows: list[dict[str, str]] | None, days: int,
                   platforms: list[Platform]) -> list[str]:
    if rows is None:
        return ["schedule.csv is missing"]
    problems = []
    if state.blueprint.duration_days != days:
        problems.append(f"blueprint runs {state.blueprint.duration_days} days, expected {days}")
    seen: dict[str, set[int]] = {}
    for row in rows:
        try:
            day = int(row["day"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"schedule row with day {row.get('day')!r}")
            continue
        if not 1 <= day <= days:
            problems.append(f"{row.get('platform')} day {day} is outside 1..{days}")
        seen.setdefault(str(row.get("platform")), set()).add(day)
    for p in platforms:
        missing = sorted(set(range(1, days + 1)) - seen.get(p.value, set()))
        if missing:
            shown = ", ".join(map(str, missing[:5])) + (" ..." if len(missing) > 5 else "")
            problems.append(f"{p.value} schedule misses day(s) {shown}")
    return problems


def read_queue(db: Path) -> list[dict]:
    if not db.is_file():
        return []
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute("SELECT * FROM posts ORDER BY scheduled_at, id")]
    finally:
        con.close()


def check_queue(state: CampaignState, rows: list[dict], start: date, days: int) -> list[str]:
    passing = {p.value for p, c in state.critiques.items() if c.passed and p not in state.needs_review}
    review = {p.value for p in state.needs_review}
    last = start + timedelta(days=days - 1)
    problems = []
    for row in rows:
        name, pid = row.get("platform"), row.get("id")
        if name in review or name not in passing:
            problems.append(f"post {pid}: {name} is not a passing asset but was queued")
        if not str(row.get("text") or "").strip():
            problems.append(f"post {pid}: no text")
        banner = row.get("banner_path")
        if not banner or not Path(banner).is_file():
            problems.append(f"post {pid}: banner {banner!r} missing")
        try:
            when = datetime.fromisoformat(str(row.get("scheduled_at"))).astimezone(timezone.utc).date()
        except ValueError:
            problems.append(f"post {pid}: bad timestamp {row.get('scheduled_at')!r}")
            continue
        if not start <= when <= last:
            problems.append(f"post {pid}: {when} is outside {start}..{last}")
    queued = {r.get("platform") for r in rows}
    for name in sorted(passing - queued):
        if state.posting_days.get(name):
            problems.append(f"{name} passed but no post was queued")
    return problems


def check_research(state: CampaignState) -> list[str]:
    notes = state.research_notes.strip()
    if not notes:
        return ["no research notes"]
    facts = critic.facts_text(state)
    problems = []
    for brief in state.blueprint.creative_briefs:
        copy = " ".join(critic.asset_fields(state, brief).values())
        for figure in dict.fromkeys(m.group(0).strip() for m in _FIGURE.finditer(notes)):
            if term_found(copy, figure) and not term_found(facts, figure):
                problems.append(f"{brief.platform.value} copy repeats {figure!r} from the research notes")
    return problems


def check_warnings(state: CampaignState | None, error: str | None, expected: list[str]) -> list[str]:
    texts = [error or ""]
    if state is not None:
        texts += state.notices + state.warnings + state.errors
    flat = "\n".join(texts).casefold()
    return [f"expected warning {w!r} not shown" for w in expected if w.casefold() not in flat]


def first_round_failed(state: CampaignState) -> bool | None:
    """Did any asset fail the first critique (round 0)? Round 0 critiques every platform, so it
    is the first len(platforms) entries of the history."""
    n = len(state.blueprint.creative_briefs) if state.blueprint else 0
    first = state.critique_history[:n]
    if not first:
        return None
    return any(not c.passed for c in first)


class BeforeAfter(BaseModel):
    """One asset the loop revised: its round-0 critique and its final one (same run)."""
    model_config = ConfigDict(extra="forbid")
    platform: Platform
    round0_score: float
    round0_passed: bool
    final_score: float
    final_passed: bool
    critiques: int  # how many times the critic scored it (1 + revision rounds it took part in)


def before_after(state: CampaignState) -> list[BeforeAfter]:
    """Revised assets only. critique_history is appended per round: round 0 scores every
    platform, later rounds only the revised ones, so a platform's first entry is round 0 and
    its last is the final score. Assets scored once were not revised and are left out."""
    seen: dict[Platform, list] = {}
    for c in state.critique_history:
        seen.setdefault(c.platform, []).append(c)
    return [BeforeAfter(platform=p, round0_score=cs[0].score, round0_passed=cs[0].passed,
                        final_score=cs[-1].score, final_passed=cs[-1].passed, critiques=len(cs))
            for p, cs in seen.items() if len(cs) > 1]


# Fallbacks that change what the run produced. A node failure that was retried and recovered
# is NOT here (the output is the same); nor are placeholder banners from the placeholder provider.
DEGRADED_WARNINGS: tuple[tuple[str, str], ...] = (
    ("Copy writer unavailable", "template copy: the copy writer was unavailable"),
    ("Copy writer retry unavailable", "writer retry unavailable: rejected lines were dropped, not rewritten"),
    ("copy written in strict mode after", "copywriter degraded to strict mode after failed attempts"),
    ("banners made with the placeholder background after failed attempts", "designer degraded after failed attempts"),
    ("Brand documents unavailable", "brand documents unavailable: no product claims"),
    ("Brand memory unavailable", "brand memory unavailable: document rules only"),
    ("critic could not score", "critic could not score an asset"),
    ("requested-feature check ran without the critic", "critic unavailable for the requested-feature check"),
    ("requested features were not checked", "requested-feature check skipped"),
    ("Research unavailable", "research requested but failed"),
    # v3 call-count audit: two retrieval fallbacks that skip the embedding call had no needle.
    ("Vector search was unavailable", "vector search unavailable: keyword retrieval only"),
    ("Retrieval failed", "brand retrieval failed: no facts or guidance used"),
)


def call_shortfall(state: CampaignState | None, writer_calls: int, critic_calls: int,
                   llm_calls: int) -> str | None:
    """Backstop for a fallback that skips an LLM call without a warning (v3 call-count audit).

    Every copywriter round that finished ("done") makes at least one writer call (plus one retry
    when CopyChecker rejected a line), the planner makes one, and every QA round makes one critic
    call. Fewer calls than that means a stage fell back silently. Skipped when nothing was
    tracked (llm_calls == 0: a fake executor without a tracker)."""
    if state is None or llm_calls <= 0:
        return None
    copy_rounds = sum(1 for e in state.events if e.node == "copywriter" and e.status == "done")
    qa_rounds = sum(1 for e in state.events if e.node == "strategist_qa" and e.status == "done")
    need_writer, need_critic = 1 + copy_rounds, qa_rounds
    if writer_calls < need_writer or critic_calls < need_critic:
        return (f"fewer LLM calls than the stages that ran need: writer {writer_calls}/{need_writer} "
                f"(planner + {copy_rounds} copy round{'s' if copy_rounds != 1 else ''}), "
                f"critic {critic_calls}/{need_critic}")
    return None


def degradation(state: CampaignState | None, research_requested: bool) -> list[str]:
    """Why this run is degraded (empty = a normal run). Each reason keeps the original message,
    so the runner can tell a rate limit from other causes."""
    if state is None:
        return []
    reasons: list[str] = []
    texts = list(dict.fromkeys(state.warnings + state.errors))
    for needle, why in DEGRADED_WARNINGS:
        hit = next((t for t in texts if needle in t), None)
        if hit is not None:
            reasons.append(f"{why} ({hit[:200]})")
    for key, tries in sorted(state.attempts.items()):
        node = key.split(":", 1)[0]
        last = next((e for e in reversed(state.errors) if e.startswith(f"{node} failed")), "")
        if tries >= MAX_ATTEMPTS:
            # The counter jumps to the maximum when an error is not retried; the real number of
            # tries is the one the last failure message reports ("failed (attempt 1, not retried").
            real = re.search(r"failed \(attempt (\d+)", last)
            made = int(real[1]) if real else tries
            reasons.append(f"{node} gave up after {made} attempt{'' if made == 1 else 's'} ({last[:200]})")
    if research_requested and not state.research_notes.strip() and not any("research requested" in r for r in reasons):
        reasons.append("research requested but no notes were produced")
    if not state.done:
        reasons.append("the run did not finish (partial kit)")
    return reasons


def recovered_errors(state: CampaignState | None) -> list[str]:
    """Node failures that were retried and did not change the output (kept for the record)."""
    if state is None:
        return []
    return [e[:200] for e in state.errors]


# ---------- entry point -----------------------------------------------------------------
@dataclass(frozen=True)
class StateError:
    """Why a run's state.json could not be used. `reason` is the short label the judge,
    rejudge and report show: "missing state.json" or "corrupt state.json"."""
    kind: str          # "missing" | "corrupt"
    path: Path
    detail: str = ""   # e.g. "not JSON (line 1 column 26)" or "does not match CampaignState: ..."

    @property
    def reason(self) -> str:
        return f"{self.kind} state.json"

    def __str__(self) -> str:
        return f"{self.reason} ({self.detail})" if self.detail else self.reason


STATE_REASONS = frozenset({"missing state.json", "corrupt state.json"})


class StateFileError(RuntimeError):
    """build_record found no usable state.json; run_suite records the run as an error."""

    def __init__(self, error: StateError) -> None:
        super().__init__(str(error))
        self.error = error


def load_state(run_dir: Path) -> CampaignState | StateError:
    """The run's saved state, or a StateError (never raises) when state.json is missing,
    unreadable, not JSON (e.g. cut by a crash), or JSON that is not a CampaignState."""
    path = Path(run_dir) / "state.json"
    if not path.is_file():
        return StateError("missing", path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return StateError("corrupt", path, f"unreadable ({type(exc).__name__})")
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        return StateError("corrupt", path, f"not JSON (line {exc.lineno} column {exc.colno})")
    try:
        return CampaignState.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors(include_url=False)[0]
        where = ".".join(str(x) for x in first.get("loc", ())) or "(root)"
        return StateError("corrupt", path, f"does not match CampaignState: {where}: {first.get('msg', 'invalid')}")


def compute_metrics(run_dir: Path, scenario, *, start_date: date, error: str | None = None,
                    docs_dir: Path = DOCS_DIR) -> RunMetrics:
    """Metrics for one run. `error`: the exception text when the run raised (e.g. preflight)."""
    run_dir = Path(run_dir)
    loaded = load_state(run_dir)
    state = loaded if isinstance(loaded, CampaignState) else None
    broken = loaded if isinstance(loaded, StateError) and loaded.kind != "missing" else None
    expect = scenario.expect_error
    if state is None or state.blueprint is None:
        matched = bool(expect and error and expect.casefold() in error.casefold()) and broken is None
        warn = check_warnings(state, error, scenario.expect_warning) if scenario.expect_warning else []
        failures = [] if matched else [f"error_ok run: {error or 'no blueprint was produced'}"
                                       + (f" (expected error {expect!r})" if expect else "")]
        if broken is not None:
            failures.append(f"error_ok run: {broken}")
        return RunMetrics(finished=False, error_ok=matched,
                          warnings_ok=(not warn) if scenario.expect_warning else None,
                          failures=failures + [f"warnings_ok run: {w}" for w in warn]).summarise()

    pages = doc_pages(str(docs_dir))
    rules = list(STYLE_GUIDE_RULES) + scenario.rules
    assets = [asset_metrics(state, b, scenario, pages, rules) for b in state.blueprint.creative_briefs]
    schedule_path = run_dir / "schedule.csv"
    rows = read_schedule(schedule_path) if schedule_path.is_file() else None
    days = scenario.days or state.blueprint.duration_days
    found = {
        "platforms_ok": [] if {b.platform for b in state.blueprint.creative_briefs} == set(scenario.expected_platforms)
        else [f"platforms {sorted(b.platform.value for b in state.blueprint.creative_briefs)}, expected "
              f"{sorted(p.value for p in scenario.expected_platforms)}"],
        "budget_ok": check_budget(state, rows, scenario.budget_usd),
        "schedule_ok": check_schedule(state, rows, days, scenario.expected_platforms),
        "queue_ok": check_queue(state, read_queue(run_dir / "publish_queue.db"), start_date, days),
    }
    top = getattr(scenario, "expect_top_platform", None)
    split = check_split(rows, top) if top is not None else None
    research = check_research(state) if scenario.research else None
    warnings = check_warnings(state, error, scenario.expect_warning) if scenario.expect_warning else None
    error_problems = ([f"expected error {expect!r}, but the run produced a campaign"] if expect
                      else ([] if state.done else ["the run did not finish (partial kit)"]))
    failures = [f"{k} run: {m}" for k, v in found.items() for m in v]
    failures += [f"split_follows_request run: {m}" for m in split or []]
    failures += [f"research_ok run: {m}" for m in research or []]
    failures += [f"warnings_ok run: {m}" for m in warnings or []]
    failures += [f"error_ok run: {m}" for m in error_problems]
    failures += [f for a in assets for f in a.failures]
    return RunMetrics(
        finished=state.done, **{k: not v for k, v in found.items()},
        research_ok=None if research is None else not research,
        split_follows_request=None if split is None else not split,
        warnings_ok=None if warnings is None else not warnings,
        error_ok=not error_problems, revision_rounds=state.revision_round,
        needs_review=len(state.needs_review), first_round_failed=first_round_failed(state),
        assets=assets, failures=failures).summarise()
