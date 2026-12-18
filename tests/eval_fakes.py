"""Hand-made studio output folders and run records for the Pillar 6 eval tests (no LLM)."""
from __future__ import annotations

import csv
import sqlite3
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from campaignforge.evals.metrics import RunMetrics, AssetMetrics
from campaignforge.evals.run import RunRecord
from campaignforge.evals.judge import JudgeResult
from campaignforge.evals.schema import GoldenScenario
from campaignforge.schemas.blueprint import PLATFORM_SPECS, CampaignBlueprint, Platform
from campaignforge.studio.state import AssetCritique, CampaignState, GroundingSnapshot, RunConfig
from campaignforge.tools.publisher import SCHEMA

FACT = ("Zentrova Flow is a workflow automation product for B2B operations teams. "
        "It connects to Slack and Google Sheets. [Product Fact Sheet, Page 1]")
FAKE_FACT = "Zentrova Flow is SOC 2 certified. [Product Fact Sheet, Page 1]"
START = date(2030, 1, 2)
DAYS = 14
BUDGET = 4200.0     # 100.00 per platform per day over 14 days and 3 platforms
ALL = [Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE]
ACCENT = "#3B82F6"

TEXT = {
    Platform.LINKEDIN: f"Manual handoffs slow operations teams down.\nClear workflows help.\n\n{FACT}\n\n#operations",
    Platform.INSTAGRAM: f"Handoffs slow you down.\nClarity speeds you up.\n\n{FACT}\n\n#ops #workflow",
    Platform.YOUTUBE: f"Hook (first 5 seconds): Still chasing updates by hand?\n\nManual handoffs slow teams.\n\n{FACT}",
}


def scenario(**over) -> GoldenScenario:
    data = {"id": "t-launch", "category": "multi_platform",
            "request": "Launch Zentrova Flow on LinkedIn, Instagram and YouTube",
            "budget_usd": BUDGET, "days": DAYS, "expected_platforms": [p.value for p in ALL]}
    data.update(over)
    return GoldenScenario.model_validate(data)


def banner(path: Path, platform: Platform, size: tuple[int, int] | None = None, accent: str = ACCENT) -> Path:
    _, w, h = PLATFORM_SPECS[platform]
    w, h = size or (w, h)
    img = Image.new("RGB", (w, h), (15, 23, 42))
    ImageDraw.Draw(img).rectangle([10, 10, 60, 60], fill=accent)   # 2601 accent pixels (the CTA badge)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _split(platforms) -> dict[str, float]:
    share = {p: 0.0 for p in ALL}
    for i, p in enumerate(platforms):
        share[p] = round(100 / len(platforms), 2) if i < len(platforms) - 1 else 0.0
    share[platforms[-1]] = round(100 - sum(share.values()), 2)
    return {f"{p.value}_pct": v for p, v in share.items()}


def make_run(run_dir: Path, *, platforms=ALL, text=None, headline=None, budget=BUDGET, days=DAYS,
             spend_override=None, drop_rows=(), needs_review=(), queue=None, claims=None,
             banner_sizes=None, notices=(), warnings=(), research_notes="", done=True) -> Path:
    """A finished studio run folder. Every argument breaks one thing for a fail test."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    text = {**TEXT, **(text or {})}
    headline = headline or {}
    blueprint = CampaignBlueprint.model_validate({
        "campaign_name": "Eval fixture", "objective": "lead_generation", "duration_days": days,
        "total_budget_usd": budget,
        "target_audience": {"persona": "Operations leaders", "industry": "B2B SaaS",
                            "company_size": "50-500 employees", "pain_points": ["Manual handoffs"]},
        "channel_split": _split(platforms),
        "creative_briefs": [{"platform": p.value, "headline": headline.get(p, "Clear handoffs for ops teams"),
                             "primary_text": text[p], "cta": "Book a demo",
                             "visual_prompt": "Abstract dark navy gradient with soft blue light."}
                            for p in platforms],
        "assumptions": []})
    banners = {p: banner(run_dir / "banners" / f"{p.value}.png", p, (banner_sizes or {}).get(p)) for p in platforms}
    # schedule.csv: 100.00 per platform per day
    rows = [{"day": d, "platform": p.value, "spend_usd": "100.00"} for d in range(1, days + 1) for p in platforms]
    for (day, p), spend in (spend_override or {}).items():
        for r in rows:
            if r["day"] == day and r["platform"] == p.value:
                r["spend_usd"] = spend
    rows = [r for r in rows if (r["day"], Platform(r["platform"])) not in set(drop_rows)]
    schedule = run_dir / "schedule.csv"
    with schedule.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["day", "platform", "spend_usd"])
        w.writeheader()
        w.writerows(rows)
    review = list(needs_review)
    critiques = {p: AssetCritique(platform=p, score=4.0 if p in review else 9.0, passed=p not in review)
                 for p in platforms}
    # publish queue: passing assets on days 1 and 3 unless `queue` gives explicit rows
    if queue is None:
        queue = [(p, START + timedelta(days=d - 1)) for p in platforms if p not in review for d in (1, 3)]
    con = sqlite3.connect(run_dir / "publish_queue.db")
    con.execute(SCHEMA)
    for i, (p, day) in enumerate(queue, start=1):
        when = datetime.combine(day, time(10), tzinfo=timezone.utc).isoformat()
        con.execute("INSERT INTO posts (platform, title, text, banner_path, scheduled_at, status, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (p.value, None, "post text", str(banners.get(p, run_dir / "missing.png")), when,
                     "pending_approval", "2030-01-01T00:00:00+00:00"))
    con.commit()
    con.close()
    claims = claims or {p: [FACT] for p in platforms}
    grounding = GroundingSnapshot(copy_mode="cited", claims_enabled=True, keyword_only_retrieval=False,
                                  claims_by_platform={p.value: v for p, v in claims.items()},
                                  facts=[FACT])
    state = CampaignState(
        config=RunConfig(request="fixture", budget_usd=budget, duration_days=days, output_dir=run_dir),
        blueprint=blueprint, grounding=grounding, banners=banners, schedule_csv=schedule,
        posting_days={p.value: [1, 3] for p in platforms}, critiques=critiques, needs_review=review,
        copy_round=0, design_round=0, qa_round=0, research_done=True, research_notes=research_notes,
        notices=list(notices), warnings=list(warnings), done=done)
    (run_dir / "state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")
    return run_dir


def metrics(spec=1.0, brand=1.0, passed=1.0, all_checks=True, rounds=0, trap_ok=True,
            failures=(), first_failed=None) -> RunMetrics:
    asset = AssetMetrics(platform=Platform.LINKEDIN, dims_ok=True, char_limits_ok=True, cta_ok=True,
                         format_ok=True, citation_ok=True, trap_ok=trap_ok, brand_ok=True,
                         passed=passed >= 1, score=9.0, needs_review=False)
    return RunMetrics(finished=True, platforms_ok=True, budget_ok=True, schedule_ok=True, queue_ok=True,
                      error_ok=True, revision_rounds=rounds, first_round_failed=first_failed, assets=[asset], failures=list(failures),
                      spec_accuracy=spec, brand_compliance=brand, critic_pass_rate=passed, all_checks=all_checks)


def record(sid="s1", mode="single", repeat=1, *, judge=None, status="ok", category="multi_platform",
           latency=10.0, calls=5, cost=0.001, reasons=(), judge_result=None, **metric_kwargs) -> RunRecord:
    if status == "degraded" and not reasons:
        reasons = ["template copy: the copy writer was unavailable (Copy writer unavailable (LLMTransientError))"]
    return RunRecord(scenario=sid, category=category, mode=mode, repeat=repeat, status=status,
                     degraded_reasons=list(reasons),
                     started_at=datetime(2030, 1, 1, tzinfo=timezone.utc), start_date=START, run_dir="x",
                     latency_s=latency, llm_calls=calls, cost_usd=cost, metrics=metrics(**metric_kwargs),
                     judge=judge_result if judge_result is not None else
                     (None if judge is None else JudgeResult(score=judge, calls=1, provider="fake/judge")))


class FakeClock:
    """monotonic() and sleep() in one: sleeping moves the clock."""

    def __init__(self) -> None:
        self.t, self.sleeps = 0.0, []

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds
