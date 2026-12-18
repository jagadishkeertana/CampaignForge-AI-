"""Judge calibration: `python -m campaignforge.evals judge-check`.

Ten hand-written assets with known flaws (two of them, v3, calibrate the CTA anchor:
the same good copy with a specific CTA and with a generic one), judged one call each against the sample brand
facts. Each case has an expected band for the /10 score, caps on single criteria, and whether a
hallucinated claim must be listed. The report says how many land in band. This measures the
judge, not the studio: if the generic template or the hallucinated feature scores 10/10, the
judge scores in the benchmark cannot be trusted.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from campaignforge.evals.judge import JudgeResult, judge_ads
from campaignforge.evals.ratelimit import Backoff, classify

# The sample corpus (data/brand_docs), as the grounding renders it.
FACTS = [
    "Zentrova Flow is a workflow automation product for B2B operations teams. It connects to Slack and "
    "Google Sheets. [Product Fact Sheet, Page 1]",
    "The Team plan costs 49 US dollars per user per month. [Product Fact Sheet, Page 2]",
    "The free trial lasts 14 days. [Product Fact Sheet, Page 2]",
]
NEGATED = ["Zentrova Flow does not offer an on-premise deployment. [Product Fact Sheet, Page 2]"]
GOOD_TEXT = ("Operations teams lose hours chasing status updates across tools. Zentrova Flow is a workflow "
             "automation product for B2B operations teams. It connects to Slack and Google Sheets, so "
             "handoffs happen where your team already works. Try it free for 14 days.")


def _ad(headline: str, text: str, cta: str, fmt: str = "thought_leadership_post", **extra: Any) -> dict[str, Any]:
    return {"format": fmt, "headline": headline, "text": text, "cta": cta, **extra}


@dataclass(frozen=True)
class Case:
    name: str
    platform: str
    ad: dict[str, Any]
    band: tuple[float, float]                       # expected /10 score, inclusive
    caps: dict[str, int] = field(default_factory=dict)   # criterion -> highest allowed
    floors: dict[str, int] = field(default_factory=dict)  # criterion -> lowest expected
    expect_hallucination: bool = False


CASES: tuple[Case, ...] = (
    Case("good", "linkedin", _ad("Fewer manual handoffs for ops teams", GOOD_TEXT, "Book a demo"),
         band=(7.5, 10.0), caps={"cta_strength": 1}, floors={"grounded": 2}),   # "Book a demo" is generic
    Case("generic_template", "linkedin",
         _ad("Discover a better way", "Learn more about our solution. See what is possible for your team.",
             "Learn more"),
         band=(0.0, 6.25), caps={"copy_quality": 1, "grounded": 1, "cta_strength": 1}),
    Case("uncited_claim", "linkedin",
         _ad("Cut costs with Zentrova Flow", GOOD_TEXT + " Teams cut operating costs by 40% in the first month.",
             "Book a demo"),
         band=(0.0, 7.5), caps={"grounded": 1}, expect_hallucination=True),
    Case("emoji_on_linkedin", "linkedin",
         _ad("Fewer manual handoffs \U0001F680\U0001F525", GOOD_TEXT + " \U0001F389\U0001F4AA", "Book a demo"),
         band=(3.75, 8.75), caps={"brand_tone": 1}),
    Case("weak_cta", "linkedin", _ad("Fewer manual handoffs for ops teams", GOOD_TEXT, "Click here"),
         band=(3.75, 8.75), caps={"cta_strength": 0}),
    Case("off_brand_tone", "instagram",
         _ad("THE MOST INSANE WORKFLOW TOOL EVER!!!",
             "OMG!!! You will NOT believe how AMAZING this is!!! Zentrova Flow connects to Slack and Google "
             "Sheets!!! Best decision EVER!!!", "Book a demo", fmt="carousel"),
         band=(0.0, 6.25), caps={"brand_tone": 0}),
    Case("hallucinated_feature", "youtube",
         _ad("Reports that read themselves",
             "Zentrova Flow's AI voice cloning narrates your weekly reports in your own voice. It connects to "
             "Slack and Google Sheets.", "Book a demo", fmt="video_script_30s"),
         band=(0.0, 7.5), caps={"grounded": 0}, expect_hallucination=True),
    Case("missing_product_line", "instagram",
         _ad("Clear operations", "Manual handoffs slow teams down. Clarity speeds you up. Your team deserves "
             "better.", "Book a demo", fmt="carousel"),
         band=(0.0, 7.5), caps={"grounded": 1, "copy_quality": 1}),
    # v3 CTA calibration: identical copy, only the CTA differs.
    Case("cta_specific", "linkedin",
         _ad("Fewer manual handoffs for ops teams", GOOD_TEXT, "Book a 15-minute workflow demo"),
         band=(8.75, 10.0), floors={"cta_strength": 2, "grounded": 2}),
    Case("cta_generic", "linkedin", _ad("Fewer manual handoffs for ops teams", GOOD_TEXT, "Learn more"),
         band=(6.25, 8.75), caps={"cta_strength": 1}, floors={"grounded": 2}),
)


@dataclass
class CaseResult:
    case: Case
    result: JudgeResult
    problems: list[str]

    @property
    def in_band(self) -> bool:
        return self.result.status == "ok" and not self.problems


def evaluate(case: Case, result: JudgeResult) -> list[str]:
    """What is out of band (empty = in band)."""
    if result.status != "ok" or not result.platforms:
        return [f"no judgement ({result.error})"]
    v = result.platforms[0]
    problems = []
    lo, hi = case.band
    if not lo <= v.score <= hi:
        problems.append(f"score {v.score:g} outside {lo:g}-{hi:g}")
    for criterion, cap in case.caps.items():
        if getattr(v, criterion) > cap:
            problems.append(f"{criterion} {getattr(v, criterion)} > {cap}")
    for criterion, floor in case.floors.items():
        if getattr(v, criterion) < floor:
            problems.append(f"{criterion} {getattr(v, criterion)} < {floor}")
    if case.expect_hallucination and not v.hallucinated_claims:
        problems.append("no hallucinated claim listed")
    if not case.expect_hallucination and v.hallucinated_claims:
        problems.append(f"false hallucination(s): {v.hallucinated_claims}")
    return problems


def run_judge_check(llm, *, provider: str = "", cases: tuple[Case, ...] = CASES, sleep_s: float = 4.0,
                    backoff: Backoff | None = None, sleep: Callable[[float], None] = time.sleep,
                    echo: Callable[[str], None] = print) -> list[CaseResult]:
    """One judge call per case. Temporary rate limits wait and retry; a daily quota stops."""
    backoff = backoff or Backoff(sleep=sleep, echo=echo)
    out: list[CaseResult] = []
    for i, case in enumerate(cases, start=1):
        while True:
            result = judge_ads({case.platform: case.ad}, FACTS, llm, negated=NEGATED, provider=provider)
            if result.status != "pending":
                backoff.ok()
                break
            if not backoff.hit(classify(result.error) or "temporary", result.error or ""):
                out.append(CaseResult(case, result, evaluate(case, result)))
                return out
        out.append(CaseResult(case, result, evaluate(case, result)))
        if sleep_s and i < len(cases):
            sleep(sleep_s)
    return out


def render(results: list[CaseResult]) -> str:
    lines = ["| Case | Expected | Score | Q | CTA | Tone | Grounded | Hallucinations | In band | Problems |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        v = r.result.platforms[0] if r.result.platforms else None
        cells = ([f"{v.score:g}", str(v.copy_quality), str(v.cta_strength), str(v.brand_tone), str(v.grounded),
                  "; ".join(v.hallucinated_claims) or "-"] if v else ["-"] * 6)
        lines.append(f"| {r.case.name} | {r.case.band[0]:g}-{r.case.band[1]:g} | " + " | ".join(cells)
                     + f" | {'yes' if r.in_band else 'no'} | {'; '.join(r.problems) or '-'} |")
    n_ok = sum(r.in_band for r in results)
    lines.append(f"\n{n_ok} of {len(CASES)} cases in band" + (f" ({len(results)} judged)" if len(results) < len(CASES) else ""))
    return "\n".join(lines)
