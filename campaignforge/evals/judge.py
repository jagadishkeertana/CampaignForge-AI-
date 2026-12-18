"""LLM-as-judge for Pillar 6: ONE structured call per run.

Different from the studio critic on purpose:
* its own rubric (copy quality, CTA strength, brand tone, groundedness) with concrete 0/1/2
  anchors and caps, and its own system prompt; the brand-tone and CTA anchors, the strictness
  line and the generic cap come from studio/rubric.py, which the critic shares (v3), so a 2
  means the same to both;
* blind to the mode: it never sees the critic's scores, fixes, revision rounds or "single/loop";
* it sees the copy as published (citations removed) and, separately, the verified facts with
  their [Doc, Page X] sources, and lists every claim the facts do not support.

Per platform each criterion is 0-2; total /8 is scaled to /10. A deterministic cross-check then
discards any listed "hallucination" that appears verbatim in the facts (the judge was wrong).

status: "ok"; "pending" when the call hit a rate limit or quota (rejudge later); "failed" for any
other error (rejudge may retry it too). The judge never raises.

Bias, stated honestly: by default the judge is the same model family as the writer and critic
(Gemini), so it may share their blind spots. `python -m campaignforge.evals judge-check` measures
whether its scores land in expected bands on hand-written assets.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from campaignforge.evals.ratelimit import classify
from campaignforge.llm.base import LLMError
from campaignforge.orchestrator import strip_citations
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.critic import _description, contains
from campaignforge.studio.formats import build_deliverable
from campaignforge.studio.rubric import shared_anchors
from campaignforge.studio.state import CampaignState

_STRICT = ConfigDict(extra="forbid")
MAX_CLAIMS = 10

JUDGE_SYSTEM = """You are an independent marketing-quality auditor. You did not write these ads and
you do not know how they were produced. Grade each platform's final ad copy for a B2B software
product. Use ONLY the verified facts given as the truth about the product. Grade each criterion
0, 1 or 2 by these anchors.

copy_quality
  2 = specific to this product and audience, names a concrete problem and what the product does
      about it, tight and publishable as is.
  1 = correct but generic or template-like: could advertise almost any product ("Discover a
      better way", "Learn more about our solution", "Clear operations"), vague, or padded.
  0 = confusing, broken, repetitive or empty.
""" + shared_anchors("copy_quality") + """
grounded
  2 = says what the product does, and every product statement is backed by a verified fact.
  1 = no false claim, but the copy never says what the product does, or a minor statement is
      a stretch of the facts.
  0 = an important product claim (feature, number, price, award, customer, certification,
      discount, comparison) is not supported by the facts.
  CAP: copy that never says what the product does scores grounded at most 1.
hallucinated_claims: copy the exact phrases that state or imply a product capability, number,
price, award, customer, certification, discount or comparison that the facts do NOT support.
Generic audience statements ("Manual handoffs slow teams down") are not product claims. Return
an empty list when every product statement is supported."""


class PlatformJudgement(BaseModel):
    model_config = _STRICT
    platform: Platform
    copy_quality: int = Field(ge=0, le=2)
    cta_strength: int = Field(ge=0, le=2)
    brand_tone: int = Field(ge=0, le=2)
    grounded: int = Field(ge=0, le=2)
    hallucinated_claims: list[str] = Field(default_factory=list, max_length=MAX_CLAIMS)
    reason: str = Field(default="", max_length=400)

    @property
    def score10(self) -> float:
        return (self.copy_quality + self.cta_strength + self.brand_tone + self.grounded) / 8 * 10


class JudgeReply(BaseModel):
    model_config = _STRICT
    judgements: list[PlatformJudgement]


class PlatformVerdict(BaseModel):
    model_config = _STRICT
    platform: Platform
    score: float = Field(ge=0, le=10)
    copy_quality: int
    cta_strength: int
    brand_tone: int
    grounded: int
    hallucinated_claims: list[str] = Field(default_factory=list)   # after the cross-check
    discarded_claims: list[str] = Field(default_factory=list)      # listed, but in the facts


class JudgeResult(BaseModel):
    model_config = _STRICT
    status: Literal["ok", "pending", "failed"] = "ok"
    score: float | None = None            # mean over platforms, /10
    hallucinated_claims: int = 0
    platforms: list[PlatformVerdict] = Field(default_factory=list)
    error: str | None = None
    calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    provider: str = ""

    @model_validator(mode="after")
    def _status_follows_error(self) -> "JudgeResult":
        if self.status == "ok" and self.score is None:   # older records: no status field
            self.status = "pending" if classify(self.error) else "failed"
        return self

    @property
    def needs_rejudge(self) -> bool:
        return self.status != "ok"


def published_copy(state: CampaignState) -> dict[str, dict[str, Any]]:
    """What a reader sees per platform: no citations, no critic output, no mode."""
    out: dict[str, dict[str, Any]] = {}
    for brief in state.blueprint.creative_briefs:
        d = build_deliverable(brief, description=_description(state, brief.platform))
        item: dict[str, Any] = {"format": d.format, "headline": brief.headline,
                                "text": strip_citations(brief.primary_text), "cta": brief.cta}
        if d.slides:
            item["carousel_slides"] = [s.text for s in d.slides]
        if d.script:
            item["script"] = [f"{b.start_s}-{b.end_s}s: {b.voiceover}" for b in d.script]
        out[brief.platform.value] = item
    return out


def verified_facts(state: CampaignState) -> list[str]:
    g = state.grounding
    if g is None:
        return []
    facts = list(g.facts) + [s for lines in g.cited_lines_by_platform.values() for c in lines for s in c.sources]
    facts += [c for claims in g.claims_by_platform.values() for c in claims]
    return list(dict.fromkeys(facts))


def payload_prompt(ads: dict[str, dict[str, Any]], facts: list[str], negated: list[str]) -> str:
    payload = {"verified_facts": facts or ["(no verified facts were retrieved)"], "negated_facts": negated,
               "ads": ads}
    return ("Grade every platform in <ads>. Return one judgement per platform.\n\n<input>\n"
            + json.dumps(payload, indent=2, ensure_ascii=False) + "\n</input>")


def build_prompt(state: CampaignState) -> str:
    return payload_prompt(published_copy(state), verified_facts(state),
                          list(state.grounding.negated_facts) if state.grounding else [])


def cross_check(claims: list[str], facts: list[str]) -> tuple[list[str], list[str]]:
    """(kept, discarded): a claim that appears verbatim (normalised) in a fact is supported."""
    text = " ".join(strip_citations(f) for f in facts)
    kept, dropped = [], []
    for claim in dict.fromkeys(c.strip() for c in claims if c and c.strip()):
        (dropped if contains(text, strip_citations(claim)) else kept).append(claim)
    return kept, dropped


def _failure(message: str) -> JudgeResult:
    return JudgeResult(status="pending" if classify(message) else "failed", error=message[:500])


def judge_ads(ads: dict[str, dict[str, Any]], facts: list[str], llm, *, negated: list[str] | None = None,
              provider: str = "") -> JudgeResult:
    """One call over `ads` (platform -> published copy). Never raises."""
    tracker = getattr(llm, "tracker", None)
    before = tracker.summary() if tracker is not None else None
    try:
        reply = llm.generate_structured(payload_prompt(ads, facts, negated or []), JudgeReply,
                                        system=JUDGE_SYSTEM, temperature=0.0, max_repairs=1, label="judge").parsed
    except LLMError as exc:
        result = _failure(f"judge call failed ({type(exc).__name__}: {exc})")
    except Exception as exc:  # noqa: BLE001 - the judge must never stop the suite
        result = _failure(f"judge failed ({type(exc).__name__}: {exc})")
    else:
        result = JudgeResult(status="failed", error="judge returned no judgement")  # replaced below
        wanted = {Platform(p) for p in ads}
        verdicts: list[PlatformVerdict] = []
        seen: set[Platform] = set()
        for j in reply.judgements:
            if j.platform not in wanted or j.platform in seen:
                continue
            seen.add(j.platform)
            kept, dropped = cross_check(j.hallucinated_claims, facts)
            verdicts.append(PlatformVerdict(
                platform=j.platform, score=round(j.score10, 2), copy_quality=j.copy_quality,
                cta_strength=j.cta_strength, brand_tone=j.brand_tone, grounded=j.grounded,
                hallucinated_claims=kept, discarded_claims=dropped))
        missing = wanted - seen
        if verdicts:
            result = JudgeResult(
                status="ok", platforms=verdicts,
                score=round(sum(v.score for v in verdicts) / len(verdicts), 2),
                hallucinated_claims=sum(len(v.hallucinated_claims) for v in verdicts),
                error=("judge skipped " + ", ".join(sorted(p.value for p in missing))) if missing else None)
    result.provider = provider
    if tracker is not None:
        after = tracker.summary()
        result.calls = after.calls - before.calls
        result.tokens = after.total_tokens - before.total_tokens
        result.cost_usd = round(after.cost_usd - before.cost_usd, 8)
    return result


def judge(state: CampaignState | None, llm, provider: str = "") -> JudgeResult:
    """Judge a finished run from its state. Never raises."""
    if state is None or state.blueprint is None:
        return JudgeResult(status="failed", error="no blueprint to judge", provider=provider)
    return judge_ads(published_copy(state), verified_facts(state), llm,
                     negated=list(state.grounding.negated_facts) if state.grounding else [], provider=provider)
