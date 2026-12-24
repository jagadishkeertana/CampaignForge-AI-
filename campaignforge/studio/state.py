"""Shared state for the campaign studio graph (docs/WEEK2_PLAN.md, section 1).

Every model is strict (extra="forbid"). Fields annotated with `operator.add` are append-only:
LangGraph merges a node's returned list into the existing one instead of replacing it. Every
other field is overwritten by the node that owns it. CampaignState must survive
model_dump_json() / model_validate_json(), because the API stores it on disk.

This module imports no langgraph: it is plain Pydantic, so routing and tests can use it alone.
"""
from __future__ import annotations

import operator
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from campaignforge.rag.pipeline import CitedPlatformCopy, Grounding
from campaignforge.studio.preflight import MAX_BUDGET_USD, MAX_DAYS, MAX_REQUEST_CHARS, MIN_DAYS
from campaignforge.schemas.blueprint import CampaignBlueprint, Platform
from campaignforge.studio.formats import PlatformDeliverable
from campaignforge.tools.search import SearchRecord

_STRICT = ConfigDict(extra="forbid")
HARD_FAILURE_SCORE_CAP = 5.0


class NodeName(StrEnum):
    DIRECTOR = "director"
    RESEARCHER = "researcher"
    COPYWRITER = "copywriter"
    DESIGNER = "designer"
    STRATEGIST_QA = "strategist_qa"
    ASSEMBLE = "assemble"


class RubricKey(StrEnum):
    """LLM rubric criteria, each scored 0-2 (plan section 3)."""
    BRAND_TONE = "brand_tone"
    PLATFORM_FIT = "platform_fit"
    VISUAL_TEXT_ALIGNMENT = "visual_text_alignment"
    CTA_STRENGTH = "cta_strength"
    AUDIENCE_RELEVANCE = "audience_relevance"


class HardCheck(StrEnum):
    """Critic checks that cap the score at 5 (plan section 3). All deterministic except
    IMPLIED_CLAIM, which the LLM proposes and code verifies (see critic.py)."""
    DIMS = "dims"
    CHAR_LIMIT = "char_limit"
    UNCITED_CLAIM = "uncited_claim"
    BRAND_RULE = "brand_rule"
    BUDGET_MATH = "budget_math"
    CTA_PRESENT = "cta_present"
    IMPLIED_CLAIM = "implied_claim"  # headline, slide, hook or image implies an uncited capability
    NO_PRODUCT_LINE = "no_product_line"  # brand facts exist, but the post cites none of them
    BANNED_TOPIC = "banned_topic"  # the asset mentions a topic a brand rule forbids ("pricing")


class RunConfig(BaseModel):
    """Set once by the caller (CLI, API or eval runner)."""
    model_config = _STRICT
    request: str = Field(min_length=1, max_length=MAX_REQUEST_CHARS)  # preflight.check_request_text
    # Same rule as preflight.check_budget: finite, > 0, at most MAX_BUDGET_USD (NaN/inf refused).
    budget_usd: float | None = Field(default=None, gt=0, le=MAX_BUDGET_USD, allow_inf_nan=False)
    duration_days: int | None = Field(default=None, ge=MIN_DAYS, le=MAX_DAYS)  # CampaignBlueprint's cap
    do_research: bool = False
    max_revision_rounds: int = Field(default=2, ge=0, le=3)  # 0 = single-shot baseline
    pass_score: float = Field(default=8.0, ge=0, le=10)
    copy_mode: Literal["strict", "cited"] = "cited"
    output_dir: Path


class AssetCritique(BaseModel):
    model_config = _STRICT
    platform: Platform
    score: float = Field(ge=0, le=10)
    hard_failures: list[HardCheck] = Field(default_factory=list)
    rubric: dict[RubricKey, Annotated[int, Field(ge=0, le=2)]] = Field(default_factory=dict)
    fixes: list[str] = Field(default_factory=list, max_length=3)  # concrete edits for the reviser
    passed: bool
    error: str | None = None  # set when the LLM rubric could not be obtained (critique failed)
    visual_prompt: str | None = Field(default=None, max_length=600)  # critic's new background prompt
    # Verified "phrase -> capability" findings (phrase in the asset, capability not in the facts).
    unsupported_implications: list[str] = Field(default_factory=list)
    unsupported_terms: list[str] = Field(default_factory=list)  # the capabilities, e.g. "audio"
    # Features the request asks for that no brand document mentions (request-level, so every
    # platform critiqued in the same call carries the same list).
    missing_features: list[str] = Field(default_factory=list)
    # Reviewer suggestions that failed the copy checks and were not given to the writer, each
    # with its reason (critic.vet_fixes). Shown as warnings.
    dropped_fixes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _hard_failures_cap_the_score(self) -> "AssetCritique":
        if self.hard_failures and self.score > HARD_FAILURE_SCORE_CAP:
            raise ValueError(f"score must be at most {HARD_FAILURE_SCORE_CAP} with hard failures")
        if self.error is not None and self.passed:
            raise ValueError("a failed critique cannot pass")
        return self


class NodeEvent(BaseModel):
    """One line of the UI progress list."""
    model_config = _STRICT
    node: NodeName
    status: Literal["started", "done", "failed", "skipped"]
    message: str = ""
    at: datetime
    tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)


class ExcludedLine(BaseModel):
    model_config = _STRICT
    where: str
    text: str
    reason: str


class ResearchFinding(BaseModel):
    """One web finding the copywriter may read (studio/findings.py). `text` is the exact line."""
    model_config = _STRICT
    kind: Literal["pain_point", "trend", "hashtags"]
    platform: Platform | None = None   # None: for every platform
    text: str


class FindingsGiven(BaseModel):
    """The findings one writer request held, for critique_report.json."""
    model_config = _STRICT
    round: int = Field(ge=0)
    call: Literal["draft", "rewrite", "longer", "revise"]
    platforms: list[Platform]
    findings: list[str]
    answer_used: bool   # False: the writer failed or its longer version was not kept


class CitedLineView(BaseModel):
    model_config = _STRICT
    text: str                 # "line [Doc, Page X]"
    sources: list[str]        # verbatim facts with citations


class GroundingSnapshot(BaseModel):
    """Serialisable view of rag.pipeline.Grounding: what the deck and the critic need."""
    model_config = _STRICT
    copy_mode: Literal["strict", "cited"]
    claims_enabled: bool
    keyword_only_retrieval: bool
    claims_by_platform: dict[str, list[str]] = Field(default_factory=dict)
    cited_lines_by_platform: dict[str, list[CitedLineView]] = Field(default_factory=dict)
    descriptions_by_platform: dict[str, str] = Field(default_factory=dict)
    brand_rules_applied: list[str] = Field(default_factory=list)
    accent_color: str | None = None
    primary_color: str | None = None   # tints the banner fade; None in runs saved before it existed
    sources: list[str] = Field(default_factory=list)
    excluded: list[ExcludedLine] = Field(default_factory=list)
    replaced_drafts: list[ExcludedLine] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    writer_retry: dict[str, Any] = Field(default_factory=dict)
    facts: list[str] = Field(default_factory=list)          # retrieved, verified facts with [Doc, Page X]
    negated_facts: list[str] = Field(default_factory=list)  # facts saying something is NOT offered
    banned_topics: dict[str, list[str]] = Field(default_factory=dict)  # topic -> extra terms ("Team plan")

    @classmethod
    def from_grounding(cls, grounding: Grounding) -> "GroundingSnapshot":
        def lines(items) -> list[ExcludedLine]:
            return [ExcludedLine(where=e.where, text=e.text, reason=e.reason) for e in items]
        return cls(
            copy_mode=grounding.copy_mode,
            claims_enabled=grounding.enabled_claims,
            keyword_only_retrieval=grounding.degraded,
            claims_by_platform={k: list(v.claims) for k, v in grounding.platforms.items()},
            cited_lines_by_platform={k: [CitedLineView(**c) for c in v.cited]
                                     for k, v in grounding.platforms.items()},
            descriptions_by_platform={k: v.description for k, v in grounding.platforms.items()},
            brand_rules_applied=list(grounding.rules.applied),
            accent_color=grounding.rules.accent_color,
            primary_color=grounding.rules.primary_color,
            sources=grounding.sources,
            excluded=lines(grounding.excluded),
            replaced_drafts=lines(grounding.replaced),
            warnings=list(grounding.warnings),
            writer_retry=dict(grounding.retry),
            facts=[f.render() for f in grounding.facts if not f.negated],
            negated_facts=[f.render() for f in grounding.facts if f.negated],
            banned_topics={k: list(v) for k, v in grounding.banned_topics.items()},
        )

    def to_grounding(self) -> Grounding:
        """Back to a Grounding, so the Week 1 copy deck and report writers can be reused."""
        dump = lambda items: [e.model_dump() for e in items]  # noqa: E731
        return Grounding.from_report({
            "claims_enabled": self.claims_enabled,
            "keyword_only_retrieval": self.keyword_only_retrieval,
            "brand_rules_applied": self.brand_rules_applied,
            "accent_color": self.accent_color,
            "primary_color": self.primary_color,
            "descriptions_by_platform": self.descriptions_by_platform,
            "claims_by_platform": self.claims_by_platform,
            "cited_lines_by_platform": {k: dump(v) for k, v in self.cited_lines_by_platform.items()},
            "copy_mode": self.copy_mode,
            "replaced_blueprint_drafts": dump(self.replaced_drafts),
            "excluded_unverified": dump(self.excluded),
            "warnings": self.warnings,
            "writer_retry": self.writer_retry,
        })

    def merged(self, newer: "GroundingSnapshot", platforms: list[str]) -> "GroundingSnapshot":
        """This snapshot with `platforms` replaced by `newer` (a revision of those platforms)."""
        def mine(where: str) -> bool:
            return where.split(" ", 1)[0] in platforms

        def per(old: dict, new: dict) -> dict:
            out = {k: v for k, v in old.items() if k not in platforms}
            out.update({k: v for k, v in new.items() if k in platforms})
            return out

        return self.model_copy(update={
            "copy_mode": newer.copy_mode,
            "claims_enabled": self.claims_enabled or newer.claims_enabled,
            "keyword_only_retrieval": self.keyword_only_retrieval or newer.keyword_only_retrieval,
            "claims_by_platform": per(self.claims_by_platform, newer.claims_by_platform),
            "cited_lines_by_platform": per(self.cited_lines_by_platform, newer.cited_lines_by_platform),
            "descriptions_by_platform": per(self.descriptions_by_platform, newer.descriptions_by_platform),
            "brand_rules_applied": newer.brand_rules_applied or self.brand_rules_applied,
            "accent_color": newer.accent_color or self.accent_color,
            "primary_color": newer.primary_color or self.primary_color,
            "sources": sorted(set(self.sources) | set(newer.sources)),
            "excluded": [e for e in self.excluded if not mine(e.where)]
                        + [e for e in newer.excluded if mine(e.where)],
            "replaced_drafts": [e for e in self.replaced_drafts if not mine(e.where)]
                               + [e for e in newer.replaced_drafts if mine(e.where)],
            "warnings": list(dict.fromkeys(self.warnings + newer.warnings)),
            "writer_retry": newer.writer_retry or self.writer_retry,
            "facts": list(dict.fromkeys(self.facts + newer.facts)),
            "negated_facts": list(dict.fromkeys(self.negated_facts + newer.negated_facts)),
        })


class PlanStep(BaseModel):
    """One step of the Campaign Planner's breakdown of the brief."""
    model_config = _STRICT
    step: str
    agent: NodeName
    detail: str


class CampaignState(BaseModel):
    model_config = _STRICT
    config: RunConfig
    blueprint: CampaignBlueprint | None = None
    plan_steps: list[PlanStep] = Field(default_factory=list)
    research_notes: str = ""
    research_done: bool = False
    # Topic -> why its research section is empty (orchestrator.GAP_*): shown in the UI.
    research_gaps: dict[str, str] = Field(default_factory=dict)
    research_findings: list[ResearchFinding] = Field(default_factory=list)   # what the writer may read
    # Web text left out: lines about our product, and findings the writer may not read (findings.py).
    research_excluded: list[ExcludedLine] = Field(default_factory=list)
    findings_given: Annotated[list[FindingsGiven], operator.add] = Field(default_factory=list)
    # Every search request the research step sent; None = not recorded (research off, older runs).
    searches: list[SearchRecord] | None = None
    grounding: GroundingSnapshot | None = None
    copies: dict[Platform, CitedPlatformCopy] = Field(default_factory=dict)
    banners: dict[Platform, Path] = Field(default_factory=dict)
    banner_logos: dict[Platform, bool] = Field(default_factory=dict)   # logo watermark applied
    deliverables: dict[Platform, PlatformDeliverable] = Field(default_factory=dict)
    budget: dict[str, Any] | None = None                 # allocator output (for the copy deck)
    schedule_csv: Path | None = None
    posting_days: dict[str, list[int]] = Field(default_factory=dict)
    # Post id -> campaign day, for schedule.csv's queue_status ({} in runs saved before it existed).
    post_days: dict[int, int] = Field(default_factory=dict)
    queued_post_ids: list[int] = Field(default_factory=list)
    critiques: dict[Platform, AssetCritique] = Field(default_factory=dict)
    critique_history: Annotated[list[AssetCritique], operator.add] = Field(default_factory=list)
    revision_round: int = Field(default=0, ge=0)
    revise_targets: list[Platform] = Field(default_factory=list)  # set by QA, read by the director
    # The revision_round in which each stage last finished (-1 = not yet). The director
    # compares them with revision_round to decide what is still to do (see graph.decide).
    copy_round: int = Field(default=-1, ge=-1)
    design_round: int = Field(default=-1, ge=-1)
    qa_round: int = Field(default=-1, ge=-1)
    attempts: dict[str, int] = Field(default_factory=dict)       # "node:round" -> failed attempts
    needs_review: list[Platform] = Field(default_factory=list)   # still failing at the end: not queued
    next_node: NodeName | None = None                            # set by the director
    done: bool = False
    errors: Annotated[list[str], operator.add] = Field(default_factory=list)
    warnings: Annotated[list[str], operator.add] = Field(default_factory=list)
    events: Annotated[list[NodeEvent], operator.add] = Field(default_factory=list)
    # Capabilities the critic found implied but unsupported by any fact (e.g. "audio"). Checked
    # deterministically in every later round, and stripped from pain points and image prompts.
    unsupported_terms: list[str] = Field(default_factory=list)
    missing_features: list[str] = Field(default_factory=list)  # requested, not in any brand doc
    notices: list[str] = Field(default_factory=list)  # shown first in the CLI and the deck
    copy_deck: Path | None = None
    kit_zip: Path | None = None
