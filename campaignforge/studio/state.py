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
from campaignforge.schemas.blueprint import CampaignBlueprint, Platform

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
    """Deterministic critic checks (plan section 3). Any failure caps the score at 5."""
    DIMS = "dims"
    CHAR_LIMIT = "char_limit"
    UNCITED_CLAIM = "uncited_claim"
    BRAND_RULE = "brand_rule"
    BUDGET_MATH = "budget_math"
    CTA_PRESENT = "cta_present"


class RunConfig(BaseModel):
    """Set once by the caller (CLI, API or eval runner)."""
    model_config = _STRICT
    request: str = Field(min_length=1, max_length=2000)
    budget_usd: float | None = Field(default=None, gt=0)
    duration_days: int | None = Field(default=None, ge=1)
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
    sources: list[str] = Field(default_factory=list)
    excluded: list[ExcludedLine] = Field(default_factory=list)
    replaced_drafts: list[ExcludedLine] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    writer_retry: dict[str, Any] = Field(default_factory=dict)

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
            sources=grounding.sources,
            excluded=lines(grounding.excluded),
            replaced_drafts=lines(grounding.replaced),
            warnings=list(grounding.warnings),
            writer_retry=dict(grounding.retry),
        )


class CampaignState(BaseModel):
    model_config = _STRICT
    config: RunConfig
    blueprint: CampaignBlueprint | None = None
    research_notes: str = ""
    grounding: GroundingSnapshot | None = None
    copies: dict[Platform, CitedPlatformCopy] = Field(default_factory=dict)
    banners: dict[Platform, Path] = Field(default_factory=dict)
    schedule_csv: Path | None = None
    queued_post_ids: list[int] = Field(default_factory=list)
    critiques: dict[Platform, AssetCritique] = Field(default_factory=dict)
    revision_round: int = Field(default=0, ge=0)
    revise_targets: list[Platform] = Field(default_factory=list)  # set by QA, read by the director
    next_node: NodeName | None = None                            # set by the director
    errors: Annotated[list[str], operator.add] = Field(default_factory=list)
    events: Annotated[list[NodeEvent], operator.add] = Field(default_factory=list)
    kit_zip: Path | None = None
