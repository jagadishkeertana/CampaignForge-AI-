"""Strict schema for the campaign blueprint: what the LLM must return from a raw request."""
from enum import StrEnum
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)


class Platform(StrEnum):
    LINKEDIN = "linkedin"
    INSTAGRAM = "instagram"
    YOUTUBE = "youtube"


class Objective(StrEnum):
    LEAD_GENERATION = "lead_generation"
    BRAND_AWARENESS = "brand_awareness"
    PRODUCT_LAUNCH = "product_launch"
    ENGAGEMENT = "engagement"
    WEBSITE_TRAFFIC = "website_traffic"


# Single source of truth for banner specs: platform -> (aspect ratio, width px, height px)
PLATFORM_SPECS: dict[Platform, tuple[str, int, int]] = {
    Platform.LINKEDIN: ("1.91:1", 1200, 628),
    Platform.INSTAGRAM: ("1:1", 1080, 1080),
    Platform.YOUTUBE: ("16:9", 1280, 720),
}

_STRICT = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TargetAudience(BaseModel):
    model_config = _STRICT

    persona: str = Field(
        min_length=3, max_length=200,
        description="Job titles or roles of the ideal customer, e.g. 'RevOps leaders'.",
    )
    industry: str = Field(min_length=2, max_length=100, description="Industry or vertical.")
    company_size: str = Field(
        min_length=2, max_length=100, description="Typical company size, e.g. '50-500 employees'."
    )
    pain_points: list[str] = Field(
        min_length=1, max_length=5,
        description="Problems this audience has that the product addresses.",
    )


class ChannelSplit(BaseModel):
    model_config = _STRICT

    youtube_pct: float = Field(ge=0, le=100, description="Percent of budget for YouTube.")
    instagram_pct: float = Field(ge=0, le=100, description="Percent of budget for Instagram.")
    linkedin_pct: float = Field(ge=0, le=100, description="Percent of budget for LinkedIn.")

    @model_validator(mode="after")
    def _must_total_100(self) -> "ChannelSplit":
        total = self.youtube_pct + self.instagram_pct + self.linkedin_pct
        if abs(total - 100) > 0.01:
            raise ValueError(f"channel percentages must add up to 100, got {total:g}")
        return self

    def pct_for(self, platform: Platform) -> float:
        return {
            Platform.YOUTUBE: self.youtube_pct,
            Platform.INSTAGRAM: self.instagram_pct,
            Platform.LINKEDIN: self.linkedin_pct,
        }[platform]

    def active_platforms(self) -> set[Platform]:
        return {p for p in Platform if self.pct_for(p) > 0}


_DERIVED_BRIEF_KEYS = {"aspect_ratio", "width_px", "height_px"}


class CreativeBrief(BaseModel):
    model_config = _STRICT

    platform: Platform
    headline: str = Field(
        min_length=3, max_length=80,
        description="Short banner headline (it will be overlaid on the image).",
    )
    primary_text: str = Field(
        min_length=10, max_length=3000, description="Main post or ad copy for this platform."
    )
    cta: str = Field(
        min_length=2, max_length=30, description="Call-to-action button text, e.g. 'Book a demo'."
    )
    visual_prompt: str = Field(
        min_length=10, max_length=600,
        description=(
            "Describes the BACKGROUND IMAGE only. Must not ask for any text, words, "
            "letters or logos in the image: those are added later by code."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _ignore_derived_keys(cls, data: Any) -> Any:
        # Lets a dumped blueprint (which includes derived fields) be loaded back in.
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in _DERIVED_BRIEF_KEYS}
        return data

    # Derived by code from the platform, so the LLM can never get them wrong.
    @computed_field  # type: ignore[prop-decorator]
    @property
    def aspect_ratio(self) -> str:
        return PLATFORM_SPECS[self.platform][0]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def width_px(self) -> int:
        return PLATFORM_SPECS[self.platform][1]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def height_px(self) -> int:
        return PLATFORM_SPECS[self.platform][2]


class CampaignBlueprint(BaseModel):
    model_config = _STRICT

    campaign_name: str = Field(min_length=3, max_length=100)
    objective: Objective
    duration_days: int = Field(ge=1, le=90)
    total_budget_usd: float = Field(gt=0, description="Total campaign budget in US dollars.")
    target_audience: TargetAudience
    channel_split: ChannelSplit
    creative_briefs: list[CreativeBrief] = Field(
        min_length=1, max_length=3,
        description="Exactly one brief for each platform whose budget percent is above 0.",
    )
    assumptions: list[str] = Field(
        max_length=6,
        description=(
            "Anything not stated in the request that you had to assume "
            "(budget, duration, audience, ...). Empty list if nothing was assumed."
        ),
    )
    # Phase C fix 8b. The model's reading of the request; code checks the quote against the
    # request (tools/budget.detect_split) and never trusts split_stated alone.
    split_stated: bool = Field(
        default=False,
        description=(
            "true only if the user states how to divide the budget between platforms "
            "(percentages, or which platform gets most of it); false for a neutral request."
        ),
    )
    split_quote: str = Field(
        default="", max_length=400,
        description=(
            "The request's exact words that state the budget split, copied unchanged; "
            "empty when split_stated is false."
        ),
    )

    @model_validator(mode="after")
    def _briefs_match_funded_platforms(self) -> "CampaignBlueprint":
        platforms = [b.platform for b in self.creative_briefs]
        if len(platforms) != len(set(platforms)):
            raise ValueError("creative_briefs must have at most one brief per platform")
        funded = self.channel_split.active_platforms()
        if set(platforms) != funded:
            raise ValueError(
                "creative_briefs must cover exactly the platforms with budget above 0: "
                f"expected {sorted(p.value for p in funded)}, "
                f"got {sorted(p.value for p in platforms)}"
            )
        return self