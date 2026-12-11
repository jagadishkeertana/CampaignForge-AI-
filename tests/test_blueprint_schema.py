import pytest
from pydantic import ValidationError

from campaignforge.schemas.blueprint import CampaignBlueprint, Platform


def test_valid_blueprint_parses(valid_blueprint):
    bp = CampaignBlueprint.model_validate(valid_blueprint)
    assert bp.channel_split.linkedin_pct == 45
    assert len(bp.creative_briefs) == 3


def test_channel_split_must_total_100(valid_blueprint):
    valid_blueprint["channel_split"]["linkedin_pct"] = 50
    with pytest.raises(ValidationError, match="add up to 100"):
        CampaignBlueprint.model_validate(valid_blueprint)


def test_linkedin_only_campaign_needs_exactly_one_brief(valid_blueprint):
    valid_blueprint["channel_split"] = {"youtube_pct": 0, "instagram_pct": 0, "linkedin_pct": 100}
    valid_blueprint["creative_briefs"] = [valid_blueprint["creative_briefs"][0]]
    bp = CampaignBlueprint.model_validate(valid_blueprint)
    assert [b.platform for b in bp.creative_briefs] == [Platform.LINKEDIN]


def test_brief_for_unfunded_platform_is_rejected(valid_blueprint):
    valid_blueprint["channel_split"] = {"youtube_pct": 0, "instagram_pct": 40, "linkedin_pct": 60}
    with pytest.raises(ValidationError, match="exactly the platforms"):
        CampaignBlueprint.model_validate(valid_blueprint)  # still has a youtube brief


def test_missing_brief_for_funded_platform_is_rejected(valid_blueprint):
    valid_blueprint["creative_briefs"] = valid_blueprint["creative_briefs"][:2]
    with pytest.raises(ValidationError, match="exactly the platforms"):
        CampaignBlueprint.model_validate(valid_blueprint)


def test_duplicate_platform_briefs_are_rejected(valid_blueprint):
    valid_blueprint["creative_briefs"][1] = dict(valid_blueprint["creative_briefs"][0])
    with pytest.raises(ValidationError, match="at most one brief"):
        CampaignBlueprint.model_validate(valid_blueprint)


def test_unknown_platform_is_rejected(valid_blueprint):
    valid_blueprint["creative_briefs"][0]["platform"] = "tiktok"
    with pytest.raises(ValidationError):
        CampaignBlueprint.model_validate(valid_blueprint)


def test_extra_fields_are_forbidden(valid_blueprint):
    valid_blueprint["surprise"] = "x"
    with pytest.raises(ValidationError, match="surprise"):
        CampaignBlueprint.model_validate(valid_blueprint)


def test_headline_length_limit(valid_blueprint):
    valid_blueprint["creative_briefs"][0]["headline"] = "x" * 81
    with pytest.raises(ValidationError):
        CampaignBlueprint.model_validate(valid_blueprint)


@pytest.mark.parametrize("budget", [0, -5])
def test_budget_must_be_positive(valid_blueprint, budget):
    valid_blueprint["total_budget_usd"] = budget
    with pytest.raises(ValidationError):
        CampaignBlueprint.model_validate(valid_blueprint)


def test_aspect_ratio_and_size_are_derived_from_platform(valid_blueprint):
    bp = CampaignBlueprint.model_validate(valid_blueprint)
    specs = {b.platform: (b.aspect_ratio, b.width_px, b.height_px) for b in bp.creative_briefs}
    assert specs[Platform.LINKEDIN] == ("1.91:1", 1200, 628)
    assert specs[Platform.INSTAGRAM] == ("1:1", 1080, 1080)
    assert specs[Platform.YOUTUBE] == ("16:9", 1280, 720)


def test_json_schema_hides_derived_fields_forbids_extras_and_has_descriptions():
    schema = CampaignBlueprint.model_json_schema()
    brief = schema["$defs"]["CreativeBrief"]
    assert "aspect_ratio" not in brief["properties"]
    assert brief["additionalProperties"] is False
    assert "BACKGROUND IMAGE" in brief["properties"]["visual_prompt"]["description"]


def test_dump_includes_derived_fields_and_round_trips(valid_blueprint):
    bp = CampaignBlueprint.model_validate(valid_blueprint)
    dumped = bp.model_dump(mode="json")
    assert dumped["creative_briefs"][0]["aspect_ratio"] == "1.91:1"
    assert CampaignBlueprint.model_validate(dumped) == bp