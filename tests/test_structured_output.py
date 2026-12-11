import json

import pytest

from campaignforge.blueprint_generator import generate_blueprint
from campaignforge.llm.base import LLMValidationError
from campaignforge.llm.client import LLMClient
from campaignforge.llm.tracker import CostTracker
from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.schemas.blueprint import CampaignBlueprint


class JSONProvider:
    """Returns the next canned text on each call and remembers what it was asked."""

    name = "fake"
    model = "f-1"

    def __init__(self, texts):
        self.texts = texts
        self.calls = []

    def stream(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        text = self.texts[min(len(self.calls) - 1, len(self.texts) - 1)]
        yield StreamChunk(text=text, usage=Usage(prompt_tokens=10, completion_tokens=20))


def test_valid_json_on_first_try_needs_no_repair(valid_blueprint):
    p = JSONProvider([json.dumps(valid_blueprint)])
    result = LLMClient(p).generate_structured("make one", CampaignBlueprint)
    assert isinstance(result.parsed, CampaignBlueprint)
    assert result.repairs == 0 and len(p.calls) == 1
    assert p.calls[0]["response_schema"] == CampaignBlueprint.model_json_schema()


def test_invalid_output_is_repaired_using_the_validation_errors(valid_blueprint):
    bad = json.loads(json.dumps(valid_blueprint))
    bad["channel_split"]["linkedin_pct"] = 80  # totals 135
    p = JSONProvider([json.dumps(bad), json.dumps(valid_blueprint)])
    result = LLMClient(p).generate_structured("make one", CampaignBlueprint)
    assert result.repairs == 1
    repair_prompt = p.calls[1]["prompt"]
    assert "make one" in repair_prompt            # original request is kept
    assert "channel_split" in repair_prompt       # says WHERE it was wrong
    assert "add up to 100" in repair_prompt       # says WHAT was wrong
    assert '"linkedin_pct": 80' in repair_prompt  # shows the bad answer


def test_non_json_output_is_also_repaired(valid_blueprint):
    p = JSONProvider(["Sure! Here you go: not json", json.dumps(valid_blueprint)])
    result = LLMClient(p).generate_structured("x", CampaignBlueprint)
    assert result.repairs == 1


def test_gives_up_after_max_repairs():
    p = JSONProvider(["{}"])
    with pytest.raises(LLMValidationError, match="3 attempts"):
        LLMClient(p).generate_structured("x", CampaignBlueprint, max_repairs=2)
    assert len(p.calls) == 3


def test_zero_repairs_means_single_attempt():
    p = JSONProvider(["{}"])
    with pytest.raises(LLMValidationError):
        LLMClient(p).generate_structured("x", CampaignBlueprint, max_repairs=0)
    assert len(p.calls) == 1


def test_every_attempt_is_tracked_under_the_label(valid_blueprint):
    p = JSONProvider(["{}", json.dumps(valid_blueprint)])
    tracker = CostTracker()
    LLMClient(p, tracker=tracker).generate_structured("x", CampaignBlueprint, label="blueprint")
    s = tracker.summary()
    assert s.calls == 2 and s.by_label["blueprint"].calls == 2


def test_generate_blueprint_sends_system_prompt_and_request(valid_blueprint):
    p = JSONProvider([json.dumps(valid_blueprint)])
    result = generate_blueprint(LLMClient(p), "Launch on LinkedIn only")
    assert "Launch on LinkedIn only" in p.calls[0]["prompt"]
    assert "Do NOT invent" in p.calls[0]["system"]
    assert result.parsed.campaign_name == "Pipeline Clarity Launch"