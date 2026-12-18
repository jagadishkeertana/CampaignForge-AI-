"""Pillar 6 Phase B, fault injection (b): garbage LLM output, offline.

Invalid JSON, wrong schema, extra fields, empty, truncated, a budget split that does not sum to
100, and critic scores out of range, fed through the real LLMClient repair loop and the studio
graph. Every case must end with a clear error or a flagged asset, never a silent success.
"""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from campaignforge.evals.metrics import degradation
from campaignforge.evals.run import LiveExecutor, run_suite
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.studio import cli as studio_cli
from campaignforge.studio.critic import CritiqueReply
from campaignforge.studio.graph import MAX_ATTEMPTS

try:
    from tests.conftest import VALID_BLUEPRINT
    from tests.eval_fakes import FakeClock, scenario
    from tests.fault_fakes import REQUEST, ScriptedProvider, blueprint_json, build_brand, patch_live, run
except ImportError:  # pragma: no cover
    from conftest import VALID_BLUEPRINT
    from eval_fakes import FakeClock, scenario
    from fault_fakes import REQUEST, ScriptedProvider, blueprint_json, build_brand, patch_live, run

BAD_SPLIT = {"youtube_pct": 50, "instagram_pct": 30, "linkedin_pct": 10}
GARBAGE_BLUEPRINTS = {
    "invalid_json": "Sure! Here is your campaign: {campaign_name: Zentrova",
    "wrong_schema": json.dumps({"campaign": "Zentrova Flow launch", "platforms": ["linkedin"], "budget": 4000}),
    "extra_fields": blueprint_json(discount_code="SAVE50"),
    "truncated_json": blueprint_json()[:180],
    "split_not_100": blueprint_json(channel_split=BAD_SPLIT),
}


def rubric_row(platform="linkedin", **over):
    row = {"platform": platform, "brand_tone": 2, "platform_fit": 2, "visual_text_alignment": 2,
           "cta_strength": 2, "audience_relevance": 2, "fixes": []}
    row.update(over)
    return row


GARBAGE_CRITIC = {
    "score_above_range": json.dumps({"critiques": [rubric_row(p, brand_tone=5) for p in ("linkedin", "instagram", "youtube")]}),
    "score_below_range": json.dumps({"critiques": [rubric_row(p, cta_strength=-1) for p in ("linkedin", "instagram", "youtube")]}),
    "extra_field": json.dumps({"critiques": [rubric_row(p, overall=10) for p in ("linkedin", "instagram", "youtube")]}),
    "truncated_json": json.dumps({"critiques": [rubric_row()]})[:40],
    "empty_string": "",
}


@pytest.fixture(scope="module")
def brand(tmp_path_factory):
    return build_brand(tmp_path_factory.mktemp("brand"))


# ---------- the schema itself ------------------------------------------------------------
def test_strict_blueprint_rejects_an_extra_field():
    with pytest.raises(ValidationError) as err:
        CampaignBlueprint.model_validate({**VALID_BLUEPRINT, "discount_code": "SAVE50"})
    assert err.value.errors()[0]["type"] == "extra_forbidden"


def test_budget_split_not_summing_to_100_names_the_total():
    with pytest.raises(ValidationError, match="must add up to 100, got 90"):
        CampaignBlueprint.model_validate({**VALID_BLUEPRINT, "channel_split": BAD_SPLIT})


@pytest.mark.parametrize("score", [-1, 3])
def test_critic_schema_rejects_scores_out_of_range(score):
    with pytest.raises(ValidationError):
        CritiqueReply.model_validate({"critiques": [rubric_row(brand_tone=score)]})


# ---------- garbage blueprints through the studio ----------------------------------------
@pytest.mark.parametrize("kind", sorted(GARBAGE_BLUEPRINTS))
def test_garbage_blueprint_is_repaired_twice_then_stops_without_a_retry_storm(tmp_path, brand, kind):
    provider = ScriptedProvider(blueprint=[GARBAGE_BLUEPRINTS[kind]] * 20)
    state, out = run(tmp_path, brand, provider)
    assert provider.calls["blueprint"] == 3                     # first try + 2 repairs, no graph retry
    assert provider.calls["writer"] == provider.calls["critic"] == 0
    assert state.blueprint is None and not state.done and state.queued_post_ids == []
    [error] = state.errors
    assert "not retried" in error and "Model output still invalid after 3 attempts" in error
    assert "the run did not finish (partial kit)" in degradation(state, False)


@pytest.mark.parametrize("kind", ["extra_fields", "split_not_100", "truncated_json"])
def test_one_garbage_blueprint_then_a_valid_repair_recovers(tmp_path, brand, kind):
    provider = ScriptedProvider(blueprint=[GARBAGE_BLUEPRINTS[kind]])
    state, _ = run(tmp_path, brand, provider)
    assert provider.calls["blueprint"] == 2 and state.done and state.errors == []
    split = state.blueprint.channel_split
    assert abs(split.youtube_pct + split.instagram_pct + split.linkedin_pct - 100) <= 0.01
    assert "discount_code" not in state.blueprint.model_dump_json()


def test_empty_blueprint_reply_is_a_clear_error_with_bounded_calls(tmp_path, brand):
    provider = ScriptedProvider(blueprint=[""] * 20)
    state, _ = run(tmp_path, brand, provider)
    assert provider.calls["blueprint"] <= MAX_ATTEMPTS and state.blueprint is None
    assert all("Model returned no text" in e for e in state.errors)


def test_garbage_blueprint_studio_cli_exits_1_without_traceback(tmp_path, brand, monkeypatch, capsys):
    docs, index = brand
    patch_live(monkeypatch, ScriptedProvider(blueprint=[GARBAGE_BLUEPRINTS["invalid_json"]] * 20))
    code = studio_cli.main(["run", "--no-research", "--no-memory", "--docs", str(docs), "--rag-index", str(index),
                            "--output-dir", str(tmp_path / "cli"), "--start-date", "2030-01-02", REQUEST])
    text = capsys.readouterr()
    assert code == 1 and "ERROR: director failed" in text.out and "still invalid" in text.out
    assert "Traceback" not in text.out + text.err and "Posts queued for your approval: 0" in text.out


# ---------- garbage from the copy writer -------------------------------------------------
@pytest.mark.parametrize("reply", ["not json", "", json.dumps({"copies": [{"platform": "linkedin"}]})])
def test_garbage_writer_falls_back_to_template_copy_and_the_run_is_degraded(tmp_path, brand, reply):
    provider = ScriptedProvider(writer=[reply] * 10)
    state, _ = run(tmp_path, brand, provider)
    assert state.done
    assert any("Copy writer unavailable" in w for w in state.warnings)
    assert any(r.startswith("template copy") for r in degradation(state, False))


# ---------- garbage from the critic ------------------------------------------------------
@pytest.mark.parametrize("kind", sorted(GARBAGE_CRITIC))
def test_garbage_critic_reply_flags_every_asset_and_queues_nothing(tmp_path, brand, kind):
    provider = ScriptedProvider(critic=[GARBAGE_CRITIC[kind]] * 10)
    state, _ = run(tmp_path, brand, provider)
    assert state.done and state.queued_post_ids == [] and len(state.needs_review) == 3
    assert all(c.error and not c.passed and c.score == 0 for c in state.critiques.values())
    assert state.revision_round == 0                            # an unscored asset is not "revised"
    assert provider.calls["critic"] <= 2                        # one try + one repair
    assert any(r.startswith("critic could not score") for r in degradation(state, False))


def test_garbage_critic_through_the_runner_is_degraded_not_ok(tmp_path, brand, monkeypatch):
    docs, index = brand
    patch_live(monkeypatch, ScriptedProvider(critic=[GARBAGE_CRITIC["score_above_range"]] * 10))
    ex = LiveExecutor(judge_enabled=False, docs_dir=docs, rag_index=index, echo=lambda s: None)
    clock = FakeClock()
    run_suite([scenario()], ["single"], 1, tmp_path / "eval", ex, sleep_s=0, sleep=clock.sleep, clock=clock,
              echo=lambda s: None)
    [rec] = [json.loads(line) for line in (tmp_path / "eval" / "results.jsonl").read_text("utf-8").splitlines()]
    assert rec["status"] == "degraded" and rec["judge"] is None and clock.sleeps == []
    assert rec["metrics"]["critic_pass_rate"] == 0.0
