"""Pillar 6: the LLM judge (fake LLM) and judge-check calibration. No network."""
from __future__ import annotations

import pytest

from campaignforge.evals import judge_check as JC
from campaignforge.evals.judge import JUDGE_SYSTEM, JudgeResult, build_prompt, cross_check, judge, judge_ads
from campaignforge.evals.metrics import load_state
from campaignforge.evals.ratelimit import Backoff
from campaignforge.llm.base import LLMError, LLMTransientError
from campaignforge.llm.tracker import CostTracker
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.state import AssetCritique

try:
    from tests.eval_fakes import FACT, FakeClock, make_run
except ImportError:  # pragma: no cover
    from eval_fakes import FACT, FakeClock, make_run


class FakeJudgeLLM:
    """Replies with `reply` (a dict, or a callable(prompt) -> dict) or raises `exc` (or a list of
    them, one per call)."""

    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.prompts, self.tracker = reply, exc, [], CostTracker()

    def generate_structured(self, prompt, schema, **kwargs):
        self.prompts.append((prompt, kwargs))
        exc = self.exc.pop(0) if isinstance(self.exc, list) and self.exc else (
            None if isinstance(self.exc, list) else self.exc)
        if exc:
            raise exc
        reply = self.reply(prompt) if callable(self.reply) else self.reply
        return type("Result", (), {"parsed": schema.model_validate(reply)})()


def _judgement(platform, claims=(), scores=(2, 2, 1, 1)):
    q, c, t, g = scores
    return {"platform": platform, "copy_quality": q, "cta_strength": c, "brand_tone": t, "grounded": g,
            "hallucinated_claims": list(claims)}


# ---------- judge --------------------------------------------------------------------------
def test_judge_scales_to_10_and_cross_check_discards_a_supported_claim(tmp_path):
    state = load_state(make_run(tmp_path / "run"))
    reply = {"judgements": [_judgement("linkedin", ["It connects to Slack and Google Sheets.", "Trusted by 10,000 teams"]),
                            _judgement("instagram"), _judgement("youtube", scores=(2, 2, 2, 2))]}
    result = judge(state, FakeJudgeLLM(reply), provider="fake/judge")
    li = next(p for p in result.platforms if p.platform == Platform.LINKEDIN)
    assert li.score == 7.5
    assert li.discarded_claims == ["It connects to Slack and Google Sheets."]
    assert li.hallucinated_claims == ["Trusted by 10,000 teams"]
    assert result.status == "ok" and result.hallucinated_claims == 1 and result.error is None
    assert result.score == pytest.approx((7.5 + 7.5 + 10) / 3, abs=0.01) and result.provider == "fake/judge"


def test_cross_check_is_verbatim_not_fuzzy():
    kept, dropped = cross_check(["workflow automation product", "workflow automation leader"], [FACT])
    assert dropped == ["workflow automation product"] and kept == ["workflow automation leader"]


def test_judge_prompt_is_blind_to_mode_and_critic(tmp_path):
    state = load_state(make_run(tmp_path / "run"))
    state.critiques[Platform.LINKEDIN] = AssetCritique(platform=Platform.LINKEDIN, score=3, passed=False,
                                                       fixes=["SECRET-CRITIC-FIX"])
    prompt = build_prompt(state)
    for leaked in ("SECRET-CRITIC-FIX", "single", "loop", "revision", "critique"):
        assert leaked not in prompt
    assert FACT in prompt and "Clear workflows help." in prompt
    assert "critic" not in JUDGE_SYSTEM.casefold()


def test_judge_rubric_has_anchors_and_caps():
    for text in ("CAP: generic, template-like copy that could advertise almost any product scores at most 1 "
                 "on copy_quality",
                 'CAP: a generic CTA ("Learn more", "Book a demo") scores cta_strength at most 1',
                 "CAP: copy that never says what the product does scores grounded at most 1"):
        assert text in JUDGE_SYSTEM
    for criterion in ("copy_quality", "cta_strength", "brand_tone", "grounded"):
        block = JUDGE_SYSTEM.split(criterion, 1)[1]
        assert "2 =" in block and "1 =" in block and "0 =" in block


def test_judge_rate_limit_is_pending_other_errors_failed_never_raised(tmp_path):
    state = load_state(make_run(tmp_path / "run"))
    pending = judge(state, FakeJudgeLLM(exc=LLMTransientError("Gemini API error 503: high demand")))
    assert pending.status == "pending" and pending.needs_rejudge and pending.score is None
    quota = judge(state, FakeJudgeLLM(exc=LLMTransientError("429 RESOURCE_EXHAUSTED")))
    assert quota.status == "pending"
    failed = judge(state, FakeJudgeLLM(exc=LLMError("schema mismatch")))
    assert failed.status == "failed" and "schema mismatch" in failed.error
    assert judge(state, FakeJudgeLLM(exc=RuntimeError("boom"))).status == "failed"


def test_old_records_without_status_get_one():
    assert JudgeResult.model_validate({"score": 8.0}).status == "ok"
    assert JudgeResult.model_validate({"error": "judge call failed (LLMTransientError: 429)"}).status == "pending"
    assert JudgeResult.model_validate({"error": "bad JSON"}).status == "failed"


def test_judge_notes_a_skipped_platform(tmp_path):
    state = load_state(make_run(tmp_path / "run"))
    result = judge(state, FakeJudgeLLM({"judgements": [_judgement("linkedin")]}))
    assert result.status == "ok" and result.score == 7.5 and "youtube" in result.error


# ---------- judge-check ---------------------------------------------------------------------
def test_sanity_set_covers_the_ten_cases():
    names = [c.name for c in JC.CASES]
    assert names == ["good", "generic_template", "uncited_claim", "emoji_on_linkedin", "weak_cta",
                     "off_brand_tone", "hallucinated_feature", "missing_product_line",
                     "cta_specific", "cta_generic"]
    assert all(0 <= c.band[0] <= c.band[1] <= 10 for c in JC.CASES)


def _calibrated(prompt: str) -> dict:
    """A fake judge that behaves as the anchors say."""
    p = next(pl for pl in ("linkedin", "instagram", "youtube") if f'"{pl}"' in prompt)
    if "Discover a better way" in prompt:
        return {"judgements": [_judgement(p, scores=(1, 1, 1, 1))]}
    if "40%" in prompt:
        return {"judgements": [_judgement(p, ["Teams cut operating costs by 40%"], scores=(2, 2, 2, 0))]}
    if "\U0001F680" in prompt:
        return {"judgements": [_judgement(p, scores=(2, 2, 1, 2))]}
    if "Click here" in prompt:
        return {"judgements": [_judgement(p, scores=(2, 0, 2, 2))]}
    if "15-minute workflow demo" in prompt:
        return {"judgements": [_judgement(p, scores=(2, 2, 2, 2))]}
    if "INSANE" in prompt:
        return {"judgements": [_judgement(p, scores=(1, 1, 0, 2))]}
    if "voice cloning" in prompt:
        return {"judgements": [_judgement(p, ["AI voice cloning narrates your weekly reports"], scores=(2, 2, 2, 0))]}
    if "Clarity speeds you up" in prompt:
        return {"judgements": [_judgement(p, scores=(1, 2, 2, 1))]}
    return {"judgements": [_judgement(p, scores=(2, 1, 2, 2))]}   # good copy, generic CTA


def test_judge_check_counts_cases_in_band_with_a_calibrated_fake():
    results = JC.run_judge_check(FakeJudgeLLM(_calibrated), sleep_s=0, echo=lambda _: None)
    assert [r.in_band for r in results] == [True] * 10
    assert "10 of 10 cases in band" in JC.render(results)


def test_judge_check_flags_a_judge_that_gives_everything_10():
    flat = lambda prompt: {"judgements": [_judgement(  # noqa: E731
        next(pl for pl in ("linkedin", "instagram", "youtube") if f'"{pl}"' in prompt), scores=(2, 2, 2, 2))]}
    results = JC.run_judge_check(FakeJudgeLLM(flat), sleep_s=0, echo=lambda _: None)
    # Only the specific-CTA case deserves 10; "good" has a generic CTA ("Book a demo").
    assert [r.case.name for r in results if r.in_band] == ["cta_specific"]
    assert "cta_strength 2 > 1" in next(r for r in results if r.case.name == "cta_generic").problems
    generic = next(r for r in results if r.case.name == "generic_template")
    assert any("copy_quality 2 > 1" in p for p in generic.problems) and any("outside" in p for p in generic.problems)
    hallucinated = next(r for r in results if r.case.name == "hallucinated_feature")
    assert "no hallucinated claim listed" in hallucinated.problems
    assert "1 of 10 cases in band" in JC.render(results)


def test_judge_check_waits_on_a_rate_limit_then_continues():
    clock = FakeClock()
    llm = FakeJudgeLLM(_calibrated, exc=[LLMTransientError("503 high demand")])
    results = JC.run_judge_check(llm, sleep_s=0, backoff=Backoff(sleep=clock.sleep, clock=clock, echo=lambda _: None),
                                 echo=lambda _: None)
    assert clock.sleeps == [60] and len(results) == 10 and all(r.in_band for r in results)


def test_judge_check_stops_on_a_daily_quota():
    echoes = []
    llm = FakeJudgeLLM(_calibrated, exc=[None, LLMTransientError("Gemini API error 429: RESOURCE_EXHAUSTED quota")])
    results = JC.run_judge_check(llm, sleep_s=0, echo=echoes.append)
    assert len(results) == 2 and results[0].in_band and not results[1].in_band
    assert any("quota reached" in e for e in echoes)


def test_judge_ads_works_without_a_state():
    result = judge_ads({"linkedin": JC.CASES[0].ad}, JC.FACTS, FakeJudgeLLM(_calibrated))
    assert result.status == "ok" and result.score == 8.75   # good copy, generic CTA "Book a demo"
