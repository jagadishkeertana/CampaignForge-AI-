"""Fix 2 and 3 (v3): one set of anchors for critic and judge, the 10-with-a-fix cap, and the
deterministic CTA specificity metric. Fake critic replies only."""
from __future__ import annotations

import pytest

from campaignforge.evals import metrics as M
from campaignforge.evals.judge import JUDGE_SYSTEM
from campaignforge.evals.report import main_rows
from campaignforge.studio.critic import CRITIC_SYSTEM, critique
from campaignforge.studio.rubric import (BRAND_TONE_ANCHOR, CTA_ANCHOR, FIX_SCORE_CAP, STRICTNESS, cap_for_fixes,
                                         cta_level)
from campaignforge.studio.state import RunConfig

try:
    from tests.eval_fakes import START, make_run, record, scenario
    from tests.test_critic import IG, LI, RULES, YT, fake_llm, make_state, reply, rubric
except ImportError:  # pragma: no cover
    from eval_fakes import START, make_run, record, scenario
    from test_critic import IG, LI, RULES, YT, fake_llm, make_state, reply, rubric

FIX = "Change the headline to 'Stop chasing status updates'."


# ---------- one module, both prompts --------------------------------------------------------
@pytest.mark.parametrize("shared", [STRICTNESS, BRAND_TONE_ANCHOR, CTA_ANCHOR])
def test_critic_and_judge_share_the_same_anchor_text(shared):
    assert shared in CRITIC_SYSTEM and shared in JUDGE_SYSTEM


def test_judge_stays_blind_to_the_critic_and_the_fix_rule():
    assert "critic" not in JUDGE_SYSTEM.casefold() and "fix" not in JUDGE_SYSTEM.casefold()
    assert "cannot score 2 on every criterion" in CRITIC_SYSTEM


def test_pass_threshold_is_still_8():
    assert RunConfig(request="x", output_dir=".").pass_score == 8


# ---------- the 10-with-a-fix cap -----------------------------------------------------------
@pytest.mark.parametrize("score, fixes, capped", [
    (10.0, [FIX], 9.0), (10.0, [], 10.0), (10.0, ["  "], 10.0), (9.0, [FIX], 9.0), (7.0, [FIX], 7.0),
])
def test_cap_for_fixes(score, fixes, capped):
    assert cap_for_fixes(score, fixes) == capped and FIX_SCORE_CAP == 9.0


def test_a_perfect_rubric_with_an_llm_fix_scores_9_and_still_passes(tmp_path):
    result = critique(make_state(tmp_path), fake_llm(reply(rubric(LI, 10, fixes=[FIX]), rubric(IG), rubric(YT)))[0],
                      brand_rules=RULES)
    assert result[LI].score == 9.0 and result[LI].passed and result[LI].fixes == [FIX]


def test_a_perfect_rubric_without_fixes_keeps_10(tmp_path):
    result = critique(make_state(tmp_path), fake_llm(reply(rubric(LI), rubric(IG), rubric(YT)))[0], brand_rules=RULES)
    assert result[LI].score == 10.0 and result[LI].fixes == []


def test_the_cap_never_lifts_a_low_score_or_a_hard_failure(tmp_path):
    state = make_state(tmp_path, banner_sizes={LI: (100, 100)})
    result = critique(state, fake_llm(reply(rubric(LI, 10, fixes=[FIX]), rubric(IG, 7, fixes=[FIX]), rubric(YT)))[0],
                      brand_rules=RULES)
    assert result[LI].score == 5.0 and not result[LI].passed         # hard-failure cap still wins
    assert result[IG].score == 7.0 and not result[IG].passed


# ---------- CTA specificity -----------------------------------------------------------------
@pytest.mark.parametrize("cta, level", [
    ("Book a 15-minute workflow demo", 2), ("Get the approval checklist", 2), ("Start the 14-day free trial", 2),
    ("See Zentrova Flow in action", 2),
    ("Book a demo", 1), ("Learn more", 1), ("Get started", 1), ("Sign up today", 1), ("Contact us", 1),
    ("Learn more about our solution", 1), ("Discover more", 1),
    ("Click here", 0), ("Tap here now", 0), ("", 0), (None, 0), ("Zentrova Flow", 0),
])
def test_cta_level(cta, level):
    assert cta_level(cta) == level


def test_cta_specificity_metric_is_reported_per_run_and_never_fails_a_run(tmp_path, tmp_path_factory):
    from campaignforge.rag.sample_docs import write_samples
    docs = tmp_path_factory.mktemp("docs")
    write_samples(docs)
    m = M.compute_metrics(make_run(tmp_path / "run"), scenario(), start_date=START, docs_dir=docs)
    assert [a.cta_level for a in m.assets] == [1, 1, 1]          # fixture CTA "Book a demo"
    assert m.cta_specificity == 0.0 and m.all_checks


def test_report_has_deterministic_and_judge_cta_rows():
    rows = {name: s for name, s, _ in main_rows([record("s1", judge=7.0)], set())}
    assert "CTA specificity (deterministic, specific CTAs)" in rows and "CTA strength /2 (judge)" in rows


def test_old_records_without_cta_level_still_load():
    old = record("s1").model_dump()
    for a in old["metrics"]["assets"]:
        a.pop("cta_level", None)
    old["metrics"].pop("cta_specificity", None)
    assert type(record("s1")).model_validate(old).metrics.cta_specificity is None
