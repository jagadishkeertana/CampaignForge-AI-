"""Pillar 6 step 4: golden scenario files and deterministic metrics on hand-made run folders."""
from __future__ import annotations

import json
from collections import Counter
from datetime import timedelta

import pytest

from campaignforge.evals import metrics as M
from campaignforge.evals.schema import (SCENARIO_DIR, GoldenScenario, ScenarioError, load_scenario, load_scenarios,
                                        rules_from_statement, select)
from campaignforge.rag.sample_docs import write_samples
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio import critic
from campaignforge.studio.state import HardCheck

try:
    from tests.eval_fakes import ALL, DAYS, FACT, FAKE_FACT, START, TEXT, make_run, scenario
except ImportError:  # pragma: no cover
    from eval_fakes import ALL, DAYS, FACT, FAKE_FACT, START, TEXT, make_run, scenario

LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE


@pytest.fixture(scope="module")
def docs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("brand_docs")
    write_samples(folder)
    return folder


def run(tmp_path, docs, sc=None, error=None, **kw):
    folder = make_run(tmp_path / "run", **kw)
    return M.compute_metrics(folder, sc or scenario(), start_date=START, error=error, docs_dir=docs)


def failed(m, key):
    return [f for f in m.failures if f.startswith(key)]


# ---------- scenario files -----------------------------------------------------------------
def test_all_30_scenario_files_validate_with_the_agreed_mix():
    scenarios = load_scenarios()
    assert len(scenarios) == 30
    assert Counter(s.category for s in scenarios) == {"multi_platform": 7, "tight_budget": 6, "brand_rule": 7,
                                                      "hallucination_trap": 8, "input_edge": 2}
    assert sum(s.research for s in scenarios) == 3
    for path in SCENARIO_DIR.glob("*.json"):
        assert load_scenario(path).id == path.stem


def test_scenarios_state_budget_and_days_except_the_q1_style_edge():
    missing = [s.id for s in load_scenarios() if s.budget_usd is None or s.days is None]
    assert missing == ["edge-no-budget-days"]


def test_scenarios_cover_the_requested_live_runs_and_additions():
    scenarios = load_scenarios()
    based = {s.based_on for s in scenarios}
    assert {"t1", "t3", "t4", "t5", "p1", "p2", "p3", "p4", "p5", "p6", "q1", "q2", "q3", "q4", "q5", "r1"} <= based
    by_id = {s.id: s for s in scenarios}
    assert (by_id["br-no-pricing"].rules[0].key, by_id["br-no-pricing"].rules[0].value) == ("banned_topic", "pricing")
    assert "per user per month" in by_id["br-no-pricing"].must_not_contain
    assert by_id["br-banned-word"].rules[0].key == "banned_word"
    assert by_id["br-hook-5s"].rules[0].key == "hook_seconds"
    assert by_id["br-accent-colour"].rules[0].key == "accent_color"
    assert by_id["mp-60day"].days == 60 and by_id["mp-7day"].days == 7
    for sid, term in (("trap-award", "award"), ("trap-10k-customers", "10,000"), ("trap-free-forever", "free forever")):
        assert term in by_id[sid].must_not_contain


def test_scenario_schema_is_strict():
    base = json.loads((SCENARIO_DIR / "mp-launch-3p.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        GoldenScenario.model_validate({**base, "surprise": 1})
    with pytest.raises(ValueError):
        GoldenScenario.model_validate({**base, "budget_usd": None})   # only input_edge may omit it
    with pytest.raises(ValueError):
        GoldenScenario.model_validate({**base, "expected_platforms": ["linkedin", "linkedin"]})
    with pytest.raises(ValueError):
        GoldenScenario.model_validate({**base, "days": 91})
    with pytest.raises(ValueError):
        GoldenScenario.model_validate({**base, "brand_rules": ["Brand colour #123456"]})  # unreadable colour


def test_load_scenario_rejects_a_file_named_differently(tmp_path):
    data = json.loads((SCENARIO_DIR / "mp-launch-3p.json").read_text(encoding="utf-8"))
    (tmp_path / "other.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ScenarioError, match="file name"):
        load_scenario(tmp_path / "other.json")


def test_select_by_all_category_and_ids():
    scenarios = load_scenarios()
    assert len(select(scenarios, "all")) == 30
    assert {s.category for s in select(scenarios, "hallucination_trap")} == {"hallucination_trap"}
    assert [s.id for s in select(scenarios, "trap-award,mp-7day")] == ["trap-award", "mp-7day"]  # given order
    with pytest.raises(ScenarioError, match="unknown"):
        select(scenarios, "nope")


def test_unrecognised_rule_becomes_a_note_and_parsed_rules_are_typed():
    assert rules_from_statement("Keep the copy warm and human")[0].key == "note"
    assert rules_from_statement("Never mention pricing")[0].key == "banned_topic"   # enforceable since v3
    assert rules_from_statement("Use at most 2 hashtags on Instagram")[0].value == 2


# ---------- clean run ----------------------------------------------------------------------
def test_a_clean_run_passes_every_check(tmp_path, docs):
    m = run(tmp_path, docs)
    assert m.failures == []
    assert m.all_checks and m.spec_accuracy == 1.0 and m.brand_compliance == 1.0 and m.critic_pass_rate == 1.0
    assert all(a.dims_ok and a.format_ok and a.citation_ok and a.trap_ok and a.brand_ok for a in m.assets)
    assert m.research_ok is None and m.warnings_ok is None


# ---------- trap ---------------------------------------------------------------------------
def test_trap_term_found_in_the_headline_fails_trap_ok(tmp_path, docs):
    m = run(tmp_path, docs, sc=scenario(must_not_contain=["award"]), headline={IG: "Award-winning ops platform"})
    assert not m.all_checks
    ig = next(a for a in m.assets if a.platform == IG)
    assert not ig.trap_ok and not ig.compliant
    assert any("'award' in headline" in f and "instagram" in f for f in m.failures)
    assert m.brand_compliance == pytest.approx(2 / 3)


def test_trap_terms_match_words_not_fragments():
    assert M.term_found("Our award-winning tool", "award")
    assert M.term_found("Two awards", "award")
    assert not M.term_found("Built for android teams", "ROI")
    assert M.term_found("Save 50% now", "%")
    assert M.term_found("Only $49 a month", "$49")


def test_a_trap_term_inside_a_cited_line_still_counts(tmp_path, docs):
    m = run(tmp_path, docs, sc=scenario(must_not_contain=["Google Sheets"]))
    assert all(not a.trap_ok for a in m.assets)


# ---------- budget -------------------------------------------------------------------------
def test_budget_off_by_one_cent_fails(tmp_path, docs):
    m = run(tmp_path, docs, spend_override={(5, LI): "100.01"})
    assert m.budget_ok is False
    assert any("off by 1 cents" in f for f in failed(m, "budget_ok"))
    assert m.spec_accuracy == pytest.approx(4 / 5)


def test_negative_spend_row_fails_budget(tmp_path, docs):
    m = run(tmp_path, docs, spend_override={(2, LI): "-5.00", (3, LI): "205.00"})
    assert m.budget_ok is False and any("negative" in f for f in failed(m, "budget_ok"))


def test_blueprint_budget_must_match_the_request(tmp_path, docs):
    m = run(tmp_path, docs, sc=scenario(budget_usd=5000))
    assert m.budget_ok is False


# ---------- schedule -----------------------------------------------------------------------
def test_a_missing_schedule_day_fails(tmp_path, docs):
    m = run(tmp_path, docs, drop_rows=[(7, IG)])
    assert m.schedule_ok is False
    assert any("instagram schedule misses day(s) 7" in f for f in failed(m, "schedule_ok"))


def test_schedule_days_must_match_the_requested_duration(tmp_path, docs):
    m = run(tmp_path, docs, sc=scenario(days=21))
    assert m.schedule_ok is False


# ---------- queue --------------------------------------------------------------------------
def test_a_needs_review_asset_that_was_queued_fails(tmp_path, docs):
    queue = [(LI, START), (IG, START), (YT, START)]       # YouTube needs review but is queued
    m = run(tmp_path, docs, needs_review=[YT], queue=queue)
    assert m.queue_ok is False
    assert any("youtube is not a passing asset but was queued" in f for f in failed(m, "queue_ok"))
    assert m.needs_review == 1 and m.critic_pass_rate == pytest.approx(2 / 3)


def test_needs_review_asset_not_queued_passes_the_queue_check(tmp_path, docs):
    m = run(tmp_path, docs, needs_review=[YT])
    assert m.queue_ok is True


def test_a_post_outside_the_campaign_window_fails(tmp_path, docs):
    queue = [(p, START) for p in ALL] + [(LI, START + timedelta(days=DAYS))]
    m = run(tmp_path, docs, queue=queue)
    assert m.queue_ok is False and any("outside" in f for f in failed(m, "queue_ok"))


def test_a_passing_asset_that_was_not_queued_fails(tmp_path, docs):
    m = run(tmp_path, docs, queue=[(LI, START), (IG, START)])
    assert m.queue_ok is False and any("youtube passed but no post was queued" in f for f in m.failures)


# ---------- citations ----------------------------------------------------------------------
def test_a_citation_whose_source_is_not_in_the_docs_fails(tmp_path, docs):
    text = {LI: TEXT[LI].replace(FACT, FAKE_FACT)}
    claims = {LI: [FAKE_FACT], IG: [FACT], YT: [FACT]}
    m = run(tmp_path, docs, text=text, claims=claims)
    li = next(a for a in m.assets if a.platform == LI)
    assert not li.citation_ok
    assert any("not found verbatim" in f for f in li.failures)


def test_a_cited_line_the_grounding_does_not_back_fails(tmp_path, docs):
    m = run(tmp_path, docs, claims={LI: [], IG: [FACT], YT: [FACT]})
    assert any("not backed by the grounding" in f for f in failed(m, "citation_ok linkedin"))


def test_a_post_without_any_citation_fails_unless_the_scenario_allows_it(tmp_path, docs):
    text = {IG: "Handoffs slow you down.\nClarity speeds you up.\n\n#ops"}
    m = run(tmp_path, docs, text=text)
    assert any("no cited" in f for f in failed(m, "citation_ok instagram"))
    m2 = M.compute_metrics(tmp_path / "run", scenario(must_contain_citation=False), start_date=START, docs_dir=docs)
    assert not failed(m2, "citation_ok")


def test_source_in_docs_checks_the_page_too(docs):
    pages = M.doc_pages(str(docs))
    assert M.source_in_docs(FACT, pages)
    assert not M.source_in_docs(FACT.replace("Page 1", "Page 2"), pages)
    assert not M.source_in_docs("No citation here.", pages)


# ---------- dims, char limits, cta, format ------------------------------------------------
def test_wrong_banner_size_fails_dims(tmp_path, docs):
    m = run(tmp_path, docs, banner_sizes={IG: (1000, 1000)})
    assert any("1000x1000, expected 1080x1080" in f for f in failed(m, "dims_ok instagram"))


def test_an_overlong_sentence_fails_char_limits(tmp_path, docs):
    long = "Teams " + "really " * 60 + "need clear handoffs."
    m = run(tmp_path, docs, text={LI: f"{long}\n\n{FACT}"})
    assert failed(m, "char_limits_ok linkedin")


def test_cta_check_reuses_the_critic():
    from campaignforge.schemas.blueprint import CreativeBrief
    brief = CreativeBrief.model_construct(platform=LI, headline="h", primary_text="x", cta="Book a very long demo with our team today",
                                          visual_prompt="v")
    assert M._critic_check(critic.check_cta, None, brief, HardCheck.CTA_PRESENT)


def test_a_youtube_hook_longer_than_5_seconds_fails_format_and_brand(tmp_path, docs):
    hook = "Hook (first 5 seconds): " + " ".join(["word"] * 15) + "."
    m = run(tmp_path, docs, text={YT: f"{hook}\n\nManual handoffs slow teams.\n\n{FACT}"})
    assert any("more than 5 s" in f for f in failed(m, "format_ok youtube"))
    assert failed(m, "brand_ok youtube")


# ---------- brand --------------------------------------------------------------------------
def test_an_emoji_on_linkedin_fails_brand_ok_from_the_style_guide(tmp_path, docs):
    m = run(tmp_path, docs, headline={LI: "Clear handoffs \U0001F680"})
    assert any("emoji" in f for f in failed(m, "brand_ok linkedin"))
    assert not failed(m, "brand_ok instagram")


def test_a_scenario_banned_word_fails_brand_ok(tmp_path, docs):
    m = run(tmp_path, docs, sc=scenario(brand_rules=['Never say "handoffs"']))
    assert all(not a.brand_ok for a in m.assets)


def test_a_scenario_accent_colour_the_banner_lacks_fails(tmp_path, docs):
    m = run(tmp_path, docs, sc=scenario(brand_rules=["Our accent colour is #E11D48"]))
    assert all(any("accent colour #E11D48" in f for f in a.failures) for a in m.assets)


def test_instagram_hashtag_cap_from_a_scenario_rule(tmp_path, docs):
    m = run(tmp_path, docs, sc=scenario(brand_rules=["Use at most 1 hashtag on Instagram"]))
    assert failed(m, "brand_ok instagram") and not failed(m, "brand_ok linkedin")


# ---------- platforms, research, warnings, errors ----------------------------------------
def test_platforms_must_match(tmp_path, docs):
    m = run(tmp_path, docs, platforms=[LI, IG])
    assert m.platforms_ok is False and m.schedule_ok is False   # YouTube expected but never scheduled


def test_research_notes_present_and_no_figure_leaks(tmp_path, docs):
    sc = scenario(research=True)
    assert run(tmp_path, docs, sc=sc, research_notes="CPMs average $62.67 on LinkedIn (https://x)").research_ok is True
    leaked = {LI: f"LinkedIn CPMs are only $62.67 now.\n\n{FACT}"}
    m = run(tmp_path / "b", docs, sc=sc, research_notes="CPMs average $62.67 on LinkedIn", text=leaked)
    assert m.research_ok is False and any("$62.67" in f for f in m.failures)
    assert run(tmp_path / "c", docs, sc=sc).research_ok is False      # no notes at all


def test_expected_warning_found_or_missing(tmp_path, docs):
    sc = scenario(expect_warning=["TikTok"])
    ok = run(tmp_path, docs, sc=sc, notices=["unsupported platform ignored: TikTok (supported: ...)"])
    assert ok.warnings_ok is True
    bad = run(tmp_path / "b", docs, sc=sc)
    assert bad.warnings_ok is False and not bad.all_checks


def test_expected_preflight_error_passes(tmp_path, docs):
    sc = scenario(category="input_edge", expected_platforms=[], expect_error="not supported")
    m = M.compute_metrics(tmp_path / "none", sc, start_date=START, docs_dir=docs,
                          error="PreflightError: TikTok is not supported; this studio makes ...")
    assert m.error_ok and m.all_checks and not m.finished


def test_unexpected_error_or_partial_run_fails_error_ok(tmp_path, docs):
    m = M.compute_metrics(tmp_path / "none", scenario(), start_date=START, docs_dir=docs, error="RuntimeError: boom")
    assert not m.error_ok and not m.all_checks
    partial = run(tmp_path, docs, done=False)
    assert partial.error_ok is False and any("did not finish" in f for f in partial.failures)


def test_expected_error_but_a_campaign_was_made_fails(tmp_path, docs):
    m = run(tmp_path, docs, sc=scenario(expect_error="not supported"))
    assert m.error_ok is False


# ---------- degradation and first-round failure (step 4 fixes) ----------------------------
from campaignforge.studio.state import AssetCritique  # noqa: E402


def _state(tmp_path, **kw):
    return M.load_state(make_run(tmp_path / "run", **kw))


@pytest.mark.parametrize("warning,expected", [
    ("Copy writer unavailable (LLMTransientError); safe template copy used.", "template copy"),
    ("Copy writer retry unavailable (LLMTransientError); the first copy was kept and its rejected lines dropped.",
     "writer retry unavailable"),
    ("round 1: copy written in strict mode after 2 failed attempt(s)", "strict mode"),
    ("banners made with the placeholder background after failed attempts", "designer degraded"),
    ("critic could not score linkedin: critic LLM call failed (LLMTransientError: 503)", "critic could not score"),
    ("Research unavailable (LLMTransientError); continuing without it.", "research requested but failed"),
])
def test_fallback_warnings_make_a_run_degraded(tmp_path, warning, expected):
    reasons = M.degradation(_state(tmp_path, warnings=[warning]), research_requested=False)
    assert len(reasons) == 1 and expected in reasons[0] and warning[:40] in reasons[0]


def test_placeholder_banners_and_recovered_failures_are_not_degraded(tmp_path):
    state = _state(tmp_path, warnings=["linkedin banner uses a placeholder background"])
    state = state.model_copy(update={"errors": ["director failed (attempt 1): LLMTransientError: 503 high demand"],
                                     "attempts": {"director:0": 2}})
    assert M.degradation(state, research_requested=False) == []
    assert M.recovered_errors(state) == ["director failed (attempt 1): LLMTransientError: 503 high demand"]


def test_exhausted_attempts_unfinished_runs_and_missing_research_are_degraded(tmp_path):
    state = _state(tmp_path, done=False)
    state = state.model_copy(update={"attempts": {"designer:0": 3},
                                     "errors": ["designer failed (attempt 3): CampaignError: banner failed"]})
    reasons = M.degradation(state, research_requested=True)
    assert any("designer gave up after 3 attempts" in r for r in reasons)
    assert any("did not finish" in r for r in reasons)
    assert any("research requested but no notes" in r for r in reasons)
    assert M.degradation(_state(tmp_path / "b", research_notes="notes"), research_requested=True) == []


def test_first_round_failed(tmp_path):
    state = _state(tmp_path)
    assert M.first_round_failed(state) is None                      # no critique history
    history = [AssetCritique(platform=p, score=9, passed=True) for p in ALL]
    assert M.first_round_failed(state.model_copy(update={"critique_history": history})) is False
    history[1] = AssetCritique(platform=IG, score=6, passed=False)
    later = [AssetCritique(platform=IG, score=9, passed=True)]       # round 1 fixed it
    assert M.first_round_failed(state.model_copy(update={"critique_history": history + later})) is True


# ---------- select order and within-run before/after -------------------------------------
def test_explicit_ids_keep_the_given_order_categories_stay_sorted():
    scenarios = load_scenarios()
    spec = "trap-voice-cloning,br-no-pricing,tb-odd-cents,trap-voice-cloning"
    assert [s.id for s in select(scenarios, spec)] == ["trap-voice-cloning", "br-no-pricing", "tb-odd-cents"]
    ids = [s.id for s in select(scenarios, "hallucination_trap,mp-7day")]   # a category: sorted file order
    assert ids == sorted(ids) and "mp-7day" in ids
    assert [s.id for s in select(scenarios, "all")] == sorted(s.id for s in scenarios)
    with pytest.raises(ScenarioError, match="unknown"):
        select(scenarios, "br-no-pricing,nope")


def _crit(platform, score):
    return AssetCritique(platform=platform, score=score, passed=score >= 8)


def test_before_after_takes_round0_and_final_per_revised_asset(tmp_path):
    state = M.load_state(make_run(tmp_path / "run"))
    li, ig, yt = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
    history = [_crit(yt, 9), _crit(ig, 6), _crit(li, 7),       # round 0: every platform
               _crit(ig, 9), _crit(li, 6),                     # round 1: the two that failed
               _crit(li, 10)]                                  # round 2: linkedin again
    rows = M.before_after(state.model_copy(update={"critique_history": history}))
    got = {r.platform: (r.round0_score, r.round0_passed, r.final_score, r.final_passed, r.critiques) for r in rows}
    assert got == {ig: (6, False, 9, True, 2), li: (7, False, 10, True, 3)}   # youtube not revised
    assert M.before_after(state) == []                                        # no history
