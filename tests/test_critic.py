"""Week 2 step 2: studio/critic.py. Fake LLM only; no network."""
from __future__ import annotations

import copy
import json

import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from campaignforge.llm.base import LLMError
from campaignforge.llm.client import LLMClient
from campaignforge.llm.types import StreamChunk, Usage
from campaignforge.memory.rules import BrandRule
from campaignforge.rag.cited_copy import CopyChecker
from campaignforge.rag.pipeline import SAFE_DESCRIPTION
from campaignforge.schemas.blueprint import PLATFORM_SPECS, CampaignBlueprint, Platform
from campaignforge.studio import critic as critic_mod
from campaignforge.studio import limits as limits_mod
from campaignforge.studio.critic import critique, run_hard_checks
from campaignforge.studio.state import (AssetCritique, CampaignState, CitedLineView, ExcludedLine,
                                        GroundingSnapshot, HardCheck, RunConfig)
from tests.conftest import VALID_BLUEPRINT

ACCENT = "#3B82F6"
LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE


# ---------- fakes and builders -------------------------------------------------------------
class FakeProvider:
    """Returns the next canned text on each call (the last one repeats) and records prompts."""
    name, model = "fake", "fake-1"

    def __init__(self, texts):
        self.texts, self.calls = list(texts), []

    def stream(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        yield StreamChunk(text=self.texts[min(len(self.calls), len(self.texts)) - 1],
                          usage=Usage(prompt_tokens=10, completion_tokens=20))


class BrokenProvider:
    name, model = "fake", "fake-1"

    def stream(self, prompt, **kwargs):
        raise LLMError("quota exhausted")
        yield  # pragma: no cover


def rubric(platform, total=10, fixes=(), **scores):
    keys = ["brand_tone", "platform_fit", "visual_text_alignment", "cta_strength", "audience_relevance"]
    row = {k: 2 for k in keys}
    left = 10 - total  # take points off from the last criterion backwards
    for k in reversed(keys):
        take = min(2, left)
        row[k] -= take
        left -= take
    row.update(scores)
    return {"platform": platform.value, **row, "fixes": list(fixes)}


def reply(*rows):
    return json.dumps({"critiques": list(rows)})


def all_pass_reply():
    return reply(rubric(LI), rubric(IG), rubric(YT))


def fake_llm(*texts):
    provider = FakeProvider(texts)
    return LLMClient(provider, max_retries=0, sleep=lambda s: None), provider


def make_banner(path, size, accent=ACCENT):
    image = Image.new("RGB", size, (15, 23, 42))
    if accent:
        rgb = tuple(int(accent[i:i + 2], 16) for i in (1, 3, 5))
        ImageDraw.Draw(image).rectangle((20, 20, 79, 79), fill=rgb)  # 3600 px "CTA badge"
    image.save(path)
    return path


def write_schedule(path, rows):
    lines = ["day,platform,spend_usd"] + [f"1,{p},{s}" for p, s in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


GOOD_SPEND = [("linkedin", "5400.00"), ("instagram", "3600.00"), ("youtube", "3000.00")]  # 45/30/25 of 12000


def make_state(tmp_path, *, briefs=None, banner_sizes=None, spend=GOOD_SPEND, grounding=None,
               pass_score=8.0, accent=ACCENT, blueprint=None):
    data = copy.deepcopy(blueprint or VALID_BLUEPRINT)
    data["creative_briefs"][2]["primary_text"] = (
        "Hook (first 5 seconds): Are your forecasts a guess?\n"
        "Open with a question about missed forecasts, then show the fix.")
    for brief in data["creative_briefs"]:
        brief.update((briefs or {}).get(brief["platform"], {}))
    bp = CampaignBlueprint.model_validate(data) if not briefs else _unchecked(data)
    banners = {}
    for p in Platform:
        size = (banner_sizes or {}).get(p, PLATFORM_SPECS[p][1:])
        banners[p] = make_banner(tmp_path / f"{p.value}.png", size, accent)
    return CampaignState(
        config=RunConfig(request="Launch a campaign", output_dir=tmp_path, pass_score=pass_score),
        blueprint=bp, banners=banners, grounding=grounding,
        schedule_csv=write_schedule(tmp_path / "schedule.csv", spend) if spend is not None else None,
    )


def _unchecked(data):
    """A blueprint whose briefs skip validation (e.g. a 31-character CTA the critic must catch)."""
    clean = copy.deepcopy(data)
    for brief in clean["creative_briefs"]:
        brief.update({"headline": "Placeholder headline", "cta": "Book a demo"})
    bp = CampaignBlueprint.model_validate(clean)
    briefs = [b.model_copy(update={"headline": raw["headline"], "cta": raw["cta"],
                                   "primary_text": raw["primary_text"]})
              for b, raw in zip(bp.creative_briefs, data["creative_briefs"])]
    return bp.model_copy(update={"creative_briefs": briefs})


RULES = [
    BrandRule(key="no_emoji", platform="linkedin", value=True, statement="Never use emojis on LinkedIn"),
    BrandRule(key="accent_color", value=ACCENT, statement="Our accent colour is #3B82F6"),
    BrandRule(key="hook_seconds", platform="youtube", value=5,
              statement="YouTube videos must open with a 5-second hook"),
    BrandRule(key="max_hashtags", platform="instagram", value=5,
              statement="Instagram captions use at most 5 hashtags"),
]


def hard(state, platform, rules=RULES, **kw):
    return run_hard_checks(state, platform, rules, **kw)


# ---------- the happy path -----------------------------------------------------------------
def test_clean_assets_pass_with_one_llm_call_for_all_platforms(tmp_path):
    state = make_state(tmp_path)
    llm, provider = fake_llm(all_pass_reply())
    result = critique(state, llm, brand_rules=RULES)
    assert set(result) == {LI, IG, YT}
    for c in result.values():
        # v3: a 10 with a listed fix is capped at 9 (Instagram's CTA fell back to "Learn more").
        assert c.hard_failures == [] and c.score == (9.0 if c.fixes else 10.0) and c.passed and c.error is None
    assert result[LI].score == 10.0 and result[IG].score == 9.0 and "'Learn more'" in result[IG].fixes[0]
    assert len(provider.calls) == 1
    prompt = provider.calls[0]["prompt"]
    assert all(f'"platform": "{p.value}"' in prompt for p in Platform)
    assert "RevOps" in prompt and "Never use emojis on LinkedIn" in prompt
    assert provider.calls[0]["response_schema"] == critic_mod.CritiqueReply.model_json_schema()


def test_critique_needs_a_blueprint(tmp_path):
    state = CampaignState(config=RunConfig(request="x", output_dir=tmp_path))
    with pytest.raises(ValueError, match="blueprint"):
        critique(state, fake_llm(all_pass_reply())[0])


# ---------- dims ---------------------------------------------------------------------------
def test_dims_pass_at_platform_spec(tmp_path):
    assert HardCheck.DIMS not in hard(make_state(tmp_path), LI).failures


def test_dims_fail_on_wrong_banner_size(tmp_path):
    state = make_state(tmp_path, banner_sizes={LI: (1080, 1080)})
    report = hard(state, LI)
    assert report.failures == [HardCheck.DIMS]
    assert "1080x1080, expected 1200x628" in report.details[HardCheck.DIMS][0]
    assert any("1200x628" in f for f in report.fixes)
    assert hard(state, IG).failures == []


def test_dims_fail_when_banner_missing_or_not_an_image(tmp_path):
    state = make_state(tmp_path)
    (tmp_path / "youtube.png").write_bytes(b"not a png")
    state = state.model_copy(update={"banners": {LI: state.banners[LI], YT: state.banners[YT]}})
    assert HardCheck.DIMS in hard(state, IG).failures
    assert "does not open" in hard(state, YT).details[HardCheck.DIMS][0]


# ---------- char_limit ---------------------------------------------------------------------
def test_char_limit_pass_at_exactly_the_limit(tmp_path):
    state = make_state(tmp_path, briefs={"linkedin": {"headline": "H" * 80}})
    assert HardCheck.CHAR_LIMIT not in hard(state, LI).failures


def test_char_limit_fail_on_81_character_headline(tmp_path):
    state = make_state(tmp_path, briefs={"linkedin": {"headline": "H" * 81}})
    report = hard(state, LI)
    assert HardCheck.CHAR_LIMIT in report.failures
    assert "headline is 81 chars, limit 80" in report.details[HardCheck.CHAR_LIMIT][0]


def test_char_limit_fail_on_long_body_sentence(tmp_path):
    long = "word " * 45 + "end."  # 229 chars, sentence limit 200
    state = make_state(tmp_path, briefs={"instagram": {"primary_text": long}})
    assert HardCheck.CHAR_LIMIT in hard(state, IG).failures


def test_unverified_limits_are_skipped_not_guessed(tmp_path, monkeypatch):
    state = make_state(tmp_path)
    tiny = limits_mod.Limit(5, "chars", "test")
    monkeypatch.setitem(limits_mod.PLATFORM_LIMITS[LI], "post_text", tiny)
    assert HardCheck.CHAR_LIMIT in hard(state, LI).failures          # control: a real limit bites
    monkeypatch.setitem(limits_mod.UNVERIFIED_LIMITS[LI], "post_text", None)
    report = hard(state, LI)
    assert HardCheck.CHAR_LIMIT not in report.failures              # listed as unverified: skipped
    assert "char_limit post_text: no verified limit" in report.skipped
    assert "char_limit text_before_see_more: unverified (UNVERIFIED_LIMITS)" in report.skipped


def test_limit_without_a_value_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setitem(limits_mod.PLATFORM_LIMITS[YT], "title", limits_mod.Limit(None, "chars", "todo"))
    state = make_state(tmp_path, briefs={"youtube": {"headline": "H" * 80}})
    report = hard(state, YT)
    assert "char_limit title: no verified limit" in report.skipped
    assert report.failures == []


# ---------- cta_present --------------------------------------------------------------------
def test_cta_of_30_characters_passes(tmp_path):
    state = make_state(tmp_path, briefs={"linkedin": {"cta": "C" * 30}})
    assert HardCheck.CTA_PRESENT not in hard(state, LI).failures


def test_cta_of_31_characters_fails(tmp_path):
    state = make_state(tmp_path, briefs={"linkedin": {"cta": "Book a demo with our team today"}})  # 31
    report = hard(state, LI)
    assert report.failures == [HardCheck.CTA_PRESENT]
    assert "31 characters" in report.details[HardCheck.CTA_PRESENT][0]


def test_missing_cta_fails(tmp_path):
    state = make_state(tmp_path, briefs={"instagram": {"cta": "  "}})
    report = hard(state, IG)
    assert HardCheck.CTA_PRESENT in report.failures
    assert report.details[HardCheck.CTA_PRESENT] == ["CTA is empty"]


# ---------- uncited_claim ------------------------------------------------------------------
CITED = "The free trial lasts 14 days. [Product Fact Sheet, Page 2]"


def _grounding(**kw):
    base = dict(copy_mode="cited", claims_enabled=True, keyword_only_retrieval=False)
    base.update(kw)
    return GroundingSnapshot(**base)


def test_backed_citation_passes(tmp_path):
    g = _grounding(cited_lines_by_platform={"instagram": [CitedLineView(text=CITED, sources=[CITED])]})
    state = make_state(tmp_path, grounding=g, briefs={"instagram": {"primary_text": "Plan with less guesswork.\n" + CITED}})
    assert HardCheck.UNCITED_CLAIM not in hard(state, IG).failures


def test_unbacked_citation_fails(tmp_path):
    fake = "Cuts reporting time by 50%. [Product Fact Sheet, Page 3]"
    state = make_state(tmp_path, grounding=_grounding(),
                       briefs={"instagram": {"primary_text": "Plan with less guesswork.\n" + fake}})
    report = hard(state, IG)
    assert HardCheck.UNCITED_CLAIM in report.failures
    assert "not backed by a verbatim source" in report.details[HardCheck.UNCITED_CLAIM][0]


def test_cited_line_without_page_citation_fails(tmp_path):
    bad = "The free trial lasts 14 days. [Product Fact Sheet]"
    g = _grounding(cited_lines_by_platform={"instagram": [CitedLineView(text=bad, sources=[bad])]})
    state = make_state(tmp_path, grounding=g, briefs={"instagram": {"primary_text": bad}})
    assert "[Doc Name, Page X]" in hard(state, IG).details[HardCheck.UNCITED_CLAIM][0]


def test_copy_checker_rejection_is_an_uncited_claim(tmp_path):
    checker = CopyChecker([], frozenset({"zentrova"}))
    clean = make_state(tmp_path, briefs={"linkedin": {"primary_text": "Lead your teams, not the chaos."}})
    assert HardCheck.UNCITED_CLAIM not in hard(clean, LI, checker=checker).failures
    dirty = make_state(tmp_path, briefs={"linkedin": {"primary_text": "Try zentrova."}})
    report = hard(dirty, LI, checker=checker)
    assert HardCheck.UNCITED_CLAIM in report.failures
    assert "zentrova" in report.details[HardCheck.UNCITED_CLAIM][0]


# ---------- brand_rule ---------------------------------------------------------------------
def test_emoji_on_linkedin_fails_only_where_the_rule_applies(tmp_path):
    state = make_state(tmp_path, briefs={"linkedin": {"headline": "Know which deals will close 🚀"},
                                         "instagram": {"headline": "Forecast with confidence 🚀"}})
    report = hard(state, LI)
    assert report.failures == [HardCheck.BRAND_RULE]
    assert "emoji in headline" in report.details[HardCheck.BRAND_RULE][0]
    assert hard(state, IG).failures == []  # the rule is LinkedIn-only


def test_no_emoji_passes_without_emoji(tmp_path):
    assert HardCheck.BRAND_RULE not in hard(make_state(tmp_path), LI).failures


def test_platform_rule_overrides_all_platforms_rule(tmp_path):
    rules = [BrandRule(key="no_emoji", value=True, statement="Never use emojis"),
             BrandRule(key="no_emoji", platform="instagram", value=False, statement="Emojis are fine on Instagram")]
    state = make_state(tmp_path, briefs={"instagram": {"headline": "Forecast with confidence 🚀"},
                                         "linkedin": {"headline": "Know which deals will close 🚀"}})
    assert hard(state, IG, rules).failures == []
    assert hard(state, LI, rules).failures == [HardCheck.BRAND_RULE]


def test_inactive_memory_rules_are_ignored(tmp_path):
    from campaignforge.memory.rules import StoredRule
    rule = StoredRule(key="no_emoji", platform="linkedin", value=True, statement="Never use emojis on LinkedIn",
                      id=1, created_at="2026-12-16T00:00:00+00:00", active=False)
    state = make_state(tmp_path, briefs={"linkedin": {"headline": "Know which deals will close 🚀"}})
    assert hard(state, LI, [rule]).failures == []


def test_accent_colour_used_and_missing(tmp_path):
    assert HardCheck.BRAND_RULE not in hard(make_state(tmp_path), LI).failures
    report = hard(make_state(tmp_path, accent=None), LI)
    assert HardCheck.BRAND_RULE in report.failures
    assert "accent colour #3B82F6 not used" in report.details[HardCheck.BRAND_RULE][0]


def test_youtube_hook_present_and_missing(tmp_path):
    assert HardCheck.BRAND_RULE not in hard(make_state(tmp_path), YT).failures
    state = make_state(tmp_path, briefs={"youtube": {"primary_text": "A video about forecasts."}})
    assert "does not open with a hook" in hard(state, YT).details[HardCheck.BRAND_RULE][0]
    long_hook = "Hook (first 5 seconds): " + "word " * 13
    state = make_state(tmp_path, briefs={"youtube": {"primary_text": long_hook}})
    assert "13 words" in hard(state, YT).details[HardCheck.BRAND_RULE][0]  # 5 s x 2.5 = 12 words max


def test_instagram_hashtag_cap(tmp_path):
    rules = [BrandRule(key="max_hashtags", platform="instagram", value=3, statement="At most 3 hashtags on Instagram")]
    three = "Plan better.\n#a #b #c"
    assert hard(make_state(tmp_path, briefs={"instagram": {"primary_text": three}}), IG, rules).failures == []
    report = hard(make_state(tmp_path, briefs={"instagram": {"primary_text": three + " #d"}}), IG, rules)
    assert report.failures == [HardCheck.BRAND_RULE] and "drop #d" in report.fixes[0]
    # Six tags also break the publish queue's own Instagram limit (5): both checks report it.
    six = hard(make_state(tmp_path, briefs={"instagram": {"primary_text": three + " #d #e #f"}}), IG, RULES)
    assert six.failures == [HardCheck.CHAR_LIMIT, HardCheck.BRAND_RULE]


def test_banned_word_rule(tmp_path):
    rules = [BrandRule(key="banned_word", value="synergy", statement='Never say "synergy"')]
    state = make_state(tmp_path, briefs={"linkedin": {"headline": "Pure Synergy for RevOps"}})
    assert "banned word 'synergy'" in hard(state, LI, rules).details[HardCheck.BRAND_RULE][0]
    assert hard(make_state(tmp_path), LI, rules).failures == []


def test_unchecked_rule_keys_are_reported_as_skipped(tmp_path):
    rules = [BrandRule(key="tone", value="executive", statement="Tone is executive"),
             BrandRule(key="preferred_cta", value="Book a demo", statement="CTA is Book a demo")]
    report = hard(make_state(tmp_path), LI, rules)
    assert report.failures == []
    assert any("tone" in s for s in report.skipped) and any("preferred_cta" in s for s in report.skipped)


# ---------- budget_math --------------------------------------------------------------------
def test_budget_exact_and_one_cent_off_pass(tmp_path):
    assert hard(make_state(tmp_path), LI).failures == []
    off_by_one = [("linkedin", "5400.01"), ("instagram", "3600.00"), ("youtube", "3000.00")]
    assert hard(make_state(tmp_path, spend=off_by_one), LI).failures == []


def test_budget_off_by_two_cents_fails(tmp_path):
    off = [("linkedin", "5400.00"), ("instagram", "3600.00"), ("youtube", "3000.02")]
    state = make_state(tmp_path, spend=off)
    yt = hard(state, YT)
    assert yt.failures == [HardCheck.BUDGET_MATH]
    assert yt.details[HardCheck.BUDGET_MATH] == [
        "schedule sums to $12000.02, budget is $12000.00 (off by 2 cents)"]
    assert hard(state, LI).failures == [HardCheck.BUDGET_MATH]  # shared schedule: every platform


def test_budget_reallocated_away_from_blueprint_split_still_passes(tmp_path):
    # The allocator re-splits by cost per lead (outputs/cited2 did): only the total must match.
    moved = [("linkedin", "2000.00"), ("instagram", "7000.00"), ("youtube", "3000.00")]
    assert hard(make_state(tmp_path, spend=moved), LI).failures == []


def test_budget_negative_nan_or_missing_schedule_fails(tmp_path):
    neg = [("linkedin", "-1.00"), ("instagram", "3600.00"), ("youtube", "3000.00")]
    assert "negative or not a number" in " ".join(hard(make_state(tmp_path, spend=neg), IG).details[HardCheck.BUDGET_MATH])
    nan = [("linkedin", "nan"), ("instagram", "3600.00"), ("youtube", "3000.00")]
    assert HardCheck.BUDGET_MATH in hard(make_state(tmp_path, spend=nan), IG).failures
    assert hard(make_state(tmp_path, spend=None), IG).details[HardCheck.BUDGET_MATH] == ["schedule.csv is missing"]


def test_budget_split_not_summing_to_100_fails(tmp_path):
    state = make_state(tmp_path)
    split = state.blueprint.channel_split.model_copy(update={"linkedin_pct": 46})
    bp = state.blueprint.model_copy(update={"channel_split": split})
    report = hard(state.model_copy(update={"blueprint": bp}), IG)
    assert any("channel split sums to 101%" in d for d in report.details[HardCheck.BUDGET_MATH])


# ---------- score, cap, threshold ----------------------------------------------------------
def test_hard_failure_caps_score_at_5(tmp_path):
    state = make_state(tmp_path, banner_sizes={LI: (100, 100)})
    result = critique(state, fake_llm(all_pass_reply())[0], brand_rules=RULES)
    assert result[LI].score == 5.0 and not result[LI].passed and result[LI].rubric["brand_tone"] == 2
    assert result[IG].score == 9.0 and result[IG].passed   # all 2s, but a fix is listed: capped at 9


def test_low_llm_score_under_cap_is_kept(tmp_path):
    state = make_state(tmp_path, banner_sizes={LI: (100, 100)})
    result = critique(state, fake_llm(reply(rubric(LI, 3), rubric(IG), rubric(YT)))[0], brand_rules=RULES)
    assert result[LI].score == 3.0


@pytest.mark.parametrize("total, passed", [(8, True), (7, False), (9, True)])
def test_pass_threshold_is_inclusive_at_8(tmp_path, total, passed):
    state = make_state(tmp_path, pass_score=8.0)
    result = critique(state, fake_llm(reply(rubric(LI, total), rubric(IG), rubric(YT)))[0], brand_rules=RULES)
    assert result[LI].score == float(total) and result[LI].passed is passed


def test_hard_failure_never_passes_even_with_low_pass_score(tmp_path):
    state = make_state(tmp_path, pass_score=4.0, briefs={"linkedin": {"cta": ""}})
    result = critique(state, fake_llm(all_pass_reply())[0], brand_rules=RULES)
    assert result[LI].score == 5.0 and not result[LI].passed


# ---------- malformed LLM output -----------------------------------------------------------
def test_malformed_json_is_repaired_once(tmp_path):
    llm, provider = fake_llm("not json at all", all_pass_reply())
    result = critique(make_state(tmp_path), llm, brand_rules=RULES)
    assert len(provider.calls) == 2 and "did not match the required JSON schema" in provider.calls[1]["prompt"]
    assert all(c.passed for c in result.values())


def test_still_malformed_after_repair_marks_critiques_failed(tmp_path):
    bad_scores = reply(rubric(LI, brand_tone=7), rubric(IG), rubric(YT))  # 7 is out of 0-2
    llm, provider = fake_llm("not json", bad_scores, all_pass_reply())
    state = make_state(tmp_path, banner_sizes={YT: (100, 100)})
    result = critique(state, llm, brand_rules=RULES)
    assert len(provider.calls) == 2  # first try + exactly one repair
    for c in result.values():
        assert not c.passed and c.score == 0.0 and c.rubric == {}
        assert "after one repair" in c.error
    assert result[YT].hard_failures == [HardCheck.DIMS] and "1280x720" in result[YT].fixes[0]


def test_missing_platform_in_reply_fails_only_that_platform(tmp_path):
    llm, _ = fake_llm(reply(rubric(LI), rubric(IG)))
    result = critique(make_state(tmp_path), llm, brand_rules=RULES)
    assert result[LI].passed and result[IG].passed
    assert not result[YT].passed and "no rubric for youtube" in result[YT].error


def test_llm_call_failure_does_not_crash(tmp_path):
    llm = LLMClient(BrokenProvider(), max_retries=0, sleep=lambda s: None)
    result = critique(make_state(tmp_path), llm, brand_rules=RULES)
    assert all(not c.passed and "quota exhausted" in c.error for c in result.values())


def test_failed_critique_round_trips_and_cannot_pass():
    c = AssetCritique(platform="linkedin", score=0.0, passed=False, error="critic LLM call failed")
    assert AssetCritique.model_validate_json(c.model_dump_json()) == c
    with pytest.raises(ValidationError, match="failed critique cannot pass"):
        AssetCritique(platform="linkedin", score=9.0, passed=True, error="x")


# ---------- fixes --------------------------------------------------------------------------
def test_fixes_capped_at_three_with_hard_fixes_first(tmp_path):
    state = make_state(tmp_path, banner_sizes={LI: (10, 10)},
                       briefs={"linkedin": {"cta": "", "headline": "Know which deals will close 🚀"}})
    llm_fixes = ["Change the headline to 'Know which deals close'.", "Change the CTA to 'Book a demo'."]
    result = critique(state, fake_llm(reply(rubric(LI, fixes=llm_fixes), rubric(IG), rubric(YT)))[0],
                      brand_rules=RULES)
    fixes = result[LI].fixes
    assert len(fixes) == 3
    assert "1200x628" in fixes[0] and "emoji" in fixes[1] and "CTA" in fixes[2]


def test_llm_fixes_fill_free_slots(tmp_path):
    llm_fixes = ["Change the headline to 'Know which deals close this quarter'."]
    result = critique(make_state(tmp_path), fake_llm(reply(rubric(LI, 9, fixes=llm_fixes), rubric(IG), rubric(YT)))[0],
                      brand_rules=RULES)
    assert result[LI].fixes == llm_fixes


# ---------- fixture shaped like outputs/cited2 ---------------------------------------------
CITED2_LINES = {
    "linkedin": "Zentrova Flow is a workflow automation product for B2B operations teams. [Product Fact Sheet, Page 1]",
    "instagram": "The free trial lasts 14 days. [Product Fact Sheet, Page 2]",
    "youtube": "The Team plan costs 49 US dollars per user per month. [Product Fact Sheet, Page 2]",
}
CITED2_SOURCES = {
    "linkedin": "Zentrova Flow is a workflow automation product for B2B operations teams. "
                "It connects to Slack and Google Sheets. [Product Fact Sheet, Page 1]",
    "instagram": CITED2_LINES["instagram"],
    "youtube": CITED2_LINES["youtube"],
}
WHY = "contains claim wording without a cited fact: '{}' (still failing after one rewrite)"
CITED2_DROPPED = [  # the 8 platform lines outputs/cited2 dropped, plus 2 non-platform items
    ("youtube text", "Manual tracking creates unnecessary friction for growing companies.", "tracking"),
    ("youtube hook", "Watch how workflow automation transforms daily operations in seconds.", "automation"),
    ("youtube hashtag", "automation", "automation"),
    ("youtube description", "See how workflow automation brings total clarity to daily business operations.", "automation"),
    ("instagram text", "Clear visibility helps leaders remove manual bottlenecks.", "helps"),
    ("instagram description", "Explore workflow automation designed for modern operations teams.", "automation"),
    ("linkedin text", "Operations leaders face constant pressure to maintain predictable daily output.", "predictable"),
    ("linkedin description", "Discover how workflow automation brings clarity to daily operations.", "automation"),
]


@pytest.fixture
def cited2_state(tmp_path):
    grounding = GroundingSnapshot(
        copy_mode="cited", claims_enabled=True, keyword_only_retrieval=False,
        claims_by_platform={p: [] for p in CITED2_LINES},
        cited_lines_by_platform={p: [CitedLineView(text=t, sources=[CITED2_SOURCES[p]])]
                                 for p, t in CITED2_LINES.items()},
        descriptions_by_platform={p: SAFE_DESCRIPTION for p in CITED2_LINES},
        brand_rules_applied=[r.statement for r in RULES],
        accent_color=ACCENT,
        excluded=[ExcludedLine(where=w, text=t, reason=WHY.format(word)) for w, t, word in CITED2_DROPPED]
        + [ExcludedLine(where="campaign name", text="Zentrova Flow Lead Generation Campaign",
                        reason="replaced by a neutral name"),
           ExcludedLine(where="assumption", text="Budget split evenly",
                        reason="free text from the model is not printed as fact")],
        warnings=["The copy writer was asked once to fix 2 rejected line(s)."],
    )
    briefs = {
        "linkedin": {"headline": "Rethink how your team works", "cta": "Book a demo",
                     "primary_text": "Operations leaders juggle too many tools.\n" + CITED2_LINES["linkedin"]},
        "instagram": {"headline": "Less busywork, more focus", "cta": "Book a demo",
                      "primary_text": "Your team deserves fewer manual steps.\n" + CITED2_LINES["instagram"]},
        "youtube": {"headline": "Where does your team's time go?", "cta": "Book a demo",
                    "primary_text": "Hook (first 5 seconds): What is slowing your team down?\n"
                                    "Manual updates eat the week.\n" + CITED2_LINES["youtube"]},
    }
    return make_state(tmp_path, briefs=briefs, grounding=grounding)


def test_cited2_low_fit_and_cta_scores_fail_with_blocked_words_named(cited2_state):
    low = dict(platform_fit=0, cta_strength=0)
    llm, provider = fake_llm(reply(rubric(LI, **low, fixes=["Change the CTA to 'See the Team plan'."]),
                                   rubric(IG, **low), rubric(YT, **low)))
    result = critique(cited2_state, llm, brand_rules=RULES)

    for c in result.values():
        assert c.hard_failures == []             # the published copy itself is clean
        assert c.score == 6.0 and not c.passed  # 2+0+2+0+2
        assert c.rubric["platform_fit"] == 0 and c.rubric["cta_strength"] == 0
        assert 1 <= len(c.fixes) <= 3
    joined = {p: " ".join(c.fixes) for p, c in result.items()}
    assert "'predictable'" in joined[LI] and "'automation'" in joined[LI]
    assert "'helps'" in joined[IG] and "'automation'" in joined[IG]
    assert "'tracking'" in joined[YT] and "'automation'" in joined[YT]
    # The rewrite learns where the word may appear: only in a line citing the fact that says it.
    assert "'automation' only in a line citing [Product Fact Sheet, Page 1]" in joined[LI]
    assert "'helps'" in joined[IG] and "helps' only" not in joined[IG]  # no fact supports it
    # The template fallback is named, and the LLM sees the blocked words too.
    assert SAFE_DESCRIPTION in joined[IG]
    prompt = provider.calls[0]["prompt"]
    assert '"blocked_words": [\n        "predictable",\n        "automation"' in prompt
    assert "description fell back to the template" in prompt


def test_cited2_blocked_word_fix_survives_three_hard_failures(cited2_state):
    state = cited2_state.model_copy(update={"banners": {}})  # dims fails for every platform
    bp = state.blueprint
    briefs = [b.model_copy(update={"cta": ""}) if b.platform == LI else b for b in bp.creative_briefs]
    state = state.model_copy(update={"blueprint": bp.model_copy(update={"creative_briefs": briefs}),
                                     "schedule_csv": None})
    result = critique(state, fake_llm(all_pass_reply())[0], brand_rules=RULES)
    fixes = result[LI].fixes
    assert len(fixes) == 3 and result[LI].score == 5.0
    assert any("'predictable'" in f for f in fixes)


def test_tone_rules_from_brand_memory_reach_the_critic_and_score_brand_tone(tmp_path):
    tone = BrandRule(key="tone", platform="linkedin", value="executive and calm",
                     statement="LinkedIn tone is executive and calm")
    llm, provider = fake_llm(reply(rubric(LI, 7, brand_tone=0), rubric(IG), rubric(YT)))
    result = critique(make_state(tmp_path), llm, brand_rules=[*RULES, tone])
    assert "LinkedIn tone is executive and calm" in provider.calls[0]["prompt"]
    assert "2 = clear, confident, practical, professional; follows every brand rule given" in provider.calls[0]["system"]
    assert result[LI].rubric["brand_tone"] == 0 and not result[LI].passed
