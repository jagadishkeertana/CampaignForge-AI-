"""Headline quality: "Watch now" passed the critic at 8/10 in a live run (outputs/p7_live).
The writer is told what a headline must do, and an empty headline is always sent back. Offline."""
from __future__ import annotations

import pytest

from campaignforge.llm.client import LLMClient
from campaignforge.rag.pipeline import SAFE_HEADLINE
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.critic import critique
from campaignforge.studio.formats import COPY_GUIDANCE, headline_problem, youtube_script

try:
    from tests.test_studio_graph import VALID_BLUEPRINT, FakeCritic, FakeEmbedder, brand, studio  # noqa: F401
except ImportError:  # pragma: no cover
    from test_studio_graph import VALID_BLUEPRINT, FakeCritic, FakeEmbedder, brand, studio  # noqa: F401


@pytest.mark.parametrize("headline, problem", [
    ("Watch now", "empty"), ("Watch this overview", "empty"), ("Read more", "empty"),
    ("Swipe through", "empty"), ("Update", "empty"), ("", "empty"),
    ("Operations leadership", "thin"), ("Scale operations", "thin"),
    (SAFE_HEADLINE, None), ("Rethink your team handoffs", None),
    ("Where do handoffs get stuck?", None),
])
def test_headline_problem(headline, problem):
    assert headline_problem(headline) == problem


@pytest.fixture(scope="module")
def run(tmp_path_factory, brand):  # noqa: F811
    return studio(tmp_path_factory.mktemp("headline"), brand, max_rounds=0)


def recritique(run, headline):
    state = run[0]
    briefs = [b.model_copy(update={"headline": headline}) if b.platform == Platform.YOUTUBE else b
              for b in state.blueprint.creative_briefs]
    state = state.model_copy(update={"blueprint": state.blueprint.model_copy(update={"creative_briefs": briefs})})
    found = critique(state, LLMClient(FakeCritic(), max_retries=0, sleep=lambda s: None))
    return found[Platform.YOUTUBE], found[Platform.LINKEDIN]


def test_empty_headline_fails_even_when_the_llm_gives_full_marks(run):
    youtube, linkedin = recritique(run, "Watch now")
    assert youtube.passed is False and youtube.score == 7
    assert any("Rewrite the youtube headline" in f for f in youtube.fixes)
    assert linkedin.passed is True


def test_thin_headline_gets_a_fix_but_still_passes(run):
    youtube, _ = recritique(run, "Scale operations")
    assert youtube.passed is True and youtube.score == 9
    assert any("Rewrite the youtube headline" in f for f in youtube.fixes)


def test_the_writer_receives_the_copy_guidance(run):
    writer = run[2]
    assert writer.writer_prompts and "never a bare topic" in writer.writer_prompts[0]
    assert "never a bare topic" in COPY_GUIDANCE


def test_guidance_has_no_finished_headline_to_copy():
    """outputs/api/*4769dc08100d: the writer copied three example headlines word for word."""
    for line in ("Stop chasing status updates", "Where do handoffs get stuck", "without the guesswork", "|"):
        assert line not in COPY_GUIDANCE


def test_headline_loses_its_full_stop(brand):  # noqa: F811
    from campaignforge.rag.pipeline import BrandGrounder, Grounding, PlatformCopy
    from campaignforge.schemas.blueprint import CampaignBlueprint
    docs, index = brand
    brief = CampaignBlueprint.model_validate(VALID_BLUEPRINT).creative_briefs[0]

    def headline(text):
        copy = PlatformCopy(platform=brief.platform, headline=text, body=[], fact_ids=[], cta="Book a demo")
        return BrandGrounder(index, FakeEmbedder(), docs_dir=docs)._platform(
            brief, copy, Grounding(enabled_claims=False))["headline"]

    assert headline("Rethink your team handoffs.") == "Rethink your team handoffs"
    assert headline("What is slowing your team down?") == "What is slowing your team down?"


@pytest.mark.parametrize("text, expected", [
    ("Where does work get stuck", "Where does work get stuck?"),      # both from live run 21700b5ca281
    ("Where do projects get stuck", "Where do projects get stuck?"),
    ("Are your handoffs stuck.", "Are your handoffs stuck?"),
    ("How much of your week goes to follow-ups", "How much of your week goes to follow-ups"),
    *((s, s) for s in ("Stop manual handoffs today", "How your team plans work", "What good handoffs look like",
                       "Still waiting?", "Do more with your week", "")),
])
def test_tidy_headline(text, expected):
    from campaignforge.rag.pipeline import tidy_headline
    assert tidy_headline(text) == expected


@pytest.mark.parametrize("problem, proof_words, proof_start", [
    ("Short problem line here.", 8, 20),                       # fits in 5 s: unchanged
    ("Short problem line here.", 18, 17),                      # 18 words need 8 s
    (" ".join(["word"] * 34) + ".", 18, 19),                   # the problem needs 14 s: no overlap,
])                                                             # and the CTA waits for the proof's 8 s
def test_proof_line_gets_enough_seconds(problem, proof_words, proof_start):
    from campaignforge.schemas.blueprint import CampaignBlueprint
    brief = next(b for b in CampaignBlueprint.model_validate(VALID_BLUEPRINT).creative_briefs
                 if b.platform == Platform.YOUTUBE)
    proof = " ".join(["fact"] * proof_words) + ". [Product Fact Sheet, Page 1]"
    beats = youtube_script(brief.model_copy(update={
        "primary_text": f"Hook (first 5 seconds): Still waiting?\n\n{problem}\n\n{proof}"}))
    end = max(25, proof_start + -(-proof_words * 2 // 5))
    assert [(b.start_s, b.end_s) for b in beats] == [(0, 5), (5, proof_start), (proof_start, end), (end, 30)]
