"""Phase B fix 4: the same headline must not ship on two platforms of one campaign.

v3 evidence: mp-launch-3p loop r3 published "Where does work get stuck?" on Instagram (8/10) and
YouTube (9/10). Round 1 rewrote Instagram only; the writer never saw YouTube's headline and the
critic never compared headlines across platforms. Offline: fake critic LLM and fake writer.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.critic import DUPLICATE_HEADLINE_CAP, critique, duplicate_headlines, headline_key
from campaignforge.studio.state import CampaignState

try:
    from tests.test_phase_b_cta import checker  # noqa: F401 (fixture: the real CopyChecker)
    from tests.test_critic import all_pass_reply, fake_llm, make_state
    from tests import test_studio_graph as g
except ImportError:  # pragma: no cover
    from test_phase_b_cta import checker  # noqa: F401
    from test_critic import all_pass_reply, fake_llm, make_state
    import test_studio_graph as g

LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
SAME = "Where does work get stuck?"
V3_RUN = Path(__file__).resolve().parents[1] / "outputs" / "v3" / "mp-launch-3p" / "loop" / "r3" / "state.json"


def test_headlines_are_compared_without_case_or_punctuation():
    assert headline_key("Where does work get stuck?") == headline_key("where does work get stuck")
    assert headline_key("Where does work get stuck?") != headline_key("Where do approvals get stuck?")


def test_first_platform_keeps_the_headline_when_all_are_critiqued(tmp_path):
    state = make_state(tmp_path, briefs={"instagram": {"headline": SAME}, "youtube": {"headline": SAME.lower()}})
    assert duplicate_headlines(state, [LI, IG, YT]) == {YT: IG}


def test_a_platform_not_critiqued_this_round_keeps_its_headline(tmp_path):
    """The v3 case: only Instagram was revised; YouTube had passed and keeps its headline."""
    state = make_state(tmp_path, briefs={"instagram": {"headline": SAME}, "youtube": {"headline": SAME}})
    assert duplicate_headlines(state, [IG]) == {IG: YT}
    assert duplicate_headlines(state, [LI]) == {}


def test_critique_caps_the_duplicate_below_the_pass_mark_with_a_fix(tmp_path):
    state = make_state(tmp_path, briefs={"instagram": {"headline": SAME}, "youtube": {"headline": SAME}})
    llm, _ = fake_llm(all_pass_reply())
    result = critique(state, llm)
    assert result[YT].score <= DUPLICATE_HEADLINE_CAP < state.config.pass_score and not result[YT].passed
    assert any("is already the instagram headline" in f for f in result[YT].fixes)
    assert not any("already the" in f for c in (result[LI], result[IG]) for f in c.fixes)
    assert state.config.pass_score == 8.0   # the pass mark is unchanged


def test_distinct_headlines_are_untouched(tmp_path):
    state = make_state(tmp_path)
    llm, _ = fake_llm(all_pass_reply())
    assert duplicate_headlines(state, [LI, IG, YT]) == {}
    assert critique(state, llm)[LI].score == 10.0


@pytest.mark.skipif(not V3_RUN.is_file(), reason="the v3 benchmark folder is not present")
def test_the_v3_run_would_have_been_caught():
    state = CampaignState.model_validate_json(V3_RUN.read_text("utf-8"))
    headlines = {b.platform: b.headline for b in state.blueprint.creative_briefs}
    assert headlines[IG] == headlines[YT] == SAME
    assert duplicate_headlines(state, [IG]) == {IG: YT}          # round 1 critiqued Instagram only


def test_the_revision_writer_sees_the_headlines_other_platforms_keep(tmp_path):
    """A rewrite round tells the writer which headlines the untouched platforms already use."""
    docs_root = tmp_path / "brand"
    from campaignforge.rag.ingest import load_folder
    from campaignforge.rag.sample_docs import write_samples
    from campaignforge.rag.store import HybridIndex
    from tests.rag_fakes import FakeEmbedder
    write_samples(docs_root / "docs")
    HybridIndex.build(load_folder(docs_root / "docs"), FakeEmbedder()).save(docs_root / "index.npz")

    class Writer(g.CountingWriter):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.prompts = []

        def stream(self, prompt, *, system=None, **kwargs):
            self.prompts.append(prompt)
            yield from super().stream(prompt, system=system, **kwargs)

    critic = g.FakeCritic(policy=lambda platform, call: 6 if (call == 1 and platform == "instagram") else 10)
    writer = Writer()
    state, *_ = g.studio(tmp_path, (docs_root / "docs", docs_root / "index.npz"), critic=critic,
                         writer=writer, max_rounds=1)
    assert state.revision_round == 1
    rewrite = [p for p in writer.prompts if "Reviewer fixes for instagram" in p]
    assert rewrite
    payload = json.loads(rewrite[-1].split("\n\nYour previous")[0])
    note = next(c for c in payload["conversation_context"] if c.startswith("Headlines already used"))
    for b in state.blueprint.creative_briefs:
        if b.platform != IG:
            assert repr(b.headline) in note
    assert "instagram:" not in note


# ---------- the template fallback headline differs per platform ---------------------------------
# Found while fixing this: when the checker rejects the writer's headline, the code falls back to a
# template; with one template ("Rethink how your team works") two platforms shipped the same one.
def test_template_headlines_differ_per_platform_and_pass_every_check(checker):  # noqa: F811
    from campaignforge.rag.cited_copy import CitedLine
    from campaignforge.rag.pipeline import SAFE_HEADLINE, SAFE_HEADLINES
    from campaignforge.studio.formats import headline_problem
    assert set(SAFE_HEADLINES) == {p.value for p in Platform} and SAFE_HEADLINES["linkedin"] == SAFE_HEADLINE
    assert len({headline_key(h) for h in SAFE_HEADLINES.values()}) == len(SAFE_HEADLINES)
    for headline in SAFE_HEADLINES.values():
        assert headline_problem(headline) is None, headline
        assert checker.check(CitedLine(text=headline)).reason is None, headline
