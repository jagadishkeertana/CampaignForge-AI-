"""Phase C fix 12: the critic may not send a specific CTA back to a bare generic one.

Live evidence: runs 20261222-072703 (youtube), -073056 and -073458 (linkedin) carried the fix
'Replace the CTA with "Book a demo"' for CTAs such as "Book a demo for your team". Offline: fake
critic LLM; the live folders are only read.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from campaignforge.memory.rules import BrandRule
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.critic import CRITIC_SYSTEM, critique, generic_cta_suggestion, preferred_ctas, vet_fixes
from campaignforge.studio.state import CampaignState, GroundingSnapshot

try:
    from tests.test_critic import fake_llm, make_state, reply, rubric
    from tests.test_phase_b_cta import checker  # noqa: F401 (fixture: the real CopyChecker)
except ImportError:  # pragma: no cover
    from test_critic import fake_llm, make_state, reply, rubric
    from test_phase_b_cta import checker  # noqa: F401

LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
RUNS = Path(__file__).resolve().parents[1] / "outputs" / "api"
SPECIFIC = {"linkedin": {"cta": "Book a demo for your team"}, "instagram": {"cta": "Book a workflow demo"},
            "youtube": {"cta": "Book a process demo"}}
ASK = "Make the linkedin CTA specific"


@pytest.mark.parametrize("bare", ["Book a demo", "Learn more", "Sign up", "Get started", "Contact us", "book a demo."])
@pytest.mark.parametrize("fix", ['Replace the CTA with "{}"', 'Change the cta to "{}".', "Change the CTA to '{}'.",
                                 "Replace the call to action with \u201c{}\u201d", 'Use "{}" as the CTA'])
@pytest.mark.parametrize("strict", [False, True])
def test_a_generic_replacement_is_dropped(tmp_path, checker, bare, fix, strict):  # noqa: F811
    state = make_state(tmp_path, briefs=SPECIFIC)
    kept, notes = vet_fixes([fix.format(bare)], state, LI, None if strict else checker)
    assert kept == []                      # the CTA is already specific: nothing to ask the writer for
    assert len(notes) == 1 and bare in notes[0] and "must stay specific" in notes[0]


def test_unquoted_generic_replacement_is_dropped(tmp_path, checker):  # noqa: F811
    state = make_state(tmp_path, briefs=SPECIFIC)
    for fix in ("Change the CTA to Book a demo.", "Replace the CTA with Learn more"):
        assert vet_fixes([fix], state, LI, checker)[0] == [], fix


def test_a_generic_cta_still_gets_an_instruction_to_be_specific(tmp_path, checker):  # noqa: F811
    state = make_state(tmp_path, briefs={**SPECIFIC, "linkedin": {"cta": "Learn more"}})
    kept, notes = vet_fixes(['Replace the CTA with "Book a demo"'], state, LI, checker)
    assert len(kept) == 1 and kept[0].startswith(ASK) and "Book a demo" not in kept[0] and len(notes) == 1


@pytest.mark.parametrize("fix", [
    'Change the CTA to "Book a workflow demo"',
    'Replace the CTA "Book a demo" with "Book a workflow demo"',          # the old text, not the new
    'The CTA "Learn more" is generic; name a concrete object.',
    "Replace the generic CTA 'Book a demo' with a specific action.",
    'Change the headline to "Where do approvals get stuck?"',
])
def test_other_fixes_are_kept(tmp_path, checker, fix):  # noqa: F811
    state = make_state(tmp_path, briefs=SPECIFIC)
    assert generic_cta_suggestion(fix) is None
    assert vet_fixes([fix], state, LI, checker) == ([fix], [])


def test_the_brands_own_preferred_cta_is_dropped_word_for_word(tmp_path, checker):  # noqa: F811
    grounding = GroundingSnapshot(copy_mode="cited", claims_enabled=True, keyword_only_retrieval=False, facts=[],
                                  brand_rules_applied=["The preferred call to action is Plan your team workflow. "
                                                       "[Past Campaign Playbook, Page 1]"])
    state = make_state(tmp_path, briefs=SPECIFIC, grounding=grounding)
    memory = [BrandRule(key="preferred_cta", value="Map your team workflow", statement="CTA is Map your team workflow")]
    found = preferred_ctas(state, memory, LI)
    assert found == {"Plan your team workflow", "Map your team workflow"}
    for cta in found:                      # specific wording, so only the brand rule makes it bare
        fix = f'Change the CTA to "{cta}"'
        assert vet_fixes([fix], state, LI, checker, preferred=found)[0] == []
        assert vet_fixes([fix], state, LI, checker)[0] == [fix]


def test_critique_drops_it_records_why_and_keeps_the_scores(tmp_path):
    state = make_state(tmp_path, briefs=SPECIFIC)
    bad = 'Replace the CTA with "Book a demo"'
    llm, _ = fake_llm(reply(rubric(LI, 9, fixes=[bad]), rubric(IG), rubric(YT)))
    result = critique(state, llm)[LI]
    assert result.fixes == [] and result.passed and result.score == 9.0
    assert len(result.dropped_fixes) == 1 and "'Book a demo'" in result.dropped_fixes[0]


def test_a_failing_asset_is_never_rewritten_without_guidance(tmp_path):
    """073056 instagram, round 1: 6/10 and 'Change the cta to "Book a demo".' was its only fix."""
    state = make_state(tmp_path, briefs=SPECIFIC)
    llm, _ = fake_llm(reply(rubric(LI, 6, fixes=['Change the cta to "Book a demo".']), rubric(IG), rubric(YT)))
    result = critique(state, llm)[LI]
    assert not result.passed and result.score == 6.0
    assert len(result.fixes) == 1 and result.fixes[0].startswith(ASK)


def test_critic_prompt_says_the_cta_must_stay_specific():
    text = " ".join(CRITIC_SYSTEM.split())
    assert "The CTA must stay specific: never suggest replacing it with a bare generic one" in text
    for bare in ("Book a demo", "Learn more", "Sign up", "Get started", "Contact us"):
        assert f'"{bare}"' in text.split("The CTA must stay specific")[1]
    assert "preferred call to action word for word" in text


@pytest.mark.parametrize("stamp, platform", [("20261222-072703", YT), ("20261222-073056", LI), ("20261222-073458", LI)])
def test_replay_of_the_live_runs(checker, stamp, platform):  # noqa: F811
    folder = next(iter(RUNS.glob(f"{stamp}-*")), None)
    if folder is None:
        pytest.skip("the live run folder is not present")
    state = CampaignState.model_validate_json((folder / "state.json").read_text(encoding="utf-8"))
    saved = state.critiques[platform].fixes
    assert any('"Book a demo"' in f for f in saved)
    preferred = preferred_ctas(state, [], platform)
    assert preferred == {"Book a demo"}                         # read from the documents' rule
    kept, notes = vet_fixes(saved, state, platform, checker, preferred=preferred)
    assert not any('"Book a demo"' in f for f in kept)
    assert sum("must stay specific" in n for n in notes) == 1
