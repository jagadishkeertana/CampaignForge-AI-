"""Phase C fix 10: a specific call to action, different on every platform.

Live evidence: outputs\\api\\20261221-205947-82fe4f893ae4 asked for "a different call to action" per
platform and shipped "Book a workflow demo" on LinkedIn and YouTube and the bare "Book a demo" on
Instagram, where the checker had rejected "See the workflow plan" and the code fell back to the
brand's preferred CTA. Offline: fake writer and fake critic; the live folder is only read.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.memory.long_term import BrandMemory
from campaignforge.memory.rules import BrandRule
from campaignforge.rag.cited_copy import CitedLine
from campaignforge.rag.pipeline import (CTA_MAX_CHARS, SAFE_CTAS, WRITER_SYSTEM, WRITER_SYSTEM_CITED,
                                        BrandGrounder, cta_key, cta_versions)
from campaignforge.rag.screen import screen
from campaignforge.rag.vocabulary import VOCABULARY
from campaignforge.schemas.blueprint import CampaignBlueprint, Platform
from campaignforge.studio.critic import DUPLICATE_CTA_CAP, critique, duplicate_ctas
from campaignforge.studio.rubric import cta_level
from campaignforge.studio.state import CampaignState

try:
    from tests import test_studio_graph as g
    from tests.rag_fakes import HALLUCINATED, FakeEmbedder, FakeGemini, writer_reply
    from tests.test_critic import all_pass_reply, fake_llm, make_state
    from tests.test_phase_b_cta import checker  # noqa: F401 (fixture: the real CopyChecker)
    from tests.test_studio_graph import brand  # noqa: F401 (fixture: indexed sample documents)
except ImportError:  # pragma: no cover
    import test_studio_graph as g
    from rag_fakes import HALLUCINATED, FakeEmbedder, FakeGemini, writer_reply
    from test_critic import all_pass_reply, fake_llm, make_state
    from test_phase_b_cta import checker  # noqa: F401
    from test_studio_graph import brand  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "outputs" / "api" / "20261221-205947-82fe4f893ae4"
LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
REJECTED = "See the workflow plan"      # the CTA the live run rejected
GENERIC = {"book a demo", "learn more", "sign up", "get started"}


def ground(brand, ctas, *, mode="cited", kept=(), memory=None, copy=None):  # noqa: F811
    """BrandGrounder.ground() with a writer whose CTAs are `ctas` -> ({platform: cta}, Grounding)."""
    docs, index = brand
    reply = writer_reply([])
    for row in reply["copies"]:
        row["cta"] = ctas[row["platform"]]
    grounder = BrandGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode=mode, memory=memory)
    grounder.kept_ctas = tuple(kept)
    client = ToolLLMClient(FakeGemini(copy=copy or reply), sleep=lambda s: None)
    out, result = grounder.ground(client, CampaignBlueprint.model_validate(HALLUCINATED), g.REQUEST)
    return {b.platform.value: b.cta for b in out.creative_briefs}, result


def everywhere(cta):
    return {p.value: cta for p in Platform}


# ---------- the fallbacks ---------------------------------------------------------------------
@pytest.mark.parametrize("options", [cta_versions("Book a demo"), list(SAFE_CTAS.values())])
def test_fallbacks_differ_are_specific_and_pass_the_checker(checker, options):  # noqa: F811
    assert len(options) >= 3 and len({cta_key(c) for c in options}) == len(options)
    for cta in options:
        assert checker.check(CitedLine(text=cta), cta=True).reason is None, cta
        assert screen(cta, frozenset(), cta=True, vocabulary=VOCABULARY) is None, cta     # strict mode
        assert cta_level(cta) == 2 and len(cta) <= CTA_MAX_CHARS and not any(c.isdigit() for c in cta)


def test_versions_keep_the_brands_action():
    assert cta_versions("Book a demo")[:3] == ["Book a workflow demo", "Book a demo for your team",
                                               "Book a process demo"]
    assert "Request a workflow demo" in cta_versions("Request a demo.")
    assert cta_versions("Talk to sales")[0] == "Talk to sales about your team"   # "...workflow" is 33 long
    assert all(len(c) <= CTA_MAX_CHARS for c in cta_versions("Request a personal consultation"))


@pytest.mark.parametrize("mode", ["cited", "strict"])
@pytest.mark.parametrize("bad", [REJECTED + " for Zentrova", "Start a trial", ""])
def test_rejected_ctas_become_three_different_specific_ones(brand, mode, bad):  # noqa: F811
    ctas, result = ground(brand, everywhere(bad), mode=mode)
    assert result.rules.preferred_cta == "Book a demo"
    assert ctas == {"linkedin": "Book a workflow demo", "instagram": "Book a demo for your team",
                    "youtube": "Book a process demo"}


def test_writer_failure_also_gets_specific_ctas(brand):  # noqa: F811
    from campaignforge.llm.base import LLMError
    ctas, _ = ground(brand, everywhere(""), copy=LLMError("quota"))
    assert len(set(ctas.values())) == 3 and not GENERIC & {c.casefold() for c in ctas.values()}


def test_a_fallback_never_repeats_a_cta_already_in_use(brand):  # noqa: F811
    """The writer's accepted CTAs and those on platforms not being rewritten are both avoided."""
    ctas, _ = ground(brand, {"linkedin": "Book a demo for your team", "instagram": "Start a trial",
                             "youtube": "Book a workflow demo"})
    assert ctas["linkedin"] == "Book a demo for your team" and ctas["youtube"] == "Book a workflow demo"
    assert ctas["instagram"] == "Book a process demo"
    ctas, _ = ground(brand, everywhere("Start a trial"), kept=["Book a WORKFLOW demo!"])
    assert "Book a workflow demo" not in ctas.values() and len(set(ctas.values())) == 3


def test_bare_preferred_cta_only_when_no_specific_version_passes(brand, tmp_path):  # noqa: F811
    memory = BrandMemory(tmp_path / "m.db")
    for word in ("workflow", "team", "process", "handoff"):
        memory.remember(BrandRule(key="banned_word", value=word, statement=f"Never say {word}"))
    ctas, result = ground(brand, everywhere("Start a trial"), memory=memory)
    assert set(ctas.values()) == {"Book a demo"}
    assert any("no specific call to action passed" in w and "'Book a demo'" in w for w in result.warnings)


def test_rejected_preferred_cta_uses_the_neutral_specific_ones(brand, tmp_path):  # noqa: F811
    memory = BrandMemory(tmp_path / "m.db")
    memory.remember(BrandRule(key="banned_word", value="demo", statement="Never say demo"))
    ctas, result = ground(brand, everywhere("Start a trial"), memory=memory)
    assert ctas == SAFE_CTAS
    assert sum("did not pass the copy checks; not used" in w for w in result.warnings) == 1


# ---------- the writer -------------------------------------------------------------------------
def test_writer_is_asked_for_a_different_cta_per_platform():
    assert "Every platform gets a DIFFERENT call to action" in WRITER_SYSTEM_CITED
    assert "Give every platform a different cta" in WRITER_SYSTEM
    for cta in cta_versions("Book a demo")[:3]:
        assert f'"{cta}"' in " ".join(WRITER_SYSTEM_CITED.split())


def test_revision_lists_the_ctas_the_other_platforms_keep(tmp_path, brand):  # noqa: F811
    critic = g.FakeCritic(policy=lambda platform, call: 6 if (call == 1 and platform == "instagram") else 10)
    writer = g.CountingWriter()
    state, *_ = g.studio(tmp_path, brand, critic=critic, writer=writer, max_rounds=1)
    payload = json.loads(writer.writer_prompts[-1].split("\n\nYour previous")[0])
    note = next(c for c in payload["conversation_context"] if c.startswith("Calls to action already used"))
    assert "linkedin: 'Book a workflow demo'" in note and "youtube: 'Book a process demo'" in note
    assert "instagram:" not in note and state.revision_round == 1


# ---------- the critic ---------------------------------------------------------------------------
def with_ctas(tmp_path, li, ig, yt):
    return make_state(tmp_path, briefs={"linkedin": {"cta": li}, "instagram": {"cta": ig}, "youtube": {"cta": yt}})


def test_duplicate_cta_is_capped_with_a_fix_naming_the_other_platform(tmp_path):
    state = with_ctas(tmp_path, "Book a workflow demo", "Book a demo for your team", "book a workflow demo!")
    result = critique(state, fake_llm(all_pass_reply())[0])
    assert result[YT].score == DUPLICATE_CTA_CAP == 7.0 and not result[YT].passed
    assert any("'book a workflow demo!' is already the linkedin CTA" in f for f in result[YT].fixes)
    assert result[LI].passed and result[IG].passed and state.config.pass_score == 8.0


def test_the_platform_not_critiqued_keeps_its_cta(tmp_path):
    state = with_ctas(tmp_path, "Book a workflow demo", "Book a demo for your team", "Book a workflow demo")
    assert duplicate_ctas(state, [LI, IG, YT]) == {YT: LI}
    assert duplicate_ctas(state, [LI]) == {LI: YT}
    assert duplicate_ctas(state, [IG]) == {}


# ---------- the saved live run ---------------------------------------------------------------------
@pytest.mark.skipif(not LIVE.is_dir(), reason="the live run folder is not present")
def test_replay_of_the_live_run(brand):  # noqa: F811
    state = CampaignState.model_validate_json((LIVE / "state.json").read_text(encoding="utf-8"))
    saved = {b.platform.value: b.cta for b in state.blueprint.creative_briefs}
    assert saved == {"linkedin": "Book a workflow demo", "instagram": "Book a demo", "youtube": "Book a workflow demo"}
    result = critique(state, fake_llm(all_pass_reply())[0])            # the critic now fails the repeat
    assert result[YT].score <= 7.0 and not result[YT].passed
    assert any("already the linkedin CTA" in f for f in result[YT].fixes)
    # the same writer output again: the rejected Instagram CTA is now specific and unlike the others
    ctas, grounding = ground(brand, {**saved, "instagram": REJECTED})
    assert any(e.where == "instagram cta" and e.text == REJECTED for e in grounding.excluded)
    assert ctas["instagram"] == "Book a demo for your team"
    row = next(r for r in check_run().check(LIVE) if r[1] == "CTAs: specific and all different")
    assert row[0] == "FAIL" and "generic 'Book a demo'" in row[2] and "more than one platform" in row[2]


def check_run():
    spec = importlib.util.spec_from_file_location("check_run", ROOT / "scripts" / "check_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("ctas, status", [
    (("Book a workflow demo", "Book a demo for your team", "Book a process demo"), "PASS"),
    (("Book a workflow demo", "Book a demo for your team", "book a workflow demo."), "FAIL"),
    (("Book a workflow demo", "Book a demo", "Book a process demo"), "FAIL"),
    (("Learn more", "Book a demo for your team", "Book a process demo"), "FAIL"),
    (("Sign up", "Book a demo for your team", "Book a process demo"), "FAIL"),
    (("Get started", "Book a demo for your team", "Book a process demo"), "FAIL"),
])
def test_check_run_cta_row(tmp_path, brand, ctas, status):  # noqa: F811
    _, out, *_ = g.studio(tmp_path, brand)
    data = json.loads((out / "state.json").read_text(encoding="utf-8"))
    for brief, cta in zip(data["blueprint"]["creative_briefs"], ctas):
        brief["cta"] = cta
    (out / "state.json").write_text(json.dumps(data), encoding="utf-8")
    [row] = [r for r in check_run().check(out) if r[1] == "CTAs: specific and all different"]
    assert row[0] == status, row
