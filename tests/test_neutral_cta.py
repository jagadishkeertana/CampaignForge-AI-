"""--company runs: call-to-action examples and fallbacks that name no product category.

The same checks as today's lines get in test_phase_b_cta.py and test_phase_c_cta.py, and proof that
nothing changes without --company.
"""
from __future__ import annotations

import re

import pytest

from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.memory.long_term import BrandMemory
from campaignforge.memory.rules import BrandRule
from campaignforge.rag.cited_copy import CitedLine
from campaignforge.rag.pipeline import (CTA_MAX_CHARS, NEUTRAL_CTAS, SAFE_CTAS, WRITER_SYSTEM_CITED,
                                        WRITER_SYSTEM_CITED_NEUTRAL, BrandGrounder, cta_key, cta_versions,
                                        neutral_cta_versions)
from campaignforge.rag.screen import screen
from campaignforge.rag.vocabulary import VOCABULARY
from campaignforge.schemas.blueprint import CampaignBlueprint, Platform
from campaignforge.studio.rubric import cta_level
from tests import test_studio_graph as g
from tests.rag_fakes import HALLUCINATED, FakeEmbedder, FakeGemini, writer_reply
from tests.test_phase_b_cta import checker  # noqa: F401 (fixture: the real CopyChecker)
from tests.test_studio_graph import brand  # noqa: F401 (fixture: indexed sample documents)

CATEGORY = re.compile(r"workflow|process|handoff|approval", re.I)      # what today's lines are about


def examples(prompt: str) -> list[str]:
    part = prompt.split("The call to action is specific", 1)[1].split("fact_ids (per platform)", 1)[0]
    return [" ".join(q.split()) for q in re.findall(r'"([^"]+)"', part)]


@pytest.mark.parametrize("options", [
    list(NEUTRAL_CTAS.values()), neutral_cta_versions("Book a demo"), neutral_cta_versions("Request a demo."),
    neutral_cta_versions("Schedule a demo"), neutral_cta_versions("Talk to sales"), neutral_cta_versions("Learn more"),
    neutral_cta_versions("Book a call"), neutral_cta_versions("Sign up")], ids=lambda o: o[0])
def test_neutral_fallbacks_differ_are_specific_and_pass_the_checker(checker, options):  # noqa: F811
    assert len(options) >= 3 and len({cta_key(c) for c in options}) == len(options)
    for cta in options:
        assert checker.check(CitedLine(text=cta), cta=True).reason is None, cta
        assert screen(cta, frozenset(), cta=True, vocabulary=VOCABULARY) is None, cta     # strict mode
        assert cta_level(cta) == 2 and len(cta) <= CTA_MAX_CHARS and not any(c.isdigit() for c in cta), cta
        assert not CATEGORY.search(cta), cta


def test_every_neutral_example_in_the_writer_prompt_is_usable(checker):  # noqa: F811
    good = [q for q in examples(WRITER_SYSTEM_CITED_NEUTRAL) if q not in ("Learn more", "Book a demo")]
    assert len(good) == 5                                    # as many as today's prompt has
    for cta in good:
        assert checker.check(CitedLine(text=cta), cta=True).ok, cta
        assert cta_level(cta) == 2 and len(cta) <= CTA_MAX_CHARS, cta
    for cta in neutral_cta_versions("Book a demo")[:3]:
        assert cta in good


def test_only_the_examples_differ_from_todays_prompt():
    assert not CATEGORY.search(WRITER_SYSTEM_CITED_NEUTRAL)
    without = [re.sub(r'"[^"]+"', '""', " ".join(p.split())) for p in (WRITER_SYSTEM_CITED, WRITER_SYSTEM_CITED_NEUTRAL)]
    assert without[0] == without[1] and WRITER_SYSTEM_CITED != WRITER_SYSTEM_CITED_NEUTRAL


class Writer(FakeGemini):
    def __init__(self, cta):
        reply = writer_reply([], cta=cta)
        super().__init__(copy=reply)
        self.systems = []

    def stream(self, prompt, *, system=None, **kwargs):
        self.systems.append(system)
        yield from super().stream(prompt, system=system, **kwargs)


def ground(brand, *, memory=None, mode="cited", **options):  # noqa: F811
    docs, index = brand
    writer = Writer("Start a trial")                         # always rejected, so every CTA is a fallback
    grounder = BrandGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode=mode, memory=memory, **options)
    out, _ = grounder.ground(ToolLLMClient(writer, sleep=lambda s: None),
                             CampaignBlueprint.model_validate(HALLUCINATED), g.REQUEST)
    return {b.platform.value: b.cta for b in out.creative_briefs}, set(writer.systems)


@pytest.mark.parametrize("mode", ["cited", "strict"])
def test_a_rejected_cta_gets_a_neutral_version_of_the_preferred_one(brand, mode):  # noqa: F811
    ctas, systems = ground(brand, mode=mode, neutral_ctas=True)
    assert ctas == {"linkedin": "Book a demo for your team", "instagram": "Book a demo around your goals",
                    "youtube": "Book a demo for your project"}
    assert mode == "strict" or systems == {WRITER_SYSTEM_CITED_NEUTRAL}


@pytest.mark.parametrize("neutral, expected", [(True, NEUTRAL_CTAS), (False, SAFE_CTAS)])
def test_without_a_usable_preferred_cta(brand, tmp_path, neutral, expected):  # noqa: F811
    memory = BrandMemory(tmp_path / "m.db")
    memory.remember(BrandRule(key="banned_word", value="demo", statement="Never say demo"))
    assert ground(brand, memory=memory, neutral_ctas=neutral)[0] == expected
    assert set(expected) == {p.value for p in Platform}


def test_the_default_is_todays_text(brand):  # noqa: F811
    ctas, systems = ground(brand)
    assert list(ctas.values()) == cta_versions("Book a demo")[:3] and "Book a workflow demo" in ctas.values()
    assert systems == {WRITER_SYSTEM_CITED}
