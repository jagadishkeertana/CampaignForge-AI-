"""Phase B fix 1 (specific CTAs) and fix 6 (critic suggestions pass our own copy rules).

v3 evidence: every one of 372 published CTAs was "Book a demo" (CTA specificity 0%). The critic
suggested "Book a 15-minute workflow demo" 87 times (the rubric anchor's own example) and
"Start the 14-day free trial" 3 times; CopyChecker rejects both in uncited text, and the brand
playbook's "The preferred call to action is Book a demo." kept the writer on the generic CTA.
Offline: the sample corpus checker, fake LLMs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from campaignforge.rag.cited_copy import CitedLine, CopyChecker, document_terms, product_names
from campaignforge.rag.facts import FACTS, blocked_names, doc_kind, extract_facts
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import WRITER_SYSTEM_CITED, BrandGrounder
from campaignforge.rag.sample_corpus import write_corpus
from campaignforge.rag.vocabulary import VOCABULARY
from campaignforge.memory.rules import BrandRule
from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.critic import CRITIC_SYSTEM, critique, vet_fixes
from campaignforge.studio.rubric import CTA_ANCHOR, CTA_SPECIFIC_EXAMPLES, cta_level

try:
    from tests.rag_fakes import FakeEmbedder
    from tests.test_critic import fake_llm, make_state, reply, rubric
except ImportError:  # pragma: no cover
    from rag_fakes import FakeEmbedder
    from test_critic import fake_llm, make_state, reply, rubric

LI, IG, YT = Platform.LINKEDIN, Platform.INSTAGRAM, Platform.YOUTUBE
ALLOWED = Path(__file__).resolve().parents[1] / "data" / "brand_docs"


@pytest.fixture(scope="module")
def checker(tmp_path_factory):
    """The checker the evals use: sample corpus facts, names, document terms, allowed words."""
    folder = tmp_path_factory.mktemp("corpus")
    write_corpus(folder)
    chunks = load_folder(folder)
    facts = extract_facts(chunks, [c.chunk_id for c in chunks if doc_kind(c.doc_name) == FACTS])
    vocabulary = VOCABULARY | BrandGrounder(folder / "none.npz", FakeEmbedder(), docs_dir=ALLOWED)._extra_words()
    return CopyChecker(facts, blocked_names(chunks), document_terms(chunks), vocabulary,
                       names=product_names(chunks, vocabulary))


def _two_line(anchor: str) -> str:
    return anchor.split("  2 =", 1)[1].split("  1 =", 1)[0]


# ---------- fix 1: the anchor, the writer prompt and the checker agree ----------------------
def test_every_specific_cta_example_passes_the_checker_and_scores_specific(checker):
    for cta in CTA_SPECIFIC_EXAMPLES:
        assert checker.check(CitedLine(text=cta), cta=True).ok, cta
        assert cta_level(cta) == 2, cta


def test_every_quoted_example_of_a_2_in_the_shared_anchor_is_usable(checker):
    """The critic and the judge share CTA_ANCHOR; nothing it calls a 2 may be uncitable."""
    examples = [" ".join(x.split()) for x in re.findall(r'"([^"]+)"', _two_line(CTA_ANCHOR))]
    assert examples, "the anchor lists examples"
    for text in examples:
        if text == "Book a demo":   # named as the preferred CTA that the 2 makes specific
            continue
        assert checker.check(CitedLine(text=text), cta=True).ok, text
        assert cta_level(text) == 2, text
    assert "15-minute" not in CTA_ANCHOR and "14-day" not in CTA_ANCHOR
    assert CTA_ANCHOR in CRITIC_SYSTEM   # the critic is graded on the same text


def test_anchor_forbids_numbers_trials_and_invented_offers():
    two = " ".join(_two_line(CTA_ANCHOR).split())
    for word in ("number", "price", "trial", "product name", "claim word", "documents do not mention"):
        assert word in two
    assert "CAP: a generic CTA" in CTA_ANCHOR   # "Book a demo" still scores at most 1


def test_writer_prompt_asks_for_a_specific_cta_within_the_uncited_rules(checker):
    lowered = " ".join(WRITER_SYSTEM_CITED.casefold().split())
    assert "call to action is specific" in lowered
    assert "preferred call to action" in lowered and "make it specific" in lowered
    for phrase in ("no number", "trial", "product name", "offers nothing the facts do not mention"):
        assert phrase in lowered
    quoted = re.findall(r'"([^"]+)"', WRITER_SYSTEM_CITED.split("The call to action is specific", 1)[1]
                        .split("fact_ids (per platform)", 1)[0])
    quoted = [" ".join(q.split()) for q in quoted]
    good = [q for q in quoted if q not in ("Learn more", "Book a demo")]
    assert good
    for text in good:
        assert checker.check(CitedLine(text=text), cta=True).ok, text
        assert cta_level(text) == 2, text


def test_specific_version_of_the_preferred_cta_passes_and_the_rejected_ones_still_fail(checker):
    assert checker.check(CitedLine(text="Book a workflow demo"), cta=True).ok
    assert "number" in checker.check(CitedLine(text="Book a 15-minute workflow demo"), cta=True).reason
    assert checker.check(CitedLine(text="Start the 14-day free trial"), cta=True).reason


# ---------- fix 6: the critic's suggestions pass our own rules -----------------------------
REJECTED_CTA = 'Change the cta to "Book a 15-minute workflow demo".'
REJECTED_HOOK = 'Change the hook to "Watch how Zentrova Flow automates operations in seconds."'
GOOD_HEADLINE = 'Change the headline to "Where do approvals get stuck?"'


def test_critique_drops_suggestions_the_checker_rejects_and_keeps_good_ones(tmp_path, checker):
    state = make_state(tmp_path)
    llm, _ = fake_llm(reply(rubric(LI, 7, fixes=[REJECTED_CTA, GOOD_HEADLINE]),
                            rubric(IG), rubric(YT, 7, fixes=[REJECTED_HOOK])))
    result = critique(state, llm, checker=checker)
    li, yt = result[LI], result[YT]
    # The sample blueprint's own lines fail hard checks with this checker, so hard-failure fixes
    # fill the slots first (MAX_FIXES); the good suggestion is not dropped, only outranked.
    assert not any("approvals get stuck" in n for n in li.dropped_fixes)
    for c in (li, yt):
        text = " ".join(c.fixes)
        assert "15-minute" not in text and "Zentrova" not in text and "in seconds" not in text
    assert any(f.startswith("Make the linkedin CTA specific") for f in li.fixes)
    assert any(f.startswith("Rewrite the youtube hook") for f in yt.fixes)
    assert len(li.dropped_fixes) == 1 and "'Book a 15-minute workflow demo'" in li.dropped_fixes[0]
    assert "number" in li.dropped_fixes[0]
    assert len(yt.dropped_fixes) == 1 and "hook" in yt.dropped_fixes[0]
    assert result[IG].dropped_fixes == []
    assert not li.passed   # scoring is unchanged; only the advice is cleaned


def test_no_kept_fix_quotes_text_the_checker_rejects(tmp_path, checker):
    fixes = [REJECTED_CTA, REJECTED_HOOK, GOOD_HEADLINE, 'Change the CTA to "Start the 14-day free trial".',
             'Replace the description with "Guaranteed results for every customer."',
             "Replace the description with a line about approvals."]
    state = make_state(tmp_path)
    kept, notes = vet_fixes(fixes, state, LI, checker)
    for fix in kept:
        for quoted in re.findall(r'"([^"]+)"', fix):
            assert checker.check(CitedLine(text=quoted), cta="cta" in fix.casefold()).ok, fix
    assert "Replace the description with a line about approvals." in kept   # no quote: an instruction
    assert len(notes) == 4


def test_vet_fixes_keeps_quotes_of_the_assets_own_text(tmp_path, checker):
    state = make_state(tmp_path, briefs={"linkedin": {"headline": "Close your forecasts at 15 days"}})
    fix = 'Replace the linkedin headline "Close your forecasts at 15 days" with a concrete question.'
    kept, notes = vet_fixes([fix], state, LI, checker)
    assert kept == [fix] and notes == []


def test_vet_fixes_checks_banned_words_and_the_cta_length(tmp_path, checker):
    state = make_state(tmp_path)
    kept, notes = vet_fixes(['Change the CTA to "Book a seamless workflow demo"',
                             'Change the CTA to "Book a workflow demo for operations leaders today"'],
                            state, LI, checker, banned_words={"seamless"})
    assert len(notes) == 2 and "banned word 'seamless'" in notes[0] and "at most 30 characters" in notes[1]
    assert kept == ["Make the linkedin CTA specific: one action and a concrete object from the copy, "
                    "with no number, duration, price, trial or product name."]


def test_vet_fixes_without_a_checker_changes_nothing(tmp_path):
    state = make_state(tmp_path)
    assert vet_fixes([REJECTED_CTA], state, LI, None) == ([REJECTED_CTA], [])


def test_banned_word_rules_reach_the_vetting(tmp_path, checker):
    state = make_state(tmp_path)
    rules = [BrandRule(key="banned_word", value="seamless", statement="Never say seamless")]
    llm, _ = fake_llm(reply(rubric(LI, 7, fixes=['Change the headline to "Seamless approvals for ops teams"']),
                            rubric(IG), rubric(YT)))
    result = critique(state, llm, brand_rules=rules, checker=checker)
    assert "Seamless approvals" not in " ".join(result[LI].fixes)
    assert "banned word" in result[LI].dropped_fixes[0]


# ---------- the loop: a dropped suggestion is a warning and never reaches the writer ---------
def test_studio_loop_warns_and_keeps_rejected_suggestions_from_the_writer(tmp_path):
    from tests import test_studio_graph as g

    class CtaCritic(g.FakeCritic):
        def stream(self, prompt, **kwargs):
            for chunk in super().stream(prompt, **kwargs):
                data = json.loads(chunk.text)
                for row in data["critiques"]:
                    if self.calls == 1:
                        row["cta_strength"] = 0
                        row["brand_tone"] = 0
                        row["fixes"] = [REJECTED_CTA]
                yield chunk.model_copy(update={"text": json.dumps(data)})

    class RecordingWriter(g.CountingWriter):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.prompts = []

        def stream(self, prompt, *, system=None, **kwargs):
            self.prompts.append(prompt)
            yield from super().stream(prompt, system=system, **kwargs)

    brand_root = tmp_path / "brand"
    from campaignforge.rag.ingest import load_folder as load
    from campaignforge.rag.sample_docs import write_samples
    from campaignforge.rag.store import HybridIndex
    write_samples(brand_root / "docs")
    HybridIndex.build(load(brand_root / "docs"), FakeEmbedder()).save(brand_root / "index.npz")
    writer = RecordingWriter()
    state, *_ = g.studio(tmp_path, (brand_root / "docs", brand_root / "index.npz"),
                         critic=CtaCritic(), writer=writer, max_rounds=1)
    assert state.revision_round == 1
    dropped = [w for w in state.warnings if "reviewer suggestion for the CTA" in w]
    assert dropped and all("15-minute" in w and "number" in w for w in dropped)
    rewrite_prompts = [p for p in writer.prompts if "Reviewer fixes for" in p]
    assert rewrite_prompts
    assert all("15-minute" not in p for p in rewrite_prompts)
    assert any("CTA specific" in p for p in rewrite_prompts)
