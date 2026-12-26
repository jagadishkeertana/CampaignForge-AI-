"""Three problems of the live BrightDesk run of 2026-12-25, offline with fakes.

1. "Book a call for department", "Book a call on goals", "Book a call for project" shipped with 2/2.
2. The blueprint guessed a help-desk audience from the name "BrightDesk".
3. No command for allowed_words.txt, so "office" and "desk" were rejected in ordinary lines.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from campaignforge.blueprint_generator import PRODUCT_PROMPT, SYSTEM_PROMPT
from campaignforge.company.uploads import MAX_WORDS
from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.rag.cited_copy import CitedLine, CopyChecker, document_terms, product_names
from campaignforge.rag.cta import unfinished_part
from campaignforge.rag.facts import FACTS, blocked_names, chunk_kind, extract_facts
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import (CTA_MAX_CHARS, NEUTRAL_CTAS, SAFE_CTAS, BrandGrounder, cta_versions,
                                        neutral_cta_versions)
from campaignforge.rag.vocabulary import VOCABULARY
from campaignforge.schemas.blueprint import CampaignBlueprint, Platform
from campaignforge.studio import cli as studio_cli
from campaignforge.studio.critic import critique, vet_fixes
from campaignforge.studio.rubric import CTA_SPECIFIC_EXAMPLES, cta_level
from tests import test_studio_graph as g
from tests.company_fakes import RecordingModel, company, pdf, read_json, run_folder, use_model, zentrova_defaults
from tests.rag_fakes import HALLUCINATED, FakeEmbedder, FakeGemini, writer_reply
from tests.test_critic import all_pass_reply, fake_llm, make_state
from tests.test_studio_graph import brand  # noqa: F401 (fixture: indexed sample documents)

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_companies" / "brightdesk"
LIVE = {"linkedin": "Book a call for department", "instagram": "Book a call on goals",
        "youtube": "Book a call for project"}
REQUEST = "Launch a 2-week lead-gen campaign for BrightDesk across LinkedIn, Instagram and YouTube"
ANCHOR = "BrightDesk is a desk booking product for hybrid offices."


# ---------- 1. the call to action ---------------------------------------------------------------
@pytest.mark.parametrize("cta", [*LIVE.values(), "Book a demo for ops team", "Book a call for your", "Sign up for",
                                 "Book a call on goals for your team", "Schedule a call for new project",
                                 "Book 2 calls for project", "book a call for PROJECT!"])
def test_a_cta_without_its_your_is_not_specific(cta):
    assert unfinished_part(cta) and cta_level(cta) == 1


@pytest.mark.parametrize("cta", [
    "Book a call with your team", "Book a seating plan call", "Book a call for your project",
    "Book a call about the project", "Book a demo for operations teams", "Talk to sales about pricing",
    "Book a demo for project managers", "Get the approval checklist", "Plan your team workflow",
    "Book a call about the team's goals", *CTA_SPECIFIC_EXAMPLES, *SAFE_CTAS.values(), *NEUTRAL_CTAS.values(),
    *(c for p in ("Book a demo", "Book a call", "Talk to sales", "Get started", "Learn more", "Sign up")
      for make in (cta_versions, neutral_cta_versions) for c in make(p))])
def test_complete_ctas_stay_specific(cta):
    assert unfinished_part(cta) is None and cta_level(cta) == 2


class Writer(FakeGemini):
    """Writes the live run's call to action first and `then` when asked again."""

    def __init__(self, then):
        super().__init__(copy=self.reply(LIVE))
        self.then, self.payloads = self.reply(then), []

    @staticmethod
    def reply(ctas):
        out = writer_reply([])
        for row in out["copies"]:
            row["cta"] = ctas[row["platform"]]
        return out

    def stream(self, prompt, **kwargs):
        self.payloads.append(json.loads(prompt))
        if "previous_rejections" in self.payloads[-1]:
            self.copy = self.then
        yield from super().stream(prompt, **kwargs)


def ground(brand, then, *, mode="cited", company_run=True):  # noqa: F811
    docs, index = brand
    writer = Writer(then)
    grounder = BrandGrounder(index, FakeEmbedder(), docs_dir=docs, copy_mode=mode, neutral_ctas=company_run)
    out, result = grounder.ground(ToolLLMClient(writer, sleep=lambda s: None),
                                  CampaignBlueprint.model_validate(HALLUCINATED), g.REQUEST)
    return {b.platform.value: b.cta for b in out.creative_briefs}, result, writer.payloads


GOOD = {"linkedin": "Book a call with your team", "instagram": "Book a call about your goals",
        "youtube": "Book a team planning call"}


def test_the_writer_is_told_why_and_its_better_ones_are_kept(brand):  # noqa: F811
    ctas, _, payloads = ground(brand, GOOD)
    told = {r["text"]: r["reason"] for r in payloads[1]["previous_rejections"] if r["field"] == "cta"}
    assert set(told) == set(LIVE.values()) and all('needs "your" or "the"' in r for r in told.values())
    assert ctas == GOOD


@pytest.mark.parametrize("mode", ["cited", "strict"])
def test_repeated_broken_ctas_are_replaced(brand, mode):  # noqa: F811
    ctas, result, _ = ground(brand, LIVE, mode=mode)
    assert list(ctas.values()) == neutral_cta_versions("Book a demo")[:3]
    assert {e.text for e in result.excluded if e.where.endswith(" cta")} >= set(LIVE.values())


def test_the_writer_is_told_to_name_something_from_the_post(brand):  # noqa: F811
    _, _, payloads = ground(brand, GOOD)
    given = payloads[0]["call_to_action"]
    # No finished examples: the live run of 2026-12-25 13:09 copied three of them word for word.
    assert given["shapes"] == ["Book a TOPIC demo"] and str(CTA_MAX_CHARS) in given["rule"]
    assert "that platform's own headline or body" in given["rule"] and not set(neutral_cta_versions("Book a demo")) & set(given)


def test_without_company_the_writer_step_is_unchanged(brand):  # noqa: F811
    ctas, _, payloads = ground(brand, LIVE, company_run=False)
    assert ctas == LIVE and all("call_to_action" not in p for p in payloads)


def with_cta(state, cta):
    briefs = [b.model_copy(update={"cta": cta}) if b.platform == Platform.LINKEDIN else b
              for b in state.blueprint.creative_briefs]
    return state.model_copy(update={"blueprint": state.blueprint.model_copy(update={"creative_briefs": briefs})})


@pytest.mark.parametrize("cta, strength", [*((c, 1) for c in LIVE.values()), ("Book a call for your team", 2)])
def test_the_critic_cannot_give_a_broken_cta_full_marks(tmp_path, cta, strength):
    found = critique(with_cta(make_state(tmp_path), cta), fake_llm(all_pass_reply())[0])[Platform.LINKEDIN]
    assert found.rubric["cta_strength"] == strength
    assert any("not complete English" in f for f in found.fixes) == (strength == 1)
    assert found.score == (9 if strength == 1 else 10)


def test_a_reviewer_cannot_suggest_a_broken_cta(tmp_path):
    state = with_cta(make_state(tmp_path), "Book a call for your team")
    kept, notes = vet_fixes(['Replace the CTA with "Book a call for project"'], state, Platform.LINKEDIN, None)
    assert kept == [] and "Book a call for project" in notes[0]


# ---------- the BrightDesk workspace --------------------------------------------------------------
def make_company(words: bool = True) -> None:
    for command in (["create", "BrightDesk"],
                    ["add-doc", "brightdesk", SAMPLE / "brightdesk_fact_sheet.pdf", "--type", "facts"],
                    ["add-doc", "brightdesk", SAMPLE / "brightdesk_style_guide.pdf", "--type", "brand"],
                    ["add-doc", "brightdesk", SAMPLE / "brightdesk_playbook.pdf", "--type", "playbook"],
                    *([["set-words", "brightdesk", SAMPLE / "allowed_words.txt"]] if words else []),
                    ["ingest", "brightdesk"]):
        assert company(*command) == 0


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ---------- 2. the audience ------------------------------------------------------------------------
OFFICE = {"persona": "Office managers", "industry": "Hybrid workplaces", "company_size": "50-500 employees",
          "pain_points": ["Two people turn up for the same desk"]}
HELP_DESK = {"persona": "Support managers", "industry": "Information Technology and Services",
             "company_size": "50-500 employees", "pain_points": ["Managing increasing ticket volumes"]}


class Planner(RecordingModel):
    """Guesses a help desk from the name, unless it is told what the product is."""

    def __init__(self):
        super().__init__()
        self.plans = []

    def stream(self, prompt, *, system=None, **kwargs):
        if system in (SYSTEM_PROMPT, PRODUCT_PROMPT):
            self.plans.append((system, prompt))
            self.blueprint = copy.deepcopy(self.blueprint) | {
                "target_audience": OFFICE if "desk booking product" in prompt else HELP_DESK}
        yield from super().stream(prompt, system=system, **kwargs)


def run(monkeypatch, *args):
    model = Planner()
    use_model(monkeypatch, model)
    assert studio_cli.main(["run", *args, "--no-research", REQUEST]) == 0
    return model


def test_the_blueprint_is_planned_from_the_verified_product_line(home, monkeypatch):
    make_company()
    [(system, prompt)] = run(monkeypatch, "--company", "brightdesk").plans
    assert system == PRODUCT_PROMPT and ANCHOR in prompt and prompt.endswith(f"Campaign request:\n{REQUEST}")
    assert "6 US dollars" not in prompt and "30 days" not in prompt          # the description only
    folder = run_folder("brightdesk")
    audience = read_json(folder / "campaign_blueprint.json")["target_audience"]
    assert audience == OFFICE
    assert "ticket" not in (folder / "copy_deck.md").read_text("utf-8").casefold()
    event = read_json(folder / "state.json")["events"][0]
    assert event["node"] == "director" and "[Brightdesk Fact Sheet, Page 1]" in event["message"]


def test_without_company_the_blueprint_step_is_unchanged(home, monkeypatch):
    zentrova_defaults()
    [(system, prompt)] = run(monkeypatch).plans
    assert system == SYSTEM_PROMPT and prompt == f"Campaign request:\n{REQUEST}"


def test_no_product_sentence_is_a_warning_not_a_guess_at_one(home, monkeypatch):
    assert company("create", "Plain") == 0
    assert company("add-doc", "plain", pdf(home / "facts.pdf", ["The free trial lasts 12 days."]), "--type", "facts") == 0
    assert company("ingest", "plain") == 0
    [(system, _)] = run(monkeypatch, "--company", "plain").plans
    assert system == SYSTEM_PROMPT
    assert any("audience was guessed" in w for w in read_json(run_folder("plain") / "state.json")["warnings"])


# ---------- 3. set-words ------------------------------------------------------------------------------
# writer_retry.first_attempt_rejections of outputs/companies/brightdesk/runs/20261225-125712-dd9cc8.
REJECTED = {                                              # line -> does the sample word list save it?
    "Where does booking a space for your project get stuck?": True,
    "Learn about booking a space for your team.": True,
    "Finding a place to sit takes valuable focus away from important projects.": False,       # claim word
    "Manual desk booking creates unnecessary friction for your team members.": True,
    "Modern teams deserve a smarter way to manage office space.": True,
    "Stop managing chaotic office seating by hand": True,
    "Discover a better way to coordinate office space.": True,
    "Simplify where people sit in your office.": False,                                       # promise
    "Reserve desks from a floor map.": False,                                                 # product feature
    "Support hybrid teams with ease today.": False,                                           # promise
    "How do you handle office desk bookings?": True,
    "See how to manage office seating.": True,
    "Is scheduling office space taking too long?": True,
    "Morning desk coordination slows your team down.": True,
    "Manual seating charts waste valuable minutes.": False,                                   # claim word
    "Teams deserve a better booking method.": True,
    "brightdesk": False,                                                                      # x3, a hashtag
}


def checker(words=()):
    chunks = load_folder(SAMPLE)
    vocabulary = VOCABULARY | set(words)
    facts = extract_facts(chunks, [c.chunk_id for c in chunks if chunk_kind(c) == FACTS])
    return facts, CopyChecker(facts, blocked_names(chunks), document_terms(chunks), vocabulary,
                              names=product_names(chunks, vocabulary))


def sample_words():
    return (SAMPLE / "allowed_words.txt").read_text("utf-8").split()


@pytest.mark.parametrize("text, saved", REJECTED.items())
def test_which_live_rejections_the_word_list_saves(text, saved):
    assert not checker()[1].check(CitedLine(text=text)).ok
    assert checker(sample_words())[1].check(CitedLine(text=text)).ok == saved


def test_every_fact_can_still_be_cited_with_the_word_list():
    facts, check = checker(sample_words())
    usable = [f for f in facts if not f.negated]
    assert len(usable) == 4
    for f in usable:
        assert check.check(CitedLine(text=f.text, fact_ids=[f.fact_id])).ok, f.text


def test_set_words_is_used_by_the_next_run_without_an_ingest(home, monkeypatch, capsys):
    make_company(words=False)
    grounder_words = lambda: studio_cli.make_deps(  # noqa: E731
        args := studio_cli.parse_args(["run", "--company", "brightdesk", "x"]), "cited",
        studio_cli.use_company(args)).grounder._extra_words()
    use_model(monkeypatch, RecordingModel())
    assert grounder_words() == frozenset()
    assert company("set-words", "brightdesk", SAMPLE / "allowed_words.txt") == 0
    assert "15 allowed words saved" in capsys.readouterr().out and grounder_words() == set(sample_words())
    (home / "short.txt").write_text("\ufeffOffice\r\nDESK office", "utf-8")            # replaces; BOM, case, repeats
    assert company("set-words", "brightdesk", home / "short.txt") == 0 and grounder_words() == {"office", "desk"}


@pytest.mark.parametrize("data, message", [
    (b"", "is empty"), (b"  \n", "no words"), (b"\xff\xfe\x00o", "not a plain UTF-8"), (b"office, desk", "'office,'"),
    (b"24 hours", "'24'"), (b"# comment", "'#'"), (b"office brightdesk", "names cannot be allowed words"),
    (b"BrightDesks", "names cannot be allowed words"), (b"studio", "names cannot be allowed words"),
    (" ".join("a" * (n % 25 + 1) + chr(97 + n // 25) for n in range(MAX_WORDS + 1)).encode(), "the limit is 500"),
    (b"a " * 40_000, "over the")])
def test_a_bad_word_list_changes_nothing(home, capsys, data, message):
    make_company()
    saved = Path("outputs/companies/brightdesk/docs/allowed_words.txt")
    before = saved.read_bytes()
    (home / "words.txt").write_bytes(data)
    assert company("set-words", "brightdesk", home / "words.txt") == 1
    assert message in capsys.readouterr().err
    assert saved.read_bytes() == before and not list(saved.parent.glob(".words*"))


def test_claim_words_are_named_and_stay_blocked(home, capsys):
    make_company()
    (home / "words.txt").write_text("office free hours", "utf-8")
    assert company("set-words", "brightdesk", home / "words.txt") == 0
    assert "still only allowed in a cited line: free, hours" in capsys.readouterr().out
    assert not checker(["free", "hours"])[1].check(CitedLine(text="Get free hours for your team")).ok


def test_words_set_before_the_documents_are_checked_at_ingest(home, capsys):
    assert company("create", "BrightDesk") == 0
    (home / "words.txt").write_text("brightdesk", "utf-8")
    assert company("set-words", "brightdesk", home / "words.txt") == 0
    assert company("add-doc", "brightdesk", SAMPLE / "brightdesk_fact_sheet.pdf", "--type", "facts") == 0
    assert company("ingest", "brightdesk") == 0
    assert "allowed_words.txt holds product or plan names: brightdesk" in capsys.readouterr().out


def test_set_words_only_changes_its_own_company(home):
    make_company()
    assert company("create", "Other") == 0
    assert company("set-words", "other", SAMPLE / "allowed_words.txt") == 0
    (home / "w.txt").write_text("garden", "utf-8")
    assert company("set-words", "other", home / "w.txt") == 0
    assert Path("outputs/companies/brightdesk/docs/allowed_words.txt").read_text("utf-8").split() == sample_words()
