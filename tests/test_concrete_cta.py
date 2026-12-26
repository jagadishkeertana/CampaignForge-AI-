"""--company runs: the call to action names something from its own post.

Live evidence: outputs\\companies\\brightdesk\\runs\\20261225-130941-78a703 shipped "Book a call about
your team", "... your goals" and "... your project". The writer had copied them from an example list
in its request. Offline: a fake writer gives that run's accepted copy again.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from campaignforge.llm.tool_client import ToolLLMClient
from campaignforge.memory.long_term import BrandMemory
from campaignforge.memory.rules import BrandRule
from campaignforge.rag.cta import field_words, names_part_of, topic_ctas, topics, unfinished_part
from campaignforge.rag.ingest import load_folder
from campaignforge.rag.pipeline import CTA_MAX_CHARS, NEUTRAL_CTAS, BrandGrounder, cta_key, neutral_cta_versions
from campaignforge.rag.store import HybridIndex
from campaignforge.schemas.blueprint import CampaignBlueprint
from campaignforge.studio.rubric import cta_level
from tests.rag_fakes import HALLUCINATED, FakeEmbedder, FakeGemini

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_companies" / "brightdesk"
REQUEST = "Launch a 2-week lead-gen campaign for BrightDesk across LinkedIn, Instagram and YouTube"
VAGUE = {"linkedin": "Book a call about your team", "instagram": "Book a call about your goals",
         "youtube": "Book a call about your project"}
CONCRETE = {"linkedin": "Book a desk assignment call", "instagram": "Book a call about desk booking",
            "youtube": "Book a desk booking call"}
POSTS = {   # the accepted lines of the live run
    "linkedin": ("Why do desk assignments stall your morning routine?", "",
                 ["Spreadsheets and outdated notes leave teams guessing about seating availability.",
                  "Operational delays frustrate staff members who want to settle down quickly.",
                  "Manual assignments lack clarity for managers coordinating hybrid attendance.",
                  "Digital mapping tools transform how facilities handle workplace capacity."]),
    "instagram": ("Is desk booking breaking your workflow?", "",
                  ["Spreadsheets cause unnecessary planning delays.", "Morning chaos slows down staff arrival."]),
    "youtube": ("Where do desk booking requests get stuck?", "Are spreadsheets slowing down your morning planning?",
                ["Notes get lost on busy desks.", "Staff wait for seating confirmation.",
                 "Managers juggle scattered desk bookings."])}
NOTHING = dict.fromkeys(POSTS, ("Why does the morning start slowly?", "", ["People wait for answers."]))
WORDS = (SAMPLE / "allowed_words.txt").read_text("utf-8")
FIELD = field_words(WORDS.split(), "BrightDesk is a desk booking product for hybrid offices.")


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    folder = tmp_path_factory.mktemp("brightdesk")
    shutil.copytree(SAMPLE, folder / "docs")
    HybridIndex.build(load_folder(folder / "docs"), FakeEmbedder()).save(folder / "index.npz")
    return folder


def ground(home, ctas, *, posts=POSTS, company=True, words=WORDS, mode="cited", memory=None, kept=(), facts=("F1",)):
    (home / "docs" / "allowed_words.txt").write_text(words, "utf-8")
    copies = [{"platform": p, "headline": head, "hook": hook, "body": body, "description": "Discover a calmer morning.",
               "hashtags": ["#workplace"], "fact_ids": list(facts), "cta": ctas[p]} for p, (head, hook, body) in posts.items()]
    grounder = BrandGrounder(home / "index.npz", FakeEmbedder(), docs_dir=home / "docs", copy_mode=mode, memory=memory,
                             neutral_ctas=company, ensure_product_line=True)
    grounder.kept_ctas = tuple(kept)
    out, result = grounder.ground(ToolLLMClient(FakeGemini(copy={"copies": copies}), sleep=lambda s: None),
                                  CampaignBlueprint.model_validate(HALLUCINATED), REQUEST)
    return {b.platform.value: b.cta for b in out.creative_briefs}, result


# ---------- the whole step ------------------------------------------------------------------------
def test_the_live_run_gets_three_ctas_from_its_own_posts(home):
    ctas, result = ground(home, VAGUE)
    assert ctas == CONCRETE
    for name, cta in ctas.items():
        head, hook, body = POSTS[name]
        assert names_part_of(cta, [head, hook, *body]) and cta_level(cta) == 2 and len(cta) <= CTA_MAX_CHARS
        assert any(w.startswith(f"{name}: the call to action") and VAGUE[name] in w and cta in w for w in result.warnings)


def test_without_company_the_written_ctas_are_kept(home):
    ctas, result = ground(home, VAGUE, company=False)
    assert ctas == VAGUE and not any("named nothing" in w for w in result.warnings)


def test_a_rejected_cta_also_becomes_a_concrete_one(home):
    assert ground(home, dict.fromkeys(VAGUE, "Start a free trial"))[0] == CONCRETE


def test_a_written_cta_that_names_something_from_the_post_is_kept(home):
    own = {"linkedin": "Book a call about seating", "instagram": "Book a desk planning call",
           "youtube": "Book a call about desk booking"}
    assert ground(home, own)[0] == own


def test_nothing_to_name_keeps_the_fallback(home):
    ctas, _ = ground(home, dict.fromkeys(VAGUE, "Start a free trial"), posts=NOTHING, facts=("F4",), words="chair")
    assert list(ctas.values()) == neutral_cta_versions("Book a call")[:3]


def test_a_topic_the_checker_rejects_keeps_the_fallback(home):
    """Without the word list, "desk" and "booking" need a cited fact, also in a call to action."""
    ctas, _ = ground(home, VAGUE, words="chair")
    assert ctas == VAGUE


def test_a_banned_word_is_never_put_into_a_cta(home, tmp_path):
    memory = BrandMemory(tmp_path / "m.db")
    memory.remember(BrandRule(key="banned_word", value="desk", statement="Never say desk"))
    ctas, _ = ground(home, VAGUE, memory=memory)
    assert all("desk" not in c for c in ctas.values())
    assert ctas["linkedin"] == "Book a hybrid attendance call" and len(set(ctas.values())) == 3


def test_a_cta_another_platform_keeps_is_not_used_again(home):
    ctas, _ = ground(home, VAGUE, kept=["Book a call about DESK booking!", "Book a desk assignment call"])
    keys = [cta_key(c) for c in ctas.values()]
    assert len(set(keys)) == 3 and not {"book a call about desk booking", "book a desk assignment call"} & set(keys)


def test_the_same_post_everywhere_still_gives_different_ctas(home):
    ctas, _ = ground(home, VAGUE, posts=dict.fromkeys(POSTS, POSTS["instagram"]))
    assert len({cta_key(c) for c in ctas.values()}) == 3
    assert list(ctas.values())[:2] == ["Book a call about desk booking", "Book a desk booking call"]
    assert ctas["youtube"] == VAGUE["youtube"]                       # no third form: today's one stays


def test_no_usable_preferred_cta_names_the_topic_too(home, tmp_path):
    memory = BrandMemory(tmp_path / "m.db")
    memory.remember(BrandRule(key="banned_word", value="call", statement="Never say call"))
    ctas, _ = ground(home, NEUTRAL_CTAS, memory=memory)
    assert ctas == {"linkedin": "Plan your desk assignments", "instagram": "Explore your desk booking",
                    "youtube": "Map your booking requests"}


# ---------- finding a topic ------------------------------------------------------------------------
@pytest.mark.parametrize("line, found", [
    ("Why do desk assignments stall your morning?", ["desk assignments"]),
    ("Draw a seating plan by hand. [Brightdesk Fact Sheet, Page 1]", ["seating plan"]),
    ("Office policies change often", ["office policies"]),
    ("Your teams guessing about the desk", []), ("The desk, booking and all", []), ("The office is busy", []),
    ("Desk confusion slows people down", []), ("BrightDesk is a booking product", []), ("Office IT planning", []),
    ("Marketing planning takes time", []),                                      # not this company's field
])
def test_topics_are_only_clear_things_of_the_companys_field(line, found):
    assert [t.text for t in topics([line], FIELD)] == found


@pytest.mark.parametrize("preferred, expected", [
    ("Book a call", ["Book a call about office policies", "Book an office policy call"]),
    ("Book a demo.", ["Book an office policy demo"]), ("Talk to sales", ["Talk to sales about office policies"]),
    ("Learn more", ["Learn more about office policies"]), ("Get started", ["Get started with office policies"]),
    ("Sign up", []), ("Start your free trial", []), (None, ["Plan your office policies"])])
def test_a_topic_goes_into_the_brands_own_action(preferred, expected):
    made = topic_ctas(preferred, topics(["Office policies change often"], FIELD), "Plan")
    assert made == expected and all(unfinished_part(c) is None for c in made)


def test_a_single_thing_never_follows_about_without_its_article():
    [topic] = topics(["Draw a seating plan by hand"], FIELD)
    assert topic_ctas("Book a call", [topic], "Plan") == ["Book a seating plan call"]


def test_the_action_is_not_said_twice():
    assert topic_ctas("Book a call", topics(["Where do booking requests go?"], FIELD), "Plan") == []


@pytest.mark.parametrize("cta", [*VAGUE.values(), *NEUTRAL_CTAS.values(), *neutral_cta_versions("Book a demo"), "Learn more"])
def test_your_team_and_your_goals_name_nothing(cta):
    assert not names_part_of(cta, ["Your team plans its goals, and the project needs a call or a demo."])
