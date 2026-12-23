"""A change of tone keeps the hashtags and the cited facts, unless the request removes them.

Live evidence: outputs\\final1. "Make the LinkedIn tone more executive and regenerate the banner"
dropped every LinkedIn hashtag and "It connects to Slack and Google Sheets", and scored 10/10.
"""
from __future__ import annotations

import json
import re

import pytest

from campaignforge.rag.keep import Keep, KeptLine, released
from tests.test_studio_revise import CHANGE, StudioModel, brand, kit, load, read_json, world  # noqa: F401

IDENTITY = "Zentrova Flow is a workflow automation product for B2B operations teams."
SLACK = "It connects to Slack and Google Sheets."
PRICE = "The Team plan costs 49 US dollars per user per month."
TAGS = ["#Operations", "#B2B"]


@pytest.fixture
def scripted(world, monkeypatch):  # noqa: F811
    """The first draft cites three facts; the rewrite is what the live writer did: the identity
    line only, no hashtags. `world.rewrite` overrides fields of the rewritten LinkedIn copy."""
    world.rewrite = {}
    original = StudioModel.stream

    def stream(self, prompt, *, system=None, **kwargs):
        for chunk in original(self, prompt, system=system, **kwargs):
            if "QA reviewer" in (system or "") or "marketing strategist" in (system or ""):
                yield chunk
                continue
            reply, facts = json.loads(chunk.text), self.payloads[-1]["facts"]
            fid = lambda words: next((f["id"] for f in facts if words in f["text"]), "F1")  # noqa: E731
            say = lambda text, words: {"text": text, "fact_ids": [fid(words)]}  # noqa: E731
            for copy in reply["copies"]:
                copy["fact_ids"] = []
                copy["claims"] = [say(IDENTITY, "Zentrova Flow is"), say(SLACK, "Slack"), say(PRICE, "49 US")]
                if self.payloads[-1]["platforms"] == ["linkedin"]:
                    copy.update(claims=[say(IDENTITY, "Zentrova Flow is")], hashtags=[])
                    more = dict(world.rewrite)
                    if "claims" in more:
                        more["claims"] = [say(*c) for c in more["claims"]]
                    copy.update(more)
            chunk.text = json.dumps(reply)
            yield chunk

    monkeypatch.setattr(StudioModel, "stream", stream)
    return world


def post(out, platform="linkedin"):
    return next(b.primary_text for b in load(out).blueprint.creative_briefs if b.platform.value == platform)


def tags(text):
    return re.findall(r"#\w+", text)


def cited(out):
    return [c.text.split(" [")[0] for c in load(out).grounding.cited_lines_by_platform["linkedin"]]


def test_a_tone_change_keeps_hashtags_and_cited_facts(scripted, capsys):
    scripted.run()
    assert tags(post(scripted.out)) == TAGS and cited(scripted.out) == [IDENTITY, SLACK, PRICE]
    capsys.readouterr()
    assert scripted.revise(CHANGE) == 0
    assert tags(post(scripted.out)) == TAGS
    assert cited(scripted.out) == [IDENTITY, SLACK, PRICE]        # "It ..." still follows the product's name
    assert f"{SLACK} [Product Fact Sheet, Page 1]" in post(scripted.out)
    assert "Removed:" not in capsys.readouterr().out
    # the evidence for a kept line is kept too, and the queued posts carry it
    evidence = read_json(scripted.out / "grounding_report.json")["cited_lines_by_platform"]["linkedin"]
    assert all(line["sources"] for line in evidence)
    assert all(SLACK in p["text"] and "#B2B" in p["text"]
               for p in scripted.queue.list_posts() if p["platform"] == "linkedin")


def test_the_writer_is_told_what_to_keep(scripted):
    scripted.run()
    assert scripted.revise(CHANGE) == 0
    context = " ".join(scripted.model.payloads[-1]["conversation_context"])
    assert "#Operations" in context and SLACK in context


def test_a_reworded_fact_is_not_repeated(scripted):
    scripted.run()
    scripted.rewrite = {"claims": [("Zentrova Flow is a workflow automation product for operations teams.", "Zentrova Flow is"),
                                   ("Zentrova Flow connects to Slack and Google Sheets.", "Slack")]}
    assert scripted.revise(CHANGE) == 0
    lines = cited(scripted.out)
    assert sum("Slack" in x for x in lines) == 1, lines
    assert PRICE in lines and IDENTITY not in lines


def test_new_hashtags_do_not_replace_the_old_ones_on_a_tone_change(scripted):
    scripted.run()
    scripted.rewrite = {"hashtags": ["#Leadership", "#Workflow"]}
    assert scripted.revise(CHANGE) == 0
    assert tags(post(scripted.out)) == TAGS


def test_asking_to_remove_them_removes_them_and_lists_them(scripted, capsys):
    scripted.run()
    capsys.readouterr()
    assert scripted.revise("Make the LinkedIn tone more executive, remove the hashtags and the Slack line") == 0
    text, out = post(scripted.out), capsys.readouterr().out
    assert tags(text) == [] and "Slack" not in text and PRICE in text
    for removed in (*TAGS, SLACK):
        assert re.search(rf"^Removed: linkedin.*{re.escape(removed)}", out, re.M)
    deck = kit(scripted.out)["copy_deck.md"].decode("utf-8")
    assert "#Operations" in deck.split("## Warnings")[1].split("\n## ")[0]      # listed for the reviewer


def test_a_kept_line_that_now_fails_the_checks_is_dropped_and_listed(scripted, capsys, monkeypatch):
    """Kept is not exempt: a rule saved since the run ("never mention pricing") still applies."""
    from campaignforge.memory import apply
    scripted.run()
    monkeypatch.setattr(apply, "banned_in", lambda text, words: "dollars" if "dollars" in text else None)
    capsys.readouterr()
    assert scripted.revise(CHANGE) == 0
    assert PRICE not in cited(scripted.out) and SLACK in cited(scripted.out)
    assert re.search(r"^Removed: linkedin.*49 US dollars.*banned word", capsys.readouterr().out, re.M)


def test_the_week_1_command_keeps_them_too(scripted, capsys):
    """The rule lives in campaignforge.revise, so a Week 1 campaign gets it as well."""
    scripted.run()
    (scripted.out / "state.json").unlink()          # now it is a plain campaign folder
    assert scripted.plain(CHANGE) == 0
    text = json.loads((scripted.out / "campaign_blueprint.json").read_text("utf-8"))["creative_briefs"][0]["primary_text"]
    assert tags(text) == TAGS and SLACK in text and PRICE in text


LINES = (KeptLine(IDENTITY, ("s1",)), KeptLine(SLACK, ("s1",)), KeptLine(PRICE, ("s2",)))


@pytest.mark.parametrize("request_text, tags_left, lines_left", [
    ("make the tone more executive", 2, 3),
    ("shorter and punchier for automation leaders", 2, 3),
    ("change the tone to suit B2B automation buyers", 2, 3),
    ("make it more formal without losing the hashtags", 2, 3),
    ("more casual, but don't remove the Slack line", 2, 3),
    ("remove the hashtags", 0, 3),
    ("drop the jargon from it", 2, 3),
    ("use different hashtags", 0, 3),
    ("remove #B2B", 1, 3),
    ("more formal, don't mention the price", 2, 2),
    ("no pricing please", 2, 2),
    ("drop the integrations", 2, 2),
    ("replace the Slack sentence with something new", 2, 2),
    ("remove the hashtags and the price", 0, 2),
    ("remove the hashtags but keep the Slack line", 0, 3),
    ("remove all product facts", 2, 0),
    ("rewrite it from scratch", 0, 0),
])
def test_what_a_request_releases(request_text, tags_left, lines_left):
    left = released(request_text, Keep(tuple(TAGS), LINES))
    assert (len(left.hashtags), len(left.lines)) == (tags_left, lines_left)
