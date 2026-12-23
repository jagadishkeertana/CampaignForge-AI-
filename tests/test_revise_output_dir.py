"""`studio revise --output-dir`: change a finished run that has no session (API, UI, or a plain run)."""
from __future__ import annotations

import json
import os
from datetime import datetime

import pytest

from campaignforge.studio import cli as studio_cli
from campaignforge.studio.preflight import prepare_output_dir
from campaignforge.tools.publisher import PublishQueue
from tests.test_api import REQUEST, make_client, wait
from tests.test_studio_revise import (CHANGE, NEW_HEADLINE, brand, fail_linkedin, headline, kit,  # noqa: F401
                                      linkedin_posts, load, read_json, world)


@pytest.fixture
def cli(world, brand):  # noqa: F811
    """The command with no --session, on any folder."""
    def call(folder, text, *extra):
        return studio_cli.main(["revise", "--docs", str(brand[0]), "--rag-index", str(brand[1]), "--no-memory",
                                "--sessions-dir", str(world.sessions), "--output-dir", str(folder), *extra, text])
    return call


@pytest.fixture
def bare_run(world, brand):  # noqa: F811
    assert studio_cli.main(["run", "--no-research", "--output-dir", str(world.out), "--docs", str(brand[0]),
                            "--rag-index", str(brand[1]), "--no-memory", "--sessions-dir", str(world.sessions),
                            REQUEST]) == 0
    assert not world.sessions.exists() and not (world.out / "session.json").exists()
    return world


def test_a_run_started_from_the_api_can_be_revised(tmp_path, world, brand, cli):  # noqa: F811
    with make_client(tmp_path, brand) as client:
        job = client.post("/campaigns", json={"request": REQUEST}).json()
        assert wait(client, job["id"])["status"] == "done"
    [folder] = [p for p in (tmp_path / "api").iterdir() if p.is_dir()]
    assert cli(folder, CHANGE) == 0
    assert headline(load(folder), "linkedin") == NEW_HEADLINE
    assert NEW_HEADLINE in kit(folder)["copy_deck.md"].decode("utf-8")
    queue = PublishQueue(folder / "publish_queue.db", folder / "banners")
    posts = [p for p in queue.list_posts() if p["platform"] == "linkedin"]
    assert len(posts) == 3 and all(p["text"].startswith(NEW_HEADLINE) for p in posts)


def test_later_turns_remember_the_earlier_ones(bare_run, cli):
    assert cli(bare_run.out, CHANGE) == 0
    memory = read_json(bare_run.out / "session.json")
    assert memory["turns"][0]["text"] == REQUEST and memory["tone"] == {"linkedin": "more executive"}
    assert cli(bare_run.out, "Regenerate the LinkedIn post text") == 0
    last = bare_run.model.payloads[-1]
    context = " ".join(last["conversation_context"])
    assert CHANGE in context and "linkedin tone: more executive" in context
    assert last["tone_by_platform"]["linkedin"] == "more executive"


def test_held_posts_are_still_found_on_the_next_turn(bare_run, cli):
    fail_linkedin(bare_run)
    assert cli(bare_run.out, CHANGE) == 0
    assert {p["status"] for p in linkedin_posts(bare_run)} == {"needs_review"}
    (bare_run.out / "session.json").unlink()                    # even when the memory is lost
    bare_run.model.critic.policy = lambda platform, call: 10
    assert cli(bare_run.out, "Make the LinkedIn tone more casual") == 0
    posts = linkedin_posts(bare_run)
    assert len(posts) == 3 and {p["status"] for p in posts} == {"pending_approval"}


def test_a_run_that_has_a_session_keeps_using_it(world, cli):  # noqa: F811
    """One memory per campaign: --output-dir and --session s1 see the same turns."""
    world.run()
    assert cli(world.out, CHANGE) == 0
    assert not (world.out / "session.json").exists()
    assert CHANGE in [t.text for t in world.session().turns]


def test_a_named_session_of_an_overwritten_run_is_not_used(world, cli):  # noqa: F811
    world.run()
    [named] = world.sessions.glob("*.json")
    old = (world.out / "state.json").stat().st_mtime - 60
    os.utime(named, (old, old))                                  # the folder was rerun after s1
    assert cli(world.out, CHANGE) == 0
    assert (world.out / "session.json").is_file()
    assert CHANGE not in [t.text for t in world.session().turns]


def test_a_moved_folder_can_still_be_revised(bare_run, cli, tmp_path):
    assert cli(bare_run.out, CHANGE) == 0
    moved = tmp_path / "moved"
    bare_run.out.rename(moved)
    assert cli(moved, "Make the LinkedIn tone more casual") == 0
    assert read_json(moved / "session.json")["campaign"]["output_dir"] == str(moved)
    files = kit(moved)                          # state.json names the old folder; the files are here
    assert len([n for n in files if n.startswith("banners/")]) == 3
    assert files["schedule.csv"] == (moved / "schedule.csv").read_bytes()
    assert load(moved).kit_zip == moved / "kit.zip"


@pytest.mark.parametrize("prepare, message", [
    (lambda d: None, "is not a studio run"),
    (lambda d: d.mkdir(), "is not a studio run"),
])
def test_a_folder_without_a_run_is_refused_and_left_alone(world, cli, tmp_path, capsys, prepare, message):  # noqa: F811
    folder = tmp_path / "nothing"
    prepare(folder)
    before = folder.exists()
    assert cli(folder, CHANGE) == 1
    assert message in capsys.readouterr().err
    assert folder.exists() == before and (not before or not list(folder.iterdir()))


def test_session_or_output_dir_but_not_both_or_neither(world, cli, capsys):  # noqa: F811
    with pytest.raises(SystemExit) as both:
        cli(world.out, CHANGE, "--session", "s1")
    with pytest.raises(SystemExit) as neither:
        studio_cli.main(["revise", CHANGE])
    assert both.value.code == neither.value.code == 2
    assert "--output-dir" in capsys.readouterr().err


def test_overwriting_a_run_sets_its_memory_aside(tmp_path):
    (tmp_path / "state.json").write_text("{}", "utf-8")
    (tmp_path / "session.json").write_text(json.dumps({"session_id": "session"}), "utf-8")
    prepare_output_dir(tmp_path, overwrite=True, now=datetime(2026, 12, 23, 10, 0))
    assert not (tmp_path / "session.json").exists()
    assert (tmp_path / "session.20261223-100000.bak.json").is_file()


def test_it_is_documented():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for name in ("README.md", "docs/MEMORY.md"):
        assert "studio revise --output-dir" in (root / name).read_text("utf-8")
