from datetime import datetime, timedelta, timezone

import pytest

from campaignforge.llm.tool_types import ToolCall
from campaignforge.tools.publisher import PublishQueue, build_publish_tool
from campaignforge.tools.registry import ToolError, ToolRegistry

NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
SOON = "2030-01-02T10:00:00+05:30"


@pytest.fixture
def env(tmp_path):
    banners = tmp_path / "banners"
    banners.mkdir()
    (banners / "ok.png").write_bytes(b"png")
    (tmp_path / "secret.png").write_bytes(b"png")
    queue = PublishQueue(tmp_path / "q.db", banners, now=lambda: NOW)
    registry = ToolRegistry()
    registry.register(build_publish_tool(queue))

    def post(**changes):
        args = {"platform": "linkedin", "text": "Join us", "scheduled_at": SOON}
        return registry.execute(
            ToolCall(name="schedule_post", args={**args, **changes})
        )

    return queue, post


def test_post_is_queued_for_approval_in_utc(env):
    queue, post = env
    data = post().data
    assert data["status"] == "pending_approval"
    assert data["scheduled_at_utc"] == "2030-01-02T04:30:00+00:00"
    assert len(queue.list_posts()) == 1


def test_repeating_a_call_does_not_duplicate(env):
    queue, post = env
    post()
    again = post(text="  Join us  ", scheduled_at="2030-01-02T04:30:59Z")
    assert again.data["outcome"] == "already_queued"
    assert len(queue.list_posts()) == 1


def test_different_text_in_same_slot_is_refused(env):
    queue, post = env
    post()
    assert "post 1 already uses" in post(text="Other").error


def test_instagram_waits_for_banner_then_needs_approval(env):
    queue, post = env
    first = post(platform="instagram")
    assert first.data["status"] == "needs_banner"
    with pytest.raises(ToolError):
        queue.approve(1)
    second = post(platform="instagram", banner_path="ok.png")
    assert second.data["outcome"] == "banner_updated"
    queue.approve(1)
    assert queue.list_posts()[0]["status"] == "approved"


def test_new_banner_removes_approval(env):
    queue, post = env
    post()
    queue.approve(1)
    assert post(banner_path="ok.png").data["status"] == "pending_approval"


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"text": "   "}, "empty"),
        ({"text": "x" * 3001}, "3000"),
        ({"platform": "instagram", "text": "#a #b #c #d #e #f"}, "hashtags"),
        ({"platform": "youtube"}, "title"),
        ({"platform": "youtube", "title": "t" * 101}, "100"),
        ({"platform": "youtube", "title": "T", "text": "é" * 2501}, "bytes"),
        ({"platform": "youtube", "title": "<T>"}, "contain"),
        ({"title": "T"}, "only for youtube"),
        ({"scheduled_at": "2030-01-01T10:00:00Z"}, "past"),
        ({"scheduled_at": "2032-01-01T10:00:00Z"}, "ahead"),
        ({"scheduled_at": "2030-01-02T10:00:00"}, "timezone"),
        ({"scheduled_at": "tomorrow"}, "scheduled_at"),
        ({"banner_path": "../secret.png"}, "banner_path"),
        ({"banner_path": "missing.png"}, "banner_path"),
        ({"platform": "tiktok"}, "platform"),
    ],
)
def test_bad_posts_are_rejected(env, changes, message):
    queue, post = env
    result = post(**changes)
    assert not result.ok
    assert message in result.error
    assert queue.list_posts() == []


def test_cannot_approve_late_or_unknown_posts(env):
    queue, post = env
    post()
    with pytest.raises(ToolError, match="no post"):
        queue.approve(99)
    queue._now = lambda: NOW + timedelta(days=5)
    with pytest.raises(ToolError, match="passed"):
        queue.approve(1)
    queue.delete(1)
    assert queue.list_posts() == []


def test_corrupt_database_gives_a_clear_error(env, tmp_path):
    queue, post = env
    (tmp_path / "q.db").write_bytes(b"not a database" * 20)
    assert "database problem" in post().error


# ------------------------------------------------------------ mock dispatch

import json
import sqlite3

from campaignforge import review
from campaignforge.tools.publisher import build_payload


def queued(env, tmp_path, platform="linkedin", **changes):
    queue, post = env
    banner = {"banner_path": "ok.png"} if platform != "linkedin" else {}
    extra = {"title": "Webinar"} if platform == "youtube" else {}
    assert post(platform=platform, **banner, **extra, **changes).ok
    return queue


def test_only_approved_posts_are_dispatched(env, tmp_path):
    queue = queued(env, tmp_path)
    queue._now = lambda: NOW + timedelta(days=5)
    assert queue.dispatch_approved() == {"dispatched": [], "not_due": [], "failed": []}
    assert not (tmp_path / "mock_outbox").exists()


@pytest.mark.parametrize("platform", ["linkedin", "instagram", "youtube"])
def test_dispatch_writes_the_mock_request_and_marks_it(env, tmp_path, platform):
    queue = queued(env, tmp_path, platform)
    queue.approve(1)
    queue._now = lambda: NOW + timedelta(days=5)
    assert queue.dispatch_approved()["dispatched"] == [1]
    payload = json.loads((tmp_path / "mock_outbox" / f"000001_{platform}.json").read_text("utf-8"))
    assert payload["mock"] is True and payload["platform"] == platform
    assert "Nothing was sent" in payload["note"]
    row = queue.list_posts()[0]
    assert row["status"] == "dispatched" and row["dispatched_at"]
    assert json.loads(row["payload"]) == payload


def test_payload_shapes():
    base = {"text": "Hello", "scheduled_at": "2030-01-02T04:30:00+00:00", "title": "T",
            "banner_path": "/x/banners/ok.png"}
    linkedin = build_payload({**base, "platform": "linkedin"})["requests"][0]["body"]
    assert linkedin["commentary"] == "Hello" and linkedin["content"]["media"]["source"].endswith("ok.png")
    steps = build_payload({**base, "platform": "instagram"})["requests"]
    assert [s["url"].rsplit("/", 1)[1] for s in steps] == ["media", "media_publish"]
    youtube = build_payload({**base, "platform": "youtube"})["requests"]
    assert youtube[0]["body"]["snippet"]["title"] == "T"
    assert youtube[0]["body"]["status"]["privacyStatus"] == "private"
    with pytest.raises(ToolError):
        build_payload({**base, "platform": "instagram", "banner_path": None})


def test_future_posts_wait_unless_forced(env, tmp_path):
    queue = queued(env, tmp_path)
    queue.approve(1)
    assert queue.dispatch_approved() == {"dispatched": [], "not_due": [1], "failed": []}
    assert queue.dispatch_approved(include_future=True)["dispatched"] == [1]


def test_dispatching_twice_does_nothing_the_second_time(env, tmp_path):
    queue = queued(env, tmp_path)
    queue.approve(1)
    queue.dispatch_approved(include_future=True)
    assert queue.dispatch_approved(include_future=True) == {"dispatched": [], "not_due": [], "failed": []}


def test_deleted_banner_fails_that_post_only(env, tmp_path):
    queue, post = env
    post(platform="instagram", banner_path="ok.png")
    post(text="Another", scheduled_at="2030-01-03T10:00:00+05:30")
    queue.approve(1), queue.approve(2)
    (tmp_path / "banners" / "ok.png").unlink()
    report = queue.dispatch_approved(include_future=True)
    assert report["dispatched"] == [2]
    assert report["failed"][0]["id"] == 1 and "banner_path" in report["failed"][0]["error"]
    assert queue.list_posts()[0]["status"] == "approved"  # stays approved for a retry


def test_outbox_write_failure_leaves_post_approved(env, tmp_path):
    queue = queued(env, tmp_path)
    queue.approve(1)
    (tmp_path / "mock_outbox").write_text("a file, not a folder")
    report = queue.dispatch_approved(include_future=True)
    assert "outbox" in report["failed"][0]["error"]
    assert queue.list_posts()[0]["status"] == "approved"


def test_dispatched_posts_cannot_be_approved_or_deleted(env, tmp_path):
    queue = queued(env, tmp_path)
    queue.approve(1)
    queue.dispatch_approved(include_future=True)
    with pytest.raises(ToolError, match="already dispatched"):
        queue.approve(1)
    with pytest.raises(ToolError, match="kept for the record"):
        queue.delete(1)


def test_older_database_files_are_upgraded(tmp_path):
    db = sqlite3.connect(tmp_path / "q.db")
    db.execute(
        "CREATE TABLE posts (id INTEGER PRIMARY KEY AUTOINCREMENT, platform TEXT NOT NULL, "
        "title TEXT, text TEXT NOT NULL, banner_path TEXT, scheduled_at TEXT NOT NULL, "
        "status TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (platform, scheduled_at))"
    )
    db.execute("INSERT INTO posts (platform,text,scheduled_at,status,created_at) "
               "VALUES ('linkedin','Old','2030-01-02T04:30:00+00:00','pending_approval','x')")
    db.commit(), db.close()
    queue = PublishQueue(tmp_path / "q.db", tmp_path, now=lambda: NOW)
    row = queue.list_posts()[0]
    assert row["text"] == "Old" and row["dispatched_at"] is None


def test_review_cli_dispatch_flow(env, tmp_path, monkeypatch, capsys):
    queue = queued(env, tmp_path)
    monkeypatch.setattr(review, "default_queue", lambda: queue)
    assert review.main(["dispatch"]) == 0
    assert "none" in capsys.readouterr().out
    assert review.main(["approve", "1"]) == 0
    assert review.main(["dispatch"]) == 0
    assert "not due yet: [1]" in capsys.readouterr().out
    assert review.main(["dispatch", "--all"]) == 0
    out = capsys.readouterr().out
    assert "[1]" in out and "Nothing was sent to any real social network" in out


@pytest.mark.parametrize("argv", [["dispatch", "now"], ["approve"], ["approve", "x"], ["wipe", "1"]])
def test_review_cli_rejects_bad_commands(env, monkeypatch, capsys, argv):
    monkeypatch.setattr(review, "default_queue", lambda: env[0])
    assert review.main(argv) == 2
    assert "usage" in capsys.readouterr().out


def test_review_cli_reports_errors_not_tracebacks(env, monkeypatch, capsys):
    monkeypatch.setattr(review, "default_queue", lambda: env[0])
    assert review.main(["approve", "99"]) == 1
    assert "Error: no post with id 99" in capsys.readouterr().out


def test_two_dispatchers_never_both_claim_a_post(env, tmp_path):
    queue = queued(env, tmp_path)
    queue.approve(1)
    inner = {}
    original = queue._write_outbox

    def write_then_race(post, payload):
        original(post, payload)
        queue._write_outbox = original  # race only once
        inner.update(queue.dispatch_approved(include_future=True))  # a second dispatcher

    queue._write_outbox = write_then_race
    outer = queue.dispatch_approved(include_future=True)
    assert inner["dispatched"] == [1]
    assert outer["dispatched"] == []  # it lost the race and must not claim the post


# ---------- needs_review: held until the critic passes it, or a person edits it ----------
def test_a_held_post_cannot_be_approved_until_released(env):
    queue, post, *_ = env
    assert post(platform="linkedin").ok
    queue.approve(1)
    queue.hold(1)   # also withdraws the approval
    with pytest.raises(ToolError, match="needs review"):
        queue.approve(1)
    queue.release(1)
    assert queue.list_posts()[0]["status"] == "pending_approval"
    queue.approve(1)
    queue.release(1)   # only a held post changes
    assert queue.list_posts()[0]["status"] == "approved"


def test_only_a_real_edit_releases_a_held_post(env):
    queue, post, *_ = env
    assert post(platform="linkedin").ok
    text = queue.list_posts()[0]["text"]
    assert queue.edit(1, text="New text", hold=True)["status"] == "needs_review"
    assert queue.edit(1, text="New text")["status"] == "needs_review"      # Enter, Enter
    assert queue.edit(1, text=text)["status"] == "pending_approval"        # a person rewrote it
