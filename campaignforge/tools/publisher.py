"""Sandbox publisher: queues posts in SQLite. Nothing is sent to any social network."""

import json
import os
import re
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, Field

from campaignforge.tools.registry import Tool, ToolArgs, ToolError, discard

# Sources checked 2026-12-17 (studio/limits.py lists what is confirmed and what is not):
# Instagram 2200: https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/media ("Maximum 2200 characters, 30 hashtags, and 20 @ tags")
# LinkedIn 3000: app limit; the Posts API page (https://learn.microsoft.com/en-us/linkedin/marketing/community-management/shares/posts-api) states no number.
MAX_CHARS = {"linkedin": 3000, "instagram": 2200}
INSTAGRAM_MAX_HASHTAGS = 5  # app limit, below the platform's 30 (source above)
# YouTube: https://developers.google.com/youtube/v3/docs/videos ("maximum length of 100 characters"; description "5,000 characters";
# neither may contain < or >). The description is counted in UTF-8 bytes here: stricter.
YOUTUBE_MAX_TITLE_CHARS = 100
YOUTUBE_MAX_DESCRIPTION_BYTES = 5000
NEEDS_BANNER = ("instagram", "youtube")  # a rule of our sandbox
MAX_DAYS_AHEAD = 365
# Held by the studio: the post's copy or banner has not passed the critic. approve() refuses it
# until a passing critique releases it, or a person edits the post (that is the human review).
NEEDS_REVIEW = "needs_review"

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL,
    title TEXT,
    text TEXT NOT NULL,
    banner_path TEXT,
    scheduled_at TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    dispatched_at TEXT,
    payload TEXT,
    UNIQUE (platform, scheduled_at)
)
"""
NEW_COLUMNS = {"dispatched_at": "TEXT", "payload": "TEXT"}  # added to older databases
MOCK_NOTE = (
    "Shaped like the real API request, but field names are not checked against the "
    "current API docs. Nothing was sent anywhere."
)


def build_payload(post: Mapping[str, Any]) -> dict[str, Any]:
    """The mock API request(s) for one approved post."""
    platform, text, when = post["platform"], post["text"], post["scheduled_at"]
    banner = Path(post["banner_path"]).name if post.get("banner_path") else None
    image_url = f"mock://banners/{banner}" if banner else None

    if platform == "linkedin":
        body: dict[str, Any] = {
            "author": "urn:li:organization:MOCK",
            "commentary": text,
            "visibility": "PUBLIC",
            "distribution": {"feedDistribution": "MAIN_FEED"},
            "lifecycleState": "PUBLISHED",
        }
        if image_url:
            body["content"] = {"media": {"id": "urn:li:image:MOCK", "source": image_url}}
        requests = [{"method": "POST", "url": "https://api.linkedin.com/rest/posts", "body": body}]
    elif platform == "instagram":
        if not image_url:
            raise ToolError("instagram needs a banner")
        base = "https://graph.instagram.com/MOCK_IG_USER_ID"
        requests = [
            {"method": "POST", "url": f"{base}/media",
             "body": {"image_url": image_url, "caption": text}},
            {"method": "POST", "url": f"{base}/media_publish",
             "body": {"creation_id": "MOCK_CREATION_ID"}},
        ]
    else:  # youtube
        requests = [
            {"method": "POST",
             "url": "https://www.googleapis.com/youtube/v3/videos?part=snippet,status",
             "body": {"snippet": {"title": post["title"], "description": text},
                      "status": {"privacyStatus": "private", "publishAt": when,
                                 "selfDeclaredMadeForKids": False}}},
        ]
        if image_url:
            requests.append(
                {"method": "POST",
                 "url": "https://www.googleapis.com/upload/youtube/v3/thumbnails/set",
                 "body": {"videoId": "MOCK_VIDEO_ID", "media": image_url}}
            )
    return {
        "mock": True,
        "platform": platform,
        "scheduled_at_utc": when,
        "note": MOCK_NOTE,
        "requests": requests,
    }


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PostArgs(ToolArgs):
    platform: Literal["linkedin", "instagram", "youtube"]
    text: str = Field(description="Post text, caption or video description.")
    scheduled_at: AwareDatetime = Field(
        description="ISO 8601 with UTC offset, e.g. 2030-01-31T10:00:00+05:30"
    )
    title: str | None = Field(default=None, description="YouTube only.")
    banner_path: str | None = Field(
        default=None,
        description="Only a file that already exists in outputs/banners. Never guess.",
    )


class PublishQueue:
    """Storage and rules. The model can add posts; only a person can approve them."""

    def __init__(
        self,
        db_path: Path,
        banner_dir: Path,
        now: Callable[[], datetime] = utc_now,
        outbox_dir: Path | None = None,
    ) -> None:
        self._db_path = db_path
        self._banner_dir = banner_dir
        self._now = now
        self._outbox_dir = outbox_dir or db_path.parent / "mock_outbox"

    def _run(self, work: Callable[[sqlite3.Connection], Any]) -> Any:
        """One transaction: all of it is saved, or none of it."""
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self._db_path, timeout=5)) as db:
                db.row_factory = sqlite3.Row
                with db:  # commits on success, rolls back on error
                    db.execute(SCHEMA)
                    have = {r["name"] for r in db.execute("PRAGMA table_info(posts)")}
                    for column, kind in NEW_COLUMNS.items():  # older database files
                        if column not in have:
                            db.execute(f"ALTER TABLE posts ADD COLUMN {column} {kind}")
                    db.execute("BEGIN IMMEDIATE")  # lock before check-then-write
                    return work(db)
        except (sqlite3.Error, OSError) as exc:
            raise ToolError(f"queue database problem ({type(exc).__name__})") from exc

    def _check_text(self, platform: str, text: str, title: str | None) -> None:
        if not text:
            raise ToolError("text is empty")
        if platform == "youtube":
            if not title:
                raise ToolError("youtube needs a title")
            if len(title) > YOUTUBE_MAX_TITLE_CHARS:
                raise ToolError(f"title is over {YOUTUBE_MAX_TITLE_CHARS} characters")
            if len(text.encode("utf-8")) > YOUTUBE_MAX_DESCRIPTION_BYTES:
                raise ToolError(
                    f"description is over {YOUTUBE_MAX_DESCRIPTION_BYTES} bytes"
                )
            if any(mark in title + text for mark in "<>"):
                raise ToolError("youtube title and description cannot contain < or >")
            return
        if title:
            raise ToolError("title is only for youtube")
        if len(text) > MAX_CHARS[platform]:
            raise ToolError(f"text is over {MAX_CHARS[platform]} characters")
        if platform == "instagram":
            if len(re.findall(r"(?<!\w)#\w+", text)) > INSTAGRAM_MAX_HASHTAGS:
                raise ToolError(f"use at most {INSTAGRAM_MAX_HASHTAGS} hashtags")

    def _check_banner(self, banner_path: str | None) -> str | None:
        """Accept only a real image inside the banner folder."""
        if not banner_path:
            return None
        folder = self._banner_dir.resolve()
        given = Path(banner_path)
        # accept "name.png" as well as "outputs/banners/name.png"
        path = (folder / given if len(given.parts) == 1 else given).resolve()
        if (
            not path.is_relative_to(folder)
            or path.suffix.lower() not in (".png", ".jpg", ".jpeg")
            or not path.is_file()
            or path.stat().st_size == 0
        ):
            raise ToolError(
                "banner_path must be an existing PNG or JPG in the banners folder; "
                "omit it if there is no banner yet"
            )
        return path.as_posix()

    def _when(self, scheduled_at: datetime) -> str:
        when = scheduled_at.astimezone(timezone.utc).replace(second=0, microsecond=0)
        now = self._now()
        if when <= now:
            raise ToolError(f"time is in the past; now is {now.isoformat('T', 'minutes')}")
        if when > now + timedelta(days=MAX_DAYS_AHEAD):
            raise ToolError(f"time is more than {MAX_DAYS_AHEAD} days ahead")
        return when.isoformat()

    def add(self, args: PostArgs) -> dict[str, Any]:
        text = args.text.strip()
        title = (args.title or "").strip() or None
        self._check_text(args.platform, text, title)
        banner = self._check_banner(args.banner_path)
        when = self._when(args.scheduled_at)
        status = (
            "needs_banner"
            if banner is None and args.platform in NEEDS_BANNER
            else "pending_approval"
        )

        def work(db: sqlite3.Connection) -> dict[str, Any]:
            old = db.execute(
                "SELECT * FROM posts WHERE platform = ? AND scheduled_at = ?",
                (args.platform, when),
            ).fetchone()
            if old is None:
                cursor = db.execute(
                    "INSERT INTO posts (platform, title, text, banner_path, "
                    "scheduled_at, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (args.platform, title, text, banner, when, status,
                     self._now().isoformat()),
                )
                return self._reply(cursor.lastrowid, status, when, "created")

            if (old["title"], old["text"]) != (title, text):
                raise ToolError(
                    f"post {old['id']} already uses this platform and time; choose "
                    "another time, or ask the user to delete it"
                )
            if banner is None or banner == old["banner_path"]:
                return self._reply(old["id"], old["status"], when, "already_queued")
            # a new banner changes what was approved, so it needs approval again
            # (a held post stays held: a banner is not a review)
            after = NEEDS_REVIEW if old["status"] == NEEDS_REVIEW else "pending_approval"
            db.execute(
                "UPDATE posts SET banner_path = ?, status = ? WHERE id = ?",
                (banner, after, old["id"]),
            )
            return self._reply(old["id"], after, when, "banner_updated")

        return self._run(work)

    @staticmethod
    def _reply(post_id: int, status: str, when: str, outcome: str) -> dict[str, Any]:
        return {
            "post_id": post_id,
            "outcome": outcome,
            "status": status,
            "scheduled_at_utc": when,
            "note": "Sandbox queue only. Nothing was published.",
        }

    def list_posts(self) -> list[dict[str, Any]]:
        return self._run(
            lambda db: [
                dict(row)
                for row in db.execute("SELECT * FROM posts ORDER BY scheduled_at, id")
            ]
        )

    
    
    def edit(
        self,
        post_id: int,
        *,
        text: str,
        title: str | None = None,
        banner_path: str | None = None,
        hold: bool = False,
    ) -> dict[str, Any]:
        """Edit a queued post and require approval again. `banner_path` (optional) swaps
        the banner; it must be a real image inside the banner folder. `hold`: the new version
        must pass the critic first (NEEDS_REVIEW). An edit that changes nothing does not
        release a held post."""
        text = text.strip()
        title = (title or "").strip() or None
        banner = self._check_banner(banner_path) if banner_path else None

        def work(db: sqlite3.Connection) -> dict[str, Any]:
            row = db.execute(
                "SELECT * FROM posts WHERE id = ?", (post_id,)
            ).fetchone()

            if row is None:
                raise ToolError(f"no post with id {post_id}")

            if row["status"] == "dispatched":
                raise ToolError("already dispatched; cannot edit")

            self._check_text(row["platform"], text, title)

            new_banner = banner or row["banner_path"]
            same = (title, text, new_banner) == (row["title"], row["text"], row["banner_path"])
            if hold or (same and row["status"] == NEEDS_REVIEW):
                status = NEEDS_REVIEW
            else:
                status = self._open_status(row["platform"], new_banner)

            db.execute(
                "UPDATE posts SET title = ?, text = ?, status = ?, banner_path = ? WHERE id = ?",
                (title, text, status, new_banner, post_id),
            )

            return self._reply(
                post_id, status, row["scheduled_at"], "updated"
            )

        return self._run(work)



    @staticmethod
    def _open_status(platform: str, banner: str | None) -> str:
        return "needs_banner" if not banner and platform in NEEDS_BANNER else "pending_approval"

    def hold(self, post_id: int) -> None:
        """Block approval until the post passes review. Also withdraws an earlier approval."""
        self._run(lambda db: db.execute(
            "UPDATE posts SET status = ? WHERE id = ? AND status != 'dispatched'",
            (NEEDS_REVIEW, post_id)))

    def release(self, post_id: int) -> None:
        """A held post passed review: a person can approve it now. Other posts are unchanged."""
        def work(db: sqlite3.Connection) -> None:
            row = db.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            if row is not None and row["status"] == NEEDS_REVIEW:
                db.execute("UPDATE posts SET status = ? WHERE id = ?",
                           (self._open_status(row["platform"], row["banner_path"]), post_id))

        self._run(work)

    def approve(self, post_id: int) -> None:
        def work(db: sqlite3.Connection) -> None:
            row = db.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            if row is None:
                raise ToolError(f"no post with id {post_id}")
            if row["status"] == "dispatched":
                raise ToolError("this post was already dispatched")
            if row["status"] == "needs_banner":
                raise ToolError("this post still needs a banner")
            if row["status"] == NEEDS_REVIEW:
                raise ToolError("this post failed the critic and needs review; revise it, or edit "
                                "it yourself, before approving")
            if datetime.fromisoformat(row["scheduled_at"]) <= self._now():
                raise ToolError("its scheduled time has passed; delete and reschedule")
            db.execute("UPDATE posts SET status = 'approved' WHERE id = ?", (post_id,))

        self._run(work)

    def delete(self, post_id: int) -> None:
        def work(db: sqlite3.Connection) -> None:
            row = db.execute("SELECT status FROM posts WHERE id = ?", (post_id,)).fetchone()
            if row is None:
                raise ToolError(f"no post with id {post_id}")
            if row["status"] == "dispatched":
                raise ToolError("already dispatched; kept for the record")
            db.execute("DELETE FROM posts WHERE id = ?", (post_id,))

        self._run(work)

    def dispatch_approved(self, *, include_future: bool = False) -> dict[str, list[Any]]:
        """Send approved posts to the MOCK API: write the request to the outbox folder.

        Only posts a person approved are sent, and only once their time has come
        (unless include_future). One bad post never stops the others.
        """
        approved = self._run(
            lambda db: [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM posts WHERE status = 'approved' "
                    "ORDER BY scheduled_at, id"
                )
            ]
        )
        report: dict[str, list[Any]] = {"dispatched": [], "not_due": [], "failed": []}
        now = self._now()
        for post in approved:
            if not include_future and datetime.fromisoformat(post["scheduled_at"]) > now:
                report["not_due"].append(post["id"])
                continue
            try:
                self._check_banner(post["banner_path"])  # it may have been deleted
                payload = build_payload(post)
                self._write_outbox(post, payload)
                if self._mark_dispatched(post["id"], payload):
                    report["dispatched"].append(post["id"])
            except ToolError as exc:
                report["failed"].append({"id": post["id"], "error": str(exc)})
        return report

    def _write_outbox(self, post: Mapping[str, Any], payload: dict[str, Any]) -> None:
        path = self._outbox_dir / f"{post['id']:06d}_{post['platform']}.json"
        temp = path.with_suffix(".tmp")
        try:
            self._outbox_dir.mkdir(parents=True, exist_ok=True)
            temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(temp, path)  # same name for the same post, so a retry is safe
        except OSError as exc:
            discard(temp)
            raise ToolError(f"could not write the mock outbox ({type(exc).__name__})") from exc

    def _mark_dispatched(self, post_id: int, payload: dict[str, Any]) -> bool:
        def work(db: sqlite3.Connection) -> bool:
            done = db.execute(
                "UPDATE posts SET status = 'dispatched', dispatched_at = ?, payload = ? "
                "WHERE id = ? AND status = 'approved'",
                (self._now().isoformat(), json.dumps(payload), post_id),
            )
            return done.rowcount == 1  # False if someone changed it meanwhile

        return self._run(work)


def default_queue(output_dir: Path = Path("outputs")) -> PublishQueue:
    return PublishQueue(output_dir / "publish_queue.db", output_dir / "banners")


def build_publish_tool(queue: PublishQueue) -> Tool[PostArgs]:
    return Tool(
        name="schedule_post",
        description=(
            "Save one social post to the sandbox queue for a person to approve. "
            "Nothing is published. Never invent claims, dates or offers in the text."
        ),
        args_model=PostArgs,
        handler=queue.add,
    )
