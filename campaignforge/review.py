
"""Your approval step: list, edit, approve, delete and mock dispatch."""

import sys
from pathlib import Path

from campaignforge.tools.publisher import default_queue
from campaignforge.tools.registry import ToolError

USAGE = (
    "usage: python -m campaignforge.review "
    "[--output-dir DIR] "
    "[approve ID | edit ID | delete ID | dispatch [--all]]"
)


def _show(posts: list[dict]) -> None:
    if not posts:
        print("The queue is empty.")
    for post in posts:
        print(f"\n#{post['id']} {post['platform']} [{post['status']}]")
        print(f"  when (UTC): {post['scheduled_at']}")
        if post["title"]:
            print(f"  title: {post['title']}")
        print(f"  banner: {post['banner_path'] or 'none'}")
        print(f"  text: {post['text']}")


def _dispatch(queue, include_future: bool) -> int:
    report = queue.dispatch_approved(include_future=include_future)
    print(f"Dispatched to the MOCK outbox: {report['dispatched'] or 'none'}")
    if report["not_due"]:
        print(f"Approved but not due yet: {report['not_due']}")
    for failure in report["failed"]:
        print(f"Failed #{failure['id']}: {failure['error']}")
    print("Nothing was sent to any real social network.")
    return 1 if report["failed"] else 0


def _edit(queue, post_id: int) -> None:
    post = next(
        (p for p in queue.list_posts() if p["id"] == post_id), None
    )
    if post is None:
        raise ToolError(f"no post with id {post_id}")

    if post["status"] == "dispatched":
        raise ToolError("already dispatched; cannot edit")

    print(f"Editing post #{post_id} ({post['platform']})")
    print("Press Enter to keep the existing value.")

    title = post["title"]
    if post["platform"] == "youtube":
        value = input(f"Title [{title or ''}]: ").strip()
        if value:
            title = value

    value = input(f"Caption [{post['text']}]: ").strip()
    text = value if value else post["text"]

    result = queue.edit(post_id, text=text, title=title)
    print(f"Post #{post_id} updated. Status: {result['status']}")
    print("Please review and approve it again.")


def _parse_output_dir(argv: list[str]) -> tuple[Path, list[str]]:
    """Extract --output-dir while allowing it anywhere in the arguments."""
    output_dir = Path("outputs")
    remaining = []
    i = 0
    output_dir_seen = False

    while i < len(argv):
        arg = argv[i]

        if arg == "--output-dir":
            if output_dir_seen or i + 1 >= len(argv):
                raise ValueError("--output-dir requires exactly one directory")

            output_dir = Path(argv[i + 1])
            output_dir_seen = True
            i += 2
            continue

        if arg.startswith("--output-dir="):
            if output_dir_seen:
                raise ValueError("--output-dir may only be specified once")

            value = arg.split("=", 1)[1]
            if not value:
                raise ValueError("--output-dir requires a directory")

            output_dir = Path(value)
            output_dir_seen = True
            i += 1
            continue

        remaining.append(arg)
        i += 1

    return output_dir, remaining


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    try:
        output_dir, argv = _parse_output_dir(argv)
    except ValueError as exc:
        print(f"Error: {exc}")
        print(USAGE)
        return 2

    
    queue = default_queue() if output_dir == Path("outputs") else default_queue(output_dir)

    try:
        if argv[:1] == ["dispatch"] and argv[1:] in ([], ["--all"]):
            return _dispatch(queue, include_future=argv[1:] == ["--all"])

        if argv and argv[0] == "edit" and len(argv) == 2 and argv[1].isdecimal():
            _edit(queue, int(argv[1]))
            return 0

        if argv:
            if (
                len(argv) != 2
                or argv[0] not in ("approve", "delete")
                or not argv[1].isdecimal()
            ):
                print(USAGE)
                return 2
            getattr(queue, argv[0])(int(argv[1]))

        _show(queue.list_posts())

    except ToolError as exc:
        print(f"Error: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
