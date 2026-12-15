"""python -m campaignforge.memory add "..." | list | history | forget ID | session NAME"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .long_term import DEFAULT_PATH, BrandMemory, MemoryError_
from .parse import parse
from .rules import StoredRule
from .short_term import DEFAULT_DIR, ConversationMemory, SessionError


def _line(rule: StoredRule) -> str:
    state = "active" if rule.active else (f"replaced by #{rule.replaced_by}" if rule.replaced_by else "forgotten")
    scope = rule.platform if rule.platform != "all" else "all platforms"
    return f"#{rule.id:<3} {rule.key:<14} {scope:<14} {rule.value!r:<26} {state:<16} {rule.created_at}  \"{rule.statement}\""


def make_llm():
    from campaignforge.config import get_settings
    from campaignforge.llm.client import build_client

    return build_client(get_settings())


def main(argv: list[str] | None = None, llm_factory=make_llm) -> int:
    parser = argparse.ArgumentParser(prog="campaignforge.memory")
    parser.add_argument("--db", type=Path, default=DEFAULT_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="save brand rules from a plain-English statement")
    add.add_argument("statement", nargs="+")
    add.add_argument("--llm", action="store_true",
                     help="ask the model when the built-in patterns find no rule")
    sub.add_parser("list", help="active rules")
    sub.add_parser("history", help="every rule ever saved, with what replaced it")
    forget = sub.add_parser("forget", help="deactivate a rule (kept in history)")
    forget.add_argument("rule_id", type=int)
    session = sub.add_parser("session", help="show a conversation's short-term memory")
    session.add_argument("name")
    session.add_argument("--sessions-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    memory = BrandMemory(args.db)
    try:
        if args.command == "add":
            text = " ".join(args.statement)
            result = parse(text, llm_factory() if args.llm else None)
            for rule in result.rules:
                saved, replaced = memory.remember(rule)
                print(f"Saved   {_line(saved)}")
                for old in replaced:
                    print(f"Replaced #{old.id} {old.key} {old.value!r}")
            for problem in result.problems:
                print(f"Not saved: {problem}")
            return 0 if result.rules else 1
        if args.command in ("list", "history"):
            rules = memory.active() if args.command == "list" else memory.history()
            print("\n".join(_line(r) for r in rules) or "No brand rules saved.")
            return 0
        if args.command == "forget":
            old = memory.forget(args.rule_id)
            print(f"Forgot #{old.id} {old.key} {old.value!r} (still listed in history)")
            return 0
        conversation = ConversationMemory(args.name, args.sessions_dir)
        state = conversation.state
        print(f"Session {state.session_id}: {len(state.turns)} recent turns, "
              f"{state.folded_turns} older turns summarised")
        print("\n".join(conversation.context()) or "Empty session.")
        return 0
    except (MemoryError_, SessionError, KeyError) as exc:
        print(f"ERROR: {str(exc).strip(chr(39))}", file=sys.stderr)
        return 1
    except Exception as exc:  # boundary: config or model errors as one readable line
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
