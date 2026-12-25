"""python -m campaignforge.company create NAME | list | add-doc ID FILE --type TYPE | docs ID |
remove-doc ID DOC | set-logo ID FILE | set-words ID FILE | ingest ID | migrate

Company workspaces. Each company has its own documents, index, brand rules, logo, sessions and
runs in outputs/companies/ID. Use one with: python -m campaignforge.studio run --company ID "..."
Only `ingest` calls an outside service (Gemini embeddings).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from campaignforge.config import ConfigError
from campaignforge.llm.base import LLMError
from campaignforge.rag.cli import make_client, skipped_lines
from campaignforge.rag.embeddings import GeminiEmbedder
from campaignforge.rag.errors import RagError
from campaignforge.store import DOC_TYPES, AppStore, StoreError

from .uploads import (CompanyError, add_document, names_among, read_words, remove_document, set_logo,
                      set_words)
from .workspace import create_company, index_problem, ingest, migrate_zentrova, open_workspace


def make_embedder():
    return GeminiEmbedder(make_client())


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m campaignforge.company", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("create", help="add a company; prints its ID").add_argument("name", nargs="+")
    sub.add_parser("list", help="every company")
    add = sub.add_parser("add-doc", help="copy a PDF into the company's documents")
    add.add_argument("id")
    add.add_argument("file", type=Path)
    add.add_argument("--type", required=True, choices=DOC_TYPES,
                     help="facts: product facts, the only source of claims; brand: style and voice rules; "
                          "playbook: past campaigns; other: never quoted")
    sub.add_parser("docs", help="the company's documents").add_argument("id")
    remove = sub.add_parser("remove-doc", help="delete the company's copy of a document")
    remove.add_argument("id")
    remove.add_argument("doc", help="its number or file name, from docs")
    logo = sub.add_parser("set-logo", help="copy a PNG or JPEG as the company's logo")
    logo.add_argument("id")
    logo.add_argument("file", type=Path)
    words = sub.add_parser("set-words", help="ordinary words of the company's field that uncited copy may use")
    words.add_argument("id")
    words.add_argument("file", type=Path, help="a text file, words separated by spaces or new lines")
    sub.add_parser("ingest", help="index the company's documents (calls Gemini)").add_argument("id")
    sub.add_parser("migrate", help="copy data/brand_docs into a new company called zentrova")
    return parser.parse_args(argv)


def _state(ws) -> str:
    problem = index_problem(ws)
    if problem is None:
        return "index up to date"
    return "index out of date" if "out of date" in problem else "not indexed" if "not indexed" in problem else "no documents"


def _run(args: argparse.Namespace, embedder_factory) -> int:
    if args.command == "create":
        ws = create_company(AppStore(), " ".join(args.name))
        print(f"Created {ws.company.name}: id {ws.company.id}, folder {ws.paths.folder}")
        print(f"Next: python -m campaignforge.company add-doc {ws.company.id} FILE.pdf --type facts")
        return 0
    if args.command == "list":
        store = AppStore()
        for c in store.companies():
            ws = open_workspace(c.id)
            print(f"{c.id:<20} {c.name}  ({len(store.documents(c.id))} documents, {_state(ws)}, "
                  f"{len(store.campaigns(c.id))} campaigns)")
        if not store.companies():
            print("No companies yet.")
        return 0
    if args.command == "migrate":
        done = migrate_zentrova(AppStore())
        paths = done.workspace.paths
        print(f"Copied into {paths.folder}: {', '.join(done.copied)}{', the index' if done.index_copied else ''}")
        print("The originals were not changed.")
        for note in done.notes:
            print(f"NOTE: {note}")
        print("NOTE: saved brand rules were NOT copied. Add one with:")
        print(f'  python -m campaignforge.memory --db {paths.memory} add "Never use the word \'synergy\'"')
        return 0

    ws = open_workspace(args.id)
    cid = ws.company.id
    if args.command == "add-doc":
        added = add_document(ws.store, ws.paths, args.file, args.type)
        d = added.document
        print(f"Added {d.file_name} (document {d.id}, {d.doc_type}, {d.pages} pages), cited as [{d.doc_name}, Page X]")
        if added.empty_pages:
            print(f"NOTE: {added.empty_pages} of {d.pages} pages have no readable text and will not be used.")
        print(f"Next: python -m campaignforge.company ingest {cid}")
    elif args.command == "docs":
        for d in ws.store.documents(cid):
            print(f"{d.id:>4}  {d.doc_type:<9} {d.file_name}  ({d.pages} pages, {d.sha256[:12]}, {d.uploaded_at})")
        print(f"{ws.company.name}: {_state(ws)}")
    elif args.command == "remove-doc":
        d = remove_document(ws.store, ws.paths, args.doc)
        print(f"Removed {d.file_name}. Next: python -m campaignforge.company ingest {cid}")
    elif args.command == "set-logo":
        print(f"Logo saved: {set_logo(ws.paths, args.file)}")
    elif args.command == "set-words":
        done = set_words(ws.paths, args.file, ws.doc_types)
        print(f"{len(done.words)} allowed words saved: {done.path}. No ingest is needed.")
        if done.no_effect:
            print(f"NOTE: still only allowed in a cited line: {', '.join(done.no_effect)}")
    else:
        index, scan = ingest(ws, embedder_factory)
        print(f"Indexed {len(index.chunks)} chunks from {len({c.doc_name for c in index.chunks})} documents "
              f"into {ws.paths.index}")
        print("\n".join(skipped_lines(scan)), end="\n" if scan.skipped else "")
        if not any(d.doc_type == "facts" for d in ws.store.documents(cid)):
            print("WARNING: no document has the type facts, so campaigns will have no product claims.")
        names = names_among(ws.paths, read_words(ws.paths), ws.doc_types)
        if names:      # the words were set before the document that names the product was added
            print(f"WARNING: allowed_words.txt holds product or plan names: {', '.join(names)}. Remove them and run "
                  "set-words again, or uncited lines may name the product.")
    return 0


def main(argv: list[str] | None = None, embedder_factory=make_embedder) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        return _run(args, embedder_factory)
    except (CompanyError, StoreError, RagError, ConfigError, LLMError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
