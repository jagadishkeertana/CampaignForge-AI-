"""python -m campaignforge.rag.cli ingest | chunks | search "..." | claims "..." | eval"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from .embeddings import GeminiEmbedder
from .errors import RagError
from .grounding import generate_claims
from .ingest import MAX_CHARS, Chunk, FolderScan, scan_folder
from .store import HybridIndex

INDEX = Path("outputs/rag/index.npz")
DOCS = Path("data/brand_docs")


def make_client():
    from google import genai

    from campaignforge.config import Settings

    key = Settings().require_key("gemini")
    if hasattr(key, "get_secret_value"):
        key = key.get_secret_value()
    return genai.Client(api_key=key)


def gemini_llm(client, model: str):
    def call(prompt: str) -> str:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config={"response_mime_type": "application/json", "temperature": 0.2},
        )
        return response.text or ""

    return call


def show_chunk(rank: int, chunk: Chunk, score: float | None = None, wrap: bool = True) -> str:
    """The WHOLE chunk text (never truncated), under a header with its citation."""
    head = f"#{rank}"
    if score is not None:
        head += f"  score {score:.4f}"
    head += f"  {chunk.citation}  {len(chunk.text)} chars  id {chunk.chunk_id}"
    if not wrap:
        return f"{head}\n    {chunk.text}\n"
    body = textwrap.fill(chunk.text, width=100, initial_indent="    ", subsequent_indent="    ",
                         break_long_words=False, break_on_hyphens=False)
    return f"{head}\n{body}\n"


def skipped_lines(scan: FolderScan) -> list[str]:
    return [f"Skipped {s.file}: {s.reason}" for s in scan.skipped]


def chunk_report(chunks: list[Chunk], removed: list[str], wrap: bool = True,
                 skipped: list[str] = ()) -> str:
    lengths = [len(c.text) for c in chunks]
    docs = sorted({c.doc_name for c in chunks})
    lines = [
        f"{len(docs)} documents, {len(chunks)} chunks, "
        f"{len({(c.doc_name, c.page) for c in chunks})} pages with text",
        f"chunk length: min {min(lengths)}, avg {sum(lengths) // len(lengths)}, "
        f"max {max(lengths)} (limit {MAX_CHARS})",
    ]
    lines += list(skipped)
    lines.append("removed header/footer lines:" + ("" if removed else " none"))
    lines += [f"    {r!r}" for r in removed]
    open_ends = [c for c in chunks if not c.text.rstrip().endswith((".", "!", "?", ":", '"', ")"))]
    lines.append(f"chunks not ending in punctuation (sentence continues on next page, "
                 f"or an oversized sentence was split): {len(open_ends)}")
    lines.append("")
    lines += [show_chunk(i, c, wrap=wrap) for i, c in enumerate(chunks, start=1)]
    return "\n".join(lines)


def main(argv: list[str] | None = None, client_factory=make_client) -> int:
    parser = argparse.ArgumentParser(prog="campaignforge.rag")
    parser.add_argument("--index", type=Path, default=INDEX)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest").add_argument("--docs", type=Path, default=DOCS)
    chunks_cmd = sub.add_parser("chunks", help="show how the PDFs are chunked (no API key needed)")
    chunks_cmd.add_argument("--docs", type=Path, default=DOCS)
    chunks_cmd.add_argument("--no-wrap", action="store_true", help="one line per chunk")
    evaluation = sub.add_parser("eval", help="retrieval quality on the sample corpus golden queries")
    evaluation.add_argument("--k", type=int, default=5)
    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--no-wrap", action="store_true", help="one line per chunk")
    claims = sub.add_parser("claims")
    claims.add_argument("query")
    claims.add_argument("--model", default="gemini-3.5-flash-lite")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to a narrow encoding
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    try:
        if args.command == "chunks":
            scan = scan_folder(args.docs)
            print(chunk_report(scan.chunks, scan.removed, wrap=not args.no_wrap,
                               skipped=skipped_lines(scan)))
            return 0
        if args.command == "ingest":
            scan = scan_folder(args.docs)
            chunks = scan.chunks
            client = client_factory()
            try:
                previous = HybridIndex.load(args.index)
            except RagError:
                previous = None
            HybridIndex.build(chunks, GeminiEmbedder(client), previous).save(args.index)
            print(f"Indexed {len(chunks)} chunks from "
                  f"{len({c.doc_name for c in chunks})} documents into {args.index}")
            for line in scan.removed:
                print(f"Removed repeated header/footer: {line!r}")
            for line in skipped_lines(scan):
                print(line)
            return 0
        index = HybridIndex.load(args.index)
        client = client_factory()
        if args.command == "eval":
            from .evaluate import evaluate, report

            print(report(evaluate(index, GeminiEmbedder(client), k=args.k), args.k))
            return 0
        top_k = getattr(args, "top_k", 5)
        if top_k < 1:
            raise ValueError("--top-k must be at least 1")
        result = index.search(args.query, GeminiEmbedder(client), top_k=top_k)
        if result.degraded:
            print("WARNING: vector search unavailable; keyword results only")
        if args.command == "search":
            if not result.hits:
                print("No matching chunks.")
            for rank, hit in enumerate(result.hits, start=1):
                print(show_chunk(rank, hit.chunk, hit.score, wrap=not args.no_wrap))
            return 0
        report = generate_claims(
            args.query, [h.chunk for h in result.hits], gemini_llm(client, args.model)
        )
        for claim in report.accepted:
            print("OK      ", claim.render())
        for bad in report.rejected:
            print("REJECTED", bad.text, f"({bad.reason})")
        if not report.has_support:
            print("No supported claims found in the brand documents.")
        return 0
    except Exception as exc:  # boundary: one readable line instead of a traceback
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
