"""Offline end-to-end demo through the real run_campaign command line: real PDFs, chunking,
BM25, FAISS, RRF, verification and the campaign agent. Gemini (text and embeddings) is a
SCRIPTED stand-in that tries to invent claims.

Run from the project root:  python scripts\\demo_rag_offline.py
No API key or network is used. Output goes to outputs\\demo_rag\\.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from rag_fakes import FakeEmbedder, FakeGemini, writer_reply  # noqa: E402

from campaignforge import run_campaign as cli  # noqa: E402
from campaignforge.config import Settings  # noqa: E402
from campaignforge.rag.ingest import load_folder  # noqa: E402
from campaignforge.rag.sample_docs import write_samples  # noqa: E402
from campaignforge.rag.store import HybridIndex  # noqa: E402


class DemoGemini(FakeGemini):
    """Picks facts, and also tries to sneak invented claims into the copy."""

    sdk_client = None

    def stream(self, prompt, *, system=None, **kwargs):
        if "marketing strategist" not in (system or ""):
            facts = json.loads(prompt)["facts"]
            self.copy = writer_reply([f["id"] for f in facts[:4]] + ["F99"])
            self.copy["copies"][0]["body"].append("Get 99.99% uptime with Salesforce sync.")
        return super().stream(prompt, system=system, **kwargs)


def main() -> int:
    out = ROOT / "outputs" / "demo_rag"
    docs, index = out / "brand_docs", out / "index.npz"
    write_samples(docs)
    chunks = load_folder(docs)
    embedder = FakeEmbedder()
    HybridIndex.build(chunks, embedder).save(index)
    print(f"PDFs: {len({c.doc_name for c in chunks})}, chunks: {len(chunks)} (fake embeddings)")

    # Swap only the two network clients; everything else is the normal command line.
    cli.get_settings = lambda: Settings(_env_file=None, gemini_api_key="demo")
    cli.build_tool_provider = lambda *_: DemoGemini()
    cli.build_embedder = lambda *_: embedder
    code = cli.main([
        "--no-research", "--require-rag", "--docs", str(docs), "--rag-index", str(index),
        "--output-dir", str(out),
        "Launch a 2-week lead-gen campaign for Zentrova Flow on LinkedIn, Instagram and YouTube",
    ])
    if code == 0:
        print("\n===== copy_deck.md =====")
        print((out / "copy_deck.md").read_text("utf-8"))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
