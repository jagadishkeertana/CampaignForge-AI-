"""PDF -> page-bounded chunks. A chunk never crosses a page, so citations stay exact.

Chunking strategy (structure-aware, sentence-preserving):
1. Read each page, drop repeated running headers/footers and bare page numbers.
2. Rebuild paragraphs from PDF line wraps; keep headings and bullets as their own blocks.
3. Split blocks into whole sentences (abbreviation-aware). Only a sentence longer than the
   chunk limit is split, at clause punctuation first, then at a space.
4. Pack whole sentences into chunks of balanced size (no tiny tail chunk). A heading never
   ends a chunk; it moves forward with its section. One short sentence of overlap is kept
   only when a section continues into the next chunk. A new heading starts a new chunk
   once the current one is half full, so chunks follow the document's sections.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from .errors import IngestError

logging.getLogger("pypdf").setLevel(logging.ERROR)  # bad files are reported by us, once

MAX_CHARS = 900
CHUNKER_VERSION = "3"  # part of every chunk id: a chunking change forces a re-ingest
OVERLAP_UNITS = 1
OVERLAP_MAX_SHARE = 0.3  # an overlap sentence may use at most 30% of a chunk
BALANCE_SLACK = 0.15  # a chunk may run 15% past its balanced target size
SECTION_BREAK_SHARE = 0.5  # a new heading starts a new chunk once a chunk is half full


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_name: str
    page: int  # 1-based physical PDF page
    text: str
    headings: tuple[str, ...] = ()  # sentences in `text` that are section headings
    # The document type a person chose at upload; "" = none stored, so the file name decides
    # (facts.chunk_kind). Set when an index is loaded for a company, never saved in the index.
    kind: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "headings", tuple(self.headings))  # JSON gives a list

    @property
    def citation(self) -> str:
        return f"[{self.doc_name}, Page {self.page}]"


def doc_name_from_path(path: Path) -> str:
    words = re.split(r"[_\-\s]+", path.stem)
    return " ".join(w[:1].upper() + w[1:] for w in words if w)


# Bullet glyphs often extract as control or private-use characters (Symbol/Wingdings fonts).
_ODD_BULLET = re.compile(r"(?m)^[ \t]*[\x7f\x95\uf076\uf0a7\uf0b7\uf0d8\uf0fc\uf0a8\u25aa\u25a0\u25cf\u2023\u2043\u25e6\u2219]+[ \t]*")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _ODD_BULLET.sub("\u2022 ", text)
    text = _CONTROL.sub("", text)
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)  # rejoin words split by line wraps
    return text.strip()


_BULLET = re.compile(r"^(?:[•▪◦‣●]\s*|[-*]\s+|\d{1,2}[.)]\s+)")
_ABBREV = re.compile(
    r"\b(e\.g|i\.e|etc|vs|approx|incl|excl|mr|mrs|ms|dr|prof|jr|sr|inc|ltd|co|corp|llc|no|nos|"
    r"st|dept|est|fig|figs|vol|pp|ref|max|min|avg|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|"
    r"nov|dec|[a-z])\.", re.I)
# A sentence ends at . ! ? (optionally followed by a closing quote or bracket) when the next
# text does not start with a lowercase letter: "approx. three" and "U.S. rules" stay whole.
_SENTENCE_END = re.compile(
    r"(?<=[.!?])\s+(?=[^\sa-z])|(?<=[.!?][\"'\u201d\u2019)\]])\s+(?=[^\sa-z])")
_CLAUSE_BREAK = re.compile(r"[;:,]\s|\s[\u2014\u2013-]\s")
# Headings under which statements must never be read as current product facts.
_RISKY_HEADING = re.compile(
    r"roadmap|planned|coming|future|\bnot\b|unsupported|limitation|internal|confidential|draft|"
    r"deprecated|competitor|beta|unavailable|exclu|\bplan\b|\btier\b|\bedition\b|add-?on|\bonly\b", re.I)
# A line ending in one of these, or containing a verb, is wrapped prose and not a heading.
_DANGLING = re.compile(
    r"\b(to|and|or|with|for|of|the|a|an|in|on|at|by|from|as|that|into|than|but|our|your|its)$|"
    r"\b(is|are|was|will|not|does|do|can|may|cannot|never)\b", re.I)


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? but not after abbreviations (merging is safe, clipping is not)."""
    protected = _ABBREV.sub(lambda m: m.group(1) + "\x01", text)
    parts = _SENTENCE_END.split(protected)
    return [p.replace("\x01", ".").strip() for p in parts if p.strip()]


def _looks_like_heading(line: str) -> bool:
    return (len(line.split()) <= 6 and line[-1:] not in ".!?,;" and line[:1].isupper()
            and not _DANGLING.search(line))


def _segments(text: str) -> list[tuple[str, bool]]:
    """Rejoin PDF line wraps, but keep headings and bullets separate, with their context."""
    lines = [line.strip() for line in text.split("\n")]
    groups: list[tuple[bool, str]] = []  # (is_bullet, text)
    previous = ""
    for j, line in enumerate(lines):
        if not line:
            previous = ""
            continue
        bullet = bool(_BULLET.match(line))
        body = _BULLET.sub("", line)
        short_heading = (
            previous and len(previous.split()) <= 6 and previous[-1] not in ".!?,;"
            and body[:1].isupper() and not _DANGLING.search(previous)
        )
        # A heading right after a finished sentence ("...here.\nPricing\nThe plan...")
        # must start its own block instead of being glued onto the paragraph.
        following = next((n for n in lines[j + 1:] if n), "")
        heading_after_sentence = (
            not bullet and previous.endswith((".", "!", "?")) and _looks_like_heading(line)
            and (not following or bool(_BULLET.match(following)) or following[:1].isupper())
        )
        new_group = (bullet or not previous or previous.endswith(":") or bool(short_heading)
                     or heading_after_sentence)
        if new_group or not groups:
            groups.append((bullet, body))
        else:
            groups[-1] = (groups[-1][0], f"{groups[-1][1]} {body}")
        previous = line

    out: list[tuple[str, bool]] = []  # (text, is_heading)
    risky = lead = ""
    for i, (bullet, body) in enumerate(groups):
        is_heading = (not bullet and body[-1:] not in ".!?" and len(body.split()) <= 6
                      and not _DANGLING.search(body))
        if is_heading and i < len(groups) - 1:
            title = body.rstrip(":")
            risky = title if _RISKY_HEADING.search(title) else ""
            lead = title if risky or body.endswith(":") else ""
            out.append((f"{title}.", True))
            continue
        if not bullet and body.endswith(":"):
            lead = body.rstrip(":")
        if bullet and lead:
            body = f"{lead}: {body}"  # "Not included: X" must not turn into "X"
        elif risky:
            body = f"{risky}: {body}"
        # The last block of a page stays open: it may continue on the next page.
        if (bullet or i < len(groups) - 1) and body[-1:] not in ".!?:":
            body += "."
        out.append((body, False))
    return out


@dataclass(frozen=True)
class _Unit:
    text: str
    heading: bool = False


def _cut_point(sentence: str, max_chars: int) -> int:
    """Where to split an oversized sentence: clause punctuation, else a space, else hard."""
    window = sentence[: max_chars + 1]
    clauses = [m.start() + 1 for m in _CLAUSE_BREAK.finditer(window) if m.start() + 1 <= max_chars]
    clauses = [c for c in clauses if c >= max_chars // 2]
    if clauses:
        return clauses[-1]
    space = window.rfind(" ")
    return space if space > 0 else max_chars


def _units(text: str, max_chars: int) -> list[_Unit]:
    units: list[_Unit] = []
    for segment, heading in _segments(text):
        for sentence in split_sentences(re.sub(r"\s+", " ", segment)):
            while len(sentence) > max_chars:
                cut = _cut_point(sentence, max_chars)
                units.append(_Unit(sentence[:cut].strip()))
                sentence = sentence[cut:].strip()
            if sentence:
                units.append(_Unit(sentence, heading))
    return units


def split_units(text: str, max_chars: int) -> list[str]:
    """Split into sentences; split any sentence longer than max_chars."""
    return [u.text for u in _units(text, max_chars)]


def _joined(units: list[_Unit]) -> int:
    return len(" ".join(u.text for u in units))


def chunk_page(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    return [" ".join(u.text for u in group) for group in _pack(text, max_chars)]


def _pack(text: str, max_chars: int) -> list[list[_Unit]]:
    if max_chars < 50:
        raise ValueError("max_chars must be at least 50")
    units = _units(clean_text(text), max_chars)
    if not units:
        return []
    # Balanced target: the same number of chunks as greedy packing, but evenly sized.
    count = math.ceil(_joined(units) / max_chars)
    target = min(max_chars, _joined(units) / count * (1 + BALANCE_SLACK)) if count > 1 else max_chars
    overlap_limit = int(max_chars * OVERLAP_MAX_SHARE)

    chunks: list[list[_Unit]] = []
    current: list[_Unit] = []
    fresh = 0  # units in `current` that are not overlap
    for unit in units:
        size = _joined(current + [unit])
        section_break = unit.heading and _joined(current) >= SECTION_BREAK_SHARE * target
        if current and fresh and (size > max_chars or section_break
                                  or (size > target and not current[-1].heading)):
            carry: list[_Unit] = []
            while current and current[-1].heading:  # a heading never ends a chunk
                carry.insert(0, current.pop())
            if current:
                chunks.append(current)
            if carry:
                current = carry
            elif not unit.heading and len(current[-1].text) <= overlap_limit:
                current = current[-OVERLAP_UNITS:]  # same section continues: keep context
            else:
                current = []
            fresh = len(carry)
            if current and _joined(current + [unit]) > max_chars:
                if carry:  # heading + next sentence cannot share a chunk
                    chunks.append(carry)
                current, fresh = [], 0
        current.append(unit)
        fresh += 1
    if current and fresh:
        chunks.append(current)
    # Identical chunks are NOT dropped here (that could lose real text); HybridIndex.search
    # removes duplicate hits instead.
    return chunks


# ---- running headers, footers and page numbers ----------------------------------------
_EDGE_LINES = 2  # headers/footers are looked for in the first and last 2 lines of a page
_PAGE_NUMBER = re.compile(r"^(?:page\s*)?#(?:\s*(?:of|/)\s*#)?$|^[-\u2013\u2014\s]*#[-\u2013\u2014\s]*$")
# A repeated line with these words is a restriction marker, not decoration: it stays, so
# facts.py can still refuse claims from confidential, draft or roadmap pages.
_KEEP_REPEATED = re.compile(
    r"confiden|internal|draft|road ?map|beta|deprecated|preview|embargo|not for |do not ", re.I)


def _line_key(line: str) -> str:
    text = unicodedata.normalize("NFKC", line).casefold()
    return re.sub(r"\d+", "#", " ".join(text.split()))


def _edges(page: str) -> list[str]:
    lines = [line.strip() for line in (page or "").splitlines() if line.strip()]
    return list(dict.fromkeys(lines[:_EDGE_LINES] + lines[-_EDGE_LINES:]))


def find_boilerplate(documents: list[list[str]]) -> set[str]:
    """Header/footer lines repeated on at least half the pages of a document (2+ pages), or
    on at least half of all pages in the folder (3+ pages)."""
    found: set[str] = set()
    every: Counter[str] = Counter()
    for pages in documents:
        counts: Counter[str] = Counter()
        for page in pages:
            counts.update({_line_key(line) for line in _edges(page) if len(line) <= 150})
        every.update(counts)
        found |= {k for k, n in counts.items() if n >= 2 and n >= len(pages) / 2}
    total = sum(len(pages) for pages in documents)
    found |= {k for k, n in every.items() if n >= 3 and n >= total / 2}
    return {k for k in found if not _KEEP_REPEATED.search(k) and k.strip("#. ")}


def strip_boilerplate(page: str, boilerplate: set[str]) -> str:
    lines = (page or "").splitlines()
    filled = [i for i, line in enumerate(lines) if line.strip()]
    edges = set(filled[:_EDGE_LINES] + filled[-_EDGE_LINES:])
    kept = []
    for i, line in enumerate(lines):
        key = _line_key(line)
        if i in edges and (key in boilerplate or _PAGE_NUMBER.match(key)):
            continue
        kept.append(line)
    return "\n".join(kept)


def read_pages(path: Path) -> list[str]:
    path = Path(path)
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError(f"{path.name}: password-protected PDF")
        return [page.extract_text() or "" for page in reader.pages]
    except IngestError:
        raise
    except Exception as exc:  # pypdf raises many unrelated types on bad files
        raise IngestError(f"{path.name}: could not read PDF ({exc})") from exc


def chunk_document(name: str, pages: list[str], max_chars: int = MAX_CHARS,
                   boilerplate: set[str] = frozenset()) -> list[Chunk]:
    chunks: list[Chunk] = []
    for number, text in enumerate(pages, start=1):
        text = strip_boilerplate(text, boilerplate)
        for i, group in enumerate(_pack(text, max_chars)):
            piece = " ".join(u.text for u in group)
            key = f"v{CHUNKER_VERSION}|{name}|{number}|{i}|{piece}"
            digest = hashlib.sha256(key.encode()).hexdigest()
            headings = tuple(dict.fromkeys(u.text for u in group if u.heading))
            chunks.append(Chunk(digest[:12], name, number, piece, headings))
    return chunks


def load_pdf(path: Path, max_chars: int = MAX_CHARS) -> list[Chunk]:
    path = Path(path)
    pages = read_pages(path)
    chunks = chunk_document(doc_name_from_path(path), pages, max_chars, find_boilerplate([pages]))
    if not chunks:
        raise IngestError(f"{path.name}: no extractable text (scanned images need OCR)")
    return chunks


def _folder_pdfs(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise IngestError(f"Folder not found: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".pdf")
    if not paths:
        raise IngestError(f"No PDF files in {folder}")
    names = [doc_name_from_path(p).casefold() for p in paths]
    if len(names) != len(set(names)):
        raise IngestError("Two PDFs map to the same document name; rename one")
    return paths


@dataclass(frozen=True)
class Skipped:
    file: str
    reason: str


@dataclass(frozen=True)
class FolderScan:
    chunks: list[Chunk]
    skipped: list[Skipped]  # unreadable PDFs: ingest continues without them
    removed: list[str]  # running header/footer lines that were removed


def scan_folder(folder: Path, max_chars: int = MAX_CHARS) -> FolderScan:
    """Chunk every readable PDF. One bad file never stops the rest; no usable file is an error."""
    paths = _folder_pdfs(folder)
    readable: list[tuple[Path, list[str]]] = []
    skipped: list[Skipped] = []
    for path in paths:
        try:
            pages = read_pages(path)
        except IngestError as exc:
            skipped.append(Skipped(path.name, str(exc).split(": ", 1)[-1]))
            continue
        if not any(page.strip() for page in pages):
            skipped.append(Skipped(path.name, "no extractable text (scanned images need OCR)"))
            continue
        readable.append((path, pages))
    boilerplate = find_boilerplate([pages for _, pages in readable])
    chunks: list[Chunk] = []
    for path, pages in readable:
        found = chunk_document(doc_name_from_path(path), pages, max_chars, boilerplate)
        if found:
            chunks += found
        else:
            skipped.append(Skipped(path.name, "only header/footer text"))
    if not chunks:
        detail = "; ".join(f"{s.file}: {s.reason}" for s in skipped)
        raise IngestError(f"No usable PDF text in {folder}" + (f" ({detail})" if detail else ""))
    examples: dict[str, str] = {}  # one example line per removed pattern
    for _, pages in readable:
        for page in pages:
            for line in _edges(page):
                examples.setdefault(_line_key(line), line.strip())
    removed = sorted(examples[k] for k in boilerplate if k in examples)
    return FolderScan(chunks, sorted(skipped, key=lambda s: s.file), removed)


def folder_boilerplate(folder: Path) -> list[str]:
    """The header/footer lines ingest removes from this folder (for reporting)."""
    return scan_folder(folder).removed


def load_folder(folder: Path, max_chars: int = MAX_CHARS) -> list[Chunk]:
    return scan_folder(folder, max_chars).chunks
