"""Checks on a file before it becomes a company's document, logo or word list.

The first bytes decide what a file is; its name is only checked as well, and a content type sent
with it is never read. Each check has two ways in: a file on this computer (the command line:
add_document, set_logo, set_words) and the bytes of an upload (the API: save_document, save_logo,
save_words). The first reads the file and calls the second.
"""
from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from campaignforge.rag.cited_copy import CitedLine, CopyChecker, _known
from campaignforge.rag.errors import IngestError, RagError
from campaignforge.rag.facts import blocked_names
from campaignforge.rag.ingest import chunk_document, doc_name_from_path, find_boilerplate, load_folder, read_pages
from campaignforge.rag.vocabulary import VOCABULARY
from campaignforge.store import DOC_TYPES, AppStore, CompanyPaths, Document
from campaignforge.tools.banner import load_logo

MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_LOGO_BYTES = 5 * 1024 * 1024
MAX_WORDS_BYTES = 64 * 1024
MAX_WORDS = 500
ALLOWED_WORDS = "allowed_words.txt"      # in docs/, where the grounder reads it at every run
MAX_STEM_CHARS = 80
_PDF = b"%PDF-"
_LOGO_TYPES = {b"\x89PNG\r\n\x1a\n": "logo.png", b"\xff\xd8\xff": "logo.jpg"}
_PLAIN_WORD = re.compile(r"[a-z]+(?:[-'][a-z]+)*")
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com\d|lpt\d)", re.I)   # Windows device names


class CompanyError(ValueError):
    """A request about a company that cannot be done; the message says what to do."""


class NotFound(CompanyError):
    """No such company or document."""


class AlreadyExists(CompanyError):
    """The name or the file is taken."""


@dataclass(frozen=True)
class Added:
    document: Document
    empty_pages: int      # pages with no readable text, e.g. scanned pages in a mixed file


def _base_name(name: str) -> str:
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def safe_file_name(name: str) -> str:
    """A plain ASCII file name, letters, digits, spaces, "-" and "_" only. No folder part survives,
    and no bracket or comma: the name is printed in citations, "[Doc Name, Page X]"."""
    base = _base_name(name)
    stem = base[:-4] if base.casefold().endswith(".pdf") else base
    plain = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    plain = re.sub(r"[^A-Za-z0-9 _-]+", "_", plain)
    plain = re.sub(r"\s+", " ", plain)[:MAX_STEM_CHARS].strip(" _-")
    if not plain:
        raise CompanyError(f"{base!r} has no usable letters or digits; rename the file and try again")
    return f"{'doc_' if _RESERVED.fullmatch(plain) else ''}{plain}.pdf"


def _read(source: Path, limit: int, what: str) -> bytes:
    source = Path(source)
    try:
        if not source.is_file():
            raise CompanyError(f"file not found: {source}")
        with source.open("rb") as f:
            data = f.read(limit + 1)      # never more than the limit, whatever the file size says
    except OSError as exc:
        raise CompanyError(f"cannot read {source} ({type(exc).__name__})") from exc
    return check_size(source.name, data, limit, what)


def too_large(name: str, limit: int, what: str) -> str:
    size = f"{limit // (1024 * 1024)} MB" if limit >= 1024 * 1024 else f"{limit // 1024} KB"
    return f"{name} is over the {size} limit for a {what}"


def check_size(name: str, data: bytes, limit: int, what: str) -> bytes:
    if len(data) > limit:
        raise CompanyError(too_large(name, limit, what))
    if not data:
        raise CompanyError(f"{name} is empty")
    return data


def add_document(store: AppStore, paths: CompanyPaths, source: Path, doc_type: str) -> Added:
    """Check a PDF, copy it into the company's docs/ and record it. All or nothing."""
    source = Path(source)
    return save_document(store, paths, source.name, _read(source, MAX_PDF_BYTES, "PDF"), doc_type)


def save_document(store: AppStore, paths: CompanyPaths, name: str, data: bytes, doc_type: str) -> Added:
    """The same for an upload. `name` is the sender's: it is cleaned, and only then becomes a path."""
    name = _base_name(name)
    if doc_type not in DOC_TYPES:
        raise CompanyError(f"unknown document type {doc_type!r}; use {', '.join(DOC_TYPES)}")
    if not name.casefold().endswith(".pdf"):
        raise CompanyError(f"{name} is not a .pdf file; only PDFs can be added")
    check_size(name, data, MAX_PDF_BYTES, "PDF")
    if not data.startswith(_PDF):
        raise CompanyError(f"{name} is not a PDF (its first bytes are not {_PDF.decode()}), whatever its name says")
    file_name = safe_file_name(name)
    doc_name, digest = doc_name_from_path(Path(file_name)), hashlib.sha256(data).hexdigest()
    for old in store.documents(paths.company_id):
        if old.sha256 == digest:
            raise AlreadyExists(f"{name} is already here as {old.file_name} (document {old.id}, type "
                                f"{old.doc_type}); remove that one first to change its type")
        if old.doc_name.casefold() == doc_name.casefold():
            raise AlreadyExists(f"{name} would be cited as {doc_name!r}, like {old.file_name} (document "
                                f"{old.id}); rename the file or remove that one first")
    target = paths.docs / file_name
    if target.exists():
        raise AlreadyExists(f"{target} already exists but is not a recorded document; move it away first")
    temp = paths.docs / f".upload-{digest[:16]}.tmp"      # not .pdf: ingest never reads it
    try:
        paths.docs.mkdir(parents=True, exist_ok=True)
        temp.write_bytes(data)
        try:
            pages = read_pages(temp)
        except IngestError as exc:
            raise CompanyError(f"{name}: {str(exc).split(': ', 1)[-1]}") from exc
        if not chunk_document(doc_name, pages, boilerplate=find_boilerplate([pages])):
            raise CompanyError(f"{name} has no text that can be read, so it is probably a scan. Scanned PDFs "
                               "are not supported (there is no OCR): add a PDF with real text")
        document = store.add_document(paths.company_id, file_name=file_name, doc_name=doc_name, doc_type=doc_type,
                                      pages=len(pages), sha256=digest)
        try:
            os.replace(temp, target)
        except OSError:
            store.remove_document(paths.company_id, document.id)
            raise
    except OSError as exc:
        raise CompanyError(f"cannot save {file_name} ({type(exc).__name__})") from exc
    finally:
        temp.unlink(missing_ok=True)
    return Added(document, sum(not p.strip() for p in pages))


def remove_document(store: AppStore, paths: CompanyPaths, which: str) -> Document:
    """`which`: the document's number or file name. Deletes the company's copy, not the original."""
    wanted = which.casefold()
    found = next((d for d in store.documents(paths.company_id)
                  if str(d.id) == which or d.file_name.casefold() == wanted), None)
    if found is None:
        raise NotFound(f"{paths.company_id} has no document {which!r}; see: "
                       f"python -m campaignforge.company docs {paths.company_id}")
    try:
        (paths.docs / found.file_name).unlink(missing_ok=True)
    except OSError as exc:      # open in another program: keep the row, so nothing disagrees
        raise CompanyError(f"cannot delete {found.file_name} ({type(exc).__name__}); close it and try again") from exc
    store.remove_document(paths.company_id, found.id)
    return found


def set_logo(paths: CompanyPaths, source: Path) -> Path:
    """Copy a real PNG or JPEG into the company's folder as logo.png or logo.jpg."""
    source = Path(source)
    return save_logo(paths, source.name, _read(source, MAX_LOGO_BYTES, "logo"))


def save_logo(paths: CompanyPaths, given_name: str, data: bytes) -> Path:
    """The same for an upload. `given_name` is only used in messages."""
    given_name = _base_name(given_name)
    check_size(given_name, data, MAX_LOGO_BYTES, "logo")
    name = next((n for magic, n in _LOGO_TYPES.items() if data.startswith(magic)), None)
    if name is None:
        raise CompanyError(f"{given_name} is not a PNG or JPEG image (checked by its first bytes)")
    target, temp = paths.folder / name, paths.folder / ".logo.tmp"
    try:
        temp.write_bytes(data)
        try:
            load_logo(temp)       # the whole image must be readable, not only its first bytes
        except ValueError as exc:
            raise CompanyError(f"{given_name} is damaged: it cannot be opened as an image") from exc
        os.replace(temp, target)
        for other in set(_LOGO_TYPES.values()) - {name}:
            (paths.folder / other).unlink(missing_ok=True)
    except OSError as exc:
        raise CompanyError(f"cannot save the logo ({type(exc).__name__})") from exc
    finally:
        temp.unlink(missing_ok=True)
    return target


@dataclass(frozen=True)
class WordsSet:
    path: Path
    words: list[str]
    no_effect: list[str]      # claim words such as "free": still only allowed in a cited line


def names_among(paths: CompanyPaths, words: set[str], doc_types: Mapping[str, str]) -> list[str]:
    """The product and plan names in the company's facts documents that these words would allow, with
    the checker's own rule ("brightdesks" allows "brightdesk"). Allowing one would switch off the
    check that a line naming the product cites a fact."""
    try:
        chunks = [replace(c, kind=doc_types.get(c.doc_name, "")) for c in load_folder(paths.docs)]
    except RagError:         # no documents yet; `ingest` checks again
        return []
    return sorted(n for n in blocked_names(chunks) if _known(n, words) and not _known(n, VOCABULARY))


def read_words(paths: CompanyPaths) -> set[str]:
    path = paths.docs / ALLOWED_WORDS
    return set(path.read_text("utf-8-sig", errors="ignore").casefold().split()) if path.is_file() else set()


def set_words(paths: CompanyPaths, source: Path, doc_types: Mapping[str, str]) -> WordsSet:
    """Save a list of ordinary words from the company's field, which uncited lines may then use. It
    replaces the earlier list. The claim checks do not change: numbers, prices, claim words and
    product names still need a cited fact."""
    source = Path(source)
    return save_words(paths, source.name, _read(source, MAX_WORDS_BYTES, "word list"), doc_types)


def save_words(paths: CompanyPaths, name: str, data: bytes, doc_types: Mapping[str, str]) -> WordsSet:
    """The same for an upload. `name` is only used in messages."""
    name = _base_name(name)
    check_size(name, data, MAX_WORDS_BYTES, "word list")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CompanyError(f"{name} is not a plain UTF-8 text file") from exc
    words = list(dict.fromkeys(text.casefold().split()))
    if not words:
        raise CompanyError(f"{name} has no words in it")
    bad = [w for w in words if not _PLAIN_WORD.fullmatch(w)]
    if bad:
        raise CompanyError(f"{name} may only hold plain words separated by spaces or new lines, without numbers "
                           f"or punctuation; not: {', '.join(repr(w[:30]) for w in bad[:5])}")
    if len(words) > MAX_WORDS:
        raise CompanyError(f"{name} has {len(words)} words; the limit is {MAX_WORDS}")
    names = names_among(paths, set(words), doc_types)
    if names:
        raise CompanyError(f"product or plan names cannot be allowed words, only a cited line may use them: "
                           f"{', '.join(names)}")
    checker = CopyChecker([], vocabulary=VOCABULARY | set(words))
    no_effect = [w for w in words if checker.check(CitedLine(text=w)).reason]
    target, temp = paths.docs / ALLOWED_WORDS, paths.docs / ".words.tmp"
    try:
        paths.docs.mkdir(parents=True, exist_ok=True)
        temp.write_text("\n".join(words) + "\n", encoding="utf-8", newline="\n")
        os.replace(temp, target)
    except OSError as exc:
        raise CompanyError(f"cannot save the words ({type(exc).__name__})") from exc
    finally:
        temp.unlink(missing_ok=True)
    return WordsSet(target, words, no_effect)
