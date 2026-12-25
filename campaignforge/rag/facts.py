"""Turns retrieved chunks into verbatim, citable facts and machine-readable brand rules."""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from .grounding import Claim, verify
from .ingest import Chunk, split_sentences

FACTS, BRAND, PLAYBOOK, OTHER = "facts", "brand", "playbook", "other"
MAX_FACT_CHARS = 300
_NOT_A_FACT = re.compile(
    r"\b(roadmap|planned|coming soon|upcoming|future|will|internal|confidential|draft|"
    r"deprecated|beta|competitor\w*|sample data|fictional|copyright|unsupported|limitations?|"
    r"unavailable|excluded|do not (?:share|publish|claim))\b", re.I)
_NEGATED = re.compile(r"\b(no|not|never|without|cannot|can't|doesn't|isn't|don't|won't)\b", re.I)
_PRONOUN_START = re.compile(r"^(it|its|this|that|they|these|those)\b", re.I)
_QUALIFIER = re.compile(
    r"^(only|however|except|but|note|available|subject to|requires?|excluding|limited|this|these|"
    r"that|availability|for an? |as an? add)|\b(only|add-?on|extra (?:fee|cost|charge)|"
    r"additional (?:fee|cost|charge))\b", re.I)
_DEPENDENT_START = re.compile(r"^(only|however|except|but|note|subject to|excluding)\b", re.I)
# From the first page with one of these, nothing later in that document is used as a claim.
_SECTION_RISK = re.compile(
    r"road ?map|wish ?list|\bplanned\b|\bplanning\b|coming (?:soon|next|later)|will soon|soon to|"
    r"upcoming|\bfuture\b(?!-)|next (?:year|quarter|release)|not (?:yet|at this time|included|supported|"
    r"available)|unsupported|unavailable|excluded|limitations?|\binternal\b|confidential|\bdraft\b|"
    r"deprecated|\bbeta\b|competitor", re.I)
_FOOTNOTE = re.compile(r"[*†‡]")
_ANSWER_LABEL = re.compile(r"^(?:A|Answer)\s*:\s*")
_PLATFORMS = ("linkedin", "instagram", "youtube")
_COMMON_CAPS = frozenset(
    "the a an and our your team plan flow sheets pro basic starter business enterprise free "
    "trial work us usd it this b2b monthly annual per".split())


def doc_kind(name: str) -> str:
    """Classify by file name. Unknown documents are never a source of product claims."""
    lowered = name.casefold()
    if re.search(r"road ?map|competit|comparison|internal|draft|archive|\bold\b", lowered):
        return OTHER
    if re.search(r"playbook|campaign", lowered):
        return PLAYBOOK
    if re.search(r"style|brand|guideline|voice", lowered):
        return BRAND
    if re.search(r"fact|product|spec|documentation|datasheet|pricing|faq|feature", lowered):
        return FACTS
    return OTHER


def chunk_kind(chunk: Chunk) -> str:
    """The type stored for the chunk's document, else today's file-name rules."""
    return chunk.kind or doc_kind(chunk.doc_name)


@dataclass(frozen=True)
class Fact:
    fact_id: str
    text: str
    citation: str
    chunk_id: str
    negated: bool

    def render(self) -> str:
        return f"{self.text} {self.citation}"


def _complete(sentence: str) -> bool:
    return (
        sentence.endswith((".", "!"))
        and (sentence[0].isupper() or sentence[0].isdigit())
        and len(sentence.split()) >= 4
    )


def restricted_pages(chunks: Iterable[Chunk]) -> set[tuple[str, int]]:
    """Pages that must not produce claims: roadmap or exclusion sections, and footnotes."""
    chunks = list(chunks)
    first_risk: dict[str, int] = {}
    pages: set[tuple[str, int]] = set()
    for chunk in chunks:
        if _SECTION_RISK.search(chunk.text):
            first_risk[chunk.doc_name] = min(chunk.page, first_risk.get(chunk.doc_name, chunk.page))
        if _FOOTNOTE.search(chunk.text):
            pages.add((chunk.doc_name, chunk.page))
    pages |= {(c.doc_name, c.page) for c in chunks
              if c.page >= first_risk.get(c.doc_name, c.page + 1)}
    return pages


def _streams(chunks: list[Chunk]) -> dict[str, list[tuple[str, int, set[str]]]]:
    """Each fact document as one sentence list: (sentence, page, chunk ids containing it)."""
    streams: dict[str, list[tuple[str, int, set[str]]]] = {}
    for chunk in chunks:
        if chunk_kind(chunk) != FACTS:
            continue
        stream = streams.setdefault(chunk.doc_name, [])
        sentences = split_sentences(chunk.text)
        if sentences and stream and stream[-1][1] == chunk.page and stream[-1][0] == sentences[0]:
            stream[-1][2].add(chunk.chunk_id)  # the overlap repeated from the previous chunk
            sentences = sentences[1:]
        stream.extend((sentence, chunk.page, {chunk.chunk_id}) for sentence in sentences)
    return streams


def extract_facts(chunks: Iterable[Chunk], selected: list[str]) -> list[Fact]:
    """Whole sentences from the selected fact chunks, verified against their page.

    `chunks` must be the whole index in document order, so that qualifiers and sentences
    cut at a chunk or page boundary can be recognised.
    """
    chunks = list(chunks)
    blocked_pages = restricted_pages(chunks)
    headings = {(c.doc_name, c.page, h) for c in chunks for h in c.headings}
    found: list[tuple[int, str, Chunk]] = []
    by_id = {c.chunk_id: c for c in chunks}
    for doc, stream in _streams(chunks).items():
        page_text: dict[int, str] = {}
        for sentence, page, _ in stream:
            page_text[page] = f"{page_text.get(page, '')} {sentence}".strip()
        for i, (sentence, page, ids) in enumerate(stream):
            if (doc, page, sentence) in headings:
                continue  # "Working with audit history." is a title, not a claim
            sentence = _ANSWER_LABEL.sub("", sentence)  # FAQ "A: The trial lasts 14 days."
            chosen = [selected.index(c) for c in ids if c in selected]
            if not chosen or (doc, page) in blocked_pages or _DEPENDENT_START.match(sentence):
                continue
            previous = stream[i - 1] if i else None
            if previous and (doc, previous[1], previous[0]) in headings:
                previous = None  # never glue "It ..." onto a heading
            if previous and previous[1] != page and not previous[0].endswith((".", "!", "?")):
                continue  # the tail of a sentence that started on the previous page
            if _PRONOUN_START.match(sentence):
                if not previous or previous[1] != page or not _complete(previous[0]):
                    continue
                sentence = f"{previous[0]} {sentence}"
            j, usable = i + 1, True
            while j < len(stream) and _QUALIFIER.search(stream[j][0]):
                if stream[j][1] != page:
                    usable = False  # one citation cannot cover a limit on another page
                    break
                sentence = f"{sentence} {stream[j][0]}"
                j += 1
            if (usable and _complete(sentence) and len(sentence) <= MAX_FACT_CHARS
                    and not _NOT_A_FACT.search(sentence) and not set("<>[]*†‡") & set(sentence)):
                source = by_id[sorted(ids, key=lambda c: selected.index(c) if c in selected else 10**9)[0]]
                page_chunk = Chunk(source.chunk_id, doc, page, page_text[page])
                found.append((min(chosen), sentence, page_chunk))

    # A sentence already contained in a longer fact would print twice.
    found = [f for f in found
             if not any(f[1] != other[1] and f[1] in other[1] for other in found)]
    found.sort(key=lambda item: item[0])  # best pages first
    facts: list[Fact] = []
    seen: set[str] = set()
    for _, sentence, source in found:
        key = " ".join(sentence.split()).casefold()
        if key in seen:
            continue
        seen.add(key)
        report = verify([Claim(text=sentence, chunk_id=source.chunk_id, quote=sentence)], [source])
        if not report.has_support:
            continue
        facts.append(Fact(f"F{len(facts) + 1}", sentence, source.citation, source.chunk_id,
                          bool(_NEGATED.search(sentence))))
    return facts


def blocked_names(chunks: Iterable[Chunk]) -> frozenset[str]:
    """Proper nouns in the fact documents: model-written text may not mention them."""
    names: set[str] = set()
    for chunk in chunks:
        if chunk_kind(chunk) != FACTS:
            continue
        for sentence in split_sentences(chunk.text):
            tokens = re.findall(r"[A-Za-z][A-Za-z0-9]*", sentence)
            for position, token in enumerate(tokens):
                inner_capital = any(c.isupper() for c in token[1:])
                initial_name = (position == 0 and len(tokens) > 1 and token[0].isupper()
                                and tokens[1][0].isupper())
                if inner_capital or initial_name or (position and token[0].isupper()):
                    names.add(token.casefold())
    return frozenset(n for n in names - _COMMON_CAPS if len(n) > 2)


@dataclass
class BrandRules:
    accent_color: str | None = None
    primary_color: str | None = None
    hook_seconds: int | None = None
    preferred_cta: str | None = None
    no_emoji: set[str] = field(default_factory=set)
    max_hashtags: dict[str, int] = field(default_factory=dict)
    applied: list[str] = field(default_factory=list)  # "rule [Doc, Page X]"
    conflicts: list[str] = field(default_factory=list)  # documents that disagree
    sources: dict[str, str] = field(default_factory=dict)  # rule key -> citation used
    # Pillar 4 (brand memory) additions; documents never set these.
    tone: dict[str, str] = field(default_factory=dict)  # platform or "all" -> tone
    banned_words: set[str] = field(default_factory=set)
    banned_topics: set[str] = field(default_factory=set)  # rag/topics.py: "pricing", ...
    notes: list[str] = field(default_factory=list)
    overrides: list[str] = field(default_factory=list)  # memory replaced a document rule


def parse_brand_rules(chunks: Iterable[Chunk]) -> BrandRules:
    """Read enforceable rules from every brand and playbook page (not just retrieved ones).

    The first statement of a rule (in file-name order, then page order) wins. A later
    document that says something different is recorded in `conflicts`, never silently used.
    """
    rules = BrandRules()
    words = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}

    def claim(key: str, value, citation: str) -> bool:
        """Set a rule once; return True if this sentence is the source in use."""
        current = getattr(rules, key) if "." not in key else rules.max_hashtags.get(key.split(".")[1])
        if current is None:
            if "." in key:
                rules.max_hashtags[key.split(".")[1]] = value
            else:
                setattr(rules, key, value)
            rules.sources[key] = citation
            return True
        if current != value:
            note = (f"{key}: {current!r} {rules.sources[key]} vs {value!r} {citation}; "
                    f"using {current!r}")
            if note not in rules.conflicts:
                rules.conflicts.append(note)
        return current == value

    for chunk in chunks:
        if chunk_kind(chunk) not in (BRAND, PLAYBOOK):
            continue
        for sentence in split_sentences(chunk.text):
            lowered = sentence.casefold().replace("’", "'")
            named = [p for p in _PLATFORMS if p in lowered] or list(_PLATFORMS)
            cite = chunk.citation
            used = False
            accent = re.search(r"accent colou?r[^#.]*(#[0-9a-f]{6})\b", lowered)
            if accent:
                used |= claim("accent_color", accent[1].upper(), cite)
            main = re.search(r"primary colou?r[^#.]*(#[0-9a-f]{6})\b", lowered)
            if main:
                used |= claim("primary_color", main[1].upper(), cite)
            if "emoji" in lowered and re.search(r"\b(never|no|avoid|don't|do not)\b", lowered):
                rules.no_emoji.update(named)
                used = True
            tags = re.search(r"(?:at most|no more than|up to|maximum(?: of)?|max)\s+(\w+)\s+hashtags", lowered)
            if tags:
                value = int(tags[1]) if tags[1].isdigit() else words.get(tags[1])
                if value is not None:
                    for platform in named:
                        used |= claim(f"max_hashtags.{platform}", value, cite)
            hook = re.search(r"(\d+)[- ]second hook", lowered)
            if hook:
                used |= claim("hook_seconds", int(hook[1]), cite)
            cta = re.search(r"call[- ]to[- ]action is\s+[\"']?([^.\"'!]{2,30})", sentence, re.I)
            if cta:
                used |= claim("preferred_cta", cta[1].strip(), cite)
            if used:
                line = f"{sentence} {cite}"
                if line not in rules.applied:
                    rules.applied.append(line)
    if not rules.accent_color and rules.primary_color:
        rules.accent_color = rules.primary_color  # banners need one colour
    return rules
