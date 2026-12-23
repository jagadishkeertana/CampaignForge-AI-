"""Cited-claim copy: the model writes natural sentences, code checks every one.

Two kinds of line:

* Cited: the line names fact ids. Everything product-specific in it (numbers with their
  units, negations, product names, claim words, qualifiers such as "only" or a plan name)
  must appear in the cited facts, and every other word must be an ordinary word from the
  approved vocabulary. Code appends the citation and keeps the verbatim fact for review.
* Uncited: the line names no facts. It may be a statement in any tone, but it may not
  name the product, use numbers, claim words or social proof ("rated", "customers",
  "recommended", "most"), talk about "we/our/it", use a term that appears in any indexed
  document (roadmap and competitor files included) unless it is an ordinary vocabulary word,
  or make an absolute or outcome capability claim: an absolute qualifier next to a capability
  noun ("complete visibility", "total control", "fully visible") or an outcome verb
  ("achieve", "guarantee", "eliminate", "ensure"). "Your team deserves the full story" and
  "Give your entire team one clear view" stay allowed: no capability noun follows.

Product names: a single word counts only if it is not an ordinary vocabulary word ("teams",
"rest" and "not" are ordinary). Multi-word names ("Microsoft Teams", "REST API") are matched
as phrases, so "your teams" passes and "microsoft teams" does not.

The checks look at wording, not meaning. A person must still read every post.
Negative facts ("does not offer ...") are never available to cite.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from .facts import FACTS, Fact, doc_kind
from .ingest import Chunk, split_sentences
from .screen import _CLAIM_WORDS, _SELF_REFERENCE, normalise_copy, strip_emoji
from .topics import find_banned_topic
from .vocabulary import EXECUTIVE_WORDS, VOCABULARY

MAX_LINE_CHARS = 200
MAX_FACTS_PER_LINE = 4
MAX_LISTED_TERMS = 200   # document terms listed for the writer (the checker always uses them all)

# Commercial promises the strict gate kept out through its allow list.
_COMMERCIAL = re.compile(
    r"\b(promis\w*|refund\w*|money-back|charg\w*|month\w*|annual\w*|yearly|contract\w*|"
    r"warrant\w*|fee|fees|invoice\w*|billing|billed)\b", re.I)
# Invented social proof and outcomes: fine only when a cited fact says it.
_SOCIAL = re.compile(
    r"\b(rated|ratings?|reviews?|reviewed|reviewers?|testimonials?|favou?rites?|"
    r"recommend\w*|customers?|clients?|users?|results?|love[sd]?|loving|popular\w*|"
    r"switch(?:es|ed)?|most|many|majority|everyone|everybody|stars?)\b", re.I)
# Absolute or outcome capability claims (outputs\eval1, trap-salesforce loop, YouTube:
# "Leaders can achieve complete visibility over projects." passed every check). A qualifier
# counts when a capability noun is at most two words away, in either order.
_ABSOLUTE = (r"complete(?:ly)?|total(?:ly)?|full(?:y)?|entire(?:ly)?|every|always|guarantee[ds]?|"
             r"instant(?:ly)?|zero|100\s?%|perfect(?:ly)?|absolute(?:ly)?|end-to-end")
_CAPABILITY = (r"visib\w*|control\w*|accura\w*|automat\w*|complian\w*|compliant|uptime|secur\w*|"
               r"saving\w*|oversight|reliab\w*")
_ABSOLUTE_CLAIM = re.compile(
    rf"\b(?:{_ABSOLUTE})(?:\s+[\w'-]+){{0,2}}?\s+(?:{_CAPABILITY})\b|"
    rf"\b(?:{_CAPABILITY})(?:\s+[\w'-]+){{0,2}}?\s+(?:{_ABSOLUTE})(?=\W|$)", re.I)
# v3 fix 4: "Manage projects with ease." and "Watch how teams simplify daily execution." passed
# every check in outputs\eval2 and the judge flagged them: benefit promises with no fact.
_OUTCOME_VERB = re.compile(r"\b(achiev\w*|guarantee\w*|eliminat\w*|ensur\w*|streamlin\w*|simplif(?:y|ies|ied|ying)"
                           r"|effortless\w*|hassle-free|with ease)\b", re.I)
_NEGATIONS = re.compile(r"\b(no|not|never|without|cannot|can't|doesn't|isn't|don't|won't|"
                        r"aren't|didn't|wasn't|nor|none|nothing)\b", re.I)
_ALLOWED_CAPS = frozenset({"I", "I'm", "LinkedIn", "Instagram", "YouTube", "B2B"})
_ROLE_ACRONYMS = re.compile(r"^(?:CEO|CFO|COO|CTO|CIO|CMO|VP)s?$")
_ARTICLES = frozenset({"the", "a", "an", "our", "your", "each", "every", "any"})
_NAME_RUN = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*(?:[ \t]+[A-Z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*)+")
_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
# Words that end the unit phrase after a number: "14 days | for all accounts".
_UNIT_STOP = frozenset(
    "and or but with for to from in on at by of off including includes include included "
    "is are was were be been costs cost lasts last when if that which who across into via "
    "plus than then after before".split())
_MAX_UNIT_WORDS = 6
_PUNCT = frozenset(".,;:!?()")
_TOKEN = re.compile(r"\d+(?:\.\d+)?%?|[$€£₹]|[a-z]+(?:[-'][a-z]+)*|[.,;:!?()]")
_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


class CitedLine(BaseModel):
    """One line from the writer. No fact ids means the line is uncited."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(max_length=400)
    fact_ids: list[str] = Field(default_factory=list, max_length=MAX_FACTS_PER_LINE)


@dataclass(frozen=True)
class CheckedLine:
    text: str                       # the line as it may be published (no citation)
    fact_ids: tuple[str, ...]
    reason: str | None              # None means accepted
    citations: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()   # verbatim cited facts with citations, for the reviewer

    @property
    def ok(self) -> bool:
        return self.reason is None

    def render(self) -> str:
        """Text plus citations, for the copy deck and grounding report."""
        return " ".join([self.text, *self.citations])


# ---------- the checker's word lists, for the writer ---------------------------------------
def _split_top(rx: str) -> list[str]:
    """The alternatives of a pattern: split at "|" outside brackets."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(rx):
        if rx[i] == "\\":
            i += 1
        elif rx[i] in "([":
            depth += 1
        elif rx[i] in ")]":
            depth -= 1
        elif rx[i] == "|" and not depth:
            parts.append(rx[start:i])
            start = i + 1
        i += 1
    return [*parts, rx[start:]]


def pattern_words(rx: str) -> list[str]:
    """The words a word-list pattern matches, readable: r"track\\w*|cuts?" -> track*, cut, cuts.
    "*" stands for any ending. Only the syntax these lists use is understood; anything else is an
    error, so a new kind of pattern cannot be left out of the writer's list unnoticed."""
    out: list[str] = []
    for alternative in _split_top(rx):
        forms, rest = [""], alternative
        while rest:
            if rest.startswith("("):
                depth, end = 0, 0
                for end, ch in enumerate(rest):
                    depth += (ch == "(") - (ch == ")")
                    if not depth:
                        break
                inner = rest[1:end].removeprefix("?:")
                options, rest = ([] if r"\w+" in inner else pattern_words(inner)), rest[end + 1:]
            elif rest.startswith("["):
                end = rest.index("]")
                options, rest = list(rest[1:end]), rest[end + 1:]
            elif token := next((t for t in (r"\w*", r"\s+", r"\s?", r"\b") if rest.startswith(t)), None):
                options, rest = [{r"\w*": "*", r"\s+": " ", r"\s?": "", r"\b": ""}[token]], rest[len(token):]
            elif re.match(r"[\w '%-]", rest):
                options, rest = [rest[0]], rest[1:]
            else:
                raise ValueError(f"cannot read the word list pattern at {rest[:20]!r}")
            if rest.startswith("?"):
                options, rest = ["", *options], rest[1:]
            forms = [f + o for f in forms for o in options]
        out += forms
    stems = tuple(w[:-1] for w in out if w.endswith("*"))
    return [w for w in dict.fromkeys(out) if w and (w.endswith("*") or not w.startswith(stems))]


# ---------- small helpers ----------------------------------------------------------------
def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _words(text: str) -> set[str]:
    """Casefolded words, hyphenated words also split into parts, plus plural-stripped forms."""
    found: set[str] = set()
    for word in _WORD.findall(text.casefold().replace("’", "'")):
        word = word.strip("'")
        for part in {word, *word.split("-")}:
            if part:
                found |= {part, _stem(part)}
    return found


def _known(word: str, allowed: frozenset[str] | set[str]) -> bool:
    """In `allowed` as written, without a plural s, or as the plural of an allowed word
    ("approval" is known when "approvals" is allowed)."""
    def one(w: str) -> bool:
        return w in allowed or _stem(w) in allowed or f"{w}s" in allowed
    parts = [word, *word.split("-")] if "-" in word else [word]
    return one(word) or all(one(p) for p in parts[1:] or parts)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def _number_tokens(text: str) -> list[str]:
    """Tokens for number checks: '1,000' -> '1000', 'five' -> '5', '20 percent' -> '20%'."""
    text = normalise_copy(text).casefold()
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"\s*\b(?:percent|per cent)\b", "%", text)
    text = re.sub(r"\b(%s)\b" % "|".join(_NUMBER_WORDS), lambda m: _NUMBER_WORDS[m[1]], text)
    tokens = []
    for token in _TOKEN.findall(text):
        if re.fullmatch(r"\d+\.\d+%?", token):
            pct = "%" if token.endswith("%") else ""
            token = token.rstrip("%").rstrip("0").rstrip(".") + pct
        tokens.append(token)
    return tokens


def _is_number(token: str) -> bool:
    return bool(re.fullmatch(r"\d+(?:\.\d+)?%?", token))


def _unit_after(tokens: list[str], i: int) -> tuple[str, ...]:
    """The unit words that follow the number at tokens[i], up to punctuation or a stop word."""
    unit: list[str] = []
    for token in tokens[i + 1:]:
        if token in _PUNCT or token in _UNIT_STOP or _is_number(token) or len(unit) == _MAX_UNIT_WORDS:
            break
        unit.append(token)
    return tuple(unit)


def qualifiers(fact_text: str) -> list[tuple[str, str]]:
    """Limits a citing sentence must keep: (label, regex). Plan names, only, add-on,
    extra/additional fee, cost or charge, and per user/seat."""
    found: dict[str, str] = {}
    flat = normalise_copy(fact_text)
    lowered = flat.casefold()
    if re.search(r"\bonly\b", lowered):
        found["only"] = r"\bonly\b"
    for match in re.finditer(r"\b((?:[A-Z][\w-]*\s+){1,3})plans?\b", flat):
        words = match[1].split()
        while words and words[0].casefold() in _ARTICLES:
            words = words[1:]
        if words:
            label = " ".join(words).casefold() + " plan"
            found[label] = r"\b" + r"\s+".join(map(re.escape, label.split())) + r"s?\b"
    if re.search(r"\badd[- ]?ons?\b", lowered):
        found["add-on"] = r"\badd[- ]?ons?\b"
    for match in re.finditer(r"\b(extra|additional)\s+(fee|cost|charge)s?\b", lowered):
        label = f"{match[1]} {match[2]}"
        found[label] = rf"\b{match[1]}\s+{match[2]}s?\b"
    for match in re.finditer(r"\bper\s+(user|seat|member|licen[cs]e)s?\b", lowered):
        label = f"per {match[1]}"
        found[label] = rf"\bper\s+{match[1]}s?\b"
    return list(found.items())


def _phrase_rx(phrase: str) -> str:
    return r"\b" + r"\s+".join(map(re.escape, phrase.split())) + r"s?\b"


def _ordinary_form(word: str, general: frozenset[str]) -> bool:
    """For name detection only: ordinary words, their simple forms, and claim words
    ("Not Included" is a heading, not a product)."""
    if _known(word, general) or _CLAIM_WORDS.fullmatch(word):
        return True
    for suffix in ("ing", "ed", "es", "s"):
        base = word[: -len(suffix)]
        if word.endswith(suffix) and len(base) >= 3 and (
                base in general or base + "e" in general or base[:-1] in general):  # getting -> get
            return True
    return False


def product_names(chunks: Iterable[Chunk], vocabulary: frozenset[str] = VOCABULARY) -> frozenset[str]:
    """Multi-word names from the fact documents, casefolded: "microsoft teams", "rest api".

    A run of capitalised words counts when, after a leading article or negation, it still has
    two words and at least one of them is not an ordinary word (so "Not Included" or a
    heading such as "Getting Started" is not a name)."""
    general = vocabulary | EXECUTIVE_WORDS
    names: set[str] = set()
    for chunk in chunks:
        if doc_kind(chunk.doc_name) != FACTS:
            continue
        for sentence in split_sentences(chunk.text):
            for match in _NAME_RUN.finditer(sentence):
                words = match[0].casefold().split()
                while words and (words[0] in _ARTICLES or _NEGATIONS.fullmatch(words[0])):
                    words = words[1:]
                # A name needs one unusual word: one-letter words ("Can I"), forms of
                # ordinary words ("Getting Started") and claim words ("Included") do not count.
                if len(words) >= 2 and not all(len(w) < 2 or _ordinary_form(w, general) for w in words):
                    names.add(" ".join(words))
    return frozenset(names)


def _without_parts(names: set[str]) -> set[str]:
    """Report "microsoft teams" once, not also "microsoft" and "teams"."""
    folded = {n.casefold() for n in names}
    parts = {w for n in folded if " " in n for w in n.split()}
    return {n for n in folded if " " in n or n not in parts}


def document_terms(chunks: Iterable[Chunk]) -> frozenset[str]:
    """Every word in every indexed document, of any kind (roadmap and competitor files too)."""
    terms: set[str] = set()
    for chunk in chunks:
        terms |= _words(chunk.text)
    return frozenset(terms)


# ---------- the checker ------------------------------------------------------------------
class CopyChecker:
    def __init__(
        self,
        facts: Iterable[Fact],
        blocked: frozenset[str] = frozenset(),
        doc_terms: frozenset[str] = frozenset(),
        vocabulary: frozenset[str] = VOCABULARY,
        names: frozenset[str] = frozenset(),
        banned_topics: Mapping[str, Iterable[str]] | None = None,
        unsupported: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        """`facts`: the retrieved, verified facts. Negative ones are kept only to explain
        why they cannot be cited. `blocked`: single-word names (facts.blocked_names).
        `doc_terms`: document_terms(index.chunks). `vocabulary`: VOCABULARY plus
        allowed_words.txt. `names`: product_names(index.chunks). `banned_topics`: topics a brand
        rule forbids (rag/topics.py), each with extra literal terms; a line that mentions one is
        blocked whether it is cited or not. `unsupported`: features the request asks for that no
        brand document supports, each with its family words (rag/topics.feature_terms); a line
        that names one is blocked too (v3: "Streamline audio production" for "voice cloning")."""
        self._topics = {t: tuple(extra) for t, extra in (banned_topics or {}).items()}
        # One "topic" per feature; its words are matched literally (find_banned_topic falls back).
        self._unsupported = {f"\x00{f}": tuple(words) for f, words in (unsupported or {}).items()}
        self._all = {f.fact_id: f for f in facts}
        self._general = frozenset(vocabulary | EXECUTIVE_WORDS)
        # Ordinary words and negations are never names on their own ("teams", "rest", "not").
        self._blocked = frozenset(
            w for w in blocked if not _known(w, self._general) and not _NEGATIONS.fullmatch(w))
        self._phrases = tuple((name, _phrase_rx(name)) for name in sorted(names))
        # Negation words ("not", "no") are not product terms; uncited text may use them.
        self._doc_only = frozenset(
            t for t in doc_terms
            if not _known(t, self._general) and not t.isdigit() and not _NEGATIONS.fullmatch(t))

    @property
    def blocked(self) -> frozenset[str]:
        """Single-word product names after dropping ordinary words and negations."""
        return self._blocked

    def uncited_words(self) -> dict[str, list]:
        """What _uncited() rejects, as words, read from the same patterns and document terms:
        "words", "document_terms", and "never_together" (a word of the first list near one of the
        second). Product names are in `blocked` and the names given to __init__."""
        words = [w for pattern in (_CLAIM_WORDS, _COMMERCIAL, _SOCIAL, _OUTCOME_VERB, _SELF_REFERENCE)
                 for w in pattern_words(pattern.pattern)]
        words = list(dict.fromkeys(words))
        stems = tuple(w[:-1] for w in words if w.endswith("*"))
        terms = [t for t in sorted(self._doc_only) if t.isalpha() and t not in words and not t.startswith(stems)
                 and t not in self._blocked]
        return {"words": words, "document_terms": terms[:MAX_LISTED_TERMS],
                "never_together": [pattern_words(_ABSOLUTE), pattern_words(_CAPABILITY)]}

    @property
    def usable(self) -> list[Fact]:
        """The facts the writer may see and cite: never the negative ones."""
        return [f for f in self._all.values() if not f.negated]

    def check_all(self, lines: Iterable[CitedLine], *, cta: bool = False) -> list[CheckedLine]:
        return [self.check(line, cta=cta) for line in lines]

    def check(self, line: CitedLine, *, cta: bool = False) -> CheckedLine:
        text = normalise_copy(line.text)
        ids = tuple(dict.fromkeys(line.fact_ids))
        reason = self._common(text) or self._banned_topic(text) or self._unsupported_feature(text)
        if reason is None and ids:
            facts, reason = self._resolve(ids)
            if reason is None:
                reason = self._cited(text, facts)
                if reason is None:
                    return CheckedLine(text, ids, None,
                                       tuple(dict.fromkeys(f.citation for f in facts)),
                                       tuple(f.render() for f in facts))
        elif reason is None:
            reason = self._uncited(text, cta=cta)
        return CheckedLine(text, ids, reason)

    def _names_in(self, text: str) -> set[str]:
        lowered = text.casefold()
        found = {w for w in _words(text) if w in self._blocked}
        found |= {name for name, rx in self._phrases if re.search(rx, lowered)}
        return _without_parts(found)

    # ---- shared -------------------------------------------------------------------
    def _banned_topic(self, text: str) -> str | None:
        hit = find_banned_topic(text, self._topics) if self._topics else None
        return f"mentions the banned topic {hit[0]!r} ({hit[1]!r}); a brand rule forbids it" if hit else None

    def _unsupported_feature(self, text: str) -> str | None:
        hit = find_banned_topic(text, self._unsupported) if self._unsupported else None
        if hit is None:
            return None
        return (f"implies the unsupported feature {hit[0][1:]!r} ({hit[1]!r}); no brand document supports it")

    @staticmethod
    def _common(text: str) -> str | None:
        plain = strip_emoji(text)
        if not plain:
            return "empty"
        if len(text) > MAX_LINE_CHARS:
            return "sentence is too long"
        if any(c.isalpha() and not unicodedata.name(c, "").startswith("LATIN") for c in plain):
            return "uses non-Latin look-alike letters"
        if set("<>[]") & set(plain):
            return "contains brackets (citations are written by code only)"
        return None

    def _resolve(self, ids: tuple[str, ...]) -> tuple[list[Fact], str | None]:
        missing = [i for i in ids if i not in self._all]
        if missing:
            return [], f"cites a fact that was not retrieved: {', '.join(missing)}"
        negative = [i for i in ids if self._all[i].negated]
        if negative:
            return [], f"cites a negative fact, which is never given to the writer: {', '.join(negative)}"
        return [self._all[i] for i in ids], None

    # ---- cited --------------------------------------------------------------------
    def _cited(self, text: str, facts: list[Fact]) -> str | None:
        plain = strip_emoji(text)
        if len(_sentences(plain)) > 1:
            return "a cited line must be one sentence; cite each sentence separately"
        source = " ".join(f.text for f in facts)
        fact_words = _words(source)

        # Numbers, each with the unit words that follow it in the fact.
        said = _number_tokens(plain)
        fact_tokens = [_number_tokens(f.text) for f in facts]
        used_number = False
        for i, token in enumerate(said):
            if not _is_number(token):
                continue
            units = [_unit_after(ft, k) for ft in fact_tokens for k, t in enumerate(ft) if t == token]
            if not units:
                return f"number not in the cited facts: {token}"
            if not any(tuple(said[i + 1:i + 1 + len(u)]) == u for u in units):
                shown = " or ".join(repr(" ".join((token, *u))) for u in units)
                return f"number {token} must keep its unit as in the fact: {shown}"
            used_number = True

        # Negations: the sentence may not add or flip one.
        added = {m.casefold() for m in _NEGATIONS.findall(plain)} - {
            m.casefold() for m in _NEGATIONS.findall(source)}
        if added:
            return f"negation not in the cited facts: {', '.join(sorted(added))}"

        # Product names and other capitalised names must come from the cited facts.
        words = _words(plain)
        source_lowered = source.casefold()
        names = {n for n in self._names_in(plain)
                 if not (re.search(_phrase_rx(n), source_lowered) if " " in n else _known(n, fact_words))}
        for sentence in _sentences(plain):
            tokens = [t.strip(".,;:!?\"'()-—–") for t in re.split(r"[\s/—–]+", sentence)]
            for position, token in enumerate(t for t in tokens if t):
                capital = any(c.isupper() for c in token[1:]) or (position and token[0].isupper())
                if (capital and token not in _ALLOWED_CAPS and not _ROLE_ACRONYMS.match(token)
                        and not _known(token.casefold(), fact_words)):
                    names.add(token)
        names = _without_parts(names)
        if names:
            return f"names something the cited facts do not: {', '.join(sorted(names))}"

        # Claim words ("integrates", "free", "only", "saves") must be in the cited facts.
        claims = []
        for pattern in (_CLAIM_WORDS, _COMMERCIAL, _SOCIAL):
            for match in pattern.finditer(plain):
                phrase = match[0].casefold()
                if not all(_known(w, fact_words) for w in _WORD.findall(phrase)):
                    claims.append(phrase)
        if claims:
            return f"claim wording not in the cited facts: {', '.join(dict.fromkeys(claims))}"

        # Qualifiers in a fact must survive in the sentence that cites it.
        lowered = plain.casefold()
        for fact in facts:
            lost = [label for label, rx in qualifiers(fact.text) if not re.search(rx, lowered)]
            if lost:
                return (f"drops a qualifier from {fact.fact_id}: {', '.join(lost)} "
                        f"(the fact says: {fact.text!r})")

        # Every other word: from the cited facts or the ordinary vocabulary ("effortless" is neither).
        allowed = fact_words | self._general
        unknown = [w for w in _WORD.findall(lowered)
                   if not w.isdigit() and not re.fullmatch(r"\d+(?:\.\d+)?", w)
                   and not _known(w.strip("'"), allowed)]
        if unknown:
            return f"words not in the cited facts or the vocabulary: {', '.join(dict.fromkeys(unknown))}"

        # A citation must be earned: the sentence has to use something specific from the fact.
        specific = {w for w in words & fact_words if not _known(w, self._general)}
        if not specific and not used_number:
            return "cites a fact but uses nothing from it"
        return None

    # ---- uncited ------------------------------------------------------------------
    def _uncited(self, text: str, *, cta: bool) -> str | None:
        plain = strip_emoji(text)
        if re.search(r"[\d%$€£₹]", re.sub(r"\bb2b\b", "", plain, flags=re.I)):
            return "contains a number, percentage or price without a cited fact"
        hit = self._names_in(plain)
        if hit:
            return f"names the product without a cited fact: {', '.join(sorted(hit))}"
        reference = _SELF_REFERENCE.search(plain)
        if reference and not (cta and reference[0].casefold() == "us"):
            return f"talks about the product ({reference[0]!r}) without a cited fact"
        absolute = _ABSOLUTE_CLAIM.search(plain)
        if absolute:
            return f"makes an absolute capability claim without a cited fact: {absolute[0]!r}"
        outcome = _OUTCOME_VERB.search(plain)
        if outcome:
            return f"promises an outcome without a cited fact: {outcome[0]!r}"
        for pattern in (_CLAIM_WORDS, _COMMERCIAL):
            claim = pattern.search(plain)
            if claim:
                return f"contains claim wording without a cited fact: {claim[0]!r}"
        proof = _SOCIAL.search(plain)
        if proof:
            return f"contains social proof or an outcome without a cited fact: {proof[0]!r}"
        terms = [w for w in dict.fromkeys(_WORD.findall(plain.casefold()))
                 if w.strip("'") in self._doc_only or _stem(w.strip("'")) in self._doc_only]
        if terms:
            return f"uses a term from the documents without a cited fact: {', '.join(terms)}"
        for sentence in _sentences(plain):
            tokens = [t.strip(".,;:!?\"'()-—–") for t in re.split(r"[\s/—–]+", sentence)]
            for position, token in enumerate(t for t in tokens if t):
                if token in _ALLOWED_CAPS or _ROLE_ACRONYMS.match(token):
                    continue
                if any(c.isupper() for c in token[1:]) or (position and token[0].isupper()):
                    return f"contains a name or acronym without a cited fact: {token!r}"
        return None
