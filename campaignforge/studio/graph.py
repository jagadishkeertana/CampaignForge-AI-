"""Pillar 5: Plan -> Create -> Critique -> Revise, as a LangGraph supervisor graph.

    START -> director --(route)--> researcher | copywriter | designer | strategist_qa | assemble
                ^                        |            |           |             |
                +------------------------+------------+-----------+-------------+ (every worker reports back)
    director --(done / nothing left)--> END

* director (Campaign Planner / Creative Director): makes the blueprint and the plan on its first
  call, then picks the next node with decide(state), a pure function (unit-testable without
  LangGraph). After QA it starts a revision round for the platforms that scored below pass_score.
* researcher: orchestrator.stage_research (never fatal; product mentions are filtered). It runs
  first and once. studio/findings.py picks the short lines the writer may read from its notes.
* copywriter (Asset & Copy Generator): BrandGrounder.ground() = cited, checked copy, with those
  findings as untrusted background, never as a source of product facts. Revision
  rounds rewrite ONLY the weak platforms, with the critic's fixes as writer context (the same
  single-platform path revise.py uses). Formats: studio/formats.py. A YouTube script or
  LinkedIn post that the checks left too short is asked for once more (studio/lengthen.py; one
  writer call per platform per run).
* designer: banner tool at PLATFORM_SPECS sizes, brand colours (accent badge, primary fade);
  only weak platforms on revision.
* strategist_qa (Creative & Brand Critic): budget allocator -> schedule.csv once, deliverables,
  then critic.critique() (hard checks + one LLM rubric call for the platforms under review).
* assemble: queues ONLY passing assets (approval still required), flags the rest
  "Needs human review", writes copy_deck.md, critique_report.json and kit.zip.

Order note: research runs before copy, so it can shape the copy (Week 1 still runs it after). The
researcher retrieves the brand facts itself (BrandGrounder.retrieve: no writer call) for the product
category and the product-name filter. If that fails there is no research, because nothing could be
filtered. Every request that held findings is recorded in critique_report.json.

Failure handling: a node never raises into the graph. It records the error and a failed event;
the director retries it, the third attempt runs degraded (copywriter -> strict copy mode,
designer -> placeholder background), and after that the run ends with a partial kit.
"""
from __future__ import annotations

import json
import os
import zipfile
from collections import Counter
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from pydantic import ValidationError

from campaignforge.llm.base import LLMPermanentError, LLMTransientError, LLMValidationError
from campaignforge.memory.long_term import BrandMemory, MemoryError_
from campaignforge.memory.rules import BrandRule
from campaignforge.orchestrator import (GAP_WARNING, RESEARCH_TOPICS, CampaignError, build_registry, stage_banners,
                                        stage_blueprint, stage_deck, stage_queue, stage_research,
                                        stage_schedule)
from campaignforge.rag.errors import RagError
from campaignforge.rag.facts import Fact
from campaignforge.rag.pipeline import BrandGrounder, Grounding
from campaignforge.rag.store import HybridIndex
from campaignforge.rag.topics import feature_terms
from campaignforge.revise import _sub_blueprint
from campaignforge.schemas.blueprint import PLATFORM_SPECS, CampaignBlueprint, Platform
from campaignforge.studio.critic import CRITIC_SYSTEM, contains, critique, enforce_terms, normalise
from campaignforge.studio.findings import Screen, findings_block, findings_in, parse_findings, screen_findings
from campaignforge.studio.formats import (COPY_GUIDANCE, FORMAT_GUIDANCE, SCRIPT_SECONDS, build_deliverable,
                                          render_deliverable)
from campaignforge.studio.lengthen import TARGETS, extend_copy, needs_longer_copy
from campaignforge.studio.schedule import days_of_posts, render_schedule_section, write_queue_status
from campaignforge.studio.state import (CampaignState, ExcludedLine, FindingsGiven, GroundingSnapshot, NodeEvent,
                                        NodeName, PlanStep, ResearchFinding, RunConfig)
from campaignforge.tools.banner import (DEFAULT_BRAND_COLOR, ImageProvider,
                                       PlaceholderImageProvider, logo_or_warning)
from campaignforge.tools.publisher import PublishQueue, default_queue, utc_now
from campaignforge.tools.search import SearchLog, SearchRecord, Searcher, ddgs_search, tavily_requests_line
from campaignforge.studio.preflight import (assumption_line, check_rag_index, check_request, days_notice,
                                            language_notice, request_language,
                                            missing_requested_features)

MAX_ATTEMPTS = 3          # first try, one retry, one degraded try
RECURSION_LIMIT = 200     # LangGraph super-steps; a 3-round run with retries needs far fewer
KIT_FILES = ("copy_deck.md", "schedule.csv")
NEEDS_REVIEW = "Needs human review"
NEUTRAL_VISUAL_PROMPT = "Abstract dark navy gradient with soft blue light streaks and gentle depth."
NEUTRAL_PERSONA = "Business decision makers"  # the Week 1 fallback (rag.pipeline._clean_metadata)


def family_words_in_use(blueprint: CampaignBlueprint, features: list[str], corpus: str) -> list[str]:
    """Family words (rag/topics.feature_terms) of unsupported requested features that no brand
    document uses but the campaign's free text does: pain points, persona, copy, image prompts."""
    words = [w for k in features for w in feature_terms(k)[1:] if not contains(corpus, w)]
    audience = blueprint.target_audience
    texts = [*audience.pain_points, audience.persona] + [
        t for b in blueprint.creative_briefs for t in (b.headline, b.primary_text, b.cta, b.visual_prompt)]
    return [w for w in dict.fromkeys(words) if any(contains(t, w) for t in texts if t)]


def strip_unsupported(blueprint: CampaignBlueprint, terms: list[str],
                      critiques: dict[Platform, Any], only: Collection[Platform] | None = None,
                      ) -> tuple[CampaignBlueprint, list[str]]:
    """Remove unsupported capabilities from the model's free text before the next rewrite:
    pain points and persona (the writer reads them) and image prompts (the designer draws them).
    `only`: leave the other platforms' image prompts alone (a revision of these platforms)."""
    if not terms:
        return blueprint, []
    notes: list[str] = []
    hit = lambda text: next((t for t in terms if contains(text, t)), None)  # noqa: E731
    audience = blueprint.target_audience
    kept = []
    for pain in audience.pain_points:
        term = hit(pain)
        if term:
            notes.append(f"pain point {pain!r} removed: no cited fact supports {term!r}")
        else:
            kept.append(pain)
    persona = audience.persona
    if hit(persona):
        notes.append(f"persona {persona!r} replaced: no cited fact supports {hit(persona)!r}")
        persona = NEUTRAL_PERSONA
    briefs = []
    for brief in blueprint.creative_briefs:
        term = hit(brief.visual_prompt) if only is None or brief.platform in only else None
        if term:
            c = critiques.get(brief.platform)
            better = getattr(c, "visual_prompt", None)
            new = better if better and not hit(better) else NEUTRAL_VISUAL_PROMPT
            notes.append(f"{brief.platform.value} image prompt replaced: it depicted {term!r}")
            brief = brief.model_copy(update={"visual_prompt": new})
        briefs.append(brief)
    if not notes:
        return blueprint, []
    audience = audience.model_copy(update={"pain_points": kept or ["Not specified"], "persona": persona})
    return blueprint.model_copy(update={"target_audience": audience, "creative_briefs": briefs}), notes


# ---------- retry policy -----------------------------------------------------------------
# Retry only what can succeed on a second try: rate limits, 503s, timeouts and network errors
# (LLMTransientError and its kin), local I/O, an unreadable brand index, an image service
# hiccup. Everything else fails the same way every time and is never retried: the provider
# refusing the key or request (LLMPermanentError: 400/401/403/404), deterministic
# CampaignError (e.g. the budget step), validation and programming errors, and a plain
# LLMError (empty or refused answer). outputs\q7: three copywriter tries on one ValidationError.
TRANSIENT: tuple[type[BaseException], ...] = (LLMTransientError, TimeoutError, ConnectionError)
# Deterministic failures: the same input fails the same way, so a retry only spends calls.
NOT_RETRYABLE: tuple[type[BaseException], ...] = (
    CampaignError, ValidationError, LLMValidationError, ValueError, TypeError, AttributeError, LookupError,
    AssertionError, NotImplementedError, NameError)


def retryable(exc: BaseException) -> bool:
    """Walk the cause chain from the outside in: a permanent provider error (400/401/403/404,
    invalid key) anywhere means never retry; a transient one (429/503, timeout, network) means
    retry. Otherwise retry unless the error is deterministic (NOT_RETRYABLE): a plain LLMError
    (empty, blocked or garbled reply), I/O, an unreadable index or the image service is retried."""
    seen: BaseException | None = exc
    while seen is not None:
        if isinstance(seen, LLMPermanentError):
            return False
        if isinstance(seen, TRANSIENT):
            return True
        seen = seen.__cause__
    return not isinstance(exc, NOT_RETRYABLE)


def permanent_cause(exc: BaseException) -> LLMPermanentError | None:
    seen: BaseException | None = exc
    while seen is not None:
        if isinstance(seen, LLMPermanentError):
            return seen
        seen = seen.__cause__
    return None


def attempts_after_failure(node: NodeName, attempt: int, exc: BaseException) -> int:
    """The attempt count to record. An error retryable() refuses is not retried: the designer goes
    straight to its degraded try (placeholder background, no LLM call); other nodes give up."""
    if retryable(exc):
        return attempt + 1
    return max(attempt + 1, MAX_ATTEMPTS - 1 if node == NodeName.DESIGNER else MAX_ATTEMPTS)


def _failure_message(node: NodeName, attempt: int, exc: BaseException) -> str:
    if retryable(exc):
        note = ""
    elif permanent_cause(exc) is not None:
        note = ", not retried: the provider rejected the request"
    else:
        note = ", not retried: a deterministic error"
    return f"{node.value} failed (attempt {attempt + 1}{note}): {type(exc).__name__}: {exc}"


# ---------- routing (pure) ---------------------------------------------------------------
def _failed(state: CampaignState, node: NodeName) -> int:
    return state.attempts.get(f"{node.value}:{state.revision_round}", 0)


def decide(state: CampaignState) -> tuple[NodeName | None, dict[str, Any]]:
    """The next node (None = END) and the state changes the director makes with that choice."""
    if state.done:
        return None, {}
    if state.blueprint is None:
        return (NodeName.DIRECTOR if _failed(state, NodeName.DIRECTOR) < MAX_ATTEMPTS else None), {}
    r, updates = state.revision_round, {}
    if not state.research_done:                       # before the copy, which reads its findings
        if _failed(state, NodeName.RESEARCHER) < MAX_ATTEMPTS:
            return NodeName.RESEARCHER, updates
        updates["research_done"] = True               # degrade: no research
    if state.copy_round < r:
        if _failed(state, NodeName.COPYWRITER) >= MAX_ATTEMPTS:
            return NodeName.ASSEMBLE, updates          # partial kit; nothing unverified is queued
        return NodeName.COPYWRITER, updates
    if state.design_round < r:
        if _failed(state, NodeName.DESIGNER) < MAX_ATTEMPTS:
            return NodeName.DESIGNER, updates
        updates["design_round"] = r                   # degrade: keep the banners we have
    if state.qa_round < r:
        if _failed(state, NodeName.STRATEGIST_QA) >= MAX_ATTEMPTS:
            return NodeName.ASSEMBLE, updates
        return NodeName.STRATEGIST_QA, updates
    if state.revise_targets and r < state.config.max_revision_rounds:
        return NodeName.COPYWRITER, {**updates, "revision_round": r + 1}
    return NodeName.ASSEMBLE, updates


def route(state: CampaignState) -> NodeName | None:
    return decide(state)[0]


def make_plan(blueprint: CampaignBlueprint, config: RunConfig) -> list[PlanStep]:
    """The Campaign Planner's breakdown of the brief into steps and owners."""
    names = [b.platform for b in blueprint.creative_briefs]
    formats = {Platform.LINKEDIN: "LinkedIn thought-leadership post",
               Platform.INSTAGRAM: "Instagram carousel copy",
               Platform.YOUTUBE: f"YouTube {SCRIPT_SECONDS}s ad script"}
    visuals = {Platform.LINKEDIN: "LinkedIn banner", Platform.INSTAGRAM: "Instagram square visual",
               Platform.YOUTUBE: "YouTube thumbnail"}
    size = lambda p: f"{PLATFORM_SPECS[p][1]}x{PLATFORM_SPECS[p][2]}"  # noqa: E731
    return [
        PlanStep(step="Research", agent=NodeName.RESEARCHER,
                 detail=(f"Web trends for {blueprint.target_audience.persona}, with source URLs."
                         if config.do_research else "Skipped for this run.")),
        PlanStep(step="Copywriting", agent=NodeName.COPYWRITER,
                 detail="; ".join(formats[p] for p in names)
                 + f". Every product sentence cites a brand document ({config.copy_mode} mode)."),
        PlanStep(step="Visual assets", agent=NodeName.DESIGNER,
                 detail="; ".join(f"{visuals[p]} {size(p)}" for p in names) + ", in the brand accent colour."),
        PlanStep(step="Media-buying schedule", agent=NodeName.STRATEGIST_QA,
                 detail=f"${blueprint.total_budget_usd:,.2f} over {blueprint.duration_days} days "
                        f"across {', '.join(p.value for p in names)}; daily schedule.csv."),
        PlanStep(step="Critique and revise", agent=NodeName.STRATEGIST_QA,
                 detail=f"Score each asset out of 10 against brand memory and the brand documents; "
                        f"below {config.pass_score:g} -> rewrite that asset (at most "
                        f"{config.max_revision_rounds} rounds)."),
        PlanStep(step="Assemble", agent=NodeName.ASSEMBLE,
                 detail="Copy deck, kit.zip; queue passing posts for approval; flag the rest."),
    ]


NO_PRODUCT_FACT = ("The company's documents have no sentence such as '<Product> is a ...', so the audience was "
                   "guessed from the request alone; check it.")


# ---------- dependencies -----------------------------------------------------------------
@dataclass
class StudioDeps:
    client: Any                                   # ToolLLMClient: blueprint, writer, research
    grounder: BrandGrounder | None
    critic_llm: Any = None                        # defaults to client
    image_provider: ImageProvider | None = None
    memory: BrandMemory | None = None
    queue: PublishQueue | None = None
    searcher: Searcher = ddgs_search
    search_log: SearchLog | None = None           # the log `searcher` writes to, if it has one
    logo_path: Path | None = None
    brand_color: str = DEFAULT_BRAND_COLOR
    # Company workspaces only (--company): the banner colour when the company's documents and memory
    # name none (DEFAULT_BRAND_COLOR is the sample brand's accent), the critic's prompt, and the next one.
    fallback_color: str | None = None
    critic_system: str = CRITIC_SYSTEM
    describe_product: bool = False                # give the blueprint step the verified product description
    max_posts_per_platform: int = 3
    post_hour: int = 10
    start_date: date | None = None
    now: Callable[[], datetime] = utc_now
    tz: tzinfo | None = None


def writer_answered(grounding: Grounding) -> bool:
    """False when ground() used template copy because the writer request failed."""
    return not any(w.startswith("Copy writer unavailable") for w in grounding.warnings)


@contextmanager
def studio_writer(grounder: BrandGrounder, copy_mode: str, unsupported: dict[str, list[str]],
                  kept_ctas: tuple[str, ...] = ()) -> Iterator[None]:
    """The studio's writer settings on a shared grounder, put back afterwards."""
    saved = (grounder._copy_mode, grounder.screen_pain_points, grounder.ensure_product_line,
             grounder.unsupported_features, grounder.kept_ctas)
    grounder.kept_ctas = kept_ctas
    grounder.unsupported_features = unsupported  # CopyChecker blocks them in every line
    grounder._copy_mode = copy_mode  # degraded attempt: strict copy (same switch as --copy-mode)
    # Pain points are the audience's problem, not product claims: the critic checks them
    # for implied capabilities (unsupported_audience) instead of the claim-word screen.
    grounder.screen_pain_points = False
    grounder.ensure_product_line = True  # every post carries a cited product line
    try:
        yield
    finally:
        (grounder._copy_mode, grounder.screen_pain_points, grounder.ensure_product_line,
         grounder.unsupported_features, grounder.kept_ctas) = saved


@dataclass
class Studio:
    """The node functions. Live objects (Grounding, CopyCheckers) stay here; the state holds
    only serialisable data."""
    deps: StudioDeps
    output_dir: Path
    _checkers: dict[Platform, Any] = field(default_factory=dict)
    _extended: set[Platform] = field(default_factory=set)   # their one extra writer call was made
    keep_short: frozenset[Platform] = frozenset()   # the person asked for shorter copy: never extended
    round: int = 0                                  # of the copy being written, for `_given`
    _given: list[FindingsGiven] = field(default_factory=list)   # not yet in the state: take_given()

    def __post_init__(self) -> None:
        d = self.deps
        self.queue = d.queue or default_queue(self.output_dir)
        self._logged_before = len(d.search_log or ())    # requests of an earlier run on the same deps
        self.tz = d.tz or d.now().astimezone().tzinfo
        # A missing or unreadable logo is a warning in the designer step, not a crash here.
        self.logo_path, self.logo_warning = logo_or_warning(d.logo_path)
        self.registry = build_registry(self.output_dir, d.image_provider, self.logo_path, self.queue)
        self.fallback_registry = build_registry(self.output_dir, PlaceholderImageProvider(),
                                                self.logo_path, self.queue)
        self.critic_llm = d.critic_llm or d.client

    # ----- bookkeeping -----
    def _usage(self) -> tuple[int, float]:
        tokens, cost, seen = 0, 0.0, set()
        for client in (self.deps.client, self.critic_llm):
            tracker = getattr(client, "tracker", None)
            if tracker is None or id(tracker) in seen:
                continue
            seen.add(id(tracker))
            s = tracker.summary()
            tokens, cost = tokens + s.total_tokens, cost + s.cost_usd
        return tokens, cost

    def _event(self, node: NodeName, status: str, message: str, before: tuple[int, float]) -> NodeEvent:
        tokens, cost = self._usage()
        return NodeEvent(node=node, status=status, message=message[:500], at=self.deps.now(),
                         tokens=max(0, tokens - before[0]), cost_usd=max(0.0, cost - before[1]))

    def _wrap(self, node: NodeName, work: Callable[[CampaignState, int], dict[str, Any]]):
        def run(state: CampaignState) -> dict[str, Any]:
            key = f"{node.value}:{state.revision_round}"
            attempt = state.attempts.get(key, 0)
            before = self._usage()
            try:
                updates = work(state, attempt)
            except Exception as exc:  # noqa: BLE001 - a node must never crash the graph
                attempts = {**state.attempts, key: attempts_after_failure(node, attempt, exc)}
                message = _failure_message(node, attempt, exc)
                return {"attempts": attempts, "errors": [message],
                        **(self._searches() if node is NodeName.RESEARCHER else {}),
                        "events": [self._event(node, "failed", message, before)]}
            status = updates.pop("_status", "done")
            message = updates.pop("_message", "")
            updates["events"] = [self._event(node, status, message, before)]
            return updates
        return run

    def _corpus(self, warnings: list[str]) -> str | None:
        """The text of every indexed brand document (for the requested-feature check)."""
        if not hasattr(self, "_corpus_text"):
            self._corpus_text: str | None = None
            grounder = self.deps.grounder
            if grounder is not None:
                try:
                    self._corpus_text = " ".join(c.text for c in HybridIndex.load(grounder.index_path).chunks)
                except (RagError, OSError) as exc:
                    warnings.append(f"requested features were not checked: brand documents unreadable ({exc})")
        return self._corpus_text

    def _rules(self) -> tuple[list[BrandRule], list[str]]:
        if self.deps.memory is None:
            return [], []
        try:
            return list(self.deps.memory.active()), []
        except MemoryError_ as exc:
            return [], [f"Brand memory unavailable to the critic ({exc})."]

    # ----- research findings for the writer (studio/findings.py) -----
    def findings_for(self, state: CampaignState) -> tuple[list[ResearchFinding], list[ExcludedLine]]:
        """(findings the writer may read now, everything left out so far). The researcher's findings
        are screened again: brand memory may have changed since, and the critic may have found more
        capabilities that no brand document supports."""
        if not state.research_findings:
            return [], list(state.research_excluded)
        rules, _ = self._rules()
        topics = dict(state.grounding.banned_topics) if state.grounding is not None else {}
        for rule in rules:
            if rule.key == "banned_topic":
                topics.setdefault(str(rule.value), [])
        kept, dropped = screen_findings(state.research_findings, Screen(
            banned_words={str(r.value) for r in rules if r.key == "banned_word"}, banned_topics=topics,
            unsupported=self._unsupported_words(state)))
        return kept, [*state.research_excluded, *(d for d in dropped if d not in state.research_excluded)]

    def _unsupported_words(self, state: CampaignState) -> list[str]:
        words = [w for terms in self.unsupported_features(state).values() for w in terms]
        return list(dict.fromkeys([*words, *state.missing_features]))

    def record_given(self, call: str, platforms: Collection[Platform], context: list[str], *, used: bool) -> None:
        """Note the findings that a writer request really held, read back from its context."""
        lines = findings_in(context)
        if lines:
            self._given.append(FindingsGiven(round=self.round, call=call, platforms=list(platforms),
                                             findings=lines, answer_used=used))

    def take_given(self) -> list[FindingsGiven]:
        given, self._given = self._given, []
        return given

    def _product_fact(self) -> Fact | None:
        """What the product is, from the company's own documents (company workspaces only)."""
        if not self.deps.describe_product or self.deps.grounder is None:
            return None
        return self.deps.grounder.product_fact()

    # ----- nodes -----
    def director(self, state: CampaignState) -> dict[str, Any]:
        cfg, updates, events = state.config, {}, []
        before = self._usage()
        if state.blueprint is None and _failed(state, NodeName.DIRECTOR) < MAX_ATTEMPTS:
            try:
                found: list[str] = []   # a defaulted, corrected or overridden budget or duration (fix 11)
                product = self._product_fact()
                blueprint = stage_blueprint(self.deps.client, cfg.request, budget_usd=cfg.budget_usd,
                                            duration_days=cfg.duration_days, warnings=found,
                                            **({"product": product.text} if product else {}))
                if self.deps.describe_product and product is None:
                    found.append(NO_PRODUCT_FACT)
                updates.update(blueprint=blueprint, plan_steps=make_plan(blueprint, cfg), warnings=found)
                events.append(self._event(NodeName.DIRECTOR, "done",
                                          f"planned {_plural(len(updates['plan_steps']), 'step')} for "
                                          + _plural(len(blueprint.creative_briefs), "platform")
                                          + (f"; audience for the product in {product.citation}" if product else ""),
                                          before))
            except Exception as exc:  # noqa: BLE001
                key = f"{NodeName.DIRECTOR.value}:{state.revision_round}"
                tries = state.attempts.get(key, 0)
                message = _failure_message(NodeName.DIRECTOR, tries, exc)
                updates.update(attempts={**state.attempts, key: attempts_after_failure(NodeName.DIRECTOR, tries, exc)},
                               errors=[message])
                events.append(self._event(NodeName.DIRECTOR, "failed", message, before))
        view = state.model_copy(update={k: v for k, v in updates.items() if k not in ("errors", "events", "warnings")})
        node, extra = decide(view)
        updates.update(extra)
        if "revision_round" in extra:
            events.append(self._event(
                NodeName.DIRECTOR, "done", f"revision round {extra['revision_round']}: rewriting "
                + ", ".join(p.value for p in view.revise_targets), self._usage()))
        updates["next_node"] = node
        if events:
            updates["events"] = events
        return updates

    @staticmethod
    def writer_context(state: CampaignState, targets: list[Platform], *, rewrite: bool,
                       findings: Collection[ResearchFinding] = ()) -> list[str]:
        """What the writer is told besides the brief. `rewrite`: only `targets` are rewritten, so
        the headlines and calls to action the other platforms keep are listed too. `findings`: the
        screened web findings (findings_for); without any, nothing is said about research."""
        blueprint = state.blueprint
        assert blueprint is not None
        context = [COPY_GUIDANCE, *(FORMAT_GUIDANCE[p] for p in targets), *findings_block(list(findings), targets)]
        language = request_language(state.config.request)
        if language:   # the claim checks read English only (preflight.language_notice)
            context.append(f"The request is in {language}. Write every line in English; "
                           f"cited facts stay verbatim.")
        if state.unsupported_terms:
            context.append("No cited fact supports these, so never mention, imply or allude to them in "
                           "any line, headline, hook or hashtag: " + ", ".join(state.unsupported_terms))
        for p in targets:
            c = state.critiques.get(p)
            if c is not None and c.fixes and not c.passed:
                context.append(f"Reviewer fixes for {p.value} (score {c.score:g}/10): " + " | ".join(c.fixes))
        if rewrite:   # Phase B fix 4: a rewrite must not reuse a headline another platform keeps
            kept = [f"{b.platform.value}: {b.headline!r}" for b in blueprint.creative_briefs
                    if b.platform not in targets and b.headline.strip()]
            if kept:
                context.append("Headlines already used on the other platforms (write a different headline "
                               "for each platform you rewrite): " + "; ".join(kept))
        # Phase C fix 10: the same for calls to action; a fallback CTA avoids them too.
        kept_ctas = [(b.platform.value, b.cta) for b in blueprint.creative_briefs
                     if b.platform not in targets and b.cta.strip()]
        if rewrite and kept_ctas:
            context.append("Calls to action already used on the other platforms (write a different call to "
                           "action for each platform you rewrite): "
                           + "; ".join(f"{p}: {cta!r}" for p, cta in kept_ctas))
        return context

    def longer_copy(self, blueprint: CampaignBlueprint, grounding: Grounding, kept: list[Any], request: str,
                    context: list[str] | Callable[[Platform], list[str]]) -> tuple[CampaignBlueprint, Grounding]:
        """Right after the claim checks: a LinkedIn post, YouTube script or Instagram carousel under its
        minimum is asked for once more (studio/lengthen.py), at most once per platform per run. `kept`: the briefs that were
        not written now. `context`: the writer context, or a function that gives it per platform."""
        for platform in TARGETS:
            if platform in self._extended | self.keep_short or not needs_longer_copy(platform, blueprint, grounding):
                continue
            self._extended.add(platform)
            others = [b for b in [*kept, *blueprint.creative_briefs] if b.platform != platform]
            told = context(platform) if callable(context) else context
            before = blueprint
            blueprint, grounding = extend_copy(
                platform, self.deps.grounder, self.deps.client, blueprint, grounding, others, request, told)
            self.record_given("longer", [platform], told, used=blueprint is not before)   # same object: not kept
        return blueprint, grounding

    def copywriter(self, state: CampaignState, attempt: int) -> dict[str, Any]:
        cfg, r, blueprint = state.config, state.revision_round, state.blueprint
        assert blueprint is not None
        targets = ([b.platform for b in blueprint.creative_briefs] if r == 0
                   else [p for p in state.revise_targets])
        grounder = self.deps.grounder
        if grounder is None:
            note = ("No brand grounding: the copy is the unverified blueprint draft." if r == 0 else
                    "No brand grounding: weak copy cannot be rewritten safely; kept as it was.")
            return {"copy_round": r, "warnings": [note], "_status": "skipped", "_message": note}
        self.round, self._given = r, []       # a failed try's requests are not recorded
        findings, left_out = self.findings_for(state)
        context = self.writer_context(state, targets, rewrite=r > 0, findings=findings)
        kept_ctas = tuple(b.cta for b in blueprint.creative_briefs
                          if b.platform not in targets and b.cta.strip())
        mode = "strict" if attempt >= MAX_ATTEMPTS - 1 else cfg.copy_mode
        with studio_writer(grounder, mode, self.unsupported_features(state), kept_ctas):
            source = blueprint if r == 0 else _sub_blueprint(blueprint, [p.value for p in targets])
            revised, grounding = grounder.ground(self.deps.client, source, cfg.request, context)
            self.record_given("rewrite" if r else "draft", targets, context, used=writer_answered(grounding))
            revised, grounding = self.longer_copy(
                revised, grounding, [b for b in blueprint.creative_briefs if b.platform not in targets], cfg.request,
                lambda p: self.writer_context(state, [p], rewrite=False, findings=findings))
        snapshot = GroundingSnapshot.from_grounding(grounding)
        if r == 0:
            new_blueprint, merged = revised, snapshot
        else:
            fresh = {b.platform: b for b in revised.creative_briefs}
            for p in targets:  # the critic's better background prompt, when it gave one
                c = state.critiques.get(p)
                if p in fresh and c is not None and c.visual_prompt:
                    fresh[p] = fresh[p].model_copy(update={"visual_prompt": c.visual_prompt})
            new_blueprint = blueprint.model_copy(update={"creative_briefs": [
                fresh.get(b.platform, b) for b in blueprint.creative_briefs]})
            merged = (state.grounding.merged(snapshot, [p.value for p in targets])
                      if state.grounding is not None else snapshot)
        for p in targets:
            if mode == "cited":
                self._checkers[p] = BrandGrounder._checker(grounding)
            else:
                self._checkers.pop(p, None)
        prefix = f"round {r}: " if r else ""
        return {"blueprint": new_blueprint, "grounding": merged, "copy_round": r,
                "research_findings": findings, "research_excluded": left_out, "findings_given": self.take_given(),
                "warnings": [prefix + w for w in grounding.warnings]
                + ([f"{prefix}copy written in strict mode after {attempt} failed attempt(s)"]
                   if mode != cfg.copy_mode else []),
                "_message": f"{mode} copy for {', '.join(p.value for p in targets)}"}

    def _searches(self) -> dict[str, Any]:
        """The requests sent so far, for the state; nothing when the searcher keeps no log."""
        log = self.deps.search_log
        return {} if log is None else {"searches": log[self._logged_before:]}

    def researcher(self, state: CampaignState, attempt: int) -> dict[str, Any]:
        cfg = state.config
        if not cfg.do_research:
            return {"research_done": True, "_status": "skipped", "_message": "research off"}
        gaps: dict[str, str] = {}
        companies: list[str] = []
        blueprint, grounding = state.blueprint, None
        assert blueprint is not None
        unsupported = self.unsupported_features(state)
        if self.deps.grounder is not None:
            try:
                blueprint, grounding = self._retrieved(blueprint, cfg, unsupported)
            except Exception as exc:  # noqa: BLE001 - whatever the cause, unfiltered web text goes nowhere
                notes = (f"Research unavailable ({type(exc).__name__}: the brand facts that filter web text could "
                         "not be read); continuing without it.")
                return {"research_notes": notes, "research_done": True, "warnings": [notes],
                        "research_gaps": dict.fromkeys(RESEARCH_TOPICS, notes.rstrip(".")), **self._searches(),
                        "_status": "skipped", "_message": notes}
        # Only what filter_notes records from here on: ground() lists retrieve()'s own exclusions again.
        known = len(grounding.excluded) if grounding is not None else 0
        notes, warnings = stage_research(self.deps.client, blueprint, cfg.request,
                                         self.deps.searcher, True, grounding, gaps=gaps, companies=companies)
        # Phase B fix 3: every empty section gets a visible reason; a warning is added unless one
        # already names the topic (no results) or the competitors that were left out.
        for topic, reason in gaps.items():
            said = any(topic in w or (topic == RESEARCH_TOPICS[0] and "competitor finding" in w)
                       or w.startswith(("Research unavailable", "Research stopped")) for w in warnings)
            if not said:
                warnings.append(GAP_WARNING.format(topic=topic, reason=reason))
        findings: list[ResearchFinding] = []
        left_out: list[ExcludedLine] = []
        # Without product names (no grounder, or an index without any) nothing was filtered, so the
        # writer gets nothing.
        if grounding is not None and grounding.blocked:
            left_out = [ExcludedLine(where=e.where, text=e.text, reason=e.reason) for e in grounding.excluded[known:]]
            findings, dropped = screen_findings(parse_findings(notes), Screen(
                companies=companies, product_names=grounding.blocked, banned_words=grounding.rules.banned_words,
                banned_topics=grounding.banned_topics, unsupported=self._unsupported_words(state)))
            left_out += dropped
        elif grounding is not None and parse_findings(notes):
            warnings.append("Research findings were not given to the writer: the brand documents name no product "
                            "to filter web text by.")
        return {"research_notes": notes, "research_done": True, "warnings": warnings,
                "research_gaps": gaps, "research_findings": findings, "research_excluded": left_out,
                **self._searches(),
                "_message": f"{len(notes.splitlines())} lines of notes; {_plural(len(findings), 'finding')} for the writer"}

    def _retrieved(self, blueprint: CampaignBlueprint, cfg: RunConfig, unsupported: dict[str, list[str]],
                   ) -> tuple[CampaignBlueprint, Grounding]:
        """The brand facts and rules, without a writer call, and the blueprint with the audience
        fields checked as ground() checks them: they go into the research prompt and web queries."""
        grounder = self.deps.grounder
        assert grounder is not None
        with studio_writer(grounder, cfg.copy_mode, unsupported):
            grounding = grounder.retrieve(blueprint, cfg.request)
            unread = next((w for w in grounding.warnings if w.startswith("Brand documents unavailable")), None)
            if unread is not None:      # retrieve() reports an unreadable index, it does not raise
                raise RagError(unread)
            data = blueprint.model_dump(mode="json")
            grounder._clean_metadata(data, grounding, grounder._checker(grounding) if cfg.copy_mode == "cited" else None)
        return CampaignBlueprint.model_validate(data), grounding

    def designer(self, state: CampaignState, attempt: int) -> dict[str, Any]:
        r, blueprint = state.revision_round, state.blueprint
        assert blueprint is not None
        targets = ([b.platform for b in blueprint.creative_briefs] if r == 0
                   else [p for p in state.revise_targets])
        color, no_color = self.deps.brand_color, None
        if color == DEFAULT_BRAND_COLOR and state.grounding is not None and state.grounding.accent_color:
            color = state.grounding.accent_color
        elif color == DEFAULT_BRAND_COLOR and self.deps.fallback_color:
            color = self.deps.fallback_color
            no_color = f"No brand colour in this company's documents or memory; banners use the neutral {color}."
        degraded = attempt >= MAX_ATTEMPTS - 1
        registry = self.fallback_registry if degraded else self.registry
        subset = blueprint.model_copy(update={"creative_briefs": [
            b for b in blueprint.creative_briefs if b.platform in targets]})
        made, warnings = stage_banners(registry, subset, color, primary_color=(
            state.grounding.primary_color if state.grounding is not None else None))
        # Both registries' banner tools were built with self.logo_path, so it is on every banner
        # made here exactly when it is set (the tool's own result says the same: logo_applied).
        logos = {name: self.logo_path is not None for name in made}
        missing = [p.value for p in targets if p.value not in made]
        if missing and not degraded:
            raise CampaignError(f"banner failed for {', '.join(missing)}: {'; '.join(warnings)}")
        banners = {**state.banners, **{Platform(k): Path(v) for k, v in made.items()}}
        if degraded:
            warnings = warnings + ["banners made with the placeholder background after failed attempts"]
        if self.logo_warning and self.logo_warning not in state.warnings:
            warnings = warnings + [self.logo_warning]
        if no_color and no_color not in state.warnings:
            warnings = warnings + [no_color]
        return {"banners": banners, "design_round": r, "warnings": warnings,
                "banner_logos": {**state.banner_logos, **{Platform(k): v for k, v in logos.items()}},
                "_message": f"{len(made)} visual(s) in {color}"}

    def unsupported_features(self, state: CampaignState) -> dict[str, list[str]]:
        """Before any copy is written (no LLM): features the request asks for that no brand
        document mentions, plus the terms an earlier critique found, each with its family words
        (rag/topics.feature_terms) minus any word a brand document uses."""
        corpus = self._corpus([])
        if corpus is None:
            return {}
        detected = [k for _, k in missing_requested_features(state.config.request, corpus)]
        out: dict[str, list[str]] = {}
        for term in dict.fromkeys(detected + list(state.unsupported_terms)):
            words = [w for w in feature_terms(term) if w == term or not contains(corpus, w)]
            out[term] = words
        return out

    def strategist_qa(self, state: CampaignState, attempt: int) -> dict[str, Any]:
        r, blueprint = state.revision_round, state.blueprint
        assert blueprint is not None
        updates: dict[str, Any] = {}
        split_notes: list[str] = []
        if state.budget is None or state.schedule_csv is None:
            budget, schedule_csv, posting_days = stage_schedule(self.registry, blueprint, state.config.request)
            updates.update(budget=budget, schedule_csv=schedule_csv, posting_days=posting_days)
            split_notes = [n for n in budget.get("split_notes", []) if n not in state.warnings]
        updates.update(self.review(state.model_copy(update=updates),
                                   None if r == 0 else list(state.revise_targets), f"round {r}: "))
        updates.update(qa_round=r, warnings=split_notes + updates["warnings"])
        return updates

    def review(self, state: CampaignState, targets: list[Platform] | None, prefix: str,
               strip_only: Collection[Platform] | None = None) -> dict[str, Any]:
        """Rebuild the deliverables and critique `targets` (None = all). Used by the graph's QA
        step and by studio/revise.py, which passes `strip_only` (see strip_unsupported)."""
        blueprint = state.blueprint
        assert blueprint is not None
        updates: dict[str, Any] = {}
        descriptions = state.grounding.descriptions_by_platform if state.grounding else {}
        updates["deliverables"] = {
            b.platform: build_deliverable(b, description=descriptions.get(b.platform.value, ""),
                                          visual=state.banners.get(b.platform))
            for b in blueprint.creative_briefs}
        rules, warnings = self._rules()
        corpus = self._corpus(warnings)
        # Source 1 (no LLM): features named in the request that no brand document mentions.
        detected = missing_requested_features(state.config.request, corpus) if corpus is not None else []
        # v3: the feature's family words that the campaign's free text actually uses ("audio" in a
        # pain point or image prompt for a voice-cloning request), so they are stripped even when
        # CopyChecker already blocked the copy line that would have shown them to the critic.
        used = family_words_in_use(blueprint, [k for _, k in detected], corpus) if corpus is not None else []
        known = list(dict.fromkeys(state.unsupported_terms + [k for _, k in detected] + used))
        view = state.model_copy(update={**updates, "unsupported_terms": known})
        found = critique(view, self.critic_llm, brand_rules=rules, checker=self._checkers or None,
                         platforms=targets, corpus=corpus, system=self.deps.critic_system)
        if corpus is not None and any(c.error for c in found.values()):
            warnings.append(NO_CRITIC_FEATURE_CHECK)
        # Source 2: the critic's feature list (verified in critic.missing_features); merged.
        missing = merge_features(state.missing_features,
                                 [f for f, _ in detected] + [f for c in found.values() for f in c.missing_features])
        if missing != state.missing_features:
            updates["missing_features"] = missing
            warnings += [f"{FEATURE_WARNING}{f}" for f in missing if f not in state.missing_features]
        terms = list(dict.fromkeys(known + [t for c in found.values() for t in c.unsupported_terms]))
        if terms != state.unsupported_terms:
            found = enforce_terms(found, view.model_copy(update={"unsupported_terms": terms}))
            clean, notes = strip_unsupported(blueprint, terms, found, strip_only)
            updates.update(blueprint=clean, unsupported_terms=terms)
            warnings += [prefix + n for n in notes]
        revise = [p for p, c in found.items() if not c.passed and c.error is None]
        warnings += [f"critic could not score {p.value}: {c.error}" for p, c in found.items() if c.error]
        warnings += [prefix + note for c in found.values() for note in c.dropped_fixes]
        updates.update(critiques={**state.critiques, **found}, critique_history=list(found.values()),
                       revise_targets=revise, warnings=warnings)
        updates["_message"] = "; ".join(
            f"{p.value} {c.score:g}/10 {'pass' if c.passed else 'fail'}" for p, c in found.items())
        return updates

    def assemble(self, state: CampaignState, attempt: int) -> dict[str, Any]:
        passed, needs = review_split(state)
        posts, warnings = self.queue_posts(state, passed)
        warnings += [not_queued_warning(p) for p in needs]
        files = self.write_outputs(state, needs, posts, warnings)
        return {"done": True, "needs_review": needs, "queued_post_ids": [p["post_id"] for p in posts],
                **files, "warnings": warnings,
                "_message": f"{len(posts)} post(s) queued; {len(needs)} need review"}

    def queue_posts(self, state: CampaignState, platforms: Collection[Platform],
                    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Queue these platforms' posts for approval. Returns (posts, warnings)."""
        blueprint = state.blueprint
        assert blueprint is not None
        if not platforms or not state.posting_days:
            return [], []
        subset = blueprint.model_copy(update={"creative_briefs": [
            b for b in blueprint.creative_briefs if b.platform in platforms]})
        base_day = self.deps.start_date or (self.deps.now().astimezone(self.tz).date() + timedelta(days=1))
        return stage_queue(self.registry, subset, state.posting_days,
                           {p.value: str(path) for p, path in state.banners.items()}, base_day,
                           max_posts_per_platform=self.deps.max_posts_per_platform,
                           post_hour=self.deps.post_hour, tz=self.tz)

    def write_outputs(self, state: CampaignState, needs: list[Platform], posts: list[dict[str, Any]],
                      warnings: list[str], held: Collection[Platform] = ()) -> dict[str, Any]:
        """copy_deck.md (with the studio sections), the Week 1 files, critique_report.json and
        kit.zip. The one writer for a run (assemble) and for a revision (studio/revise.py).
        `held`: platforms whose posts are in the queue but blocked until they pass."""
        out, blueprint = self.output_dir, state.blueprint
        assert blueprint is not None
        verified = state.copy_round >= 0
        known = {**state.post_days, **{p["post_id"]: p["day"] for p in posts if "day" in p}}
        post_days = days_of_posts(posts, state.posting_days, known)
        schedule = ""
        if state.schedule_csv is not None and Path(state.schedule_csv).is_file():
            counts = write_queue_status(Path(state.schedule_csv), posts, post_days)
            schedule = render_schedule_section(counts, self.deps.max_posts_per_platform) + "\n"
        banners = {p.value: str(path) for p, path in state.banners.items()}
        generated = self.deps.now().astimezone(self.tz).strftime("%Y-%m-%d %H:%M")
        notices = notices_for(state)
        all_warnings = list(dict.fromkeys(state.warnings + warnings))
        if verified and state.budget is not None:
            grounding = state.grounding.to_grounding() if state.grounding is not None else None
            if grounding is not None:         # the web text left out, for grounding_report.json
                for e in state.research_excluded:
                    grounding.exclude(e.where, e.text, e.reason)
            deck = stage_deck(out, blueprint, state.budget, banners, posts, state.research_notes,
                              [w for w in all_warnings if w not in notices], generated, grounding,
                              render_assets(state))
            text = deck.read_text(encoding="utf-8")
        else:
            deck = out / "copy_deck.md"
            text = (f"# Partial campaign kit\n\nGenerated {generated}. The run stopped before the copy "
                    "or schedule was finished, so nothing was queued and no draft copy is shown.\n")
        text = with_notices(text, notices) + "\n" + schedule + render_searches(state.searches) \
            + render_left_out(state.research_excluded) + render_studio_section(state, needs, held)
        _write_atomic(deck, text)
        report = {"rounds": state.revision_round, "pass_score": state.config.pass_score,
                  "needs_review": [p.value for p in needs],
                  "critiques": {p.value: c.model_dump(mode="json") for p, c in state.critiques.items()},
                  "history": [c.model_dump(mode="json") for c in state.critique_history],
                  # Which web findings each writer request held, word for word (studio/findings.py).
                  "research_findings_given": [g.model_dump(mode="json") for g in state.findings_given],
                  "errors": state.errors}
        _write_atomic(out / "critique_report.json", json.dumps(report, indent=2, ensure_ascii=False))
        kit = write_kit(out, state.banners, deck, state.schedule_csv)
        return {"notices": notices, "copy_deck": deck, "kit_zip": kit, "post_days": post_days}


def review_split(state: CampaignState) -> tuple[list[Platform], list[Platform]]:
    """(platforms that passed the critic, platforms that need human review)."""
    assert state.blueprint is not None
    passed = [p for p, c in state.critiques.items() if c.passed] if state.copy_round >= 0 else []
    return passed, [b.platform for b in state.blueprint.creative_briefs if b.platform not in passed]


def not_queued_warning(platform: Platform) -> str:
    return f"{platform.value}: {NEEDS_REVIEW.lower()}, not queued"


# ---------- notices (shown first) --------------------------------------------------------
FEATURE_WARNING = "requested feature not found in brand docs: "
NO_CRITIC_FEATURE_CHECK = "requested-feature check ran without the critic (LLM unavailable)"


def merge_features(existing: list[str], new: list[str]) -> list[str]:
    """Keep order; drop a feature that repeats one already kept ("our new Salesforce
    integration" repeats "Salesforce integration")."""
    out = list(existing)
    for feature in new:
        n = normalise(feature)
        if n and not any(n == normalise(o) or contains(feature, o) or contains(o, feature) for o in out):
            out.append(feature)
    return out


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def notices_for(state: CampaignState) -> list[str]:
    """What the reader must know before the copy: ignored platforms, requested features the
    brand docs do not support, and a budget or duration the model chose."""
    check = check_request(state.config.request)
    notices = check.warnings + [f"{FEATURE_WARNING}{f}" for f in state.missing_features]
    if check.language:
        notices.append(language_notice(check.language))
    flag_days = state.config.duration_days
    if flag_days is not None and check.request_days is not None and check.request_days != flag_days:
        notices.append(days_notice(flag_days, check.request_days))
    bp = state.blueprint
    if bp is not None:
        line = assumption_line(
            bp.total_budget_usd, bp.duration_days,
            budget_assumed=state.config.budget_usd is None and not check.budget_in_request,
            duration_assumed=state.config.duration_days is None and not check.duration_in_request)
        if line:
            notices.insert(0, line)
    return notices


def with_notices(deck: str, notices: list[str]) -> str:
    """Insert a "Read first" block under the deck's title."""
    if not notices:
        return deck
    block = "## Read first\n" + "".join(f"- {n}\n" for n in notices) + "\n"
    title, sep, rest = deck.partition("\n\n")
    return f"{title}{sep}{block}{rest}" if sep else f"{deck}\n\n{block}"


# ---------- files ------------------------------------------------------------------------
def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def write_kit(output_dir: Path, banners: dict[Platform, Path], deck: Path, schedule: Path | None) -> Path:
    """kit.zip = banners/ + copy_deck.md + schedule.csv (what a reviewer downloads)."""
    kit, temp = output_dir / "kit.zip", output_dir / "kit.zip.tmp"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        for path in banners.values():
            if Path(path).is_file():
                z.write(path, f"banners/{Path(path).name}")
        z.write(deck, "copy_deck.md")
        if schedule is not None and Path(schedule).is_file():
            z.write(schedule, "schedule.csv")
    os.replace(temp, kit)
    return kit


def render_searches(searches: list[SearchRecord] | None) -> str:
    """The deck's list of search requests; "" when none were recorded for this run."""
    if searches is None:
        return ""
    def cell(text: str) -> str:
        return " ".join(text.split()).replace("|", "\\|")
    lines = ["## Web searches (research step)", tavily_requests_line(searches),
             "Requests that failed or found nothing are counted too: they may still cost a credit.", ""]
    if searches:
        lines += ["| # | Provider | Query | Results | Fell back to DuckDuckGo |", "| --- | --- | --- | --- | --- |"]
    for i, r in enumerate(searches, 1):
        fell_back = ("yes" if r.fell_back else "no") + (f" ({cell(r.error)})" if r.error else "")
        lines.append(f"| {i} | {r.provider} | {cell(r.query)} | {r.results} | {fell_back} |")
    return "\n".join(lines) + "\n\n"


def render_left_out(excluded: list[ExcludedLine]) -> str:
    """The deck's count of web text left out, by reason; "" when there is none. The deck goes into
    kit.zip, which never quotes rejected text, so it points to the report that does."""
    if not excluded:
        return ""
    counts = Counter((e.where, e.reason.split(":", 1)[0]) for e in excluded)
    lines = ["## Web text left out", "Not used for the copy. The texts are listed under excluded_unverified in "
             "grounding_report.json in the run folder.", ""]
    lines += [f"- {n} from the {where}: {reason}" if where == "research notes" else f"- {_plural(n, where)}: {reason}"
              for (where, reason), n in counts.items()]
    return "\n".join(lines) + "\n\n"


def render_assets(state: CampaignState) -> list[str]:
    """Each platform's finished asset, once, followed by its cited lines and their sources."""
    assert state.blueprint is not None
    g = state.grounding
    lines = ["## Platform deliverables", "Every line passed the copy checks. Citations are for your review; "
             "they are removed from published text."]
    for brief in state.blueprint.creative_briefs:
        name = brief.platform.value
        description = g.descriptions_by_platform.get(name, "") if g is not None else ""
        d = build_deliverable(brief, description=description, visual=state.banners.get(brief.platform))
        lines += ["", *render_deliverable(d, title=brief.headline, description=description)]
        cited = g.cited_lines_by_platform.get(name, []) if g is not None else []
        quoted = g.claims_by_platform.get(name, []) if g is not None else []
        if cited or quoted:
            lines.append("- Check each product line against its source:")
        for line in cited:
            lines += [f"  - {line.text}", *(f'    - Source: "{s}"' for s in line.sources)]
        lines += [f"  - {fact} (quoted word for word)" for fact in quoted]
    return lines


def render_studio_section(state: CampaignState, needs: list[Platform], held: Collection[Platform] = ()) -> str:
    lines = ["## Campaign plan (Campaign Planner)"]
    lines += [f"{i}. **{s.step}** ({s.agent.value}): {s.detail}" for i, s in enumerate(state.plan_steps, 1)]
    lines += ["", "## Creative & brand critique",
              f"Pass mark {state.config.pass_score:g}/10. Hard checks (dims, character limits, uncited "
              "claims, brand rules, budget maths, CTA) cap a score at 5. Revision rounds used: "
              f"{state.revision_round} of {state.config.max_revision_rounds}.", "",
              "| Platform | Score | Result | Hard failures | Rubric |", "| --- | --- | --- | --- | --- |"]
    for p, c in state.critiques.items():
        result = "pass" if c.passed else (f"**{NEEDS_REVIEW}**" if p in needs else "fail")
        rubric = ", ".join(f"{k.value} {v}" for k, v in c.rubric.items()) or (c.error or "-")
        lines.append(f"| {p.value} | {c.score:g} | {result} | {', '.join(h.value for h in c.hard_failures) or '-'} "
                     f"| {rubric} |")
    for p in needs:
        c = state.critiques.get(p)
        lines += ["", f"### {NEEDS_REVIEW}: {p.value}",
                  ("Its queued posts are held and cannot be approved." if p in held else "Not queued.")
                  + " Last reviewer fixes:"]
        lines += [f"- {f}" for f in (c.fixes if c else [])] or ["- (no critique was produced)"]
    if state.unsupported_terms:
        lines += ["", "### Not supported by the brand documents",
                  "The request or a draft implied these capabilities, but no cited fact supports them. "
                  "They were removed from the copy, pain points and image prompts and are blocked in "
                  "rewrites: " + ", ".join(state.unsupported_terms) + "."]
        seen = list(dict.fromkeys(("all platforms" if i.startswith("audience:") else c.platform.value, i)
                                  for c in state.critique_history for i in c.unsupported_implications))
        lines += [f"- {platform}: {i}" for platform, i in seen]
    if state.critique_history:
        lines += ["", "### Score history", "| # | Platform | Score | Passed |", "| --- | --- | --- | --- |"]
        lines += [f"| {i} | {c.platform.value} | {c.score:g} | {'yes' if c.passed else 'no'} |"
                  for i, c in enumerate(state.critique_history, 1)]
    if state.errors:
        lines += ["", "### Errors", *[f"- {e}" for e in state.errors]]
    return "\n".join(lines) + "\n"


# ---------- graph ------------------------------------------------------------------------
def build_graph(studio: Studio):
    graph = StateGraph(CampaignState)
    graph.add_node(NodeName.DIRECTOR.value, studio.director)
    workers = {NodeName.COPYWRITER: studio.copywriter, NodeName.RESEARCHER: studio.researcher,
               NodeName.DESIGNER: studio.designer, NodeName.STRATEGIST_QA: studio.strategist_qa,
               NodeName.ASSEMBLE: studio.assemble}
    for node, work in workers.items():
        graph.add_node(node.value, studio._wrap(node, work))
        graph.add_edge(node.value, NodeName.DIRECTOR.value)
    graph.add_edge(START, NodeName.DIRECTOR.value)
    targets = {n.value: n.value for n in NodeName} | {END: END}
    graph.add_conditional_edges(NodeName.DIRECTOR.value,
                                lambda s: s.next_node.value if s.next_node is not None else END, targets)
    return graph.compile()


def incomplete_stages(state: CampaignState) -> list[str]:
    """The required stages that did not finish; [] means the campaign kit is complete.
    Research is optional and a placeholder banner is a complete banner, so neither is listed."""
    if state.blueprint is None:
        return ["plan (director: no blueprint)"]
    missing = []
    if state.copy_round < 0:
        missing.append("copy (copywriter)")
    if state.budget is None:
        missing.append("budget (strategist_qa)")
    if state.schedule_csv is None or not Path(state.schedule_csv).is_file():
        missing.append("schedule (strategist_qa)")
    if not state.done or state.copy_deck is None or state.kit_zip is None:
        missing.append("assemble")
    return missing


def save_state(state: CampaignState, path: Path) -> None:
    _write_atomic(path, state.model_dump_json(indent=2))


def run_studio(config: RunConfig, deps: StudioDeps,
               on_update: Callable[[CampaignState], None] | None = None) -> CampaignState:
    """Run the whole loop. state.json is rewritten after every step (the API reads it)."""
    request_check = check_request(config.request)  # raises before any LLM call
    if deps.grounder is not None:                   # so does a missing brand index
        check_rag_index(deps.grounder.index_path, getattr(deps.grounder, "_docs_dir", None))
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    app = build_graph(Studio(deps, output_dir))
    state = CampaignState(config=config, warnings=request_check.warnings)
    for values in app.stream(state, config={"recursion_limit": RECURSION_LIMIT}, stream_mode="values"):
        state = CampaignState.model_validate(values)
        save_state(state, output_dir / "state.json")
        if on_update is not None:
            on_update(state)
    return state
