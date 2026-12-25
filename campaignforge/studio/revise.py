"""Revise a finished studio run: change what was asked, critique it, rewrite the whole kit.

python -m campaignforge.studio revise --session s1 "Make the LinkedIn tone more executive"
python -m campaignforge.studio revise --output-dir outputs\\api\\RUN "Make the LinkedIn tone more executive"

campaignforge.revise (Week 1) knows nothing about the critic, state.json or kit.zip, and must
not import this package. So the studio wraps it:

1. revise_campaign() reads the request, rewrites the copy, redraws banners and edits the queued
   posts. Every post it edits is HELD (needs_review), so an interruption can never leave copy
   that no critic has seen approvable.
2. The critic scores only the platforms that changed. Pass: their posts are released for
   approval (a platform that was never queued is queued now). Fail: held, "Needs human review".
   One rewrite, one critique: the person decides what to ask for next.
3. The deck, critique_report.json and kit.zip are written by the code that assembled the run
   (Studio.write_outputs), then state.json. If a file cannot be written (kit.zip open in another
   program), the old files are put back and the posts stay held.
"""
from __future__ import annotations

import operator
import re
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from campaignforge.memory.short_term import (MAX_NOTES_CHARS, CampaignRef, ConversationMemory, SessionError, SessionState,
                                             Turn)
from campaignforge.orchestrator import CampaignError
from campaignforge.rag.pipeline import BrandGrounder
from campaignforge.revise import ReviseResult, _same_file, revise_campaign
from campaignforge.schemas.blueprint import CampaignBlueprint, Platform
from campaignforge.studio.graph import (NEEDS_REVIEW, Studio, StudioDeps, not_queued_warning, review_split,
                                        save_state, studio_writer, writer_answered)
from campaignforge.studio.state import CampaignState, GroundingSnapshot, NodeName
from campaignforge.tools import publisher
from campaignforge.tools.publisher import PublishQueue

PREFIX = "revise: "
# What an instruction says about length; length_request() is the only reader of these patterns.
_SHORT_STATE = r"(?:\b(?:is|are|feels?|looks?|seems?)|['’]s)\s+(?:(?:a\s+(?:bit|little)|rather|quite|very|so|really)\s+)?short\b"
_WANTED_SHORT = re.compile(rf"\b(?:make sure|ensure|so that)\b[^.,;]*?{_SHORT_STATE}", re.I)   # a wish, not a complaint
_NOT_TOO = re.compile(r"(?:\b(?:not|never)|n['’]t)\s+(?:be\s+)?too\s+(?:short|long)\b", re.I)     # a limit, not a direction
_CAPPED = re.compile(r"\b(?:no|not|never)\s+(?:be\s+)?longer\s+than\b", re.I)
_NOT_LONGER = re.compile(r"(?:\b(?:not|never)|n['’]t)\s+(?:make\s+(?:it|them)\s+|be\s+)?(?:any\s+)?"
                         r"(?:longer|lengthen|expand)\b", re.I)
_NO_LONGER = re.compile(r"\b(?:no|any)\s+longer\b", re.I)    # "no longer mention Slack": not about length
_LONGER = re.compile(rf"\btoo\s+short\b|{_SHORT_STATE}|\bnot\s+long\s+enough\b|"
                     r"n['’]t\s+long\s+enough\b|\blonger\b|\blengthen(?:ed|ing)?\b|\bexpand(?:ed|ing)?\b", re.I)
_SHORTER = re.compile(r"\b(?:short(?:er|en(?:ed)?)|concise|condensed?|too\s+long)\b", re.I)
# Less text now, but not clear enough to hold for later revisions ("less formal", "fewer hashtags").
_LESS_TEXT = re.compile(r"\b(?:short|cut|trim|brief(?:er)?|tighten|tighter|reduce|fewer|less)\b", re.I)
_SHORT_DECISION = "{} copy: keep it short"
LengthRequest = Literal["shorter", "longer", "less"]
OUTPUT_FILES = ("copy_deck.md", "campaign_blueprint.json", "grounding_report.json", "critique_report.json",
                "schedule.csv", "kit.zip", "state.json")
# The fields LangGraph appends to instead of replacing (state.py); there is no graph here.
_APPENDED = frozenset(n for n, f in CampaignState.model_fields.items() if operator.add in f.metadata)


@dataclass
class StudioRevision:
    state: CampaignState
    result: ReviseResult
    changed: list[Platform] = field(default_factory=list)   # critiqued again; [] = nothing changed


class _HoldEdits:
    """The queue as revise_campaign sees it: every edited post waits for the critic."""

    def __init__(self, queue: PublishQueue) -> None:
        self._queue = queue

    def list_posts(self) -> list[dict[str, Any]]:
        return self._queue.list_posts()

    def edit(self, post_id: int, **changes: Any) -> dict[str, Any]:
        return self._queue.edit(post_id, **changes, hold=True)


def load_run(output_dir: Path) -> CampaignState:
    """The finished run in this folder, or a CampaignError that says what to do instead."""
    path = output_dir / "state.json"
    if not path.is_file():
        raise CampaignError(f"{output_dir} is not a studio run (no state.json); use python -m campaignforge.revise")
    try:
        state = CampaignState.model_validate_json(path.read_text("utf-8"))
        blueprint = CampaignBlueprint.model_validate_json(
            (output_dir / "campaign_blueprint.json").read_text("utf-8"))
    except (OSError, ValidationError) as exc:
        raise CampaignError(f"cannot read the studio run in {output_dir} ({type(exc).__name__})") from exc
    if not state.done or state.blueprint is None or state.budget is None or state.copy_round < 0:
        raise CampaignError(f"the studio run in {output_dir} did not finish; run it again before revising it")
    if blueprint != state.blueprint:
        raise CampaignError(
            f"campaign_blueprint.json and state.json in {output_dir} disagree: the copy was changed without "
            "the critic (an older revise command, or a revision that was cut short). Start a new studio run.")
    return state


def _files_here(state: CampaignState, output_dir: Path) -> CampaignState:
    """state.json records paths as the run saw them (inside a container, or before the folder was
    moved). Where such a file is gone but this folder has it, use this one."""
    def here(path: Path | None, folder: Path) -> Path | None:
        if path is None or Path(path).is_file():
            return path
        found = folder / str(path).replace("\\", "/").rsplit("/", 1)[-1]
        return found if found.is_file() else path

    return state.model_copy(update={
        "schedule_csv": here(state.schedule_csv, output_dir),
        "banners": {p: here(path, output_dir / "banners") for p, path in state.banners.items()}})


FOLDER_SESSION = "session"   # <run folder>/session.json


def open_conversation(output_dir: Path, sessions_dir: Path, client: Any = None) -> ConversationMemory:
    """The short-term memory of a finished run named by its folder.

    A named session that made or last revised this run is used, so one campaign never has two
    memories. Otherwise the run folder gets its own (session.json), started from state.json: an
    API or UI run has none. Nothing is saved until the revision records something."""
    output_dir = Path(output_dir)
    state = load_run(output_dir)
    saved_at = (output_dir / "state.json").stat().st_mtime
    named = []
    for path in Path(sessions_dir).glob("*.json"):
        try:
            ref = SessionState.model_validate_json(path.read_text("utf-8")).campaign
        except (OSError, ValidationError):
            continue
        # Older than state.json: the folder was run again (--overwrite) after that session.
        if ref is not None and Path(ref.output_dir).resolve() == output_dir.resolve() \
                and path.stat().st_mtime >= saved_at:
            named.append(path)
    if named:
        try:
            return ConversationMemory(max(named, key=lambda p: p.stat().st_mtime).stem, sessions_dir, client=client)
        except SessionError:   # a file name --session would not accept either
            pass
    conversation = ConversationMemory(FOLDER_SESSION, output_dir, client=client)
    memory = conversation.state
    if memory.campaign is None:
        assert state.blueprint is not None
        queue = publisher.default_queue(output_dir)
        known = {*state.queued_post_ids, *state.post_days}
        ids = [p["id"] for p in queue.list_posts() if p["id"] in known or p["status"] == publisher.NEEDS_REVIEW]
        memory.campaign = CampaignRef(
            request=state.config.request, output_dir=str(output_dir), post_ids=sorted(ids),
            platforms=[b.platform.value for b in state.blueprint.creative_briefs],
            research_notes=state.research_notes[:MAX_NOTES_CHARS])
        memory.turns = [Turn(role="user", text=" ".join(state.config.request.split())[:4000],
                             at=conversation._now())]
    else:
        memory.campaign.output_dir = str(output_dir)   # the folder may have been moved
    return conversation


def merge_updates(state: CampaignState, updates: dict[str, Any]) -> CampaignState:
    return state.model_copy(update={
        k: [*getattr(state, k), *v] if k in _APPENDED else v for k, v in updates.items()})


def revise_studio(deps: StudioDeps, conversation: ConversationMemory, instruction: str) -> StudioRevision:
    ref = conversation.state.campaign
    if ref is None:
        raise CampaignError("this session has no campaign yet; run python -m campaignforge.studio run "
                            "--session NAME first, or name a finished run with --output-dir")
    output_dir = Path(ref.output_dir)
    old = _files_here(load_run(output_dir), output_dir)
    studio = Studio(deps, output_dir)
    before = studio._usage()
    studio.round = old.revision_round
    findings, left_out = old.research_findings, old.research_excluded
    told: list[str] = []

    def guidance(platforms: list[str]) -> list[str]:
        """Called when copy is rewritten, before the writer reads the session's decisions."""
        nonlocal findings, left_out
        findings, left_out = studio.findings_for(old)   # now: a rule in this request is already saved
        length = length_request(instruction)
        _remember_length(conversation, platforms, length)
        short = [p for p in platforms if _SHORT_DECISION.format(p) in conversation.state.decisions]
        studio.keep_short = frozenset(Platform(p) for p in (platforms if length in ("shorter", "less") else short))
        told[:] = studio.writer_context(old, [Platform(p) for p in platforms], rewrite=True, findings=findings)
        return [*told,
                *([f"The user asked for shorter {', '.join(short)} copy: that comes before the number of lines "
                   "and words in the format."] if short else [])]

    writer = (studio_writer(deps.grounder, old.config.copy_mode, studio.unsupported_features(old))
              if deps.grounder is not None else nullcontext())
    with writer:
        result = revise_campaign(
            deps.client, conversation, instruction, grounder=deps.grounder, image_provider=deps.image_provider,
            logo_path=studio.logo_path, brand_color=deps.brand_color, queue=_HoldEdits(studio.queue),
            memory=deps.memory, now=deps.now, tz=studio.tz, guidance=guidance,
            after_copy=studio.longer_copy, write_files=False, fallback_color=deps.fallback_color)

    state, changed = _apply_result(old, studio, result)
    if not changed:
        return StudioRevision(old, result)
    names = ", ".join(p.value for p in changed)
    if result.plan.copy and result.grounding is not None:
        extended = studio.take_given()      # the "longer" requests; the revision itself came first
        studio.record_given("revise", [Platform(p) for p in result.plan.platforms], told,
                            used=writer_answered(result.grounding))
        state = merge_updates(state, {"research_findings": findings, "research_excluded": left_out,
                                      "findings_given": [*studio.take_given(), *extended]})
    state = merge_updates(state, {"events": [studio._event(
        NodeName.COPYWRITER if result.plan.copy else NodeName.DESIGNER, "done",
        f"{PREFIX}{names}: {instruction}", before)]})

    before = studio._usage()
    updates = studio.review(state, changed, PREFIX, strip_only=changed)
    message = updates.pop("_message")
    updates["events"] = [studio._event(NodeName.STRATEGIST_QA, "done", PREFIX + message, before)]
    state = merge_updates(state, updates)

    passed, needs = review_split(state)
    ids = list(ref.post_ids)
    rows = {p["id"]: p for p in studio.queue.list_posts()}
    new_ids: list[int] = []
    mine = [i for i in ids if i in rows and rows[i]["platform"] in changed]
    with _all_or_nothing(output_dir, studio.queue, mine, new_ids):
        for post_id in mine:
            (studio.queue.release if rows[post_id]["platform"] in passed else studio.queue.hold)(post_id)
        # A platform that failed in the run was never queued: queue it now that it passes.
        unqueued = [p for p in changed if p in passed and not any(rows[i]["platform"] == p for i in mine)]
        posts, warnings = studio.queue_posts(state, unqueued)
        new_ids += [p["post_id"] for p in posts]
        ids += [i for i in new_ids if i not in ids]
        state = state.model_copy(update={"post_days": {**state.post_days, **{p["post_id"]: p["day"] for p in posts}}})
        state = _finish(studio, state, changed, needs, ids, warnings)
        save_state(state, output_dir / "state.json")
        conversation.set_campaign(ref.model_copy(update={"post_ids": ids}))
    return StudioRevision(state, result, changed)


def length_request(instruction: str) -> LengthRequest | None:
    """What the instruction asks of the copy's length. "shorter" and "longer" hold for later revisions;
    "less" only keeps this one from being lengthened. Shorter and longer together ("the post is too
    short, but make the hook shorter") is "less": nothing is lengthened and nothing is remembered."""
    text = _NOT_TOO.sub(" ", _WANTED_SHORT.sub(" short ", instruction))
    capped = bool(_CAPPED.search(text))
    text = _CAPPED.sub(" ", text)
    refused = bool(_NOT_LONGER.search(text))
    text = _NO_LONGER.sub(" ", _NOT_LONGER.sub(" ", text))
    longer = bool(_LONGER.search(text))
    shorter = capped or bool(_SHORTER.search(text))
    if longer:
        return "less" if shorter or refused else "longer"
    if shorter:
        return "shorter"
    return "less" if refused or _LESS_TEXT.search(text) else None


def _remember_length(conversation: ConversationMemory, platforms: list[str], length: LengthRequest | None) -> None:
    """ "Make it shorter" also holds for the next revision, until a longer version is asked for."""
    for name in platforms:
        decision = _SHORT_DECISION.format(name)
        if length == "shorter":
            conversation.decide(decision)
        elif length == "longer" and decision in conversation.state.decisions:
            conversation.state.decisions.remove(decision)
            conversation.save()


def _apply_result(old: CampaignState, studio: Studio, result: ReviseResult) -> tuple[CampaignState, list[Platform]]:
    """The state with the revised copy and banners, and the platforms that really changed. A
    rewrite can return the same copy, and a placeholder banner the same image."""
    assert old.blueprint is not None
    before = {b.platform: b for b in old.blueprint.creative_briefs}
    after = {b.platform: b for b in result.blueprint.creative_briefs}
    snapshot = (GroundingSnapshot.from_grounding(result.grounding)
                if result.plan.copy and result.grounding is not None else None)
    old_text = old.grounding.descriptions_by_platform if old.grounding is not None else {}
    edited = {p["platform"] for p in studio.queue.list_posts() if p["id"] in result.updated_posts}
    changed = [p for p in before if p.value in result.plan.platforms and (
        after[p] != before[p] or p.value in result.banners or p.value in edited
        or (p.value in result.drawn and not _same_file(result.drawn[p.value], str(old.banners.get(p, ""))))
        or (snapshot is not None and snapshot.descriptions_by_platform.get(p.value) != old_text.get(p.value)))]
    if not changed:
        return old, []

    banners, logos = dict(old.banners), dict(old.banner_logos)
    for p in changed:
        if p.value in result.drawn:   # not .banners: after an interruption the queue has the new one
            banners[p], logos[p] = Path(result.drawn[p.value]), studio.logo_path is not None
        elif (after[p].headline, after[p].cta) != (before[p].headline, before[p].cta):
            # The redraw failed, so the old image shows the old text: no banner, which the
            # critic's size check fails until "regenerate the banner" works.
            banners.pop(p, None), logos.pop(p, None)
    grounding = old.grounding
    if snapshot is not None:
        grounding = grounding.merged(snapshot, [p.value for p in changed]) if grounding is not None else snapshot
        if old.config.copy_mode == "cited":
            for p in changed:
                studio._checkers[p] = BrandGrounder._checker(result.grounding)
    # What the last critique said about these platforms no longer holds.
    stale = tuple(s for p in changed for s in (f"{p.value}: {NEEDS_REVIEW.lower()}", f"critic could not score {p.value}:"))
    warnings = [w for w in old.warnings if not w.startswith(stale)] + [
        PREFIX + w for w in [*result.warnings, *(f"removed: {r}" for r in result.removed)]]
    if studio.logo_warning and result.drawn and studio.logo_warning not in warnings:
        warnings.append(studio.logo_warning)
    return old.model_copy(update={"blueprint": result.blueprint, "grounding": grounding, "banners": banners,
                                  "banner_logos": logos, "warnings": warnings}), changed


def _finish(studio: Studio, state: CampaignState, changed: list[Platform], needs: list[Platform],
            ids: list[int], warnings: list[str]) -> CampaignState:
    """Write the deck, report and kit, and record them in the state."""
    rows = {p["id"]: p for p in studio.queue.list_posts()}
    posts = [{"post_id": i, "platform": rows[i]["platform"], "when": rows[i]["scheduled_at"],
              "status": rows[i]["status"]} for i in ids if i in rows]
    held = {Platform(p["platform"]) for p in posts if p["status"] == publisher.NEEDS_REVIEW}
    warnings = warnings + [f"{p.value}: {NEEDS_REVIEW.lower()}, its queued posts are held" if p in held
                           else not_queued_warning(p) for p in needs if p in changed]
    files = studio.write_outputs(state, needs, posts, warnings, held)
    open_ids = [p["post_id"] for p in posts if p["status"] != publisher.NEEDS_REVIEW]
    return merge_updates(state, {
        **files, "needs_review": needs, "queued_post_ids": open_ids, "warnings": warnings,
        "events": [studio._event(NodeName.ASSEMBLE, "done", f"{PREFIX}kit rebuilt; {len(needs)} need review",
                                 studio._usage())]})


@contextmanager
def _all_or_nothing(output_dir: Path, queue: PublishQueue, post_ids: list[int], new_ids: list[int]) -> Iterator[None]:
    """If the kit cannot be written completely, put the old files back, keep the revised posts
    held and drop the ones just queued, so the files never disagree and nothing is approvable."""
    old = {name: (output_dir / name).read_bytes() for name in OUTPUT_FILES if (output_dir / name).is_file()}
    try:
        yield
    except BaseException:
        for post_id in post_ids:
            queue.hold(post_id)
        for post_id in new_ids:
            queue.delete(post_id)
        for name, data in old.items():
            path = output_dir / name
            if path.read_bytes() != data:
                path.write_bytes(data)
        raise
