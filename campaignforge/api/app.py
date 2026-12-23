"""Pillar 7: FastAPI service over the Week 2 studio.

    POST /campaigns                       start a run (same preflight as the CLI; 422 + message)
    GET  /campaigns/{id}                  status, which agent is working, events, notices, scores, copy
    GET  /campaigns/{id}/kit              kit.zip (banners/, copy_deck.md, schedule.csv)
    GET  /campaigns/{id}/banners/{name}   one banner PNG
    GET  /health                          liveness for Docker

Design notes
* No change to the studio: progress comes from run_studio(on_update=...), which already hands
  over the whole CampaignState after every node (events, next_node, errors, critiques).
* One run at a time (a lock; a second POST while one runs gets 409). Each run gets its own
  output folder under CAMPAIGNFORGE_API_OUTPUTS (default outputs/api), so runs never collide
  and the review CLI works on an API run's folder.
* Jobs live in memory: restarting the API forgets them (their folders stay on disk).
* Banner backgrounds: CAMPAIGNFORGE_IMAGES=placeholder (default) or flux (Cloudflare keys in .env).
* Logo watermark: CAMPAIGNFORGE_LOGO (default data/brand/logo.png); missing = a run warning.
* create_app(build_deps=...) lets tests inject fake LLMs; the default mirrors the studio CLI.

Run locally:  .venv\\Scripts\\python -m uvicorn campaignforge.api.app:app --port 8000
"""
from __future__ import annotations

import csv
import os
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from campaignforge.schemas.blueprint import Platform
from campaignforge.studio.graph import StudioDeps, incomplete_stages, run_studio
from campaignforge.studio.preflight import (PreflightError, check_options, check_rag_index, check_request,
                                            parse_budget, prepare_output_dir)
from campaignforge.studio.state import CampaignState, RunConfig

PLATFORM_NAMES = {Platform.LINKEDIN: "LinkedIn", Platform.INSTAGRAM: "Instagram", Platform.YOUTUBE: "YouTube"}
Deps = Callable[[RunConfig], StudioDeps]
Runner = Callable[..., CampaignState]


# ---------- request / errors -------------------------------------------------------------
class CampaignCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request: str
    budget: str | float | int | None = None        # USD; "4000", 1250.5, "$4,000"
    days: int | None = None
    platforms: list[str] | None = None              # subset of linkedin / instagram / youtube
    max_rounds: int = Field(default=2, ge=0, le=3)
    research: bool = False                          # web search (ddgs); off by default


def _one_line(errors: list[dict[str, Any]]) -> str:
    first = errors[0] if errors else {}
    where = ".".join(str(x) for x in first.get("loc", ()) if x != "body") or "input"
    return f"{where}: {first.get('msg', 'invalid value')}"


def _parse_platforms(names: list[str] | None) -> list[Platform] | None:
    if not names:
        return None
    out: list[Platform] = []
    for name in names:
        key = name.strip().lower().replace(" ", "")
        try:
            platform = Platform(key)
        except ValueError:
            raise PreflightError(f"platforms: {name!r} is not supported; use LinkedIn, Instagram or YouTube") from None
        if platform not in out:
            out.append(platform)
    return out


def request_with_platforms(request: str, platforms: list[Platform] | None) -> str:
    """The studio reads the platforms from the request text (RunConfig has no platform field),
    so an explicit choice is appended to the request the planner sees."""
    if not platforms:
        return request
    names = [PLATFORM_NAMES[p] for p in platforms]
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"{request.rstrip()} Platforms: {listed} only."


# ---------- jobs -------------------------------------------------------------------------
@dataclass
class Job:
    id: str
    request: str
    output_dir: Path
    created_at: datetime
    status: str = "queued"            # queued -> running -> done | partial | failed
    state: CampaignState | None = None
    error: str | None = None
    notes: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)
    finished_at: datetime | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update(self, state: CampaignState) -> None:
        with self.lock:
            self.state = state


def _event(e) -> dict[str, Any]:
    return {"agent": e.node.value, "status": e.status, "message": e.message, "at": e.at.isoformat()}


def current_agent(job: Job) -> str | None:
    """Which agent is working now: the director's choice of next node (None when finished)."""
    if job.status not in ("queued", "running"):
        return None
    s = job.state
    if s is None or not s.events:
        return "director"
    if s.done:
        return None
    last = s.events[-1]
    if s.next_node is None or (last.node == s.next_node and last.status != "started"):
        return "director"  # that worker has just reported back; the director picks the next step
    return s.next_node.value


def schedule_rows(path: Path | None) -> list[dict[str, Any]]:
    """schedule.csv for the UI (day, platform, spend, estimates, post yes/no, queue_status); [] if unreadable."""
    if path is None:
        return []
    try:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            return [{"day": int(r["day"]), "platform": r["platform"], "spend_usd": float(r["spend_usd"]),
                     "est_clicks": float(r["est_clicks"]), "est_leads": float(r["est_leads"]),
                     "post": r["post"] == "yes",
                     "queue_status": r.get("queue_status") or ""}   # "": a run made before the column
                    for r in csv.DictReader(handle)]
    except (OSError, KeyError, ValueError):
        return []


def job_view(job: Job) -> dict[str, Any]:
    with job.lock:
        s = job.state
        status, error = job.status, job.error
    view: dict[str, Any] = {
        "id": job.id, "status": status, "request": job.request, "output_dir": str(job.output_dir),
        "created_at": job.created_at.isoformat(),
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "current_agent": current_agent(job), "error": error, "incomplete": job.incomplete,
        "events": [], "errors": [], "warnings": [], "notices": list(job.notes),
        "revision_round": 0, "max_rounds": None, "platforms": [], "kit_ready": False,
        "research_notes": "", "research_gaps": [], "schedule": [], "queued_posts": 0, "assumptions": [],
    }
    if s is None:
        return view
    notices = list(dict.fromkeys(job.notes + s.notices))
    view.update(
        events=[_event(e) for e in s.events], errors=list(s.errors), notices=notices,
        warnings=[w for w in dict.fromkeys(s.warnings) if w not in notices],
        research_notes=s.research_notes, schedule=schedule_rows(s.schedule_csv),
        research_gaps=[{"topic": t, "reason": r} for t, r in s.research_gaps.items()],
        queued_posts=len(s.queued_post_ids),
        assumptions=list(s.blueprint.assumptions) if s.blueprint is not None else [],
        revision_round=s.revision_round, max_rounds=s.config.max_revision_rounds,
        kit_ready=status in ("done", "partial") and s.kit_zip is not None and Path(s.kit_zip).is_file())
    platforms = [b.platform for b in s.blueprint.creative_briefs] if s.blueprint is not None else []
    g = s.grounding
    cited = g.cited_lines_by_platform if g is not None else {}
    claims = g.claims_by_platform if g is not None else {}

    def citations(p: Platform) -> list[dict[str, Any]]:
        # Cited mode: paraphrased line + the verbatim facts it rests on. Verbatim claims (strict
        # mode, or lines copied word for word) are their own source.
        lines = [{"text": line.text, "sources": list(line.sources)} for line in cited.get(p.value, [])]
        shown = {line["text"] for line in lines}
        return lines + [{"text": claim, "sources": [claim]} for claim in claims.get(p.value, [])
                        if claim not in shown]

    for p in platforms:
        d, c, banner = s.deliverables.get(p), s.critiques.get(p), s.banners.get(p)
        brief = next(b for b in s.blueprint.creative_briefs if b.platform == p)
        view["platforms"].append({
            "platform": p.value, "name": PLATFORM_NAMES[p],
            "banner": Path(banner).name if banner is not None else None,
            "format": d.format if d is not None else None,
            "headline": brief.headline,
            "post_text": d.post_text if d is not None else brief.primary_text,
            "cta": brief.cta,
            "slides": [x.model_dump(mode="json") for x in d.slides] if d is not None else [],
            "script": [x.model_dump(mode="json") for x in d.script] if d is not None else [],
            "citations": citations(p),
            "score": c.score if c is not None else None,
            "passed": c.passed if c is not None else None,
            "needs_review": p in s.needs_review,
            "hard_failures": [h.value for h in c.hard_failures] if c is not None else [],
            "fixes": list(c.fixes) if c is not None else [],
            "rubric": {k.value: v for k, v in c.rubric.items()} if c is not None else {},
        })
    return view


# ---------- default dependencies (the same objects the studio CLI builds) ------------------
def default_deps_factory(rag_index: Path, docs_dir: Path, memory_path: Path) -> Deps:
    def build(config: RunConfig) -> StudioDeps:
        # Imported here so importing the API needs no keys; settings are read when a run starts.
        from campaignforge.config import get_settings
        from campaignforge.llm.client import client_options
        from campaignforge.llm.factory import build_embedder, build_tool_provider
        from campaignforge.llm.tool_client import ToolLLMClient
        from campaignforge.llm.tracker import CostTracker
        from campaignforge.memory.long_term import BrandMemory
        from campaignforge.rag.pipeline import BrandGrounder
        from campaignforge.run_campaign import image_provider
        from campaignforge.tools.banner import resolve_logo
        from campaignforge.tools.search import SearchLog, searcher_from_settings

        # The process environment (Docker) wins; otherwise the value in .env, like every other setting.
        images = (os.environ.get("CAMPAIGNFORGE_IMAGES") or get_settings().campaignforge_images).strip().lower()
        images = images or "placeholder"
        if images not in ("placeholder", "flux"):
            raise ValueError(f"CAMPAIGNFORGE_IMAGES must be placeholder or flux, not {images!r}")
        settings = get_settings()
        provider = build_tool_provider(settings, None)
        client = ToolLLMClient(provider, **client_options(settings), tracker=CostTracker())
        memory = BrandMemory(memory_path)
        grounder = BrandGrounder(rag_index, build_embedder(settings, provider), docs_dir=docs_dir,
                                 memory=memory, copy_mode=config.copy_mode)
        logo = os.environ.get("CAMPAIGNFORGE_LOGO") or settings.campaignforge_logo
        log = SearchLog()
        return StudioDeps(client=client, grounder=grounder, memory=memory, search_log=log,
                          image_provider=image_provider(images, settings),
                          searcher=searcher_from_settings(settings, log=log), logo_path=resolve_logo(logo))
    return build


# ---------- app --------------------------------------------------------------------------
def create_app(*, build_deps: Deps | None = None, runner: Runner = run_studio,
               outputs_root: Path | None = None, rag_index: Path | None = None,
               docs_dir: Path | None = None, memory_path: Path | None = None) -> FastAPI:
    outputs_root = Path(outputs_root or os.environ.get("CAMPAIGNFORGE_API_OUTPUTS", "outputs/api"))
    rag_index = Path(rag_index or os.environ.get("CAMPAIGNFORGE_RAG_INDEX", "outputs/rag/index.npz"))
    docs_dir = Path(docs_dir or os.environ.get("CAMPAIGNFORGE_DOCS", "data/brand_docs"))
    memory_path = Path(memory_path or os.environ.get("CAMPAIGNFORGE_MEMORY", "outputs/memory/brand_memory.db"))
    build_deps = build_deps or default_deps_factory(rag_index, docs_dir, memory_path)

    app = FastAPI(title="CampaignForge AI", version="0.7.0",
                  description="One prompt -> researched, cited, critiqued campaign kit.")
    jobs: dict[str, Job] = {}
    busy = threading.Lock()  # one run at a time
    app.state.jobs = jobs

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _one_line(exc.errors())})

    def work(job: Job, config: RunConfig) -> None:
        try:
            deps = build_deps(config)
            with job.lock:
                job.status = "running"
            state = runner(config, deps, on_update=job.update)
            missing = incomplete_stages(state)
            with job.lock:
                job.state, job.incomplete = state, missing
                job.status = "partial" if missing else "done"
        except Exception as exc:  # noqa: BLE001 - reported to the caller, never raised in the thread
            with job.lock:
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            job.finished_at = datetime.now(timezone.utc)
            busy.release()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "busy": busy.locked(), "rag_index": rag_index.is_file()}

    @app.post("/campaigns", status_code=202)
    def create(body: CampaignCreate) -> dict[str, Any]:
        request = body.request.strip()
        job_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc)
        output_dir = outputs_root / f"{now:%Y%m%d-%H%M%S}-{job_id}"
        try:  # the CLI's preflight, in the CLI's order: nothing reaches an LLM before it passes
            budget = parse_budget(str(body.budget)) if body.budget is not None else None
            check_options(budget, body.days)
            request = request_with_platforms(request, _parse_platforms(body.platforms))
            check_request(request)
            check_rag_index(rag_index, docs_dir)
            config = RunConfig(request=request, budget_usd=float(budget) if budget is not None else None,
                               duration_days=body.days, do_research=body.research,
                               max_revision_rounds=body.max_rounds, output_dir=output_dir)
            notes = prepare_output_dir(output_dir, overwrite=False, now=now)
        except PreflightError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=_one_line(exc.errors())) from None
        if not busy.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="a campaign is already running; try again when it finishes")
        job = Job(id=job_id, request=request, output_dir=output_dir, created_at=now, notes=notes)
        jobs[job_id] = job
        try:
            threading.Thread(target=work, args=(job, config), name=f"campaign-{job_id}", daemon=True).start()
        except Exception:
            busy.release()
            raise
        return {"id": job_id, "status": job.status, "output_dir": str(output_dir)}

    def get_job(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"no campaign with id {job_id!r}")
        return job

    @app.get("/campaigns/{job_id}")
    def status(job_id: str) -> dict[str, Any]:
        return job_view(get_job(job_id))

    @app.get("/campaigns/{job_id}/kit")
    def kit(job_id: str) -> FileResponse:
        job = get_job(job_id)
        view = job_view(job)
        if not view["kit_ready"]:
            raise HTTPException(status_code=409, detail=f"kit not ready (status: {view['status']})")
        return FileResponse(job.state.kit_zip, media_type="application/zip",
                            filename=f"campaignforge_{job_id}_kit.zip")

    @app.get("/campaigns/{job_id}/banners/{name}")
    def banner(job_id: str, name: str) -> FileResponse:
        job = get_job(job_id)
        with job.lock:
            paths = list(job.state.banners.values()) if job.state is not None else []
        # Only files the run produced: the name is matched, never joined into a path.
        match = next((Path(p) for p in paths if Path(p).name == name and Path(p).is_file()), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"no banner {name!r} for campaign {job_id!r}")
        return FileResponse(match)  # media type from the extension (PNG or JPEG)

    return app


app = create_app()
