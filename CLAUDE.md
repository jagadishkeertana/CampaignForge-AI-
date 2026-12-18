# CampaignForge AI: instructions for Claude Code

Datanodes ML & AI Engineering internship. One prompt in ("Launch a 2-week lead-gen campaign
for X across LinkedIn, Instagram and YouTube") -> research, cited copy, platform banners,
budget schedule, queued posts. Week 1 = Pillars 1-4 on raw SDKs; Week 2 = LangGraph
multi-agent, critic loop, evals, FastAPI + Streamlit UI, Dockerfile. Deadline: next week
(moved on 2026-12-18 from Fri 2026-12-18).

## Hard rules
- Week 1 code uses official SDKs only (google-genai, anthropic, openai, Pillow). No LangChain or LlamaIndex outside Week 2 orchestration.
- Strict Pydantic (`extra="forbid"`), Python 3.11+, pytest for every change. No `eval()`.
- Every product claim is checked against verbatim cited facts ([Doc Name, Page X]) and the verbatim source is shown for review. `--copy-mode cited` is the default; `--copy-mode strict` keeps the verbatim-only gate. Never invent specs.
- Never read, print or edit `.env`. Keys live there; `.env.example` must list every setting with empty keys.
- Do not commit or push unless asked. Show `git diff` first.
- Inspect `git status` and existing code before changing anything; keep existing behaviour and tests passing.
- Accuracy and verification come before speed: report something as working only if it was run and observed in this session; otherwise mark it NOT VERIFIED.

## Environment (Windows 11, CMD)
- Python: `.venv\Scripts\python` (activate with `.venv\Scripts\activate`).
- Tests: `python -m pytest -q` (1581 passed on 2026-12-18, all offline with fakes; tests/conftest.py empties TAVILY_API_KEY and fails any real Tavily request). Run them after every change; report only what you observed.
- `.env.example` and `requirements.txt` use CRLF line endings; other files use LF.
- Only a free Gemini key is funded. `DEFAULT_PROVIDER=gemini`, model `gemini-3.5-flash-lite`. The Claude provider is built and offline-tested but the Console account has no API credits.

## Map
- `campaignforge/llm/`: provider wrappers (Gemini, Claude), retries, cost tracking, tool turns, `factory.py` (provider switch).
- `campaignforge/schemas/blueprint.py`: `CampaignBlueprint`, `PLATFORM_SPECS` (1080x1080, 1200x628, 1280x720).
- `campaignforge/tools/`: banner (Pillow; placeholder or Cloudflare FLUX), budget (deterministic, integer cents), search (Tavily first when `TAVILY_API_KEY` is set, ddgs/DuckDuckGo as backup; no key = DuckDuckGo only; `searcher_from_settings` is the one chooser), publisher (SQLite queue, approval required).
- `campaignforge/orchestrator.py`, `campaign_agent.py`, `run_campaign.py`: one prompt -> campaign kit in `outputs/`.
- `campaignforge/rag/`: ingest (sentence chunker, header removal), BM25 + FAISS + RRF (`store.py`), banned-topic lexicon (`topics.py`), facts and claim gate (`facts.py`, `screen.py`, `pipeline.py`), `evaluate.py`, `sample_corpus.py`.
- `campaignforge/memory/`: long-term brand rules (SQLite), short-term session memory, rule parser. `campaignforge/revise.py`: targeted multi-turn edits.
- `campaignforge/studio/` (Week 2, the only place langgraph is imported): `state.py`, `limits.py`, `critic.py` (hard checks + one LLM rubric call), `rubric.py` (anchors shared with the judge, fix cap 9, `cta_level`), `formats.py` (LinkedIn post, Instagram carousel, YouTube 30s script from verified lines), `graph.py` (supervisor graph, pure `decide()`/`route()`, transient-only retries), `preflight.py` (platform/budget/days/output-dir checks before any LLM call), `cli.py`.
- `campaignforge/evals/` (Pillar 6): `schema.py` (`GoldenScenario`), `scenarios/*.json` (30), `metrics.py` (deterministic, no LLM), `judge.py` (one blind call per run, anchored rubric, status ok/pending/failed), `judge_check.py` (8 calibration assets), `ratelimit.py` (daily vs temporary, 60/120/300/600 s backoff, 30 min cap), `run.py` (interleaved, resumable, degraded-run redo), `report.py` (docs/BENCHMARK.md + benchmark.csv), `cli.py`.
- `campaignforge/api/app.py` (Pillar 7): FastAPI. POST /campaigns (CLI preflight, 422 + message), GET /campaigns/{id} (status, current agent, events, copy, citations, research, schedule), /kit, /banners/{name}, /health; one run at a time; `CAMPAIGNFORGE_IMAGES` from the environment or `.env`.
- `ui/streamlit_app.py`: Streamlit client of the API (`CAMPAIGNFORGE_API_URL`, default http://localhost:8000): form, progress polled every 2 s, banners beside their copy, research notes, schedule, zip download; banners cached with `st.cache_data`.
- `Dockerfile` (python:3.11-slim, non-root `app`, fonts-dejavu-core, ports 8000/8501), `docker-compose.yml` (api + ui, `.env` at run time, `./outputs` mounted), `.dockerignore`. Never built yet.
- `scripts/check_flux.py`: one live FLUX image to `outputs\flux_check.png`; prints size or a one-line error, never keys.
- Docs: `README.md`, `docs/RAG.md`, `docs/MEMORY.md`, `docs/WEEK2_PLAN.md`, `docs/BENCHMARK.md`, `docs/PILLAR5_TRACEABILITY.md`, `docs/PILLAR6_TRACEABILITY.md`, `docs/PILLAR7_TRACEABILITY.md` (each has a test that fails if a listed test is missing).

## Commands
```
python -m campaignforge.rag.cli ingest
python -m campaignforge.rag.cli chunks
python -m campaignforge.rag.cli --index outputs\rag\corpus.npz eval
python -m campaignforge.memory list
python -m campaignforge.run_campaign --session demo1 --output-dir outputs\demo1 --no-research "..."
python -m campaignforge.revise --session demo1 "Make the LinkedIn tone more executive and regenerate the banner"
python -m campaignforge.review
python -m campaignforge.studio run --no-research --output-dir outputs\studio1 "..."
python -m campaignforge.evals list
python -m campaignforge.evals run --modes single,loop --repeats 3 --scenarios all --out outputs\eval1 --sleep 4
python -m campaignforge.evals report --in outputs\eval1
python -m campaignforge.evals rejudge --in outputs\eval1
python -m campaignforge.evals judge-check
python -m uvicorn campaignforge.api.app:app --port 8000
python -m streamlit run ui\streamlit_app.py
python scripts\check_flux.py
docker compose up --build        (NOT VERIFIED: the image has never been built)
```

## Status (2026-12-18)
- Pillars 1-7 built. Pillars 1-6 are committed (latest 8756353). Pillar 7 is uncommitted: `campaignforge/api/`, `ui/`, Docker files, `scripts/check_flux.py`, three-section research, FLUX designer tests, and the reviewer's fixes (research links, `CAMPAIGNFORGE_IMAGES` from `.env`, empty-headline cap of 7).
- Verified offline: 1581 tests pass (2026-12-18, after the research fixes: one code-built fallback per empty search, product category from verified facts, PILLAR7 rows 31-32; then Tavily first with DuckDuckGo backup, competitor source check, empty-section warning, rows 33-35). Tavily is NOT VERIFIED live. Evals build StudioDeps without a searcher, so the benchmark still uses DuckDuckGo only. Clause-to-test maps: `docs/PILLAR5_TRACEABILITY.md`, `docs/PILLAR6_TRACEABILITY.md`, `docs/PILLAR7_TRACEABILITY.md`.
- Verified live (Gemini `gemini-3.5-flash-lite`): Week 1 runs, RAG eval (hybrid hit@1 0.93, recall@5 1.00), memory across sessions, revise; studio loop `outputs\studio3`; benchmark v2 in `docs/BENCHMARK.md` (`outputs\eval2`, 32 runs, before the v3 fixes). FLUX: `scripts\check_flux.py` saved one 1024x1024 image (`outputs\flux_check.png`). Studio with web research `outputs\p7_live`: 3 research sections, 1 revision round, LinkedIn 8, Instagram 9, YouTube 8, all pass; placeholder banners (not FLUX); run before the headline fix (its YouTube headline was "Watch now").
- Live UI run with FLUX banners: `outputs\api\20261218-093223-4769dc08100d`, 1 revision round, all 9/10; Platform trends empty (`scripts\check_research.py` traces why).
- Docker: NOT VERIFIED. The image has never been built; build planned after live testing.
- v3 benchmark: `outputs\eval3` holds 1 of 60 runs (started 2026-12-18 on 8756353, then stopped); `outputs\break3` not run. Rerun both on the final commit.
- Pending, in order: (1) second live UI run (headlines, Platform trends), (2) Docker build and container checks, (3) v3 benchmark, (4) README, (5) 5-minute video, (6) GitHub push (repo jagadishkeertana/CampaignForge-AI-). Also open: `docs/RAG.md` and `docs/MEMORY.md` do not yet describe cited copy mode.
- Benchmark rule: once the v3 benchmark starts, no changes to `campaignforge/` until it finishes.
- Leftovers to delete: `campaignforge/pillar3_update/`, `campaignforge/review.py.bak`, `probe_embed.py` (gitignored). Sample product "Zentrova" collides with a real company name; consider renaming.

## How to work with me
- Act as a senior AI engineer and mentor: explain the concept, why it is needed, the architecture and alternatives (with pros and cons) before writing code.
- One step at a time; wait for my confirmation before the next. Ask, with pros and cons, when my input is needed.
- Give complete runnable files, Windows CMD commands with expected output, tests for edge cases, and an honest status: implemented vs partial vs placeholder vs pending.
