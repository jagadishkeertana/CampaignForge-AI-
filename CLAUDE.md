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
- Tests: `python -m pytest -q` (2705 passed on 2026-12-25, every test file once in 10 parallel processes, 140 s; 8 processes took 80 to 90 s for about 2600 tests, against 340 s in one process; all offline with fakes; 12 of them replay saved runs and skip without `outputs/`; tests/conftest.py empties TAVILY_API_KEY and fails any real Tavily request). Run them after every change; report only what you observed.
- `.env.example` and `requirements.txt` use CRLF line endings; other files use LF.
- Only a free Gemini key is funded. `DEFAULT_PROVIDER=gemini`, model `gemini-3.5-flash-lite`. The Claude provider is built and offline-tested but the Console account has no API credits.

## Map
- `campaignforge/llm/`: provider wrappers (Gemini, Claude), retries, cost tracking, tool turns, `factory.py` (provider switch). `campaignforge/demo_stream.py`: live streaming demo.
- `campaignforge/schemas/blueprint.py`: `CampaignBlueprint`, `PLATFORM_SPECS` (1080x1080, 1200x628, 1280x720).
- `campaignforge/tools/`: banner (Pillow; placeholder or Cloudflare FLUX), budget (deterministic, integer cents), search (Tavily first when `TAVILY_API_KEY` is set, ddgs/DuckDuckGo as backup; no key = DuckDuckGo only; `searcher_from_settings` is the one chooser), publisher (SQLite queue, approval required; `needs_review` = held by the studio critic, `approve` refuses it).
- `campaignforge/orchestrator.py`, `campaign_agent.py`, `run_campaign.py`: one prompt -> campaign kit in `outputs/`.
- `campaignforge/rag/`: ingest (sentence chunker, header removal), BM25 + FAISS + RRF (`store.py`), banned-topic lexicon (`topics.py`), facts and claim gate (`facts.py`, `screen.py`, `pipeline.py`), `keep.py` (a revise keeps hashtags and cited facts unless asked to remove them), the writer's banned-word list read from the checker's own patterns (`cited_copy.py`, `uncited_words`), `evaluate.py`, `sample_corpus.py`.
- `campaignforge/memory/`: long-term brand rules (SQLite), short-term session memory, rule parser. `campaignforge/revise.py`: targeted multi-turn edits of a Week 1 campaign; refuses a studio folder (one with `state.json`).
- `campaignforge/studio/` (Week 2, the only place langgraph is imported): `state.py`, `limits.py`, `critic.py` (hard checks + one LLM rubric call), `rubric.py` (anchors shared with the judge, fix cap 9, `cta_level`), `formats.py` (LinkedIn post, Instagram carousel, YouTube 30s script from verified lines), `graph.py` (supervisor graph, pure `decide()`/`route()`, transient-only retries; `Studio.review` and `Studio.write_outputs` are shared with revise), `revise.py` (changes a finished run: `revise_campaign` + critic on the changed platforms + deck, reports, `kit.zip`, `state.json` rebuilt; failing posts held), `schedule.py` (`queue_status` column of schedule.csv), `lengthen.py` (a checked YouTube script under 45 spoken words, LinkedIn post under 80 words or Instagram carousel under 3 body lines is written once more, one request per platform per run or revise; kept only if longer and not worse; never when a revise asked for shorter copy), `findings.py` (which research lines the writer may read; the researcher runs before the copywriter and calls `BrandGrounder.retrieve()` itself; lines given -> `critique_report.json`, lines left out -> `grounding_report.json`), `preflight.py` (platform/budget/days/output-dir checks before any LLM call), `cli.py`.
- `campaignforge/evals/` (Pillar 6): `schema.py` (`GoldenScenario`), `scenarios/*.json` (30), `scenarios_break/*.json` (10), `metrics.py` (deterministic, no LLM), `judge.py` (one blind call per run, anchored rubric, status ok/pending/failed), `judge_check.py` (8 calibration assets), `ratelimit.py` (daily vs temporary, 60/120/300/600 s backoff, 30 min cap), `run.py` (interleaved, resumable, degraded-run redo), `report.py` (docs/BENCHMARK.md + benchmark.csv), `cli.py`.
- `campaignforge/api/app.py` (Pillar 7): FastAPI. POST /campaigns (CLI preflight, 422 + message), GET /campaigns/{id} (status, current agent, events, copy, citations, research, schedule), /kit, /banners/{name}, /health; one run at a time; `CAMPAIGNFORGE_IMAGES` from the environment or `.env`.
- `ui/streamlit_app.py`: Streamlit client of the API (`CAMPAIGNFORGE_API_URL`, default http://localhost:8000): form, progress polled every 2 s, banners beside their copy, research notes, schedule, zip download; banners cached with `st.cache_data`.
- `Dockerfile` (python:3.11-slim, non-root `app`, fonts-dejavu-core, ports 8000/8501), `docker-compose.yml` (api + Streamlit ui, `.env` at run time, `./outputs` mounted), `.dockerignore`. Built and checked 2026-12-22; stop anything on ports 8000/8501 first.
- `ui/server.py` + `ui/web/`: Proof Desk, a web UI served by the same process as the API (not in Docker compose).
- `campaignforge/store/` (the only code that opens `outputs/app.db`; `database.py` tables companies, documents, index_sources, campaigns; `paths.py` company id -> `outputs/companies/<id>/`) and `campaignforge/company/` (`uploads.py` file checks, `workspace.py` create/ingest/migrate/index check, `cli.py`). `studio run|revise --company ID`: `studio/cli.py` `use_company` turns the id into paths; nothing below it sees the id. Stored document types reach the claim code as `Chunk.kind` (`facts.chunk_kind`, set when the index loads). Each run keeps its own `publish_queue.db`. A company run uses `COMPANY_CRITIC_SYSTEM` (no Zentrova voice), a slate fallback colour and neutral CTA examples and fallbacks (`BrandGrounder(neutral_ctas=True)`: `NEUTRAL_CTAS`, `neutral_cta_versions`, `WRITER_SYSTEM_CITED_NEUTRAL`), rejects a CTA that is not complete English (`rag/cta.py`, also `cta_level` 1 for every run), replaces one that names nothing from its own post by the preferred action plus a topic of that post (`BrandGrounder._concrete_cta`) and gives the blueprint step the anchor fact (`BrandGrounder.product_fact`, `PRODUCT_PROMPT`). `data/sample_companies/brightdesk/` (fictional, written by `scripts/make_brightdesk.py`; README has the commands) is the second company for a live separation check.
- `campaignforge/campaign_terms.py`: reads the budget and duration from the request, applies the defaults; no LLM.
- `scripts/check_run.py` (one finished run, point by point), `scripts/check_split.py` (budget split per benchmark), `scripts/make_logo.py`: no LLM calls.
- `scripts/check_flux.py`: one live FLUX image to `outputs\flux_check.png`; prints size or a one-line error, never keys.
- Docs: `README.md`, `docs/RAG.md`, `docs/MEMORY.md`, `docs/WEEK2_PLAN.md`, `docs/BENCHMARK.md` (v3), `docs/BENCHMARK_v4.md`, `docs/BREAKPOINTS.md`, `docs/PILLAR5_TRACEABILITY.md`, `docs/PILLAR6_TRACEABILITY.md`, `docs/PILLAR7_TRACEABILITY.md` (each has a test that fails if a listed test is missing).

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
python -m campaignforge.studio run --session s1 --no-research --output-dir outputs\studio2 "..."
python -m campaignforge.studio revise --session s1 "Make the LinkedIn tone more executive and regenerate the banner"
python -m campaignforge.studio revise --output-dir outputs\api\<run> "..."        (any finished studio run, also API/UI ones)
python -m campaignforge.evals list
python -m campaignforge.evals run --modes single,loop --repeats 3 --scenarios all --out outputs\eval1 --sleep 4
python -m campaignforge.evals report --in outputs\eval1
python -m campaignforge.evals rejudge --in outputs\eval1
python -m campaignforge.evals judge-check
python -m campaignforge.company create NAME | list | docs ID | add-doc ID FILE --type facts | remove-doc ID DOC | set-logo ID FILE | set-words ID FILE | ingest ID | migrate
python -m campaignforge.studio run --company ID --session s1 --no-research "..."
python -m uvicorn campaignforge.api.app:app --port 8000
python -m uvicorn ui.server:app --port 8000        (API + Proof Desk)
python -m streamlit run ui\streamlit_app.py
python scripts\check_run.py outputs\api\<run>
python scripts\check_split.py outputs\v4check
python scripts\check_flux.py
docker compose up --build
```

## Status (2026-12-24)
- Pillars 1-7, the Phase B and C fixes and `studio revise` are built and committed on branch `phase-b-fixes` (108da7e). Seven later fixes (queue_status, revise keeps facts, revise by folder, longer YouTube script, research per platform, one-copy kit deck, claim words for the writer) and the retry field and search log are committed (9865dd6). All of that is on `master`, with the CRLF rule, the streaming demo and the primary-colour banner fade (4691dcf). Uncommitted: research findings for the writer (`studio/findings.py`).
- Company workspaces, Phase 1 (branch `feature/company-workspaces`, committed as ea92e3c, not pushed, 2026-12-25): store, company CLI, `--company` on studio run/revise, migrate. Live: BrightDesk was ingested and run on 2026-12-25 (`outputs\companies\brightdesk\runs\20261225-125712-dd9cc8`), separation correct. A second live run (`20261225-130941-78a703`) had complete-English CTAs, a workplace audience and lines using the allowed words. Fixed after that one, uncommitted, tested with fakes only and NOT VERIFIED live: the extra Instagram attempt and CTAs that name something from their own post. Phase 2 (not started): API endpoints, company picker and upload page, campaigns read from app.db after a restart.
- Phase B (after v3): specific CTAs, critic suggestions checked by our own copy rules, duplicate headlines, research reasons, eval manifest. Phase C: budget split follows the request (8, 8b), logo watermark (9), different CTA per platform (10), code defaults $5,000 / 14 days (11), no generic CTA suggestions (12). Clause-to-test maps: `docs/PILLAR5_TRACEABILITY.md`, `docs/PILLAR6_TRACEABILITY.md`, `docs/PILLAR7_TRACEABILITY.md` (rows 36-47 are Phase B/C, 48 Proof Desk).
- Benchmarks (Gemini `gemini-3.5-flash-lite`): v3 is the main one, `docs/BENCHMARK.md` (`outputs\v3`, 180 runs, before Phase B/C). `docs/BENCHMARK_v4.md` (`outputs\v4check`, 20 runs, n=1 per mode) checks the fixes: CTA specificity 0% -> 100%, budget follows the request 0/12 -> 4/4 (`scripts\check_split.py`). `docs/BREAKPOINTS.md` (`outputs\break3`): 10 inputs, all as expected. Never compare v3 and v4 judge scores: the CTA anchor changed.
- Docker: verified 2026-12-22. A fresh build of 17534aa passed `outputs\check_docker.py` (14 passed, 0 failed); three live campaigns ran in the compose containers on an earlier image.
- Live UI runs with FLUX banners and the logo: `outputs\api\20261222-072703-00e58443476d` (all posts passed) and `-073056-` (Instagram and YouTube stayed at 6, needs review).
- NOT VERIFIED live: research findings in the copy (fakes only; the findings filter was also run on saved research notes; v3 and v4 predate it); the longer YouTube script and the search log (fakes only; research now uses up to 5 searches, normally 5 Tavily credits for 3 platforms, at most 8); fix 12 acting on a real critic reply; Tavily (traceability row 33).
- Known limits: README section 6.
- Pending: (1) README screenshot at `docs/images/campaignforge-review.png`, (2) 5-minute video, (3) GitHub push (repo jagadishkeertana/CampaignForge-AI-). Also open: `docs/RAG.md` and `docs/MEMORY.md` do not yet describe cited copy mode.
- Benchmark rule: while a benchmark is running, no changes to `campaignforge/`.
- Leftovers to delete: `campaignforge/pillar3_update/`, `campaignforge/review.py.bak`, `probe_embed.py` (gitignored). Sample product "Zentrova" collides with a real company name; consider renaming.

## How to work with me
- Act as a senior AI engineer and mentor: explain the concept, why it is needed, the architecture and alternatives (with pros and cons) before writing code.
- One step at a time; wait for my confirmation before the next. Ask, with pros and cons, when my input is needed.
- Give complete runnable files, Windows CMD commands with expected output, tests for edge cases, and an honest status: implemented vs partial vs placeholder vs pending.
