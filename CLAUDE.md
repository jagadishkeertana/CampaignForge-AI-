# CampaignForge AI: instructions for Claude Code

Datanodes ML & AI Engineering internship. One prompt in ("Launch a 2-week lead-gen campaign
for X across LinkedIn, Instagram and YouTube") -> research, cited copy, platform banners,
budget schedule, queued posts. Week 1 = Pillars 1-4 on raw SDKs; Week 2 = LangGraph
multi-agent, critic loop, evals, FastAPI + Streamlit UI, Dockerfile.

## Hard rules
- Week 1 code uses official SDKs only (google-genai, anthropic, openai, Pillow). No LangChain or LlamaIndex outside Week 2 orchestration.
- Strict Pydantic (`extra="forbid"`), Python 3.11+, pytest for every change. No `eval()`.
- Every product claim is checked against verbatim cited facts ([Doc Name, Page X]) and the verbatim source is shown for review. `--copy-mode cited` is the default; `--copy-mode strict` keeps the verbatim-only gate. Never invent specs.
- Never read, print or edit `.env`. Keys live there; `.env.example` must list every setting with empty keys.
- Do not commit or push unless asked. Show `git diff` first.
- Inspect `git status` and existing code before changing anything; keep existing behaviour and tests passing.

## Environment (Windows 11, CMD)
- Python: `.venv\Scripts\python` (activate with `.venv\Scripts\activate`).
- Tests: `python -m pytest -q` (1378 passed, 0 xfailed on 2026-12-18). Run them after every change; report only what you observed.
- `.env.example` and `requirements.txt` use CRLF line endings; other files use LF.
- Only a free Gemini key is funded. `DEFAULT_PROVIDER=gemini`, model `gemini-3.5-flash-lite`. The Claude provider is built and offline-tested but the Console account has no API credits.

## Map
- `campaignforge/llm/`: provider wrappers (Gemini, Claude), retries, cost tracking, tool turns, `factory.py` (provider switch).
- `campaignforge/schemas/blueprint.py`: `CampaignBlueprint`, `PLATFORM_SPECS` (1080x1080, 1200x628, 1280x720).
- `campaignforge/tools/`: banner (Pillow; placeholder or Cloudflare FLUX), budget (deterministic, integer cents), search (ddgs), publisher (SQLite queue, approval required).
- `campaignforge/orchestrator.py`, `campaign_agent.py`, `run_campaign.py`: one prompt -> campaign kit in `outputs/`.
- `campaignforge/rag/`: ingest (sentence chunker, header removal), BM25 + FAISS + RRF (`store.py`), banned-topic lexicon (`topics.py`), facts and claim gate (`facts.py`, `screen.py`, `pipeline.py`), `evaluate.py`, `sample_corpus.py`.
- `campaignforge/memory/`: long-term brand rules (SQLite), short-term session memory, rule parser. `campaignforge/revise.py`: targeted multi-turn edits.
- `campaignforge/studio/` (Week 2, the only place langgraph is imported): `state.py`, `limits.py`, `critic.py` (hard checks + one LLM rubric call), `rubric.py` (anchors shared with the judge, fix cap 9, `cta_level`), `formats.py` (LinkedIn post, Instagram carousel, YouTube 30s script from verified lines), `graph.py` (supervisor graph, pure `decide()`/`route()`, transient-only retries), `preflight.py` (platform/budget/days/output-dir checks before any LLM call), `cli.py`.
- `campaignforge/evals/` (Pillar 6): `schema.py` (`GoldenScenario`), `scenarios/*.json` (30), `metrics.py` (deterministic, no LLM), `judge.py` (one blind call per run, anchored rubric, status ok/pending/failed), `judge_check.py` (8 calibration assets), `ratelimit.py` (daily vs temporary, 60/120/300/600 s backoff, 30 min cap), `run.py` (interleaved, resumable, degraded-run redo), `report.py` (docs/BENCHMARK.md + benchmark.csv), `cli.py`.
- Docs: `README.md`, `docs/RAG.md`, `docs/MEMORY.md`, `docs/WEEK2_PLAN.md`.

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
```

## Status (2026-12-16)
- Pillars 1-4 built and tested. Live-verified: Gemini runs, RAG eval (hybrid hit@1 0.93, recall@5 1.00), memory across sessions, revise.
- Copy gate decision made: Option C (cited-claim copy). Steps 1-2 committed as d5bad6c (checker, `rag/cited_copy.py`) and d79626c (wired into pipeline and revise, `--copy-mode`). RAG.md and MEMORY.md updates deferred to the Friday docs step.
- Week 2 started from `docs/WEEK2_PLAN.md` (deadline Fri 2026-12-18). Steps 1-3 built (step 1 ef65dde, step 2 378a5b6; step 3 uncommitted): critic and the Plan -> Create -> Critique -> Revise graph. Live Gemini run outputs\studio3: 2 revision rounds, Instagram 6->9, LinkedIn 7->6->10, 9 LLM calls. Step 3b (uncommitted): factual accuracy, with an IMPLIED_CLAIM hard check, the critic given the verified facts, harmful fixes dropped, and unsupported pain points and image prompts stripped; clause-to-test map in docs/PILLAR5_TRACEABILITY.md. Live: outputs\t5c (voice-cloning request: audio implications caught, removed, all pass in 1 round, cited pricing kept), outputs\t4b (emoji/number-one request: 10/10, no false flags). Step 3c (uncommitted): edge cases from outputs\p2-q8: pain points get only the implied-capability check in studio runs, unsupported features/platforms named, assumed budget/days stated first, --days 1-90 and --budget > 0 checked before any LLM call (exit 2), non-transient node errors not retried, existing output dir refused unless --overwrite (old queue kept as .bak.db). Step 3d (uncommitted): every studio post carries a cited product line (anchor fact from a product-name query, `BrandGrounder(ensure_product_line=True)`; NO_PRODUCT_LINE hard check), requested features also detected without the LLM (`preflight.find_requested_features`), merged with the critic's list. Step 4 Phase A (uncommitted): Pillar 6 golden suite (30 scenarios), metrics, judge, resumable runner, report; live smoke outputs\eval_smoke (2 scenarios x 2 modes x 1). Step 4 fixes (uncommitted, from outputs\eval_inspect): degraded-run status and redo, judge pending + rejudge --in, rate-limit backoff, judge anchors + judge-check, report split by loop revised vs 0 rounds. Full suite (30 x 2 x 3 = 180 runs) not yet run.
- Step 4 Phase B (2026-12-17, uncommitted, tests/docs/data only under a code freeze for the live benchmark): offline fault injection (tests/test_faults_api.py, _garbage.py, _files.py, shared tests/fault_fakes.py), 10 live break-point scenarios in campaignforge/evals/scenarios_break/ (not run), docs/PILLAR6_TRACEABILITY.md + tests/test_pillar6_traceability.py; 4 bugs found and left as strict xfails (401 retried by the graph, `--budget inf` passes preflight, `evals run` does not check `--docs`, rejudge crashes on a corrupt state.json), listed under Known gaps.
- Post-benchmark fixes (2026-12-17, uncommitted): the benchmark in docs/BENCHMARK.md ran on 8f4e841 + the uncommitted Pillar 6 code (snapshot outputs\eval1\code_snapshot_pre_fixes.zip), before these fixes. Fixed: `LLMPermanentError`/`LLMAuthError` (400/401/403/404) never retried, `evals run` exit 4 on a rejected key; `--budget` parsed as Decimal, cap `MAX_BUDGET_USD` = 10,000,000 in preflight and RunConfig; studio exit 1 naming the failed stage; `evals run` startup check (docs, index, key presence; exit 2); typed `load_state` (StateError), rejudge and report tolerate a corrupt state.json; CopyChecker blocks uncited absolute/outcome capability claims; missing RAG index stops the studio before any LLM call with the build command; real attempt count in "gave up" reasons. The 4 BUG xfails now pass. Needs a benchmark rerun to measure.
- v3 fix round (2026-12-18, uncommitted, offline only; pipeline frozen after it): banned-topic brand rules (grounding, CopyChecker, critic BANNED_TOPIC), critic/judge shared anchors with a fix cap of 9, CTA anchors + `cta_specificity`, judge-flagged claims blocked (table in docs/PILLAR6_TRACEABILITY.md section d), LLM backoff 2/5/12/30 s with jitter and 4 retries (`LLM_BACKOFF_S`, `LLM_BACKOFF_JITTER`), Instagram/YouTube limits confirmed with source URLs (LinkedIn unconfirmed), request preflight (3-2000 chars/words, language and `--days` notices), $1 budgets without $0 rows, call-count backstop for degraded runs. v3 benchmark (outputs\eval3, outputs\break3) not run yet.
- Not yet done for the Week 1 deliverable: live Cloudflare FLUX backgrounds (credentials not in .env), a live web-research run (ddgs), README demo section, 5-minute video, GitHub push (repo jagadishkeertana/CampaignForge-AI-).
- Leftovers to delete: `campaignforge/pillar3_update/`, `campaignforge/review.py.bak`, `probe_embed.py` (gitignored). Sample product "Zentrova" collides with a real company name; consider renaming.

## How to work with me
- Act as a senior AI engineer and mentor: explain the concept, why it is needed, the architecture and alternatives (with pros and cons) before writing code.
- One step at a time; wait for my confirmation before the next. Ask, with pros and cons, when my input is needed.
- Give complete runnable files, Windows CMD commands with expected output, tests for edge cases, and an honest status: implemented vs partial vs placeholder vs pending.
