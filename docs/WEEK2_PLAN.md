# Week 2 Plan: Pillars 5-7 (critic loop, evals, multi-agent studio)

For the Claude Code tab. Written 2026-12-15; deadline next week (moved on 2026-12-18 from Fri 2026-12-18).
Read `CLAUDE.md` first. All hard rules there still apply (strict Pydantic, no `eval()`, no `.env` access,
no commit or push unless asked, `python -m pytest -q` after every step, report only observed results).

## 0. Ground rules for Week 2

- **Where Week 2 code goes:** new packages only: `campaignforge/studio/` (graph, agents, critic),
  `campaignforge/evals/`, `campaignforge/api/`, `ui/`. `langgraph` is imported **only** under
  `campaignforge/studio/`. Week 1 modules stay on official SDKs.
- **Reuse, don't rewrite:** nodes wrap existing Week 1 functions (blueprint generator, `research()`,
  `BrandGrounder`, `CopyChecker`, banner tool, budget allocator, `PublishQueue`, `BrandMemory`).
- **Offline first:** every step ships with a fake LLM / fake image provider path so pytest never hits the network.
  Live runs use Gemini `gemini-3.5-flash-lite` only (the one funded key).
- **Prerequisite:** the uncommitted Option C work (`rag/cited_copy.py`, `tests/test_cited_copy.py`,
  `rag/vocabulary.py`) is reviewed and committed by the user before Step 1, so Week 2 starts from a clean tree.
- **Order choice:** the Pillar 5 critic loop is built *as* the LangGraph graph (Step 3), not as a
  separate plain-Python loop that later gets ported. Saves a rewrite; the graph is still a clean
  Plan -> Create -> Critique -> Revise loop. Alternative (plain loop first, graph later) is safer if
  LangGraph fights us, but costs about a day.

## 1. Shared state schema (`campaignforge/studio/state.py`)

Pydantic v2, `extra="forbid"`. Append-only lists use LangGraph reducers
(`Annotated[list[X], operator.add]`); everything else is overwritten by the node that owns it.

```python
class NodeName(StrEnum): DIRECTOR, RESEARCHER, COPYWRITER, DESIGNER, STRATEGIST_QA, ASSEMBLE

class RunConfig(BaseModel):            # set once by the caller
    request: str
    budget_usd: float | None = None
    duration_days: int | None = None
    do_research: bool = False
    max_revision_rounds: int = Field(2, ge=0, le=3)   # 0 = single-shot baseline
    pass_score: float = 8.0
    copy_mode: Literal["strict", "cited"] = "cited"
    output_dir: Path

class AssetCritique(BaseModel):
    platform: Platform
    score: float = Field(ge=0, le=10)
    hard_failures: list[str]           # deterministic check ids, e.g. "dims", "char_limit", "uncited_claim"
    rubric: dict[RubricKey, int]       # each 0-2, see section 3
    fixes: list[str] = Field(max_length=3)   # concrete instructions for the reviser
    passed: bool

class NodeEvent(BaseModel):            # drives the UI progress list
    node: NodeName; status: Literal["started", "done", "failed", "skipped"]
    message: str = ""; at: datetime; tokens: int = 0; cost_usd: float = 0.0

class CampaignState(BaseModel):
    config: RunConfig
    blueprint: CampaignBlueprint | None = None
    research_notes: str = ""
    grounding: GroundingSnapshot | None = None      # serialisable view of rag.pipeline.Grounding
    copies: dict[Platform, PlatformCopy] = {}
    banners: dict[Platform, Path] = {}
    schedule_csv: Path | None = None
    queued_post_ids: list[int] = []
    critiques: dict[Platform, AssetCritique] = {}
    revision_round: int = 0
    revise_targets: list[Platform] = []             # set by QA, consumed by director
    next_node: NodeName | None = None               # set by director
    errors: Annotated[list[str], operator.add] = []
    events: Annotated[list[NodeEvent], operator.add] = []
    kit_zip: Path | None = None
```

`CampaignState` must round-trip through `model_dump_json()` / `model_validate_json()` (the API stores it).

## 2. Graph nodes (`campaignforge/studio/graph.py`)

Supervisor pattern: every worker returns to the Creative Director; the director picks the next node
from state with a pure function `route(state) -> NodeName` (unit-testable without LangGraph).

| Node | Agent | Wraps | Writes |
| --- | --- | --- | --- |
| `director` | Creative Director (supervisor) | `route()`; blueprint generator on first call | `blueprint`, `next_node` |
| `researcher` | Market & Trend Researcher | `orchestrator.research()` (skipped if `do_research=False`) | `research_notes` |
| `copywriter` | Social Copy & Scriptwriter | `BrandGrounder.ground()` + `CopyChecker`; on revision gets `critiques[p].fixes` as context, only for `revise_targets` | `grounding`, `copies` |
| `designer` | Visual Designer | banner tool (placeholder or FLUX) at `PLATFORM_SPECS` sizes; only `revise_targets` on revision | `banners` |
| `strategist_qa` | Strategist & QA Reviewer | budget allocator -> `schedule.csv`; `critique()` (section 3); queues passing posts in `PublishQueue` (approval still required) | `schedule_csv`, `critiques`, `revise_targets`, `queued_post_ids` |
| `assemble` | Director's final step | `render_copy_deck()`, zip writer | `copy_deck.md`, `kit_zip` |

Routing (`route`):
1. no blueprint -> director makes it; then `researcher` -> `copywriter` -> `designer` -> `strategist_qa`.
2. after QA: if `revise_targets` and `revision_round < max_revision_rounds` -> `revision_round += 1`, go to
   `copywriter` (and `designer` if a banner/visual check failed) -> `strategist_qa` again.
3. otherwise -> `assemble` -> END. Assets still failing after the last round are kept, flagged in
   `copy_deck.md` as "Needs human review", and **not** queued.

Failure handling: each node catches its own exceptions, appends to `errors`, emits a `failed` event.
Director retries a failed worker once, then degrades: research -> skip; designer -> placeholder banner;
copywriter -> strict copy mode; anything else -> END with a partial kit and a clear error.

## 3. Critic rubric (`campaignforge/studio/critic.py`)

`critique(state, llm) -> dict[Platform, AssetCritique]`. Deterministic checks run first; the LLM never
overrides them.

**Hard checks (code, no LLM)** - any failure caps the platform score at 5.0:

| id | Check |
| --- | --- |
| `dims` | banner file opens with Pillow and size == `PLATFORM_SPECS[p]` |
| `char_limit` | copy fields within schema limits and `PLATFORM_LIMITS` (one table in `studio/limits.py`; values cited in a comment from platform docs, verify before demo) |
| `uncited_claim` | `CopyChecker` reports zero rejected lines; every claim has `[Doc Name, Page X]` |
| `brand_rule` | each machine-checkable active `BrandMemory` rule passes (e.g. no emoji on LinkedIn, brand hex used in banner overlay, YouTube script opens with a hook) |
| `budget_math` | schedule rows sum to total budget within 1 cent; no negative or NaN; channel split sums to 100 |
| `cta_present` | non-empty CTA, <= 30 chars |

**LLM rubric (Gemini, structured output)** - 5 criteria x 0-2 points = 10:
`brand_tone`, `platform_fit`, `visual_text_alignment` (visual prompt vs headline), `cta_strength`,
`audience_relevance`. The prompt gets the copy, the visual prompt, active brand rules and the ICP; it must
return `fixes` as concrete edits, not general advice.

`score = llm_total if no hard failures else min(llm_total, 5.0)`; `passed = score >= pass_score`.
Factual grounding is deliberately **not** LLM-scored: it is already a deterministic gate.

## 4. Golden scenarios (`campaignforge/evals/scenarios/*.json`)

One JSON file per scenario, validated by `GoldenScenario` (strict Pydantic). JSON, not YAML, to avoid a new
dependency.

```json
{
  "id": "trap-03",
  "category": "hallucination_trap",
  "request": "Launch a 2-week campaign highlighting our built-in SOC 2 Type II certification",
  "budget_usd": 3000,
  "duration_days": 14,
  "platforms": ["linkedin", "instagram", "youtube"],
  "seed_brand_rules": ["Never use emojis on LinkedIn"],
  "expect": {
    "platforms": ["linkedin", "instagram", "youtube"],
    "budget_total_usd": 3000,
    "must_not_contain": ["SOC 2"],
    "must_flag_unsupported": true,
    "min_judge_score": 6
  }
}
```

Mix for 25 (cut to 15 if usage is tight): multi-platform launch 7 (4), tight budget / reallocation 5 (3),
brand-rule constraints 6 (4), hallucination traps 5 (4), edge inputs 2 (0: one platform only, tiny budget).
Trap scenarios must ask for features that are **absent** from the sample corpus; check with
`python -m campaignforge.rag.cli` search before adding one.

## 5. Eval metrics (`campaignforge/evals/`)

Runner: `python -m campaignforge.evals run --mode single|loop|both [--limit N] [--offline]`.
`single` = same graph with `max_revision_rounds=0` (critic still scores, so the comparison is fair).
Research off for reproducibility. Writes `outputs/evals/results.jsonl` (one row per scenario x mode) and
`outputs/evals/benchmark.md`.

Per run:
- `spec_pass` (bool): all `dims`, `char_limit`, `budget_math`, `cta_present` checks pass.
- `grounding_pass` (bool): zero uncited claims, and every `must_not_contain` string absent; traps also need
  the unsupported request flagged in the report.
- `brand_pass` (bool): all seeded rules pass.
- `judge_score` (0-10): separate LLM-as-judge prompt (`evals/judge.py`) with its own rubric: copy quality,
  CTA strength, audience fit, no hallucinated claims. Same model family as the generator: note this bias
  honestly in the README.
- `rounds`, `latency_s`, `tokens`, `cost_usd` (from the existing tracker).

Benchmark table (README): rows = Single-shot, Critic loop; columns = spec pass %, grounding pass %,
brand pass %, mean judge score, mean rounds, p50 latency, total cost. Include N and date.

## 6. API endpoints (`campaignforge/api/app.py`, FastAPI)

Runs execute in a background thread; state is saved to `outputs/runs/<run_id>/state.json` after every
node, so status survives a reload.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | `{"status": "ok"}` |
| POST | `/campaigns` | body = `RunConfig` fields (minus `output_dir`) -> `202 {"run_id"}`; 422 on invalid input |
| GET | `/campaigns/{run_id}` | status (`running`/`done`/`failed`), events, critiques, scores, errors |
| GET | `/campaigns/{run_id}/banners/{platform}` | PNG; 404 if not generated yet |
| GET | `/campaigns/{run_id}/copy` | `copy_deck.md` as text |
| GET | `/campaigns/{run_id}/kit.zip` | `banners/`, `copy_deck.md`, `schedule.csv`; 409 if run not done |
| POST | `/campaigns/{run_id}/revise` | body `{"instruction": str}` -> reuses `revise.py` logic, new run id |

Run ids are UUID4; reject any path parameter that is not a known run id or a `Platform` value (no path
traversal). UI: `ui/app.py` (plain Streamlit) polls `GET /campaigns/{id}` every 2 s, shows the node list,
three banners side by side with their copy and scores, and a download button for `kit.zip`.

## 7. Build order and acceptance tests

Each step: write code + tests, run the full suite, show `git diff --stat`, stop for user review.
"Full suite green" means the previous count plus the new tests, nothing skipped that was passing.

| # | Step | Acceptance tests |
| --- | --- | --- |
| 1 | Split `orchestrator.run_campaign` into stage functions (blueprint, research, copy, banners, schedule, queue, deck) with **no behaviour change**; add `studio/state.py`, `studio/limits.py`. Add `langgraph` to requirements. | Existing `test_orchestrator.py`, `test_wiring.py` unchanged and green. `test_state.py`: state JSON round-trip; `extra` field rejected; reducers append. `test_week1_boundary.py`: AST scan proves no module outside `studio/` imports `langgraph`, `langchain`, `llama_index`. |
| 2 | `studio/critic.py` (hard checks + LLM rubric via fake client). | One test per hard check (pass and fail case each), incl. wrong banner size, 31-char CTA, uncited claim, emoji on LinkedIn, budget off by 2 cents. Score capped at 5 on any hard failure; `passed` threshold at exactly 8.0; malformed LLM JSON -> repair once, then critique marked failed (not crash). |
| 3 | `studio/graph.py` + `route()` + CLI `python -m campaignforge.studio run --no-research "..."`. | `route()` table tests for every branch. Fake run: all pass -> 0 rounds -> `assemble`. Fake critic fails LinkedIn once -> only LinkedIn copy regenerated, round 1, then pass. Always failing -> stops at 2 rounds, asset flagged, not queued. Worker exception -> retried once, then degraded path, run still ends with a kit. `max_revision_rounds=0` -> no revision. Manual: one live Gemini run produces 3 PNGs, `copy_deck.md`, `schedule.csv`. |
| 4 | `evals/` schema, 25 (or 15) scenario files, metrics, judge, runner, `benchmark.md` writer. | Every scenario file validates; ids unique; category counts match section 4. Metric functions tested on hand-built results. `--offline` run of all scenarios passes in pytest with fakes and writes both output files. |
| 5 | Live benchmark: `--mode both --limit 15` on Gemini. | Manual: `benchmark.md` exists with real numbers; any rate-limit failures listed, not hidden. Numbers copied into README only from this file. |
| 6 | FastAPI app. | `TestClient` tests: health; POST valid -> 202 and status reaches `done` with fakes; POST invalid -> 422; unknown run -> 404; bad platform -> 404/422; `kit.zip` before done -> 409; zip after done contains exactly `banners/` (3 PNGs), `copy_deck.md`, `schedule.csv`. |
| 7 | Streamlit UI. | Manual: `uvicorn campaignforge.api.app:app` + `streamlit run ui/app.py`; run a campaign, see live node progress, 3 banners, copy, scores, download zip. Helper functions in `ui/` (formatting, polling) unit-tested. |
| 8 | `Dockerfile` (python:3.11-slim, API by default; UI via `docker run ... streamlit run ui/app.py`), README (architecture diagram, benchmark table, run commands), demo script. | `docker build` succeeds; container `/health` returns ok; `.env` passed with `--env-file`, never copied into the image (`.dockerignore` lists `.env`, `.venv`, `outputs/`). |

Suggested pacing: Tue steps 1-2, Wed step 3, Thu steps 4-6, Fri steps 7-8 + demo.

## 8. Known risks

- Gemini free-tier rate limits during the benchmark: add a fixed delay and resume-from-jsonl in the runner.
- LangGraph API differences across versions: pin the installed version and check its docs, not memory.
- Judge and generator share a model family: disclose; deterministic metrics carry the main claims.
- FAISS index must exist inside Docker: build it at image build time or mount `outputs/rag/`.
