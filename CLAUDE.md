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
- Tests: `python -m pytest -q` (723 passing on 2026-12-16). Run them after every change; report only what you observed.
- `.env.example` and `requirements.txt` use CRLF line endings; other files use LF.
- Only a free Gemini key is funded. `DEFAULT_PROVIDER=gemini`, model `gemini-3.5-flash-lite`. The Claude provider is built and offline-tested but the Console account has no API credits.

## Map
- `campaignforge/llm/`: provider wrappers (Gemini, Claude), retries, cost tracking, tool turns, `factory.py` (provider switch).
- `campaignforge/schemas/blueprint.py`: `CampaignBlueprint`, `PLATFORM_SPECS` (1080x1080, 1200x628, 1280x720).
- `campaignforge/tools/`: banner (Pillow; placeholder or Cloudflare FLUX), budget (deterministic, integer cents), search (ddgs), publisher (SQLite queue, approval required).
- `campaignforge/orchestrator.py`, `campaign_agent.py`, `run_campaign.py`: one prompt -> campaign kit in `outputs/`.
- `campaignforge/rag/`: ingest (sentence chunker, header removal), BM25 + FAISS + RRF (`store.py`), facts and claim gate (`facts.py`, `screen.py`, `pipeline.py`), `evaluate.py`, `sample_corpus.py`.
- `campaignforge/memory/`: long-term brand rules (SQLite), short-term session memory, rule parser. `campaignforge/revise.py`: targeted multi-turn edits.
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
```

## Status (2026-12-16)
- Pillars 1-4 built and tested. Live-verified: Gemini runs, RAG eval (hybrid hit@1 0.93, recall@5 1.00), memory across sessions, revise.
- Copy gate decision made: Option C (cited-claim copy). Steps 1-2 committed as d5bad6c (checker, `rag/cited_copy.py`) and d79626c (wired into pipeline and revise, `--copy-mode`). RAG.md and MEMORY.md updates deferred to the Friday docs step.
- Week 2 started from `docs/WEEK2_PLAN.md` (deadline Fri 2026-12-18).
- Not yet done for the Week 1 deliverable: live Cloudflare FLUX backgrounds (credentials not in .env), a live web-research run (ddgs), README demo section, 5-minute video, GitHub push (repo jagadishkeertana/CampaignForge-AI-).
- Leftovers to delete: `campaignforge/pillar3_update/`, `campaignforge/review.py.bak`, `probe_embed.py` (gitignored). Sample product "Zentrova" collides with a real company name; consider renaming.

## How to work with me
- Act as a senior AI engineer and mentor: explain the concept, why it is needed, the architecture and alternatives (with pros and cons) before writing code.
- One step at a time; wait for my confirmation before the next. Ask, with pros and cons, when my input is needed.
- Give complete runnable files, Windows CMD commands with expected output, tests for edge cases, and an honest status: implemented vs partial vs placeholder vs pending.
