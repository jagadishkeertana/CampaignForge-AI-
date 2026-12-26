# CampaignForge AI

## 1. What it does

One prompt in, a reviewed campaign kit out:

> Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube

- **Research**: competitors, audience pain points and platform trends, each with its source link.
- **Cited copy**: a LinkedIn post, an Instagram carousel and a YouTube script. Every product line cites
  a brand document (`[Doc Name, Page X]`) and is checked against it. The writer is asked for:

  | Platform | Length asked for |
  | --- | --- |
  | LinkedIn | 100-150 words: a point of view (the headline), 4 body sentences of 15-22 words that develop one argument, 2-3 claims citing different facts |
  | Instagram | 3-4 body lines of 6-12 words and 1-2 claims, at most 7 slides with cover and call to action |
  | YouTube | 55-75 spoken words in 30 seconds |

- **Banners**: one per platform size, with a FLUX background (or an offline placeholder), headline, CTA
  and logo watermark.
- **Budget schedule**: day-by-day spend that adds up to the budget exactly.
- **Approval queue**: posts that pass the critic wait for a person. Publishing is a local mock outbox.

Zentrova Flow is a fictional sample product.

![CampaignForge review screen](docs/images/campaignforge-review.png)

## 2. Architecture

```mermaid
flowchart TD
    UI["Streamlit / Proof Desk"] --> API["FastAPI"]
    CLI["Studio CLI"] --> DIR
    API --> DIR

    subgraph STUDIO["LangGraph studio (Week 2)"]
        DIR{{"Creative Director<br/>supervisor"}}
        WRI["Copy & Scriptwriter"]
        RES["Market & Trend Researcher"]
        DES["Visual Designer"]
        QA["Strategist & QA<br/>schedule + critic"]
        KIT["Assemble kit"]
        DIR <--> WRI
        DIR <--> RES
        DIR <--> DES
        DIR <--> QA
        QA -. "score under 8/10: revise,<br/>up to the round limit" .-> DIR
        DIR --> KIT
    end

    RAG[("Brand RAG<br/>BM25 + FAISS, fused with RRF")] --> WRI
    RAG -- "category, product-name filter" --> RES
    MEM[("Brand memory<br/>SQLite")] --> WRI
    MEM --> QA
    RES --> SEARCH["Search tool<br/>Tavily, then DuckDuckGo"]
    DES --> BANNER["Banner tool<br/>FLUX or placeholder + Pillow"]
    QA --> BUDGET["Budget tool<br/>deterministic, whole cents"]
    KIT --> QUEUE["Publish queue<br/>human approval"]
```

The Creative Director is plain code (`decide()` in `campaignforge/studio/graph.py`): it picks the next
worker from typed shared state. The researcher runs once, before the writer (see "How research shapes the
copy" in section 4). The critic combines hard checks in code with one LLM rubric call. An asset under 8/10 goes back to
the writer; one that still fails after the last round is marked for human review and is not queued.

| Part | Modules | Rule |
| --- | --- | --- |
| Week 1 | `llm/`, `schemas/`, `tools/`, `rag/`, `memory/`, `orchestrator.py`, `campaign_agent.py`, `run_campaign.py`, `revise.py`, `review.py` | Official SDKs only: no LangChain, LangGraph or LlamaIndex |
| Week 2 | `studio/` (LangGraph), `evals/`, `api/` (FastAPI), and `ui/` (Streamlit and Proof Desk) | Only `studio/` may import LangGraph |

Modules are under `campaignforge/`, except `ui/`. `tests/test_week1_boundary.py` enforces the import rule.
More detail: [docs/RAG.md](docs/RAG.md) and [docs/MEMORY.md](docs/MEMORY.md).

## 3. Setup

Commands are for Windows CMD with Python 3.11.

**Install**

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env
```

| Key in `.env` | Needed? |
| --- | --- |
| `GEMINI_API_KEY` | **Required**: writes the copy by default, and always makes the RAG embeddings |
| `ANTHROPIC_API_KEY` | Optional: only for `--provider anthropic` |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Optional: only for FLUX banners |
| `TAVILY_API_KEY` | Optional: without it, research uses DuckDuckGo only |
| `OPENAI_API_KEY` | Not used yet |

**Build the brand index** from the PDFs in `data/brand_docs` (calls Gemini for embeddings):

```cmd
python -m campaignforge.rag.cli ingest
```

**See streaming.** This prints one answer from the configured provider token by token, then its time to
first token, total latency and token counts. Campaign runs do not show tokens as they arrive: their replies
are JSON that must be checked before anything is shown.

```cmd
python -m campaignforge.demo_stream "Write a two-sentence LinkedIn post about calmer operations."
```

**Run from the command line**, then review the queued posts:

```cmd
python -m campaignforge.studio run --output-dir outputs\demo "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
python -m campaignforge.review --output-dir outputs\demo
```

**Change a finished run.** Only what you name is rewritten; the critic scores it again and `kit.zip` is
rebuilt. Name the run by its session, if you started it with `--session NAME`, or by its folder, which also
works for runs started from the API or a UI:

```cmd
python -m campaignforge.studio revise --session NAME "Make the LinkedIn tone more executive"
python -m campaignforge.studio revise --output-dir outputs\demo "Make the LinkedIn tone more executive"
```

Later changes remember earlier ones. Hashtags and cited facts are kept unless you ask to remove them.

Add `--images flux` for FLUX banners or `--no-research` to skip the web. The Week 1 pipeline is
`python -m campaignforge.run_campaign "..."`.

**Company workspaces.** Any company can have campaigns from its own PDFs only. Each one has its own documents,
index, brand rules, logo, sessions and runs in `outputs\companies\ID`; `outputs\app.db` (SQLite) lists the
companies, documents and campaigns. Without `--company`, every command works as before.

```cmd
python -m campaignforge.company create "Acme Tools"
python -m campaignforge.company add-doc acme-tools C:\docs\datasheet.pdf --type facts
python -m campaignforge.company add-doc acme-tools C:\docs\style.pdf --type brand
python -m campaignforge.company set-logo acme-tools C:\docs\logo.png
python -m campaignforge.company set-words acme-tools C:\docs\words.txt
python -m campaignforge.company ingest acme-tools
python -m campaignforge.studio run --company acme-tools --session launch "Launch a 2-week lead-gen campaign for Acme Tools on LinkedIn"
python -m campaignforge.studio revise --company acme-tools --session launch "Make the LinkedIn tone more executive"
```

- `list`, `docs ID` and `remove-doc ID DOC` show and remove. `ingest` calls Gemini for embeddings; run it again after
  adding or removing a document. A run stops before any LLM call when there are no documents or when their hashes
  differ from the ones the index was built from.
- `--type` is `facts` (the only source of product claims), `brand`, `playbook` or `other`. It overrides the
  file-name rules.
- Only PDFs with real text, up to 20 MB, are accepted. Scanned PDFs are refused: there is no OCR.
- Nothing falls back to the sample brand. No facts means no product claims and a warning, no logo means no
  watermark, and no brand colour means a neutral slate and a warning.
- Add a brand rule with `python -m campaignforge.memory --db outputs\companies\ID\brand_memory.db add "..."`. To
  let copy use ordinary words from the company's field, such as "office", run
  `python -m campaignforge.company set-words ID FILE` with a text file of words. It replaces the earlier list and
  needs no `ingest`. Product names are refused, and claim words such as "free" still need a cited fact.
- The audience is planned from the product description in the company's own documents: a sentence such as
  "BrightDesk is a desk booking product for hybrid offices." in a `facts` document. Without one, the run warns.
  A persona or industry that uses a word from the documents is replaced by a neutral one unless that word is allowed.
- `data\sample_companies\brightdesk` is a fictional second company, with the commands to add it, for checking that
  companies stay separate.
- `python -m campaignforge.company migrate` copies `data\brand_docs`, its logo and its index into a company called
  `zentrova`. The originals stay as they are, and saved brand rules are not copied.

**Research searches.** With a Tavily key, a run makes one search for competitors, one for audience pain
points and one trends search per platform: 5 basic searches (5 credits) for three platforms. A search that
finds nothing is retried once, with at most 3 retries per run, so the most is 8. The run prints the number of
Tavily requests sent, and `copy_deck.md` lists each search. On 2026-12-23/24, four logged runs sent 20 Tavily
requests and Tavily's usage rose by 20 (79 to 99); its usage figure updates several minutes late.

**How research shapes the copy.** In the studio, the writer gets a few short research lines as background:
audience pain points, platform trends and hashtags. Code (`studio/findings.py`) picks them and leaves out the
Competitors section, links, statistics, company names, text that reads like an instruction, anything about our own
product, topics and words that brand memory bans, and requested features no brand document supports. The lines are
labelled as untrusted and are never a source of product facts: every product claim still needs a brand citation.
`critique_report.json` lists the exact lines behind each piece of copy (`research_findings_given`). What was left
out is listed in `grounding_report.json` and counted in `copy_deck.md`. With `--no-research`, or when the
search fails, the writer gets no research text. The Week 1 pipeline still researches after writing.

**Reading `schedule.csv`.** The file has a row for every platform and day. Its `post` column is the planned
posting cadence; `queue_status` says what the publish queue really holds (at most 3 posts per platform, unless
you change `--max-posts`):

| `queue_status` | Meaning |
| --- | --- |
| `queued` | A post is in the queue and still needs your approval |
| `held` | The post needs review and cannot be approved yet |
| `planned` | A post day with nothing in the queue: write or schedule that post yourself |
| `empty` | No post that day; the budget still runs |

**Run the API and a UI**. For FLUX banners here, set `CAMPAIGNFORGE_IMAGES=flux` in `.env`.

```cmd
python -m uvicorn ui.server:app --port 8000
```

This serves the API and Proof Desk at http://localhost:8000. Start it as one process (no `--workers`), and one
per `outputs` folder. For Streamlit, leave it running and open a second terminal:

```cmd
.venv\Scripts\activate
python -m streamlit run ui\streamlit_app.py
```

**Companies in the browser.** In Proof Desk, open **Companies**, add one, then on its page:

1. Add its PDFs, each with a type (product facts, brand guide, playbook or other). Product claims can only come from
   product facts. A PDF must hold real text; a scan is refused.
2. Add a logo (PNG or JPEG) and a text file of allowed words, if you want them.
3. Press **Build the index**. The page shows the progress. This calls Gemini, and is needed again after a
   document is added or removed; until then the page says that the index is out of date.
4. Press **New campaign**. The company chosen at the top of the page is part of the address (`#/co/ID/`), so two
   tabs can show two companies.

Streamlit has the same company list for starting and reading campaigns; uploads are in Proof Desk only. Brand
rules, revisions and approving posts are still command line only. Without a company, both work as before.

**API.** `http://localhost:8000/docs` lists every endpoint. The ones for companies and saved campaigns:

| Endpoint | What it does |
| --- | --- |
| `GET /companies`, `POST /companies` | List the companies; create one from `{"name": "Acme Tools"}` |
| `GET /companies/ID` | Its documents, logo, allowed words, and the state and progress of its index |
| `POST /companies/ID/documents` | Upload a PDF (form fields `file` and `type`) |
| `GET`, `DELETE /companies/ID/documents/N` | Open or remove a document |
| `GET`, `POST /companies/ID/logo` | Read or replace the logo |
| `POST /companies/ID/allowed-words` | Replace the allowed words with a text file |
| `POST /companies/ID/ingest` | Build the index in the background |
| `POST /campaigns` | Takes an optional `"company": "ID"` |
| `GET /campaigns?company=ID` | The company's campaigns, newest first; without `company`, those of the default documents |

One campaign or index build runs at a time; a second one gets 409. Campaigns are listed in `outputs\app.db`, so they
are still there after a restart. One that was running when the API stopped is marked interrupted.

**No login.** Anyone who can reach the server can read, change and run every company, so it is for a demo or
internal use only. Keep it on your own computer, as the commands here do. Requests sent by pages of other
websites are refused, which is not a replacement for a login.

**Docker** (API and Proof Desk on port 8000, Streamlit on port 8501, both open to this computer only). First stop anything using port 8501 or 8000, such
as the two commands above, and build the brand index, because `outputs\` is mounted into the container.

```cmd
docker compose up --build
```

Keys are read from `.env` at run time and are not copied into the image. The companies, their documents and
`app.db` are in the mounted `outputs\` too. Do not run the API outside Docker on the same folder at the same time.

## 4. Evaluation

"Single-shot" is one pass with no revision. "Loop" lets the critic send weak assets back. Runs use Gemini
`gemini-3.5-flash-lite` as writer, critic and judge.

### Main benchmark: v3 (180 runs)

30 scenarios x 2 modes x 3 repeats, so 90 runs per mode. Source for every number in this section:
[docs/BENCHMARK.md](docs/BENCHMARK.md).

| Metric | Single-shot | Loop |
| --- | --- | --- |
| Spec accuracy | 100% (99%-100%) | 100% |
| Brand compliance | 100% (99%-100%) | 100% |
| Trap pass rate (n=42 per mode) | 100% | 100% |
| All deterministic checks pass | 99% | 100% |
| Critic pass rate (assets) | 66% | 94% |
| Needs-review assets per run | 0.84 | 0.17 |
| Judge score /10 | 7.72 | 7.74 |
| Hallucinated claims per run (judge) | 0.00 | 0.00 |
| CTA specificity | 0% | 0% |
| LLM calls per campaign | 4.39 | 6.36 |
| Cost per campaign | $0.00587 | $0.00847 |
| Latency p50 | 18s | 24s |

**The loop satisfies the critic, but the independent judge saw no gain.** In the 42 pairs where the loop
revised something, its judge effect was -0.06 points. Of 70 revised assets, 55 went from fail to pass on the
critic's own scale.

v3 also exposed two faults: every CTA was generic, and the schedule ignored requests such as "put most of
the budget into YouTube". Phases B and C fixed these.

### After the Phase B/C fixes: v4 check (n=1 per mode)

10 scenarios, **one run per scenario and mode**. This shows whether the fixes work; it is too small to
compare the two modes. Sources: v3 from [docs/BENCHMARK.md](docs/BENCHMARK.md), v4 from
[docs/BENCHMARK_v4.md](docs/BENCHMARK_v4.md), and the budget row from
`python scripts\check_split.py outputs\v3` and `outputs\v4check`.

| Metric | v3 single | v4 single | v3 loop | v4 loop |
| --- | --- | --- | --- | --- |
| Runs counted | 90 | 10 | 90 | 9 |
| CTA specificity | 0% | 100% | 0% | 100% |
| Budget follows the request | 0/6 | 2/2 | 0/6 | 2/2 |
| Critic pass rate (assets) | 66% | 82% | 94% | 96% |
| Needs-review assets per run | 0.84 | 0.50 | 0.17 | 0.11 |
| All deterministic checks pass | 99% | 100% | 100% | 100% |

- Across both modes, budget following went from 0/12 to 4/4 runs.
- One v4 loop run (`trap-voice-cloning`) was degraded and is left out of the averages, hence 9 runs.
- **Do not compare judge scores between v3 and v4.** The CTA anchor in the rubric changed, so the scale
  changed. The critic shares that anchor and v4 has fewer scenarios, so read the critic rows with care too.
  CTA specificity and budget following are measured by code.
- **v4 was run before the current copy length targets** (LinkedIn 100-150 words, Instagram 3-4 body lines,
  the extra LinkedIn attempt and the new script timing). No benchmark has measured them yet.

### Break points

Single-shot, one counted run per input. All 10 behaved as expected. Sources:
[docs/BREAKPOINTS.md](docs/BREAKPOINTS.md), and `results.jsonl` and each `schedule.csv` in `outputs\break3`.

| Input | Result |
| --- | --- |
| Only the word "campaign" | Refused before any LLM call: request too short |
| Only TikTok and Facebook | Refused before any LLM call: platforms not supported |
| $1 budget | Schedule adds up to $1.00 |
| $10,000,000 budget | Schedule adds up to $10,000,000.00 |
| $1,234.567 budget | Rounded once; schedule adds up to $1,234.57 |
| 1 day | 1-day schedule |
| 90 days | 90-day schedule |
| Request says 2 weeks, option says 30 days | The option wins: 30-day schedule |
| Request in Hindi | Finished, all checks pass |
| Very long request (`brk-request-2000`) | Finished, all checks pass |

The $1,234.567 and 90-day runs were degraded by temporary model errors on the first attempt. The table
shows their second attempt; both attempts produced an exact schedule.

`outputs\` is not in Git, so the raw runs are only on the machine that made them.

## 5. How budgets are split

The code decides the split and does the arithmetic (`campaignforge/tools/budget.py`):

1. **The request gives percentages**: they are used as given.
2. **The request says "most to X"**: the model quotes the words that say so, and code checks that the quote
   really is in the request. Patterns in code also catch common phrasings. The blueprint's split is then used
   if X has the largest share in it; otherwise X gets an assumed majority, labelled as assumed.
3. **The request says nothing about the split**: money is shared by cost per lead, from a benchmark snapshot
   dated 2026-12-11. YouTube has no published cost per lead in it, so it gets a 10% test share.

If no amount or length is given, code uses **$5,000** and **14 days** and lists both as assumptions. An
amount entered in the form or on the command line wins over the request, with a warning if they differ.
Click and lead figures are estimates, not results.

## 6. Honest limits

- **Same model family throughout.** The writer, critic and judge are all Gemini, so they may share blind
  spots. Read judge scores next to the deterministic checks.
- **Banner quality is not measured.** Benchmark banners use placeholder backgrounds.
- **The main benchmark predates the latest fixes.** Phase B/C came after v3, and v4 is n=1 per mode.
- **The loop does not rescue every asset.** In `tb-realloc-linkedin` (v4 loop), YouTube's description fell
  back to the template "See what fits your team." and the score stayed at 7 after 2 rounds
  (`outputs\v4check`, [docs/BENCHMARK_v4.md](docs/BENCHMARK_v4.md)).
- **Duplicate checks match exact text only**, ignoring case and punctuation. The same run has "Where does
  work get stuck in your department?" on LinkedIn and "Where does work get lost in your department?" on YouTube.
- **"Most to X" has no exact meaning.** The model chooses the share: `mp-youtube-heavy` gave YouTube 80% in
  one v4 run and 70% in the other (`scripts\check_split.py outputs\v4check`).
- **Competitor research is checked against its source, not against reality.** Code confirms that the source
  names the company and the category, not that the source is right.
- **A research section can be empty.** A bullet is kept only if a search result supports it. When none does,
  the section says "No reliable results found." and the run warns why.
- **Company names in research are found by rules.** Code drops every name from the Competitors section, plus words
  that look like a company name (a capital inside a sentence, an inner capital, a web address). A company that is in
  lower case, or only in a hashtag, or that opens a sentence can reach the writer if it was not among the
  competitors. Some harmless lines are dropped too.
- **The effect of research on copy quality is not measured.** The benchmarks ran before this change.
- **Copy can still come out short.** The lengths are targets for the writer, not guarantees, and the claim
  checks remove lines. Below 45 spoken words (YouTube), 80 words (LinkedIn) or 3 body lines (Instagram) the
  writer gets one extra attempt per platform, used only if it is longer and no worse. The benchmarks ran before
  the Instagram attempt was added, so they measure neither its copy nor its extra LLM call. It is skipped when a revise asks for shorter
  copy. A 30-second script can still have silent gaps, and a LinkedIn post can stay under 100 words.
- **Script times are whole seconds at an assumed 2.5 words per second.** A script close to 75 words may not
  fit once every part is rounded up; the critic then names the part that is too long, as advice.
- **Each run has its own publish queue.** It is `publish_queue.db` in the run's folder, for a company too. A queue
  holds one post per platform and time, but only within that run: two campaigns of the same company can be
  scheduled for the same slot and nothing warns you. Review each run with its own `--output-dir`.
- **There is no login.** Everyone who can reach the API or a UI can use every company: demo or internal use only.
- **A crashed command-line run stays "running" in the campaign list.** The API marks only its own campaigns as
  interrupted when it starts, because a command-line run may still be going.
- **One API process per `outputs` folder.** A second one marks the first one's running jobs as interrupted.
- **The command line does not wait for the API.** It ignores the one-job limit, so do not run or change a company
  from the command line while the API works on it.
- **If `app.db` cannot be written when a job ends, no other job can start** until the API is restarted. The
  campaign says so.
- **The CLI records only company runs in `app.db`; default CLI runs don't appear in the campaign list.** Runs made
  before the list existed don't either; their files are still in their folders.
- **Without `--company`, fallback calls to action assume a workflow product**, such as "Book a workflow demo". With
  `--company` the call to action names something from its own post ("Book a call about desk booking") when code
  finds a clear topic there, using the company's allowed words, and the checks accept it. Otherwise it stays general
  ("Book a call about your team"). The critic's prompt still shows workflow examples.
- **Gemini 503s lower quality.** After its retries, the run finishes with template copy or without the
  rejected lines, and says so in a warning.

## 7. Tests

```cmd
python -m pytest -q
```

**2822 tests passed on 2026-12-27** on Windows: every test file once, split over 10 parallel pytest processes.

All tests run offline with fakes: no keys, no network, no cost. The traceability documents map each
requirement to its code and tests: [Pillar 5](docs/PILLAR5_TRACEABILITY.md),
[Pillar 6](docs/PILLAR6_TRACEABILITY.md) and [Pillar 7](docs/PILLAR7_TRACEABILITY.md).
