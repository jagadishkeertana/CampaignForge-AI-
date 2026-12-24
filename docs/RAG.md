# Pillar 3: hybrid brand RAG

## Flow

```
request
 -> blueprint (Pillar 1)
 -> retrieve: BM25 + FAISS, fused with Reciprocal Rank Fusion
 -> facts = whole sentences from product documents, verified against their page
 -> brand rules = colours, emoji, hashtag, hook and CTA rules from guideline documents
 -> the LLM (Gemini or Claude) writes questions and calls to action, and picks fact ids
 -> code screens that text, inserts the facts verbatim with [Doc Name, Page X]
    (if the writer picks no facts but the request names the documented product,
     the top verified facts are used and a warning says so)
 -> agent (Pillar 2): budget, banners, queue for approval
 -> copy_deck.md, campaign_blueprint.json, grounding_report.json
```

Citations are review evidence: they stay in `copy_deck.md`, `campaign_blueprint.json` and
`grounding_report.json`, and are removed from the text queued for posting.

Both `--mode agent` and `--mode pipeline` use it. The agent only ever receives verified
copy, and its existing guards reject anything else.

## Commands (Windows CMD, inside the activated .venv)

```cmd
pip install -r requirements.txt
python -m campaignforge.rag.sample_docs
python -m campaignforge.rag.cli chunks
python -m campaignforge.rag.cli ingest
python -m campaignforge.rag.cli search "how long is the free trial"
python -m campaignforge.rag.cli search "how long is the free trial" --top-k 3 --no-wrap
python -m campaignforge.run_campaign --require-rag "Launch a 2-week lead-gen campaign for Zentrova Flow"
type outputs\copy_deck.md
python -m pytest -q
python scripts\demo_rag_offline.py
```

`--docs` and `--rag-index` change the folder and index path. `--require-rag` stops the run
when no facts are available; without it the run continues with copy that makes no product
claims, and says so.

## Settings

`GEMINI_API_KEY` is needed for embeddings even when Claude writes the copy (Anthropic has
no embeddings API, and an index must be searched with the model that built it). Without
it, retrieval falls back to BM25 only and the run says so. Embeddings use
`gemini-embedding-001`, 768 dimensions. On the free tier Google may use the content to
improve its products, so do not index confidential documents.

## Adding or updating PDFs

Copy them into `data\brand_docs\`, then run ingest again. Only new text is embedded. If the
PDFs no longer match the index, claims are switched off until you re-ingest.

The file name decides what a document may be used for:

| Name contains | Used for |
|---|---|
| fact, product, spec, documentation, datasheet, pricing, faq, feature | product claims |
| style, brand, guideline, voice | brand rules |
| playbook, campaign | guidance only |
| roadmap, competitor, comparison, internal, draft, archive, old, or anything else | never claims |

Cited names come from the file name (`product_fact_sheet.pdf` becomes `Product Fact Sheet`).
Keep one product per folder.

## Larger test corpus and retrieval evaluation

```cmd
python -m campaignforge.rag.sample_corpus data\brand_corpus
python -m campaignforge.rag.cli chunks --docs data\brand_corpus
python -m campaignforge.rag.cli --index outputs\rag\corpus.npz ingest --docs data\brand_corpus
python -m campaignforge.rag.cli --index outputs\rag\corpus.npz eval
```

The corpus has 17 fictional files (14 readable PDFs, plus a scanned, a corrupt and a
password-protected one that ingest skips and reports). `eval` scores 15 golden queries
with BM25 alone, vectors alone and hybrid RRF, each with and without the document-type
filter: hit@1, recall@5, MRR, and "leaks" (results from roadmap, competitor or draft
documents). Use `--index` so the corpus does not replace the campaign index.

BM25 uses light suffix stripping ("integrate" matches "integrations"); claim checks do not.
When brand documents disagree (two different preferred CTAs), the first in file order is
used and the conflict is shown as a warning. Saved brand memory overrides both (MEMORY.md).

## Chunking

`chunks` shows every chunk in full, with its citation, without calling any API.

1. Running headers/footers (a line in the top or bottom 2 lines of at least half the pages)
   and bare page numbers are removed. Repeated lines that mark a restriction (confidential,
   internal, draft, roadmap, beta, ...) are kept so those pages still never give claims.
2. PDF line wraps and hyphenation are rejoined; headings and bullets stay separate blocks.
3. Text is split into whole sentences (abbreviations such as e.g., Corp., Jan., U.S. and
   closing quotes are handled; no split before a lowercase word). Only a sentence longer
   than 900 characters is split: at `; : ,` or a dash first, then at a space.
4. Sentences are packed into chunks of up to 900 characters with balanced sizes. A heading
   never ends a chunk, and a new heading starts a new chunk once the current one is half
   full. One sentence of overlap (at most 30% of a chunk) is kept only inside a section.
5. A chunk never crosses a page, so `[Doc Name, Page X]` is exact. A sentence that runs
   onto the next page is split there and is never used as a claim.

Changing the chunker changes chunk ids: run `ingest` again afterwards. Until you do, a
campaign run reports that the PDFs changed and uses no product claims.

## Retrieval

BM25 (written here) and FAISS exact inner product over normalised vectors, fused with
`score = sum(1 / (60 + rank))`. If embedding the query fails, keyword search runs alone and
the run says so.

## Claim safety rules

* A product claim is a verbatim sentence from a product document. The code writes the citation.
* Model-written text must be a question or call to action using only the approved words in
  `campaignforge\rag\vocabulary.py`. To allow an industry word, add it to
  `data\brand_docs\allowed_words.txt`.
* From the first page mentioning roadmap, planned, not included, limitations, internal and
  similar, the rest of that document gives no claims. Put current facts first, or in their own file.
* Pages with footnote marks (`*`) give no claims.
* Campaign name, assumptions and audience fields are replaced or screened the same way.

## Limits

* The checks look at wording, not meaning. **A person must still read every post** before approving.
* Text edited with `campaignforge.review edit` is not re-screened.
* Tables and scanned (image-only) PDFs give no claims. Write facts as sentences or bullets.
* The rules are strict: fair sentences are sometimes withheld. Check "Excluded" in the deck.
* Colour, emoji, hashtag, hook and CTA rules are enforced; other style guidance only influences
  the writer.
* Research notes are web text, marked unverified, and never a source of product facts. The studio writer sees
  only short filtered findings from them (`campaignforge/studio/findings.py`).
