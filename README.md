# CampaignForge AI

Turns one request into campaign copy, banners, a budget schedule and a queue of posts that
wait for your approval.

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env
python -m campaignforge.rag.sample_docs
python -m campaignforge.rag.cli ingest
python -m campaignforge.run_campaign "Launch a 2-week lead-gen campaign for Zentrova Flow"
python -m campaignforge.run_campaign --provider anthropic "Launch a 2-week lead-gen campaign for Zentrova Flow"
python -m campaignforge.review
```

Zentrova Flow is a fictional sample product. See [docs/RAG.md](docs/RAG.md) for brand
documents, citations and claim rules. Tests: `python -m pytest -q`.

## LLM providers

`DEFAULT_PROVIDER` in `.env` picks the model that writes the campaign: `gemini`
(`GEMINI_MODEL`) or `anthropic` for Claude (`ANTHROPIC_MODEL`, default `claude-sonnet-5-5`).
`--provider` overrides it for one run. Put the Claude key in `ANTHROPIC_API_KEY`
(`CLAUDE_API_KEY` also works). Embeddings for brand RAG always use Gemini.

## Brand memory (Pillar 4)

Saved brand rules (`python -m campaignforge.memory add "Never use emojis on LinkedIn"`) apply
to every later run and override the brand PDFs; `--session NAME` keeps a conversation's
context across runs. See [docs/MEMORY.md](docs/MEMORY.md).

