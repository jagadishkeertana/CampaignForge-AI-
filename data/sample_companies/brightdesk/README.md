# BrightDesk: FICTIONAL SAMPLE DATA

Everything in this folder is invented for testing: the company, the product, its facts, its price and its logo.
It describes no real business. Do not publish it.

It is the second company for checking that company workspaces stay separate. It differs from the first sample
company (Zentrova Flow) on purpose:

| | BrightDesk | Zentrova Flow |
| --- | --- | --- |
| Product | desk booking for hybrid offices | workflow automation |
| Price | 6 US dollars per desk per month | 49 US dollars per user per month |
| Free trial | 30 days | 14 days |
| Colours | `#14532D`, `#F59E0B` | `#0F172A`, `#3B82F6` |
| Call to action | Book a call | Book a demo |
| Instagram hashtags | at most 3 | at most 5 |

| File | Type for `add-doc` |
| --- | --- |
| `brightdesk_fact_sheet.pdf` | `facts` |
| `brightdesk_style_guide.pdf` | `brand` |
| `brightdesk_playbook.pdf` | `playbook` |
| `logo.png` | `set-logo` |
| `allowed_words.txt` | `set-words` |

The style guide bans the word "cubicle". Banned words are enforced from brand memory, not from PDFs, so save it as a
rule too (last command below).

`allowed_words.txt` holds ordinary words from this field ("office", "desk"), which copy may use without a citation.
It leaves out "reserve", "floor" and "room": they describe what the product does, so only a cited line may use them.

From the project folder, in Windows CMD:

```cmd
python -m campaignforge.company create BrightDesk
python -m campaignforge.company add-doc brightdesk data\sample_companies\brightdesk\brightdesk_fact_sheet.pdf --type facts
python -m campaignforge.company add-doc brightdesk data\sample_companies\brightdesk\brightdesk_style_guide.pdf --type brand
python -m campaignforge.company add-doc brightdesk data\sample_companies\brightdesk\brightdesk_playbook.pdf --type playbook
python -m campaignforge.company set-logo brightdesk data\sample_companies\brightdesk\logo.png
python -m campaignforge.company set-words brightdesk data\sample_companies\brightdesk\allowed_words.txt
python -m campaignforge.company ingest brightdesk
python -m campaignforge.memory --db outputs\companies\brightdesk\brand_memory.db add "Never use the word 'cubicle'"
```

Only `ingest` calls an outside service (Gemini embeddings). `scripts\make_brightdesk.py` writes the PDFs and the logo
again.
