# Pillar 4: two-tier brand memory

## Long-term: saved brand rules (`campaignforge/memory/long_term.py`)

Typed rules in SQLite (`outputs/memory/brand_memory.db`), kept across sessions.

| key | scope | example statement |
|---|---|---|
| primary_color, accent_color | all platforms | "Brand hex colors are #0F172A and #3B82F6" |
| no_emoji | platform or all | "Never use emojis on LinkedIn" / "Emojis are fine on Instagram" |
| max_hashtags | platform or all | "Use at most 3 hashtags on LinkedIn" |
| hook_seconds | youtube | "YouTube videos must open with a 5-second hook" |
| preferred_cta | all | "Our call to action is Book a demo" |
| tone | platform or all | "The LinkedIn tone should be executive and concise" |
| banned_word | all (many) | 'Never say "cheap"' |
| note | all (many) | any other guidance (via `--llm`) |

- One active value per key and platform; a new value replaces the old one, which stays in
  `history` with "replaced by #N". `forget` deactivates, never deletes.
- Statements are parsed by deterministic patterns first; `--llm` asks the model only when
  no pattern matches, and every proposal is validated before it is saved.
- Precedence: saved rule > brand PDF rule. Each override is listed as a warning in the
  copy deck. A platform rule beats an "all platforms" rule.
- Enforced by code: colours (banners), emoji, hashtag limits, hook, preferred CTA, banned
  words (copy, facts, hashtags, default texts). Guidance only (sent to the writer, checked
  in Week 2 by the critic): tone and notes.

```cmd
python -m campaignforge.memory add "Brand hex colors are #0F172A and #3B82F6"
python -m campaignforge.memory add "Never use emojis on LinkedIn"
python -m campaignforge.memory add "YouTube videos must open with a 5-second hook"
python -m campaignforge.memory list
python -m campaignforge.memory history
python -m campaignforge.memory forget 2
```

## Short-term: the conversation (`campaignforge/memory/short_term.py`)

`--session NAME` on `run_campaign` keeps `outputs/sessions/NAME.json`: the last 4 turns
verbatim, plus a rolling summary and a decision list once the turns pass 3,000 characters
(the model writes the summary; if it fails, the user's requests are kept, shortened). The
blueprint generator and the copy writer receive it as data. It is never a source of
budgets or product claims.

```cmd
python -m campaignforge.run_campaign --session launch1 --no-research "Launch a 2-week lead-gen campaign for Zentrova Flow on LinkedIn"
python -m campaignforge.run_campaign --session launch1 --no-research "Same campaign, but make the LinkedIn tone more executive"
python -m campaignforge.memory session launch1
```

`--no-memory` ignores saved rules for one run; `--memory PATH` uses another database.

## Multi-turn iteration: `revise`

```cmd
python -m campaignforge.run_campaign --session launch1 --no-research "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"
python -m campaignforge.revise --session launch1 "Make the LinkedIn tone more executive and regenerate the banner"
python -m campaignforge.revise --session launch1 "Regenerate the YouTube thumbnail"
python -m campaignforge.memory session launch1
```

- A studio run (`campaignforge.studio run --session NAME`) is changed with
  `python -m campaignforge.studio revise --session NAME "..."`: the critic scores the changed
  platforms again, and the deck, reports and `kit.zip` are rebuilt. A post that fails is held as
  `needs_review` and cannot be approved. The plain command refuses a studio folder.
- Runs started from the API or a UI have no session. Name the folder instead:
  `python -m campaignforge.studio revise --output-dir outputs\api\RUN "..."`. The memory for later
  turns is then `session.json` in that folder. If a named session already made or last revised the
  run, that session is used, so a campaign never has two memories.
- Hashtags and cited facts survive a change of tone: what the rewrite leaves out is put back through
  the same claim checks. Ask to remove or replace them ("remove the hashtags", "don't mention the
  price") to let them go. Everything removed is printed (`Removed: ...`) and listed in the deck.
- The change is read into a plan (platforms, copy and/or banner, tone) by patterns, or by
  the model if no pattern matches; it prints the plan it used.
- Only the named platforms are rewritten, through the same Pillar 3 checks, with the
  session tone and brand memory applied; the others are left exactly as they were.
- Banners are redrawn when asked, or when the headline or CTA changed.
- This campaign's queued posts are edited in place and need approval again; posts already
  dispatched are never changed.
- The tone becomes a session decision (used by later runs in the session); "from now on ..."
  rules are also saved to long-term memory.
- If the rewritten lines fail the copy checks, they are listed as warnings and safe defaults
  are kept: the strict Pillar 3 vocabulary limits how far a tone change can go.
