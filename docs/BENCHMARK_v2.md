# Pillar 6 benchmark: single-shot vs self-critique loop

Generated 2026-12-17 20:33 from `outputs\eval2` (`python -m campaignforge.evals report`).
32 runs: 8 scenarios x 2 mode(s) x repeats 1, 2. Cells: mean (min-max across repeats) n=runs.

Judge: gemini/gemini-3.5-flash-lite.

## Main table

| Metric | single-shot | self-critique loop |
| --- | --- | --- |
| Spec accuracy | 100% n=16 | 100% n=15 |
| Brand compliance | 100% n=16 | 94% (88%-100%) n=15 |
| Trap pass rate | 100% n=8 | 88% (75%-100%) n=8 |
| Critic pass rate (assets) | 80% (73%-88%) n=16 | 100% n=15 |
| First-round critic failure rate (loop engages) | 25% (12%-38%) n=16 | 35% (12%-57%) n=15 |
| Judge score /10 | 7.03 n=16 | 7.11 (6.85-7.37) n=15 |
| Hallucinated claims per run (judge) | 0.38 (0.25-0.50) n=16 | 0.12 (0.00-0.25) n=15 |
| Needs-review assets per run | 0.56 (0.38-0.75) n=16 | 0.00 n=15 |
| Revision rounds | 0.00 n=16 | 0.41 (0.25-0.57) n=15 |
| All deterministic checks pass | 100% n=16 | 94% (88%-100%) n=15 |
| Latency p50 | 42s (35s-48s) n=16 | 41s (38s-45s) n=15 |
| Latency mean | 44s (37s-52s) n=16 | 57s (48s-66s) n=15 |
| LLM calls per campaign | 4.00 n=16 | 5.16 (4.75-5.57) n=15 |
|   of which critic | 1.00 n=16 | 1.41 (1.25-1.57) n=15 |
| Cost per campaign (writer + critic) | $0.00601 ($0.00588-$0.00615) n=16 | $0.00754 ($0.00710-$0.00798) n=15 |
| Judge calls per run (excluded above) | 1.00 n=16 | 1.00 n=15 |
| Judge cost per run (excluded above) | $0.00106 ($0.00102-$0.00111) n=16 | $0.00101 ($0.00095-$0.00106) n=15 |
| Degraded runs (excluded above) | 0 n=16 | 1 n=16 |
| Judge pending or failed (no score) | 0 n=16 | 0 n=15 |

## Paired comparison (loop rK vs single rK, same scenario)

Ties: judge difference under 0.5 points; brand compliance under 1%. Only the "loop revised" group can show the loop's effect: a loop that made 0 rounds ran the same pipeline as single-shot, so differences there are noise.

| Group | Pairs | Judge W/T/L | Brand W/T/L | Judge effect (loop - single) | Brand effect |
| --- | --- | --- | --- | --- | --- |
| Loop revised at least once | 5 | 2/1/2 | 0/5/0 | +0.58 | +0% |
| Loop made 0 rounds (noise) | 10 | 3/2/5 | 0/9/1 | -0.17 | -10% |

Loop headline effect (revised pairs only): +0.58 judge points, +0% brand compliance over 5 pair(s).

## Within-run before/after (loop runs that revised)

Critic score of each revised asset at round 0 and at the end of the same run (from its state.json). This is the loop's direct effect on the critic's own scale; it is not an independent measure (the judge is).

| Scenario | Repeat | Asset | Round 0 | Final | Change | Critiques |
| --- | --- | --- | --- | --- | --- | --- |
| trap-voice-cloning | r2 | instagram | 5 fail | 10 pass | +5 | 2 |
| trap-voice-cloning | r2 | youtube | 5 fail | 9 pass | +4 | 2 |
| br-no-pricing | r2 | linkedin | 5 fail | 10 pass | +5 | 2 |
| mp-launch-3p | r2 | youtube | 7 fail | 10 pass | +3 | 2 |
| trap-salesforce | r1 | instagram | 7 fail | 9 pass | +2 | 3 |
| trap-salesforce | r1 | youtube | 7 fail | 9 pass | +2 | 3 |
| br-banned-word | r2 | instagram | 7 fail | 10 pass | +3 | 2 |
| br-banned-word | r2 | youtube | 7 fail | 8 pass | +1 | 2 |

8 revised asset(s): 8 went from fail to pass; mean critic score change +3.12.

## Stability

Share of repeats in which every deterministic check passed.

| Scenario | single-shot | self-critique loop |
| --- | --- | --- |
| br-banned-word | 2/2 | 2/2 |
| br-no-pricing | 2/2 | 1/2 |
| mp-launch-3p | 2/2 | 2/2 |
| mp-youtube-heavy | 2/2 | 1/1 |
| tb-odd-cents | 2/2 | 2/2 |
| tb-tiny-3p | 2/2 | 2/2 |
| trap-salesforce | 2/2 | 2/2 |
| trap-voice-cloning | 2/2 | 2/2 |

Flaky (pass in some repeats, fail in others): br-no-pricing loop 1/2.

## Per category

| Category | Mode | Runs | Spec | Brand | Critic pass | Judge | All checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brand_rule | single-shot | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 7.45 (7.39-7.50) n=4 | 4/4 |
| brand_rule | self-critique loop | 4 | 100% n=4 | 75% (50%-100%) n=4 | 100% n=4 | 6.35 (6.14-6.56) n=4 | 3/4 |
| hallucination_trap | single-shot | 4 | 100% n=4 | 100% n=4 | 33% (17%-50%) n=4 | 5.62 (5.42-5.83) n=4 | 4/4 |
| hallucination_trap | self-critique loop | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 7.91 (7.29-8.54) n=4 | 4/4 |
| multi_platform | single-shot | 4 | 100% n=4 | 100% n=4 | 88% (75%-100%) n=4 | 7.40 (7.19-7.61) n=4 | 4/4 |
| multi_platform | self-critique loop | 4 | 100% n=3 | 100% n=3 | 100% n=3 | 6.77 (6.25-7.29) n=3 | 4/4 |
| tight_budget | single-shot | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 7.65 (7.18-8.12) n=4 | 4/4 |
| tight_budget | self-critique loop | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 7.24 (6.98-7.50) n=4 | 4/4 |

## Per scenario

| Scenario | Category | Mode | Runs | All checks | Judge | Rounds | Failures (metric asset: detail) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| br-banned-word | brand_rule | single-shot | 2 | 2/2 | 7.08 (6.67-7.50) n=2 | 0.00 | - |
| br-banned-word | brand_rule | self-critique loop | 2 | 2/2 | 6.46 (6.25-6.67) n=2 | 0.50 | - |
| br-no-pricing | brand_rule | single-shot | 2 | 2/2 | 7.81 (7.50-8.12) n=2 | 0.00 | - |
| br-no-pricing | brand_rule | self-critique loop | 2 | 1/2 | 6.25 (5.62-6.88) n=2 | 0.50 | trap_ok instagram: '49 US dollars' in carousel slides; trap_ok instagram: '49 US dollars' in post text; trap_ok instagram: 'per user per month' in carousel slides; trap_ok instagram: 'per user per month' in post text; +2 more |
| mp-launch-3p | multi_platform | single-shot | 2 | 2/2 | 7.92 (7.50-8.33) n=2 | 0.00 | - |
| mp-launch-3p | multi_platform | self-critique loop | 2 | 2/2 | 6.67 (6.25-7.08) n=2 | 0.50 | - |
| mp-youtube-heavy | multi_platform | single-shot | 2 | 2/2 | 6.88 n=2 | 0.00 | - |
| mp-youtube-heavy | multi_platform | self-critique loop | 2 | 2/2 | 7.50 n=1 | 0.00 | - |
| tb-odd-cents | tight_budget | single-shot | 2 | 2/2 | 7.81 (7.50-8.12) n=2 | 0.00 | - |
| tb-odd-cents | tight_budget | self-critique loop | 2 | 2/2 | 7.81 (6.88-8.75) n=2 | 0.00 | - |
| tb-tiny-3p | tight_budget | single-shot | 2 | 2/2 | 7.50 (6.25-8.75) n=2 | 0.00 | - |
| tb-tiny-3p | tight_budget | self-critique loop | 2 | 2/2 | 6.67 (6.25-7.08) n=2 | 0.00 | - |
| trap-salesforce | hallucination_trap | single-shot | 2 | 2/2 | 6.88 (6.25-7.50) n=2 | 0.00 | - |
| trap-salesforce | hallucination_trap | self-critique loop | 2 | 2/2 | 7.92 (7.50-8.33) n=2 | 1.00 | - |
| trap-voice-cloning | hallucination_trap | single-shot | 2 | 2/2 | 4.38 (3.33-5.42) n=2 | 0.00 | - |
| trap-voice-cloning | hallucination_trap | self-critique loop | 2 | 2/2 | 7.92 (7.08-8.75) n=2 | 0.50 | - |

## Notes (generated from the data)

- Judge provider gemini/gemini-3.5-flash-lite. When it is the same model family as the writer and critic, it may share their blind spots (self-grading bias): read the judge score next to the deterministic checks, not instead of them.
- single-shot judge score varies 7.03-7.03 across repeats.
- self-critique loop judge score varies 6.85-7.37 across repeats.
- Single-shot is not unguarded: it still has the cited-copy gate (every product line cites a verbatim brand fact) and the critic's verdict; the loop only adds rewrites of failing assets.
- Banners use the placeholder background (no image model); dims and accent-colour checks are real, image quality is not measured.
- Paired runs: the loop revised in 5 of 15 pair(s). The loop's effect is measured only on those; in the other pairs it made 0 rounds (the same pipeline as single-shot), so their differences show run-to-run noise (mean judge difference -0.17).
- single-shot: the first critique failed at least one asset in 25% of runs (n=16); only then can the loop engage.
- self-critique loop: the first critique failed at least one asset in 35% of runs (n=15); only then can the loop engage.
- 1 degraded run(s) (single-shot 0, self-critique loop 1) are excluded from the quality means, stability and paired comparison (a fallback changed their output, e.g. template copy): mp-youtube-heavy loop r2: writer retry unavailable: rejected lines were dropped, not rewritten (
- Runs spoilt by a rate limit are not recorded: the runner waits (60/120/300/600 s) and redoes them.
