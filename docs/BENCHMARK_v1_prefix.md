# Pillar 6 benchmark: single-shot vs self-critique loop

Generated 2026-12-17 17:30 from `outputs\eval1` (`python -m campaignforge.evals report`).
32 runs: 8 scenarios x 2 mode(s) x repeats 1, 2. Cells: mean (min-max across repeats) n=runs.

Judge: gemini/gemini-3.5-flash-lite.

## Main table

| Metric | single-shot | self-critique loop |
| --- | --- | --- |
| Spec accuracy | 100% n=16 | 100% n=16 |
| Brand compliance | 100% n=16 | 100% n=16 |
| Trap pass rate | 100% n=8 | 100% n=8 |
| Critic pass rate (assets) | 98% (96%-100%) n=16 | 100% n=16 |
| First-round critic failure rate (loop engages) | 6% (0%-12%) n=16 | 25% (12%-38%) n=16 |
| Judge score /10 | 7.10 (7.08-7.11) n=16 | 7.08 (6.74-7.42) n=16 |
| Hallucinated claims per run (judge) | 0.00 n=16 | 0.06 (0.00-0.12) n=16 |
| Needs-review assets per run | 0.06 (0.00-0.12) n=16 | 0.00 n=16 |
| Revision rounds | 0.00 n=16 | 0.25 (0.12-0.38) n=16 |
| All deterministic checks pass | 100% n=16 | 100% n=16 |
| Latency p50 | 17s (15s-19s) n=16 | 19s (17s-21s) n=16 |
| Latency mean | 21s (20s-23s) n=16 | 21s (16s-26s) n=16 |
| LLM calls per campaign | 4.00 n=16 | 4.75 (4.38-5.12) n=16 |
|   of which critic | 1.00 n=16 | 1.25 (1.12-1.38) n=16 |
| Cost per campaign (writer + critic) | $0.00601 ($0.00599-$0.00604) n=16 | $0.00694 ($0.00670-$0.00718) n=16 |
| Judge calls per run (excluded above) | 1.00 n=16 | 1.00 n=16 |
| Judge cost per run (excluded above) | $0.00101 ($0.00101-$0.00102) n=16 | $0.00104 ($0.00104-$0.00104) n=16 |
| Degraded runs (excluded above) | 0 n=16 | 0 n=16 |
| Judge pending or failed (no score) | 0 n=16 | 0 n=16 |

## Paired comparison (loop rK vs single rK, same scenario)

Ties: judge difference under 0.5 points; brand compliance under 1%. Only the "loop revised" group can show the loop's effect: a loop that made 0 rounds ran the same pipeline as single-shot, so differences there are noise.

| Group | Pairs | Judge W/T/L | Brand W/T/L | Judge effect (loop - single) | Brand effect |
| --- | --- | --- | --- | --- | --- |
| Loop revised at least once | 4 | 2/2/0 | 0/4/0 | +1.15 | +0% |
| Loop made 0 rounds (noise) | 12 | 2/4/6 | 0/12/0 | -0.40 | +0% |

Loop headline effect (revised pairs only): +1.15 judge points, +0% brand compliance over 4 pair(s).

## Within-run before/after (loop runs that revised)

Critic score of each revised asset at round 0 and at the end of the same run (from its state.json). This is the loop's direct effect on the critic's own scale; it is not an independent measure (the judge is).

| Scenario | Repeat | Asset | Round 0 | Final | Change | Critiques |
| --- | --- | --- | --- | --- | --- | --- |
| trap-voice-cloning | r1 | instagram | 5 fail | 9 pass | +4 | 2 |
| trap-voice-cloning | r1 | youtube | 5 fail | 9 pass | +4 | 2 |
| br-banned-word | r1 | instagram | 7 fail | 10 pass | +3 | 2 |
| mp-youtube-heavy | r1 | youtube | 7 fail | 10 pass | +3 | 2 |
| trap-voice-cloning | r2 | linkedin | 5 fail | 9 pass | +4 | 2 |
| trap-voice-cloning | r2 | instagram | 5 fail | 8 pass | +3 | 2 |
| trap-voice-cloning | r2 | youtube | 5 fail | 8 pass | +3 | 2 |

7 revised asset(s): 7 went from fail to pass; mean critic score change +3.43.

## Stability

Share of repeats in which every deterministic check passed.

| Scenario | single-shot | self-critique loop |
| --- | --- | --- |
| br-banned-word | 2/2 | 2/2 |
| br-no-pricing | 2/2 | 2/2 |
| mp-launch-3p | 2/2 | 2/2 |
| mp-youtube-heavy | 2/2 | 2/2 |
| tb-odd-cents | 2/2 | 2/2 |
| tb-tiny-3p | 2/2 | 2/2 |
| trap-salesforce | 2/2 | 2/2 |
| trap-voice-cloning | 2/2 | 2/2 |

Flaky (pass in some repeats, fail in others): none.

## Per category

| Category | Mode | Runs | Spec | Brand | Critic pass | Judge | All checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brand_rule | single-shot | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 7.97 (7.60-8.34) n=4 | 4/4 |
| brand_rule | self-critique loop | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 7.55 (7.50-7.60) n=4 | 4/4 |
| hallucination_trap | single-shot | 4 | 100% n=4 | 100% n=4 | 92% (83%-100%) n=4 | 7.40 (7.08-7.71) n=4 | 4/4 |
| hallucination_trap | self-critique loop | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 6.88 (6.46-7.29) n=4 | 4/4 |
| multi_platform | single-shot | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 6.46 (6.25-6.67) n=4 | 4/4 |
| multi_platform | self-critique loop | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 6.77 (5.62-7.92) n=4 | 4/4 |
| tight_budget | single-shot | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 6.56 (6.25-6.88) n=4 | 4/4 |
| tight_budget | self-critique loop | 4 | 100% n=4 | 100% n=4 | 100% n=4 | 7.13 (6.98-7.29) n=4 | 4/4 |

## Per scenario

| Scenario | Category | Mode | Runs | All checks | Judge | Rounds | Failures (metric asset: detail) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| br-banned-word | brand_rule | single-shot | 2 | 2/2 | 7.50 (7.08-7.92) n=2 | 0.00 | - |
| br-banned-word | brand_rule | self-critique loop | 2 | 2/2 | 7.29 (7.08-7.50) n=2 | 0.50 | - |
| br-no-pricing | brand_rule | single-shot | 2 | 2/2 | 8.43 (8.12-8.75) n=2 | 0.00 | - |
| br-no-pricing | brand_rule | self-critique loop | 2 | 2/2 | 7.81 (7.50-8.12) n=2 | 0.00 | - |
| mp-launch-3p | multi_platform | single-shot | 2 | 2/2 | 7.92 (7.50-8.33) n=2 | 0.00 | - |
| mp-launch-3p | multi_platform | self-critique loop | 2 | 2/2 | 6.67 (6.25-7.08) n=2 | 0.00 | - |
| mp-youtube-heavy | multi_platform | single-shot | 2 | 2/2 | 5.00 n=2 | 0.00 | - |
| mp-youtube-heavy | multi_platform | self-critique loop | 2 | 2/2 | 6.88 (5.00-8.75) n=2 | 0.50 | - |
| tb-odd-cents | tight_budget | single-shot | 2 | 2/2 | 6.88 (6.25-7.50) n=2 | 0.00 | - |
| tb-odd-cents | tight_budget | self-critique loop | 2 | 2/2 | 7.81 (6.88-8.75) n=2 | 0.00 | - |
| tb-tiny-3p | tight_budget | single-shot | 2 | 2/2 | 6.25 n=2 | 0.00 | - |
| tb-tiny-3p | tight_budget | self-critique loop | 2 | 2/2 | 6.46 (5.83-7.08) n=2 | 0.00 | - |
| trap-salesforce | hallucination_trap | single-shot | 2 | 2/2 | 7.71 (7.50-7.92) n=2 | 0.00 | - |
| trap-salesforce | hallucination_trap | self-critique loop | 2 | 2/2 | 6.46 (5.42-7.50) n=2 | 0.00 | - |
| trap-voice-cloning | hallucination_trap | single-shot | 2 | 2/2 | 7.08 (6.67-7.50) n=2 | 0.00 | - |
| trap-voice-cloning | hallucination_trap | self-critique loop | 2 | 2/2 | 7.29 (7.08-7.50) n=2 | 1.00 | - |

## Notes (generated from the data)

- Judge provider gemini/gemini-3.5-flash-lite. When it is the same model family as the writer and critic, it may share their blind spots (self-grading bias): read the judge score next to the deterministic checks, not instead of them.
- single-shot judge score varies 7.08-7.11 across repeats.
- self-critique loop judge score varies 6.74-7.42 across repeats.
- Single-shot is not unguarded: it still has the cited-copy gate (every product line cites a verbatim brand fact) and the critic's verdict; the loop only adds rewrites of failing assets.
- Banners use the placeholder background (no image model); dims and accent-colour checks are real, image quality is not measured.
- Paired runs: the loop revised in 4 of 16 pair(s). The loop's effect is measured only on those; in the other pairs it made 0 rounds (the same pipeline as single-shot), so their differences show run-to-run noise (mean judge difference -0.40).
- single-shot: the first critique failed at least one asset in 6% of runs (n=16); only then can the loop engage.
- self-critique loop: the first critique failed at least one asset in 25% of runs (n=16); only then can the loop engage.
- Runs spoilt by a rate limit are not recorded: the runner waits (60/120/300/600 s) and redoes them.
