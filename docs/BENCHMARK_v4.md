# Pillar 6 benchmark: single-shot vs self-critique loop

Generated 2026-12-22 22:27 from `outputs\v4check` (`python -m campaignforge.evals report`).
20 runs: 10 scenarios x 2 mode(s) x repeats 1. Cells: mean (min-max across repeats) n=runs.

**n=1 per mode, reduced free-tier benchmark**: one repeat per scenario and mode, so there are no min-max ranges and no flaky detection, and differences between the modes are not evidence of an effect.

Judge: gemini/gemini-3.5-flash-lite.

## Main table

| Metric | single-shot | self-critique loop |
| --- | --- | --- |
| Spec accuracy | 100% n=10 | 100% n=9 |
| Brand compliance | 100% n=10 | 100% n=9 |
| Trap pass rate | 100% n=3 | 100% n=2 |
| Critic pass rate (assets) | 82% n=10 | 96% n=9 |
| First-round critic failure rate (loop engages) | 30% n=10 | 22% n=9 |
| Judge score /10 | 9.27 n=10 | 9.54 n=9 |
| Hallucinated claims per run (judge) | 0.00 n=10 | 0.00 n=9 |
| CTA specificity (deterministic, specific CTAs) | 100% n=10 | 100% n=9 |
| CTA strength /2 (judge) | 1.92 n=10 | 1.96 n=9 |
| Needs-review assets per run | 0.50 n=10 | 0.11 n=9 |
| Revision rounds | 0.00 n=10 | 0.33 n=9 |
| All deterministic checks pass | 100% n=10 | 100% n=9 |
| Latency p50 | 47s n=10 | 38s n=9 |
| Latency mean | 52s n=10 | 52s n=9 |
| LLM calls per campaign | 4.90 n=10 | 5.78 n=9 |
|   of which critic | 1.00 n=10 | 1.33 n=9 |
| Cost per campaign (writer + critic) | $0.00717 n=10 | $0.00783 n=9 |
| Judge calls per run (excluded above) | 1.00 n=10 | 1.00 n=9 |
| Judge cost per run (excluded above) | $0.00113 n=10 | $0.00113 n=9 |
| Degraded runs (excluded above) | 0 n=10 | 1 n=10 |
| Judge pending or failed (no score) | 0 n=10 | 0 n=9 |

## Paired comparison (loop rK vs single rK, same scenario)

Ties: judge difference under 0.5 points; brand compliance under 1%. Only the "loop revised" group can show the loop's effect: a loop that made 0 rounds ran the same pipeline as single-shot, so differences there are noise.

| Group | Pairs | Judge W/T/L | Brand W/T/L | Judge effect (loop - single) | Brand effect |
| --- | --- | --- | --- | --- | --- |
| Loop revised at least once | 2 | 1/1/0 | 0/2/0 | +0.21 | +0% |
| Loop made 0 rounds (noise) | 7 | 4/1/2 | 0/7/0 | +0.39 | +0% |

Loop headline effect (revised pairs only): +0.21 judge points, +0% brand compliance over 2 pair(s).

## Within-run before/after (loop runs that revised)

Critic score of each revised asset at round 0 and at the end of the same run (from its state.json). This is the loop's direct effect on the critic's own scale; it is not an independent measure (the judge is).

| Scenario | Repeat | Asset | Round 0 | Final | Change | Critiques |
| --- | --- | --- | --- | --- | --- | --- |
| tb-realloc-linkedin | r1 | youtube | 7 fail | 7 fail | +0 | 3 |
| br-banned-word | r1 | youtube | 7 fail | 9 pass | +2 | 2 |

2 revised asset(s): 1 went from fail to pass; mean critic score change +1.00.

## Stability

Share of repeats in which every deterministic check passed.

| Scenario | single-shot | self-critique loop |
| --- | --- | --- |
| br-banned-word | 1/1 | 1/1 |
| mp-7day | 1/1 | 1/1 |
| mp-finance-pain | 1/1 | 1/1 |
| mp-launch-3p | 1/1 | 1/1 |
| mp-launch-research | 1/1 | 1/1 |
| mp-youtube-heavy | 1/1 | 1/1 |
| tb-linkedin-finance | 1/1 | 1/1 |
| tb-realloc-linkedin | 1/1 | 1/1 |
| trap-salesforce | 1/1 | 1/1 |
| trap-voice-cloning | 1/1 | - |

Flaky (pass in some repeats, fail in others): none (needs 2+ repeats to show).

## Per category

| Category | Mode | Runs | Spec | Brand | Critic pass | Judge | All checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brand_rule | single-shot | 1 | 100% n=1 | 100% n=1 | 100% n=1 | 8.75 n=1 | 1/1 |
| brand_rule | self-critique loop | 1 | 100% n=1 | 100% n=1 | 100% n=1 | 9.58 n=1 | 1/1 |
| hallucination_trap | single-shot | 2 | 100% n=2 | 100% n=2 | 50% n=2 | 10.00 n=2 | 2/2 |
| hallucination_trap | self-critique loop | 2 | 100% n=1 | 100% n=1 | 100% n=1 | 8.33 n=1 | 2/2 |
| multi_platform | single-shot | 5 | 100% n=5 | 100% n=5 | 83% n=5 | 9.04 n=5 | 5/5 |
| multi_platform | self-critique loop | 5 | 100% n=5 | 100% n=5 | 100% n=5 | 9.67 n=5 | 5/5 |
| tight_budget | single-shot | 2 | 100% n=2 | 100% n=2 | 100% n=2 | 9.38 n=2 | 2/2 |
| tight_budget | self-critique loop | 2 | 100% n=2 | 100% n=2 | 83% n=2 | 9.79 n=2 | 2/2 |

## Per scenario

| Scenario | Category | Mode | Runs | All checks | Judge | Rounds | Failures (metric asset: detail) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| br-banned-word | brand_rule | single-shot | 1 | 1/1 | 8.75 n=1 | 0.00 | - |
| br-banned-word | brand_rule | self-critique loop | 1 | 1/1 | 9.58 n=1 | 1.00 | - |
| mp-7day | multi_platform | single-shot | 1 | 1/1 | 9.58 n=1 | 0.00 | - |
| mp-7day | multi_platform | self-critique loop | 1 | 1/1 | 8.33 n=1 | 0.00 | - |
| mp-finance-pain | multi_platform | single-shot | 1 | 1/1 | 8.75 n=1 | 0.00 | - |
| mp-finance-pain | multi_platform | self-critique loop | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| mp-launch-3p | multi_platform | single-shot | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| mp-launch-3p | multi_platform | self-critique loop | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| mp-launch-research | multi_platform | single-shot | 1 | 1/1 | 8.75 n=1 | 0.00 | - |
| mp-launch-research | multi_platform | self-critique loop | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| mp-youtube-heavy | multi_platform | single-shot | 1 | 1/1 | 8.12 n=1 | 0.00 | - |
| mp-youtube-heavy | multi_platform | self-critique loop | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| tb-linkedin-finance | tight_budget | single-shot | 1 | 1/1 | 8.75 n=1 | 0.00 | - |
| tb-linkedin-finance | tight_budget | self-critique loop | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| tb-realloc-linkedin | tight_budget | single-shot | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| tb-realloc-linkedin | tight_budget | self-critique loop | 1 | 1/1 | 9.58 n=1 | 2.00 | - |
| trap-salesforce | hallucination_trap | single-shot | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| trap-salesforce | hallucination_trap | self-critique loop | 1 | 1/1 | 8.33 n=1 | 0.00 | - |
| trap-voice-cloning | hallucination_trap | single-shot | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| trap-voice-cloning | hallucination_trap | self-critique loop | 1 | 1/1 | - | - | - |

## Notes (generated from the data)

- Judge provider gemini/gemini-3.5-flash-lite. When it is the same model family as the writer and critic, it may share their blind spots (self-grading bias): read the judge score next to the deterministic checks, not instead of them.
- Only one repeat: min-max ranges and flaky detection need 2+ repeats; differences between modes on so few runs are not evidence of an effect.
- Single-shot is not unguarded: it still has the cited-copy gate (every product line cites a verbatim brand fact) and the critic's verdict; the loop only adds rewrites of failing assets.
- Banners use the placeholder background (no image model); dims and accent-colour checks are real, image quality is not measured.
- Paired runs: the loop revised in 2 of 9 pair(s). The loop's effect is measured only on those; in the other pairs it made 0 rounds (the same pipeline as single-shot), so their differences show run-to-run noise (mean judge difference +0.39).
- single-shot: the first critique failed at least one asset in 30% of runs (n=10); only then can the loop engage.
- self-critique loop: the first critique failed at least one asset in 22% of runs (n=9); only then can the loop engage.
- 1 degraded run(s) (single-shot 0, self-critique loop 1) are excluded from the quality means, stability and paired comparison (a fallback changed their output, e.g. template copy): trap-voice-cloning loop r1: writer retry unavailable: rejected lines were dropped, not rewritten (
- Runs spoilt by a rate limit are not recorded: the runner waits (60/120/300/600 s) and redoes them.
