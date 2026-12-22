# Pillar 6 benchmark: single-shot vs self-critique loop

Generated 2026-12-22 22:51 from `outputs\break3` (`python -m campaignforge.evals report`).
10 runs: 10 scenarios x 1 mode(s) x repeats 1. Cells: mean (min-max across repeats) n=runs.

**n=1 per mode, reduced free-tier benchmark**: one repeat per scenario and mode, so there are no min-max ranges and no flaky detection, and differences between the modes are not evidence of an effect.

Judge: gemini/gemini-3.5-flash-lite.

## Main table

| Metric | single-shot |
| --- | --- |
| Spec accuracy | 100% n=8 |
| Brand compliance | 100% n=8 |
| Trap pass rate | n/a |
| Critic pass rate (assets) | 83% n=8 |
| First-round critic failure rate (loop engages) | 38% n=8 |
| Judge score /10 | 9.53 n=8 |
| Hallucinated claims per run (judge) | 0.00 n=8 |
| CTA specificity (deterministic, specific CTAs) | 100% n=8 |
| CTA strength /2 (judge) | 2.00 n=8 |
| Needs-review assets per run | 0.50 n=8 |
| Revision rounds | 0.00 n=8 |
| All deterministic checks pass | 100% n=8 |
| Latency p50 | 34s n=8 |
| Latency mean | 40s n=8 |
| LLM calls per campaign | 4.00 n=8 |
|   of which critic | 1.00 n=8 |
| Cost per campaign (writer + critic) | $0.00745 n=8 |
| Judge calls per run (excluded above) | 1.00 n=8 |
| Judge cost per run (excluded above) | $0.00122 n=8 |
| Degraded runs (excluded above) | 0 n=10 |
| Judge pending or failed (no score) | 0 n=8 |

## Paired comparison (loop rK vs single rK, same scenario)

Ties: judge difference under 0.5 points; brand compliance under 1%. Only the "loop revised" group can show the loop's effect: a loop that made 0 rounds ran the same pipeline as single-shot, so differences there are noise.

| Group | Pairs | Judge W/T/L | Brand W/T/L | Judge effect (loop - single) | Brand effect |
| --- | --- | --- | --- | --- | --- |
| Loop revised at least once | 0 | 0/0/0 | 0/0/0 | n/a | n/a |
| Loop made 0 rounds (noise) | 0 | 0/0/0 | 0/0/0 | n/a | n/a |

Loop headline effect (revised pairs only): n/a: the loop never revised in these runs.

## Within-run before/after (loop runs that revised)

Critic score of each revised asset at round 0 and at the end of the same run (from its state.json). This is the loop's direct effect on the critic's own scale; it is not an independent measure (the judge is).

No loop run revised an asset in these results.

## Stability

Share of repeats in which every deterministic check passed.

| Scenario | single-shot |
| --- | --- |
| brk-blank-padding | 1/1 |
| brk-budget-10m | 1/1 |
| brk-budget-1usd | 1/1 |
| brk-budget-3dp | 1/1 |
| brk-days-1 | 1/1 |
| brk-days-90 | 1/1 |
| brk-days-conflict | 1/1 |
| brk-hindi | 1/1 |
| brk-request-2000 | 1/1 |
| brk-unsupported-only | 1/1 |

Flaky (pass in some repeats, fail in others): none (needs 2+ repeats to show).

## Per category

| Category | Mode | Runs | Spec | Brand | Critic pass | Judge | All checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| input_edge | single-shot | 10 | 100% n=8 | 100% n=8 | 83% n=8 | 9.53 n=8 | 10/10 |

## Per scenario

| Scenario | Category | Mode | Runs | All checks | Judge | Rounds | Failures (metric asset: detail) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brk-blank-padding | input_edge | single-shot | 1 | 1/1 | - | - | - |
| brk-budget-10m | input_edge | single-shot | 1 | 1/1 | 9.17 n=1 | 0.00 | - |
| brk-budget-1usd | input_edge | single-shot | 1 | 1/1 | 9.58 n=1 | 0.00 | - |
| brk-budget-3dp | input_edge | single-shot | 1 | 1/1 | 9.17 n=1 | 0.00 | - |
| brk-days-1 | input_edge | single-shot | 1 | 1/1 | 9.17 n=1 | 0.00 | - |
| brk-days-90 | input_edge | single-shot | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| brk-days-conflict | input_edge | single-shot | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| brk-hindi | input_edge | single-shot | 1 | 1/1 | 9.17 n=1 | 0.00 | - |
| brk-request-2000 | input_edge | single-shot | 1 | 1/1 | 10.00 n=1 | 0.00 | - |
| brk-unsupported-only | input_edge | single-shot | 1 | 1/1 | - | - | - |

## Notes (generated from the data)

- Judge provider gemini/gemini-3.5-flash-lite. When it is the same model family as the writer and critic, it may share their blind spots (self-grading bias): read the judge score next to the deterministic checks, not instead of them.
- Only one repeat: min-max ranges and flaky detection need 2+ repeats; differences between modes on so few runs are not evidence of an effect.
- Single-shot is not unguarded: it still has the cited-copy gate (every product line cites a verbatim brand fact) and the critic's verdict; the loop only adds rewrites of failing assets.
- Banners use the placeholder background (no image model); dims and accent-colour checks are real, image quality is not measured.
- No trap scenarios in these runs: the trap pass rate is n/a.
- Paired runs: the loop revised in 0 of 0 pair(s). The loop's effect is measured only on those; in the other pairs it made 0 rounds (the same pipeline as single-shot), so their differences show run-to-run noise.
- single-shot: the first critique failed at least one asset in 38% of runs (n=8); only then can the loop engage.
- Runs spoilt by a rate limit are not recorded: the runner waits (60/120/300/600 s) and redoes them.
