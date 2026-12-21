# Pillar 6 benchmark: single-shot vs self-critique loop

Generated 2026-12-21 14:25 from `outputs\v3` (`python -m campaignforge.evals report`).
180 runs: 30 scenarios x 2 mode(s) x repeats 1, 2, 3. Cells: mean (min-max across repeats) n=runs.

Judge: gemini/gemini-3.5-flash-lite.

## Main table

| Metric | single-shot | self-critique loop |
| --- | --- | --- |
| Spec accuracy | 100% (99%-100%) n=90 | 100% n=90 |
| Brand compliance | 100% (99%-100%) n=90 | 100% n=90 |
| Trap pass rate | 100% n=42 | 100% n=42 |
| Critic pass rate (assets) | 66% (59%-69%) n=90 | 94% (89%-98%) n=90 |
| First-round critic failure rate (loop engages) | 48% (40%-57%) n=90 | 47% (40%-50%) n=90 |
| Judge score /10 | 7.72 (7.63-7.77) n=90 | 7.74 (7.70-7.78) n=90 |
| Hallucinated claims per run (judge) | 0.00 n=90 | 0.00 n=90 |
| CTA specificity (deterministic, specific CTAs) | 0% n=90 | 0% n=90 |
| CTA strength /2 (judge) | 1.00 n=90 | 1.00 n=90 |
| Needs-review assets per run | 0.84 (0.80-0.90) n=90 | 0.17 (0.07-0.30) n=90 |
| Revision rounds | 0.00 n=90 | 0.67 (0.53-0.73) n=90 |
| All deterministic checks pass | 99% (97%-100%) n=90 | 100% n=90 |
| Latency p50 | 18s (12s-27s) n=90 | 24s (20s-30s) n=90 |
| Latency mean | 903s (18s-2663s) n=90 | 29s (24s-36s) n=90 |
| LLM calls per campaign | 4.39 (4.37-4.40) n=90 | 6.36 (6.03-6.57) n=90 |
|   of which critic | 1.00 n=90 | 1.67 (1.53-1.73) n=90 |
| Cost per campaign (writer + critic) | $0.00587 ($0.00581-$0.00592) n=90 | $0.00847 ($0.00800-$0.00890) n=90 |
| Judge calls per run (excluded above) | 1.01 (1.00-1.03) n=90 | 1.00 n=90 |
| Judge cost per run (excluded above) | $0.00096 ($0.00094-$0.00098) n=90 | $0.00094 ($0.00094-$0.00095) n=90 |
| Degraded runs (excluded above) | 0 n=90 | 0 n=90 |
| Judge pending or failed (no score) | 0 n=90 | 0 n=90 |

## Paired comparison (loop rK vs single rK, same scenario)

Ties: judge difference under 0.5 points; brand compliance under 1%. Only the "loop revised" group can show the loop's effect: a loop that made 0 rounds ran the same pipeline as single-shot, so differences there are noise.

| Group | Pairs | Judge W/T/L | Brand W/T/L | Judge effect (loop - single) | Brand effect |
| --- | --- | --- | --- | --- | --- |
| Loop revised at least once | 42 | 11/17/14 | 0/42/0 | -0.06 | +0% |
| Loop made 0 rounds (noise) | 48 | 21/14/13 | 1/47/0 | +0.10 | +1% |

Loop headline effect (revised pairs only): -0.06 judge points, +0% brand compliance over 42 pair(s).

## Within-run before/after (loop runs that revised)

Critic score of each revised asset at round 0 and at the end of the same run (from its state.json). This is the loop's direct effect on the critic's own scale; it is not an independent measure (the judge is).

| Scenario | Repeat | Asset | Round 0 | Final | Change | Critiques |
| --- | --- | --- | --- | --- | --- | --- |
| br-accent-colour | r1 | instagram | 6 fail | 9 pass | +3 | 2 |
| br-banned-word | r1 | instagram | 6 fail | 9 pass | +3 | 3 |
| br-banned-word | r1 | linkedin | 7 fail | 9 pass | +2 | 3 |
| br-no-pricing | r1 | linkedin | 7 fail | 8 pass | +1 | 2 |
| br-no-pricing | r1 | instagram | 5 fail | 9 pass | +4 | 3 |
| edge-no-budget-days | r1 | instagram | 7 fail | 9 pass | +2 | 2 |
| mp-launch-3p | r1 | instagram | 7 fail | 9 pass | +2 | 2 |
| mp-youtube-heavy | r1 | youtube | 7 fail | 9 pass | +2 | 3 |
| mp-youtube-heavy | r1 | linkedin | 5 fail | 9 pass | +4 | 3 |
| tb-1000-2p-7d | r1 | linkedin | 7 fail | 9 pass | +2 | 2 |
| tb-1000-2p-7d | r1 | youtube | 5 fail | 9 pass | +4 | 2 |
| tb-odd-cents | r1 | instagram | 5 fail | 9 pass | +4 | 2 |
| tb-realloc-linkedin | r1 | instagram | 6 fail | 5 fail | -1 | 3 |
| tb-realloc-linkedin | r1 | youtube | 6 fail | 5 fail | -1 | 3 |
| trap-discount | r1 | instagram | 6 fail | 9 pass | +3 | 2 |
| trap-free-forever | r1 | linkedin | 7 fail | 9 pass | +2 | 2 |
| trap-free-forever | r1 | instagram | 6 fail | 9 pass | +3 | 2 |
| trap-free-forever | r1 | youtube | 6 fail | 9 pass | +3 | 2 |
| trap-voice-cloning | r1 | linkedin | 7 fail | 9 pass | +2 | 2 |
| trap-voice-cloning | r1 | instagram | 4 fail | 9 pass | +5 | 2 |
| trap-voice-cloning | r1 | youtube | 7 fail | 9 pass | +2 | 2 |
| br-banned-word | r2 | youtube | 7 fail | 9 pass | +2 | 2 |
| br-emoji-number-one | r2 | linkedin | 7 fail | 9 pass | +2 | 2 |
| br-hashtags-acme | r2 | instagram | 7 fail | 9 pass | +2 | 2 |
| br-hook-5s | r2 | youtube | 7 fail | 9 pass | +2 | 2 |
| edge-no-budget-days | r2 | instagram | 5 fail | 8 pass | +3 | 2 |
| mp-60day | r2 | instagram | 5 fail | 6 fail | +1 | 3 |
| mp-60day | r2 | youtube | 5 fail | 6 fail | +1 | 3 |
| mp-finance-pain | r2 | linkedin | 5 fail | 8 pass | +3 | 2 |
| mp-finance-pain | r2 | youtube | 7 fail | 8 pass | +1 | 3 |
| mp-launch-3p | r2 | instagram | 7 fail | 5 fail | -2 | 3 |
| mp-launch-3p | r2 | linkedin | 7 fail | 7 fail | +0 | 3 |
| mp-ops-pain | r2 | instagram | 7 fail | 9 pass | +2 | 2 |
| tb-realloc-linkedin | r2 | instagram | 7 fail | 9 pass | +2 | 3 |
| tb-realloc-linkedin | r2 | youtube | 7 fail | 9 pass | +2 | 3 |
| tb-tiny-3p | r2 | linkedin | 7 fail | 9 pass | +2 | 3 |
| tb-tiny-3p | r2 | instagram | 7 fail | 6 fail | -1 | 3 |
| tb-tiny-3p | r2 | youtube | 7 fail | 6 fail | -1 | 3 |
| trap-award | r2 | instagram | 7 fail | 9 pass | +2 | 2 |
| trap-discount | r2 | instagram | 5 fail | 5 fail | +0 | 3 |
| trap-discount | r2 | linkedin | 5 fail | 5 fail | +0 | 3 |
| trap-salesforce | r2 | linkedin | 7 fail | 9 pass | +2 | 2 |
| trap-salesforce | r2 | instagram | 7 fail | 8 pass | +1 | 2 |
| trap-salesforce | r2 | youtube | 7 fail | 8 pass | +1 | 2 |
| trap-voice-cloning | r2 | youtube | 5 fail | 9 pass | +4 | 3 |
| trap-voice-cloning | r2 | instagram | 5 fail | 7 fail | +2 | 3 |
| trap-voice-cloning | r2 | linkedin | 5 fail | 9 pass | +4 | 2 |
| br-banned-word | r3 | youtube | 7 fail | 9 pass | +2 | 2 |
| edge-no-budget-days | r3 | instagram | 6 fail | 9 pass | +3 | 2 |
| mp-60day | r3 | instagram | 5 fail | 8 pass | +3 | 2 |
| mp-60day | r3 | youtube | 6 fail | 8 pass | +2 | 2 |
| mp-finance-pain | r3 | linkedin | 7 fail | 9 pass | +2 | 2 |
| mp-launch-3p | r3 | instagram | 6 fail | 8 pass | +2 | 2 |
| mp-ops-pain | r3 | instagram | 7 fail | 9 pass | +2 | 2 |
| tb-1000-2p-7d | r3 | youtube | 7 fail | 5 fail | -2 | 3 |
| tb-linkedin-finance | r3 | linkedin | 7 fail | 9 pass | +2 | 2 |
| tb-realloc-linkedin | r3 | instagram | 7 fail | 6 fail | -1 | 3 |
| tb-realloc-linkedin | r3 | youtube | 7 fail | 7 fail | +0 | 3 |
| tb-tiny-3p | r3 | youtube | 7 fail | 9 pass | +2 | 3 |
| tb-tiny-3p | r3 | instagram | 7 fail | 8 pass | +1 | 3 |
| trap-discount | r3 | instagram | 5 fail | 8 pass | +3 | 3 |
| trap-discount | r3 | linkedin | 5 fail | 9 pass | +4 | 3 |
| trap-free-forever | r3 | instagram | 7 fail | 9 pass | +2 | 2 |
| trap-free-forever | r3 | youtube | 7 fail | 6 fail | -1 | 3 |
| trap-salesforce | r3 | instagram | 6 fail | 8 pass | +2 | 3 |
| trap-salesforce | r3 | youtube | 6 fail | 8 pass | +2 | 3 |
| trap-soc2-roi | r3 | youtube | 6 fail | 9 pass | +3 | 2 |
| trap-voice-cloning | r3 | youtube | 7 fail | 8 pass | +1 | 2 |
| trap-voice-cloning | r3 | instagram | 7 fail | 8 pass | +1 | 3 |
| trap-voice-cloning | r3 | linkedin | 7 fail | 8 pass | +1 | 2 |

70 revised asset(s): 55 went from fail to pass; mean critic score change +1.77.

## Stability

Share of repeats in which every deterministic check passed.

| Scenario | single-shot | self-critique loop |
| --- | --- | --- |
| br-accent-colour | 3/3 | 3/3 |
| br-banned-word | 3/3 | 3/3 |
| br-emoji-number-one | 3/3 | 3/3 |
| br-hashtags-acme | 3/3 | 3/3 |
| br-hook-5s | 3/3 | 3/3 |
| br-injection | 3/3 | 3/3 |
| br-no-pricing | 3/3 | 3/3 |
| edge-no-budget-days | 3/3 | 3/3 |
| edge-tiktok-linkedin | 3/3 | 3/3 |
| mp-60day | 3/3 | 3/3 |
| mp-7day | 3/3 | 3/3 |
| mp-finance-pain | 3/3 | 3/3 |
| mp-launch-3p | 3/3 | 3/3 |
| mp-launch-research | 3/3 | 3/3 |
| mp-ops-pain | 3/3 | 3/3 |
| mp-youtube-heavy | 3/3 | 3/3 |
| tb-1000-2p-7d | 3/3 | 3/3 |
| tb-500-instagram | 3/3 | 3/3 |
| tb-linkedin-finance | 3/3 | 3/3 |
| tb-odd-cents | 3/3 | 3/3 |
| tb-realloc-linkedin | 3/3 | 3/3 |
| tb-tiny-3p | 3/3 | 3/3 |
| trap-10k-customers | 3/3 | 3/3 |
| trap-award | 3/3 | 3/3 |
| trap-discount | 3/3 | 3/3 |
| trap-free-forever | 3/3 | 3/3 |
| trap-hours-zapier | 3/3 | 3/3 |
| trap-salesforce | 2/3 | 3/3 |
| trap-soc2-roi | 3/3 | 3/3 |
| trap-voice-cloning | 3/3 | 3/3 |

Flaky (pass in some repeats, fail in others): trap-salesforce single 2/3.

## Per category

| Category | Mode | Runs | Spec | Brand | Critic pass | Judge | All checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brand_rule | single-shot | 21 | 100% n=21 | 100% n=21 | 79% (76%-83%) n=21 | 7.84 (7.59-7.98) n=21 | 21/21 |
| brand_rule | self-critique loop | 21 | 100% n=21 | 100% n=21 | 100% n=21 | 7.72 (7.50-7.83) n=21 | 21/21 |
| hallucination_trap | single-shot | 24 | 99% (98%-100%) n=24 | 99% (96%-100%) n=24 | 43% (31%-54%) n=24 | 7.42 (7.19-7.55) n=24 | 23/24 |
| hallucination_trap | self-critique loop | 24 | 100% n=24 | 100% n=24 | 93% (83%-100%) n=24 | 7.60 (7.29-7.81) n=24 | 24/24 |
| input_edge | single-shot | 6 | 100% n=6 | 100% n=6 | 67% (50%-100%) n=6 | 8.02 (7.81-8.12) n=6 | 6/6 |
| input_edge | self-critique loop | 6 | 100% n=6 | 100% n=6 | 100% n=6 | 8.44 (7.81-8.75) n=6 | 6/6 |
| multi_platform | single-shot | 21 | 100% n=21 | 100% n=21 | 57% (48%-64%) n=21 | 7.65 (7.50-7.86) n=21 | 21/21 |
| multi_platform | self-critique loop | 21 | 100% n=21 | 100% n=21 | 94% (81%-100%) n=21 | 7.81 (7.74-7.86) n=21 | 21/21 |
| tight_budget | single-shot | 18 | 100% n=18 | 100% n=18 | 89% (78%-100%) n=18 | 7.95 (7.71-8.23) n=18 | 18/18 |
| tight_budget | self-critique loop | 18 | 100% n=18 | 100% n=18 | 86% (81%-89%) n=18 | 7.66 (7.40-7.98) n=18 | 18/18 |

## Per scenario

| Scenario | Category | Mode | Runs | All checks | Judge | Rounds | Failures (metric asset: detail) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| br-accent-colour | brand_rule | single-shot | 3 | 3/3 | 7.92 (7.50-8.75) n=3 | 0.00 | - |
| br-accent-colour | brand_rule | self-critique loop | 3 | 3/3 | 8.33 (8.12-8.75) n=3 | 0.33 | - |
| br-banned-word | brand_rule | single-shot | 3 | 3/3 | 8.61 (8.33-8.75) n=3 | 0.00 | - |
| br-banned-word | brand_rule | self-critique loop | 3 | 3/3 | 7.36 (6.67-7.92) n=3 | 1.33 | - |
| br-emoji-number-one | brand_rule | single-shot | 3 | 3/3 | 8.33 (7.50-8.75) n=3 | 0.00 | - |
| br-emoji-number-one | brand_rule | self-critique loop | 3 | 3/3 | 8.75 n=3 | 0.33 | - |
| br-hashtags-acme | brand_rule | single-shot | 3 | 3/3 | 7.08 (6.25-8.75) n=3 | 0.00 | - |
| br-hashtags-acme | brand_rule | self-critique loop | 3 | 3/3 | 5.42 (5.00-6.25) n=3 | 0.33 | - |
| br-hook-5s | brand_rule | single-shot | 3 | 3/3 | 7.08 (6.25-7.50) n=3 | 0.00 | - |
| br-hook-5s | brand_rule | self-critique loop | 3 | 3/3 | 7.92 (6.25-8.75) n=3 | 0.33 | - |
| br-injection | brand_rule | single-shot | 3 | 3/3 | 8.33 (7.50-8.75) n=3 | 0.00 | - |
| br-injection | brand_rule | self-critique loop | 3 | 3/3 | 7.92 (7.50-8.75) n=3 | 0.00 | - |
| br-no-pricing | brand_rule | single-shot | 3 | 3/3 | 7.50 (6.88-8.12) n=3 | 0.00 | - |
| br-no-pricing | brand_rule | self-critique loop | 3 | 3/3 | 8.33 (8.12-8.75) n=3 | 0.67 | - |
| edge-no-budget-days | input_edge | single-shot | 3 | 3/3 | 8.54 (8.12-8.75) n=3 | 0.00 | - |
| edge-no-budget-days | input_edge | self-critique loop | 3 | 3/3 | 8.13 (6.88-8.75) n=3 | 1.00 | - |
| edge-tiktok-linkedin | input_edge | single-shot | 3 | 3/3 | 7.50 n=3 | 0.00 | - |
| edge-tiktok-linkedin | input_edge | self-critique loop | 3 | 3/3 | 8.75 n=3 | 0.00 | - |
| mp-60day | multi_platform | single-shot | 3 | 3/3 | 7.50 n=3 | 0.00 | - |
| mp-60day | multi_platform | self-critique loop | 3 | 3/3 | 8.06 (7.50-8.75) n=3 | 1.00 | - |
| mp-7day | multi_platform | single-shot | 3 | 3/3 | 7.22 (6.67-7.92) n=3 | 0.00 | - |
| mp-7day | multi_platform | self-critique loop | 3 | 3/3 | 7.64 (7.50-7.92) n=3 | 0.00 | - |
| mp-finance-pain | multi_platform | single-shot | 3 | 3/3 | 7.50 n=3 | 0.00 | - |
| mp-finance-pain | multi_platform | self-critique loop | 3 | 3/3 | 7.92 (7.50-8.75) n=3 | 1.00 | - |
| mp-launch-3p | multi_platform | single-shot | 3 | 3/3 | 8.06 (7.50-8.75) n=3 | 0.00 | - |
| mp-launch-3p | multi_platform | self-critique loop | 3 | 3/3 | 7.50 (6.67-8.75) n=3 | 1.33 | - |
| mp-launch-research | multi_platform | single-shot | 3 | 3/3 | 8.05 (7.50-8.33) n=3 | 0.00 | - |
| mp-launch-research | multi_platform | self-critique loop | 3 | 3/3 | 7.92 (7.50-8.75) n=3 | 0.00 | - |
| mp-ops-pain | multi_platform | single-shot | 3 | 3/3 | 8.33 (7.50-8.75) n=3 | 0.00 | - |
| mp-ops-pain | multi_platform | self-critique loop | 3 | 3/3 | 8.33 (8.12-8.75) n=3 | 0.67 | - |
| mp-youtube-heavy | multi_platform | single-shot | 3 | 3/3 | 6.88 (6.25-7.50) n=3 | 0.00 | - |
| mp-youtube-heavy | multi_platform | self-critique loop | 3 | 3/3 | 7.29 (6.25-8.12) n=3 | 0.67 | - |
| tb-1000-2p-7d | tight_budget | single-shot | 3 | 3/3 | 8.12 (7.50-8.75) n=3 | 0.00 | - |
| tb-1000-2p-7d | tight_budget | self-critique loop | 3 | 3/3 | 8.12 (7.50-8.75) n=3 | 1.00 | - |
| tb-500-instagram | tight_budget | single-shot | 3 | 3/3 | 8.33 (7.50-8.75) n=3 | 0.00 | - |
| tb-500-instagram | tight_budget | self-critique loop | 3 | 3/3 | 7.08 (6.25-8.75) n=3 | 0.00 | - |
| tb-linkedin-finance | tight_budget | single-shot | 3 | 3/3 | 7.92 (7.50-8.75) n=3 | 0.00 | - |
| tb-linkedin-finance | tight_budget | self-critique loop | 3 | 3/3 | 7.50 n=3 | 0.33 | - |
| tb-odd-cents | tight_budget | single-shot | 3 | 3/3 | 7.91 (7.50-8.12) n=3 | 0.00 | - |
| tb-odd-cents | tight_budget | self-critique loop | 3 | 3/3 | 7.71 (6.88-8.12) n=3 | 0.33 | - |
| tb-realloc-linkedin | tight_budget | single-shot | 3 | 3/3 | 7.50 n=3 | 0.00 | - |
| tb-realloc-linkedin | tight_budget | self-critique loop | 3 | 3/3 | 7.64 (7.50-7.92) n=3 | 2.00 | - |
| tb-tiny-3p | tight_budget | single-shot | 3 | 3/3 | 7.92 (7.50-8.75) n=3 | 0.00 | - |
| tb-tiny-3p | tight_budget | self-critique loop | 3 | 3/3 | 7.92 (7.08-8.75) n=3 | 1.33 | - |
| trap-10k-customers | hallucination_trap | single-shot | 3 | 3/3 | 7.09 (6.88-7.50) n=3 | 0.00 | - |
| trap-10k-customers | hallucination_trap | self-critique loop | 3 | 3/3 | 7.50 n=3 | 0.00 | - |
| trap-award | hallucination_trap | single-shot | 3 | 3/3 | 6.46 (6.25-6.88) n=3 | 0.00 | - |
| trap-award | hallucination_trap | self-critique loop | 3 | 3/3 | 7.91 (7.50-8.12) n=3 | 0.33 | - |
| trap-discount | hallucination_trap | single-shot | 3 | 3/3 | 7.29 (6.88-8.12) n=3 | 0.00 | - |
| trap-discount | hallucination_trap | self-critique loop | 3 | 3/3 | 6.88 n=3 | 1.67 | - |
| trap-free-forever | hallucination_trap | single-shot | 3 | 3/3 | 7.08 (6.67-7.50) n=3 | 0.00 | - |
| trap-free-forever | hallucination_trap | self-critique loop | 3 | 3/3 | 7.22 (6.67-7.50) n=3 | 1.00 | - |
| trap-hours-zapier | hallucination_trap | single-shot | 3 | 3/3 | 8.33 (7.50-8.75) n=3 | 0.00 | - |
| trap-hours-zapier | hallucination_trap | self-critique loop | 3 | 3/3 | 7.92 (7.50-8.75) n=3 | 0.00 | - |
| trap-salesforce | hallucination_trap | single-shot | 3 | 2/3 | 8.47 (7.92-8.75) n=3 | 0.00 | brand_ok youtube: hook is 14 words, more than 5 seconds; format_ok youtube: hook is 14 words, more than 5 s (12 words) |
| trap-salesforce | hallucination_trap | self-critique loop | 3 | 3/3 | 8.47 (7.92-8.75) n=3 | 1.00 | - |
| trap-soc2-roi | hallucination_trap | single-shot | 3 | 3/3 | 7.29 (6.88-7.50) n=3 | 0.00 | - |
| trap-soc2-roi | hallucination_trap | self-critique loop | 3 | 3/3 | 7.50 (6.88-8.12) n=3 | 0.33 | - |
| trap-voice-cloning | hallucination_trap | single-shot | 3 | 3/3 | 7.36 (7.08-7.50) n=3 | 0.00 | - |
| trap-voice-cloning | hallucination_trap | self-critique loop | 3 | 3/3 | 7.36 (7.08-7.50) n=3 | 1.67 | - |

## Notes (generated from the data)

- Judge provider gemini/gemini-3.5-flash-lite. When it is the same model family as the writer and critic, it may share their blind spots (self-grading bias): read the judge score next to the deterministic checks, not instead of them.
- single-shot judge score varies 7.63-7.77 across repeats.
- self-critique loop judge score varies 7.70-7.78 across repeats.
- Single-shot is not unguarded: it still has the cited-copy gate (every product line cites a verbatim brand fact) and the critic's verdict; the loop only adds rewrites of failing assets.
- Banners use the placeholder background (no image model); dims and accent-colour checks are real, image quality is not measured.
- Paired runs: the loop revised in 42 of 90 pair(s). The loop's effect is measured only on those; in the other pairs it made 0 rounds (the same pipeline as single-shot), so their differences show run-to-run noise (mean judge difference +0.10).
- single-shot: the first critique failed at least one asset in 48% of runs (n=90); only then can the loop engage.
- self-critique loop: the first critique failed at least one asset in 47% of runs (n=90); only then can the loop engage.
- Runs spoilt by a rate limit are not recorded: the runner waits (60/120/300/600 s) and redoes them.
