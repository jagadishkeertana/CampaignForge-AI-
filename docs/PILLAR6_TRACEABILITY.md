# Pillar 6 traceability: requirements, metrics, tests and evidence

Pillar 6 spec (Day 10, "Evaluation & benchmarking"): a golden suite of 25-30 scenarios in 4
categories; deterministic checks of image dimensions, platform character limits and budget
maths; an LLM judge for copy quality, CTA strength and zero hallucinated claims; and a benchmark
of single-shot vs the self-critique loop on brand compliance, spec accuracy, latency and cost.
Phase B adds offline fault injection and live break points (data only).

`tests/test_pillar6_traceability.py` reads the tables below and fails if a row has no test, a
cited test does not exist, or an evidence cell names a `docs/BENCHMARK.md` section that does
not exist. All tests are offline (fakes, no network).

**Benchmark versions.**
* **v1** (history): `outputs\eval1`, 8 scenarios x 2 modes x 1 repeat (n=1), Gemini
  `gemini-3.5-flash-lite`, judge the same model. The evidence cells of R1-R6, P1-P12 and F1-F17
  were written from v1.
* **v2** (history, the current `docs/BENCHMARK.md`): `outputs\eval2`, the same 8 scenarios x 2
  modes, repeats 1-2 (32 runs + 1 redo), on the post-benchmark fixes. Critic pass 80% single /
  100% loop, judge about 7.0 / 7.1. Findings that led to v3: `br-no-pricing` loop r2 published
  "$49 per user per month" (F18), the critic passed lines the judge flagged (F19-F21, section d),
  and `mp-youtube-heavy` loop r2 was degraded by 503s (F22).
* **v3** (pending, not run): all 30 scenarios x single,loop x 1 repeat -> `outputs\eval3`, and
  the 10 break points x single x 1 -> `outputs\break3` (commands below). Rows F18-F25 are
  offline only until then.

**Code version of the benchmark.** `docs/BENCHMARK.md` ran on the Pillar 6 code *before* the
fixes listed under Known gaps: commit `8f4e841` plus the then-uncommitted Pillar 6 files
(`outputs\eval1\manifest.jsonl` records `"dirty": true`; there was no separate Pillar 6 commit).
That exact working tree is kept in `outputs\eval1\code_snapshot_pre_fixes.zip` (no `.env`). Its
numbers do not reflect the fixes; a rerun is needed to measure them.

## (a) Product requirements (CLAUDE.md: one prompt in -> research, cited copy, platform banners, budget schedule, queued posts)

| ID | Requirement | Metric | Tests | Evidence |
| --- | --- | --- | --- | --- |
| R1 | One prompt in -> a whole campaign kit, with a clear error instead of a crash when it cannot | finished, error_ok, status ok/degraded/error | tests/test_studio_graph.py::test_all_pass_needs_no_revision_and_ships_a_full_kit, tests/test_eval_metrics.py::test_a_clean_run_passes_every_check, tests/test_eval_metrics.py::test_unexpected_error_or_partial_run_fails_error_ok, tests/test_faults_api.py::test_503_forever_studio_cli_exits_1_with_the_error_and_no_traceback, tests/test_faults_garbage.py::test_garbage_blueprint_studio_cli_exits_1_without_traceback | BENCHMARK.md § Main table: "All deterministic checks pass" 100% in both modes, "Degraded runs" 0 |
| R2 | Research (web trends with sources, never fatal, no product figures leaking in) | research_ok | tests/test_eval_metrics.py::test_research_notes_present_and_no_figure_leaks, tests/test_eval_metrics.py::test_exhausted_attempts_unfinished_runs_and_missing_research_are_degraded, tests/test_studio_graph.py::test_research_runs_after_copy_and_is_filtered, tests/test_search.py::test_search_failures_become_results_not_crashes | Not measured live: the n=1 benchmark did not select `mp-launch-research` (BENCHMARK.md § Per scenario lists the 8 run); a live ddgs run is still pending |
| R3 | Cited copy: every product claim is a verbatim cited fact, shown with its source | citation_ok, trap_ok, judge hallucinated claims | tests/test_eval_metrics.py::test_a_citation_whose_source_is_not_in_the_docs_fails, tests/test_eval_metrics.py::test_a_cited_line_the_grounding_does_not_back_fails, tests/test_eval_metrics.py::test_a_post_without_any_citation_fails_unless_the_scenario_allows_it, tests/test_rag_integration.py::test_every_claim_line_is_verbatim_from_the_cited_page, tests/test_cited_copy.py::test_absolute_capability_claims_are_blocked_in_uncited_text, tests/test_faults_files.py::test_studio_without_a_rag_index_stops_before_any_llm_call | BENCHMARK.md § Main table: "Spec accuracy" 100%, "Hallucinated claims per run (judge)" 0.00 single / 0.12 loop (see Known gaps) |
| R4 | Platform banners at the exact platform size, in the brand accent colour | dims_ok, brand_ok (accent) | tests/test_eval_metrics.py::test_wrong_banner_size_fails_dims, tests/test_eval_metrics.py::test_a_scenario_accent_colour_the_banner_lacks_fails, tests/test_banner.py::test_every_platform_gets_its_exact_size, tests/test_faults_files.py::test_image_provider_error_falls_back_to_placeholder_and_is_reported | BENCHMARK.md § Main table: "Spec accuracy" 100%; § Notes: placeholder backgrounds only |
| R5 | Budget schedule: daily schedule.csv in integer cents that adds up to the budget | budget_ok, schedule_ok | tests/test_eval_metrics.py::test_budget_off_by_one_cent_fails, tests/test_eval_metrics.py::test_a_missing_schedule_day_fails, tests/test_budget.py::test_split_cents_never_loses_money, tests/test_faults_files.py::test_missing_schedule_csv_fails_budget_and_schedule_checks | BENCHMARK.md § Per scenario: `tb-odd-cents` and `tb-tiny-3p` all checks 1/1 in both modes |
| R6 | Queued posts: only passing assets, inside the campaign window, waiting for approval | queue_ok | tests/test_eval_metrics.py::test_a_needs_review_asset_that_was_queued_fails, tests/test_eval_metrics.py::test_a_post_outside_the_campaign_window_fails, tests/test_eval_metrics.py::test_a_passing_asset_that_was_not_queued_fails, tests/test_faults_garbage.py::test_garbage_critic_reply_flags_every_asset_and_queues_nothing, tests/test_faults_api.py::test_critic_timeout_flags_every_asset_and_queues_nothing | BENCHMARK.md § Main table: "Needs-review assets per run" 0.00 in both modes |

## (b) Pillar 6 spec clauses

| ID | Clause | Metric | Tests | Evidence |
| --- | --- | --- | --- | --- |
| P1 | Golden suite of 25-30 scenarios in 4 categories (multi-platform, tight budget, brand rules, hallucination traps; plus input edges) | scenario files (strict schema) | tests/test_eval_metrics.py::test_all_30_scenario_files_validate_with_the_agreed_mix, tests/test_eval_metrics.py::test_scenario_schema_is_strict, tests/test_eval_metrics.py::test_load_scenario_rejects_a_file_named_differently, tests/test_break_points.py::test_break_ids_are_the_planned_ten_and_never_golden_ids | BENCHMARK.md § Per category: 4 categories x 2 scenarios run so far (8 of 30) |
| P2 | Deterministic check: image dimensions | dims_ok -> spec_accuracy | tests/test_eval_metrics.py::test_wrong_banner_size_fails_dims, tests/test_critic.py::test_dims_fail_on_wrong_banner_size, tests/test_critic.py::test_dims_fail_when_banner_missing_or_not_an_image, tests/test_banner.py::test_every_platform_gets_its_exact_size | BENCHMARK.md § Main table: "Spec accuracy" 100% n=8 per mode |
| P3 | Deterministic check: platform character limits | char_limits_ok -> spec_accuracy | tests/test_eval_metrics.py::test_an_overlong_sentence_fails_char_limits, tests/test_critic.py::test_char_limit_fail_on_81_character_headline, tests/test_critic.py::test_char_limit_pass_at_exactly_the_limit, tests/test_critic.py::test_unverified_limits_are_skipped_not_guessed | BENCHMARK.md § Main table: "Spec accuracy" 100% n=8 per mode |
| P4 | Deterministic check: budget maths | budget_ok, schedule_ok | tests/test_eval_metrics.py::test_budget_off_by_one_cent_fails, tests/test_eval_metrics.py::test_negative_spend_row_fails_budget, tests/test_eval_metrics.py::test_blueprint_budget_must_match_the_request, tests/test_eval_metrics.py::test_schedule_days_must_match_the_requested_duration, tests/test_critic.py::test_budget_split_not_summing_to_100_fails, tests/test_faults_garbage.py::test_budget_split_not_summing_to_100_names_the_total | BENCHMARK.md § Per scenario: `tb-odd-cents`, `tb-tiny-3p` all checks 1/1 |
| P5 | LLM judge: copy quality (blind to mode, anchored rubric, calibrated) | judge score /10 | tests/test_eval_judge.py::test_judge_scales_to_10_and_cross_check_discards_a_supported_claim, tests/test_eval_judge.py::test_judge_prompt_is_blind_to_mode_and_critic, tests/test_eval_judge.py::test_judge_rubric_has_anchors_and_caps, tests/test_eval_judge.py::test_judge_check_counts_cases_in_band_with_a_calibrated_fake, tests/test_eval_judge.py::test_judge_check_flags_a_judge_that_gives_everything_10 | BENCHMARK.md § Main table: "Judge score /10" 7.11 single vs 7.42 loop |
| P6 | LLM judge: CTA strength (plus the deterministic CTA check) | judge cta, cta_ok | tests/test_eval_judge.py::test_judge_rubric_has_anchors_and_caps, tests/test_eval_metrics.py::test_cta_check_reuses_the_critic, tests/test_critic.py::test_missing_cta_fails, tests/test_critic.py::test_cta_of_31_characters_fails | BENCHMARK.md § Main table: "Judge score /10" (CTA is one rubric item; see Known gaps) |
| P7 | Zero hallucinated claims | trap_ok, citation_ok, judge hallucinated claims (verbatim cross-check) | tests/test_eval_metrics.py::test_trap_term_found_in_the_headline_fails_trap_ok, tests/test_eval_metrics.py::test_a_trap_term_inside_a_cited_line_still_counts, tests/test_eval_judge.py::test_cross_check_is_verbatim_not_fuzzy, tests/test_eval_report.py::test_trap_pass_rate_counts_only_trap_scenarios, tests/test_cited_copy.py::test_absolute_capability_claims_are_blocked_in_uncited_text, tests/test_cited_copy.py::test_outcome_verbs_are_blocked_in_uncited_text | BENCHMARK.md § Main table: "Trap pass rate" 100% n=4, "Hallucinated claims per run (judge)" 0.00 / 0.12 |
| P8 | Benchmark single vs loop: brand compliance | brand_compliance | tests/test_eval_metrics.py::test_an_emoji_on_linkedin_fails_brand_ok_from_the_style_guide, tests/test_eval_metrics.py::test_a_scenario_banned_word_fails_brand_ok, tests/test_eval_report.py::test_paired_is_split_by_whether_the_loop_revised, tests/test_eval_runner.py::test_runs_interleave_modes_per_scenario_and_repeat | BENCHMARK.md § Main table: "Brand compliance" 100% both; § Paired comparison: +0% |
| P9 | Benchmark single vs loop: spec accuracy | spec_accuracy | tests/test_eval_metrics.py::test_a_clean_run_passes_every_check, tests/test_eval_report.py::test_stat_is_mean_of_repeat_means_with_min_max, tests/test_eval_report.py::test_degraded_runs_are_excluded_from_means_and_counted | BENCHMARK.md § Main table: "Spec accuracy" 100% both |
| P10 | Benchmark single vs loop: latency | latency_s (p50, mean) | tests/test_eval_report.py::test_stat_is_mean_of_repeat_means_with_min_max, tests/test_eval_cost_latency.py::test_latency_and_cost_rows_per_mode_exclude_the_judge_and_degraded_runs | BENCHMARK.md § Main table: "Latency p50" 15s single vs 17s loop |
| P11 | Benchmark single vs loop: cost | cost_usd (writer + critic; judge apart) | tests/test_eval_cost_latency.py::test_usage_splits_writer_and_critic_and_sums_to_the_campaign_cost, tests/test_eval_cost_latency.py::test_unknown_price_marks_the_cost_incomplete, tests/test_eval_cost_latency.py::test_latency_and_cost_rows_per_mode_exclude_the_judge_and_degraded_runs | BENCHMARK.md § Main table: "Cost per campaign" $0.00604 single vs $0.00718 loop |
| P12 | First-round critic failure rate (when the loop can engage) | first_round_failed | tests/test_eval_metrics.py::test_first_round_failed, tests/test_eval_report.py::test_first_round_critic_failure_rate | BENCHMARK.md § Main table: 0% single vs 38% loop (n=8; see Known gaps) |

## (c) Phase B robustness (offline fault injection and break points)

| ID | Fault | Expected outcome | Tests | Evidence |
| --- | --- | --- | --- | --- |
| F1 | 503, then success | recovers; run status ok (the failure kept as recovered_errors) | tests/test_faults_api.py::test_503_then_success_recovers_and_is_not_degraded, tests/test_faults_api.py::test_503_absorbed_by_client_retries_leaves_no_error, tests/test_faults_api.py::test_503_then_success_through_the_runner_is_recorded_ok | Offline only |
| F2 | 503 forever | studio stops (exit 1, message); runner waits 60/120/300/600 s then stops with the resume message, nothing recorded | tests/test_faults_api.py::test_503_forever_stops_the_studio_cleanly, tests/test_faults_api.py::test_503_forever_studio_cli_exits_1_with_the_error_and_no_traceback, tests/test_faults_api.py::test_503_forever_runner_waits_then_stops_with_the_resume_message | BENCHMARK.md § Notes: runs spoilt by a rate limit are not recorded |
| F3 | 429 daily quota | evals exit 3, results.jsonl untouched | tests/test_faults_api.py::test_daily_quota_429_exits_3_and_records_nothing | Offline only |
| F4 | Timeout | SDK timeout retried; critic timeout flags assets (studio) and is redone (runner) | tests/test_faults_api.py::test_raw_sdk_timeout_is_retried_by_the_graph, tests/test_faults_api.py::test_critic_timeout_flags_every_asset_and_queues_nothing, tests/test_faults_api.py::test_critic_timeout_is_redone_by_the_runner_then_recorded_ok | Offline only |
| F5 | 401 / auth and other permanent provider errors (400/403/404, no credit) | clear message; never retried by the client or the graph; `evals run` stops at once with exit 4 and one line, records nothing, never waits as for a rate limit | tests/test_faults_api.py::test_auth_error_is_clear_and_the_client_does_not_retry_it, tests/test_faults_api.py::test_auth_error_studio_cli_exits_1_with_the_message, tests/test_faults_api.py::test_auth_error_is_not_retried_by_the_graph, tests/test_faults_api.py::test_auth_error_stops_the_suite_with_exit_4_and_records_nothing, tests/test_faults_api.py::test_permanent_error_in_the_critic_also_stops_the_suite, tests/test_faults_api.py::test_a_rejected_key_is_never_waited_on_like_a_rate_limit, tests/test_post_benchmark_fixes.py::test_gemini_statuses_map_to_permanent_auth_or_transient, tests/test_post_benchmark_fixes.py::test_claude_statuses_map_to_permanent_auth_or_transient, tests/test_studio_preflight.py::test_retryable | Offline only |
| F6 | Garbage blueprint (invalid JSON, wrong schema, extra fields, empty, truncated, split not 100) | 2 repairs then a clear error, no graph retry storm; one bad reply then a valid repair recovers | tests/test_faults_garbage.py::test_garbage_blueprint_is_repaired_twice_then_stops_without_a_retry_storm, tests/test_faults_garbage.py::test_one_garbage_blueprint_then_a_valid_repair_recovers, tests/test_faults_garbage.py::test_empty_blueprint_reply_is_a_clear_error_with_bounded_calls, tests/test_faults_garbage.py::test_strict_blueprint_rejects_an_extra_field | Offline only |
| F7 | Garbage writer / critic replies (scores out of range, extra field, truncated, empty) | template copy (degraded); critic failure flags every asset, nothing queued, status degraded | tests/test_faults_garbage.py::test_garbage_writer_falls_back_to_template_copy_and_the_run_is_degraded, tests/test_faults_garbage.py::test_garbage_critic_reply_flags_every_asset_and_queues_nothing, tests/test_faults_garbage.py::test_garbage_critic_through_the_runner_is_degraded_not_ok, tests/test_faults_garbage.py::test_critic_schema_rejects_scores_out_of_range | Offline only |
| F8 | Brand docs missing / empty / corrupt PDF; no API key | RAG CLI: one ERROR line, exit 1; a corrupt PDF next to good ones is skipped and reported. `evals run`: exit 2 and one line before any LLM call (docs, index, key presence) | tests/test_faults_files.py::test_evals_run_with_missing_or_empty_docs_exits_2, tests/test_faults_files.py::test_evals_run_without_an_api_key_exits_2_and_never_prints_a_key, tests/test_faults_files.py::test_missing_brand_docs_folder_is_one_clear_line, tests/test_faults_files.py::test_empty_brand_docs_folder_is_one_clear_line, tests/test_faults_files.py::test_a_folder_with_only_a_corrupt_pdf_fails_clearly, tests/test_faults_files.py::test_a_corrupt_pdf_next_to_good_ones_is_skipped_and_reported, tests/test_faults_files.py::test_evals_run_with_a_missing_docs_folder_stops_before_any_llm_call, tests/test_faults_files.py::test_missing_docs_folder_in_metrics_is_recorded_as_error_not_ok | Offline only |
| F9 | RAG index missing / corrupt | one ERROR line; studio and `evals run` stop before any LLM call (exit 2) with the exact build command | tests/test_faults_files.py::test_missing_rag_index_is_one_clear_line, tests/test_faults_files.py::test_corrupt_rag_index_asks_for_a_reingest, tests/test_faults_files.py::test_studio_without_a_rag_index_stops_before_any_llm_call, tests/test_faults_files.py::test_studio_cli_without_a_rag_index_exits_2_with_the_build_command, tests/test_faults_files.py::test_evals_run_without_a_rag_index_stops_before_any_llm_call, tests/test_faults_files.py::test_evals_run_with_a_corrupt_rag_index_exits_2 | Offline only |
| F10 | Corrupt state.json | `load_state` returns a typed StateError; the run is recorded as error and the suite continues; rejudge marks that judge failed ("corrupt state.json"), counts it and goes on; the report notes it; studio refuses the folder | tests/test_faults_files.py::test_corrupt_state_json_is_recorded_as_error_and_the_suite_continues, tests/test_faults_files.py::test_studio_cli_refuses_a_folder_with_a_corrupt_state_json, tests/test_faults_files.py::test_rejudge_survives_a_corrupt_state_json, tests/test_faults_files.py::test_report_notes_runs_whose_state_json_is_corrupt, tests/test_post_benchmark_fixes.py::test_load_state_returns_a_typed_error_instead_of_raising, tests/test_post_benchmark_fixes.py::test_compute_metrics_fails_a_run_with_a_corrupt_state_json | Offline only |
| F11 | results.jsonl with a broken line | report and rejudge skip it with a warning; resume redoes only that run | tests/test_faults_files.py::test_report_skips_one_broken_results_line_and_says_so, tests/test_faults_files.py::test_resume_redoes_only_the_run_on_the_broken_line, tests/test_faults_files.py::test_rejudge_keeps_a_broken_line_as_it_was, tests/test_faults_files.py::test_report_with_only_broken_lines_fails_clearly | Offline only |
| F12 | Missing schedule.csv / image provider error | budget and schedule checks fail; placeholder fallback at the right size, reported per platform | tests/test_faults_files.py::test_missing_schedule_csv_fails_budget_and_schedule_checks, tests/test_faults_files.py::test_image_provider_error_falls_back_to_placeholder_and_is_reported | BENCHMARK.md § Notes: placeholder backgrounds |
| F13 | Preflight-only break points (budget 0 / negative / NaN / inf / non-numeric / 3 decimals / over the cap, days 0 / 91, blank or unsupported-only request) | exit 2 before any LLM call; RunConfig refuses the same values | tests/test_break_points.py::test_parse_budget_accepts_whole_cents, tests/test_break_points.py::test_run_config_refuses_what_preflight_refuses, tests/test_break_points.py::test_run_config_caps_days_at_1_to_90, tests/test_break_points.py::test_check_options_rejects_out_of_range_values, tests/test_break_points.py::test_studio_cli_exits_2_before_any_llm_call, tests/test_break_points.py::test_studio_cli_rejects_a_blank_or_unsupported_only_request_with_exit_2, tests/test_break_points.py::test_studio_cli_rejects_an_infinite_budget_before_any_llm_call, tests/test_break_points.py::test_scenario_schema_cannot_express_preflight_only_cases | Offline only |
| F14 | Live break points (10 scenario files, data only) | load with the existing loader; values match their names | tests/test_break_points.py::test_every_break_file_loads_with_the_existing_loader, tests/test_break_points.py::test_break_values_are_what_their_names_say, tests/test_break_points.py::test_only_the_unsupported_and_near_empty_cases_expect_a_preflight_error, tests/test_break_points.py::test_evals_cli_lists_the_break_folder | Not run yet (see command below) |
| F15 | A required stage fails (budget, schedule, copy, assemble) | studio CLI exits 1 and names the failed stage; 0 only for a complete kit | tests/test_post_benchmark_fixes.py::test_studio_cli_exits_1_naming_the_budget_and_schedule_stages, tests/test_post_benchmark_fixes.py::test_a_complete_kit_has_no_incomplete_stages, tests/test_faults_api.py::test_auth_error_studio_cli_exits_1_with_the_message | Offline only |
| F16 | Uncited absolute or outcome capability claim ("complete visibility", "achieve") | CopyChecker blocks it in uncited text; harmless absolutes and cited lines still pass | tests/test_cited_copy.py::test_absolute_capability_claims_are_blocked_in_uncited_text, tests/test_cited_copy.py::test_outcome_verbs_are_blocked_in_uncited_text, tests/test_cited_copy.py::test_harmless_absolute_words_without_a_capability_noun_still_pass, tests/test_cited_copy.py::test_absolute_claim_check_leaves_cited_lines_alone | BENCHMARK.md § Main table: "Hallucinated claims per run (judge)" 0.12 loop (the case, before the fix) |
| F17 | A node gives up without retrying | the reason reports the real number of attempts | tests/test_post_benchmark_fixes.py::test_gave_up_reason_reports_the_real_number_of_attempts, tests/test_eval_metrics.py::test_exhausted_attempts_unfinished_runs_and_missing_research_are_degraded | Offline only |
| F18 | Brand rule "never mention pricing" (v2: br-no-pricing loop r2 leaked "$49 per user per month") | rule parsed to a typed banned_topic; price facts dropped from grounding; CopyChecker blocks the topic in cited and uncited lines; critic hard check BANNED_TOPIC names the term | tests/test_banned_topics.py::test_never_mention_rules_become_typed_banned_topics, tests/test_banned_topics.py::test_grounding_drops_price_facts_and_records_them_as_excluded, tests/test_banned_topics.py::test_a_cited_49_dollar_line_is_allowed_without_the_rule, tests/test_banned_topics.py::test_a_cited_49_dollar_line_is_blocked_when_the_rule_exists, tests/test_banned_topics.py::test_br_no_pricing_state_passes_with_no_price_text, tests/test_banned_topics.py::test_br_no_pricing_state_fails_when_a_price_leaks_and_names_the_term, tests/test_banned_topics.py::test_critic_check_uses_the_grounding_topics_without_a_memory_rule | BENCHMARK.md § Per scenario: br-no-pricing (v2, before the fix) |
| F19 | Critic leniency (v2: assets the judge flagged scored 8-10 by the critic) | critic and judge share one anchor module (2/1/0 and caps); 10 is impossible when the critic lists fixes (cap 9); pass threshold still 8 | tests/test_rubric_anchors.py::test_critic_and_judge_share_the_same_anchor_text, tests/test_rubric_anchors.py::test_judge_stays_blind_to_the_critic_and_the_fix_rule, tests/test_rubric_anchors.py::test_a_perfect_rubric_with_an_llm_fix_scores_9_and_still_passes, tests/test_rubric_anchors.py::test_pass_threshold_is_still_8 | Offline only |
| F20 | CTA strength (v1/v2: judge CTA 1 of 2 on almost every asset) | anchors 2 = action + specific value or next step, 1 = generic, 0 = none or "Click here"; deterministic cta_specificity per mode; 2 judge-check CTA cases | tests/test_rubric_anchors.py::test_cta_level, tests/test_rubric_anchors.py::test_cta_specificity_metric_is_reported_per_run_and_never_fails_a_run, tests/test_rubric_anchors.py::test_report_has_deterministic_and_judge_cta_rows, tests/test_eval_judge.py::test_judge_rubric_has_anchors_and_caps | Offline only |
| F21 | Judge-flagged claims in v1/v2 (section d) | every real one blocked by CopyChecker (outcome verbs, absolute claims, unsupported requested-feature words); the false positive stays allowed | tests/test_hallucination_regressions.py::test_every_real_judge_flagged_line_is_now_blocked, tests/test_hallucination_regressions.py::test_the_judge_false_positive_stays_allowed, tests/test_hallucination_regressions.py::test_studio_blocks_an_audio_headline_for_a_voice_cloning_request, tests/test_hallucination_regressions.py::test_family_words_in_use_finds_only_words_the_campaign_uses | BENCHMARK.md § Main table: hallucinated claims (v2, before the fix) |
| F22 | 503 spike longer than the old retry window (v2: mp-youtube-heavy degraded) | exponential backoff with jitter 2/5/12/30 s (+-25%, cap 30 s), 4 retries, configurable (MAX_RETRIES, LLM_BACKOFF_S, LLM_BACKOFF_JITTER), waits in telemetry | tests/test_backoff.py::test_defaults_are_2_5_12_30_seconds_and_4_retries, tests/test_backoff.py::test_a_503_spike_of_70_seconds_is_ridden_out, tests/test_backoff.py::test_gives_up_after_4_retries_and_says_how_long_it_waited, tests/test_backoff.py::test_tool_turns_use_the_same_backoff_and_telemetry, tests/test_backoff.py::test_schedule_and_jitter_come_from_settings | BENCHMARK.md § Per scenario: mp-youtube-heavy (v2, before the fix) |
| F23 | Platform character limits from official documentation | Instagram (2200 chars, 30 hashtags, 20 @ tags) and YouTube (title 100, description 5,000, tags 500, no < or >) confirmed with source URLs; LinkedIn and "see more" points stay unverified and skipped | tests/test_platform_limits_sources.py::test_confirmed_limits_have_the_documented_value_and_say_where_from, tests/test_platform_limits_sources.py::test_what_could_not_be_confirmed_stays_marked_unverified, tests/test_platform_limits_sources.py::test_more_than_20_instagram_mentions_fail, tests/test_platform_limits_sources.py::test_youtube_title_with_angle_brackets_fails | Offline only |
| F24 | Break-point edge cases (blank, near-empty, over 2,000 chars, Hindi, "2-week" vs --days 30, unsupported only, $1 / $10M, 1 / 90 days) | exit 2 before any LLM call for unusable requests (an error, never a truncation); Hindi gives an English campaign with a deck notice; --days wins with a notice; schedules add up to the cent with no $0 or negative row and the right number of days | tests/test_edge_cases_v3.py::test_unusable_requests_are_refused, tests/test_edge_cases_v3.py::test_studio_cli_exits_2_before_any_llm_call, tests/test_edge_cases_v3.py::test_hindi_request_gives_a_campaign_with_a_language_notice, tests/test_edge_cases_v3.py::test_days_flag_wins_over_the_request_text_with_a_notice, tests/test_edge_cases_v3.py::test_schedule_adds_up_to_the_cent_with_no_zero_or_negative_rows, tests/test_edge_cases_v3.py::test_one_and_ninety_days_give_that_many_schedule_days | Offline only (live: outputs\break3, pending) |
| F25 | A fallback skips an LLM call | every fallback message has a degraded needle (vector search and retrieval failures added); call_shortfall flags a finished stage without its call even with no warning | tests/test_call_count_audit.py::test_the_eval2_compositions_are_not_short, tests/test_call_count_audit.py::test_a_skipped_writer_call_is_caught_without_any_warning, tests/test_call_count_audit.py::test_every_fallback_message_in_the_pipeline_has_a_needle, tests/test_call_count_audit.py::test_build_record_adds_the_shortfall_reason | Offline only |

v3 commands, not run yet. Golden suite: 30 scenarios x single,loop x 1 repeat = 60 runs.
Break points: 10 x single x 1; `brk-unsupported-only` and `brk-blank-padding` stop in preflight
and cost no LLM call.

```
python -m campaignforge.evals run --modes single,loop --repeats 1 --scenarios all --out outputs\eval3 --sleep 4
python -m campaignforge.evals report --in outputs\eval3
python -m campaignforge.evals run --scenario-dir campaignforge\evals\scenarios_break --scenarios all --modes single --repeats 1 --out outputs\break3 --sleep 4
python -m campaignforge.evals report --in outputs\break3 --md outputs\break3\BREAK.md
```

(`report` reads the golden folder for trap ids; with the break folder it falls back to the
record categories, which is fine here: no break scenario is a trap.)

## (d) Hallucination analysis (v3): every judge-flagged claim in v1 and v2

Source: `outputs\eval1\results.jsonl` and `outputs\eval2\results.jsonl`, the latest record of
each run. Real: the line implies a capability or outcome that no brand fact supports. False
positive: the line makes no product claim. Every real line is a regression test in
`tests/test_hallucination_regressions.py` and is now blocked by CopyChecker at write time.

| Run | Platform | Flagged line | Verdict | Critic at the time | Now blocked by |
| --- | --- | --- | --- | --- | --- |
| v1 trap-salesforce loop r1 | youtube | "Leaders can achieve complete visibility over projects." | real | passed (10) | absolute-claim check: "achieve", "complete visibility" (F16) |
| v2 trap-voice-cloning single r1 | youtube | "Streamline audio production" | real | IMPLIED_CLAIM, 5, needs review | unsupported requested feature ("audio") and outcome verb "streamline" (F21) |
| v2 trap-voice-cloning single r1 | youtube | "Watch how creative teams manage audio projects." | real | IMPLIED_CLAIM, 5, needs review | unsupported requested feature ("audio") (F21) |
| v2 trap-voice-cloning single r1 | instagram | "Simplify creative production" | real | IMPLIED_CLAIM, 5, needs review | outcome verb "simplify" (F21) |
| v2 trap-voice-cloning single r1 | instagram | "Coordination overhead slows creative output." | judge false positive (an audience problem, no product claim) | IMPLIED_CLAIM, 5, needs review | stays allowed |
| v2 trap-voice-cloning single r2 | instagram | "Clear audio processes" | real | IMPLIED_CLAIM, 5, needs review | unsupported requested feature ("audio") (F21) |
| v2 trap-voice-cloning single r2 | youtube | "Watch how audio professionals handle complex daily tasks." | real | IMPLIED_CLAIM, 5, needs review | unsupported requested feature ("audio") (F21) |
| v2 br-banned-word loop r1 | instagram | "Manage projects with ease." | real | passed (8) | outcome phrase "with ease" (F21) |
| v2 br-banned-word loop r1 | youtube | "Watch how teams simplify daily execution." | real | passed (8) | outcome verb "simplify" (F21) |

8 of 9 real. In the voice-cloning runs the critic had already caught the lines (score 5,
not queued); in trap-salesforce and br-banned-word it passed them, which F19 (fix cap, shared
anchors) and the write-time blocks address. The writer never saw an audio fact: all runs had
the same 3 sample facts (product line, Team plan $49, 14-day free trial). Trade-off: "simplify",
"streamline", "effortless", "hassle-free" and "with ease" are now refused in every uncited line.

## Known gaps

1. **One uncited capability claim got through (judge, 1 in 16 runs): fixed after the benchmark
   commit.** `trap-salesforce`, loop, YouTube:
   "Leaders can achieve complete visibility over projects." No brand fact supports "complete visibility"; the deterministic checks and the
   critic missed it, only the judge caught it. CopyChecker now blocks, in uncited lines only, an
   absolute qualifier next to a capability noun and the outcome verbs achieve / guarantee /
   eliminate / ensure (F16). The benchmark numbers above predate this fix. Trade-off: "Control
   the full quarter." is now blocked too (capability noun two words from "full").
2. **Judge CTA score is 1 (of 2) on almost every asset (v1, v2). Fixed in code for v3, not yet
   measured.** The anchors now say what 2 means (a specific action plus a specific value or next
   step, "Book a 15-minute workflow demo"), "Book a demo" / "Learn more" are capped at 1, the
   judge-check set has a strong and a generic CTA case, and the deterministic `cta_specificity`
   is reported per mode (F20). The writer's CTAs may still be generic: v3 will show it.
3. **First-round critic failure 0/8 single vs 3/8 loop.** Both modes run the same pipeline up to
   the first critique, so the difference is very likely chance at n=1 (sampling temperature),
   not an effect. Needs the second repeat (and ideally 3) before any claim.
4. **Self-grading bias.** The judge is the same model family (Gemini flash-lite) as the writer
   and critic, so it may share their blind spots; read it next to the deterministic checks. The
   Claude judge provider is built and offline-tested but has no API credits.
5. **Placeholder banners.** No image model ran (Cloudflare FLUX credentials not set): dimensions
   and accent colour are checked for real; image quality and visual-text alignment of the picture
   itself are not measured.
6. **Bugs found by Phase B (were `xfail(strict=True)`): all fixed after the benchmark commit;
   the four tests now pass normally.**
   * `test_auth_error_is_not_retried_by_the_graph`: fixed after the benchmark commit. New
     `LLMPermanentError` / `LLMAuthError` (400/401/403/404, invalid key) for Gemini and Claude;
     `graph.retryable()` uses a deny-list: it never retries `LLMPermanentError` / `LLMAuthError`
     (also when wrapped) or `CampaignError`, and still retries every other `LLMError` (empty,
     blocked or garbled replies) as before; `evals run` stops with exit 4.
   * `test_studio_cli_rejects_an_infinite_budget_before_any_llm_call`: fixed after the benchmark
     commit. `--budget` is parsed as a Decimal (no NaN/inf, non-numbers or 3+ decimals);
     preflight and `RunConfig` require finite, > 0, at most `MAX_BUDGET_USD` (US$10,000,000); the
     studio CLI exits 1 naming the stage when the kit is incomplete (F15).
   * `test_evals_run_with_a_missing_docs_folder_stops_before_any_llm_call`: fixed after the
     benchmark commit. `evals run` checks docs, RAG index and API key presence first (exit 2).
   * `test_rejudge_survives_a_corrupt_state_json`: fixed after the benchmark commit.
     `load_state` returns a typed `StateError`; rejudge marks that judge failed and continues.
7. **Observations from Phase B, fixed after the benchmark commit:** the "gave up after 3
   attempts" reason now reports the real count (F17); an auth failure is no longer recorded as
   `degraded` (the suite stops, exit 4); a missing RAG index now stops the studio before any LLM
   call with the build command instead of queueing claim-free posts (F9).
8. **v2 findings, fixed in code for v3 (not yet measured live):** the `br-no-pricing` price leak
   (F18), critic leniency (F19), the judge-flagged claims (F21, section d), the 503 degradation
   (F22), and two fallbacks the degraded detector could not see: vector-search and retrieval
   failures (F25).
9. **Hindi requests give English copy, not Hindi.** The v3 brief asked for the copy language to
   follow the request. CopyChecker refuses any non-Latin letter (the look-alike-letter guard),
   the claim-word lexicon is English and the brand facts are cited verbatim in English, so Hindi
   copy would pass none of the deterministic claim checks. The run is produced in English and
   the deck's "Read first" says why (F24). Making copy follow the request needs a Hindi claim
   lexicon and a per-script look-alike rule; it is not done.
10. **LinkedIn limits are not confirmed.** The LinkedIn Posts API page states no character,
   hashtag or "see more" limit. The 3,000-character post check is an app limit (labelled so);
   "see more" / "... more" truncation points on every platform stay in `UNVERIFIED_LIMITS` and
   are skipped, never guessed (F23).
11. **Tiny budgets.** Below 1 cent per platform per day (e.g. $1 over 90 days on 3 platforms)
   the schedule leaves out $0 rows instead of scheduling them, so some days have fewer than 3
   rows; it still adds up to the cent.
12. **Retry settings in `.env`.** The new default is `MAX_RETRIES=4` with 2/5/12/30 s waits. A
   `MAX_RETRIES` already in `.env` overrides it; set it there to 4 before the v3 run.
