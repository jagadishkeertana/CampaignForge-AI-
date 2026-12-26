# Pillar 7 traceability: every requirement, where it lives, and the test that proves it

Spec (Pillar 7, "Multi-agent studio + UI"): a Creative Director supervises a Market & Trend
Researcher, a Social Copy & Scriptwriter, a Visual Designer and a Campaign Strategist & QA;
a FastAPI + Streamlit UI shows live agent progress, banners beside their copy, and a zip
(banners/, copy_deck.md, schedule.csv); a Dockerfile builds and runs it.

`tests/test_pillar7_traceability.py` reads the table below and fails if a row has no test, a
listed test does not exist, or a listed code file is missing. Every test is offline: fake LLMs,
fake search, fake FLUX opener, no keys and no `.env`.

Status values:
- **verified offline**: proven by the listed tests with fakes.
- **needs live check**: the offline tests pass, but the current code has not been run against
  the real service (Gemini, DuckDuckGo, Cloudflare FLUX); run the live commands below.
- **verified live (date)**: a live run on that date showed it; the evidence is under "Live evidence".
- **NOT VERIFIED (build planned after live testing)**: allowed for Docker rows only; no row uses it now. A Docker row may say verified live only
  with an evidence entry that names the build and the check result.

| # | Clause | Code | Tests | Status |
| --- | --- | --- | --- | --- |
| 1 | Creative Director interprets the brief (blueprint, plan steps, stated assumptions) | campaignforge/studio/graph.py (director, make_plan) | tests/test_studio_graph.py::test_plan_lists_every_step_and_format, tests/test_studio_preflight.py::test_q1_assumed_budget_and_duration_come_first | verified live (2026-12-18) |
| 2 | Creative Director delegates via typed shared state (Pydantic CampaignState, pure decide/route) | campaignforge/studio/state.py, campaignforge/studio/graph.py (decide, route) | tests/test_studio_graph.py::test_route_table, tests/test_state.py::test_reducers_append_inside_a_langgraph_run | verified offline |
| 3 | Creative Director handles tool/API failures: a worker failing once is retried and recovers | campaignforge/studio/graph.py (retryable, MAX_ATTEMPTS) | tests/test_pillar7_requirements.py::test_worker_failing_once_is_retried_and_recovers, tests/test_studio_graph.py::test_designer_failure_is_retried_then_degrades_to_placeholder, tests/test_studio_preflight.py::test_q7_validation_error_is_not_retried | verified offline |
| 4 | Creative Director handles a permanent failure: partial kit and a clear status | campaignforge/studio/graph.py (incomplete_stages), campaignforge/api/app.py (work) | tests/test_pillar7_requirements.py::test_permanent_failure_gives_a_partial_kit_and_a_clear_status, tests/test_api.py::test_dependency_error_fails_the_run_with_its_message | verified offline |
| 5 | Creative Director assembles the kit | campaignforge/studio/graph.py (assemble, write_kit) | tests/test_studio_graph.py::test_all_pass_needs_no_revision_and_ships_a_full_kit, tests/test_pillar7_requirements.py::test_zip_has_three_banners_at_platform_sizes_plus_deck_and_schedule | verified offline |
| 6 | Researcher covers competitors, audience pain points and platform trends in three labelled sections | campaignforge/orchestrator.py (RESEARCH_SYSTEM, research, shape_research_notes) | tests/test_research_sections.py::test_prompt_asks_for_all_three_topics_and_limits, tests/test_research_sections.py::test_sections_are_capped_sourced_and_never_empty, tests/test_research_sections.py::test_no_search_results_gives_three_empty_sections | verified live (2026-12-18) |
| 7 | Researcher: at most 5 searches (2 topics + 1 per platform), 2 sourced bullets per section and per platform, nothing invented, never fatal | campaignforge/orchestrator.py (research) | tests/test_research_sections.py::test_at_most_one_search_per_topic_and_platform_reaches_the_web, tests/test_research_sections.py::test_search_failure_is_not_fatal, tests/test_research_sections.py::test_research_keeps_max_iterations_and_never_fatal_model_errors, tests/test_research_sections.py::test_failing_search_does_not_stop_the_studio | verified offline |
| 8 | Researcher runs before the copy: the writer gets only short, filtered findings, as untrusted background; product claims from the web are dropped; headings survive | campaignforge/rag/pipeline.py (filter_notes), campaignforge/studio/findings.py, campaignforge/studio/graph.py (researcher, findings_for) | tests/test_research_sections.py::test_injected_instruction_in_a_search_result_never_reaches_the_copy, tests/test_research_sections.py::test_headings_survive_filtering_and_product_claims_are_dropped, tests/test_studio_graph.py::test_research_runs_once_before_copy, tests/test_writer_findings.py::test_every_writer_request_holds_the_findings, tests/test_writer_findings.py::test_a_line_or_hashtag_with_a_competitors_name_is_dropped, tests/test_writer_findings.py::test_forbidden_subjects_are_dropped_from_lines_and_hashtags, tests/test_writer_findings.py::test_a_failed_retrieve_gives_no_research_and_no_crash, tests/test_writer_findings.py::test_excluded_web_text_reaches_the_grounding_report_and_the_deck, tests/test_writer_findings.py::test_the_report_records_exactly_what_each_request_held, tests/test_writer_findings.py::test_no_research_and_a_failed_search_leave_the_writer_request_unchanged | verified offline |
| 9 | Scriptwriter: LinkedIn post | campaignforge/studio/formats.py (build_deliverable) | tests/test_studio_graph.py::test_linkedin_post_matches_the_publish_queue_text | verified offline |
| 10 | Scriptwriter: Instagram caption + carousel | campaignforge/studio/formats.py | tests/test_studio_graph.py::test_carousel_slides_keep_cited_source_and_cta, tests/test_studio_graph.py::test_carousel_never_drops_cited_lines_when_too_long | verified offline |
| 11 | Scriptwriter: YouTube script | campaignforge/studio/formats.py | tests/test_studio_graph.py::test_youtube_script_has_30_second_beats | verified offline |
| 12 | Scriptwriter: grounded in Brand RAG with citations shown for review | campaignforge/rag/pipeline.py (BrandGrounder), campaignforge/api/app.py (citations) | tests/test_critic.py::test_backed_citation_passes, tests/test_critic.py::test_unbacked_citation_fails, tests/test_api.py::test_create_poll_to_done_and_download_the_kit | verified live (2026-12-18) |
| 13 | Designer: image prompts (unsupported capabilities stripped, critic prompt used on revision) | campaignforge/studio/graph.py (strip_unsupported, designer) | tests/test_factual_accuracy.py::test_strip_unsupported_pain_points_persona_and_visual_prompts, tests/test_studio_graph.py::test_critic_visual_prompt_is_applied_on_revision_only_where_weak | verified offline |
| 14 | Designer: image generation API (Cloudflare FLUX) + Pillow overlay of headline and CTA, in a full run with FLUX banners | campaignforge/tools/banner.py (CloudflareFluxProvider, compose) | tests/test_banner.py::test_flux_decodes_the_documented_reply, tests/test_banner.py::test_flux_sends_token_and_prompt_only_to_cloudflare, tests/test_flux_designer.py::test_headline_and_cta_are_drawn_on_the_flux_background | verified live (2026-12-18) |
| 15 | Designer: platform-sized banners, cropped not stretched (1200x628, 1080x1080, 1280x720) | campaignforge/tools/banner.py (ImageOps.fit) | tests/test_flux_designer.py::test_square_flux_image_becomes_every_platform_size_by_cropping, tests/test_pillar7_requirements.py::test_zip_has_three_banners_at_platform_sizes_plus_deck_and_schedule | verified offline |
| 16 | Designer: FLUX 401/429/timeout/garbage fall back to placeholders with a visible warning and a complete kit; CAMPAIGNFORGE_IMAGES selects the provider | campaignforge/tools/banner.py (build_banner_tool), campaignforge/api/app.py (default_deps_factory) | tests/test_flux_designer.py::test_flux_failure_falls_back_to_placeholder_with_a_warning, tests/test_flux_designer.py::test_flux_outage_still_gives_a_complete_kit_with_a_visible_warning, tests/test_flux_designer.py::test_images_setting_defaults_to_placeholder, tests/test_flux_designer.py::test_images_flux_without_keys_fails_clearly_before_any_llm_call, tests/test_flux_designer.py::test_images_setting_rejects_unknown_values | verified offline |
| 17 | Strategist & QA: 14-day calendar, days 1-14, budget split that spends the budget exactly | campaignforge/tools/budget.py, campaignforge/orchestrator.py (stage_schedule) | tests/test_pillar7_requirements.py::test_14_day_schedule_covers_days_1_to_14_and_spends_the_budget_exactly, tests/test_orchestrator.py::test_overrides_reach_the_budget | verified offline |
| 18 | Strategist & QA audits every asset | campaignforge/studio/critic.py | tests/test_critic.py::test_clean_assets_pass_with_one_llm_call_for_all_platforms, tests/test_studio_graph.py::test_always_failing_stops_after_max_rounds_and_is_not_queued | verified offline |
| 19 | Strategist & QA queues only approved (passing) posts, and they wait for human approval | campaignforge/studio/graph.py (assemble), campaignforge/tools/publisher.py | tests/test_pillar7_requirements.py::test_only_passing_posts_are_queued_and_they_wait_for_approval, tests/test_studio_graph.py::test_always_failing_stops_after_max_rounds_and_is_not_queued | verified offline |
| 20 | UI: FastAPI service (create, status, kit, banners; CLI preflight errors as 422; 404; 409) | campaignforge/api/app.py | tests/test_api.py::test_create_poll_to_done_and_download_the_kit, tests/test_api.py::test_bad_budget_is_422_with_the_cli_message, tests/test_api.py::test_unknown_id_is_404, tests/test_api.py::test_second_run_while_busy_is_409_and_kit_not_ready_is_409 | verified offline |
| 21 | UI: live agent progress while the run is still going | campaignforge/api/app.py (current_agent, job_view), ui/streamlit_app.py | tests/test_pillar7_requirements.py::test_api_reports_agent_progress_while_the_run_is_still_going, tests/test_pillar7_requirements.py::test_current_agent_is_the_worker_the_director_picked_until_it_reports_back | verified offline |
| 22 | UI: Streamlit shows banners side by side with copy, slides, script, research notes and schedule; banners are not re-downloaded on each poll | ui/streamlit_app.py | tests/test_pillar7_requirements.py::test_ui_shows_slides_script_research_and_schedule_and_caches_banners | verified offline |
| 23 | UI: zip with banners/, copy_deck.md, schedule.csv | campaignforge/studio/graph.py (write_kit), campaignforge/api/app.py (kit) | tests/test_pillar7_requirements.py::test_zip_has_three_banners_at_platform_sizes_plus_deck_and_schedule, tests/test_api.py::test_create_poll_to_done_and_download_the_kit | verified offline |
| 24 | Efficiency: research adds only its agent turns; research-off calls unchanged | campaignforge/orchestrator.py (research) | tests/test_research_sections.py::test_llm_call_budget_per_run, tests/test_research_fallback.py::test_llm_calls_per_run_are_unchanged_when_every_search_is_empty | verified offline |
| 25 | Dockerfile builds and runs: python:3.11-slim, non-root user, no .env in the image, bold font installed, ports 8000/8501 | Dockerfile, .dockerignore, docker-compose.yml | tests/test_docker_files.py::test_base_image_user_and_ports, tests/test_docker_files.py::test_bold_font_for_the_banners_is_installed, tests/test_docker_files.py::test_no_env_file_reaches_the_image, tests/test_docker_files.py::test_outputs_writable_by_the_app_user_only, tests/test_docker_files.py::test_compose_passes_keys_at_run_time_and_mounts_outputs | verified live (2026-12-22) |
| 26 | Research fix: notes keep bullets under numbered, bold or wrapped headings and wrapped links; a bullet mixing a real and an invented link is dropped | campaignforge/orchestrator.py (shape_research_notes) | tests/test_pillar7_review_fixes.py::test_usual_model_formats_keep_the_bullet_in_its_section, tests/test_pillar7_review_fixes.py::test_bullet_mixing_a_real_and_an_invented_link_is_dropped | verified offline |
| 27 | Research fix: the model sees short links (https://source/N) and code restores the real URLs in the notes | campaignforge/orchestrator.py (research, shape_research_notes) | tests/test_pillar7_review_fixes.py::test_model_sees_short_links_and_the_notes_show_the_real_url | verified offline |
| 28 | Images-setting fix: CAMPAIGNFORGE_IMAGES is read from .env as well as the process environment | campaignforge/config.py (Settings.campaignforge_images), campaignforge/api/app.py (default_deps_factory) | tests/test_pillar7_review_fixes.py::test_images_setting_is_read_from_the_env_file | verified offline |
| 29 | Headline fix: the writer gets headline guidance; an empty headline such as "Watch now" is capped at 7 so it is rewritten; a thin one gets a fix | campaignforge/studio/formats.py (COPY_GUIDANCE, headline_problem), campaignforge/studio/critic.py (EMPTY_HEADLINE_CAP), campaignforge/studio/graph.py (copywriter) | tests/test_headline_quality.py::test_headline_problem, tests/test_headline_quality.py::test_empty_headline_fails_even_when_the_llm_gives_full_marks, tests/test_headline_quality.py::test_thin_headline_gets_a_fix_but_still_passes, tests/test_headline_quality.py::test_the_writer_receives_the_copy_guidance, tests/test_headline_quality.py::test_guidance_has_no_finished_headline_to_copy, tests/test_headline_quality.py::test_headline_loses_its_full_stop | verified live (2026-12-18) |
| 30 | Designer: the Cloudflare FLUX provider returns a real image with the project's settings (one image) | campaignforge/tools/banner.py (CloudflareFluxProvider), scripts/check_flux.py | tests/test_banner.py::test_flux_decodes_the_documented_reply, tests/test_banner.py::test_flux_sends_token_and_prompt_only_to_cloudflare | verified live (2026-12-18) |
| 31 | Research fix: an empty search is retried once with a short code-built fallback query (year from the current date, at most 5 model plus 3 fallback searches, no extra LLM call); its results go through the same cleaning and source checks; two empty searches keep "No reliable results found."; a failing search never stops the run | campaignforge/orchestrator.py (research, fallback_query, RESEARCH_SYSTEM), scripts/check_research.py | tests/test_research_fallback.py::test_empty_search_triggers_exactly_one_fallback_whose_result_reaches_trends, tests/test_research_fallback.py::test_fallback_results_go_through_the_same_cleaning_and_source_check, tests/test_research_fallback.py::test_two_empty_searches_keep_no_reliable_results, tests/test_research_fallback.py::test_year_comes_from_the_current_date_never_hardcoded, tests/test_research_fallback.py::test_at_most_five_model_searches_plus_three_fallbacks, tests/test_research_fallback.py::test_failing_fallback_is_not_fatal, tests/test_research_fallback.py::test_studio_completes_when_every_search_is_empty_or_rate_limited, tests/test_research_fallback.py::test_fallback_research_text_never_reaches_the_ad_copy, tests/test_check_research.py::test_trace_shows_the_category_and_the_fallback_search | verified live (2026-12-18) |
| 32 | Research fix: the researcher gets the product category from a verified product fact and asks for competitors in that category only; the product name never reaches a web query; no fact keeps the old prompt | campaignforge/orchestrator.py (product_category, grounding_category, stage_research), scripts/check_research.py (saved_category) | tests/test_research_fallback.py::test_category_comes_from_the_identity_fact_without_the_name, tests/test_research_fallback.py::test_category_is_in_the_prompt_and_the_name_is_not_in_the_search_instruction, tests/test_research_fallback.py::test_product_name_never_reaches_a_web_query, tests/test_research_fallback.py::test_missing_category_keeps_the_old_competitor_line, tests/test_research_fallback.py::test_studio_gives_the_researcher_the_category_from_the_brand_facts, tests/test_check_research.py::test_category_comes_from_the_saved_grounding_report | verified live (2026-12-18) |
| 33 | Research provider: Tavily first (TAVILY_API_KEY, one basic-depth request per search, at most 8 per campaign), DuckDuckGo as the backup when Tavily fails or returns nothing; no key gives today's DuckDuckGo searcher; one helper picks it for the studio CLI, the API, run_campaign and check_research.py; the key never reaches errors, logs, warnings, state.json or output files, and the test suite can never send a real Tavily request | campaignforge/tools/search.py (tavily_search, with_backup, choose_searcher, searcher_from_settings), campaignforge/config.py (tavily_api_key), campaignforge/studio/cli.py, campaignforge/api/app.py, campaignforge/run_campaign.py, scripts/check_research.py | tests/test_tavily_research.py::test_success_sends_one_basic_request_with_the_bearer_header_and_maps_the_results, tests/test_tavily_research.py::test_http_errors_become_tool_errors_without_the_key, tests/test_tavily_research.py::test_timeout_is_a_tool_error, tests/test_tavily_research.py::test_garbage_reply_is_a_tool_error, tests/test_tavily_research.py::test_empty_result_is_an_empty_list, tests/test_tavily_research.py::test_failure_or_nothing_usable_falls_back_to_duckduckgo_once, tests/test_tavily_research.py::test_no_key_is_exactly_todays_duckduckgo_searcher, tests/test_tavily_research.py::test_every_entry_point_uses_the_one_helper, tests/test_tavily_research.py::test_key_never_reaches_warnings_logs_state_or_output_files, tests/test_tavily_research.py::test_a_real_tavily_request_fails_the_test_and_cannot_be_swallowed, tests/test_tavily_research.py::test_the_suite_never_sees_the_real_key, tests/test_tavily_research.py::test_at_most_eight_tavily_requests_per_research_step, tests/test_tavily_research.py::test_llm_calls_per_run_are_unchanged_with_tavily | needs live check |
| 34 | Competitor source check: with a verified category, a Competitors bullet is kept only if the title or snippet of the result it cites says the category's key phrase (derived from the category, never hardcoded) and names every company the bullet names; all dropped gives "No reliable results found."; no category, no filter. It checks what the source says, not whether the source is right | campaignforge/orchestrator.py (category_phrase, bullet_names, competitor_source_ok, shape_research_notes accept) | tests/test_tavily_research.py::test_research_keeps_only_competitors_whose_source_shows_the_category, tests/test_tavily_research.py::test_competitor_source_ok, tests/test_tavily_research.py::test_every_competitor_dropped_gives_no_reliable_results, tests/test_tavily_research.py::test_without_a_verified_category_competitors_are_not_filtered, tests/test_tavily_research.py::test_category_phrase_is_derived_from_the_verified_category, tests/test_tavily_research.py::test_stage_research_filters_with_the_grounding_category | verified offline |
| 35 | Research: a section whose searches all came back empty (or failed) gives the visible warning "Research: no results for <section>; the search engines may be blocking requests."; the run completes and no trend is invented; web text still never reaches the ad copy | campaignforge/orchestrator.py (research warn, stage_research, NO_RESULTS_WARNING) | tests/test_tavily_research.py::test_empty_searches_give_a_warning_per_empty_section_and_never_invent_a_trend, tests/test_tavily_research.py::test_no_warning_when_the_search_found_something, tests/test_tavily_research.py::test_failed_search_counts_as_empty_and_stage_research_returns_the_warning, tests/test_tavily_research.py::test_studio_shows_the_warning_and_completes_when_every_search_is_empty, tests/test_tavily_research.py::test_tavily_research_text_never_reaches_the_ad_copy | verified offline |
| 36 | Phase B fix 1: the shared rubric, writer prompt and critic ask for a specific CTA whose examples pass the copy checker | campaignforge/studio/rubric.py (CTA_ANCHOR), campaignforge/rag/pipeline.py | tests/test_phase_b_cta.py::test_every_specific_cta_example_passes_the_checker_and_scores_specific, tests/test_phase_b_cta.py::test_writer_prompt_asks_for_a_specific_cta_within_the_uncited_rules, tests/test_phase_b_cta.py::test_specific_version_of_the_preferred_cta_passes_and_the_rejected_ones_still_fail | verified live (2026-12-22) |
| 37 | Phase B fix 2: the critic no longer asks for lines the writer may not write, so a revision can be followed. It does not rescue every asset (see the live evidence) | campaignforge/studio/critic.py (vet_fixes, CRITIC_SYSTEM) | tests/test_phase_b_loop.py::test_v3_suggestions_the_writer_could_not_follow_are_dropped, tests/test_phase_b_loop.py::test_followable_fixes_and_references_reach_the_writer_unchanged, tests/test_phase_b_loop.py::test_critic_prompt_states_the_writer_rules_for_suggestions | verified offline |
| 38 | Phase B fix 3: competitor names are read correctly and an empty research section says why | campaignforge/orchestrator.py (bullet_names, stage_research) | tests/test_phase_b_research.py::test_a_verb_opening_the_description_is_not_a_company, tests/test_phase_b_research.py::test_unsupported_or_non_company_bullets_are_still_dropped, tests/test_phase_b_research.py::test_each_kind_of_empty_section_is_explained, tests/test_phase_b_research.py::test_both_uis_show_the_reason | verified live (2026-12-22) |
| 39 | Phase B fix 4: the same headline never passes on two platforms (exact text, ignoring case and punctuation; near-duplicates pass) | campaignforge/studio/critic.py (DUPLICATE_HEADLINE_CAP), campaignforge/rag/pipeline.py | tests/test_phase_b_headlines.py::test_critique_caps_the_duplicate_below_the_pass_mark_with_a_fix, tests/test_phase_b_headlines.py::test_the_v3_run_would_have_been_caught, tests/test_phase_b_headlines.py::test_template_headlines_differ_per_platform_and_pass_every_check | verified offline |
| 40 | Phase B fix 5: a missing requested feature names a feature, not words about the campaign | campaignforge/studio/critic.py (missing_features) | tests/test_phase_b_features.py::test_campaign_words_are_not_a_missing_feature, tests/test_phase_b_features.py::test_real_fake_features_are_still_reported | verified offline |
| 41 | Phase B fix 6: a critic suggestion that breaks the copy rules is dropped, recorded as a warning and never reaches the writer | campaignforge/studio/critic.py (vet_fixes) | tests/test_phase_b_cta.py::test_critique_drops_suggestions_the_checker_rejects_and_keeps_good_ones, tests/test_phase_b_cta.py::test_studio_loop_warns_and_keeps_rejected_suggestions_from_the_writer | verified live (2026-12-22) |
| 42 | Phase B fix 7: the eval manifest records uncommitted files and a hash of the code | campaignforge/evals/run.py | tests/test_phase_b_manifest.py::test_manifest_records_files_and_hash_next_to_commit, tests/test_phase_b_manifest.py::test_scoring_does_not_read_the_new_fields | verified live (2026-12-22) |
| 43 | Phase C fixes 8 and 8b: the schedule follows the split the request states; a quote from the blueprint counts only once code finds it in the request | campaignforge/tools/budget.py (detect_split, verify_quote, split_for_request), campaignforge/orchestrator.py (split_decision), scripts/check_split.py | tests/test_phase_c_split.py::test_the_v3_blueprints_now_get_a_schedule_that_follows_the_request, tests/test_phase_c_split.py::test_studio_schedule_follows_the_request_and_the_critic_passes_it, tests/test_phase_c_split_8b.py::test_every_phrasing_names_the_lead_platform, tests/test_phase_c_split_8b.py::test_a_quote_that_fails_verification_is_not_used_and_is_reported | verified live (2026-12-22) |
| 44 | Phase C fix 9: every banner carries the logo watermark; a missing logo is a warning, not an error | campaignforge/tools/banner.py, campaignforge/config.py, scripts/make_logo.py | tests/test_phase_c_logo.py::test_studio_banners_carry_the_logo, tests/test_phase_c_logo.py::test_studio_with_a_missing_logo_finishes_with_a_warning, tests/test_phase_c_logo.py::test_api_passes_the_logo_setting | verified live (2026-12-22) |
| 45 | Phase C fix 10: CTAs are specific and different on every platform; a rejected CTA never becomes the bare "Book a demo" while a specific version passes | campaignforge/rag/pipeline.py (cta_versions, SAFE_CTAS), campaignforge/studio/critic.py (DUPLICATE_CTA_CAP), scripts/check_run.py | tests/test_phase_c_cta.py::test_rejected_ctas_become_three_different_specific_ones, tests/test_phase_c_cta.py::test_duplicate_cta_is_capped_with_a_fix_naming_the_other_platform, tests/test_phase_c_cta.py::test_check_run_cta_row | verified live (2026-12-22) |
| 46 | Phase C fix 11: the budget and duration are never invented; the defaults are $5,000 and 14 days, listed as assumptions, and the entered value wins over the request | campaignforge/campaign_terms.py, campaignforge/orchestrator.py (campaign_terms_for), ui/streamlit_app.py | tests/test_phase_c_terms.py::test_no_amount_anywhere_uses_the_defaults_and_says_so, tests/test_phase_c_terms.py::test_amount_only_in_the_request_is_enforced_on_the_blueprint, tests/test_phase_c_terms.py::test_form_and_request_disagree_the_form_wins_with_a_warning, tests/test_phase_c_terms.py::test_replay_of_the_live_run | verified live (2026-12-22) |
| 47 | Phase C fix 12: the critic cannot send a specific CTA back to a bare generic one | campaignforge/studio/critic.py (generic_cta_suggestion, vet_fixes) | tests/test_phase_c_generic_cta.py::test_a_generic_replacement_is_dropped, tests/test_phase_c_generic_cta.py::test_other_fixes_are_kept, tests/test_phase_c_generic_cta.py::test_replay_of_the_live_runs | verified offline |
| 48 | Proof Desk: the web UI is served beside the unchanged API and shows each citation beside its line | ui/server.py | tests/test_web_ui.py::test_the_api_contract_is_unchanged, tests/test_web_ui.py::test_a_real_run_shows_every_citation_beside_its_line, tests/test_web_ui.py::test_the_page_calls_only_routes_the_api_has | verified offline |
| 49 | Copy length and timing: the writer is asked for a 100-150 word LinkedIn argument and 3-4 Instagram lines; a LinkedIn post under 80 words or an Instagram carousel under 3 body lines after the checks is written once more, never when shorter copy was asked for; script beats run from 0 to 30 s without a gap and fit their words, or the critic says which do not | campaignforge/studio/formats.py (FORMAT_GUIDANCE, youtube_script), campaignforge/studio/lengthen.py, campaignforge/studio/revise.py, campaignforge/studio/critic.py (script_timing_fix) | tests/test_copy_length.py::test_linkedin_guidance_asks_for_an_argument_of_100_to_150_words, tests/test_copy_length.py::test_instagram_guidance_stays_within_the_carousel, tests/test_copy_length.py::test_a_short_post_is_replaced_by_a_longer_one, tests/test_copy_length.py::test_a_worse_or_failed_second_version_is_dropped_with_its_evidence, tests/test_copy_length.py::test_shorter_copy_is_never_lengthened, tests/test_carousel_length.py::test_a_short_carousel_is_replaced_by_a_longer_one, tests/test_carousel_length.py::test_the_carousel_never_has_more_than_its_slides, tests/test_copy_length.py::test_every_beat_fits_whenever_the_script_can, tests/test_copy_length.py::test_the_critic_reports_a_beat_that_is_too_short | verified offline |
| 50 | Company workspaces in the API: documents, logo, allowed words, index and campaigns of one company never reach another; campaigns survive a restart; changes sent from another website are refused | campaignforge/api/companies.py, campaignforge/api/jobs.py, campaignforge/api/guard.py | tests/test_api_companies.py::test_a_campaign_cannot_be_started_from_another_website, tests/test_store_v2.py::test_after_a_restart_only_the_apis_own_jobs_are_interrupted | verified offline |
| 51 | Company workspaces in the UIs: picker, company page with uploads and index progress in Proof Desk; picker in Streamlit | ui/server.py, ui/streamlit_app.py | tests/test_company_ui.py::test_the_company_page_builds_an_index_and_shows_its_progress, tests/test_company_ui.py::test_streamlit_runs_the_chosen_company_and_keeps_the_campaigns_apart | verified offline |

Row 25: the Docker files changed on 2026-12-27 (Proof Desk is served by the API's process, and both ports are open
to this computer only). The image has not been built since, so that change is NOT VERIFIED live.

Row 25: the tests check only what the files say. The build and the container checks are under
"Live evidence". Rows 36-47 are the Phase B and C fixes, made after the v3 benchmark.

## Live evidence

- Row 25, Docker (2026-12-22): `docker build` of the current code (commit 17534aa) finished, and
  `outputs\check_docker.py` on that image gave "14 passed, 0 failed": /health with the RAG index found,
  bad budget refused with 422, uid 10001, no .env file and no keys in the image, DejaVu Sans Bold loaded,
  three banners at the right sizes, outputs writable, Streamlit up and reaching the API. That check makes
  no LLM or image call. Real campaigns in containers: the `docker compose` API logged three accepted
  campaigns on 2026-12-22 using an earlier image, built before Phase C fix 12.
- Row 36, Row 45, CTAs (2026-12-22): CTA specificity is 100% in both modes in `docs/BENCHMARK_v4.md`, against
  0% in `docs/BENCHMARK.md` (v3). `scripts\check_run.py` passes "CTAs: specific and all different" on
  `outputs\api\20261222-072703-00e58443476d` and `outputs\api\20261222-073056-5cd6ff959c23`.
- Row 38, research reasons: `outputs\api\20261222-073458-dda86a9813b6` has no competitors and its warning
  names the two left out (Monday.com, Wrike) and why.
- Row 41, dropped suggestion: `outputs\api\20261222-073056-5cd6ff959c23` warns that the reviewer's headline
  'Manage operations with connected tools' was dropped because it fails the copy checks.
- Row 42, manifest: `outputs\v4check\manifest.jsonl` lists the uncommitted files beside the commit.
- Row 43, budget split: `scripts\check_split.py` gives 0/12 on `outputs\v3` and 4/4 on `outputs\v4check`.
- Row 44, logo: `scripts\check_run.py` passes "banner has logo watermark" for every platform on the three
  `outputs\api\20261222-*` runs.
- Row 46, defaults: `outputs\api\20261222-073458-dda86a9813b6` ("Launch Zentrova Flow on TikTok and
  LinkedIn.") used $5,000 and 14 days and lists both as assumptions.
- Rows 37 and 47, not proven live: in `outputs\v4check`, tb-realloc-linkedin (loop) still ended with YouTube
  at 7 after 2 rounds, its description being the template. No run in `outputs\v4check` or `outputs\break3`
  recorded a dropped generic CTA, so fix 12 has not been seen acting live.

- Rows 33-35, DuckDuckGo evidence for the Tavily change (2026-12-18, `ddgs` only; no Gemini and no
  Tavily call was made): on this machine DuckDuckGo's own engine answered HTTP 202 (blocked) to
  every text search; results came only from brave, yahoo or grokipedia through ddgs "auto".
  Trends retry options, 3 queries each ('LinkedIn/Instagram/YouTube content trends 2026'):
  auto 5/5/5; named backends 'yahoo,brave' 0/0/0 (brave 429, yahoo 200 with nothing parsed);
  DDGS().news() 1/1/5, mostly off-topic. No improvement over auto, so the retry is unchanged.
  Competitors: 'workflow automation software b2b operations' returned the Zapier/Make.com and
  Moxo sources through brave; the '/go/v1/' links are brave's redirect links, not ads. The
  titles and snippets behind the ActiveCampaign/HubSpot bullets in
  `outputs\api\20261218-155316-21700b5ca281` were not saved, so which source they came from is
  NOT VERIFIED; neither bullet says "workflow automation". Tavily itself: NOT VERIFIED live.

- Row 6, Row 29, Row 31, Row 32, second live run through the UI:
  `outputs\api\20261218-155316-21700b5ca281` (2026-12-18 21:23, web research on, FLUX banners). All
  three research sections filled with sourced bullets, Platform trends included; headlines "Stop
  manual handoffs today", "Where do projects get stuck", "Where does work get stuck" (none copied, none
  empty); LinkedIn 9, Instagram 8, YouTube 8 in round 0; 8 posts queued; $5,000 spent exactly.
  Limits: Platform trends is not guaranteed. `outputs\research_check.txt` (same day) shows the search
  and its retry 2 s later both blocked, so the pause is now 10 s (not yet seen live). Competitors were
  Zapier, Make.com and Moxo there, but ActiveCampaign and HubSpot (marketing automation) in this run.
  The question mark added to question headlines came after this run and is verified offline only.
- Rows 6, 31, 32, search diagnosis (2026-12-18, DuckDuckGo via `ddgs_search` only, no Gemini):
  'LinkedIn Instagram YouTube content trends formats 2026' returned 0 results once, when every
  engine ddgs picked answered with a block or error (yahoo 500, brave 429, mojeek 403,
  duckduckgo 202, startpage 200 with nothing parsed); the same query returned 5 results twice
  later (1 s and 20 s gaps). ddgs turns a non-200 engine reply into "No results found.", so a
  block cannot be told apart from a truly empty search. The fallback queries returned results
  live ('workflow automation software competitors' 5, 'Operations Leaders pain points 2026' 5,
  'LinkedIn content trends 2026' 5, 'Instagram content trends 2026' 5). A full research run
  with Gemini had not been done at that point; the second live run above covers rows 6, 31 and 32.

- Row 30, FLUX provider: `scripts\check_flux.py` was run live on 2026-12-18 and saved
  `outputs\flux_check.png`; that file was checked to be a 1024x1024 image. This proves one FLUX
  image, not a full run with FLUX banners (row 14 has its own entry).
- Row 1, Row 12, Row 14, live run through the UI: `outputs\api\20261218-093223-4769dc08100d`
  (2026-12-18 15:02, uvicorn + Streamlit, Gemini, web research on, FLUX banners, 1m42s). All 3
  platforms failed round 0 (LinkedIn 7, Instagram 6, YouTube 7) and passed at 9 after 1 revision;
  no errors; the $5,000 assumed budget was stated first and schedule.csv sums to $5,000 over 14
  days x 3 platforms; 8 posts queued; every product line cites the Product Fact Sheet; the 3 FLUX
  banners are 1200x628, 1080x1080 and 1280x720 with headline and CTA (checked by eye).
  Not proven by it: row 6 (Platform trends was empty, as in `outputs\p7_live`) and row 29 (round 0
  copied three example headlines from the writer guidance; the examples were removed afterwards).
- `outputs\p7_live` (2026-12-18, Gemini `gemini-3.5-flash-lite`, web research on, placeholder
  banners): `state.json` shows research notes with the three headings Competitors, Audience pain
  points and Platform trends, and 1 revision round; `critique_report.json` shows LinkedIn 8,
  Instagram 9, YouTube 8, all passing, no errors; banners 1200x628, 1080x1080 and 1280x720.
  This run was made BEFORE the headline fix (row 29); its YouTube headline was "Watch now".
  It is evidence for the earlier code only, so rows 6 and 29 rest on the second live run above.

## LLM calls per run (fakes, max_revision_rounds=0)

| | research off | research on (model asks for 5 searches) |
| --- | --- | --- |
| before (old research prompt, 6-search cap) | 4 LLM calls, 0 searches | 7 LLM calls, 5 searches |
| after (3-search cap) | 4 LLM calls, 0 searches | 7 LLM calls, 3 searches |
| now (one search per platform, 5-search cap) | 4 LLM calls, 0 searches | 7 LLM calls, 5 searches |

Tavily credits per run with three platforms (one basic search = 1 credit): normally 5 (was 3), at most 8
(was 6) when three searches come back empty and are retried. One platform: 3, at most 6. The model may
use at most 7 turns for research (was 5), never more than 8.

4 = blueprint + copy writer + one rewrite of rejected lines + critic. Research adds only its
agent turns; reshaping the notes is done in code, with no LLM call. One more writer call, at most once per
platform per run, when the checked YouTube script has under 45 spoken words, the LinkedIn post under 80
words or the Instagram carousel under 3 body lines (campaignforge/studio/lengthen.py). The call-budget tests
expect 6 and 9, not 4 and 7: their fake LinkedIn post and carousel are short.

## Live checks still to run (they call Gemini, DuckDuckGo or Cloudflare)

To repeat the live UI run: Set `CAMPAIGNFORGE_IMAGES=flux`
(environment or `.env`), then:

```
python -m uvicorn campaignforge.api.app:app --port 8000
python -m streamlit run ui\streamlit_app.py
```

## Docker checks (to repeat; last run 2026-12-22, see Row 25 above)

```
docker build -t campaignforge .
.venv\Scripts\python outputs\check_docker.py
docker run -d --name cf_p7_check -p 8000:8000 -v "%cd%\outputs:/app/outputs" campaignforge
curl http://localhost:8000/health
docker exec cf_p7_check id -u
docker exec cf_p7_check sh -c "ls -a /app | grep -c '^.env$'"
docker exec cf_p7_check python -c "from campaignforge.tools.banner import FONT_CANDIDATES; from PIL import ImageFont; print(ImageFont.truetype('DejaVuSans-Bold.ttf', 20).getname())"
docker exec cf_p7_check sh -c "touch /app/outputs/.write_test && rm /app/outputs/.write_test && echo writable"
docker exec cf_p7_check sh -c "timeout 20 python -m streamlit run ui/streamlit_app.py --server.headless=true --server.port=8599 | head -5"
docker rm -f cf_p7_check
```

`outputs\check_docker.py` is not in Git (outputs is ignored); the other commands check the same things by hand.
Expected: `{"ok":true,"busy":false,"rag_index":true}`, a uid that is not 0, `0`,
`('DejaVu Sans', 'Bold')`, `writable`, and Streamlit's "You can now view your Streamlit app" line.
