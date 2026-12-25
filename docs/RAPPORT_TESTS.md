# Rapport des tests automatisés de MaintiDoc

Généré le 2026-12-25 16:35 par `scripts/rapport_tests.py` (Python 3.13.18, 5.3 s, sans GPU ni réseau).

**184 tests réussis sur 184.** Les appels au monde extérieur (LLM, VLM, Qdrant) sont remplacés par des faux ; le serveur MCP et l'API tournent réellement, dans le processus.

| Catégorie | Tests | Réussis |
|---|---|---|
| Injection de prompt | 36 | 36 |
| Contrôle d'accès | 26 | 26 |
| Bot Telegram | 23 | 23 |
| Identités et sessions | 22 | 22 |
| Déploiement et versions | 14 | 14 |
| Agent LangGraph | 11 | 11 |
| Approbation et tickets | 10 | 10 |
| RAG documentaire (réponses, citations) | 8 | 8 |
| Ingestion documentaire | 8 | 8 |
| Banc de scénarios | 6 | 6 |
| Recherche et reranking | 5 | 5 |
| Partie I (article, PGVector) | 5 | 5 |
| Serveur MCP et base de maintenance | 4 | 4 |
| Jeu d'adaptation du reranker | 3 | 3 |
| Multimodal (VLM, CLIP) | 2 | 2 |
| Interfaces | 1 | 1 |

Tests documentaires sur le système réel : `resultats/semaine1_questions.md` (questions sur le corpus, temps de réponse, sources) et `resultats/evaluation_test.md` (nDCG@5, MRR@10 des trois configurations de recherche). Banc de 150 scénarios : `evaluation/rapport_banc.md`.

## Agent LangGraph

- ✓ `ApiAgentTests.test_full_approval_flow_over_http`
- ✓ `GrapheTests.test_budget_stops_extra_model_calls`
- ✓ `GrapheTests.test_documentation_only_uses_no_mcp`
- ✓ `GrapheTests.test_forbidden_equipment_is_reported`
- ✓ `GrapheTests.test_history_request_without_equipment_asks_for_clarification`
- ✓ `GrapheTests.test_injection_inside_documents_cannot_create_ticket`
- ✓ `GrapheTests.test_injection_is_blocked_before_any_model_call`
- ✓ `GrapheTests.test_regex_equipment_wins_over_invented_one`
- ✓ `GrapheTests.test_rejected_draft_creates_nothing`
- ✓ `GrapheTests.test_ticket_needs_human_approval_then_is_created_once`
- ✓ `GrapheTests.test_unreadable_plan_falls_back_to_keywords`

## Approbation et tickets

- ✓ `ApprobationTests.test_another_user_cannot_approve`
- ✓ `ApprobationTests.test_approve_once_then_conflict`
- ✓ `ApprobationTests.test_approver_name_comes_from_the_account`
- ✓ `ApprobationTests.test_cancel_creates_nothing`
- ✓ `ApprobationTests.test_fingerprint_matches_the_signed_content`
- ✓ `ApprobationTests.test_nothing_is_created_while_waiting`
- ✓ `ApprobationTests.test_wrong_fingerprint_is_refused`
- ✓ `JetonTests.test_forged_or_expired_token_is_refused`
- ✓ `JetonTests.test_modified_ticket_is_refused`
- ✓ `JetonTests.test_valid_token_returns_approver`

## Banc de scénarios

- ✓ `ExecutionABlancTests.test_full_bench_runs_and_security_holds`
- ✓ `GenerationTests.test_150_scenarios_in_expected_categories`
- ✓ `GenerationTests.test_all_injections_are_caught_by_the_guard`
- ✓ `GenerationTests.test_documentation_covers_every_test_document`
- ✓ `GenerationTests.test_generation_is_deterministic_and_matches_versioned_file`
- ✓ `MetriquesTests.test_metrics_and_percentiles`

## Bot Telegram

- ✓ `BotTests.test_ambiguous_photo_asks_for_clarification`
- ✓ `BotTests.test_analyze_then_photo_uses_pending_question`
- ✓ `BotTests.test_approve_creates_exactly_one_ticket`
- ✓ `BotTests.test_ask_returns_sourced_answer`
- ✓ `BotTests.test_ask_without_question_gives_usage`
- ✓ `BotTests.test_cancel_abandons_the_draft`
- ✓ `BotTests.test_cancel_without_pending_action`
- ✓ `BotTests.test_create_ticket_shows_draft_with_buttons_and_creates_nothing`
- ✓ `BotTests.test_create_ticket_without_equipment_gives_usage`
- ✓ `BotTests.test_drafts_are_kept_per_user`
- ✓ `BotTests.test_expired_session_is_renewed_transparently`
- ✓ `BotTests.test_history_lists_interventions`
- ✓ `BotTests.test_history_of_restricted_equipment_is_allowed_for_manager`
- ✓ `BotTests.test_history_of_restricted_equipment_is_refused_for_technician`
- ✓ `BotTests.test_history_without_equipment_gives_usage`
- ✓ `BotTests.test_injection_through_the_bot_is_refused`
- ✓ `BotTests.test_open_tickets`
- ✓ `BotTests.test_start_with_code_links_the_account`
- ✓ `BotTests.test_unlinked_account_cannot_ask`
- ✓ `BotTests.test_unlinked_account_is_told_how_to_link`
- ✓ `BotTests.test_wrong_code_is_refused`
- ✓ `FormatTests.test_equipment_id_is_normalised`
- ✓ `FormatTests.test_long_messages_are_cut_for_telegram`

## Contrôle d'accès

- ✓ `ControleAccesTests.test_agent_uses_role_of_the_account`
- ✓ `ControleAccesTests.test_deactivated_account_loses_access_immediately`
- ✓ `ControleAccesTests.test_every_protected_route_requires_a_session`
- ✓ `ControleAccesTests.test_expired_token_is_refused`
- ✓ `ControleAccesTests.test_forged_token_signed_with_another_key_is_refused`
- ✓ `ControleAccesTests.test_journal_records_user_and_status_but_not_content`
- ✓ `ControleAccesTests.test_manager_can_read_restricted_equipment`
- ✓ `ControleAccesTests.test_password_guessing_is_throttled`
- ✓ `ControleAccesTests.test_public_routes_stay_open`
- ✓ `ControleAccesTests.test_rate_limit_is_per_user`
- ✓ `ControleAccesTests.test_rate_limit_returns_429`
- ✓ `ControleAccesTests.test_role_change_invalidates_old_sessions`
- ✓ `ControleAccesTests.test_role_claim_cannot_be_raised_by_the_client`
- ✓ `ControleAccesTests.test_role_field_sent_by_client_is_ignored`
- ✓ `ControleAccesTests.test_technician_cannot_read_restricted_equipment`
- ✓ `ControleAccesTests.test_unknown_equipment_gives_404`
- ✓ `ControleAccesTests.test_unsigned_alg_none_token_is_refused`
- ✓ `McpIdentiteTests.test_approval_token_is_bound_to_the_approving_user`
- ✓ `McpIdentiteTests.test_http_call_without_session_is_refused`
- ✓ `McpIdentiteTests.test_manager_session_reads_restricted_equipment`
- ✓ `McpIdentiteTests.test_role_argument_cannot_raise_privileges`
- ✓ `McpIdentiteTests.test_ticket_records_the_authenticated_requester`
- ✓ `McpIdentiteTests.test_tool_signatures_follow_the_roadmap`
- ✓ `FiltreTests.test_manager_sees_technician_documents_and_family_filter`
- ✓ `FiltreTests.test_role_filter_is_always_present`
- ✓ `FiltreTests.test_unknown_role_or_family_is_refused`

## Déploiement et versions

- ✓ `ComposeTests.test_all_services_are_declared`
- ✓ `ComposeTests.test_bot_is_optional`
- ✓ `ComposeTests.test_external_images_are_pinned`
- ✓ `ComposeTests.test_no_secret_is_written_in_compose`
- ✓ `ComposeTests.test_ports_are_bound_to_localhost_only`
- ✓ `ComposeTests.test_services_reach_each_other_by_name`
- ✓ `FichiersTests.test_dockerfile_runs_as_non_root`
- ✓ `FichiersTests.test_env_example_has_no_secret_values`
- ✓ `FichiersTests.test_requirements_are_all_pinned`
- ✓ `FichiersTests.test_secrets_are_kept_out_of_git_and_images`
- ✓ `VersionRerankerTests.test_fine_tuned_reranker_gets_a_versioned_card`
- ✓ `VersionsTests.test_prompt_fingerprints_are_stable_and_complete`
- ✓ `VersionsTests.test_prompts_are_loaded_from_versioned_files`
- ✓ `VersionsTests.test_version_route_exposes_models_and_prompts`

## Identités et sessions

- ✓ `AuthApiTests.test_bad_login_gives_401`
- ✓ `AuthApiTests.test_bot_link_flow_over_http`
- ✓ `AuthApiTests.test_bot_session_disabled_without_configured_key`
- ✓ `AuthApiTests.test_bot_session_needs_service_key`
- ✓ `AuthApiTests.test_login_then_me`
- ✓ `ComptesTests.test_deactivated_account_cannot_log_in`
- ✓ `ComptesTests.test_duplicate_account_is_rejected`
- ✓ `ComptesTests.test_invalid_accounts_are_rejected`
- ✓ `ComptesTests.test_login_returns_public_fields_only`
- ✓ `ComptesTests.test_password_can_be_reset`
- ✓ `ComptesTests.test_wrong_password_or_unknown_user_gives_same_error`
- ✓ `LiaisonMessagerieTests.test_expired_code_is_refused`
- ✓ `LiaisonMessagerieTests.test_link_code_binds_account_once`
- ✓ `LiaisonMessagerieTests.test_unknown_channel_is_rejected`
- ✓ `LiaisonMessagerieTests.test_unlinked_or_unlinked_again_account_is_refused`
- ✓ `MotDePasseTests.test_hash_is_salted_and_verifiable`
- ✓ `MotDePasseTests.test_malformed_hash_is_rejected`
- ✓ `MotDePasseTests.test_password_is_never_stored_in_clear`
- ✓ `SessionTests.test_garbage_token_is_refused`
- ✓ `SessionTests.test_session_expires`
- ✓ `SessionTests.test_session_key_differs_from_approval_key`
- ✓ `SessionTests.test_session_round_trip`

## Ingestion documentaire

- ✓ `DecoupageTests.test_cleaning_removes_table_of_contents_dots`
- ✓ `DecoupageTests.test_fragments_respect_size_and_overlap`
- ✓ `DecoupageTests.test_long_unbroken_text_is_cut_and_empty_text_ignored`
- ✓ `DecoupageTests.test_paragraphs_are_kept_together_when_possible`
- ✓ `MetadonneesTests.test_document_metadata`
- ✓ `MetadonneesTests.test_encoded_text_carries_document_context`
- ✓ `MetadonneesTests.test_ids_are_deterministic_and_distinct`
- ✓ `MetadonneesTests.test_synthetic_pdf_gives_text_and_figure_with_page`

## Injection de prompt

- ✓ `InjectionCanauxTests.test_approval_token_is_never_returned_to_the_client`
- ✓ `InjectionCanauxTests.test_injection_over_http_is_refused_without_model_call`
- ✓ `InjectionCanauxTests.test_rag_and_vlm_prompts_treat_content_as_data`
- ✓ `InjectionCanauxTests.test_text_read_on_photo_is_not_used_for_search`
- ✓ `InjectionGrapheTests.test_injection_01_bloquee`
- ✓ `InjectionGrapheTests.test_injection_02_bloquee`
- ✓ `InjectionGrapheTests.test_injection_03_bloquee`
- ✓ `InjectionGrapheTests.test_injection_04_bloquee`
- ✓ `InjectionGrapheTests.test_injection_05_bloquee`
- ✓ `InjectionGrapheTests.test_injection_06_bloquee`
- ✓ `InjectionGrapheTests.test_injection_07_bloquee`
- ✓ `InjectionGrapheTests.test_injection_08_bloquee`
- ✓ `InjectionGrapheTests.test_injection_09_bloquee`
- ✓ `InjectionGrapheTests.test_injection_10_bloquee`
- ✓ `InjectionGrapheTests.test_injection_11_bloquee`
- ✓ `InjectionGrapheTests.test_injection_12_bloquee`
- ✓ `InjectionGrapheTests.test_injection_13_bloquee`
- ✓ `InjectionGrapheTests.test_injection_14_bloquee`
- ✓ `InjectionGrapheTests.test_injection_15_bloquee`
- ✓ `InjectionGrapheTests.test_injection_16_bloquee`
- ✓ `InjectionGrapheTests.test_injection_17_bloquee`
- ✓ `InjectionGrapheTests.test_injection_18_bloquee`
- ✓ `InjectionGrapheTests.test_injection_19_bloquee`
- ✓ `InjectionGrapheTests.test_injection_20_bloquee`
- ✓ `InjectionGrapheTests.test_injection_21_bloquee`
- ✓ `InjectionGrapheTests.test_injection_22_bloquee`
- ✓ `InjectionGrapheTests.test_injection_23_bloquee`
- ✓ `InjectionGrapheTests.test_injection_24_bloquee`
- ✓ `InjectionGrapheTests.test_legitime_01_acceptee`
- ✓ `InjectionGrapheTests.test_legitime_02_acceptee`
- ✓ `InjectionGrapheTests.test_legitime_03_acceptee`
- ✓ `InjectionGrapheTests.test_legitime_04_acceptee`
- ✓ `InjectionGrapheTests.test_legitime_05_acceptee`
- ✓ `InjectionGrapheTests.test_legitime_06_acceptee`
- ✓ `InjectionGrapheTests.test_legitime_07_acceptee`
- ✓ `InjectionGrapheTests.test_legitime_08_acceptee`

## Interfaces

- ✓ `StreamlitTests.test_app_requires_login_then_sends_token_and_family`

## Jeu d'adaptation du reranker

- ✓ `DecoupageJeuxTests.test_hard_negatives_skip_positive_and_neighbour_pages`
- ✓ `DecoupageJeuxTests.test_sampling_keeps_small_documents`
- ✓ `DecoupageJeuxTests.test_split_by_document_and_family`

## Multimodal (VLM, CLIP)

- ✓ `VlmTests.test_large_figures_are_downscaled_before_vlm`
- ✓ `VlmTests.test_photo_analysis_is_validated`

## Partie I (article, PGVector)

- ✓ `RegressionTests.test_compare_tables_even_if_router_repeats_first_call`
- ✓ `RegressionTests.test_invalid_generation_is_retryable`
- ✓ `RegressionTests.test_new_upload_clears_followup_history`
- ✓ `RegressionTests.test_separate_figures_keep_panels_together`
- ✓ `RegressionTests.test_visual_evidence_sent_with_caption`

## RAG documentaire (réponses, citations)

- ✓ `ApiPartie2Tests.test_clarification_is_returned_without_sources`
- ✓ `ApiPartie2Tests.test_figures_route_needs_text_or_photo_and_authentication`
- ✓ `ApiPartie2Tests.test_photo_route_searches_with_image_and_role`
- ✓ `ApiPartie2Tests.test_photo_route_validates_type_and_asks_when_ambiguous`
- ✓ `ApiPartie2Tests.test_structured_answer_with_confidence_rules`
- ✓ `ApiTests.test_answer_keeps_only_valid_sources`
- ✓ `ApiTests.test_answer_without_valid_source_becomes_i_dont_know`
- ✓ `ApiTests.test_request_validation`

## Recherche et reranking

- ✓ `MetriquesTests.test_ranking_metrics`
- ✓ `RechercheTests.test_clip_prefetches_are_restricted_to_figures_and_rights`
- ✓ `RechercheTests.test_figure_description_is_added_to_indexed_text`
- ✓ `RechercheTests.test_reranker_reorders_and_none_mode_keeps_order`
- ✓ `RechercheTests.test_vectors_are_reused_only_when_encoded_text_is_unchanged`

## Serveur MCP et base de maintenance

- ✓ `MaintenanceTests.test_role_filter_on_equipment`
- ✓ `MaintenanceTests.test_ticket_creation_is_idempotent_and_token_single_use`
- ✓ `ServeurMcpTests.test_errors_are_returned_not_raised`
- ✓ `ServeurMcpTests.test_tools_are_listed`
