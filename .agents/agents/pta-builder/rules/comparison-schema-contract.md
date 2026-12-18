---
trigger: always_on
description: "Apply when defining or auditing shared output filenames, Parquet schemas, or JSON keys exchanged with compare_post_training_analysis.rs."
---

# Consumer-Driven Schema Contract

`@inference_src/test/rust/test/compare_post_training_analysis.rs` is the authoritative downstream consumer of all Parquet and JSON artifacts produced by `post_training_analysis_by_agent.rs`.

## 1. Parquet & Per-Suite JSON Alignment
1. Before writing any Parquet or JSON exporter, inspect `PARQUET_TEST_SPECS`, `compare_summary_dirs`, and `evaluate_business_value_scorecard` in `@inference_src/test/rust/test/compare_post_training_analysis.rs`.
2. Every Parquet filename prefix, join key (`user_id` or `movie_id`), tier column (`user_tier` or `movie_tier`), and metric column name MUST match `PARQUET_TEST_SPECS` exactly (including `stratified_metrics_top_*`, `popularity_bias_k_*` with `rec_mean_pop`/`pop_bias_delta`/`retrieved_log_pop`/`delta_log_pop`, `diversity_metrics_k_*`, `hubness_*`, `contextual_hubness_*`, `rank_agreement_k_*`, `reranker_lift_k_*`, `item_frequencies_top_*`, `user_embedding_hubness_*`, and `movie_embedding_hubness_*`).
3. Every JSON report—especially `summary_metrics.json`, `stratified_metrics.json`, `coverage.json`, `popularity_bias.json`, `diversity_metrics.json`, `reranker_diagnostics.json`, `contextual_hubness_k_<K>.json`, `gatv2_spherical_fidelity.json`, `hypersphere_geometry.json`, and `stratified_metrics_cold_start_*.json`—MUST match the exact key paths and nesting structure read by `compare_summary_dirs` and `evaluate_business_value_scorecard`.
4. Every synthetic unit test for a Parquet- or JSON-producing metric function MUST read back the generated artifact from disk and assert both required consumer Parquet columns and expected consumer JSON key paths/nesting (not only pre-baked fixture tests).

## 2. Per-Suite Key & Stratification Contracts
- **`analysis_metadata.json`:** Populate `analysis_type`, `query_version_num`, `ranker_version_num`, `reranker_version_num`, `num_candidates`, `ranker_top_k`, `reranker_top_k`, `reranker_quantize_mode`, `n_users_total`, `n_users_reranked_eval`, `reranker_active_rate`, and `evaluated_slates` (array of `{tag, k, n_users}` objects).
- **`popularity_bias.json`:** For every evaluated slate `<tag>` at cutoff `<K>`, emit both global AND per-`user_tier` (`user_tier_0`, `user_tier_1`, `user_tier_2`) keys: `mean_ground_truth_log_pop_*`, `mean_retrieved_log_pop_k_<K>_*`, `delta_log_pop_mean_k_<K>_*`, `delta_log_pop_std_k_<K>_*`, `log_pop_amplification_ratio_k_<K>_*`, `pop_bias_hist_mean_*`, `pop_bias_rec_mean_k_<K>_*`, and `pop_bias_delta_mean_k_<K>_*`.
- **`diversity_metrics.json`:** For every evaluated slate `<tag>` at cutoff `<K>`, emit both global AND per-`user_tier` (`user_tier_0`, `user_tier_1`, `user_tier_2`) keys for `interlist_diversity_mean_k_<K>_*`, `mean_jaccard_similarity_k_<K>_*`, `jaccard_multiplier_vs_random_k_<K>_*`, `intralist_diversity_mean_k_<K>_*`, and `ild_diversity_ratio_k_<K>_*`, alongside global `expected_random_jaccard_k_<K>_*`, `expected_random_iud_k_<K>_*`, and `ild_random_baseline_k_<K>_*`.
- **`embedding_hubness.json` & `contextual_hubness_k_<K>.json`:** Include per-`user_tier` (`user_tier_0`, `user_tier_1`, `user_tier_2`) `mean_nk` keys in both files, plus per-`user_tier` `ctx_exposure_mean_anisotropy_user_tier_<t>_*` in `contextual_hubness_k_<K>.json`.
- **`reranker_diagnostics.json`:** Include top-level `quantize_mode`, `automated_conclusions`, and `metrics` containing `n_users_evaluated`, `n_users_reranked`, `n_users_cold_start_fallback`, `cold_start_fallback_rate`, `ms_per_query`, `all_{rr_ndcg,s2_ndcg,ndcg_delta,mrr_delta}_at_<K>`, `all_{win,loss,net_win}_rate_vs_s2`, and `reranked_only_{rr_ndcg,s2_ndcg,ndcg_delta,mrr_delta}_at_<K>` / `reranked_only_{win,loss,net_win}_rate_vs_s2` (additional telemetry keys such as `reranked_only_tie_rate_vs_s2`, `reranker_batch_size`, and `total_inference_ms` are welcome alongside these required keys).
- **`stratified_metrics_cold_start_movies.json` & `stratified_metrics_cold_start_users.json`:** Key every slate with the cohort suffix (`<slate>_cold_start_movies` and `<slate>_cold_start_users`), including `retrieval_ann_<K>_cold_start_*`, `ranker_<K>_cold_start_*`, and `reranker_<K>_cold_start_*` so the full `@5` ladder is preserved when Stage 3 is active.
- **`gatv2_spherical_fidelity.json`:** Emit `GATv2_spherical_fidelity_movie`, `GATv2_spherical_fidelity_user` (pure numeric flat metric maps containing `n_unique_entities`, `n_multi_occurrence_entities`, `mean_resultant_length_avg`, `mean_resultant_length_p10`, `spherical_variance_avg`, `vmf_kappa_median`, `mean_angle_deg_avg`, `p90_angle_deg_avg`, `robust_mad_angle_deg_avg`, `pct_high_fidelity_r_ge_090`, `pct_context_polysemous_r_lt_070`—do NOT embed `automated_conclusions` inside these metric maps), and `cross_modality_geometry`.
- **`data_shifts.json`:** Include the boolean `has_full_test_split` alongside the split distributions and EMDs; in `summary_metrics.json["data_shifts"]`, include `has_full_test_split` and omit `automated_conclusions` (which belongs in `summary_conclusions.json["data_shifts"]`).

## 3. Master Rollup & Cross-Metric Synthesis Contracts
- **`summary_metrics.json`:** Must include these exact top-level sections:
  - Always: `analysis_metadata`, `data_shifts`, `stratified_metrics`, `coverage`, `popularity_bias`, `diversity_metrics`, `embedding_hubness`, `hypersphere_geometry`, `cold_start_movies`, `cold_start_users` (plus `twotower_embedding_diagnostics`).
  - When Stage 2 is active: `contextual_hubness` (flat metrics map), `rank_agreement` (flat metrics map), `gatv2_spherical_fidelity`.
  - When Stage 3 is active: `reranker_diagnostics` (flat metrics map), `reranker_rank_agreement` (flat metrics map).
- **`summary_conclusions.json`:** Must include top-level `analysis_metadata`, `executive_summary`, `cross_metric_analysis`, and per-suite sections (`data_shifts`, `stratified_metrics`, `coverage_and_gini`, `popularity_bias`, `diversity_metrics`, `embedding_hubness`, `hypersphere_geometry`, `cold_start_movies`, `cold_start_users`, plus when active: `contextual_hubness`, `rank_agreement_and_churn`, `gatv2_spherical_fidelity` as a flat `Vec<String>` combining movie and user stability conclusions—NOT a nested object, `reranker_diagnostics`, `reranker_rank_agreement_and_churn`).
- **`cross_metric_analysis.json`:** Include top-level `analysis_type` and `cross_metric_conclusions` covering all applicable diagnostic syntheses:
  - Stage-1 funnel recall retention (`@100 -> @20`),
  - Stage-2 NDCG@20 lift, MRR@20 surfacing speed lift, and Stage-1->2 churn-vs-lift,
  - Popularity bias / Gini vs. geometric hubness root-cause diagnosis (organic popularity bias vs. geometric hubness),
  - Stage-3 NDCG/MRR lift, Stage-2->3 churn-vs-lift, and query-level Net Win Rate (Reranked-Only cohort),
  - Cold-start movie & user Recall@100 retention, Stage-2 cold-start lift for both movies & users, Stage-3 cold-start movie lift, and item-vs-user cold-start bottleneck comparison.
