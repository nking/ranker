---
trigger: model_decision
description: "Apply when defining or auditing shared output filenames, Parquet schemas, or JSON keys exchanged with compare_post_training_analysis.rs."
---

# Consumer-Driven Schema Contract

`@inference_src/test/rust/test/compare_post_training_analysis.rs` is the authoritative downstream consumer of all Parquet and JSON artifacts produced by `post_training_analysis_by_agent.rs`.

1. Before writing any Parquet or JSON exporter, inspect `PARQUET_TEST_SPECS`, `compare_summary_dirs`, and `evaluate_business_value_scorecard` in `@inference_src/test/rust/test/compare_post_training_analysis.rs`.
2. Every Parquet filename prefix, join key (`user_id` or `movie_id`), tier column (`user_tier` or `movie_tier`), and metric column name MUST match `PARQUET_TEST_SPECS` exactly (including `stratified_metrics_top_*`, `popularity_bias_k_*` with `rec_mean_pop`/`pop_bias_delta`/`retrieved_log_pop`/`delta_log_pop`, `diversity_metrics_k_*`, `hubness_*`, `contextual_hubness_*`, `rank_agreement_k_*`, `reranker_lift_k_*`, `item_frequencies_top_*`, `user_embedding_hubness_*`, and `movie_embedding_hubness_*`).
3. Every JSON report—especially `summary_metrics.json`, `stratified_metrics.json`, `coverage.json`, `popularity_bias.json`, `diversity_metrics.json`, `reranker_diagnostics.json`, and `hypersphere_geometry.json`—MUST match the exact key paths and nesting structure read by `compare_summary_dirs` and `evaluate_business_value_scorecard`.
4. Every synthetic unit test for a Parquet- or JSON-producing metric function MUST read back the generated artifact from disk and assert both required consumer Parquet columns and expected consumer JSON key paths/nesting (not only pre-baked fixture tests).
5. Populate `analysis_metadata.json` with `analysis_type`, model version numbers, `num_candidates`, `ranker_top_k`, `reranker_top_k`, `reranker_quantize_mode`, `n_users_total`, `n_users_reranked_eval`, `reranker_active_rate`, and `evaluated_slates`.
