---
name: python-parity-audit
description: "Audits feature parity between reference/retrieval_post_training_analysis.py and inference_src/test/rust/test/post_training_analysis_by_agent.rs, plus schema parity with compare_post_training_analysis.rs. Use before marking the implementation complete."
---

# Python-to-Rust Feature & Contract Parity Audit

## Instructions
1. Inspect `reference/retrieval_post_training_analysis.py` and enumerate every metric, automated conclusion rule, Parquet table, JSON report, and figure it produces.
2. Inspect `inference_src/test/rust/test/compare_post_training_analysis.rs` (`PARQUET_TEST_SPECS`, `compare_summary_dirs`, `evaluate_business_value_scorecard`) to verify every expected downstream Parquet column AND exact JSON nesting path.
3. Verify each of the following is implemented in `inference_src/test/rust/test/post_training_analysis_by_agent.rs` AND covered by at least one synthetic test in `mod unit_tests`:
   - Data shifts (`P(X)`, `P(Y|X)`, `P(Y)`, `P(X|Y=1)`, 1D EMDs, catalog->train EMD, 4-shift taxonomy)
   - Stratified accuracy (`Recall`, `Precision`, `NDCG`, `MRR`, random baselines, user tiers, null-masked movie tiers, and MRR top-rank surfacing conclusions `> 0.50` / `> 0.20`)
   - Coverage & Inequality (full/tier/cross-tier coverage, unbiased Gini, normalized Shannon entropy, Effective Catalog Size, 100-pt interpolated Lorenz JSON + PNG with `bottom_80_share` / `top_10_share` derived from `lorenz_100`, sample-size-equalized user-tier Gini)
   - Popularity bias (raw delta + `log2(1 + pos_train_count)` amplification vs held-out test positives, both globally AND per `user_tier_{0,1,2}`)
   - Diversity (IUD + analytical random Jaccard floor `K/(2M-K)` & multiplier; ILD + 200-slate deterministic Monte Carlo baseline & ratio, both globally AND per `user_tier_{0,1,2}`)
   - Retrieval & Stage-2 contextual hubness (`f64` centroid for retrieval hubness, population skewness `bias=True` verified by closed-form unit test without `sqrt(n(n-1))/(n-2)` factor, per-`user_tier` `mean_nk`, user-to-top-K contextual anisotropy global + per-`user_tier`, item-level `ctx_hubness_mean_sim` as mean per-item contextual user–item similarity $\bar{s}_m$, `ctx_hubness_centroid_corr` as Pearson $r(N_k(m), \bar{s}_m)$, and oversmoothing alerts)
   - Hypersphere geometry & spherical fidelity (Wang & Isola log-uniformity `t=2.0`, positive-pair alignment, intrinsic `k=20` movie hubness/anti-hubs with `bias=True` skewness for TwoTower & GATv2 Context-1; cross-user GATv2 movie spherical fidelity AND 3-context candidate-subgraph-perturbation GATv2 user spherical fidelity with P10 R_bar, median vMF kappa & per-`user_tier` adaptability; unconditional `twotower_embedding_diagnostics.json`)
   - Embedding projections (8 PNG plots per active modality—`tower_embed_*` always plus `gatv2_embed_*` when Stage 2 is active—with hoisted t-SNE affinity buffers, edge-weighted UMAP negative sampling, and `Top1 Sim` + `Gap` in joint titles)
   - Stage-3 reranker diagnostics (proportional tier-stratified prefix subsampling sorted by `user_id` before micro-batching + conservative unknown-`quantize_mode` fallback + `ranker_metadata.top_k == reranker_metadata.num_candidates` DbC guard), rank agreement/churn (`mean_overlap_at_<K>` and `mean_spearman_rho_at_<K>`), cold-start movie & user simulations (warm-twin-excluded cold-start movies + `_cold_start_movies_only` / `warm_matched_*` slices; zero-history-leakage OOV `user_id=0` cold-start users with proportional `>= 1` sampling + `warm_matched_*` slices), full cross-metric analysis, and complete `summary_metrics.json` / `summary_conclusions.json` master rollups (including `has_full_test_split` in `data_shifts` and flat `Vec<String>` for `summary_conclusions.json["gatv2_spherical_fidelity"]`) matching `comparison-schema-contract.md` and `compare_summary_dirs` nesting
4. Output a concise Markdown parity matrix showing `Feature | Rust Function | Unit Tested | Compare Schema Match`.
