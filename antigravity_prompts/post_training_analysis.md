Implement (or refine) `inference_src/test/rust/test/post_training_analysis_by_agent.rs` as an offline post-training evaluation and diagnostic harness for the 3-stage recommender funnel (Stage-1 TwoTowerDNN/ANN -> Stage-2 GATv2 Graph Ranker -> Stage-3 Qwen2.5-0.5B-Instruct Reranker).

> **Recommended Agent:** Select **`pta-builder`** in `/agents` (defined in `.agents/agents/pta-builder/agent.md`), which automatically loads shared engineering rules plus all private PTA rules, cold-start recipes, and verification skills.

### Strict Scope Constraints
- Edit ONLY `inference_src/test/rust/test/post_training_analysis_by_agent.rs`. Do not modify any other file in the repository.
- NEVER read, search, or inspect `inference_src/test/rust/test/post_training_analysis.rs` or any compiled outputs in `inference_src/main/rust/target/` or `inference_src/target/` (enforced mechanically by `.agents/hooks.json` and `.agents/clean_room_policy.json`).

### Reference Context
Inspect these existing workspace files before designing your structs and functions:
- `@inference_src/main/rust/proto/recommender/recommender.proto` (protocol buffers used)
- `@inference_src/main/rust/src/orchestrator.rs` (zero-copy single-batch Stage-1/2/3 inference APIs; note `Orchestrator` no longer carries `reranker_batch_size`—resolve the default Stage-3 micro-batch size from `reranker_metadata.per_device_eval_batch_size`)
- `@inference_src/main/rust/src/model_client.rs`, `@inference_src/main/rust/src/ranker_model_metadata.rs`, `@inference_src/main/rust/src/reranker_model_metadata.rs`
- `@inference_src/main/rust/src/util.rs`
- `@inference_src/test/rust/test/helper.rs` & `@inference_src/test/rust/test/helper_users.rs`
- `@inference_src/test/rust/test/compare_post_training_analysis.rs` (authoritative downstream schema contract used to compare analysis of 2 models)
- `@reference/retrieval_post_training_analysis.py` (Stage-1 parity reference for metrics, shift EMDs, geometry, and plots to ensure parity in `post_training_analysis_by_agent.rs` and extend through Stage 2 and Stage 3 where appropriate)

If you need more information on how to use the methods in a file, look for usages in the test files:
- `@inference_src/test/rust/test/model_client_test.rs`
- `@inference_src/test/rust/test/orchestrator_test.rs`
- `@inference_src/test/rust/test/query_model_metadata_test.rs`
- `@inference_src/test/rust/test/ranker_model_metadata_test.rs`
- `@inference_src/test/rust/test/reranker_model_metadata_test.rs`

### Architectural Requirements
1. **Funnel Depth Configuration:**
   - Support three selectable active evaluation depths — `Stage1`, `Stage1Stage2`, and `Stage1Stage2Stage3` — via the `AnalysisType` enum in `post_training_analysis_by_agent.rs`.
   - Preserve the default model versions (`q_ver`, `r_ver`, `rr_ver`), `analysis_type`, Stage-3 sampling/batch overrides, and `PTA_*` CLI environment-variable overrides (`PTA_Q_VER`, `PTA_R_VER`, `PTA_RR_VER`, `PTA_STAGE`, `PTA_RERANKER_*`) at the top of `TestHarness::new()`, and expose the single non-ignored production entrypoint `post_training_analysis::test_analysis` (`#[tokio::test(flavor = "multi_thread")]`) per `.agents/agents/pta-builder/rules/pta-runner-contract.md`.
   - Name output directory suffixes from model version numbers to the active depth (`qXX`, `qXX_rYY`, `qXX_rYY_rrZZ`) and ensure downstream models are never invoked when excluded.
   - Assert `ranker_metadata.top_k == reranker_metadata.num_candidates` whenever Stage 3 is active.
   - Write `analysis_metadata.json` capturing the active funnel depth, model versions, cutoffs, Stage-3 quantization mode, active/fallback rate, and evaluated slates.
2. **One-Time Stage Data Generation & Decoupled Offline Core:**
   - Run each active stage (Stage 1, Stage 2, Stage 3) at most ONCE per warm or cold-start cohort, storing its outputs so downstream stages and all metric suites reuse the exact same predictions and representations without redundant RPCs or redundant catalog clones.
   - Keep all offline metric, shift, hubness, geometry, and diagnostic functions decoupled from live gRPC/Orchestrator handles so they are directly unit-testable on synthetic in-memory data.
   - For Stage 3, use `reranker_batch_size_override.unwrap_or(reranker_metadata.per_device_eval_batch_size).max(1)` for micro-batching, and implement deterministic **proportional** tier-stratified prefix subsampling (preserving the full cohort's `user_tier` distribution via largest-remainder quotas, NOT equal `N/3` per tier, while ensuring smaller caps are strict prefix subsets of larger caps; then sort the selected subset by `user_id` ascending immediately before micro-batching for reproducible quantized batch padding) with quantize-mode-aware default caps (`smoothquant_w8a8`: 250 warm / 150 CS, `fp32`: 1000 / 400, `awq_w4a16`: all / 1000, unknown mode: conservative 250 / 150) and optional `PTA_*` overrides.
   - Evaluate apples-to-apples slates at every active funnel cutoff (e.g., `retrieval_ann_100`, `retrieval_ann_20`, `ranker_20`, and for Stage 3 `retrieval_ann_k`, `ranker_k`, `reranker_k` at `eval_top_k`).
3. **Full Functional & Parity Scope (10 Suites + Pure-Rust PNG Plots):**
   - **Data Shifts (`data_shifts.json`)**: Full parity with `@reference/retrieval_post_training_analysis.py` across `train`/`val`/`test` splits (handling optional `test_3`/`test_disliked` gracefully), catalog-vs-train EMD, and 4-shift taxonomy.
   - **Stratified Accuracy (`stratified_metrics.json`)**: Global, user-tier, and null-masked movie-tier Recall, Precision, NDCG, MRR, random baselines, and automated conclusions (including MRR surfacing thresholds).
   - **Coverage, Unbiased Gini, Entropy & Lorenz (`coverage.json`, `coverage_plots/`)**: Full/tier/cross-tier coverage, unbiased Gini, normalized Shannon entropy, Effective Catalog Size, 100-point interpolated Lorenz JSON + `BitMapBackend` PNG (with `bottom_80_share` / `top_10_share` derived from the interpolated curve), and deterministic sample-size-equalized user-tier Gini.
   - **Popularity Bias (`popularity_bias.json`)**: Both raw count delta vs. user history and `log2(1 + pos_train_count)` amplification vs. held-out test positives, reported globally AND per `user_tier_{0,1,2}`.
   - **Diversity (`diversity_metrics.json`)**: Sampled deterministic Inter-list diversity + analytical random Jaccard floor & multiplier; Intra-list diversity + 200-slate deterministic Monte Carlo baseline & ratio, reported globally AND per `user_tier_{0,1,2}`.
   - **Retrieval & Contextual Hubness (`embedding_hubness.json`, `contextual_hubness_k_*.json`)**: `f64`-accumulated user centroid (for retrieval hubness), population skewness (`bias=True` without Fisher-Pearson sample adjustment, verified by closed-form unit test), per-`user_tier_{0,1,2}` `mean_nk`, item/user hubness Parquets, and Stage-2 GATv2 contextual hubness (`ctx_exposure_mean_anisotropy` = mean user-to-top-K contextual cosine similarity global + per `user_tier_{0,1,2}`; `ctx_hubness_mean_sim` = mean per-item contextual user–item similarity across unique recommended items; `ctx_hubness_centroid_corr` = Pearson $r$ between item $N_k$ and item mean contextual similarity).
   - **Rank Agreement & Stage-3 Diagnostics (`rank_agreement_k_*.json`, `reranker_diagnostics.json`)**: Reusable Stage-1->2 and Stage-2->3 Overlap@K & Spearman rho; Stage-3 latency, fallback rate, and Reranked-Only NDCG/MRR delta + Win/Loss/Net-Win rates.
   - **Cold-Start Simulations (`stratified_metrics_cold_start_*.json`)**: Follow the `cold-start-movies-simulation-recipe` and `cold-start-users-simulation-recipe` skills for OOV ID handling, detached `Searcher` setup, Stage-3 phantom->real ID substitution, and zero-history Stage-3 fallback verification.
   - **Embedding Diagnostics (`hypersphere_geometry.json`, `twotower_embedding_diagnostics.json`, `gatv2_spherical_fidelity.json`, `embedding_plots/`)**: All-context multi-occurrence GATv2 user & movie spherical fidelity (collecting every contextual representation across Stage-2 `RankerResponse` batches, with P10 R_bar & median vMF kappa), Wang & Isola log-uniformity (`t=2.0`), positive-pair alignment, intrinsic `k=20` movie hubness/anti-hubs (`bias=True`, TwoTower + GATv2), cross-modality centroid gap & Top1/Top15 cosine similarity (persisting `twotower_embedding_diagnostics.json` unconditionally), and 8 pure-Rust `plotters` PNGs per active modality (`tower_embed_*` always, plus `gatv2_embed_*` when Stage 2 is active), with hoisted t-SNE affinity buffers and edge-weighted UMAP negative sampling.
   - **Cross-Metric Analysis, Master Rollup & Output Banner**: Rich `cross_metric_analysis.json` (funnel retention, Stage-2 NDCG/MRR/churn lift, organic-bias-vs-hubness diagnosis, Stage-3 lift/net-win, item-vs-user cold-start bottleneck), complete `summary_metrics.json` & `summary_conclusions.json` matching `comparison-schema-contract.md` top-level sections and nesting, printing the canonicalized `summary_dir` / `parquet_dir` completion banner to `stdout` (per `pta-runner-contract.md`), and keeping the top `//!` module doc-comment header accurate.
4. **Design by Contract & Google-Standard Synthetic Unit Test Suite:**
   - Enforce runtime invariants (finiteness, mathematical bounds, Lorenz monotonicity, tier-key uniqueness, stage cutoff compatibility, join-cardinality preservation) across all metric suites.
   - Write all tests in `mod unit_tests` strictly adhering to `.agents/rules/google-testing-best-practices.md` (DAMP over DRY, one behavior per test, hermetic & deterministic, closed-form & metamorphic assertions, no logic in tests, and consumer Parquet schema read-back assertions).

### Phased Execution Plan
Build and verify in 4 vertical slices, running `rust-eval-verification` after each slice:
- **Slice 1:** Core data/stage abstractions, funnel config & `PTA_*` CLI overrides, deterministic `post_training_analysis::test_analysis` entrypoint wiring, invariant helpers, single-pass stage runners, and orchestration skeleton.
- **Slice 2:** Data Shifts, Stratified Metrics, Coverage/Gini/Lorenz PNG, Popularity Bias, Diversity, and their synthetic unit tests.
- **Slice 3:** Retrieval/Contextual Hubness, Rank Agreement, Stage-3 Diagnostics, Cold-Start Simulations, Hypersphere Geometry, Pure-Rust Cosine UMAP/t-SNE + PNGs, Cross-Metric Analysis, and Master Rollup.
- **Slice 4:** Remaining unit tests (including `AnalysisType::parse_cli`, output-banner formatting, proportional prefix subsampling, and population skewness `bias=True`), `rust-eval-verification`, `python-parity-audit`, and a **mandatory fresh-context bug & review pass** via the general `test-auditor` subagent on `inference_src/test/rust/test/post_training_analysis_by_agent.rs` (passing all PTA domain/contract rule files in the delegation prompt per `pta-builder/agent.md`). Fix all `[CRITICAL]`, `[HIGH]`, and `[MEDIUM]` findings (ignore `[NIT]`; hard cap: 1 review-fix cycle, or max 2 only if a `[CRITICAL]` bug surfaced). Once `test-auditor` passes, execute the **comments-only post-audit documentation pass** (`AGENTS.md` #7 / `pta-builder/agent.md` #7: concise `///` rustdoc on fundamental methods/structs + verify the top `//!` header), then run a final `rust-eval-verification`.
