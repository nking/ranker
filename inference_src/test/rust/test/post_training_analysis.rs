//! ============================================================================
//! Post-Training Evaluation & Diagnostic Suite (`post_training_analysis_by_agent.rs`)
//! ============================================================================
//!
//! USAGE (run from `inference_src/`):
//!
//!   1. Full real-data production analysis (default versions/stage from `TestHarness::new()`):
//!        cd inference_src
//!        cargo test -p inference_engine --release --test post_training_analysis_by_agent \
//!          post_training_analysis::test_analysis -- --exact --nocapture
//!
//!   2. Full real-data analysis with CLI version/stage overrides (zero edits, zero recompile):
//!        cd inference_src
//!        PTA_Q_VER=2 PTA_R_VER=4 PTA_RR_VER=1 PTA_STAGE=s12 \
//!          cargo test -p inference_engine --release --test post_training_analysis_by_agent \
//!          post_training_analysis::test_analysis -- --exact --nocapture
//!
//!      Supported env vars:
//!        - `PTA_Q_VER`                         (i64, default: 1)
//!        - `PTA_R_VER`                         (i64, default: 3)
//!        - `PTA_RR_VER`                        (i64, default: 1)
//!        - `PTA_STAGE`                         (Stage1|s1|1, Stage1Stage2|s12|2, Stage1Stage2Stage3|s123|3; default: Stage1Stage2Stage3)
//!        - `PTA_RERANKER_MAX_USERS`            (usize or "none"/"all", default: quantize-mode cap)
//!        - `PTA_RERANKER_COLD_START_MAX_USERS` (usize or "none"/"all", default: quantize-mode cap)
//!        - `PTA_RERANKER_BATCH_SIZE`           (usize or "none"/"all", default: model metadata batch size)
//!
//!   3. Fast hermetic synthetic unit tests only (no TFS/Triton servers required):
//!        cd inference_src
//!        cargo test -p inference_engine --test post_training_analysis_by_agent unit_tests -- --nocapture
//!
//!   4. Both together:
//!        cd inference_src
//!        cargo test -p inference_engine --release --test post_training_analysis_by_agent -- --nocapture
//!
//! ============================================================================
//!
//! End-to-end offline evaluation harness for the 3-stage recommender funnel:
//!   - Stage 1 (`Stage1`): Two-Tower DNN Query/Candidate Retrieval + USearch ANN (@100, @20)
//!   - Stage 2 (`Stage1Stage2`): + GATv2 Graph Ranker (@20)
//!   - Stage 3 (`Stage1Stage2Stage3`): + Qwen2.5-0.5B-Instruct Reranker (@eval_top_k, e.g., @5)
//!
//! Architecture & Testability:
//!   - All warm-user forward passes run once per stage and are reused across every
//!     metric suite.
//!   - Pure offline metric calculators accept a decoupled pure-data context (DataFrames +
//!     catalog embeddings, zero gRPC clients), enabling fast synthetic unit tests
//!     without running TFS/Triton servers.
//!   - Per-user and per-item Parquet tables are exported alongside JSON summaries
//!     so `compare_post_training_analysis.rs` can run paired statistical significance
//!     tests across model versions.
//!
//! ----------------------------------------------------------------------------
//! SUMMARY OF GENERATED OUTPUTS & FIGURES
//! ----------------------------------------------------------------------------
//! JSON Reports (`bin/post_training_analysis_<suffix>/`):
//!   - `analysis_metadata.json`                 Funnel mode, versions, cutoffs, Stage-3 sample/active rates, evaluated slates
//!   - `data_shifts.json`                       Train/Val/Test & Catalog tier EMDs + 4-shift taxonomy
//!   - `stratified_metrics.json`                Recall, Precision, NDCG, MRR (global, user-tier, null-masked movie-tier)
//!   - `coverage.json`                          Catalog coverage, unbiased Gini, Shannon entropy, interpolated Lorenz shares
//!   - `popularity_bias.json`                   Raw popularity delta + log2 popularity amplification (global & per user-tier)
//!   - `diversity_metrics.json`                 Inter-list & intra-list diversity + baselines (global & per user-tier)
//!   - `embedding_hubness.json`                 Retrieval N_k population skewness, max hub, centroid r & per-user-tier N_k
//!   - `contextual_hubness_k_<K>.json`          Stage-2 GATv2 user->top-K anisotropy (global & per user-tier), item contextual sim & N_k
//!   - `rank_agreement_k_<K>[_reranker].json`   Stage-1->2 and Stage-2->3 `mean_overlap_at_<K>` & `mean_spearman_rho_at_<K>`
//!   - `reranker_diagnostics.json`              Stage-3 latency, fallback rate, NDCG/MRR delta, win/loss/tie & net win rates
//!   - `stratified_metrics_cold_start_*.json`   Warm-twin-excluded OOV movies (blended + pure `_only` + `warm_matched_*`) & zero-history OOV users (+ `warm_matched_*`)
//!   - `twotower_embedding_diagnostics.json`    Stage-1 spherical summary + cross-modality gap (emitted unconditionally)
//!   - `gatv2_spherical_fidelity.json`          Stage-2 movie cross-user & 3-context user perturbation fidelity + Context-1 cross-modality gap
//!   - `hypersphere_geometry.json`              Wang & Isola Uniformity, Alignment & intrinsic k=20 hubness (TwoTower + GATv2 Context-1)
//!   - `cross_metric_analysis.json`             Cross-stage lift, churn-vs-lift, bias-vs-hubness & actionable cold-start root-cause diagnoses
//!   - `summary_metrics.json` / `summary_conclusions.json`  Master rollup & executive summary (surfaces cross-metric + GATv2 fidelity conclusions)
//!
//! Per-Entity Parquet Tables (`bin/parquet_metrics_<suffix>/`):
//!   - Exported per user (`user_id`, `user_tier`) and per item (`movie_id`, `movie_tier`)
//!     so `compare_post_training_analysis.rs` can run paired hypothesis tests (paired t /
//!     Wilcoxon / bootstrap CIs) on identical user/item cohorts across model versions.
//!
//! Diagnostic Figures (PNG):
//!   - `coverage_plots/lorenz_curve_top_<K>_<tag>.png`
//!       100-point interpolated Lorenz curve of item impression share with shaded Gini area.
//!   - `embedding_plots/<root>_{umap|tsne}_users_user_tier.png` (2 plots per active modality)
//!       Unit-normalized user embeddings colored by activity tier (0=Power, 1=Mid, 2=Light).
//!   - `embedding_plots/<root>_{umap|tsne}_movies_movie_tier.png` (2 plots per active modality)
//!       Unit-normalized movie embeddings colored by popularity tier (0=Head, 1=Torso, 2=Tail).
//!   - `embedding_plots/<root>_umap_catalog_anchored_joint_users_movies.png`
//!       Bipartite joint UMAP: users projected onto the movie manifold strictly via
//!       top-15 User->Movie cosine cross-edges (eliminates intra-modality ring artifacts).
//!   - `embedding_plots/<root>_umap_raw_stacked_joint_users_movies.png`
//!       Raw uncentered stacked UMAP showing native modality cone separation on S^(d-1).
//!   - `embedding_plots/<root>_{umap|tsne}_joint_users_movies.png` (2 plots per active modality)
//!       Modality-centered joint UMAP & t-SNE (subtracts mean user/movie centroids per
//!       Liang et al., NeurIPS 2022). All 4 joint plots display `Top1 Sim` and `Gap` in title.
//!     Note: Both `tower_embed_*` (Stage 1) and `gatv2_embed_*` (Stage 2, when active) render
//!     the full 8-PNG suite so geometry shifts across stages can be inspected side-by-side.
//!
//! ----------------------------------------------------------------------------
//! METRIC DEFINITIONS & INTERPRETATION GUIDE
//! ----------------------------------------------------------------------------
//!
//! 1. DATA SHIFT ANALYSIS (`data_shifts.json`)
//!    - Computes catalog movie-tier proportions and splits of P(X, Y) across `train`, `val`,
//!      and `test`: P(X), P(Y=1|X) (raw & normalized), P(Y=1), and P(X|Y=1) for movie & user tiers.
//!    - Normalized 1D Earth Mover's Distance (Wasserstein-1 in [0, 1]) over 3 ordinal tiers:
//!        EMD(P, Q) = 0.5 * sum_{i=0..2} |CDF_P(i) - CDF_Q(i)|
//!        * < 0.015: Excellent stability | 0.015-0.04: Moderate temporal drift | >= 0.04: High drift
//!        * Catalog -> Train EMD > 0.025: Expected head-item concentration in organic ratings.
//!    - Flags Covariate, Label, Concept, and Manifestation shifts (threshold 0.015).
//!    - Why this matters statistically: High Train->Test P(X) drift shifts baseline difficulty
//!      and popularity mix; always verify two compared runs share the same split before
//!      attributing metric deltas to model improvements.
//!
//! 2. STRATIFIED ACCURACY & RANKING (`stratified_metrics.json`)
//!    - Recall@K, Precision@K, NDCG@K, MRR@K (mean & std) vs. analytical hypergeometric random
//!      baselines (Recall = K/M, Precision = N_pos/M, DCG = (N_pos/M)*IDCG(K); > 3x random =
//!      strong signal; MRR > 0.50 strong top-2 surfacing, > 0.20 moderate top-5, <= 0.20 weak).
//!    - Stratified by User Tier (0=Power, 1=Mid, 2=Light) and Movie Tier (0=Head, 1=Torso,
//!      2=Tail). Movie-tier metrics are masked to Null for users with 0 held-out positives in
//!      that tier so users lacking tail/torso ground truth do not dilute tier averages.
//!      Comparative tier conclusions enforce a zero-signal (`max <= 1e-6`) and missing-tier-coverage
//!      (`n_samples == 0`) guard emitting `NO SIGNAL / ...` instead of misleading tier praise.
//!    - Note on effective sample size (`n_samples_movie_tier_*`): Because Tail (Tier 2) positives
//!      are sparse, `n_samples_movie_tier_2` is much smaller than `n_samples_global` (~18% of
//!      users on MovieLens 1M), giving wider confidence intervals on tail accuracy than global.
//!
//! 3. COVERAGE, GINI, SHANNON ENTROPY & LORENZ CURVE (`coverage.json`, `coverage_plots/`)
//!    - Catalog coverage (global, per movie/user tier, and cross-tier), unbiased Gini [0, 1]
//!      (n/(n-1) scaled over the full catalog including 0-count items; > 0.90 echo chamber,
//!      0.45-0.90 healthy balance, < 0.45 very uniform), normalized Shannon entropy H / ln(n)
//!      in [0, 1], and Effective Catalog Size exp(H) (equivalent number of equally-exposed items).
//!    - Exact 100-point linear interpolation of the Lorenz curve (0.01..=1.00 anchored at (0, 0)),
//!      with `bottom_80_share = lorenz_100[79]` (< 5% dead tail / > 15% strong tail) and
//!      `top_10_share = 1.0 - lorenz_100[89]` (> 75% head-heavy).
//!    - Sample-size-equalized user-tier Gini: Raw Gini depends strongly on cohort size (smaller
//!      user groups generate fewer total impressions and therefore mechanically more 0-count
//!      catalog items, inflating Gini). Downsampling tiers 0/1/2 deterministically to the
//!      smallest tier's user count removes that sample-size confound for fair cross-tier comparison.
//!
//! 4. POPULARITY BIAS & LOG-POPULARITY AMPLIFICATION (`popularity_bias.json`)
//!    - Raw popularity delta (`rec_mean_pop - hist_mean_pop`) and log2(1 + pos_train_count)
//!      amplification ratio (`retrieved_log_pop / ground_truth_log_pop`: > 1.15x high bias,
//!      0.85-1.15x neutral, 0.55-0.85x Log-Q tail exploration, < 0.55x aggressive suppression).
//!    - Reported globally AND stratified by `user_tier` (0=Power, 1=Mid, 2=Light) to catch
//!      "Power User Penalty" (when a model ignores rich histories and defaults to blockbusters).
//!
//! 5. INTER-LIST & INTRA-LIST DIVERSITY (`diversity_metrics.json`)
//!    - Inter-List Diversity (IUD = 1 - Mean Pairwise Jaccard) benchmarked against the exact
//!      analytical random Jaccard floor K / (2M - K) (`jaccard_multiplier_vs_random`: < 4x
//!      hyper-personalized, 4-15x moderate, >= 15x homogenized).
//!    - Intra-List Diversity (ILD = mean pairwise cosine distance within a user's slate)
//!      benchmarked against 200 deterministic Monte Carlo random slates (`ild_diversity_ratio`:
//!      < 0.20 extreme clustering, 0.20-0.50 focused, >= 0.50 broad). With 200 random slates,
//!      Monte Carlo baseline standard error is small (~0.001-0.002 on unit embeddings).
//!    - Both IUD and ILD (plus ratios/multipliers) are reported globally AND per `user_tier`.
//!
//! 6. RETRIEVAL HUBNESS & STAGE-2 CONTEXTUAL HUBNESS (`embedding_hubness.json`, `contextual_hubness_k_<K>.json`)
//!    - Retrieval hubness: k-occurrence distribution N_k across the full catalog using population
//!      skewness (`bias=True`, matching `scipy.stats.skew`), max N_k, item-to-user-centroid
//!      Pearson r (skewness > 5.0 with centroid r > 0.50 = universal geometric attractors),
//!      and per-`user_tier` mean hub exposure (`mean_nk`).
//!    - Stage-2 contextual hubness separates two distinct cosine-similarity diagnostics:
//!        * `ctx_exposure_mean_anisotropy` (global & per `user_tier`): mean cosine similarity
//!          between each user's contextual GATv2 vector and its top-K contextual candidate
//!          vectors (> 0.90 severe oversmoothing, 0.70-0.90 moderate, <= 0.70 healthy expressivity).
//!        * `ctx_hubness_mean_sim` & `ctx_hubness_centroid_corr`: mean across unique recommended
//!          items (N_k > 0) of each item's average contextual user-candidate cosine similarity
//!          s_bar_m, and its Pearson correlation with item exposure count N_k(m).
//!
//! 7. HYPERSPHERE GEOMETRY (`hypersphere_geometry.json`)
//!    - Computed for both TwoTower (Stage 1) and GATv2 (Stage 2, when active) on S^(d-1):
//!        * Wang & Isola Log-Uniformity (t = 2.0; lower/more negative = better spherical spread).
//!        * Positive-pair Alignment E[||u - m||_2^2] in [0, 4] (0.70-1.65 healthy multi-interest,
//!          > 1.65 weak alignment, < 0.70 potential overfitting/collapse).
//!        * Intrinsic k=20 movie k-NN hubness: population skewness (`bias=True`, > 2.0 hub
//!          dominance), anti-hub percentage (N_20 == 0 orphans), and max hub count.
//!
//! 8. SPHERICAL FIDELITY & CROSS-MODALITY GEOMETRY (`twotower_embedding_diagnostics.json`, `gatv2_spherical_fidelity.json`)
//!    - `twotower_embedding_diagnostics.json` is emitted unconditionally (even in multi-stage
//!      runs) so Stage-1 vs. Stage-2 geometry changes are directly comparable.
//!    - GATv2 spherical fidelity evaluates:
//!        * Movies (`GATv2_spherical_fidelity_movie`): cross-user contextual candidate occurrences
//!          accumulated across warm Stage-2 `RankerResponse` batches.
//!        * Users (`GATv2_spherical_fidelity_user`, `user_fidelity_context_mode = "candidate_subgraph_perturbation"`):
//!          3 deterministic candidate subgraphs per warm user (Context 1 Warm ANN-100, Context 2
//!          Torso/Tail Hybrid-100, Context 3 Uniform Catalog-100), reporting global Mean Resultant
//!          Length R_bar (mean & P10; >= 0.90 stable, 0.75-0.90 adaptive, < 0.75 polysemous),
//!          Banerjee et al. (2005) median vMF kappa, geodesic angles (mean, P90, robust MAD),
//!          `pct_high_fidelity_r_ge_090` (1.0 if single-context) / `pct_context_polysemous_r_lt_070`,
//!          per-`user_tier_{0,1,2}` R_bar & mean angle, and candidate-subgraph invariance detection
//!          (`mean_angle < 1e-4 deg` & `R_bar >= 0.999999` -> `[CANDIDATE-SUBGRAPH INVARIANT — GATv2 User]`).
//!    - Single-vector GATv2 hypersphere geometry, cross-modality geometry (Centroid Gap
//!      ||u_bar - m_bar||_2 and Mean User->Top1/Top15 Cosine Sim), and `gatv2_embed_*.png`
//!      use Context-1 (Warm ANN) user_reprs and Context-1 movie centroids exclusively.
//!
//! 9. RANK AGREEMENT, CHURN & STAGE-3 RERANKER DIAGNOSTICS (`rank_agreement_k_*.json`, `reranker_diagnostics.json`)
//!    - Stage-1->2 and Stage-2->3 slate Overlap@K and Spearman rank correlation rho on surviving items.
//!    - Stage-3 subsampling uses deterministic proportional tier-stratified prefix subsampling
//!      (largest-remainder quotas matching the full cohort's user-tier ratios so global `@K`
//!      estimates remain unbiased, unlike equal N/3 sampling which overweights Power users).
//!      Prefix nesting guarantees that a 250-user cap is an exact subset of a 1,000-user cap,
//!      preserving exact user pairing when comparing checkpoints run at different caps.
//!    - Default Stage-3 caps by `quantize_mode`: `smoothquant_w8a8` (or unrecognized mode) ->
//!      250 warm / 150 CS; `fp32` -> 1,000 / 400; `awq_w4a16` -> all / 1,000 (overridable via
//!      `PTA_RERANKER_*`). Reports latency (ms/query), cold-start fallback rate, Reranked-Only
//!      NDCG/MRR deltas, and query-level Win / Loss / Tie / Net-Win rates.
//!
//! 10. COLD-START ITEM & USER SIMULATIONS (`stratified_metrics_cold_start_*.json`)
//!     - Warm-twin-excluded OOV movies (~501 tier-stratified movies with >= 5 test positives):
//!       deactivates warm twins in Stage-1 ANN via finite anti-aligned unit vector + over-fetch
//!       filtering (with pigeonhole retry for opposite-hemisphere users), keeps authentic history
//!       embeddings intact for Stage-2 GATv2, enforces collision-free Stage-3 substitution, and
//!       reports blended (`_cold_start_movies`), pure (`_cold_start_movies_only`), and paired
//!       `warm_matched_*_cold_start_movies_only` views (`effective_catalog_size = original`).
//!     - Zero-leakage OOV users (up to 501 proportionally tier-stratified users with >= 1 test
//!       positive): uses Stage-1 OOV `user_id = 0` with ZERO Stage-1 history masking
//!       (`Some(&new_user_ids)`), asserts Stage-3 fallback `reranked_indicator == 0`, and emits
//!       paired `warm_matched_*_cold_start_users` baselines on the exact same user cohort.
//!
//! ----------------------------------------------------------------------------
//! 11. STATISTICAL POWER, SAMPLE SIZES & INTERPRETING DIFFERENCES
//! ----------------------------------------------------------------------------
//! When comparing two model versions (via `compare_post_training_analysis.rs` on exported
//! Parquet tables) or reading Stage-3 / cold-start lift numbers, keep these principles in mind:
//!
//! A. What H_0, p-Value, Test Size, T-Tests, Statistical Power & MDE Mean:
//!    - H_0 (Null Hypothesis):
//!      The baseline claim in the form "parameter = hypothesized value" (e.g., delta = 0
//!      between Model B and Model A) -- analogous to the presumption of innocence before
//!      presentation of evidence.
//!    - p-Value:
//!      The probability of observing a test statistic at least as extreme as the observed
//!      result assuming H_0 is true. Equivalently, the smallest significance level `alpha`
//!      at which we would reject H_0:
//!
//!        0 <---- [ REJECT H0 ] ------------|------------ [ FAIL TO REJECT H0 ] ----> 1
//!                p-value <= alpha          ^              p-value > alpha
//!                                    alpha (e.g. 0.05; 
//!                                    test size <= alpha)
//!
//!      Caveat: A large p-value is NOT strong evidence in favor of H_0 (hence "fail to
//!      reject", not "accept"). A large p-value can occur for two reasons:
//!        (i)  H_0 is true, OR
//!        (ii) H_0 is false, but the test has low power (too small N or noisy metric).
//!    - Significance Level (alpha), Test Size & Sample Size (N):
//!      The significance level `alpha` (conventionally 0.05) is the chosen upper bound on
//!      the Type I error rate (false positive, FP) -- i.e., falsely rejecting a true H_0.
//!      Formally, the *size* of a test is its actual maximum Type I error probability under
//!      H_0 (a valid level-alpha test satisfies size <= alpha). For an exact continuous
//!      test like a paired t-test under its assumptions, size == alpha; for discrete tests
//!      (e.g., sign/Wilcoxon tests with ties) or conservative FWER corrections, actual size
//!      can be strictly less than alpha.
//!    - Sample size `N` is the number of paired observational units in the test
//!      (evaluated users for user-level metrics like NDCG/MRR/diversity, or catalog
//!      movies for item-level metrics like exposure frequency and item hubness):
//!      * `alpha` caps the false-positive rate, while larger `N` increases statistical power.
//!    - T-Test Rejection Rules (where `t_{p, df} > 0` is the upper-tail critical value
//!      with `df = N - 1` degrees of freedom):
//!        * Lower-tail (left-sided) test:  reject H_0 if t <= -t_{alpha, df}
//!        * Upper-tail (right-sided) test: reject H_0 if t >=  t_{alpha, df}
//!        * Two-tailed test (default):     reject H_0 if |t| >= t_{alpha/2, df}
//!          (equivalently, t <= -t_{alpha/2, df} or t >= t_{alpha/2, df})
//!
//!      Two-tailed t-statistic scale (under H_0, df = N - 1):
//!        -inf <--[ REJECT ]-------|--------[ FAIL TO REJECT H0 ]--------|-------[ REJECT ]--> +inf
//!                          -t_{alpha/2,df}           0           +t_{alpha/2,df}
//!           area = alpha/2                   area = 1 - alpha                   area = alpha/2
//!           CDF <= alpha/2                                                      CDF >= 1 - alpha/2
//!
//!        (total H_0 probability in both rejection tails = test size <= alpha)
//!        Note: observed t = mean_delta / (s_d / sqrt(N)), so larger N scales |t| up by
//!              sqrt(N) and tightens t_{a/2, df} slightly toward z_{a/2} (= 1.96).
//!    - Statistical Power (1 - beta, conventionally targeted at 80% at two-sided alpha = 0.05):
//!      The probability of detecting a true effect (improvement or regression) when one
//!      actually exists -- formally, P(reject H_0 | H_1 is true), where `beta` is the
//!      Type II error rate (false-negative probability, FN). Power depends on the test &
//!      significance level `alpha`, sample size `N`, and effect size relative to noise:
//!
//!      Null (H_0: delta = 0) vs. Alternative (H_1: true delta > 0), upper-tail view:
//!
//!                     H0 (delta = 0)          H1 (true delta > 0)
//!                     .---.                   .---.
//!                   .'     '.               .'     '.
//!                  /         '.     |     .'         \
//!                 /            '-.  |  .-'            \
//!            ____/________________.'|'.________________\____
//!                                   ^
//!                        critical cutoff (alpha)
//!                                   |<-- test size (<= alpha, FP under H_0)
//!                      <--- beta -->|    (FN under H_1, left of cutoff)
//!                                   |<----- power (1 - beta) -----> (TP under H_1)
//!
//!      How each lever moves this picture:
//!        * Larger N (more users)  -> SE = s_d / sqrt(N) shrinks -> curves narrow and
//!                                    separate in t-units -> beta drops, power rises,
//!                                    and MDE shrinks as 1 / sqrt(N).
//!        * Smaller N              -> wider curves, more overlap -> high beta (low power).
//!        * Larger alpha (e.g. .10)-> cutoff shifts LEFT -> higher power, higher FP (size).
//!        * Larger true delta      -> H_1 shifts RIGHT -> less overlap -> higher power.
//!    - Minimum Detectable Effect (MDE):
//!      The smallest true delta a test can reliably detect at 80% power. For a paired
//!      two-sided t-test on N users with per-user delta std `s_d` (normal approximation;
//!      for N < 30, replace z with t_{df=N-1}):
//!        MDE ~= (z_{0.975} + z_{0.80}) * s_d / sqrt(N) ~= 2.80 * s_d / sqrt(N)
//!      Equivalently, minimum detectable paired standardized effect size is:
//!        Cohen's d_z = |mean_delta| / s_d >= 2.80 / sqrt(N)
//!    - "Not statistically significant" (p >= 0.05) on a small cohort does NOT prove zero
//!      effect -- it often means the true lift is smaller than the cohort's MDE. Conversely,
//!      at very large N, tiny practically meaningless deltas can still reach p < 0.01; always
//!      weigh both statistical significance AND practical/business effect size.
//!
//! B. Why Paired Per-User Tests Matter (Parquet Exports):
//!    - Exporting per-user metrics lets `compare_post_training_analysis.rs` compute paired
//!      differences d_u = metric_B(u) - metric_A(u) on the exact same users.
//!    - Because two models share user-level difficulty variance (positive correlation rho > 0),
//!      Var(d) = Var(A) + Var(B) - 2*rho*sd(A)*sd(B) is typically much smaller than an unpaired
//!      two-sample comparison, substantially increasing power without adding more users.
//!
//! C. Typical Power & MDE Benchmarks Across Cohorts (two-sided alpha = 0.05, 80% power):
//!    +--------------------------------+--------+------------+----------------------------------------+
//!    | Cohort / Slice                 | Typ. N | Min d_z    | Practical Interpretation               |
//!    +--------------------------------+--------+------------+----------------------------------------+
//!    | Warm Stage 1 & 2 (@100, @20)   | ~5,096 | >= 0.039   | Very high power; detects ~0.002-0.004  |
//!    |   - Individual user tiers      | 960-3k | >= 0.05-09 | NDCG@20 deltas reliably; tier slices   |
//!    |   - Tail movie tier (masked)   |   ~905 | >= 0.093   | are also well-powered.                 |
//!    +--------------------------------+--------+------------+----------------------------------------+
//!    | Stage 3 (`fp32` / override)    |  1,000 | >= 0.089   | Good global & mid-tier power; cuts MDE |
//!    |                                |        |            | by 2x vs N=250.                        |
//!    +--------------------------------+--------+------------+----------------------------------------+
//!    | Cold-Start Users (@100/@20/@5) |   ~501 | >= 0.125   | Good global & proportional tier power  |
//!    |   - Light user tier (Tier 2)   |   ~100 | >= 0.28    | (>= 1 pos sampling preserves Light     |
//!    |                                |        |            | user representation without starvation)|
//!    +--------------------------------+--------+------------+----------------------------------------+
//!    | Stage 3 Warm (`smoothquant`)   |    250 | >= 0.177   | Powered for medium-to-large global     |
//!    |   - Power / Light / Tail slice |  45-55 | >= 0.38-42 | lifts (~0.015-0.025 NDCG@5); small     |
//!    |                                |        |            | tier slices are underpowered.          |
//!    +--------------------------------+--------+------------+----------------------------------------+
//!    | Stage 3 Cold-Start Movies (@5) |    150 | >= 0.229   | Powered for large global lifts only    |
//!    |   - Power / Light / Tail slice |  28-35 | >= 0.47-53 | (~0.02-0.03 NDCG@5); tier slices are   |
//!    |                                |        |            | directional only.                      |
//!    +--------------------------------+--------+------------+----------------------------------------+
//!    Tip: If a Stage-3 checkpoint shows a promising but noisy lift at N=250, re-run with
//!    `PTA_RERANKER_MAX_USERS=1000` (or `all`) to halve the MDE before making a ship decision.
//!
//! D. High Tie Rates at `@5` (Win / Loss / Net-Win Effective Sample Size):
//!    - At top-5 cutoffs, most users (~75-85%) have zero ground-truth hits in both Stage-2 and
//!      Stage-3 slates, yielding `delta = 0` ties.
//!    - Non-parametric sign / Wilcoxon tests and Net Win Rate depend primarily on the count of
//!      discordant (non-tie) users `n_disc = n_wins + n_losses` (e.g., ~40-50 users out of
//!      250). Always check `n_users_reranked`, `reranked_only_tie_rate_vs_s2`, and Win/Loss
//!      counts alongside Net Win Rate.
//!
//! E. Multiple Comparisons & False Discoveries:
//!    - This suite reports metrics across up to 6 slates x 4 accuracy metrics x 6 user/movie
//!      tiers (>100 hypothesis tests if every cell is tested individually). At alpha = 0.05,
//!      ~5% of truly null cells will appear "significant" by chance alone.
//!    - Treat global primary-endpoint metrics (e.g., Recall@100, NDCG@20, Reranked-Only NDCG@5)
//!      as confirmatory tests, and apply multiple-testing correction (Benjamini-Hochberg FDR or
//!      Holm-Bonferroni, as implemented in `compare_post_training_analysis.rs`) when interpreting
//!      secondary stratified slices.
//! ============================================================================

use std::path::PathBuf;
use std::{env, fs};

use polars::prelude::LazyFrame;
use serde::{Deserialize, Serialize};

pub mod helper {
    // Include helper functions directly
    include!("helper.rs");
    include!("helper_users.rs");
}

use crate::helper::{
    get_bin_dir, get_config_json_uri, get_embeddings_uris, get_movie_tiers_df, get_user_tiers_df,
    load_and_concat_parquet,
};
use helper::{ensure_plotters_font_registered, get_train_val_test_liked_uris, DataSize};
use inference_engine::app_config::AppConfig;
use inference_engine::movie_db::MovieDb;
use inference_engine::orchestrator::Orchestrator;
use inference_engine::tensorflow::serving::model_spec::VersionChoice;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum AnalysisType {
    /// Only analyze Stage-1 retrieval (ANN + TwoTowerDNN query/candidate models).
    /// Downstream ranker/reranker loaded by Orchestrator are treated as placeholders and not invoked.
    Stage1,
    /// Analyze Stage-1 retrieval and Stage-2 GATv2 ranking results.
    Stage1Stage2,
    /// Analyze Stage-1 retrieval, Stage-2 GATv2 ranking, and Stage-3 Qwen2.5 reranking results.
    Stage1Stage2Stage3,
}

impl AnalysisType {
    fn as_str(&self) -> &'static str {
        match self {
            AnalysisType::Stage1 => "Stage1",
            AnalysisType::Stage1Stage2 => "Stage1Stage2",
            AnalysisType::Stage1Stage2Stage3 => "Stage1Stage2Stage3",
        }
    }

    fn parse_cli(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "stage1" | "s1" | "1" => Ok(AnalysisType::Stage1),
            "stage1stage2" | "stage1_stage2" | "s12" | "12" | "2" => {
                Ok(AnalysisType::Stage1Stage2)
            }
            "stage1stage2stage3" | "stage1_stage2_stage3" | "s123" | "123" | "3" => {
                Ok(AnalysisType::Stage1Stage2Stage3)
            }
            other => Err(format!(
                "Invalid PTA_STAGE='{}'; expected Stage1|s1|1, Stage1Stage2|s12|2, or Stage1Stage2Stage3|s123|3",
                other
            )),
        }
    }

    fn includes_stage2(&self) -> bool {
        matches!(self, AnalysisType::Stage1Stage2 | AnalysisType::Stage1Stage2Stage3)
    }

    fn includes_stage3(&self) -> bool {
        matches!(self, AnalysisType::Stage1Stage2Stage3)
    }

    fn dir_suffix(&self, q_ver: i64, r_ver: i64, rr_ver: i64) -> String {
        match self {
            AnalysisType::Stage1 => format!("q{:02}", q_ver),
            AnalysisType::Stage1Stage2 => format!("q{:02}_r{:02}", q_ver, r_ver),
            AnalysisType::Stage1Stage2Stage3 => {
                format!("q{:02}_r{:02}_rr{:02}", q_ver, r_ver, rr_ver)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RerankerCapOverride {
    DefaultByMode,
    Unlimited,
    MaxUsers(usize),
}

fn parse_cap_override_str(var: &str, raw: &str) -> Result<RerankerCapOverride, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(RerankerCapOverride::DefaultByMode);
    }
    if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("all") {
        Ok(RerankerCapOverride::Unlimited)
    } else {
        trimmed
            .parse::<usize>()
            .map(RerankerCapOverride::MaxUsers)
            .map_err(|e| format!("Invalid {}='{}': {}", var, raw, e))
    }
}

fn parse_env_cap_override(var: &str) -> RerankerCapOverride {
    match env::var(var) {
        Ok(val) => parse_cap_override_str(var, &val).unwrap_or_else(|msg| panic!("{}", msg)),
        Err(_) => RerankerCapOverride::DefaultByMode,
    }
}

fn parse_env_i64(var: &str, default: i64) -> i64 {
    match env::var(var) {
        Ok(val) if !val.trim().is_empty() => val
            .trim()
            .parse::<i64>()
            .unwrap_or_else(|e| panic!("Invalid {}='{}': {}", var, val, e)),
        _ => default,
    }
}

fn parse_env_opt_usize(var: &str, default: Option<usize>) -> Option<usize> {
    match env::var(var) {
        Ok(val) if !val.trim().is_empty() => {
            let trimmed = val.trim();
            if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("all") {
                None
            } else {
                Some(
                    trimmed
                        .parse::<usize>()
                        .unwrap_or_else(|e| panic!("Invalid {}='{}': {}", var, val, e)),
                )
            }
        }
        _ => default,
    }
}

fn parse_env_stage(var: &str, default: AnalysisType) -> AnalysisType {
    match env::var(var) {
        Ok(val) if !val.trim().is_empty() => {
            AnalysisType::parse_cli(&val).unwrap_or_else(|msg| panic!("{}", msg))
        }
        _ => default,
    }
}

/// Resolves the Stage-1 movie embedding catalog Parquet URI for `q_ver`.
///
/// Preconditions: `versioned_movie_emb` points to `bi-encoder/<q_ver>/movie_emb-*.parquet`.
/// Edge cases: Falls back to `config_default_path` only when `q_ver == 1`; fails fast with an
/// actionable error for any other `q_ver` to prevent silently mixing incompatible latent spaces.
fn resolve_movie_embeddings_uri(
    q_ver: i64,
    versioned_movie_emb: &std::path::Path,
    config_default_path: &str,
) -> Result<String, String> {
    if versioned_movie_emb.exists() {
        return Ok(versioned_movie_emb.to_string_lossy().into_owned());
    }
    if q_ver == 1 && std::path::Path::new(config_default_path).exists() {
        return Ok(config_default_path.to_string());
    }
    Err(format!(
        "Movie embeddings Parquet for PTA_Q_VER={} not found at '{}' (cannot silently fall back to v1 '{}')",
        q_ver,
        versioned_movie_emb.display(),
        config_default_path
    ))
}

fn resolve_candidate_models_path(
    raw_candidate_models_path: &str,
    resolved_query_models_path: &str,
    q_ver: i64,
) -> String {
    let raw_path = std::path::Path::new(raw_candidate_models_path);
    let candidate_dir = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        let joined = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(raw_path);
        fs::canonicalize(&joined).unwrap_or(joined)
    };
    let candidate_hparams = candidate_dir
        .join(q_ver.to_string())
        .join("assets.extra/hyperparameters.json");
    if candidate_hparams.exists() {
        candidate_dir.to_string_lossy().into_owned()
    } else {
        resolved_query_models_path.to_string()
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CandidateType {
    HardNegatives,
    ANN,
}

struct TestHarness {
    orchestrator: Orchestrator,
    #[allow(dead_code)]
    test_uris: Vec<String>, // uris to the test data file
    #[allow(dead_code)]
    ratings_uris: Vec<String>, // uris for all train and val split data files
    train_history_df: LazyFrame, // polars dataframe of train + val ratings (user_id, movie_id, rating, timestamp)
    pos_train_df: LazyFrame,     // polars dataframe of train split positive ratings (Y=1)
    full_train_df: LazyFrame,    // polars dataframe of all train split ratings (pos + rating 3 + disliked)
    pos_val_df: LazyFrame,       // polars dataframe of val split positive ratings (Y=1)
    full_val_df: LazyFrame,      // polars dataframe of all val split ratings (pos + rating 3 + disliked)
    pos_test_df: LazyFrame,      // polars dataframe of test split positive ratings (Y=1)
    full_test_df: LazyFrame,     // polars dataframe of all test split ratings (pos + optional 3 + disliked)
    has_full_test_split: bool,   // true if test_3 or test_disliked URIs were available alongside test_liked
    #[allow(dead_code)]
    movies_df: LazyFrame,        // polars dataframe of movie_id, title, genres
    num_catalog_users: usize,    // number of users in MovieLens 1M
    num_catalog_movies: usize,   // number of movies in MovieLens 1M
    tower_embed_len: usize,      // embedding dimension of Stage-1 TwoTowerDNN query/candidate models
    #[allow(dead_code)]
    ranker_embed_len: usize,     // embedding dimension of Stage-2 GraphRanker GATv2 representations
    movie_tiers_df: LazyFrame,   // columns: ["movie_id", "movie_tier"] (0=head, 1=torso, 2=tail)
    user_tiers_df: LazyFrame,    // columns: ["user_id", "user_tier"] (0=power, 1=mid-tail, 2=light)
    candidate_uri: String,       // TFS endpoint URI for Stage-1 candidate tower model
    candidate_models_path: String, // directory holding versioned Stage-1 candidate tower saved_models
    movies_path: String,         // URI to movies parquet file
    query_version_num: i64,      // version number for Stage-1 TwoTowerDNN
    ranker_version_num: i64,     // version number for Stage-2 GraphRanker
    reranker_version_num: i64,   // version number for Stage-3 Qwen-Reranker
    analysis_type: AnalysisType, // funnel depth to execute and analyze
    /// Optional explicit cap on users evaluated through Stage-3 reranker (proportional tier-stratified prefix).
    /// When `DefaultByMode`, a quantize-mode-aware default is chosen from `reranker_metadata.quantize_mode`
    /// (`"smoothquant_w8a8"` -> 250, `"fp32"` -> 1000, `"awq_w4a16"` -> all users,
    /// unrecognized mode -> conservative 250).
    reranker_max_users_override: RerankerCapOverride,
    /// Optional explicit cap on users evaluated through Stage-3 reranker for cold-start movie simulation.
    /// When `DefaultByMode`, defaults by `quantize_mode` (`"smoothquant_w8a8"` / unrecognized -> 150,
    /// `"fp32"` -> 400, `"awq_w4a16"` -> 1000).
    reranker_cold_start_max_users_override: RerankerCapOverride,
    /// Optional micro-batch size override for Stage-3 reranker calls during analysis.
    /// When `None`, defaults to `reranker_metadata.per_device_eval_batch_size`.
    reranker_batch_size_override: Option<usize>,
}

impl TestHarness {
    async fn new() -> Self {
        // =========================================================================
        // DEFAULTS (override at runtime via PTA_* env vars; see Usage header above)
        // =========================================================================
        let q_ver: i64 = parse_env_i64("PTA_Q_VER", 1); // Stage-1 query/candidate TwoTowerDNN version
        let r_ver: i64 = parse_env_i64("PTA_R_VER", 3); // Stage-2 GATv2 graph-ranker version (ignored in Stage1)
        let rr_ver: i64 = parse_env_i64("PTA_RR_VER", 1); // Stage-3 Qwen2.5 reranker version (ignored unless Stage1Stage2Stage3)
        let analysis_type = parse_env_stage("PTA_STAGE", AnalysisType::Stage1Stage2Stage3);
        let reranker_max_users_override: RerankerCapOverride =
            parse_env_cap_override("PTA_RERANKER_MAX_USERS");
        let reranker_cold_start_max_users_override: RerankerCapOverride =
            parse_env_cap_override("PTA_RERANKER_COLD_START_MAX_USERS");
        let reranker_batch_size_override: Option<usize> =
            parse_env_opt_usize("PTA_RERANKER_BATCH_SIZE", None);
        // =========================================================================

        println!(
            "
[SETUP]: Initializing post-training analysis harness (analysis_type={:?}, q_ver={}, r_ver={}, rr_ver={})...",
            analysis_type, q_ver, r_ver, rr_ver
        );
        let config_path = get_config_json_uri().to_string();
        let config = AppConfig::load_from_file(&config_path)
            .expect("Could not load config json file");

        let query_uri = config.query_uri.clone();
        let ranker_uri = config.ranker_uri.clone();
        let candidate_uri = config.candidate_uri.clone();
        let ranker_n_local_devices = config.ranker_n_local_devices;
        let user_db_path: PathBuf = config.user_db_path.clone();
        let persisted_index_path: PathBuf = config.persisted_index_path.clone();
        let movies_path: String = config.movies_path.clone();
        let (_, versioned_movie_emb) = get_embeddings_uris(q_ver as i32);
        let movie_embeddings_uri: String = resolve_movie_embeddings_uri(
            q_ver,
            std::path::Path::new(&versioned_movie_emb),
            &config.movie_embeddings_path,
        )
        .unwrap_or_else(|msg| panic!("{}", msg));
        let candidate_models_path: String = resolve_candidate_models_path(
            &config.candidate_models_path,
            &config.query_models_path,
            q_ver,
        );

        // Exclude test split ratings from UserHistory so we evaluate cleanly on held-out test items
        let ratings_map = get_train_val_test_liked_uris(DataSize::Full, false);
        let ratings_uris_owned: Vec<String> = vec![
            ratings_map.get("train_liked").unwrap().clone(),
            ratings_map.get("train_3").unwrap().clone(),
            ratings_map.get("train_disliked").unwrap().clone(),
            ratings_map.get("val_liked").unwrap().clone(),
            ratings_map.get("val_3").unwrap().clone(),
            ratings_map.get("val_disliked").unwrap().clone(),
        ];
        let ratings_uri_slices: Vec<&str> = ratings_uris_owned.iter().map(String::as_str).collect();
        let test_ratings_uris = vec![ratings_map.get("test_liked").unwrap().clone()];

        let orchestrator = Orchestrator::new(
            query_uri,
            ranker_uri,
            config.reranker_uri,
            config.query_models_path,
            config.ranker_models_path,
            config.reranker_models_path,
            config.ranker_serving_is_batched,
            &movie_embeddings_uri,
            ratings_uri_slices.clone(),
            ranker_n_local_devices,
            persisted_index_path,
            user_db_path,
            movies_path.clone(),
            config.movie_tiers_path,
        )
        .await
        .expect("Failed to initialize Orchestrator");

        // Load DataFrames (including per-split positive and full ratings for Data Shift EMD analysis)
        let train_liked_uri = ratings_map.get("train_liked").unwrap().as_str();
        let train_full_uris = [
            train_liked_uri,
            ratings_map.get("train_3").unwrap().as_str(),
            ratings_map.get("train_disliked").unwrap().as_str(),
        ];
        let val_liked_uri = ratings_map.get("val_liked").unwrap().as_str();
        let val_full_uris = [
            val_liked_uri,
            ratings_map.get("val_3").unwrap().as_str(),
            ratings_map.get("val_disliked").unwrap().as_str(),
        ];
        let mut test_full_uris: Vec<&str> = vec![test_ratings_uris[0].as_str()];
        if let Some(u) = ratings_map.get("test_3") {
            if std::path::Path::new(u).exists() {
                test_full_uris.push(u.as_str());
            }
        }
        if let Some(u) = ratings_map.get("test_disliked") {
            if std::path::Path::new(u).exists() {
                test_full_uris.push(u.as_str());
            }
        }
        let has_full_test_split = test_full_uris.len() > 1;

        let pos_train_df: LazyFrame = load_and_concat_parquet(&[train_liked_uri])
            .expect("Error reading train_liked ratings into df");
        let full_train_df: LazyFrame = load_and_concat_parquet(&train_full_uris)
            .expect("Error reading full train ratings into df");
        let pos_val_df: LazyFrame = load_and_concat_parquet(&[val_liked_uri])
            .expect("Error reading val_liked ratings into df");
        let full_val_df: LazyFrame = load_and_concat_parquet(&val_full_uris)
            .expect("Error reading full val ratings into df");
        let pos_test_df: LazyFrame =
            load_and_concat_parquet(&[test_ratings_uris[0].as_str()])
                .expect("Error reading test ratings into df");
        let full_test_df: LazyFrame = load_and_concat_parquet(&test_full_uris)
            .expect("Error reading full test ratings into df");
        let train_history_df: LazyFrame = load_and_concat_parquet(&ratings_uri_slices)
            .expect("Error reading train+val ratings into df");
        let movies_df: LazyFrame =
            load_and_concat_parquet(&[movies_path.as_str()])
                .expect("Error reading movie catalog into df");
        println!(
            "{}",
            movies_df
                .clone()
                .collect()
                .expect("Error collecting movies_df")
                .head(Some(5))
        );

        let movie_tiers_df = get_movie_tiers_df(&train_history_df, &movies_df);

        let user_parquet = config
            .user_db_path
            .with_extension("parquet")
            .to_string_lossy()
            .into_owned();
        let users_df: LazyFrame =
            load_and_concat_parquet(&[&user_parquet]).expect("Error reading users into df");
        let user_tiers_df: LazyFrame = get_user_tiers_df(&train_history_df, &users_df);

        let query_metadata = orchestrator
            .get_or_fetch_query_metadata(Some(VersionChoice::Version(q_ver)))
            .await
            .expect("Error fetching query metadata");

        // In Stage1 mode, fetch latest placeholder ranker metadata for catalog sizes & default cutoffs
        let ranker_meta_choice = if analysis_type.includes_stage2() {
            Some(VersionChoice::Version(r_ver))
        } else {
            None
        };
        let ranker_metadata = orchestrator
            .get_or_fetch_ranker_metadata(ranker_meta_choice)
            .await
            .expect("Error fetching ranker metadata");

        Self {
            orchestrator,
            test_uris: test_ratings_uris,
            ratings_uris: ratings_uris_owned,
            movies_df,
            num_catalog_users: ranker_metadata.num_catalog_users,
            num_catalog_movies: ranker_metadata.num_catalog_movies,
            tower_embed_len: query_metadata.embed_len,
            ranker_embed_len: ranker_metadata.out_features,
            train_history_df,
            pos_train_df,
            full_train_df,
            pos_val_df,
            full_val_df,
            pos_test_df,
            full_test_df,
            has_full_test_split,
            movie_tiers_df,
            user_tiers_df,
            candidate_uri,
            candidate_models_path,
            movies_path,
            query_version_num: q_ver,
            ranker_version_num: r_ver,
            reranker_version_num: rr_ver,
            analysis_type,
            reranker_max_users_override,
            reranker_cold_start_max_users_override,
            reranker_batch_size_override,
        }
    }
}

impl Drop for TestHarness {
    fn drop(&mut self) {
        println!("[TEARDOWN]");
    }
}

#[cfg(test)]
mod post_training_analysis {
    use std::cmp::Ordering;
    use std::collections::{BTreeMap, HashMap};
    use std::error::Error;
    use std::fs::File;
    use std::io::BufWriter;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    #[allow(unused_imports)]
    use plotters::prelude::*;
    #[allow(unused_imports)]
    use polars::df;
    use polars::prelude::*;
    #[allow(unused_imports)]
    use rayon::prelude::*;
    use rustc_hash::{FxHashMap, FxHashSet};
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};
    #[allow(unused_imports)]
    use tonic::{Request, Status};

    use super::*;
    use crate::helper::get_unique_user_and_first_timestamp;
    use inference_engine::embeddings_ann::Searcher;
    #[allow(unused_imports)]
    use inference_engine::model_client::CandidateModelClient;
    #[allow(unused_imports)]
    use inference_engine::pb::recommender_service_server::RecommenderService;
    #[allow(unused_imports)]
    use inference_engine::pb::{
        CandidatesResponse, MoviesRequest, RankerResponse, RerankerResponse, UsersRequest,
    };
    use inference_engine::ranker_model_metadata::RankerModelMetadata;
    use inference_engine::reranker_model_metadata::RerankerModelMetadata;
    use inference_engine::tensorflow::serving::model_spec::VersionChoice;
    use inference_engine::user_history::UserHistory;
    use inference_engine::util::get_top_k_desc_diagnostic;

    // =========================================================================
    // SLICE 1: CORE DATA ABSTRACTIONS, INVARIANTS, SUBSAMPLING & STAGE RUNNERS
    // =========================================================================

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct EvaluatedSlateMeta {
        tag: String,
        k: usize,
        n_users: usize,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct AnalysisMetadata {
        analysis_type: String,
        query_version_num: i64,
        ranker_version_num: Option<i64>,
        reranker_version_num: Option<i64>,
        num_candidates: usize,
        ranker_top_k: Option<usize>,
        reranker_top_k: Option<usize>,
        reranker_quantize_mode: Option<String>,
        n_users_total: usize,
        n_users_reranked_eval: usize,
        reranker_active_rate: f64,
        evaluated_slates: Vec<EvaluatedSlateMeta>,
    }

    #[allow(dead_code)]
    #[derive(Debug, Clone)]
    struct Stage1Output {
        user_ids: Vec<i32>,
        timestamps: Vec<i64>,
        user_embeddings: Vec<f32>,
        candidate_ids: Vec<i32>,
        num_candidates: usize,
        embed_len: usize,
    }

    #[allow(dead_code)]
    #[derive(Debug, Clone)]
    struct Stage2Output {
        user_ids: Vec<i32>,
        movie_ids: Vec<i32>,
        scores: Vec<f32>,
        user_reprs: Vec<f32>,
        cand_reprs: Vec<f32>,
        ranker_top_k: usize,
        out_features: usize,
        all_user_ctx_reprs: HashMap<i32, Vec<Vec<f32>>>,
        all_movie_ctx_reprs: HashMap<i32, Vec<Vec<f32>>>,
    }

    #[allow(dead_code)]
    #[derive(Debug, Clone)]
    struct Stage3Output {
        eval_user_indices: Vec<usize>,
        user_ids: Vec<i32>,
        movie_ids: Vec<i32>,
        scores: Vec<f32>,
        reranked_indicators: Vec<i32>,
        eval_top_k: usize,
        batch_size: usize,
        quantize_mode: String,
        total_inference_ms: f64,
    }

    #[derive(Debug, Clone)]
    struct SlateData {
        tag: String,
        k: usize,
        user_ids: Vec<i32>,
        movie_ids: Vec<i32>,
    }

    impl SlateData {
        fn from_flat(tag: impl Into<String>, k: usize, user_ids: Vec<i32>, movie_ids: Vec<i32>) -> Self {
            assert_eq!(
                movie_ids.len(),
                user_ids.len() * k,
                "SlateData shape mismatch: movie_ids={} != users={} * k={}",
                movie_ids.len(),
                user_ids.len(),
                k
            );
            Self {
                tag: tag.into(),
                k,
                user_ids,
                movie_ids,
            }
        }

        fn slice_top_k(&self, new_tag: impl Into<String>, new_k: usize) -> Self {
            assert!(
                new_k > 0 && new_k <= self.k,
                "slice_top_k: new_k ({}) must be in 1..={}",
                new_k,
                self.k
            );
            let mut sliced = Vec::with_capacity(self.user_ids.len() * new_k);
            for u in 0..self.user_ids.len() {
                let base = u * self.k;
                sliced.extend_from_slice(&self.movie_ids[base..base + new_k]);
            }
            Self::from_flat(new_tag, new_k, self.user_ids.clone(), sliced)
        }

        fn subset_users_top_k(
            &self,
            new_tag: impl Into<String>,
            user_indices: &[usize],
            new_k: usize,
        ) -> Self {
            assert!(
                new_k > 0 && new_k <= self.k,
                "subset_users_top_k: new_k ({}) must be in 1..={}",
                new_k,
                self.k
            );
            let mut sub_users = Vec::with_capacity(user_indices.len());
            let mut sub_movies = Vec::with_capacity(user_indices.len() * new_k);
            for &idx in user_indices {
                sub_users.push(self.user_ids[idx]);
                let base = idx * self.k;
                sub_movies.extend_from_slice(&self.movie_ids[base..base + new_k]);
            }
            Self::from_flat(new_tag, new_k, sub_users, sub_movies)
        }
    }

    /// Decoupled pure-data evaluation context shared across all offline metric suites (zero gRPC/live I/O).
    ///
    /// Preconditions: `movie_tiers_df` and `user_tiers_df` must have unique `Int32` IDs;
    /// `movie_catalog_embeddings` is a flat row-major `[num_catalog_movies, tower_embed_len]` snapshot.
    #[allow(dead_code)]
    #[derive(Clone)]
    struct OfflineEvalContext {
        pos_train_df: DataFrame,
        full_train_df: DataFrame,
        pos_val_df: DataFrame,
        full_val_df: DataFrame,
        pos_test_df: DataFrame,
        full_test_df: DataFrame,
        has_full_test_split: bool,
        train_history_df: DataFrame,
        movie_tiers_df: DataFrame,
        user_tiers_df: DataFrame,
        movie_tier_map: FxHashMap<i32, i32>,
        user_tier_map: FxHashMap<i32, i32>,
        movie_catalog_embeddings: Arc<Vec<f32>>,
        movie_min_id: usize,
        tower_embed_len: usize,
        num_catalog_movies: usize,
        num_catalog_users: usize,
        summary_dir: PathBuf,
        parquet_dir: PathBuf,
    }

    // -------------------------------------------------------------------------
    // Design-by-Contract (DbC) Runtime Invariant Helpers
    // -------------------------------------------------------------------------

    #[allow(dead_code)]
    fn assert_finite(name: &str, v: f64) {
        assert!(v.is_finite(), "DbC violation: {} must be finite, got {}", name, v);
    }

    #[allow(dead_code)]
    fn assert_in_range(name: &str, v: f64, lo: f64, hi: f64) {
        assert_finite(name, v);
        assert!(
            v >= lo - 1e-9 && v <= hi + 1e-9,
            "DbC violation: {}={} outside [{}, {}]",
            name,
            v,
            lo,
            hi
        );
    }

    #[allow(dead_code)]
    fn assert_lorenz_monotone(curve: &[f64]) {
        assert_eq!(
            curve.len(),
            100,
            "DbC violation: Lorenz curve must have 100 points, got {}",
            curve.len()
        );
        let mut prev = 0.0_f64;
        for (i, &val) in curve.iter().enumerate() {
            assert_in_range(&format!("lorenz[{}]", i), val, 0.0, 1.0);
            assert!(
                val + 1e-9 >= prev,
                "DbC violation: Lorenz curve non-monotone at idx {} ({} < {})",
                i,
                val,
                prev
            );
            prev = val;
        }
        assert!(
            (curve[99] - 1.0).abs() <= 1e-6,
            "DbC violation: Lorenz curve must terminate at 1.0, got {}",
            curve[99]
        );
    }

    fn assert_unique_i32_keys(df: &DataFrame, key_col: &str, label: &str) {
        let s = df
            .column(key_col)
            .unwrap_or_else(|e| panic!("DbC violation ({}): missing key column '{}': {}", label, key_col, e))
            .as_materialized_series()
            .cast(&DataType::Int32)
            .unwrap_or_else(|e| panic!("DbC violation ({}): failed casting '{}' to Int32: {}", label, key_col, e));
        let ca = s.i32().expect("Int32 chunked array");
        let mut seen: FxHashSet<i32> = FxHashSet::default();
        seen.reserve(ca.len());
        for opt in ca.iter() {
            let id = opt.unwrap_or_else(|| {
                panic!("DbC violation ({}): null key in '{}'", label, key_col)
            });
            assert!(
                seen.insert(id),
                "DbC violation ({}): duplicate key {} in '{}'",
                label,
                id,
                key_col
            );
        }
    }

    #[allow(dead_code)]
    fn assert_join_preserves_height(before: usize, after: usize, label: &str) {
        assert_eq!(
            before, after,
            "DbC violation ({}): left_join altered row count ({} -> {})",
            label, before, after
        );
    }

    fn assert_stage3_cutoff_compatible(ranker_top_k: usize, reranker_num_candidates: usize) {
        assert_eq!(
            ranker_top_k, reranker_num_candidates,
            "DbC violation: Stage-2 ranker_metadata.top_k ({}) must equal Stage-3 reranker_metadata.num_candidates ({})",
            ranker_top_k, reranker_num_candidates
        );
    }

    // -------------------------------------------------------------------------
    // Deterministic Hashing, Stage-3 Cap Resolution & Proportional Prefix Subsampling
    // -------------------------------------------------------------------------

    #[inline]
    fn knuth_hash_id(id: i32) -> u64 {
        ((id as u32 as u64).wrapping_mul(2654435761)) % 1_000_000_007
    }

    /// Resolves the Stage-3 evaluation user cap from `quantize_mode` and optional CLI overrides.
    ///
    /// Defaults (`DefaultByMode`): `"smoothquant_w8a8"` -> 250 warm / 150 cold-start,
    /// `"fp32"` -> 1000 / 400, `"awq_w4a16"` -> all (`None`) / 1000.
    /// Edge cases: Unrecognized modes fall back conservatively to 250 / 150; `Unlimited` (`"all"`/`"none"`) returns `None`.
    fn resolve_reranker_user_cap(
        quantize_mode: &str,
        override_cap: RerankerCapOverride,
        is_cold_start: bool,
    ) -> Option<usize> {
        match override_cap {
            RerankerCapOverride::Unlimited => None,
            RerankerCapOverride::MaxUsers(n) => Some(n),
            RerankerCapOverride::DefaultByMode => {
                match quantize_mode.trim().to_ascii_lowercase().as_str() {
                    "smoothquant_w8a8" => {
                        if is_cold_start {
                            Some(150)
                        } else {
                            Some(250)
                        }
                    }
                    "fp32" => {
                        if is_cold_start {
                            Some(400)
                        } else {
                            Some(1000)
                        }
                    }
                    "awq_w4a16" => {
                        if is_cold_start {
                            Some(1000)
                        } else {
                            None
                        }
                    }
                    _ => {
                        // Conservative fail-safe default for unrecognized quantize modes
                        if is_cold_start {
                            Some(150)
                        } else {
                            Some(250)
                        }
                    }
                }
            }
        }
    }

    fn proportional_tier_stratified_prefix_order(
        user_ids: &[i32],
        user_tier_map: &FxHashMap<i32, i32>,
    ) -> Vec<usize> {
        let total = user_ids.len();
        if total == 0 {
            return Vec::new();
        }

        let mut tier_buckets: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (idx, &uid) in user_ids.iter().enumerate() {
            let tier = user_tier_map.get(&uid).copied().unwrap_or(2);
            tier_buckets.entry(tier).or_default().push(idx);
        }

        for indices in tier_buckets.values_mut() {
            indices.sort_by(|&a, &b| {
                let ua = user_ids[a];
                let ub = user_ids[b];
                knuth_hash_id(ua).cmp(&knuth_hash_id(ub)).then_with(|| ua.cmp(&ub))
            });
        }

        let tiers: Vec<i32> = tier_buckets.keys().copied().collect();
        let proportions: Vec<f64> = tiers
            .iter()
            .map(|t| tier_buckets[t].len() as f64 / total as f64)
            .collect();
        let mut cursors: Vec<usize> = vec![0; tiers.len()];
        let mut order: Vec<usize> = Vec::with_capacity(total);

        for step in 1..=total {
            let step_f = step as f64;
            let mut best_slot: Option<usize> = None;
            let mut best_deficit = f64::NEG_INFINITY;

            for (slot, tier) in tiers.iter().enumerate() {
                if cursors[slot] >= tier_buckets[tier].len() {
                    continue;
                }
                let deficit = step_f * proportions[slot] - (cursors[slot] as f64);
                if deficit > best_deficit + 1e-12 {
                    best_deficit = deficit;
                    best_slot = Some(slot);
                }
            }

            let chosen = best_slot.expect("At least one tier bucket must remain non-empty");
            let tier_key = tiers[chosen];
            let chosen_idx = tier_buckets[&tier_key][cursors[chosen]];
            cursors[chosen] += 1;
            order.push(chosen_idx);
        }

        order
    }

    /// Returns a deterministic proportional tier-stratified prefix of indices into `user_ids`.
    ///
    /// Quantity: Largest-remainder deficit-tracking interleaving of Knuth-hash-sorted tier buckets
    /// matching the input cohort's `user_tier` proportions (within `<= 1` user per tier).
    /// Edge cases: Missing tiers default to tier 2; empty input returns empty `Vec`; any smaller cap
    /// is guaranteed to be a strict prefix of any larger cap (`sub(n1) == sub(n2)[..n1]`).
    fn proportional_tier_stratified_prefix_indices(
        user_ids: &[i32],
        user_tier_map: &FxHashMap<i32, i32>,
        cap: Option<usize>,
    ) -> Vec<usize> {
        let mut order = proportional_tier_stratified_prefix_order(user_ids, user_tier_map);
        if let Some(limit) = cap {
            order.truncate(limit.min(order.len()));
        }
        order
    }

    /// Selects the Stage-3 evaluation subset via proportional prefix subsampling, then sorts
    /// selected indices by `user_id` ascending immediately before micro-batching so quantized
    /// serving observes deterministic batch-neighbor groupings and padding.
    fn build_stage3_eval_indices(
        user_ids: &[i32],
        user_tier_map: &FxHashMap<i32, i32>,
        cap: Option<usize>,
    ) -> Vec<usize> {
        let mut selected = proportional_tier_stratified_prefix_indices(user_ids, user_tier_map, cap);
        // Sort by user_id ascending immediately before micro-batching so quantized serving
        // sees deterministic batch-neighbor groupings and padding across runs.
        selected.sort_by_key(|&idx| user_ids[idx]);
        selected
    }

    fn apply_phantom_substitution_for_slate(
        slate_movie_ids: &[i32],
        phantom_to_real: &FxHashMap<i32, i32>,
    ) -> (Vec<i32>, FxHashMap<i32, i32>) {
        let existing: FxHashSet<i32> = slate_movie_ids.iter().copied().collect();
        let mut substituted = Vec::with_capacity(slate_movie_ids.len());
        let mut real_to_phantom_used: FxHashMap<i32, i32> = FxHashMap::default();
        let mut used_reals: FxHashSet<i32> = FxHashSet::default();

        for &mid in slate_movie_ids {
            if let Some(&real_id) = phantom_to_real.get(&mid) {
                assert!(
                    !existing.contains(&real_id),
                    "DbC violation: warm twin movie_id {} collided with phantom_id {} in cold-start Stage-3 slate",
                    real_id,
                    mid
                );
                assert!(
                    used_reals.insert(real_id),
                    "DbC violation: duplicate phantom mapping to real movie_id {} in cold-start Stage-3 slate",
                    real_id
                );
                substituted.push(real_id);
                real_to_phantom_used.insert(real_id, mid);
            } else {
                substituted.push(mid);
            }
        }

        (substituted, real_to_phantom_used)
    }

    // -------------------------------------------------------------------------
    // Serialization, Formatting & Map Helpers
    // -------------------------------------------------------------------------

    fn write_json_pretty<T: Serialize>(path: &Path, payload: &T) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer_pretty(writer, payload)?;
        Ok(())
    }

    #[allow(dead_code)]
    fn write_parquet_df(path: &Path, df: &mut DataFrame) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        ParquetWriter::new(file).finish(df)?;
        Ok(())
    }

    fn build_i32_tier_map(df: &DataFrame, id_col: &str, tier_col: &str) -> FxHashMap<i32, i32> {
        let id_s = df
            .column(id_col)
            .expect("missing id_col")
            .as_materialized_series()
            .cast(&DataType::Int32)
            .expect("cast id_col to Int32");
        let tier_s = df
            .column(tier_col)
            .expect("missing tier_col")
            .as_materialized_series()
            .cast(&DataType::Int32)
            .expect("cast tier_col to Int32");
        let id_ca = id_s.i32().expect("Int32 id_ca");
        let tier_ca = tier_s.i32().expect("Int32 tier_ca");

        let mut map = FxHashMap::default();
        map.reserve(df.height());
        for (id_opt, tier_opt) in id_ca.iter().zip(tier_ca.iter()) {
            if let (Some(id), Some(tier)) = (id_opt, tier_opt) {
                map.insert(id, tier);
            }
        }
        map
    }

    fn format_output_location_banner(summary_dir: &Path, parquet_dir: &Path) -> String {
        let resolved_summary = fs::canonicalize(summary_dir).unwrap_or_else(|_| summary_dir.to_path_buf());
        let resolved_parquet = fs::canonicalize(parquet_dir).unwrap_or_else(|_| parquet_dir.to_path_buf());
        format!(
            "\n================================================================================\n\
             POST-TRAINING ANALYSIS COMPLETE — PERSISTED OUTPUT LOCATIONS\n\
             ================================================================================\n\
             Summary JSONs & Diagnostic PNGs : {}\n\
             Per-Entity Parquet Metrics      : {}\n\
             ================================================================================",
            resolved_summary.display(),
            resolved_parquet.display()
        )
    }

    // -------------------------------------------------------------------------
    // Shared Pure Math & Deterministic PRNG Helpers
    // -------------------------------------------------------------------------

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        #[inline]
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }

        #[inline]
        fn next_usize(&mut self, bound: usize) -> usize {
            if bound <= 1 {
                return 0;
            }
            (self.next_u64() as usize) % bound
        }
    }

    fn sample_mean_and_std(values: &[f64]) -> (f64, f64) {
        let n = values.len();
        if n == 0 {
            return (0.0, 0.0);
        }
        let mean = values.iter().sum::<f64>() / (n as f64);
        if n < 2 {
            return (mean, 0.0);
        }
        let var = values.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / ((n - 1) as f64);
        (mean, var.max(0.0).sqrt())
    }

    fn normalize_3(counts: [f64; 3]) -> [f64; 3] {
        let total = counts[0] + counts[1] + counts[2];
        if total <= 0.0 {
            return [0.0, 0.0, 0.0];
        }
        [counts[0] / total, counts[1] / total, counts[2] / total]
    }

    /// Computes normalized 1D Wasserstein-1 (Earth Mover's) distance in `[0, 1]` between two
    /// 3-bin ordinal probability distributions: `0.5 * sum_{i=0..2} |CDF_p(i) - CDF_q(i)|`.
    fn calc_emd_3(p: &[f64; 3], q: &[f64; 3]) -> f64 {
        let cdf_p0 = p[0];
        let cdf_q0 = q[0];
        let cdf_p1 = p[0] + p[1];
        let cdf_q1 = q[0] + q[1];
        let cdf_p2 = cdf_p1 + p[2];
        let cdf_q2 = cdf_q1 + q[2];
        let emd = 0.5 * ((cdf_p0 - cdf_q0).abs() + (cdf_p1 - cdf_q1).abs() + (cdf_p2 - cdf_q2).abs());
        let clamped = emd.clamp(0.0, 1.0);
        assert_in_range("emd_3", clamped, 0.0, 1.0);
        clamped
    }

    fn calc_idcg(n_pos: usize, top_k: usize) -> f64 {
        let limit = n_pos.min(top_k);
        let mut sum = 0.0_f64;
        for r in 1..=limit {
            sum += 1.0 / ((r as f64) + 1.0).log2();
        }
        sum
    }

    /// Computes discrete unbiased Gini coefficient in `[0, 1]` over non-negative item exposure counts:
    /// `G = clamp((n / (n - 1)) * ((2 * sum_{i=1..n} i * y_i) / (n * sum y_i) - (n + 1) / n), 0, 1)`.
    ///
    /// Edge cases: Returns `0.0` when `n <= 1` or total count is `0`; callers must include 0-count
    /// catalog items to avoid underestimating exposure inequality.
    fn calc_gini_unbiased(counts: &[u64]) -> f64 {
        let n = counts.len();
        if n <= 1 {
            return 0.0;
        }
        let mut sorted: Vec<u64> = counts.to_vec();
        sorted.sort_unstable();
        let total: f64 = sorted.iter().map(|&c| c as f64).sum();
        if total <= 0.0 {
            return 0.0;
        }
        let n_f = n as f64;
        let weighted_sum: f64 = sorted
            .iter()
            .enumerate()
            .map(|(i, &y)| ((i + 1) as f64) * (y as f64))
            .sum();
        let g_pop = (2.0 * weighted_sum) / (n_f * total) - (n_f + 1.0) / n_f;
        let g_unbiased = (g_pop * (n_f / (n_f - 1.0))).clamp(0.0, 1.0);
        assert_in_range("gini_unbiased", g_unbiased, 0.0, 1.0);
        g_unbiased
    }

    /// Computes the exact 100-point linearly interpolated Lorenz curve (`0.01..=1.00`) anchored at `(0, 0)`.
    ///
    /// Preconditions: `sorted_counts` must be sorted ascending over the full catalog (including 0-count items).
    /// Edge cases: Returns empty `Vec` when catalog is empty or total exposure is `0`; otherwise returns
    /// 100 monotone values in `[0, 1]` ending at `1.0` (`curve[79]` = bottom-80% share, `1 - curve[89]` = top-10% share).
    fn calc_lorenz_100(sorted_counts: &[u64]) -> Vec<f64> {
        let n = sorted_counts.len();
        if n == 0 {
            return Vec::new();
        }
        let total: f64 = sorted_counts.iter().map(|&c| c as f64).sum();
        if total <= 0.0 {
            return Vec::new();
        }

        // Anchor at (0.0, 0.0) followed by (i / n, cum_sum[i - 1] / total) for i = 1..=n
        let mut xs = Vec::with_capacity(n + 1);
        let mut ys = Vec::with_capacity(n + 1);
        xs.push(0.0_f64);
        ys.push(0.0_f64);

        let mut running = 0.0_f64;
        let n_f = n as f64;
        for (i, &c) in sorted_counts.iter().enumerate() {
            running += c as f64;
            xs.push(((i + 1) as f64) / n_f);
            ys.push((running / total).clamp(0.0, 1.0));
        }
        *ys.last_mut().unwrap() = 1.0;

        let mut curve = Vec::with_capacity(100);
        let mut seg = 0usize;
        for pct_idx in 1..=100 {
            let target_x = (pct_idx as f64) / 100.0;
            while seg + 1 < xs.len() && xs[seg + 1] < target_x {
                seg += 1;
            }
            let y_interp = if seg + 1 >= xs.len() {
                ys[xs.len() - 1]
            } else {
                let x0 = xs[seg];
                let x1 = xs[seg + 1];
                let y0 = ys[seg];
                let y1 = ys[seg + 1];
                if (x1 - x0).abs() <= 1e-15 {
                    y1
                } else {
                    let frac = ((target_x - x0) / (x1 - x0)).clamp(0.0, 1.0);
                    y0 + frac * (y1 - y0)
                }
            };
            curve.push(y_interp.clamp(0.0, 1.0));
        }
        curve[99] = 1.0;
        assert_lorenz_monotone(&curve);
        curve
    }

    fn l2_normalize_matrix(flat: &[f32], dim: usize) -> Vec<f32> {
        assert!(dim > 0 && flat.len() % dim == 0, "Invalid matrix shape");
        let mut out = vec![0.0f32; flat.len()];
        for (src, dst) in flat.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let norm_sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let norm = norm_sq.sqrt();
            if norm > 1e-12 {
                let inv = (1.0 / norm) as f32;
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = s * inv;
                }
            }
        }
        out
    }

    #[inline]
    fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum()
    }

    // =========================================================================
    // SLICE 2: DATA SHIFTS, STRATIFIED METRICS, COVERAGE/GINI/LORENZ,
    //          POPULARITY BIAS & DIVERSITY
    // =========================================================================

    fn count_tiers_in_df(
        df: &DataFrame,
        id_col: &str,
        tier_map: &FxHashMap<i32, i32>,
    ) -> Result<[u64; 3], Box<dyn Error>> {
        let s = df.column(id_col)?.as_materialized_series().cast(&DataType::Int32)?;
        let ca = s.i32()?;
        let mut counts = [0u64; 3];
        for opt_id in ca.iter() {
            if let Some(id) = opt_id {
                if let Some(&t) = tier_map.get(&id) {
                    if (0..=2).contains(&t) {
                        counts[t as usize] += 1;
                    }
                }
            }
        }
        Ok(counts)
    }

    /// Evaluates Train/Val/Test and Catalog-vs-Train tier distribution shifts (`P(X)`, `P(Y=1|X)`,
    /// `P(Y=1)`, `P(X|Y=1)`), 1D EMDs, and the 4-shift taxonomy (threshold `0.015`).
    ///
    /// Edge cases: Gracefully handles partial test splits (`!has_full_test_split`, labeling full-split
    /// drift conclusions as Train-Val). Writes `data_shifts.json` (flat scalars + `has_full_test_split` +
    /// `automated_conclusions`) and returns `(metrics_without_conclusions, conclusions)` for rollups.
    fn compute_data_shifts(
        ctx: &OfflineEvalContext,
    ) -> Result<(serde_json::Map<String, Value>, Vec<String>), Box<dyn Error>> {
        let mut metrics = serde_json::Map::new();
        metrics.insert("has_full_test_split".to_string(), json!(ctx.has_full_test_split));

        let mut catalog_counts = [0u64; 3];
        for &t in ctx.movie_tier_map.values() {
            if (0..=2).contains(&t) {
                catalog_counts[t as usize] += 1;
            }
        }
        let catalog_dist = normalize_3([
            catalog_counts[0] as f64,
            catalog_counts[1] as f64,
            catalog_counts[2] as f64,
        ]);
        for t in 0..3 {
            metrics.insert(
                format!("movie_tier_{}_catalog_counts", t),
                json!(catalog_counts[t]),
            );
        }
        metrics.insert(
            "movie_tier_catalog_distribution".to_string(),
            json!(catalog_dist.to_vec()),
        );

        let splits: [(&str, &DataFrame, &DataFrame); 3] = [
            ("train", &ctx.full_train_df, &ctx.pos_train_df),
            ("val", &ctx.full_val_df, &ctx.pos_val_df),
            ("test", &ctx.full_test_df, &ctx.pos_test_df),
        ];

        let mut p_x_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut p_y_x_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut p_y_map: HashMap<&str, f64> = HashMap::new();
        let mut m_dist_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut u_dist_map: HashMap<&str, [f64; 3]> = HashMap::new();
        m_dist_map.insert("catalog", catalog_dist);

        for (name, full_df, pos_df) in splits {
            let full_m_counts = count_tiers_in_df(full_df, "movie_id", &ctx.movie_tier_map)?;
            let p_x = normalize_3([
                full_m_counts[0] as f64,
                full_m_counts[1] as f64,
                full_m_counts[2] as f64,
            ]);
            metrics.insert(format!("P_X_{}", name), json!(p_x.to_vec()));
            p_x_map.insert(name, p_x);

            let pos_m_counts = count_tiers_in_df(pos_df, "movie_id", &ctx.movie_tier_map)?;
            let mut hit_rates = [0.0_f64; 3];
            for t in 0..3 {
                hit_rates[t] = if full_m_counts[t] > 0 {
                    (pos_m_counts[t] as f64) / (full_m_counts[t] as f64)
                } else {
                    0.0
                };
            }
            metrics.insert(format!("P_Y_given_X_raw_{}", name), json!(hit_rates.to_vec()));
            let p_y_given_x = normalize_3(hit_rates);
            metrics.insert(format!("P_Y|X_{}", name), json!(p_y_given_x.to_vec()));
            p_y_x_map.insert(name, p_y_given_x);

            let p_y = (pos_df.height() as f64) / (full_df.height().max(1) as f64);
            assert_in_range(&format!("P_Y_{}", name), p_y, 0.0, 1.0);
            metrics.insert(format!("P_Y_{}", name), json!(p_y));
            p_y_map.insert(name, p_y);

            let pos_m_dist = normalize_3([
                pos_m_counts[0] as f64,
                pos_m_counts[1] as f64,
                pos_m_counts[2] as f64,
            ]);
            for t in 0..3 {
                metrics.insert(
                    format!("movie_tier_{}_{}_counts", t, name),
                    json!(pos_m_counts[t]),
                );
            }
            metrics.insert(format!("P_X|Y1_{}", name), json!(pos_m_dist.to_vec()));
            metrics.insert(
                format!("movie_tier_{}_distribution", name),
                json!(pos_m_dist.to_vec()),
            );
            m_dist_map.insert(name, pos_m_dist);

            let pos_u_counts = count_tiers_in_df(pos_df, "user_id", &ctx.user_tier_map)?;
            let pos_u_dist = normalize_3([
                pos_u_counts[0] as f64,
                pos_u_counts[1] as f64,
                pos_u_counts[2] as f64,
            ]);
            for t in 0..3 {
                metrics.insert(
                    format!("user_tier_{}_{}_counts", t, name),
                    json!(pos_u_counts[t]),
                );
            }
            metrics.insert(
                format!("user_tier_{}_distribution", name),
                json!(pos_u_dist.to_vec()),
            );
            u_dist_map.insert(name, pos_u_dist);
        }

        for (a, b) in [("train", "val"), ("val", "test"), ("train", "test")] {
            let emd_px = calc_emd_3(&p_x_map[a], &p_x_map[b]);
            let emd_pyx = calc_emd_3(&p_y_x_map[a], &p_y_x_map[b]);
            metrics.insert(format!("P_X_emd_{}_to_{}", a, b), json!(emd_px));
            metrics.insert(format!("P_Y|X_emd_{}_to_{}", a, b), json!(emd_pyx));

            let emd_u = calc_emd_3(&u_dist_map[a], &u_dist_map[b]);
            metrics.insert(format!("user_tier_emd_{}_to_{}", a, b), json!(emd_u));
        }

        for (a, b) in [
            ("train", "val"),
            ("val", "test"),
            ("train", "test"),
            ("catalog", "train"),
        ] {
            let emd_m = calc_emd_3(&m_dist_map[a], &m_dist_map[b]);
            metrics.insert(format!("movie_tier_emd_{}_to_{}", a, b), json!(emd_m));
        }

        let get_f = |k: &str| metrics.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let m_tv = get_f("movie_tier_emd_train_to_val");
        let m_tt = get_f("movie_tier_emd_train_to_test");
        let u_tv = get_f("user_tier_emd_train_to_val");
        let u_tt = get_f("user_tier_emd_train_to_test");
        let cat_tr = get_f("movie_tier_emd_catalog_to_train");

        let px_tv = get_f("P_X_emd_train_to_val");
        let px_tt = get_f("P_X_emd_train_to_test");
        let pyx_tv = get_f("P_Y|X_emd_train_to_val");
        let pyx_tt = get_f("P_Y|X_emd_train_to_test");
        let py_tv = (p_y_map["train"] - p_y_map["val"]).abs();
        let py_tt = (p_y_map["train"] - p_y_map["test"]).abs();

        let mut conclusions = Vec::new();
        if !ctx.has_full_test_split {
            conclusions.push(
                "NOTE (PARTIAL TEST SPLIT): test_3/test_disliked files were absent; full_test_df reflects test_liked only so P(Y=1) on test equals 1.0."
                    .to_string(),
            );
        }

        let max_m_drift = m_tv.max(m_tt);
        if max_m_drift < 0.015 {
            conclusions.push(format!(
                "MOVIE TIER STABILITY EXCELLENT: Minimal drift across dataset splits (Train-Test EMD: {:.4}). Popularity profile is well-balanced across splits.",
                m_tt
            ));
        } else if max_m_drift < 0.04 {
            conclusions.push(format!(
                "MODERATE MOVIE TIER DRIFT: Slight popularity shift across splits (Train-Test EMD: {:.4}), typical for temporal evaluation splits.",
                m_tt
            ));
        } else {
            conclusions.push(format!(
                "HIGH MOVIE TIER DRIFT WARNING: Significant item popularity shift between Train and Test splits (Train-Test EMD: {:.4}). Evaluation may be biased.",
                m_tt
            ));
        }

        let max_u_drift = u_tv.max(u_tt);
        if max_u_drift < 0.015 {
            conclusions.push(format!(
                "USER TIER STABILITY EXCELLENT: Activity profile distribution remains consistent across splits (Train-Test EMD: {:.4}).",
                u_tt
            ));
        } else if max_u_drift < 0.04 {
            conclusions.push(format!(
                "MODERATE USER TIER DRIFT: Mild activity profile shift between Train and Test (Train-Test EMD: {:.4}).",
                u_tt
            ));
        } else {
            conclusions.push(format!(
                "HIGH USER TIER DRIFT WARNING: Power vs. light user ratio changes significantly in evaluation splits (Train-Test EMD: {:.4}).",
                u_tt
            ));
        }

        if cat_tr > 0.025 {
            conclusions.push(format!(
                "EXPECTED INTERACTION POPULARITY BIAS: Catalog vs. Train EMD is {:.4}. Training interactions heavily concentrate on popular head (Tier 0) items relative to catalog availability.",
                cat_tr
            ));
        } else {
            conclusions.push(format!(
                "UNUSUAL UNIFORM CATALOG COVERAGE: Catalog vs. Train EMD is low ({:.4}), indicating interactions are surprisingly evenly spread across all item tiers.",
                cat_tr
            ));
        }

        // When test_3/test_disliked are absent, use train->val for full-split shifts
        let (eff_px_tt, eff_pyx_tt, eff_py_tt, full_split_pair_label) = if ctx.has_full_test_split {
            (px_tt, pyx_tt, py_tt, "Train-Test")
        } else {
            (px_tv, pyx_tv, py_tv, "Train-Val")
        };

        let shift_specs = [
            ("P(X) [Marginal Item Exposure]", px_tv, eff_px_tt, "EMD", full_split_pair_label),
            (
                "P(Y=1|X) [Conditional Hit-Rate Profile]",
                pyx_tv,
                eff_pyx_tt,
                "EMD",
                full_split_pair_label,
            ),
            (
                "P(Y=1) [Global Positive Rating Rate]",
                py_tv,
                eff_py_tt,
                "AbsDiff",
                full_split_pair_label,
            ),
            (
                "P(X|Y=1) [Positive Item Tier Distribution]",
                m_tv,
                m_tt,
                "EMD",
                "Train-Test",
            ),
        ];
        for (label, tv, tt, unit, pair_lbl) in shift_specs {
            let max_d = tv.max(tt);
            if max_d < 0.015 {
                conclusions.push(format!(
                    "{} STABILITY EXCELLENT: Distribution remains consistent across splits ({} {}: {:.4}).",
                    label, pair_lbl, unit, tt
                ));
            } else if max_d < 0.04 {
                conclusions.push(format!(
                    "{} MODERATE DRIFT: Mild temporal shift across splits ({} {}: {:.4}).",
                    label, pair_lbl, unit, tt
                ));
            } else {
                conclusions.push(format!(
                    "{} HIGH DRIFT WARNING: Significant shift across splits ({} {}: {:.4}).",
                    label, pair_lbl, unit, tt
                ));
            }
        }

        let px_changed = px_tv.max(eff_px_tt) >= 0.015;
        let pyx_changed = pyx_tv.max(eff_pyx_tt) >= 0.015;
        let py_changed = py_tv.max(eff_py_tt) >= 0.015;
        let pxy_changed = m_tv.max(m_tt) >= 0.015;

        let mut covariate_shift = false;
        let mut label_shift = false;
        if px_changed && !pyx_changed {
            conclusions.push("Covariate shift between Train and Test splits.".to_string());
            covariate_shift = true;
        }
        if py_changed && !pxy_changed {
            conclusions.push("Label shift between Train and Test splits.".to_string());
            label_shift = true;
        }
        if !label_shift && !px_changed && pyx_changed {
            conclusions.push("Concept shift between Train and Test splits.".to_string());
        }
        if !covariate_shift && !py_changed && pxy_changed {
            conclusions.push("Manifestation shift between Train and Test splits.".to_string());
        }

        let mut file_payload = metrics.clone();
        file_payload.insert("automated_conclusions".to_string(), json!(conclusions));
        write_json_pretty(&ctx.summary_dir.join("data_shifts.json"), &file_payload)?;

        Ok((metrics, conclusions))
    }

    // -------------------------------------------------------------------------
    // Suite 2.2: Stratified Accuracy & Ranking (@K)
    // -------------------------------------------------------------------------

    struct StratifiedSlateResult {
        metrics: serde_json::Map<String, Value>,
        conclusions: Vec<String>,
        per_user_ndcg: FxHashMap<i32, f64>,
        per_user_mrr: FxHashMap<i32, f64>,
    }

    fn build_user_gt_sets(
        pos_test_df: &DataFrame,
        movie_tier_map: &FxHashMap<i32, i32>,
    ) -> Result<(FxHashMap<i32, FxHashSet<i32>>, [FxHashMap<i32, FxHashSet<i32>>; 3]), Box<dyn Error>> {
        let u_s = pos_test_df.column("user_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let m_s = pos_test_df.column("movie_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let u_ca = u_s.i32()?;
        let m_ca = m_s.i32()?;

        let mut gt_all: FxHashMap<i32, FxHashSet<i32>> = FxHashMap::default();
        let mut gt_tier: [FxHashMap<i32, FxHashSet<i32>>; 3] = [
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
        ];

        for (u_opt, m_opt) in u_ca.iter().zip(m_ca.iter()) {
            if let (Some(uid), Some(mid)) = (u_opt, m_opt) {
                gt_all.entry(uid).or_default().insert(mid);
                if let Some(&t) = movie_tier_map.get(&mid) {
                    if (0..=2).contains(&t) {
                        gt_tier[t as usize].entry(uid).or_default().insert(mid);
                    }
                }
            }
        }
        Ok((gt_all, gt_tier))
    }

    /// Evaluates Recall@K, Precision@K, NDCG@K, and MRR@K globally, per `user_tier` (0..=2), and per
    /// `movie_tier` (0..=2) against analytical hypergeometric random baselines.
    ///
    /// Edge cases & guards: Deduplicates repeated movie IDs within a slate (earliest rank wins); masks
    /// movie-tier metrics to `Null` in Parquet and excludes them from tier means whenever a user has `0`
    /// held-out positives in that tier. Before emitting comparative user-tier or movie-tier conclusions,
    /// checks both tier sample coverage (`n_samples_*_tier_{0,2} > 0`) and `max(tier_0, tier_2) > 1e-6`,
    /// emitting `NO SIGNAL / MISSING TIER COVERAGE` or `NO SIGNAL / ZERO HITS` instead of misleading tier
    /// praise on sparse or all-zero slices. Writes `stratified_metrics_top_<K>_<tag>.parquet` when
    /// `parquet_path` is `Some`.
    fn evaluate_stratified_metrics_for_slate(
        slate: &SlateData,
        pos_test_df: &DataFrame,
        movie_tier_map: &FxHashMap<i32, i32>,
        user_tier_map: &FxHashMap<i32, i32>,
        catalog_size: usize,
        parquet_path: Option<&Path>,
    ) -> Result<StratifiedSlateResult, Box<dyn Error>> {
        let top_k = slate.k;
        assert!(top_k > 0 && catalog_size > 0, "top_k and catalog_size must be > 0");
        let (gt_all, gt_tier) = build_user_gt_sets(pos_test_df, movie_tier_map)?;

        let idcg_k = calc_idcg(top_k, top_k);
        let expected_random_recall = ((top_k as f64) / (catalog_size as f64)).min(1.0);
        let expected_random_dcg_part1 = idcg_k / (catalog_size as f64);

        let n_in = slate.user_ids.len();
        let mut out_user_id: Vec<i32> = Vec::with_capacity(n_in);
        let mut out_user_tier: Vec<i32> = Vec::with_capacity(n_in);
        let mut out_recall_g: Vec<f64> = Vec::with_capacity(n_in);
        let mut out_prec_g: Vec<f64> = Vec::with_capacity(n_in);
        let mut out_ndcg_g: Vec<f64> = Vec::with_capacity(n_in);
        let mut out_rr_g: Vec<f64> = Vec::with_capacity(n_in);

        let mut out_recall_t: [Vec<Option<f64>>; 3] = [
            Vec::with_capacity(n_in),
            Vec::with_capacity(n_in),
            Vec::with_capacity(n_in),
        ];
        let mut out_prec_t: [Vec<Option<f64>>; 3] = [
            Vec::with_capacity(n_in),
            Vec::with_capacity(n_in),
            Vec::with_capacity(n_in),
        ];
        let mut out_ndcg_t: [Vec<Option<f64>>; 3] = [
            Vec::with_capacity(n_in),
            Vec::with_capacity(n_in),
            Vec::with_capacity(n_in),
        ];
        let mut out_rr_t: [Vec<Option<f64>>; 3] = [
            Vec::with_capacity(n_in),
            Vec::with_capacity(n_in),
            Vec::with_capacity(n_in),
        ];

        let mut rand_recalls: Vec<f64> = Vec::with_capacity(n_in);
        let mut rand_precs: Vec<f64> = Vec::with_capacity(n_in);
        let mut rand_ndcgs: Vec<f64> = Vec::with_capacity(n_in);
        let mut per_user_ndcg: FxHashMap<i32, f64> = FxHashMap::default();
        let mut per_user_mrr: FxHashMap<i32, f64> = FxHashMap::default();
        let mut seen_in_slate: FxHashSet<i32> = FxHashSet::default();

        for (u_idx, &uid) in slate.user_ids.iter().enumerate() {
            let Some(pos_set) = gt_all.get(&uid) else {
                continue;
            };
            let total_pos = pos_set.len();
            if total_pos == 0 {
                continue;
            }

            let utier = user_tier_map.get(&uid).copied().unwrap_or(2);
            let base = u_idx * top_k;
            let rec_slice = &slate.movie_ids[base..base + top_k];

            seen_in_slate.clear();
            let mut hits_g = 0usize;
            let mut dcg_g = 0.0_f64;
            let mut rr_g = 0.0_f64;
            let mut hits_t = [0usize; 3];
            let mut dcg_t = [0.0_f64; 3];
            let mut rr_t = [0.0_f64; 3];

            for (pos_idx, &mid) in rec_slice.iter().enumerate() {
                if !seen_in_slate.insert(mid) {
                    continue;
                }
                if pos_set.contains(&mid) {
                    let rank = (pos_idx + 1) as f64;
                    let inv_log = 1.0 / (rank + 1.0).log2();
                    let inv_rank = 1.0 / rank;
                    hits_g += 1;
                    dcg_g += inv_log;
                    if inv_rank > rr_g {
                        rr_g = inv_rank;
                    }
                    if let Some(&mt) = movie_tier_map.get(&mid) {
                        if (0..=2).contains(&mt) {
                            let ti = mt as usize;
                            hits_t[ti] += 1;
                            dcg_t[ti] += inv_log;
                            if inv_rank > rr_t[ti] {
                                rr_t[ti] = inv_rank;
                            }
                        }
                    }
                }
            }

            let idcg_g = calc_idcg(total_pos, top_k);
            let recall_g = (hits_g as f64) / (total_pos as f64);
            let prec_g = (hits_g as f64) / (top_k as f64);
            let ndcg_g = if idcg_g > 0.0 { dcg_g / idcg_g } else { 0.0 };

            assert_in_range("recall_global", recall_g, 0.0, 1.0);
            assert_in_range("precision_global", prec_g, 0.0, 1.0);
            assert_in_range("ndcg_global", ndcg_g, 0.0, 1.0);
            assert_in_range("rr_global", rr_g, 0.0, 1.0);

            out_user_id.push(uid);
            out_user_tier.push(utier);
            out_recall_g.push(recall_g);
            out_prec_g.push(prec_g);
            out_ndcg_g.push(ndcg_g);
            out_rr_g.push(rr_g);
            per_user_ndcg.insert(uid, ndcg_g);
            per_user_mrr.insert(uid, rr_g);

            rand_recalls.push(expected_random_recall);
            rand_precs.push(((total_pos as f64) / (catalog_size as f64)).min(1.0));
            let r_ndcg = if idcg_g > 0.0 {
                ((total_pos as f64) * expected_random_dcg_part1 / idcg_g).min(1.0)
            } else {
                0.0
            };
            rand_ndcgs.push(r_ndcg);

            for t in 0..3 {
                let n_pos_t = gt_tier[t].get(&uid).map_or(0, |s| s.len());
                if n_pos_t == 0 {
                    out_recall_t[t].push(None);
                    out_prec_t[t].push(None);
                    out_ndcg_t[t].push(None);
                    out_rr_t[t].push(None);
                } else {
                    let idcg_t = calc_idcg(n_pos_t, top_k);
                    let r_t = (hits_t[t] as f64) / (n_pos_t as f64);
                    let p_t = (hits_t[t] as f64) / (top_k as f64);
                    let n_t = if idcg_t > 0.0 { dcg_t[t] / idcg_t } else { 0.0 };
                    assert_in_range("recall_tier", r_t, 0.0, 1.0);
                    assert_in_range("precision_tier", p_t, 0.0, 1.0);
                    assert_in_range("ndcg_tier", n_t, 0.0, 1.0);
                    assert_in_range("rr_tier", rr_t[t], 0.0, 1.0);
                    out_recall_t[t].push(Some(r_t));
                    out_prec_t[t].push(Some(p_t));
                    out_ndcg_t[t].push(Some(n_t));
                    out_rr_t[t].push(Some(rr_t[t]));
                }
            }
        }

        let n_eval = out_user_id.len();
        if let Some(pq_path) = parquet_path {
            let mut pq_df = DataFrame::new(
                n_eval,
                vec![
                    Column::new("user_id".into(), &out_user_id),
                    Column::new("user_tier".into(), &out_user_tier),
                    Column::new("recall_global".into(), &out_recall_g),
                    Column::new("precision_global".into(), &out_prec_g),
                    Column::new("ndcg_global".into(), &out_ndcg_g),
                    Column::new("rr_global".into(), &out_rr_g),
                    Column::new("recall_tier_0".into(), &out_recall_t[0]),
                    Column::new("recall_tier_1".into(), &out_recall_t[1]),
                    Column::new("recall_tier_2".into(), &out_recall_t[2]),
                    Column::new("precision_tier_0".into(), &out_prec_t[0]),
                    Column::new("precision_tier_1".into(), &out_prec_t[1]),
                    Column::new("precision_tier_2".into(), &out_prec_t[2]),
                    Column::new("ndcg_tier_0".into(), &out_ndcg_t[0]),
                    Column::new("ndcg_tier_1".into(), &out_ndcg_t[1]),
                    Column::new("ndcg_tier_2".into(), &out_ndcg_t[2]),
                    Column::new("rr_tier_0".into(), &out_rr_t[0]),
                    Column::new("rr_tier_1".into(), &out_rr_t[1]),
                    Column::new("rr_tier_2".into(), &out_rr_t[2]),
                ],
            )?;
            write_parquet_df(pq_path, &mut pq_df)?;
        }

        let mut m = serde_json::Map::new();
        let (rec_mean, rec_std) = sample_mean_and_std(&out_recall_g);
        let (prec_mean, prec_std) = sample_mean_and_std(&out_prec_g);
        let (ndcg_mean, ndcg_std) = sample_mean_and_std(&out_ndcg_g);
        let (mrr_mean, mrr_std) = sample_mean_and_std(&out_rr_g);
        let (rand_rec_mean, _) = sample_mean_and_std(&rand_recalls);
        let (rand_prec_mean, _) = sample_mean_and_std(&rand_precs);
        let (rand_ndcg_mean, rand_ndcg_std) = sample_mean_and_std(&rand_ndcgs);

        m.insert("n_samples_global".to_string(), json!(n_eval));
        m.insert(format!("recall_at_{}_mean", top_k), json!(rec_mean));
        m.insert(format!("recall_at_{}_std", top_k), json!(rec_std));
        m.insert(format!("precision_at_{}_mean", top_k), json!(prec_mean));
        m.insert(format!("precision_at_{}_std", top_k), json!(prec_std));
        m.insert(format!("ndcg_at_{}_mean", top_k), json!(ndcg_mean));
        m.insert(format!("ndcg_at_{}_std", top_k), json!(ndcg_std));
        m.insert(format!("mrr_at_{}_mean", top_k), json!(mrr_mean));
        m.insert(format!("mrr_at_{}_std", top_k), json!(mrr_std));
        m.insert(format!("recall_at_{}_mean_random", top_k), json!(rand_rec_mean));
        m.insert(format!("precision_at_{}_mean_random", top_k), json!(rand_prec_mean));
        m.insert(format!("ndcg_at_{}_mean_random", top_k), json!(rand_ndcg_mean));
        m.insert(format!("ndcg_at_{}_std_random", top_k), json!(rand_ndcg_std));

        for t in 0..3 {
            let ti = t as i32;
            let mut r_v = Vec::new();
            let mut p_v = Vec::new();
            let mut n_v = Vec::new();
            let mut mr_v = Vec::new();
            for i in 0..n_eval {
                if out_user_tier[i] == ti {
                    r_v.push(out_recall_g[i]);
                    p_v.push(out_prec_g[i]);
                    n_v.push(out_ndcg_g[i]);
                    mr_v.push(out_rr_g[i]);
                }
            }
            let (rm, rs) = sample_mean_and_std(&r_v);
            let (pm, ps) = sample_mean_and_std(&p_v);
            let (nm, ns) = sample_mean_and_std(&n_v);
            let (mrm, mrs) = sample_mean_and_std(&mr_v);
            m.insert(format!("n_samples_user_tier_{}", t), json!(r_v.len()));
            m.insert(format!("recall_at_{}_mean_user_tier_{}", top_k, t), json!(rm));
            m.insert(format!("recall_at_{}_std_user_tier_{}", top_k, t), json!(rs));
            m.insert(format!("precision_at_{}_mean_user_tier_{}", top_k, t), json!(pm));
            m.insert(format!("precision_at_{}_std_user_tier_{}", top_k, t), json!(ps));
            m.insert(format!("ndcg_at_{}_mean_user_tier_{}", top_k, t), json!(nm));
            m.insert(format!("ndcg_at_{}_std_user_tier_{}", top_k, t), json!(ns));
            m.insert(format!("mrr_at_{}_mean_user_tier_{}", top_k, t), json!(mrm));
            m.insert(format!("mrr_at_{}_std_user_tier_{}", top_k, t), json!(mrs));
        }

        for t in 0..3 {
            let r_v: Vec<f64> = out_recall_t[t].iter().flatten().copied().collect();
            let p_v: Vec<f64> = out_prec_t[t].iter().flatten().copied().collect();
            let n_v: Vec<f64> = out_ndcg_t[t].iter().flatten().copied().collect();
            let mr_v: Vec<f64> = out_rr_t[t].iter().flatten().copied().collect();
            m.insert(format!("n_samples_movie_tier_{}", t), json!(r_v.len()));
            m.insert(
                format!("recall_at_{}_mean_movie_tier_{}", top_k, t),
                json!(sample_mean_and_std(&r_v).0),
            );
            m.insert(
                format!("precision_at_{}_mean_movie_tier_{}", top_k, t),
                json!(sample_mean_and_std(&p_v).0),
            );
            m.insert(
                format!("ndcg_at_{}_mean_movie_tier_{}", top_k, t),
                json!(sample_mean_and_std(&n_v).0),
            );
            m.insert(
                format!("mrr_at_{}_mean_movie_tier_{}", top_k, t),
                json!(sample_mean_and_std(&mr_v).0),
            );
        }

        let get_f = |k: &str| m.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let get_u = |k: &str| m.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
        let n_user_t0 = get_u("n_samples_user_tier_0");
        let n_user_t2 = get_u("n_samples_user_tier_2");
        let n_movie_t0 = get_u("n_samples_movie_tier_0");
        let n_movie_t2 = get_u("n_samples_movie_tier_2");
        let mut conclusions = Vec::new();

        if rec_mean > rand_rec_mean * 3.0 {
            conclusions.push(format!(
                "STRONG RECALL LIFT [{}]: Global Recall@{} ({:.1}%) heavily outperforms the random expected baseline ({:.1}%). The model extracts meaningful semantic signal.",
                slate.tag, top_k, rec_mean * 100.0, rand_rec_mean * 100.0
            ));
        } else if rec_mean > rand_rec_mean {
            conclusions.push(format!(
                "MODERATE RECALL LIFT [{}]: Global Recall@{} ({:.1}%) beats the random baseline ({:.1}%), leaving room for improvement.",
                slate.tag, top_k, rec_mean * 100.0, rand_rec_mean * 100.0
            ));
        } else {
            conclusions.push(format!(
                "RECALL FAILURE [{}]: Global Recall@{} ({:.1}%) fails to outperform random ({:.1}%).",
                slate.tag, top_k, rec_mean * 100.0, rand_rec_mean * 100.0
            ));
        }

        if prec_mean > rand_prec_mean * 3.0 {
            conclusions.push(format!(
                "STRONG PRECISION LIFT [{}]: Global Precision@{} ({:.2}%) heavily outperforms random ({:.2}%), indicating dense relevance in retrieved slates.",
                slate.tag, top_k, prec_mean * 100.0, rand_prec_mean * 100.0
            ));
        } else if prec_mean > rand_prec_mean {
            conclusions.push(format!(
                "MODERATE PRECISION LIFT [{}]: Global Precision@{} ({:.2}%) beats random ({:.2}%).",
                slate.tag, top_k, prec_mean * 100.0, rand_prec_mean * 100.0
            ));
        } else {
            conclusions.push(format!(
                "PRECISION FAILURE [{}]: Global Precision@{} ({:.2}%) does not beat random ({:.2}%).",
                slate.tag, top_k, prec_mean * 100.0, rand_prec_mean * 100.0
            ));
        }

        // MRR top-rank surfacing conclusions (> 0.50 strong / top-2 avg, > 0.20 moderate / top-5 avg, <= 0.20 weak)
        if mrr_mean > 0.50 {
            conclusions.push(format!(
                "STRONG TOP-RANK SURFACING (MRR) [{}]: Global MRR@{} is {:.4} (> 0.50, placing the first relevant item inside the top 2 on average).",
                slate.tag, top_k, mrr_mean
            ));
        } else if mrr_mean > 0.20 {
            conclusions.push(format!(
                "MODERATE TOP-RANK SURFACING (MRR) [{}]: Global MRR@{} is {:.4} (> 0.20, placing the first relevant item inside the top 5 on average).",
                slate.tag, top_k, mrr_mean
            ));
        } else {
            conclusions.push(format!(
                "WEAK TOP-RANK SURFACING (MRR) [{}]: Global MRR@{} is {:.4} (<= 0.20, first relevant item typically buried below rank 5).",
                slate.tag, top_k, mrr_mean
            ));
        }

        let recall_power = get_f(&format!("recall_at_{}_mean_user_tier_0", top_k));
        let recall_light = get_f(&format!("recall_at_{}_mean_user_tier_2", top_k));
        if n_user_t0 == 0 || n_user_t2 == 0 {
            conclusions.push(format!(
                "NO SIGNAL / MISSING TIER COVERAGE (USER-TIER RECALL) [{}]: Insufficient tier coverage (n_user_tier_0={}, n_user_tier_2={}); comparative user-tier Recall@{} cannot be assessed.",
                slate.tag, n_user_t0, n_user_t2, top_k
            ));
        } else if recall_power.max(recall_light) <= 1e-6 {
            conclusions.push(format!(
                "NO SIGNAL / ZERO HITS (USER-TIER RECALL) [{}]: Power (Tier 0: {:.2}%) and Light (Tier 2: {:.2}%) user-tier Recall@{} are both ~0; comparative tier generalization cannot be assessed.",
                slate.tag, recall_power * 100.0, recall_light * 100.0, top_k
            ));
        } else if recall_power > recall_light * 1.5 {
            conclusions.push(format!(
                "EXCELLENT HISTORY UTILIZATION [{}]: Power users (Tier 0 Recall: {:.1}%) massively outperform light users (Tier 2 Recall: {:.1}%).",
                slate.tag, recall_power * 100.0, recall_light * 100.0
            ));
        } else if recall_power > recall_light {
            conclusions.push(format!(
                "MODERATE HISTORY UTILIZATION [{}]: Power users (Tier 0: {:.1}%) exceed light users (Tier 2: {:.1}%).",
                slate.tag, recall_power * 100.0, recall_light * 100.0
            ));
        } else {
            conclusions.push(format!(
                "STRONG LIGHT-USER GENERALIZATION [{}]: Light users (Tier 2 Recall: {:.1}%) match or exceed power users (Tier 0 Recall: {:.1}%).",
                slate.tag, recall_light * 100.0, recall_power * 100.0
            ));
        }

        let ndcg_power = get_f(&format!("ndcg_at_{}_mean_user_tier_0", top_k));
        let ndcg_light = get_f(&format!("ndcg_at_{}_mean_user_tier_2", top_k));
        if n_user_t0 == 0 || n_user_t2 == 0 {
            conclusions.push(format!(
                "NO SIGNAL / MISSING TIER COVERAGE (USER-TIER NDCG) [{}]: Insufficient tier coverage (n_user_tier_0={}, n_user_tier_2={}); comparative user-tier NDCG@{} cannot be assessed.",
                slate.tag, n_user_t0, n_user_t2, top_k
            ));
        } else if ndcg_power.max(ndcg_light) <= 1e-6 {
            conclusions.push(format!(
                "NO SIGNAL / ZERO HITS (USER-TIER NDCG) [{}]: Power (Tier 0: {:.2}%) and Light (Tier 2: {:.2}%) user-tier NDCG@{} are both ~0; comparative tier ranking quality cannot be assessed.",
                slate.tag, ndcg_power * 100.0, ndcg_light * 100.0, top_k
            ));
        } else if ndcg_power > ndcg_light {
            conclusions.push(format!(
                "POWER USER RANKING ADVANTAGE [{}]: NDCG is higher for power users (Tier 0: {:.2}% vs Tier 2: {:.2}%).",
                slate.tag, ndcg_power * 100.0, ndcg_light * 100.0
            ));
        } else {
            conclusions.push(format!(
                "STRONG NICHE USER RANKING [{}]: Light users achieve strong top-{} ranking quality (Tier 2 NDCG: {:.2}% vs Tier 0: {:.2}%).",
                slate.tag, top_k, ndcg_light * 100.0, ndcg_power * 100.0
            ));
        }

        let ndcg_head = get_f(&format!("ndcg_at_{}_mean_movie_tier_0", top_k));
        let ndcg_tail = get_f(&format!("ndcg_at_{}_mean_movie_tier_2", top_k));
        if n_movie_t0 == 0 || n_movie_t2 == 0 {
            conclusions.push(format!(
                "NO SIGNAL / MISSING TIER COVERAGE (MOVIE-TIER NDCG) [{}]: Insufficient tier coverage (n_movie_tier_0={}, n_movie_tier_2={}); comparative item-tier NDCG@{} cannot be assessed.",
                slate.tag, n_movie_t0, n_movie_t2, top_k
            ));
        } else if ndcg_head.max(ndcg_tail) <= 1e-6 {
            conclusions.push(format!(
                "NO SIGNAL / ZERO HITS (MOVIE-TIER NDCG) [{}]: Head (Tier 0: {:.2}%) and Tail (Tier 2: {:.2}%) movie-tier NDCG@{} are both ~0; comparative item-tier balance cannot be assessed.",
                slate.tag, ndcg_head * 100.0, ndcg_tail * 100.0, top_k
            ));
        } else if ndcg_head > ndcg_tail * 1.5 {
            conclusions.push(format!(
                "POPULARITY BIAS DETECTED [{}]: Ranking heavily favors head movies (Tier 0 NDCG: {:.2}%) over long-tail items (Tier 2 NDCG: {:.2}%).",
                slate.tag, ndcg_head * 100.0, ndcg_tail * 100.0
            ));
        } else if ndcg_head > ndcg_tail * 1.15 {
            conclusions.push(format!(
                "MODERATE HEAD FAVORITISM [{}]: Head movies rank higher (Tier 0 NDCG: {:.2}%) than tail items (Tier 2 NDCG: {:.2}%).",
                slate.tag, ndcg_head * 100.0, ndcg_tail * 100.0
            ));
        } else if ndcg_tail > ndcg_head * 1.05 {
            conclusions.push(format!(
                "STRONG LONG-TAIL PERFORMANCE [{}]: Model ranks tail items (Tier 2 NDCG: {:.2}%) higher than head items (Tier 0 NDCG: {:.2}%).",
                slate.tag, ndcg_tail * 100.0, ndcg_head * 100.0
            ));
        } else {
            conclusions.push(format!(
                "BALANCED ITEM TIER RANKING [{}]: NDCG remains consistent across movie tiers (Head Tier 0: {:.2}%, Tail Tier 2: {:.2}%).",
                slate.tag, ndcg_head * 100.0, ndcg_tail * 100.0
            ));
        }

        Ok(StratifiedSlateResult {
            metrics: m,
            conclusions,
            per_user_ndcg,
            per_user_mrr,
        })
    }

    // -------------------------------------------------------------------------
    // Suite 2.3: Coverage, Unbiased Gini, Shannon Entropy & Interpolated Lorenz
    // -------------------------------------------------------------------------

    fn plot_lorenz_curve_png(
        lorenz_100: &[f64],
        top_k: usize,
        tag: &str,
        gini: f64,
        out_path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        if lorenz_100.is_empty() {
            return Ok(());
        }
        ensure_plotters_font_registered();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let root = BitMapBackend::new(out_path, (840, 620)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(
                format!("Catalog Exposure Lorenz Curve ({}, k={}, Gini={:.3})", tag, top_k, gini),
                ("sans-serif", 19).into_font(),
            )
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(50)
            .build_cartesian_2d(0.0_f64..100.0_f64, 0.0_f64..1.0_f64)?;

        chart
            .configure_mesh()
            .x_desc("Cumulative % of Movie Catalog (Least to Most Exposed)")
            .y_desc("Cumulative Share of Recommendation Slots")
            .draw()?;

        let mut lorenz_pts: Vec<(f64, f64)> = Vec::with_capacity(101);
        lorenz_pts.push((0.0, 0.0));
        for (i, &y) in lorenz_100.iter().enumerate() {
            lorenz_pts.push(((i + 1) as f64, y));
        }

        // Shade area between equality line and Lorenz curve using thin vertical polygon strips
        let mut poly_pts: Vec<(f64, f64)> = Vec::with_capacity(202);
        for &(x, y) in &lorenz_pts {
            poly_pts.push((x, y));
        }
        for &(x, _) in lorenz_pts.iter().rev() {
            poly_pts.push((x, x / 100.0));
        }
        chart.draw_series(std::iter::once(Polygon::new(
            poly_pts,
            RGBColor(30, 80, 170).mix(0.15).filled(),
        )))?;

        chart
            .draw_series(LineSeries::new(
                vec![(0.0, 0.0), (100.0, 1.0)],
                RGBColor(120, 120, 120).stroke_width(2),
            ))?
            .label("Perfect Equality (Gini = 0.0)")
            .legend(|(x, y)| {
                PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(120, 120, 120))
            });

        chart
            .draw_series(LineSeries::new(
                lorenz_pts,
                RGBColor(25, 65, 160).stroke_width(3),
            ))?
            .label(format!("{} (Gini = {:.3})", tag, gini))
            .legend(|(x, y)| {
                PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(25, 65, 160))
            });

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperLeft)
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()?;

        root.present()?;
        Ok(())
    }

    /// Evaluates full/tier/cross-tier catalog coverage, unbiased Gini, sample-size-equalized user-tier
    /// Gini, normalized Shannon entropy `H / ln(n)`, Effective Catalog Size `exp(H)`, and 100-point
    /// interpolated Lorenz shares (`bottom_80_share`, `top_10_share`).
    ///
    /// Outputs: `item_frequencies_top_<K>_<tag>.parquet`, `lorenz_curve_top_<K>_<tag>.json`,
    /// `coverage_plots/lorenz_curve_top_<K>_<tag>.png`, and `(metrics, conclusions)` for `coverage.json`.
    fn evaluate_coverage_for_slate(
        slate: &SlateData,
        ctx: &OfflineEvalContext,
    ) -> Result<(serde_json::Map<String, Value>, Vec<String>), Box<dyn Error>> {
        let top_k = slate.k;
        let tag = &slate.tag;

        // Deterministic catalog list from movie_tier_map (all catalog items, including 0-count items)
        let mut catalog_items: Vec<(i32, i32)> =
            ctx.movie_tier_map.iter().map(|(&m, &t)| (m, t)).collect();
        catalog_items.sort_unstable_by_key(|&(m, _)| m);
        let n_catalog = catalog_items.len().max(1);
        let mut tier_cat_counts = [0usize; 3];
        for &(_, t) in &catalog_items {
            if (0..=2).contains(&t) {
                tier_cat_counts[t as usize] += 1;
            }
        }

        let mut global_counts: FxHashMap<i32, u64> = FxHashMap::default();
        let mut user_tier_counts: [FxHashMap<i32, u64>; 3] = [
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
        ];
        let mut user_tier_indices: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for (u_idx, &uid) in slate.user_ids.iter().enumerate() {
            let ut = ctx.user_tier_map.get(&uid).copied().unwrap_or(2);
            let ut_i = if (0..=2).contains(&ut) { ut as usize } else { 2 };
            user_tier_indices[ut_i].push(u_idx);

            let base = u_idx * top_k;
            for &mid in &slate.movie_ids[base..base + top_k] {
                *global_counts.entry(mid).or_insert(0) += 1;
                *user_tier_counts[ut_i].entry(mid).or_insert(0) += 1;
            }
        }

        let mut m = serde_json::Map::new();

        // Coverage: full, movie_tier, user_tier, cross-tier
        let n_unique_full = global_counts
            .keys()
            .filter(|mid| ctx.movie_tier_map.contains_key(mid))
            .count();
        let cov_full = (n_unique_full as f64) / (n_catalog as f64);
        assert_in_range("coverage_full", cov_full, 0.0, 1.0);
        m.insert(format!("coverage_at_{}_full_{}", top_k, tag), json!(cov_full));

        for mt in 0..3 {
            let denom = tier_cat_counts[mt].max(1) as f64;
            let uniq_mt = global_counts
                .keys()
                .filter(|mid| ctx.movie_tier_map.get(mid).copied() == Some(mt as i32))
                .count();
            m.insert(
                format!("coverage_at_{}_movie_tier_{}_{}", top_k, mt, tag),
                json!((uniq_mt as f64) / denom),
            );
        }

        for ut in 0..3 {
            let uniq_ut = user_tier_counts[ut]
                .keys()
                .filter(|mid| ctx.movie_tier_map.contains_key(mid))
                .count();
            m.insert(
                format!("coverage_at_{}_user_tier_{}_{}", top_k, ut, tag),
                json!((uniq_ut as f64) / (n_catalog as f64)),
            );
            for mt in 0..3 {
                let denom = tier_cat_counts[mt].max(1) as f64;
                let uniq_cross = user_tier_counts[ut]
                    .keys()
                    .filter(|mid| ctx.movie_tier_map.get(mid).copied() == Some(mt as i32))
                    .count();
                m.insert(
                    format!(
                        "coverage_at_{}_user_tier_{}_movie_tier_{}_{}",
                        top_k, ut, mt, tag
                    ),
                    json!((uniq_cross as f64) / denom),
                );
            }
        }

        // Full catalog sorted deterministically by (retrieval_count, movie_id)
        let mut item_rows: Vec<(u64, i32, i32)> = catalog_items
            .iter()
            .map(|&(mid, mt)| (global_counts.get(&mid).copied().unwrap_or(0), mid, mt))
            .collect();
        item_rows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let freq_mids: Vec<i32> = item_rows.iter().map(|&(_, mid, _)| mid).collect();
        let freq_tiers: Vec<i32> = item_rows.iter().map(|&(_, _, mt)| mt).collect();
        let freq_counts_i64: Vec<i64> = item_rows.iter().map(|&(c, _, _)| c as i64).collect();
        let mut freq_df = DataFrame::new(
            item_rows.len(),
            vec![
                Column::new("movie_id".into(), &freq_mids),
                Column::new("movie_tier".into(), &freq_tiers),
                Column::new("retrieval_count".into(), &freq_counts_i64),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir
                .join(format!("item_frequencies_top_{}_{}.parquet", top_k, tag)),
            &mut freq_df,
        )?;

        let sorted_counts: Vec<u64> = item_rows.iter().map(|&(c, _, _)| c).collect();
        let total_recs: u64 = sorted_counts.iter().sum();

        let (full_gini, norm_entropy, eff_catalog_size, bottom_80_share, top_10_share, lorenz_100) =
            if total_recs > 0 {
                let g = calc_gini_unbiased(&sorted_counts);
                let total_f = total_recs as f64;
                let h: f64 = sorted_counts
                    .iter()
                    .filter(|&&c| c > 0)
                    .map(|&c| {
                        let p = (c as f64) / total_f;
                        -p * p.ln()
                    })
                    .sum();
                let norm_h = if n_catalog > 1 {
                    (h / (n_catalog as f64).ln()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let eff_cat = h.exp();
                let lorenz = calc_lorenz_100(&sorted_counts);
                let b80 = lorenz[79];
                let t10 = (1.0 - lorenz[89]).clamp(0.0, 1.0);
                (g, norm_h, eff_cat, b80, t10, lorenz)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, Vec::new())
            };

        m.insert(format!("gini_at_{}_full_{}", top_k, tag), json!(full_gini));
        m.insert(
            format!("uniformity_entropy_at_{}_full_{}", top_k, tag),
            json!(norm_entropy),
        );
        m.insert(
            format!("effective_catalog_size_at_{}_full_{}", top_k, tag),
            json!(eff_catalog_size),
        );
        m.insert(
            format!("lorenz_at_{}_bottom_80_share_{}", top_k, tag),
            json!(bottom_80_share),
        );
        m.insert(
            format!("lorenz_at_{}_top_10_share_{}", top_k, tag),
            json!(top_10_share),
        );

        // Movie-tier within-tier Gini
        for mt in 0..3 {
            let tier_counts: Vec<u64> = item_rows
                .iter()
                .filter(|&&(_, _, t)| t == mt as i32)
                .map(|&(c, _, _)| c)
                .collect();
            m.insert(
                format!("gini_at_{}_movie_tier_{}_{}", top_k, mt, tag),
                json!(calc_gini_unbiased(&tier_counts)),
            );
        }

        // User-tier raw & sample-size-equalized Gini
        let min_tier_users = user_tier_indices
            .iter()
            .map(|v| v.len())
            .filter(|&c| c > 0)
            .min()
            .unwrap_or(0);

        for ut in 0..3 {
            let raw_counts: Vec<u64> = catalog_items
                .iter()
                .map(|&(mid, _)| user_tier_counts[ut].get(&mid).copied().unwrap_or(0))
                .collect();
            m.insert(
                format!("gini_at_{}_user_tier_{}_{}", top_k, ut, tag),
                json!(calc_gini_unbiased(&raw_counts)),
            );

            if min_tier_users > 0 && user_tier_indices[ut].len() >= min_tier_users {
                let mut sorted_idx = user_tier_indices[ut].clone();
                sorted_idx.sort_by(|&a, &b| {
                    let ua = slate.user_ids[a];
                    let ub = slate.user_ids[b];
                    knuth_hash_id(ua).cmp(&knuth_hash_id(ub)).then_with(|| ua.cmp(&ub))
                });
                let mut eq_map: FxHashMap<i32, u64> = FxHashMap::default();
                for &u_idx in sorted_idx.iter().take(min_tier_users) {
                    let base = u_idx * top_k;
                    for &mid in &slate.movie_ids[base..base + top_k] {
                        *eq_map.entry(mid).or_insert(0) += 1;
                    }
                }
                let eq_counts: Vec<u64> = catalog_items
                    .iter()
                    .map(|&(mid, _)| eq_map.get(&mid).copied().unwrap_or(0))
                    .collect();
                m.insert(
                    format!("gini_equalized_at_{}_user_tier_{}_{}", top_k, ut, tag),
                    json!(calc_gini_unbiased(&eq_counts)),
                );
            }
        }

        if !lorenz_100.is_empty() {
            write_json_pretty(
                &ctx.summary_dir
                    .join(format!("lorenz_curve_top_{}_{}.json", top_k, tag)),
                &lorenz_100,
            )?;
            plot_lorenz_curve_png(
                &lorenz_100,
                top_k,
                tag,
                full_gini,
                &ctx.summary_dir
                    .join("coverage_plots")
                    .join(format!("lorenz_curve_top_{}_{}.png", top_k, tag)),
            )?;
        }

        let mut conclusions = Vec::new();
        if total_recs > 0 {
            if full_gini > 0.90 {
                conclusions.push(format!(
                    "SEVERE POPULARITY CONCENTRATION [{}]: Gini is {:.3} (Effective Catalog: {:.0} items). Recommendations collapse onto a narrow set of blockbusters.",
                    tag, full_gini, eff_catalog_size
                ));
            } else if full_gini < 0.45 {
                conclusions.push(format!(
                    "HIGHLY UNIFORM EXPOSURE [{}]: Gini is {:.3} (Effective Catalog: {:.0} items). Exposure is spread very broadly across the catalog.",
                    tag, full_gini, eff_catalog_size
                ));
            } else {
                conclusions.push(format!(
                    "HEALTHY EXPOSURE BALANCE [{}]: Gini is {:.3} (Effective Catalog: {:.0} items, Normalized Entropy: {:.3}). Balances relevance with exploration.",
                    tag, full_gini, eff_catalog_size, norm_entropy
                ));
            }

            if bottom_80_share < 0.05 {
                conclusions.push(format!(
                    "DEAD TAIL [{}]: Bottom 80% of catalog captures only {:.1}% of slots.",
                    tag, bottom_80_share * 100.0
                ));
            } else if bottom_80_share > 0.15 {
                conclusions.push(format!(
                    "STRONG TAIL [{}]: Bottom 80% of catalog captures {:.1}% of slots.",
                    tag, bottom_80_share * 100.0
                ));
            } else {
                conclusions.push(format!(
                    "MODERATE TAIL [{}]: Bottom 80% of catalog captures {:.1}% of slots.",
                    tag, bottom_80_share * 100.0
                ));
            }

            if top_10_share > 0.75 {
                conclusions.push(format!(
                    "HEAD HEAVY [{}]: Top 10% of items consume {:.1}% of all recommendation slots.",
                    tag, top_10_share * 100.0
                ));
            } else {
                conclusions.push(format!(
                    "DIVERSE HEAD [{}]: Top 10% of items consume {:.1}% of slots, leaving room for torso/tail items.",
                    tag, top_10_share * 100.0
                ));
            }

            let g_power = m
                .get(&format!("gini_equalized_at_{}_user_tier_0_{}", top_k, tag))
                .or_else(|| m.get(&format!("gini_at_{}_user_tier_0_{}", top_k, tag)))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);
            let g_light = m
                .get(&format!("gini_equalized_at_{}_user_tier_2_{}", top_k, tag))
                .or_else(|| m.get(&format!("gini_at_{}_user_tier_2_{}", top_k, tag)))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);

            if g_power < g_light - 0.02 {
                conclusions.push(format!(
                    "POWER USER DIVERSIFICATION [{}]: Power users (Tier 0 Equalized Gini: {:.3}) exhibit lower catalog concentration than light users (Tier 2: {:.3}).",
                    tag, g_power, g_light
                ));
            } else if g_power > g_light + 0.02 {
                conclusions.push(format!(
                    "LIGHT/NICHE USER DIVERSIFICATION [{}]: Light users (Tier 2 Equalized Gini: {:.3}) receive broader catalog exposure than power users (Tier 0: {:.3}).",
                    tag, g_light, g_power
                ));
            } else {
                conclusions.push(format!(
                    "UNIFORM COHORT CONCENTRATION [{}]: Power (Tier 0: {:.3}) and Light (Tier 2: {:.3}) users see comparable catalog concentration.",
                    tag, g_power, g_light
                ));
            }
        }

        Ok((m, conclusions))
    }

    // -------------------------------------------------------------------------
    // Suite 2.4: Popularity Bias & Log-Popularity Amplification (Global + Per Tier)
    // -------------------------------------------------------------------------

    struct PopularityLookup {
        raw_pop_map: FxHashMap<i32, f64>,
        log_pop_map: FxHashMap<i32, f64>,
        user_hist_mean_pop: FxHashMap<i32, f64>,
        user_gt_log_pop: FxHashMap<i32, f64>,
    }

    fn build_popularity_lookup(ctx: &OfflineEvalContext) -> Result<PopularityLookup, Box<dyn Error>> {
        // Raw train+val popularity count per movie
        let hist_m = ctx.train_history_df.column("movie_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let hist_u = ctx.train_history_df.column("user_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let mut raw_pop_map: FxHashMap<i32, f64> = FxHashMap::default();
        for mid in hist_m.i32()?.iter().flatten() {
            *raw_pop_map.entry(mid).or_insert(0.0) += 1.0;
        }

        // User historical mean raw popularity
        let mut user_hist_sum: FxHashMap<i32, (f64, usize)> = FxHashMap::default();
        for (u_opt, m_opt) in hist_u.i32()?.iter().zip(hist_m.i32()?.iter()) {
            if let (Some(uid), Some(mid)) = (u_opt, m_opt) {
                let p = raw_pop_map.get(&mid).copied().unwrap_or(0.0);
                let e = user_hist_sum.entry(uid).or_insert((0.0, 0));
                e.0 += p;
                e.1 += 1;
            }
        }
        let user_hist_mean_pop: FxHashMap<i32, f64> = user_hist_sum
            .into_iter()
            .map(|(uid, (s, c))| (uid, s / (c.max(1) as f64)))
            .collect();

        // Log-popularity log2(1 + pos_train_count) from pos_train_df
        let pos_tr_m = ctx.pos_train_df.column("movie_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let mut pos_train_counts: FxHashMap<i32, u64> = FxHashMap::default();
        for mid in pos_tr_m.i32()?.iter().flatten() {
            *pos_train_counts.entry(mid).or_insert(0) += 1;
        }
        let log_pop_map: FxHashMap<i32, f64> = pos_train_counts
            .into_iter()
            .map(|(mid, c)| (mid, (1.0 + (c as f64)).log2()))
            .collect();

        // Ground-truth test positive mean log-popularity per user
        let gt_u = ctx.pos_test_df.column("user_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let gt_m = ctx.pos_test_df.column("movie_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let mut gt_sum: FxHashMap<i32, (f64, usize)> = FxHashMap::default();
        for (u_opt, m_opt) in gt_u.i32()?.iter().zip(gt_m.i32()?.iter()) {
            if let (Some(uid), Some(mid)) = (u_opt, m_opt) {
                let lp = log_pop_map.get(&mid).copied().unwrap_or(0.0);
                let e = gt_sum.entry(uid).or_insert((0.0, 0));
                e.0 += lp;
                e.1 += 1;
            }
        }
        let user_gt_log_pop: FxHashMap<i32, f64> = gt_sum
            .into_iter()
            .map(|(uid, (s, c))| (uid, s / (c.max(1) as f64)))
            .collect();

        Ok(PopularityLookup {
            raw_pop_map,
            log_pop_map,
            user_hist_mean_pop,
            user_gt_log_pop,
        })
    }

    /// Evaluates raw popularity delta (`rec_mean_pop - hist_mean_pop`) and `log2(1 + pos_train_count)`
    /// amplification (`retrieved_log_pop / ground_truth_log_pop`) globally and per `user_tier` (0..=2).
    ///
    /// Edge cases: Unseen items default to `0.0` popularity; users without held-out test positives are
    /// skipped. Writes `popularity_bias_k_<K>_<tag>.parquet` and returns `(metrics, conclusions)`.
    fn evaluate_popularity_bias_for_slate(
        slate: &SlateData,
        lookup: &PopularityLookup,
        ctx: &OfflineEvalContext,
    ) -> Result<(serde_json::Map<String, Value>, Vec<String>), Box<dyn Error>> {
        let top_k = slate.k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();

        let mut out_uid = Vec::with_capacity(n_users);
        let mut out_utier = Vec::with_capacity(n_users);
        let mut out_hist_pop = Vec::with_capacity(n_users);
        let mut out_rec_pop = Vec::with_capacity(n_users);
        let mut out_pop_delta = Vec::with_capacity(n_users);
        let mut out_gt_log_pop = Vec::with_capacity(n_users);
        let mut out_rec_log_pop = Vec::with_capacity(n_users);
        let mut out_delta_log_pop = Vec::with_capacity(n_users);

        for (u_idx, &uid) in slate.user_ids.iter().enumerate() {
            let Some(&gt_lp) = lookup.user_gt_log_pop.get(&uid) else {
                continue;
            };
            let utier = ctx.user_tier_map.get(&uid).copied().unwrap_or(2);
            let hist_pop = lookup.user_hist_mean_pop.get(&uid).copied().unwrap_or(0.0);

            let base = u_idx * top_k;
            let slice = &slate.movie_ids[base..base + top_k];
            let rec_pop = slice
                .iter()
                .map(|mid| lookup.raw_pop_map.get(mid).copied().unwrap_or(0.0))
                .sum::<f64>()
                / (top_k as f64);
            let rec_lp = slice
                .iter()
                .map(|mid| lookup.log_pop_map.get(mid).copied().unwrap_or(0.0))
                .sum::<f64>()
                / (top_k as f64);

            out_uid.push(uid);
            out_utier.push(utier);
            out_hist_pop.push(hist_pop);
            out_rec_pop.push(rec_pop);
            out_pop_delta.push(rec_pop - hist_pop);
            out_gt_log_pop.push(gt_lp);
            out_rec_log_pop.push(rec_lp);
            out_delta_log_pop.push(rec_lp - gt_lp);
        }

        let mut pq_df = DataFrame::new(
            out_uid.len(),
            vec![
                Column::new("user_id".into(), &out_uid),
                Column::new("user_tier".into(), &out_utier),
                Column::new("hist_mean_pop".into(), &out_hist_pop),
                Column::new("rec_mean_pop".into(), &out_rec_pop),
                Column::new("pop_bias_delta".into(), &out_pop_delta),
                Column::new("ground_truth_log_pop".into(), &out_gt_log_pop),
                Column::new("retrieved_log_pop".into(), &out_rec_log_pop),
                Column::new("delta_log_pop".into(), &out_delta_log_pop),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir
                .join(format!("popularity_bias_k_{}_{}.parquet", top_k, tag)),
            &mut pq_df,
        )?;

        let mut m = serde_json::Map::new();

        let insert_pop_slice = |m: &mut serde_json::Map<String, Value>,
                                suffix_no_k: &str,
                                suffix_with_k: &str,
                                indices: &[usize]|
         -> (f64, f64, f64, f64) {
            let gt_v: Vec<f64> = indices.iter().map(|&i| out_gt_log_pop[i]).collect();
            let rec_v: Vec<f64> = indices.iter().map(|&i| out_rec_log_pop[i]).collect();
            let dlp_v: Vec<f64> = indices.iter().map(|&i| out_delta_log_pop[i]).collect();
            let hist_v: Vec<f64> = indices.iter().map(|&i| out_hist_pop[i]).collect();
            let rpop_v: Vec<f64> = indices.iter().map(|&i| out_rec_pop[i]).collect();
            let pdel_v: Vec<f64> = indices.iter().map(|&i| out_pop_delta[i]).collect();

            let (mean_gt, _) = sample_mean_and_std(&gt_v);
            let (mean_rec, _) = sample_mean_and_std(&rec_v);
            let (mean_dlp, std_dlp) = sample_mean_and_std(&dlp_v);
            let amp_ratio = if mean_gt > 1e-9 {
                mean_rec / mean_gt
            } else {
                0.0
            };
            let (mean_hist, _) = sample_mean_and_std(&hist_v);
            let (mean_rpop, _) = sample_mean_and_std(&rpop_v);
            let (mean_pdel, _) = sample_mean_and_std(&pdel_v);

            m.insert(format!("mean_ground_truth_log_pop_{}", suffix_no_k), json!(mean_gt));
            m.insert(format!("mean_retrieved_log_pop_{}", suffix_with_k), json!(mean_rec));
            m.insert(format!("delta_log_pop_mean_{}", suffix_with_k), json!(mean_dlp));
            m.insert(format!("delta_log_pop_std_{}", suffix_with_k), json!(std_dlp));
            m.insert(format!("log_pop_amplification_ratio_{}", suffix_with_k), json!(amp_ratio));
            m.insert(format!("pop_bias_hist_mean_{}", suffix_no_k), json!(mean_hist));
            m.insert(format!("pop_bias_rec_mean_{}", suffix_with_k), json!(mean_rpop));
            m.insert(format!("pop_bias_delta_mean_{}", suffix_with_k), json!(mean_pdel));
            (mean_gt, mean_rec, mean_dlp, amp_ratio)
        };

        let all_idx: Vec<usize> = (0..out_uid.len()).collect();
        let (mean_gt, mean_rec, mean_dlp, amp_ratio) = insert_pop_slice(
            &mut m,
            tag,
            &format!("k_{}_{}", top_k, tag),
            &all_idx,
        );

        let mut tier_ratios = [0.0_f64; 3];
        for t in 0..3 {
            let t_idx: Vec<usize> = (0..out_uid.len())
                .filter(|&i| out_utier[i] == t as i32)
                .collect();
            let (_, _, _, t_ratio) = insert_pop_slice(
                &mut m,
                &format!("user_tier_{}_{}", t, tag),
                &format!("k_{}_user_tier_{}_{}", top_k, t, tag),
                &t_idx,
            );
            tier_ratios[t] = t_ratio;
        }

        let mut conclusions = Vec::new();
        if amp_ratio > 1.15 {
            conclusions.push(format!(
                "[HIGH POPULARITY BIAS] [{}]: Amplifies popularity by {:.2}x (Delta LogPop: {:+.2}; Retrieved: {:.2} vs Ground Truth: {:.2}).",
                tag, amp_ratio, mean_dlp, mean_rec, mean_gt
            ));
        } else if amp_ratio < 0.55 || mean_dlp < -3.0 {
            conclusions.push(format!(
                "[AGGRESSIVE POPULARITY SUPPRESSION] [{}]: Suppresses popularity to {:.2}x (Delta LogPop: {:+.2}; Retrieved: {:.2} vs Ground Truth: {:.2}).",
                tag, amp_ratio, mean_dlp, mean_rec, mean_gt
            ));
        } else if amp_ratio < 0.85 {
            conclusions.push(format!(
                "[LOG-Q TAIL EXPLORATION] [{}]: Reaches deeper into torso/tail inventory (Ratio: {:.2}x, Delta LogPop: {:+.2}; Retrieved: {:.2} vs Ground Truth: {:.2}).",
                tag, amp_ratio, mean_dlp, mean_rec, mean_gt
            ));
        } else {
            conclusions.push(format!(
                "[NEUTRAL POPULARITY] [{}]: Preserves user consumption habits (Ratio: {:.2}x, Delta LogPop: {:+.2}).",
                tag, amp_ratio, mean_dlp
            ));
        }

        if tier_ratios[0] > 1.15 && tier_ratios[0] > tier_ratios[2] + 0.05 {
            conclusions.push(format!(
                "[POWER USER POPULARITY PENALTY] [{}]: Power users (Tier 0 ratio: {:.2}x) experience stronger blockbuster amplification than light users (Tier 2 ratio: {:.2}x).",
                tag, tier_ratios[0], tier_ratios[2]
            ));
        }

        Ok((m, conclusions))
    }

    // -------------------------------------------------------------------------
    // Suite 2.5: Inter-List & Intra-List Diversity (Global + Per User Tier)
    // -------------------------------------------------------------------------

    fn compute_exact_iud_for_subset(
        slate: &SlateData,
        user_indices: &[usize],
    ) -> (f64, f64, Vec<f64>) {
        let n = user_indices.len();
        if n < 2 {
            return (0.0, 0.0, vec![0.0; n]);
        }
        let k = slate.k;
        let sets: Vec<Vec<i32>> = user_indices
            .iter()
            .map(|&u_idx| {
                let base = u_idx * k;
                let mut v = slate.movie_ids[base..base + k].to_vec();
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();

        let user_iuds: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| {
                let a = &sets[i];
                let mut sum_j = 0.0_f64;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let b = &sets[j];
                    let mut ia = 0usize;
                    let mut ib = 0usize;
                    let mut inter = 0usize;
                    while ia < a.len() && ib < b.len() {
                        match a[ia].cmp(&b[ib]) {
                            Ordering::Equal => {
                                inter += 1;
                                ia += 1;
                                ib += 1;
                            }
                            Ordering::Less => ia += 1,
                            Ordering::Greater => ib += 1,
                        }
                    }
                    let union = a.len() + b.len() - inter;
                    if union > 0 {
                        sum_j += (inter as f64) / (union as f64);
                    }
                }
                let mean_j_i = sum_j / ((n - 1) as f64);
                (1.0 - mean_j_i).clamp(0.0, 1.0)
            })
            .collect();

        let mean_iud = user_iuds.iter().sum::<f64>() / (n as f64);
        let mean_jaccard = (1.0 - mean_iud).clamp(0.0, 1.0);
        assert_in_range("interlist_diversity", mean_iud, 0.0, 1.0);
        assert_in_range("mean_jaccard", mean_jaccard, 0.0, 1.0);
        (mean_iud, mean_jaccard, user_iuds)
    }

    fn compute_slate_ild(
        slate_movie_ids: &[i32],
        unit_catalog: &[f32],
        movie_min_id: usize,
        embed_len: usize,
    ) -> f64 {
        let k = slate_movie_ids.len();
        if k < 2 {
            return 0.0;
        }
        let n_catalog = unit_catalog.len() / embed_len;
        let mut valid_offsets: Vec<usize> = Vec::with_capacity(k);
        for &mid in slate_movie_ids {
            if mid >= movie_min_id as i32 {
                let idx = (mid - movie_min_id as i32) as usize;
                if idx < n_catalog {
                    valid_offsets.push(idx * embed_len);
                }
            }
        }
        let m = valid_offsets.len();
        if m < 2 {
            return 0.0;
        }
        let mut sum_dist = 0.0_f64;
        for i in 0..m {
            let vi = &unit_catalog[valid_offsets[i]..valid_offsets[i] + embed_len];
            for j in (i + 1)..m {
                let vj = &unit_catalog[valid_offsets[j]..valid_offsets[j] + embed_len];
                let cos = dot_f64(vi, vj).clamp(-1.0, 1.0);
                sum_dist += 1.0 - cos;
            }
        }
        let n_pairs = (m * (m - 1) / 2) as f64;
        let ild = (sum_dist / n_pairs).clamp(0.0, 2.0);
        assert_in_range("slate_ild", ild, 0.0, 2.0);
        ild
    }

    fn compute_random_ild_baseline(
        unit_catalog: &[f32],
        movie_min_id: usize,
        embed_len: usize,
        top_k: usize,
        num_random_slates: usize,
        seed: u64,
    ) -> f64 {
        let n_catalog = unit_catalog.len() / embed_len;
        if n_catalog < 2 || top_k < 2 || num_random_slates == 0 {
            return 0.0;
        }
        let draw_k = top_k.min(n_catalog);
        let mut rng = SplitMix64::new(seed);
        let mut random_slates: Vec<Vec<i32>> = Vec::with_capacity(num_random_slates);
        let mut seen: FxHashSet<usize> = FxHashSet::default();
        for _ in 0..num_random_slates {
            seen.clear();
            let mut slate = Vec::with_capacity(draw_k);
            while slate.len() < draw_k {
                let idx = rng.next_usize(n_catalog);
                if seen.insert(idx) {
                    slate.push((idx + movie_min_id) as i32);
                }
            }
            random_slates.push(slate);
        }

        let sum_ild: f64 = random_slates
            .par_iter()
            .map(|s| compute_slate_ild(s, unit_catalog, movie_min_id, embed_len))
            .sum();
        let baseline = sum_ild / (num_random_slates as f64);
        assert_in_range("random_ild_baseline", baseline, 0.0, 2.0);
        baseline
    }

    /// Evaluates Inter-List Diversity (`1 - mean pairwise Jaccard`) vs. analytical floor `K / (2M - K)`
    /// and Intra-List Diversity (mean pairwise cosine distance on unit catalog embeddings) vs.
    /// `ild_mc_slates` deterministic Monte Carlo random slates, globally and per `user_tier` (0..=2).
    ///
    /// Edge cases: Sets `interlist_diversity` to `Null` in Parquet for non-sampled users or when `< 2`
    /// users are present. Writes `diversity_metrics_k_<K>_<tag>.parquet` and returns `(metrics, conclusions)`.
    fn evaluate_diversity_for_slate(
        slate: &SlateData,
        unit_catalog: &[f32],
        ctx: &OfflineEvalContext,
        iud_max_sample: usize,
        ild_mc_slates: usize,
    ) -> Result<(serde_json::Map<String, Value>, Vec<String>), Box<dyn Error>> {
        let top_k = slate.k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();

        // 1. Global sampled IUD (deterministic Knuth hash sample up to iud_max_sample)
        let mut global_sample_idx: Vec<usize> = (0..n_users).collect();
        global_sample_idx.sort_by(|&a, &b| {
            let ua = slate.user_ids[a];
            let ub = slate.user_ids[b];
            knuth_hash_id(ua).cmp(&knuth_hash_id(ub)).then_with(|| ua.cmp(&ub))
        });
        global_sample_idx.truncate(iud_max_sample.min(n_users));

        let (global_iud, global_jaccard, sampled_user_iuds) =
            compute_exact_iud_for_subset(slate, &global_sample_idx);

        let mut iud_by_idx: Vec<Option<f64>> = vec![None; n_users];
        if global_sample_idx.len() >= 2 {
            for (&u_idx, &val) in global_sample_idx.iter().zip(sampled_user_iuds.iter()) {
                iud_by_idx[u_idx] = Some(val);
            }
        }

        // Analytical random Jaccard floor: E[J_rand] = K / (2M - K)
        let denom_rand = (2 * ctx.num_catalog_movies).saturating_sub(top_k).max(1) as f64;
        let expected_random_jaccard = ((top_k as f64) / denom_rand).clamp(0.0, 1.0);
        let expected_random_iud = (1.0 - expected_random_jaccard).clamp(0.0, 1.0);
        let global_j_mult = global_jaccard / expected_random_jaccard.max(1e-9);

        // 2. Per-user ILD across ALL users in the slate (Rayon parallel)
        let user_ilds: Vec<f64> = (0..n_users)
            .into_par_iter()
            .map(|u_idx| {
                let base = u_idx * top_k;
                compute_slate_ild(
                    &slate.movie_ids[base..base + top_k],
                    unit_catalog,
                    ctx.movie_min_id,
                    ctx.tower_embed_len,
                )
            })
            .collect();
        let (global_ild, _) = sample_mean_and_std(&user_ilds);
        let random_ild = compute_random_ild_baseline(
            unit_catalog,
            ctx.movie_min_id,
            ctx.tower_embed_len,
            top_k,
            ild_mc_slates,
            42 + (top_k as u64),
        );
        let global_ild_ratio = if random_ild > 1e-9 {
            global_ild / random_ild
        } else {
            0.0
        };

        // Export Parquet `diversity_metrics_k_<K>_<tag>.parquet`
        let user_tiers: Vec<i32> = slate
            .user_ids
            .iter()
            .map(|uid| ctx.user_tier_map.get(uid).copied().unwrap_or(2))
            .collect();
        let mut pq_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), &slate.user_ids),
                Column::new("user_tier".into(), &user_tiers),
                Column::new("interlist_diversity".into(), &iud_by_idx),
                Column::new("intralist_diversity".into(), &user_ilds),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir
                .join(format!("diversity_metrics_k_{}_{}.parquet", top_k, tag)),
            &mut pq_df,
        )?;

        let mut m = serde_json::Map::new();
        m.insert(format!("interlist_diversity_mean_k_{}_{}", top_k, tag), json!(global_iud));
        m.insert(format!("mean_jaccard_similarity_k_{}_{}", top_k, tag), json!(global_jaccard));
        m.insert(format!("expected_random_jaccard_k_{}_{}", top_k, tag), json!(expected_random_jaccard));
        m.insert(format!("expected_random_iud_k_{}_{}", top_k, tag), json!(expected_random_iud));
        m.insert(format!("jaccard_multiplier_vs_random_k_{}_{}", top_k, tag), json!(global_j_mult));
        m.insert(format!("intralist_diversity_mean_k_{}_{}", top_k, tag), json!(global_ild));
        m.insert(format!("ild_random_baseline_k_{}_{}", top_k, tag), json!(random_ild));
        m.insert(format!("ild_diversity_ratio_k_{}_{}", top_k, tag), json!(global_ild_ratio));

        // Per-user-tier IUD & ILD
        for t in 0..3 {
            let mut tier_idx: Vec<usize> = (0..n_users)
                .filter(|&i| user_tiers[i] == t as i32)
                .collect();
            let tier_ilds: Vec<f64> = tier_idx.iter().map(|&i| user_ilds[i]).collect();
            let (t_ild, _) = sample_mean_and_std(&tier_ilds);
            let t_ild_ratio = if random_ild > 1e-9 { t_ild / random_ild } else { 0.0 };

            tier_idx.sort_by(|&a, &b| {
                let ua = slate.user_ids[a];
                let ub = slate.user_ids[b];
                knuth_hash_id(ua).cmp(&knuth_hash_id(ub)).then_with(|| ua.cmp(&ub))
            });
            tier_idx.truncate(iud_max_sample.min(tier_idx.len()));
            let (t_iud, t_jacc, _) = compute_exact_iud_for_subset(slate, &tier_idx);
            let t_j_mult = t_jacc / expected_random_jaccard.max(1e-9);

            m.insert(
                format!("interlist_diversity_mean_k_{}_user_tier_{}_{}", top_k, t, tag),
                json!(t_iud),
            );
            m.insert(
                format!("mean_jaccard_similarity_k_{}_user_tier_{}_{}", top_k, t, tag),
                json!(t_jacc),
            );
            m.insert(
                format!("jaccard_multiplier_vs_random_k_{}_user_tier_{}_{}", top_k, t, tag),
                json!(t_j_mult),
            );
            m.insert(
                format!("intralist_diversity_mean_k_{}_user_tier_{}_{}", top_k, t, tag),
                json!(t_ild),
            );
            m.insert(
                format!("ild_diversity_ratio_k_{}_user_tier_{}_{}", top_k, t, tag),
                json!(t_ild_ratio),
            );
        }

        let mut conclusions = Vec::new();
        if global_j_mult >= 15.0 {
            conclusions.push(format!(
                "[HIGH CATALOG HOMOGENIZATION] [{}]: Mean Jaccard overlap ({:.2}%) is {:.1}x random chance ({:.2}%). Slates are overly homogenized across users.",
                tag, global_jaccard * 100.0, global_j_mult, expected_random_jaccard * 100.0
            ));
        } else if global_j_mult >= 4.0 {
            conclusions.push(format!(
                "[MODERATE PERSONALIZATION] [{}]: Mean Jaccard overlap ({:.2}%) is {:.1}x random chance ({:.2}%). Balances core hubs with user-specific targeting.",
                tag, global_jaccard * 100.0, global_j_mult, expected_random_jaccard * 100.0
            ));
        } else {
            conclusions.push(format!(
                "[HYPER-PERSONALIZED SLATES] [{}]: Mean Jaccard overlap ({:.2}%) is only {:.1}x random chance ({:.2}%). Highly individualized slates.",
                tag, global_jaccard * 100.0, global_j_mult, expected_random_jaccard * 100.0
            ));
        }

        if global_ild_ratio < 0.20 {
            conclusions.push(format!(
                "[EXTREME CLUSTERING] [{}]: Model ILD ({:.4}) retains only {:.1}% of random catalog diversity ({:.4}). Risk of narrow sub-genre bottlenecking.",
                tag, global_ild, global_ild_ratio * 100.0, random_ild
            ));
        } else if global_ild_ratio < 0.50 {
            conclusions.push(format!(
                "[FOCUSED CANDIDATE POOL] [{}]: Model ILD ({:.4}) retains {:.1}% of random catalog diversity ({:.4}), showing coherent preference targeting.",
                tag, global_ild, global_ild_ratio * 100.0, random_ild
            ));
        } else {
            conclusions.push(format!(
                "[BROAD CANDIDATE POOL] [{}]: Model ILD ({:.4}) retains {:.1}% of random catalog diversity ({:.4}), spanning distinct semantic regions.",
                tag, global_ild, global_ild_ratio * 100.0, random_ild
            ));
        }

        Ok((m, conclusions))
    }

    // =========================================================================
    // SLICE 3: HUBNESS, RANK AGREEMENT, STAGE-3 DIAGNOSTICS, COLD-START,
    //          HYPERSPHERE GEOMETRY, SPHERICAL FIDELITY, UMAP/t-SNE & ROLLUPS
    // =========================================================================

    /// Computes population skewness (`bias = True`, matching `scipy.stats.skew`):
    /// `g_1 = m_3 / m_2^(3/2)` without Fisher-Pearson sample-bias adjustment.
    ///
    /// Edge cases: Returns `0.0` when `n < 2` or population variance `m_2 <= 1e-18`.
    fn calc_population_skewness(values: &[f64]) -> f64 {
        let n = values.len();
        if n < 2 {
            return 0.0;
        }
        let n_f = n as f64;
        let mean = values.iter().sum::<f64>() / n_f;
        let m2 = values.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n_f;
        if m2 <= 1e-18 {
            return 0.0;
        }
        let m3 = values.iter().map(|&x| (x - mean).powi(3)).sum::<f64>() / n_f;
        let skew = m3 / m2.powf(1.5);
        assert_finite("population_skewness", skew);
        skew
    }

    fn calc_pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
        let n = xs.len().min(ys.len());
        if n < 2 {
            return 0.0;
        }
        let n_f = n as f64;
        let mean_x = xs[..n].iter().sum::<f64>() / n_f;
        let mean_y = ys[..n].iter().sum::<f64>() / n_f;
        let mut num = 0.0_f64;
        let mut den_x = 0.0_f64;
        let mut den_y = 0.0_f64;
        for i in 0..n {
            let dx = xs[i] - mean_x;
            let dy = ys[i] - mean_y;
            num += dx * dy;
            den_x += dx * dx;
            den_y += dy * dy;
        }
        let denom = (den_x * den_y).sqrt();
        if denom <= 1e-18 {
            return 0.0;
        }
        let r = (num / denom).clamp(-1.0, 1.0);
        assert_in_range("pearson_r", r, -1.0, 1.0);
        r
    }

    fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        if sorted.len() == 1 {
            return sorted[0];
        }
        let idx_f = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
        let lo = idx_f.floor() as usize;
        let hi = idx_f.ceil() as usize;
        let frac = idx_f - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }

    fn compute_unit_centroid_f64(user_ids: &[i32], unit_embs: &[f32], dim: usize) -> Vec<f32> {
        if user_ids.is_empty() || dim == 0 {
            return vec![0.0f32; dim];
        }
        let mut order: Vec<usize> = (0..user_ids.len()).collect();
        order.sort_unstable_by_key(|&i| user_ids[i]);

        let mut acc = vec![0.0_f64; dim];
        for idx in order {
            let row = &unit_embs[idx * dim..(idx + 1) * dim];
            for (a, &v) in acc.iter_mut().zip(row.iter()) {
                *a += v as f64;
            }
        }
        let norm = acc.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm > 1e-12 {
            acc.iter().map(|&v| (v / norm) as f32).collect()
        } else {
            vec![0.0f32; dim]
        }
    }

    // -------------------------------------------------------------------------
    // Suite 3.1a: Retrieval Hubness (`embedding_hubness.json`)
    // -------------------------------------------------------------------------

    /// Evaluates Stage-1/slate retrieval hubness over the full catalog: k-occurrence population skewness
    /// (`bias=True`), max `N_k`, item-to-user-centroid Pearson `r` (`f64`-accumulated centroid), and
    /// global + per-`user_tier` mean slate hub exposure.
    ///
    /// Outputs: `hubness_user_stats_k_<K>_<tag>.parquet`, `hubness_item_stats_k_<K>_<tag>.parquet`,
    /// and `(metrics, conclusions)` for `embedding_hubness.json`.
    fn evaluate_retrieval_hubness_for_slate(
        slate: &SlateData,
        unit_movie_catalog: &[f32],
        unit_user_centroid: &[f32],
        ctx: &OfflineEvalContext,
    ) -> Result<(serde_json::Map<String, Value>, Vec<String>), Box<dyn Error>> {
        let top_k = slate.k;
        let tag = &slate.tag;
        let dim = ctx.tower_embed_len;
        let n_catalog_embs = unit_movie_catalog.len() / dim;

        let mut item_counts: FxHashMap<i32, u64> = FxHashMap::default();
        for &mid in &slate.movie_ids {
            *item_counts.entry(mid).or_insert(0) += 1;
        }

        let mut catalog_ids: Vec<(i32, i32)> =
            ctx.movie_tier_map.iter().map(|(&m, &t)| (m, t)).collect();
        catalog_ids.sort_unstable_by_key(|&(m, _)| m);

        let mut item_mids = Vec::with_capacity(catalog_ids.len());
        let mut item_tiers = Vec::with_capacity(catalog_ids.len());
        let mut item_nk_i64 = Vec::with_capacity(catalog_ids.len());
        let mut item_nk_f64 = Vec::with_capacity(catalog_ids.len());
        let mut item_sim_centroid = Vec::with_capacity(catalog_ids.len());
        let mut item_sim_map: FxHashMap<i32, f64> = FxHashMap::default();

        for &(mid, mt) in &catalog_ids {
            let nk = item_counts.get(&mid).copied().unwrap_or(0);
            let sim = if mid >= ctx.movie_min_id as i32 {
                let idx = (mid - ctx.movie_min_id as i32) as usize;
                if idx < n_catalog_embs {
                    dot_f64(&unit_movie_catalog[idx * dim..(idx + 1) * dim], unit_user_centroid)
                        .clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            item_mids.push(mid);
            item_tiers.push(mt);
            item_nk_i64.push(nk as i64);
            item_nk_f64.push(nk as f64);
            item_sim_centroid.push(sim);
            item_sim_map.insert(mid, sim);
        }

        let skewness = calc_population_skewness(&item_nk_f64);
        let max_nk = item_nk_i64.iter().copied().max().unwrap_or(0);
        let centroid_corr = calc_pearson_r(&item_nk_f64, &item_sim_centroid);

        let mut item_df = DataFrame::new(
            item_mids.len(),
            vec![
                Column::new("movie_id".into(), &item_mids),
                Column::new("movie_tier".into(), &item_tiers),
                Column::new("retrieval_count".into(), &item_nk_i64),
                Column::new("sim_to_user_centroid".into(), &item_sim_centroid),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir
                .join(format!("hubness_item_stats_k_{}_{}.parquet", top_k, tag)),
            &mut item_df,
        )?;

        let n_users = slate.user_ids.len();
        let mut u_tiers = Vec::with_capacity(n_users);
        let mut u_avg_nk = Vec::with_capacity(n_users);
        let mut u_avg_sim = Vec::with_capacity(n_users);
        let mut tier_nks: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut tier_sims: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for (u_idx, &uid) in slate.user_ids.iter().enumerate() {
            let ut = ctx.user_tier_map.get(&uid).copied().unwrap_or(2);
            let base = u_idx * top_k;
            let slice = &slate.movie_ids[base..base + top_k];
            let avg_nk = slice
                .iter()
                .map(|mid| item_counts.get(mid).copied().unwrap_or(0) as f64)
                .sum::<f64>()
                / (top_k as f64);
            let avg_sim = slice
                .iter()
                .map(|mid| item_sim_map.get(mid).copied().unwrap_or(0.0))
                .sum::<f64>()
                / (top_k as f64);

            u_tiers.push(ut);
            u_avg_nk.push(avg_nk);
            u_avg_sim.push(avg_sim);
            if (0..=2).contains(&ut) {
                tier_nks[ut as usize].push(avg_nk);
                tier_sims[ut as usize].push(avg_sim);
            }
        }

        let mut user_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), &slate.user_ids),
                Column::new("user_tier".into(), &u_tiers),
                Column::new("avg_slate_nk".into(), &u_avg_nk),
                Column::new("avg_slate_sim_to_centroid".into(), &u_avg_sim),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir
                .join(format!("hubness_user_stats_k_{}_{}.parquet", top_k, tag)),
            &mut user_df,
        )?;

        let (mean_u_nk, _) = sample_mean_and_std(&u_avg_nk);
        let (mean_u_sim, _) = sample_mean_and_std(&u_avg_sim);

        let mut m = serde_json::Map::new();
        m.insert(format!("hubness_skewness_k_{}_{}", top_k, tag), json!(skewness));
        m.insert(format!("hubness_max_nk_k_{}_{}", top_k, tag), json!(max_nk));
        m.insert(format!("hubness_centroid_corr_k_{}_{}", top_k, tag), json!(centroid_corr));
        m.insert(format!("hub_exposure_mean_nk_k_{}_{}", top_k, tag), json!(mean_u_nk));
        m.insert(format!("hub_exposure_mean_sim_k_{}_{}", top_k, tag), json!(mean_u_sim));

        for t in 0..3 {
            m.insert(
                format!("hub_exposure_mean_nk_k_{}_user_tier_{}_{}", top_k, t, tag),
                json!(sample_mean_and_std(&tier_nks[t]).0),
            );
            m.insert(
                format!("hub_exposure_mean_sim_k_{}_user_tier_{}_{}", top_k, t, tag),
                json!(sample_mean_and_std(&tier_sims[t]).0),
            );
        }

        let mut conclusions = Vec::new();
        if skewness > 5.0 && centroid_corr > 0.50 {
            conclusions.push(format!(
                "[UNIVERSAL GEOMETRIC HUBS] [{}]: High N_k skewness ({:.2}, max={}) strongly correlates with user-centroid proximity (r={:.3}).",
                tag, skewness, max_nk, centroid_corr
            ));
        } else if skewness > 5.0 {
            conclusions.push(format!(
                "[HIGH EXPOSURE SKEWNESS] [{}]: N_k skewness is elevated ({:.2}, max={}), with modest user-centroid correlation (r={:.3}), suggesting popularity-driven rather than pure geometric hubness.",
                tag, skewness, max_nk, centroid_corr
            ));
        } else {
            conclusions.push(format!(
                "[HEALTHY RETRIEVAL HUBNESS] [{}]: N_k skewness ({:.2}, max={}, centroid r={:.3}) is well-controlled.",
                tag, skewness, max_nk, centroid_corr
            ));
        }

        Ok((m, conclusions))
    }

    // -------------------------------------------------------------------------
    // Suite 3.1b: Stage-2 Contextual Hubness (`contextual_hubness_k_<K>.json`)
    // -------------------------------------------------------------------------

    /// Evaluates Stage-2 GATv2 contextual hubness and oversmoothing diagnostics:
    /// - `ctx_exposure_mean_anisotropy` (global & per `user_tier`): mean user-to-top-K contextual cosine similarity.
    /// - `ctx_hubness_mean_sim`: mean across unique recommended items (`N_k > 0`) of item mean contextual user-item sim `s_bar_m`.
    /// - `ctx_hubness_centroid_corr`: Pearson `r(N_k(m), s_bar_m)` across unique recommended items.
    /// - `ctx_hubness_skewness`: full-catalog population skewness (`bias=True`).
    ///
    /// Outputs: `contextual_hubness_k_<K>.json` and `contextual_hubness_{user,item}_stats_k_<K>_ranker_contextual_k_<K>.parquet`.
    fn evaluate_contextual_hubness(
        stage2: &Stage2Output,
        ctx: &OfflineEvalContext,
    ) -> Result<(serde_json::Map<String, Value>, Vec<String>), Box<dyn Error>> {
        let k = stage2.ranker_top_k;
        let dim = stage2.out_features;
        let tag = format!("ranker_contextual_k_{}", k);
        let n_users = stage2.user_ids.len();

        let unit_users = l2_normalize_matrix(&stage2.user_reprs, dim);
        let unit_cands = l2_normalize_matrix(&stage2.cand_reprs, dim);

        let mut item_counts: FxHashMap<i32, u64> = FxHashMap::default();
        let mut item_sim_sum: FxHashMap<i32, f64> = FxHashMap::default();
        let mut user_anisotropies: Vec<f64> = Vec::with_capacity(n_users);

        for u_idx in 0..n_users {
            let u_vec = &unit_users[u_idx * dim..(u_idx + 1) * dim];
            let m_base = u_idx * k;
            let mut sum_sim = 0.0_f64;
            for slot in 0..k {
                let mid = stage2.movie_ids[m_base + slot];
                let c_offset = (m_base + slot) * dim;
                let c_vec = &unit_cands[c_offset..c_offset + dim];
                let cos = dot_f64(u_vec, c_vec).clamp(-1.0, 1.0);
                sum_sim += cos;
                *item_counts.entry(mid).or_insert(0) += 1;
                *item_sim_sum.entry(mid).or_insert(0.0) += cos;
            }
            user_anisotropies.push(sum_sim / (k.max(1) as f64));
        }

        let mut u_tiers = Vec::with_capacity(n_users);
        let mut user_avg_nks = Vec::with_capacity(n_users);
        let mut tier_nks: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut tier_aniso: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for (u_idx, &uid) in stage2.user_ids.iter().enumerate() {
            let ut = ctx.user_tier_map.get(&uid).copied().unwrap_or(2);
            let m_base = u_idx * k;
            let avg_nk = stage2.movie_ids[m_base..m_base + k]
                .iter()
                .map(|mid| item_counts.get(mid).copied().unwrap_or(0) as f64)
                .sum::<f64>()
                / (k.max(1) as f64);
            u_tiers.push(ut);
            user_avg_nks.push(avg_nk);
            if (0..=2).contains(&ut) {
                tier_nks[ut as usize].push(avg_nk);
                tier_aniso[ut as usize].push(user_anisotropies[u_idx]);
            }
        }

        let mut user_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), &stage2.user_ids),
                Column::new("user_tier".into(), &u_tiers),
                Column::new("avg_slate_nk".into(), &user_avg_nks),
                Column::new("avg_slate_anisotropy".into(), &user_anisotropies),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir
                .join(format!("contextual_hubness_user_stats_k_{}_{}.parquet", k, tag)),
            &mut user_df,
        )?;

        // Full catalog N_k for skewness/max, plus unique recommended items (N_k > 0) for
        // contextual item similarity s_bar_m and Pearson r(N_k(m), s_bar_m)
        let mut catalog_ids: Vec<(i32, i32)> =
            ctx.movie_tier_map.iter().map(|(&m, &t)| (m, t)).collect();
        catalog_ids.sort_unstable_by_key(|&(m, _)| m);

        let mut pq_mids = Vec::with_capacity(catalog_ids.len());
        let mut pq_mtiers = Vec::with_capacity(catalog_ids.len());
        let mut pq_nk_i64 = Vec::with_capacity(catalog_ids.len());
        let mut pq_avg_sim: Vec<Option<f64>> = Vec::with_capacity(catalog_ids.len());

        let mut all_nk_f64 = Vec::with_capacity(catalog_ids.len());
        let mut rec_nk_f64 = Vec::new();
        let mut rec_mean_sim_f64 = Vec::new();

        for &(mid, mt) in &catalog_ids {
            let nk = item_counts.get(&mid).copied().unwrap_or(0);
            pq_mids.push(mid);
            pq_mtiers.push(mt);
            pq_nk_i64.push(nk as i64);
            all_nk_f64.push(nk as f64);

            if nk > 0 {
                let s_bar = item_sim_sum[&mid] / (nk as f64);
                pq_avg_sim.push(Some(s_bar));
                rec_nk_f64.push(nk as f64);
                rec_mean_sim_f64.push(s_bar);
            } else {
                pq_avg_sim.push(None);
            }
        }

        let mut item_df = DataFrame::new(
            pq_mids.len(),
            vec![
                Column::new("movie_id".into(), &pq_mids),
                Column::new("movie_tier".into(), &pq_mtiers),
                Column::new("retrieval_count".into(), &pq_nk_i64),
                Column::new("avg_sim_to_user".into(), &pq_avg_sim),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir
                .join(format!("contextual_hubness_item_stats_k_{}_{}.parquet", k, tag)),
            &mut item_df,
        )?;

        let ctx_skew = calc_population_skewness(&all_nk_f64);
        let ctx_max_nk = pq_nk_i64.iter().copied().max().unwrap_or(0);
        let (ctx_mean_sim, _) = sample_mean_and_std(&rec_mean_sim_f64);
        let ctx_corr = calc_pearson_r(&rec_nk_f64, &rec_mean_sim_f64);
        let (mean_exp_nk, _) = sample_mean_and_std(&user_avg_nks);
        let (mean_aniso, _) = sample_mean_and_std(&user_anisotropies);

        let mut m = serde_json::Map::new();
        m.insert(format!("ctx_hubness_skewness_{}", tag), json!(ctx_skew));
        m.insert(format!("ctx_hubness_max_nk_{}", tag), json!(ctx_max_nk));
        m.insert(format!("ctx_hubness_mean_sim_{}", tag), json!(ctx_mean_sim));
        m.insert(format!("ctx_hubness_centroid_corr_{}", tag), json!(ctx_corr));
        m.insert(format!("ctx_exposure_mean_nk_{}", tag), json!(mean_exp_nk));
        m.insert(format!("ctx_exposure_mean_anisotropy_{}", tag), json!(mean_aniso));

        for t in 0..3 {
            m.insert(
                format!("ctx_exposure_mean_nk_user_tier_{}_{}", t, tag),
                json!(sample_mean_and_std(&tier_nks[t]).0),
            );
            m.insert(
                format!("ctx_exposure_mean_anisotropy_user_tier_{}_{}", t, tag),
                json!(sample_mean_and_std(&tier_aniso[t]).0),
            );
        }

        let mut conclusions = Vec::new();
        if mean_aniso > 0.90 {
            conclusions.push(format!(
                "[SEVERE GATv2 OVERSMOOTHING] Mean user->top-{} contextual cosine anisotropy is {:.4} (> 0.90). Contextual representations have collapsed into a narrow cone.",
                k, mean_aniso
            ));
        } else if mean_aniso > 0.70 {
            conclusions.push(format!(
                "[MODERATE GATv2 ANISOTROPY] Mean user->top-{} contextual cosine anisotropy is {:.4} (0.70-0.90). Monitor GNN depth/attention sharpening.",
                k, mean_aniso
            ));
        } else {
            conclusions.push(format!(
                "[HEALTHY GATv2 EXPRESSIVITY] Mean user->top-{} contextual cosine anisotropy is {:.4} (<= 0.70), preserving rich candidate discrimination.",
                k, mean_aniso
            ));
        }
        conclusions.push(format!(
            "[CONTEXTUAL HUBNESS SUMMARY] N_k skewness={:.2}, max N_k={}, item contextual sim mean={:.4}, r(N_k, sim)={:.3}.",
            ctx_skew, ctx_max_nk, ctx_mean_sim, ctx_corr
        ));

        let payload = json!({
            "metrics": m,
            "automated_conclusions": conclusions,
        });
        write_json_pretty(
            &ctx.summary_dir.join(format!("contextual_hubness_k_{}.json", k)),
            &payload,
        )?;

        Ok((m, conclusions))
    }

    // -------------------------------------------------------------------------
    // Suite 3.2: Rank Agreement & Churn (Stage 1->2 and Stage 2->3)
    // -------------------------------------------------------------------------

    /// Evaluates per-user top-K slate Overlap@K and dense-rank Spearman `rho` over surviving items
    /// between two equal-cutoff slates (`slate_a` -> `slate_b`).
    ///
    /// Edge cases: Deduplicates items in `slate_a`; assigns dense ordinal ranks `1..=m` to surviving items
    /// so gaps from dropped items do not distort Spearman `rho`; emits `Null` when `< 2` items overlap.
    /// Writes `<parquet_filename>` and `<json_filename>` containing cutoff-suffixed keys
    /// `mean_overlap_at_<K>` and `mean_spearman_rho_at_<K>`.
    fn evaluate_rank_agreement(
        slate_a: &SlateData,
        slate_b: &SlateData,
        ctx: &OfflineEvalContext,
        json_filename: &str,
        parquet_filename: &str,
        transition_label: &str,
    ) -> Result<(serde_json::Map<String, Value>, Vec<String>), Box<dyn Error>> {
        assert_eq!(
            slate_a.k, slate_b.k,
            "Rank agreement requires identical cutoffs (got {} vs {})",
            slate_a.k, slate_b.k
        );
        let k = slate_a.k;

        let mut b_pos_by_user: FxHashMap<i32, usize> = FxHashMap::default();
        b_pos_by_user.reserve(slate_b.user_ids.len());
        for (idx, &uid) in slate_b.user_ids.iter().enumerate() {
            b_pos_by_user.insert(uid, idx);
        }

        let mut out_uid = Vec::new();
        let mut out_utier = Vec::new();
        let mut out_overlap = Vec::new();
        let mut out_spearman: Vec<Option<f64>> = Vec::new();
        let mut valid_spearmans = Vec::new();

        let mut rank_b_map: FxHashMap<i32, usize> = FxHashMap::default();
        let mut seen_a: FxHashSet<i32> = FxHashSet::default();
        let mut surviving_pos_b: Vec<usize> = Vec::with_capacity(k);
        let mut dense_ranks_a: Vec<f64> = Vec::with_capacity(k);
        let mut dense_ranks_b: Vec<f64> = Vec::with_capacity(k);

        for (a_idx, &uid) in slate_a.user_ids.iter().enumerate() {
            let Some(&b_idx) = b_pos_by_user.get(&uid) else {
                continue;
            };
            let slice_a = &slate_a.movie_ids[a_idx * k..(a_idx + 1) * k];
            let slice_b = &slate_b.movie_ids[b_idx * k..(b_idx + 1) * k];

            rank_b_map.clear();
            for (pos, &mid) in slice_b.iter().enumerate() {
                rank_b_map.entry(mid).or_insert(pos);
            }

            // Collect surviving items in order of appearance in slice_a (deduplicated)
            seen_a.clear();
            surviving_pos_b.clear();
            for &mid in slice_a {
                if seen_a.insert(mid) {
                    if let Some(&pos_b) = rank_b_map.get(&mid) {
                        surviving_pos_b.push(pos_b);
                    }
                }
            }

            let m_surv = surviving_pos_b.len();
            let overlap = (m_surv as f64) / (k.max(1) as f64);
            assert_in_range("overlap_at_k", overlap, 0.0, 1.0);
            let rho = if m_surv >= 2 {
                // Convert surviving items' positions into dense ordinal ranks 1..=m_surv
                // within both slates so position gaps from dropped items do not distort Spearman rho.
                dense_ranks_a.clear();
                for r in 1..=m_surv {
                    dense_ranks_a.push(r as f64);
                }
                let mut order_b: Vec<usize> = (0..m_surv).collect();
                order_b.sort_unstable_by_key(|&idx| surviving_pos_b[idx]);
                dense_ranks_b.resize(m_surv, 0.0);
                for (ord_rank_0, &surv_idx) in order_b.iter().enumerate() {
                    dense_ranks_b[surv_idx] = (ord_rank_0 + 1) as f64;
                }
                let r = calc_pearson_r(&dense_ranks_a, &dense_ranks_b);
                valid_spearmans.push(r);
                Some(r)
            } else {
                None
            };

            out_uid.push(uid);
            out_utier.push(ctx.user_tier_map.get(&uid).copied().unwrap_or(2));
            out_overlap.push(overlap);
            out_spearman.push(rho);
        }

        let mut pq_df = DataFrame::new(
            out_uid.len(),
            vec![
                Column::new("user_id".into(), &out_uid),
                Column::new("user_tier".into(), &out_utier),
                Column::new("overlap_at_k".into(), &out_overlap),
                Column::new("spearman_rho".into(), &out_spearman),
            ],
        )?;
        write_parquet_df(&ctx.parquet_dir.join(parquet_filename), &mut pq_df)?;

        let (mean_ov, std_ov) = sample_mean_and_std(&out_overlap);
        let (mean_rho, std_rho) = sample_mean_and_std(&valid_spearmans);

        let mut m = serde_json::Map::new();
        m.insert(format!("mean_overlap_at_{}", k), json!(mean_ov));
        m.insert(format!("std_overlap_at_{}", k), json!(std_ov));
        m.insert(format!("mean_spearman_rho_at_{}", k), json!(mean_rho));
        m.insert("std_spearman_rho".to_string(), json!(std_rho));
        m.insert("n_users_evaluated".to_string(), json!(out_uid.len()));
        m.insert("n_users_with_spearman".to_string(), json!(valid_spearmans.len()));

        let mut conclusions = Vec::new();
        if mean_ov > 0.85 && mean_rho > 0.70 {
            conclusions.push(format!(
                "[LOW REORDERING CHURN] ({}): High Overlap@{}={:.1}% and Spearman rho={:.3}; downstream stage largely preserves upstream order.",
                transition_label, k, mean_ov * 100.0, mean_rho
            ));
        } else if mean_ov < 0.35 || mean_rho < 0.15 {
            conclusions.push(format!(
                "[HIGH REORDERING CHURN] ({}): Substantial slate reshuffling (Overlap@{}={:.1}%, Spearman rho={:.3}); verify lift justifies aggressive churn.",
                transition_label, k, mean_ov * 100.0, mean_rho
            ));
        } else {
            conclusions.push(format!(
                "[MODERATE REORDERING CHURN] ({}): Balanced refinement (Overlap@{}={:.1}%, Spearman rho={:.3}).",
                transition_label, k, mean_ov * 100.0, mean_rho
            ));
        }

        let payload = json!({
            "metrics": m,
            "automated_conclusions": conclusions,
        });
        write_json_pretty(&ctx.summary_dir.join(json_filename), &payload)?;

        Ok((m, conclusions))
    }

    // -------------------------------------------------------------------------
    // Suite 3.3: Stage-3 Reranker Diagnostics (`reranker_diagnostics.json`)
    // -------------------------------------------------------------------------

    /// Evaluates Stage-3 Qwen2.5 reranker serving telemetry (`ms_per_query`, `cold_start_fallback_rate`)
    /// and incremental NDCG/MRR lift + Win/Loss/Tie/Net-Win rates vs. Stage 2 for both All and
    /// Reranked-Only (`reranked_indicator == 1`) cohorts.
    ///
    /// Outputs: `reranker_lift_k_<K>.parquet` and `reranker_diagnostics.json`.
    fn evaluate_reranker_diagnostics(
        stage3: &Stage3Output,
        s2_ndcg: &FxHashMap<i32, f64>,
        s2_mrr: &FxHashMap<i32, f64>,
        rr_ndcg: &FxHashMap<i32, f64>,
        rr_mrr: &FxHashMap<i32, f64>,
        ctx: &OfflineEvalContext,
    ) -> Result<(serde_json::Map<String, Value>, Vec<String>), Box<dyn Error>> {
        let k = stage3.eval_top_k;
        let n_eval = stage3.user_ids.len();

        let mut out_uid = Vec::with_capacity(n_eval);
        let mut out_utier = Vec::with_capacity(n_eval);
        let mut out_s2_ndcg = Vec::with_capacity(n_eval);
        let mut out_rr_ndcg = Vec::with_capacity(n_eval);
        let mut out_ndcg_delta = Vec::with_capacity(n_eval);
        let mut out_s2_mrr = Vec::with_capacity(n_eval);
        let mut out_rr_mrr = Vec::with_capacity(n_eval);
        let mut out_mrr_delta = Vec::with_capacity(n_eval);
        let mut out_win = Vec::with_capacity(n_eval);
        let mut out_loss = Vec::with_capacity(n_eval);
        let mut out_ind = Vec::with_capacity(n_eval);

        for (i, &uid) in stage3.user_ids.iter().enumerate() {
            let (Some(&sn), Some(&rn)) = (s2_ndcg.get(&uid), rr_ndcg.get(&uid)) else {
                continue;
            };
            let sm = s2_mrr.get(&uid).copied().unwrap_or(0.0);
            let rm = rr_mrr.get(&uid).copied().unwrap_or(0.0);
            let dn = rn - sn;
            let dm = rm - sm;
            let w = if dn > 1e-9 { 1.0 } else { 0.0 };
            let l = if dn < -1e-9 { 1.0 } else { 0.0 };
            let ind = stage3.reranked_indicators.get(i).copied().unwrap_or(0);

            out_uid.push(uid);
            out_utier.push(ctx.user_tier_map.get(&uid).copied().unwrap_or(2));
            out_s2_ndcg.push(sn);
            out_rr_ndcg.push(rn);
            out_ndcg_delta.push(dn);
            out_s2_mrr.push(sm);
            out_rr_mrr.push(rm);
            out_mrr_delta.push(dm);
            out_win.push(w);
            out_loss.push(l);
            out_ind.push(ind);
        }

        let mut pq_df = DataFrame::new(
            out_uid.len(),
            vec![
                Column::new("user_id".into(), &out_uid),
                Column::new("user_tier".into(), &out_utier),
                Column::new("s2_ndcg".into(), &out_s2_ndcg),
                Column::new("rr_ndcg".into(), &out_rr_ndcg),
                Column::new("ndcg_delta".into(), &out_ndcg_delta),
                Column::new("s2_mrr".into(), &out_s2_mrr),
                Column::new("rr_mrr".into(), &out_rr_mrr),
                Column::new("mrr_delta".into(), &out_mrr_delta),
                Column::new("win".into(), &out_win),
                Column::new("loss".into(), &out_loss),
                Column::new("reranked_indicator".into(), &out_ind),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir.join(format!("reranker_lift_k_{}.parquet", k)),
            &mut pq_df,
        )?;

        let n_all = out_uid.len();
        let rr_indices: Vec<usize> = (0..n_all).filter(|&i| out_ind[i] == 1).collect();
        let n_reranked = rr_indices.len();
        let n_fallback = n_all.saturating_sub(n_reranked);
        let fallback_rate = if n_all > 0 {
            (n_fallback as f64) / (n_all as f64)
        } else {
            0.0
        };
        let ms_per_query = if n_all > 0 {
            stage3.total_inference_ms / (n_all as f64)
        } else {
            0.0
        };

        let summarize_cohort = |idxs: &[usize]| -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
            if idxs.is_empty() {
                return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            }
            let nf = idxs.len() as f64;
            let rr_n = idxs.iter().map(|&i| out_rr_ndcg[i]).sum::<f64>() / nf;
            let s2_n = idxs.iter().map(|&i| out_s2_ndcg[i]).sum::<f64>() / nf;
            let d_n = idxs.iter().map(|&i| out_ndcg_delta[i]).sum::<f64>() / nf;
            let rr_m = idxs.iter().map(|&i| out_rr_mrr[i]).sum::<f64>() / nf;
            let s2_m = idxs.iter().map(|&i| out_s2_mrr[i]).sum::<f64>() / nf;
            let d_m = idxs.iter().map(|&i| out_mrr_delta[i]).sum::<f64>() / nf;
            let wr = idxs.iter().map(|&i| out_win[i]).sum::<f64>() / nf;
            let lr = idxs.iter().map(|&i| out_loss[i]).sum::<f64>() / nf;
            let tr = (1.0 - wr - lr).clamp(0.0, 1.0);
            let nwr = wr - lr;
            (rr_n, s2_n, d_n, rr_m, s2_m, d_m, wr, lr, tr, nwr)
        };

        let all_idx: Vec<usize> = (0..n_all).collect();
        let (a_rr_n, a_s2_n, a_dn, a_rr_m, a_s2_m, a_dm, a_wr, a_lr, a_tr, a_nwr) =
            summarize_cohort(&all_idx);
        let (r_rr_n, r_s2_n, r_dn, r_rr_m, r_s2_m, r_dm, r_wr, r_lr, r_tr, r_nwr) =
            summarize_cohort(&rr_indices);

        let mut m = serde_json::Map::new();
        m.insert("n_users_evaluated".to_string(), json!(n_all));
        m.insert("n_users_reranked".to_string(), json!(n_reranked));
        m.insert("n_users_cold_start_fallback".to_string(), json!(n_fallback));
        m.insert("cold_start_fallback_rate".to_string(), json!(fallback_rate));
        m.insert("reranker_batch_size".to_string(), json!(stage3.batch_size));
        m.insert("total_inference_ms".to_string(), json!(stage3.total_inference_ms));
        m.insert("ms_per_query".to_string(), json!(ms_per_query));

        m.insert(format!("all_rr_ndcg_at_{}", k), json!(a_rr_n));
        m.insert(format!("all_s2_ndcg_at_{}", k), json!(a_s2_n));
        m.insert(format!("all_ndcg_delta_at_{}", k), json!(a_dn));
        m.insert(format!("all_rr_mrr_at_{}", k), json!(a_rr_m));
        m.insert(format!("all_s2_mrr_at_{}", k), json!(a_s2_m));
        m.insert(format!("all_mrr_delta_at_{}", k), json!(a_dm));
        m.insert("all_win_rate_vs_s2".to_string(), json!(a_wr));
        m.insert("all_loss_rate_vs_s2".to_string(), json!(a_lr));
        m.insert("all_tie_rate_vs_s2".to_string(), json!(a_tr));
        m.insert("all_net_win_rate_vs_s2".to_string(), json!(a_nwr));

        m.insert(format!("reranked_only_rr_ndcg_at_{}", k), json!(r_rr_n));
        m.insert(format!("reranked_only_s2_ndcg_at_{}", k), json!(r_s2_n));
        m.insert(format!("reranked_only_ndcg_delta_at_{}", k), json!(r_dn));
        m.insert(format!("reranked_only_rr_mrr_at_{}", k), json!(r_rr_m));
        m.insert(format!("reranked_only_s2_mrr_at_{}", k), json!(r_s2_m));
        m.insert(format!("reranked_only_mrr_delta_at_{}", k), json!(r_dm));
        m.insert("reranked_only_win_rate_vs_s2".to_string(), json!(r_wr));
        m.insert("reranked_only_loss_rate_vs_s2".to_string(), json!(r_lr));
        m.insert("reranked_only_tie_rate_vs_s2".to_string(), json!(r_tr));
        m.insert("reranked_only_net_win_rate_vs_s2".to_string(), json!(r_nwr));

        let mut conclusions = Vec::new();
        if r_dn > 0.005 {
            conclusions.push(format!(
                "[POSITIVE STAGE-3 LIFT] Reranked-Only NDCG@{} improved by {:+.4} ({:.4} -> {:.4}), MRR@{} delta {:+.4}, Net Win Rate {:+.1}% (Win {:.1}% / Loss {:.1}% / Tie {:.1}%).",
                k, r_dn, r_s2_n, r_rr_n, k, r_dm, r_nwr * 100.0, r_wr * 100.0, r_lr * 100.0, r_tr * 100.0
            ));
        } else if r_dn < -0.005 {
            conclusions.push(format!(
                "[STAGE-3 REGRESSION WARNING] Reranked-Only NDCG@{} declined by {:+.4} ({:.4} -> {:.4}), Net Win Rate {:+.1}%.",
                k, r_dn, r_s2_n, r_rr_n, r_nwr * 100.0
            ));
        } else {
            conclusions.push(format!(
                "[STAGE-3 NEUTRAL] Reranked-Only NDCG@{} delta is {:+.4} ({:.4} -> {:.4}), Net Win Rate {:+.1}%.",
                k, r_dn, r_s2_n, r_rr_n, r_nwr * 100.0
            ));
        }
        conclusions.push(format!(
            "[STAGE-3 SERVING TELEMETRY] quantize_mode='{}', batch_size={}, latency={:.2} ms/query, fallback_rate={:.1}% ({}/{}).",
            stage3.quantize_mode, stage3.batch_size, ms_per_query, fallback_rate * 100.0, n_fallback, n_all
        ));

        let payload = json!({
            "quantize_mode": stage3.quantize_mode,
            "metrics": m,
            "automated_conclusions": conclusions,
        });
        write_json_pretty(&ctx.summary_dir.join("reranker_diagnostics.json"), &payload)?;

        Ok((m, conclusions))
    }

    // -------------------------------------------------------------------------
    // Suite 3.4: Cold-Start Movies & Cold-Start Users Simulations
    // -------------------------------------------------------------------------

    fn sample_cold_start_movies(
        pos_test_df: &DataFrame,
        movie_tier_map: &FxHashMap<i32, i32>,
        num_per_tier: usize,
        min_test_positives: usize,
    ) -> Result<Vec<i32>, Box<dyn Error>> {
        let m_s = pos_test_df.column("movie_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let mut counts: FxHashMap<i32, usize> = FxHashMap::default();
        for mid in m_s.i32()?.iter().flatten() {
            *counts.entry(mid).or_insert(0) += 1;
        }

        let mut by_tier: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (mid, c) in counts {
            if c >= min_test_positives {
                if let Some(&t) = movie_tier_map.get(&mid) {
                    if (0..=2).contains(&t) {
                        by_tier[t as usize].push(mid);
                    }
                }
            }
        }

        let mut selected = Vec::new();
        for tier_vec in &mut by_tier {
            tier_vec.sort_by(|&a, &b| knuth_hash_id(a).cmp(&knuth_hash_id(b)).then_with(|| a.cmp(&b)));
            selected.extend(tier_vec.iter().take(num_per_tier).copied());
        }
        Ok(selected)
    }

    fn remap_cold_start_movies_gt(
        pos_test_df: &DataFrame,
        movie_tier_map: &FxHashMap<i32, i32>,
        orig_to_phantom: &FxHashMap<i32, i32>,
    ) -> Result<(DataFrame, FxHashMap<i32, i32>), Box<dyn Error>> {
        let mut new_tier_map = movie_tier_map.clone();
        for (&orig_m, &phantom_m) in orig_to_phantom {
            if let Some(&t) = movie_tier_map.get(&orig_m) {
                new_tier_map.insert(phantom_m, t);
            }
        }

        let u_s = pos_test_df.column("user_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let m_s = pos_test_df.column("movie_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let u_ca = u_s.i32()?;
        let m_ca = m_s.i32()?;

        let mut remapped_u = Vec::with_capacity(pos_test_df.height());
        let mut remapped_m = Vec::with_capacity(pos_test_df.height());
        for (u_opt, m_opt) in u_ca.iter().zip(m_ca.iter()) {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                remapped_u.push(u);
                remapped_m.push(orig_to_phantom.get(&m).copied().unwrap_or(m));
            }
        }
        let remapped_df = DataFrame::new(
            remapped_u.len(),
            vec![
                Column::new("user_id".into(), &remapped_u),
                Column::new("movie_id".into(), &remapped_m),
            ],
        )?;
        assert_join_preserves_height(pos_test_df.height(), remapped_df.height(), "remap_cold_start_movies_gt");
        Ok((remapped_df, new_tier_map))
    }

    /// Deterministically samples up to `target_users` test users (with `>= min_test_positives`
    /// held-out positives) proportionally across `user_tier` 0/1/2 using largest-remainder Knuth-hash
    /// prefix subsampling, returning `(user_ids, min_timestamps)` sorted by `user_id` ascending.
    ///
    /// Edge cases: Filtering at `min_test_positives = 1` prevents starving Light users (Tier 2);
    /// users missing from `user_tier_map` or outside `0..=2` are excluded.
    fn sample_cold_start_users(
        pos_test_df: &DataFrame,
        user_tier_map: &FxHashMap<i32, i32>,
        target_users: usize,
        min_test_positives: usize,
    ) -> Result<(Vec<i32>, Vec<i64>), Box<dyn Error>> {
        let u_s = pos_test_df.column("user_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let ts_s = pos_test_df.column("timestamp")?.as_materialized_series().cast(&DataType::Int64)?;

        let mut stats: FxHashMap<i32, (usize, i64)> = FxHashMap::default();
        for (u_opt, ts_opt) in u_s.i32()?.iter().zip(ts_s.i64()?.iter()) {
            if let (Some(u), Some(ts)) = (u_opt, ts_opt) {
                let e = stats.entry(u).or_insert((0, ts));
                e.0 += 1;
                if ts < e.1 {
                    e.1 = ts;
                }
            }
        }

        let mut eligible: Vec<(i32, i64)> = Vec::new();
        for (uid, (cnt, min_ts)) in stats {
            if cnt >= min_test_positives {
                if let Some(&t) = user_tier_map.get(&uid) {
                    if (0..=2).contains(&t) {
                        eligible.push((uid, min_ts));
                    }
                }
            }
        }
        eligible.sort_unstable_by_key(|&(uid, _)| uid);

        let eligible_uids: Vec<i32> = eligible.iter().map(|&(uid, _)| uid).collect();
        let mut selected_indices = proportional_tier_stratified_prefix_indices(
            &eligible_uids,
            user_tier_map,
            Some(target_users),
        );
        selected_indices.sort_unstable_by_key(|&idx| eligible[idx].0);

        let mut orig_uids = Vec::with_capacity(selected_indices.len());
        let mut first_ts = Vec::with_capacity(selected_indices.len());
        for idx in selected_indices {
            orig_uids.push(eligible[idx].0);
            first_ts.push(eligible[idx].1);
        }
        Ok((orig_uids, first_ts))
    }

    /// Slices cached warm Stage-1 and optional Stage-2 outputs to the exact `orig_user_ids` cohort
    /// (zero extra RPCs) to construct paired `warm_matched_*_cold_start_users` baseline slates.
    ///
    /// Preconditions: Every `uid` in `orig_user_ids` must exist in `stage1.user_ids` (and `stage2.user_ids`
    /// when Stage 2 is active); panics on DbC mismatch.
    fn build_warm_matched_cold_start_user_slates(
        orig_user_ids: &[i32],
        stage1: &Stage1Output,
        stage2: Option<&Stage2Output>,
        ranker_top_k: usize,
        reranker_eval_top_k: Option<usize>,
    ) -> Vec<SlateData> {
        let mut s1_pos_by_uid: FxHashMap<i32, usize> = FxHashMap::default();
        s1_pos_by_uid.reserve(stage1.user_ids.len());
        for (idx, &uid) in stage1.user_ids.iter().enumerate() {
            s1_pos_by_uid.insert(uid, idx);
        }
        let s1_indices: Vec<usize> = orig_user_ids
            .iter()
            .map(|uid| {
                *s1_pos_by_uid.get(uid).unwrap_or_else(|| {
                    panic!(
                        "DbC violation: sampled cold-start user_id {} missing from warm Stage1Output",
                        uid
                    )
                })
            })
            .collect();

        let s1_full = SlateData::from_flat(
            "warm_s1_full_tmp",
            stage1.num_candidates,
            stage1.user_ids.clone(),
            stage1.candidate_ids.clone(),
        );
        let mut slates = Vec::new();
        slates.push(s1_full.subset_users_top_k(
            format!("warm_matched_retrieval_ann_{}_cold_start_users", stage1.num_candidates),
            &s1_indices,
            stage1.num_candidates,
        ));
        if ranker_top_k < stage1.num_candidates {
            slates.push(s1_full.subset_users_top_k(
                format!("warm_matched_retrieval_ann_{}_cold_start_users", ranker_top_k),
                &s1_indices,
                ranker_top_k,
            ));
        }

        if let Some(s2) = stage2 {
            let mut s2_pos_by_uid: FxHashMap<i32, usize> = FxHashMap::default();
            s2_pos_by_uid.reserve(s2.user_ids.len());
            for (idx, &uid) in s2.user_ids.iter().enumerate() {
                s2_pos_by_uid.insert(uid, idx);
            }
            let s2_indices: Vec<usize> = orig_user_ids
                .iter()
                .map(|uid| {
                    *s2_pos_by_uid.get(uid).unwrap_or_else(|| {
                        panic!(
                            "DbC violation: sampled cold-start user_id {} missing from warm Stage2Output",
                            uid
                        )
                    })
                })
                .collect();
            let s2_full = SlateData::from_flat(
                "warm_s2_full_tmp",
                s2.ranker_top_k,
                s2.user_ids.clone(),
                s2.movie_ids.clone(),
            );
            slates.push(s2_full.subset_users_top_k(
                format!("warm_matched_ranker_{}_cold_start_users", s2.ranker_top_k),
                &s2_indices,
                s2.ranker_top_k,
            ));

            if let Some(rr_k) = reranker_eval_top_k {
                if rr_k < s2.ranker_top_k {
                    slates.push(s1_full.subset_users_top_k(
                        format!("warm_matched_retrieval_ann_{}_cold_start_users", rr_k),
                        &s1_indices,
                        rr_k,
                    ));
                    slates.push(s2_full.subset_users_top_k(
                        format!("warm_matched_ranker_{}_cold_start_users", rr_k),
                        &s2_indices,
                        rr_k,
                    ));
                }
            }
        }

        slates
    }

    fn remap_cold_start_users_gt(
        pos_test_df: &DataFrame,
        user_tier_map: &FxHashMap<i32, i32>,
        orig_to_phantom: &FxHashMap<i32, i32>,
    ) -> Result<(DataFrame, FxHashMap<i32, i32>), Box<dyn Error>> {
        let mut new_tier_map = user_tier_map.clone();
        for (&orig_u, &phantom_u) in orig_to_phantom {
            if let Some(&t) = user_tier_map.get(&orig_u) {
                new_tier_map.insert(phantom_u, t);
            }
        }

        let u_s = pos_test_df.column("user_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let m_s = pos_test_df.column("movie_id")?.as_materialized_series().cast(&DataType::Int32)?;

        let mut remapped_u = Vec::with_capacity(pos_test_df.height());
        let mut remapped_m = Vec::with_capacity(pos_test_df.height());
        for (u_opt, m_opt) in u_s.i32()?.iter().zip(m_s.i32()?.iter()) {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                remapped_u.push(orig_to_phantom.get(&u).copied().unwrap_or(u));
                remapped_m.push(m);
            }
        }
        let remapped_df = DataFrame::new(
            remapped_u.len(),
            vec![
                Column::new("user_id".into(), &remapped_u),
                Column::new("movie_id".into(), &remapped_m),
            ],
        )?;
        assert_join_preserves_height(pos_test_df.height(), remapped_df.height(), "remap_cold_start_users_gt");
        Ok((remapped_df, new_tier_map))
    }

    /// Computes a finite unit-norm vector anti-aligned with the `f64`-accumulated warm user centroid
    /// (`-normalize(mean(unit_user_embs))`), falling back to `[1.0, 0.0, ...]` if the centroid vanishes.
    ///
    /// Preconditions: `dim > 0`; used to deactivate warm-twin movie slots in USearch without NaN zero vectors.
    fn compute_anti_aligned_unit_vec(user_ids: &[i32], unit_user_embs: &[f32], dim: usize) -> Vec<f32> {
        assert!(dim > 0, "DbC violation: embedding dimension must be > 0");
        let centroid = compute_unit_centroid_f64(user_ids, unit_user_embs, dim);
        let norm_sq: f64 = centroid.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let anti: Vec<f32> = if norm_sq > 1e-12 {
            let inv = (1.0 / norm_sq.sqrt()) as f32;
            centroid.iter().map(|&v| -v * inv).collect()
        } else {
            let mut fallback = vec![0.0f32; dim];
            fallback[0] = 1.0;
            fallback
        };
        let anti_norm = anti.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!(
            anti.iter().all(|v| v.is_finite()) && (anti_norm - 1.0).abs() < 1e-4,
            "DbC violation: anti-aligned replacement vector must be finite unit-norm (norm={})",
            anti_norm
        );
        anti
    }

    /// Builds a Stage-1 warm-twin-excluded movie embedding catalog by overwriting each sampled
    /// `original_movie_id` slot with `anti_user_vec` and appending OOV `new_movie_embeddings`.
    ///
    /// Preconditions: `anti_user_vec.len() == embed_len`; every `old_id` must fall within catalog bounds.
    fn build_warm_twin_excluded_catalog(
        original_movie_catalog: &[f32],
        min_movie_id: usize,
        embed_len: usize,
        original_movie_ids: &[i32],
        anti_user_vec: &[f32],
        new_movie_embeddings: &[f32],
    ) -> Vec<f32> {
        assert_eq!(
            anti_user_vec.len(),
            embed_len,
            "DbC violation: anti_user_vec len ({}) != embed_len ({})",
            anti_user_vec.len(),
            embed_len
        );
        let orig_catalog_size = original_movie_catalog.len() / embed_len;
        let mut new_movies_catalog =
            Vec::with_capacity(original_movie_catalog.len() + new_movie_embeddings.len());
        new_movies_catalog.extend_from_slice(original_movie_catalog);

        for &old_id in original_movie_ids {
            assert!(
                old_id >= min_movie_id as i32,
                "DbC violation: original_movie_id {} < min_movie_id {}",
                old_id,
                min_movie_id
            );
            let slot = (old_id as usize) - min_movie_id;
            assert!(
                slot < orig_catalog_size,
                "DbC violation: original_movie_id {} (slot {}) out of catalog bounds {}",
                old_id,
                slot,
                orig_catalog_size
            );
            let start = slot * embed_len;
            new_movies_catalog[start..start + embed_len].copy_from_slice(anti_user_vec);
        }

        new_movies_catalog.extend_from_slice(new_movie_embeddings);
        new_movies_catalog
    }

    /// Builds a Stage-2 movie embedding catalog that keeps all `original_movie_catalog` vectors intact
    /// (so warm users' `History -> User` GATv2 edges use authentic historical embeddings) while appending
    /// OOV `new_movie_embeddings` for phantom `User -> Candidate` edges.
    fn build_stage2_cold_start_catalog(
        original_movie_catalog: &[f32],
        new_movie_embeddings: &[f32],
    ) -> Vec<f32> {
        let mut stage2_catalog =
            Vec::with_capacity(original_movie_catalog.len() + new_movie_embeddings.len());
        stage2_catalog.extend_from_slice(original_movie_catalog);
        stage2_catalog.extend_from_slice(new_movie_embeddings);
        stage2_catalog
    }

    /// Filters excluded warm-twin `movie_id`s out of over-fetched Stage-1 ANN rows (`n_users * k_fetch`),
    /// retaining up to `num_candidates` per user and returning `(per_user_rows, deficit_user_indices)`
    /// for any opposite-hemisphere users requiring a pigeonhole-sized retry fetch.
    fn filter_warm_twins_collect_deficits(
        raw_cand_ids: &[i32],
        n_users: usize,
        k_fetch: usize,
        num_candidates: usize,
        excluded_ids: &FxHashSet<i32>,
    ) -> (Vec<Vec<i32>>, Vec<usize>) {
        assert_eq!(
            raw_cand_ids.len(),
            n_users * k_fetch,
            "DbC violation: raw_cand_ids len ({}) != n_users ({}) * k_fetch ({})",
            raw_cand_ids.len(),
            n_users,
            k_fetch
        );
        let mut rows: Vec<Vec<i32>> = Vec::with_capacity(n_users);
        let mut deficit_indices: Vec<usize> = Vec::new();
        for u in 0..n_users {
            let row = &raw_cand_ids[u * k_fetch..(u + 1) * k_fetch];
            let mut kept: Vec<i32> = Vec::with_capacity(num_candidates);
            for &mid in row {
                if !excluded_ids.contains(&mid) {
                    kept.push(mid);
                    if kept.len() == num_candidates {
                        break;
                    }
                }
            }
            if kept.len() < num_candidates {
                deficit_indices.push(u);
            }
            rows.push(kept);
        }
        (rows, deficit_indices)
    }

    fn apply_warm_twin_retry_rows(
        rows: &mut [Vec<i32>],
        deficit_indices: &[usize],
        retry_raw_cand_ids: &[i32],
        k_fetch_retry: usize,
        num_candidates: usize,
        excluded_ids: &FxHashSet<i32>,
    ) {
        let (retry_rows, remaining_deficits) = filter_warm_twins_collect_deficits(
            retry_raw_cand_ids,
            deficit_indices.len(),
            k_fetch_retry,
            num_candidates,
            excluded_ids,
        );
        assert!(
            remaining_deficits.is_empty(),
            "DbC violation: {} deficit users still retained < num_candidates={} after k_fetch_retry={}",
            remaining_deficits.len(),
            num_candidates,
            k_fetch_retry
        );
        for (&orig_u_idx, retry_row) in deficit_indices.iter().zip(retry_rows.into_iter()) {
            rows[orig_u_idx] = retry_row;
        }
    }

    fn finalize_warm_twin_filtered_slates(
        rows: &[Vec<i32>],
        num_candidates: usize,
        excluded_ids: &FxHashSet<i32>,
    ) -> Vec<i32> {
        let mut filtered = Vec::with_capacity(rows.len() * num_candidates);
        for (u, row) in rows.iter().enumerate() {
            assert_eq!(
                row.len(),
                num_candidates,
                "DbC violation: user idx {} retained only {} non-excluded candidates (< num_candidates={})",
                u,
                row.len(),
                num_candidates
            );
            filtered.extend_from_slice(row);
        }
        assert!(
            filtered.iter().all(|mid| !excluded_ids.contains(mid)),
            "DbC violation: excluded warm twin movie_id leaked into cold-start Stage-1 candidates"
        );
        filtered
    }

    fn filter_warm_twins_and_truncate(
        raw_cand_ids: &[i32],
        n_users: usize,
        k_fetch: usize,
        num_candidates: usize,
        excluded_ids: &FxHashSet<i32>,
    ) -> Vec<i32> {
        let (rows, _) = filter_warm_twins_collect_deficits(
            raw_cand_ids,
            n_users,
            k_fetch,
            num_candidates,
            excluded_ids,
        );
        finalize_warm_twin_filtered_slates(&rows, num_candidates, excluded_ids)
    }

    fn filter_pos_df_to_movies(
        pos_df: &DataFrame,
        allowed_movies: &FxHashSet<i32>,
    ) -> Result<DataFrame, Box<dyn Error>> {
        let u_s = pos_df.column("user_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let m_s = pos_df.column("movie_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let mut out_u = Vec::new();
        let mut out_m = Vec::new();
        for (u_opt, m_opt) in u_s.i32()?.iter().zip(m_s.i32()?.iter()) {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                if allowed_movies.contains(&m) {
                    out_u.push(u);
                    out_m.push(m);
                }
            }
        }
        Ok(DataFrame::new(
            out_u.len(),
            vec![
                Column::new("user_id".into(), &out_u),
                Column::new("movie_id".into(), &out_m),
            ],
        )?)
    }

    /// Constructs paired `warm_matched_*_cold_start_movies_only` slates from cached warm Stage-1/2/3
    /// outputs (zero extra RPCs), resolving Stage-3 sub-cohorts by `user_id` lookup.
    ///
    /// Edge cases: Emits `warm_matched_reranker_<K>_cold_start_movies_only` only when 100% of
    /// `cs_s3_user_ids` exist in `stage3.user_ids`, avoiding silent mismatched-cohort baselines.
    #[allow(clippy::too_many_arguments)]
    fn build_warm_matched_cold_start_movie_slates(
        stage1: &Stage1Output,
        stage2: Option<&Stage2Output>,
        stage3: Option<&Stage3Output>,
        ranker_top_k: usize,
        cs_s3_user_ids: Option<&[i32]>,
        cs_s3_eval_top_k: Option<usize>,
    ) -> Vec<SlateData> {
        let num_candidates = stage1.num_candidates;
        let s1_full = SlateData::from_flat(
            format!("warm_matched_retrieval_ann_{}_cold_start_movies_only", num_candidates),
            num_candidates,
            stage1.user_ids.clone(),
            stage1.candidate_ids.clone(),
        );
        let mut slates = vec![s1_full.clone()];
        if ranker_top_k < num_candidates {
            slates.push(s1_full.slice_top_k(
                format!("warm_matched_retrieval_ann_{}_cold_start_movies_only", ranker_top_k),
                ranker_top_k,
            ));
        }

        if let Some(s2) = stage2 {
            let s2_full = SlateData::from_flat(
                format!("warm_matched_ranker_{}_cold_start_movies_only", s2.ranker_top_k),
                s2.ranker_top_k,
                s2.user_ids.clone(),
                s2.movie_ids.clone(),
            );
            slates.push(s2_full.clone());

            if let (Some(rr_k), Some(cs_uids)) = (cs_s3_eval_top_k, cs_s3_user_ids) {
                let mut s1_pos_by_uid: FxHashMap<i32, usize> = FxHashMap::default();
                s1_pos_by_uid.reserve(stage1.user_ids.len());
                for (idx, &uid) in stage1.user_ids.iter().enumerate() {
                    s1_pos_by_uid.insert(uid, idx);
                }
                let mut s2_pos_by_uid: FxHashMap<i32, usize> = FxHashMap::default();
                s2_pos_by_uid.reserve(s2.user_ids.len());
                for (idx, &uid) in s2.user_ids.iter().enumerate() {
                    s2_pos_by_uid.insert(uid, idx);
                }
                let s1_indices: Vec<usize> = cs_uids
                    .iter()
                    .map(|uid| {
                        *s1_pos_by_uid.get(uid).unwrap_or_else(|| {
                            panic!(
                                "DbC violation: cold-start Stage-3 user_id {} missing from warm Stage1Output",
                                uid
                            )
                        })
                    })
                    .collect();
                let s2_indices: Vec<usize> = cs_uids
                    .iter()
                    .map(|uid| {
                        *s2_pos_by_uid.get(uid).unwrap_or_else(|| {
                            panic!(
                                "DbC violation: cold-start Stage-3 user_id {} missing from warm Stage2Output",
                                uid
                            )
                        })
                    })
                    .collect();

                if rr_k < s2.ranker_top_k {
                    slates.push(s1_full.subset_users_top_k(
                        format!("warm_matched_retrieval_ann_{}_cold_start_movies_only", rr_k),
                        &s1_indices,
                        rr_k,
                    ));
                    slates.push(s2_full.subset_users_top_k(
                        format!("warm_matched_ranker_{}_cold_start_movies_only", rr_k),
                        &s2_indices,
                        rr_k,
                    ));
                }
                if let Some(s3) = stage3 {
                    let mut s3_pos_by_uid: FxHashMap<i32, usize> = FxHashMap::default();
                    s3_pos_by_uid.reserve(s3.user_ids.len());
                    for (idx, &uid) in s3.user_ids.iter().enumerate() {
                        s3_pos_by_uid.insert(uid, idx);
                    }
                    let matched_s3_indices: Vec<usize> = cs_uids
                        .iter()
                        .filter_map(|uid| s3_pos_by_uid.get(uid).copied())
                        .collect();
                    if matched_s3_indices.len() == cs_uids.len() {
                        let s3_full = SlateData::from_flat(
                            "warm_s3_tmp",
                            s3.eval_top_k,
                            s3.user_ids.clone(),
                            s3.movie_ids.clone(),
                        );
                        slates.push(s3_full.subset_users_top_k(
                            format!("warm_matched_reranker_{}_cold_start_movies_only", rr_k),
                            &matched_s3_indices,
                            rr_k,
                        ));
                    } else {
                        eprintln!(
                            "[Cold-Start Movies] Skipping warm_matched_reranker_{}_cold_start_movies_only: cold-start Stage-3 cohort ({} users) is not a subset of warm Stage-3 cohort ({} matched); check PTA_RERANKER_COLD_START_MAX_USERS <= PTA_RERANKER_MAX_USERS.",
                            rr_k,
                            cs_uids.len(),
                            matched_s3_indices.len()
                        );
                    }
                }
            }
        }

        slates
    }

    /// Pure offline evaluator for Cold-Start Movies: computes blended (`<slate>_cold_start_movies`),
    /// pure cold-start-items-only (`<slate>_cold_start_movies_only`), and paired warm-matched
    /// (`warm_matched_<slate>_cold_start_movies_only`) metrics using `effective_catalog_size = original`,
    /// writing cold-start Parquets and `stratified_metrics_cold_start_movies.json`.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_and_persist_cold_start_movies(
        ctx: &OfflineEvalContext,
        slates: &[SlateData],
        orig_to_phantom: &FxHashMap<i32, i32>,
        old_movie_id_set: &FxHashSet<i32>,
        new_movie_id_set: &FxHashSet<i32>,
        effective_catalog_size: usize,
        stage1: &Stage1Output,
        stage2: Option<&Stage2Output>,
        stage3: Option<&Stage3Output>,
        ranker_top_k: usize,
        cs_s3_user_ids: Option<&[i32]>,
        cs_s3_eval_top_k: Option<usize>,
    ) -> Result<(serde_json::Map<String, Value>, serde_json::Map<String, Value>), Box<dyn Error>> {
        let (remapped_gt, remapped_movie_tiers) =
            remap_cold_start_movies_gt(&ctx.pos_test_df, &ctx.movie_tier_map, orig_to_phantom)?;
        let cs_only_pos_test_df = filter_pos_df_to_movies(&remapped_gt, new_movie_id_set)?;
        let warm_only_pos_test_df = filter_pos_df_to_movies(&ctx.pos_test_df, old_movie_id_set)?;

        let mut json_map = serde_json::Map::new();
        let mut concl_map = serde_json::Map::new();

        // 1. Blended full-catalog view (`<slate>_cold_start_movies`)
        for slate in slates {
            let pq_path = ctx
                .parquet_dir
                .join(format!("stratified_metrics_top_{}_{}.parquet", slate.k, slate.tag));
            let res = evaluate_stratified_metrics_for_slate(
                slate,
                &remapped_gt,
                &remapped_movie_tiers,
                &ctx.user_tier_map,
                effective_catalog_size,
                Some(&pq_path),
            )?;
            json_map.insert(
                slate.tag.clone(),
                json!({
                    "metrics": res.metrics,
                    "automated_conclusions": res.conclusions,
                }),
            );
            concl_map.insert(slate.tag.clone(), json!(res.conclusions));
        }

        // 2. Pure cold-start-items-only view (`<slate>_cold_start_movies_only`)
        for slate in slates {
            let only_tag = format!("{}_only", slate.tag);
            let only_slate = SlateData::from_flat(
                only_tag.clone(),
                slate.k,
                slate.user_ids.clone(),
                slate.movie_ids.clone(),
            );
            let pq_path = ctx
                .parquet_dir
                .join(format!("stratified_metrics_top_{}_{}.parquet", only_slate.k, only_tag));
            let res = evaluate_stratified_metrics_for_slate(
                &only_slate,
                &cs_only_pos_test_df,
                &remapped_movie_tiers,
                &ctx.user_tier_map,
                effective_catalog_size,
                Some(&pq_path),
            )?;
            json_map.insert(
                only_tag.clone(),
                json!({
                    "metrics": res.metrics,
                    "automated_conclusions": res.conclusions,
                }),
            );
            concl_map.insert(only_tag, json!(res.conclusions));
        }

        // 3. Paired warm-matched pure cold-start-items-only baselines (0 extra RPCs)
        let warm_matched_only_slates = build_warm_matched_cold_start_movie_slates(
            stage1,
            stage2,
            stage3,
            ranker_top_k,
            cs_s3_user_ids,
            cs_s3_eval_top_k,
        );
        for wm_slate in &warm_matched_only_slates {
            let res = evaluate_stratified_metrics_for_slate(
                wm_slate,
                &warm_only_pos_test_df,
                &ctx.movie_tier_map,
                &ctx.user_tier_map,
                effective_catalog_size,
                None,
            )?;
            json_map.insert(
                wm_slate.tag.clone(),
                json!({
                    "metrics": res.metrics,
                    "automated_conclusions": res.conclusions,
                }),
            );
            concl_map.insert(wm_slate.tag.clone(), json!(res.conclusions));
        }

        write_json_pretty(
            &ctx.summary_dir
                .join("stratified_metrics_cold_start_movies.json"),
            &json_map,
        )?;
        Ok((json_map, concl_map))
    }

    /// Pure offline evaluator for Cold-Start Users: computes `<slate>_cold_start_users` metrics
    /// (with per-user Parquets) alongside paired `warm_matched_<slate>_cold_start_users` baselines on
    /// the exact `orig_user_ids` cohort, writing `stratified_metrics_cold_start_users.json`.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_and_persist_cold_start_users(
        ctx: &OfflineEvalContext,
        slates: &[SlateData],
        orig_user_ids: &[i32],
        orig_to_phantom: &FxHashMap<i32, i32>,
        stage1: &Stage1Output,
        stage2: Option<&Stage2Output>,
        ranker_top_k: usize,
        reranker_eval_top_k: Option<usize>,
    ) -> Result<(serde_json::Map<String, Value>, serde_json::Map<String, Value>), Box<dyn Error>> {
        let (remapped_gt, remapped_user_tiers) =
            remap_cold_start_users_gt(&ctx.pos_test_df, &ctx.user_tier_map, orig_to_phantom)?;

        let mut json_map = serde_json::Map::new();
        let mut concl_map = serde_json::Map::new();
        for slate in slates {
            let pq_path = ctx
                .parquet_dir
                .join(format!("stratified_metrics_top_{}_{}.parquet", slate.k, slate.tag));
            let res = evaluate_stratified_metrics_for_slate(
                slate,
                &remapped_gt,
                &ctx.movie_tier_map,
                &remapped_user_tiers,
                ctx.num_catalog_movies,
                Some(&pq_path),
            )?;
            json_map.insert(
                slate.tag.clone(),
                json!({
                    "metrics": res.metrics,
                    "automated_conclusions": res.conclusions,
                }),
            );
            concl_map.insert(slate.tag.clone(), json!(res.conclusions));
        }

        // Paired warm-matched baselines on the exact same `orig_user_ids` cohort (0 extra RPCs)
        let warm_matched_slates = build_warm_matched_cold_start_user_slates(
            orig_user_ids,
            stage1,
            stage2,
            ranker_top_k,
            reranker_eval_top_k,
        );
        for wm_slate in &warm_matched_slates {
            let res = evaluate_stratified_metrics_for_slate(
                wm_slate,
                &ctx.pos_test_df,
                &ctx.movie_tier_map,
                &ctx.user_tier_map,
                ctx.num_catalog_movies,
                None,
            )?;
            json_map.insert(
                wm_slate.tag.clone(),
                json!({
                    "metrics": res.metrics,
                    "automated_conclusions": res.conclusions,
                }),
            );
            concl_map.insert(wm_slate.tag.clone(), json!(res.conclusions));
        }

        write_json_pretty(
            &ctx.summary_dir
                .join("stratified_metrics_cold_start_users.json"),
            &json_map,
        )?;
        Ok((json_map, concl_map))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_cold_start_movies_simulation(
        harness: &TestHarness,
        ctx: &OfflineEvalContext,
        stage1: &Stage1Output,
        unit_stage1_users: &[f32],
        stage2: Option<&Stage2Output>,
        stage3: Option<&Stage3Output>,
        ranker_metadata: &RankerModelMetadata,
        reranker_metadata: Option<&RerankerModelMetadata>,
    ) -> Result<(serde_json::Map<String, Value>, serde_json::Map<String, Value>), Box<dyn Error>> {
        let num_per_tier = 167usize;
        let embed_len = ctx.tower_embed_len;
        let original_movie_catalog: &[f32] = &ctx.movie_catalog_embeddings;
        let min_movie_id = ctx.movie_min_id;
        assert!(
            min_movie_id >= 1,
            "DbC violation: movie_min_id ({}) must be >= 1 to form movie_oov_id = min_movie_id - 1",
            min_movie_id
        );
        let original_catalog_size = original_movie_catalog.len() / embed_len;
        let next_movie_id: i32 = (min_movie_id + original_catalog_size) as i32;
        let movie_oov_id: i32 = (min_movie_id - 1) as i32;
        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;

        let original_movie_ids =
            sample_cold_start_movies(&ctx.pos_test_df, &ctx.movie_tier_map, num_per_tier, 5)?;
        let new_movie_ids: Vec<i32> =
            (next_movie_id..next_movie_id + (original_movie_ids.len() as i32)).collect();

        let mut orig_to_phantom: FxHashMap<i32, i32> = FxHashMap::default();
        let mut phantom_to_real: FxHashMap<i32, i32> = FxHashMap::default();
        let mut old_movie_id_set: FxHashSet<i32> = FxHashSet::default();
        let mut new_movie_id_set: FxHashSet<i32> = FxHashSet::default();
        for (&orig_m, &new_m) in original_movie_ids.iter().zip(new_movie_ids.iter()) {
            orig_to_phantom.insert(orig_m, new_m);
            phantom_to_real.insert(new_m, orig_m);
            old_movie_id_set.insert(orig_m);
            new_movie_id_set.insert(new_m);
        }

        let candidate_ver = Some(VersionChoice::Version(harness.query_version_num));
        let movie_db = MovieDb::new(harness.movies_path.clone())?;
        let request = movie_db
            .get_request(&original_movie_ids, candidate_ver.clone())
            .ok_or_else(|| Status::invalid_argument("Error trying to form MoviesRequest"))?;
        let mut movies_request = request.into_inner();
        movies_request.movie_ids = vec![movie_oov_id; new_movie_ids.len()];

        let client = CandidateModelClient::new(
            harness.candidate_uri.clone(),
            harness.candidate_models_path.clone(),
        )
        .await;
        let new_movie_embeddings: Vec<f32> = client
            .get_movies_embeddings(movies_request, candidate_ver)
            .await
            .map_err(|e| format!("CandidateModelClient cold-start movies failed: {}", e))?;

        // Warm-twin exclusion: overwrite original_movie_ids with finite anti-aligned unit vector,
        // append phantom new_movie_embeddings, over-fetch k_fetch = num_candidates + 32, and filter.
        let anti_user_vec =
            compute_anti_aligned_unit_vec(&stage1.user_ids, unit_stage1_users, embed_len);
        let new_movies_catalog = build_warm_twin_excluded_catalog(
            original_movie_catalog,
            min_movie_id,
            embed_len,
            &original_movie_ids,
            &anti_user_vec,
            &new_movie_embeddings,
        );
        let total_detached_catalog = new_movies_catalog.len() / embed_len;
        let k_fetch = (num_candidates + 32).min(total_detached_catalog);
        let effective_catalog_size = original_catalog_size;

        let new_searcher = Searcher::new_detached(
            &new_movies_catalog,
            embed_len,
            k_fetch,
            min_movie_id,
        )
        .map_err(|e| format!("Searcher::new_detached failed: {}", e))?;

        let user_history = harness.orchestrator._get_user_history();
        let raw_cs_cand_ids = harness
            .orchestrator
            ._get_approx_nearest_neighbors(
                &stage1.user_ids,
                &stage1.timestamps,
                &stage1.user_embeddings,
                &user_history,
                &new_searcher,
                k_fetch,
            )
            .await?
            .into_inner();
        let (mut cs_rows, deficit_indices) = filter_warm_twins_collect_deficits(
            &raw_cs_cand_ids,
            stage1.user_ids.len(),
            k_fetch,
            num_candidates,
            &old_movie_id_set,
        );
        // Pigeonhole-guaranteed fallback for opposite-hemisphere users whose top-k_fetch
        // matched > 32 identical anti-aligned warm twins in inner-product ANN search.
        if !deficit_indices.is_empty() {
            let k_fetch_retry =
                (num_candidates + old_movie_id_set.len()).min(total_detached_catalog);
            let retry_uids: Vec<i32> = deficit_indices.iter().map(|&i| stage1.user_ids[i]).collect();
            let retry_ts: Vec<i64> = deficit_indices.iter().map(|&i| stage1.timestamps[i]).collect();
            let mut retry_embs: Vec<f32> = Vec::with_capacity(deficit_indices.len() * embed_len);
            for &i in &deficit_indices {
                retry_embs.extend_from_slice(
                    &stage1.user_embeddings[i * embed_len..(i + 1) * embed_len],
                );
            }
            let retry_raw = harness
                .orchestrator
                ._get_approx_nearest_neighbors(
                    &retry_uids,
                    &retry_ts,
                    &retry_embs,
                    &user_history,
                    &new_searcher,
                    k_fetch_retry,
                )
                .await?
                .into_inner();
            apply_warm_twin_retry_rows(
                &mut cs_rows,
                &deficit_indices,
                &retry_raw,
                k_fetch_retry,
                num_candidates,
                &old_movie_id_set,
            );
        }
        let cs_cand_ids =
            finalize_warm_twin_filtered_slates(&cs_rows, num_candidates, &old_movie_id_set);

        let cs_s1 = SlateData::from_flat(
            format!("retrieval_ann_{}_cold_start_movies", num_candidates),
            num_candidates,
            stage1.user_ids.clone(),
            cs_cand_ids.clone(),
        );
        let mut slates: Vec<SlateData> = vec![cs_s1.clone()];
        if ranker_top_k < num_candidates {
            slates.push(cs_s1.slice_top_k(
                format!("retrieval_ann_{}_cold_start_movies", ranker_top_k),
                ranker_top_k,
            ));
        }

        let mut cs_s3_user_ids_opt: Option<Vec<i32>> = None;
        let mut cs_s3_eval_top_k_opt: Option<usize> = None;

        if harness.analysis_type.includes_stage2() {
            // Keep original_movie_catalog intact for Stage-2 so warm users' History->User edges
            // read authentic historical movie embeddings rather than `anti_user_vec`, while
            // User->Candidate edges read the appended OOV phantom embeddings (since `cs_cand_ids`
            // already excludes every `original_movie_id`).
            let stage2_catalog =
                build_stage2_cold_start_catalog(original_movie_catalog, &new_movie_embeddings);
            let stage2_searcher = Searcher::new_detached(
                &stage2_catalog,
                embed_len,
                ranker_top_k,
                min_movie_id,
            )
            .map_err(|e| format!("Searcher::new_detached (stage2 clean history) failed: {}", e))?;

            let cs_s2 = run_stage2_batched(
                &harness.orchestrator,
                &stage1.user_ids,
                &stage1.timestamps,
                &stage1.user_embeddings,
                &cs_cand_ids,
                ranker_metadata,
                harness.ranker_version_num,
                &stage2_searcher,
                &user_history,
                false,
            )
            .await?;

            let cs_s2_slate = SlateData::from_flat(
                format!("ranker_{}_cold_start_movies", cs_s2.ranker_top_k),
                cs_s2.ranker_top_k,
                cs_s2.user_ids.clone(),
                cs_s2.movie_ids.clone(),
            );
            slates.push(cs_s2_slate.clone());

            if let Some(rr_meta) = reranker_metadata {
                let cs_cap = resolve_reranker_user_cap(
                    &rr_meta.quantize_mode,
                    harness.reranker_cold_start_max_users_override,
                    true,
                );
                let cs_eval_indices =
                    build_stage3_eval_indices(&cs_s2.user_ids, &ctx.user_tier_map, cs_cap);
                let rr_batch_size = harness
                    .reranker_batch_size_override
                    .unwrap_or(rr_meta.per_device_eval_batch_size)
                    .max(1);
                let cs_s3 = run_stage3_batched(
                    &harness.orchestrator,
                    &cs_eval_indices,
                    &cs_s2,
                    &stage1.timestamps,
                    rr_meta,
                    harness.reranker_version_num,
                    rr_batch_size,
                    Some(&phantom_to_real),
                )
                .await?;

                let rr_k = cs_s3.eval_top_k;
                cs_s3_user_ids_opt = Some(cs_s3.user_ids.clone());
                cs_s3_eval_top_k_opt = Some(rr_k);

                if rr_k < ranker_top_k {
                    slates.push(cs_s1.subset_users_top_k(
                        format!("retrieval_ann_{}_cold_start_movies", rr_k),
                        &cs_s3.eval_user_indices,
                        rr_k,
                    ));
                    slates.push(cs_s2_slate.subset_users_top_k(
                        format!("ranker_{}_cold_start_movies", rr_k),
                        &cs_s3.eval_user_indices,
                        rr_k,
                    ));
                }
                slates.push(SlateData::from_flat(
                    format!("reranker_{}_cold_start_movies", rr_k),
                    rr_k,
                    cs_s3.user_ids,
                    cs_s3.movie_ids,
                ));
            }
        }

        evaluate_and_persist_cold_start_movies(
            ctx,
            &slates,
            &orig_to_phantom,
            &old_movie_id_set,
            &new_movie_id_set,
            effective_catalog_size,
            stage1,
            stage2,
            stage3,
            ranker_top_k,
            cs_s3_user_ids_opt.as_deref(),
            cs_s3_eval_top_k_opt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_cold_start_users_simulation(
        harness: &TestHarness,
        ctx: &OfflineEvalContext,
        stage1: &Stage1Output,
        stage2: Option<&Stage2Output>,
        ranker_metadata: &RankerModelMetadata,
        reranker_metadata: Option<&RerankerModelMetadata>,
    ) -> Result<(serde_json::Map<String, Value>, serde_json::Map<String, Value>), Box<dyn Error>> {
        let target_users = 501usize;
        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;

        let (orig_user_ids, first_timestamps) =
            sample_cold_start_users(&ctx.pos_test_df, &ctx.user_tier_map, target_users, 1)?;
        let id0: i32 = (ctx.num_catalog_users + 1) as i32;
        let new_user_ids: Vec<i32> = (id0..id0 + (orig_user_ids.len() as i32)).collect();

        let mut orig_to_phantom: FxHashMap<i32, i32> = FxHashMap::default();
        for (&orig_u, &new_u) in orig_user_ids.iter().zip(new_user_ids.iter()) {
            orig_to_phantom.insert(orig_u, new_u);
        }

        let mut users_req = harness
            .orchestrator
            .get_users_request(
                &orig_user_ids,
                &first_timestamps,
                Some(harness.query_version_num),
                if harness.analysis_type.includes_stage2() {
                    Some(harness.ranker_version_num)
                } else {
                    None
                },
                if harness.analysis_type.includes_stage3() {
                    Some(harness.reranker_version_num)
                } else {
                    None
                },
                Some(num_candidates as u32),
                None,
                None,
            )
            .await?
            .into_inner();
        users_req.user_ids = vec![0i32; new_user_ids.len()];
        users_req.k = Some(num_candidates as u32);
        users_req.n_users = orig_user_ids.len() as u32;

        let searcher = harness.orchestrator._get_searcher();
        let user_history = harness.orchestrator._get_user_history();
        // Zero Stage-1 history masking: pass phantom `new_user_ids` (empty history in UserHistory),
        // NEVER `orig_user_ids`, so no train+val watch history leaks as an oracle filter.
        let cand_resp = harness
            .orchestrator
            ._approx_nearest_neighbors_impl(
                &users_req,
                Some(&new_user_ids),
                &user_history,
                &searcher,
            )
            .await?
            .into_inner();

        let cs_s1 = SlateData::from_flat(
            format!("retrieval_ann_{}_cold_start_users", num_candidates),
            num_candidates,
            new_user_ids.clone(),
            cand_resp.candidate_ids.clone(),
        );
        let mut slates: Vec<SlateData> = vec![cs_s1.clone()];
        if ranker_top_k < num_candidates {
            slates.push(cs_s1.slice_top_k(
                format!("retrieval_ann_{}_cold_start_users", ranker_top_k),
                ranker_top_k,
            ));
        }

        if harness.analysis_type.includes_stage2() {
            let cs_s2 = run_stage2_batched(
                &harness.orchestrator,
                &new_user_ids,
                &first_timestamps,
                &cand_resp.user_embeddings,
                &cand_resp.candidate_ids,
                ranker_metadata,
                harness.ranker_version_num,
                &searcher,
                &user_history,
                false,
            )
            .await?;

            let cs_s2_slate = SlateData::from_flat(
                format!("ranker_{}_cold_start_users", cs_s2.ranker_top_k),
                cs_s2.ranker_top_k,
                cs_s2.user_ids.clone(),
                cs_s2.movie_ids.clone(),
            );
            slates.push(cs_s2_slate.clone());

            if let Some(rr_meta) = reranker_metadata {
                let all_cs_indices: Vec<usize> = (0..cs_s2.user_ids.len()).collect();
                let rr_batch_size = harness
                    .reranker_batch_size_override
                    .unwrap_or(rr_meta.per_device_eval_batch_size)
                    .max(1);
                let cs_s3 = run_stage3_batched(
                    &harness.orchestrator,
                    &all_cs_indices,
                    &cs_s2,
                    &first_timestamps,
                    rr_meta,
                    harness.reranker_version_num,
                    rr_batch_size,
                    None,
                )
                .await?;

                // DbC invariant: zero-history cold-start users MUST take instant Stage-2 fallback
                assert!(
                    cs_s3.reranked_indicators.iter().all(|&ind| ind == 0),
                    "DbC violation: Cold-start users with empty history must all have reranked_indicator == 0"
                );

                let rr_k = cs_s3.eval_top_k;
                if rr_k < ranker_top_k {
                    slates.push(cs_s1.subset_users_top_k(
                        format!("retrieval_ann_{}_cold_start_users", rr_k),
                        &cs_s3.eval_user_indices,
                        rr_k,
                    ));
                    slates.push(cs_s2_slate.subset_users_top_k(
                        format!("ranker_{}_cold_start_users", rr_k),
                        &cs_s3.eval_user_indices,
                        rr_k,
                    ));
                }
                slates.push(SlateData::from_flat(
                    format!("reranker_{}_cold_start_users", rr_k),
                    rr_k,
                    cs_s3.user_ids,
                    cs_s3.movie_ids,
                ));
            }
        }

        evaluate_and_persist_cold_start_users(
            ctx,
            &slates,
            &orig_user_ids,
            &orig_to_phantom,
            stage1,
            stage2,
            ranker_top_k,
            reranker_metadata.map(|m| m.eval_top_k),
        )
    }

    // -------------------------------------------------------------------------
    // Suite 3.5a: Hypersphere Geometry (Wang & Isola Uniformity, Alignment,
    //             Intrinsic k=20 Movie k-NN Hubness)
    // -------------------------------------------------------------------------

    fn calc_uniformity_and_potentials(unit_embs: &[f32], dim: usize, t_param: f64) -> (f64, Vec<f64>) {
        let n = unit_embs.len() / dim;
        if n <= 1 {
            return (0.0, vec![0.0; n]);
        }
        let denom = (n - 1) as f64;
        let row_means: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vi = &unit_embs[i * dim..(i + 1) * dim];
                let mut sum = 0.0_f64;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let vj = &unit_embs[j * dim..(j + 1) * dim];
                    let cos = dot_f64(vi, vj).clamp(-1.0, 1.0);
                    let dist_sq = (2.0 - 2.0 * cos).max(0.0);
                    sum += (-t_param * dist_sq).exp();
                }
                (sum / denom).max(1e-12)
            })
            .collect();

        let potentials: Vec<f64> = row_means.iter().map(|&r| r.ln()).collect();
        let mean_r = (row_means.iter().sum::<f64>() / (n as f64)).max(1e-12);
        let global_uniformity = mean_r.ln();
        assert_finite("uniformity_global", global_uniformity);
        (global_uniformity, potentials)
    }

    fn calc_intrinsic_knn_hubness(unit_embs: &[f32], dim: usize, k: usize) -> (Vec<i32>, f64, f64, i32) {
        let n = unit_embs.len() / dim;
        if n <= 1 || k == 0 {
            return (vec![0i32; n], 0.0, 0.0, 0);
        }
        let eff_k = k.min(n - 1);
        let neighbor_lists: Vec<Vec<usize>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vi = &unit_embs[i * dim..(i + 1) * dim];
                let mut sims: Vec<(f64, usize)> = Vec::with_capacity(n - 1);
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let vj = &unit_embs[j * dim..(j + 1) * dim];
                    sims.push((dot_f64(vi, vj), j));
                }
                let cmp_desc = |a: &(f64, usize), b: &(f64, usize)| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                };
                if eff_k < sims.len() {
                    sims.select_nth_unstable_by(eff_k - 1, cmp_desc);
                    sims.truncate(eff_k);
                }
                sims.into_iter().map(|(_, idx)| idx).collect()
            })
            .collect();

        let mut counts = vec![0i32; n];
        for nbrs in neighbor_lists {
            for j in nbrs {
                counts[j] += 1;
            }
        }
        let counts_f64: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
        let skew = calc_population_skewness(&counts_f64);
        let antihub_pct =
            (counts.iter().filter(|&&c| c == 0).count() as f64) / (n as f64);
        let max_hub = counts.iter().copied().max().unwrap_or(0);
        assert_in_range("antihub_pct", antihub_pct, 0.0, 1.0);
        (counts, skew, antihub_pct, max_hub)
    }

    /// Evaluates Wang & Isola hypersphere log-uniformity (`t = 2.0`), positive-pair alignment
    /// `E[||u - m||_2^2] in [0, 4]`, and intrinsic `k = 20` movie k-NN hubness (`bias=True` skewness,
    /// anti-hub fraction, max hub count) on `S^(d-1)` for `"twotower"` or `"gatv2"`.
    ///
    /// Edge cases: Gates power-user collapse alerts on both Tier 0 and Tier 2 having `>= 2` users;
    /// evaluates alignment alerts directly on `alignment_global`. Writes `{user,movie}_embedding_hubness_<geo_tag>.parquet`.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_hypersphere_geometry(
        geo_tag: &str,
        user_ids: &[i32],
        unit_user_embs: &[f32],
        movie_ids: &[i32],
        unit_movie_embs: &[f32],
        dim: usize,
        ctx: &OfflineEvalContext,
    ) -> Result<(serde_json::Map<String, Value>, Vec<String>), Box<dyn Error>> {
        let t_param = 2.0_f64;
        let knn_k = 20usize;

        let (global_item_uni, movie_potentials) =
            calc_uniformity_and_potentials(unit_movie_embs, dim, t_param);
        let (movie_k_occ, item_hub_skew, item_antihub_pct, item_max_hub) =
            calc_intrinsic_knn_hubness(unit_movie_embs, dim, knn_k);
        let (global_user_uni, user_potentials) =
            calc_uniformity_and_potentials(unit_user_embs, dim, t_param);

        let mut u_idx_map: FxHashMap<i32, usize> = FxHashMap::default();
        for (i, &uid) in user_ids.iter().enumerate() {
            u_idx_map.insert(uid, i);
        }
        let mut m_idx_map: FxHashMap<i32, usize> = FxHashMap::default();
        for (i, &mid) in movie_ids.iter().enumerate() {
            m_idx_map.insert(mid, i);
        }

        // Positive pair alignment E[||u - m||_2^2] in [0, 4]
        let pos_u_s = ctx.pos_test_df.column("user_id")?.as_materialized_series().cast(&DataType::Int32)?;
        let pos_m_s = ctx.pos_test_df.column("movie_id")?.as_materialized_series().cast(&DataType::Int32)?;

        let mut all_align_dists = Vec::new();
        let mut u_tier_align: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut m_tier_align: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut per_user_align_acc: FxHashMap<i32, (f64, usize)> = FxHashMap::default();
        let mut per_movie_align_acc: FxHashMap<i32, (f64, usize)> = FxHashMap::default();

        for (u_opt, m_opt) in pos_u_s.i32()?.iter().zip(pos_m_s.i32()?.iter()) {
            if let (Some(uid), Some(mid)) = (u_opt, m_opt) {
                if let (Some(&ui), Some(&mi)) = (u_idx_map.get(&uid), m_idx_map.get(&mid)) {
                    let cos = dot_f64(
                        &unit_user_embs[ui * dim..(ui + 1) * dim],
                        &unit_movie_embs[mi * dim..(mi + 1) * dim],
                    )
                    .clamp(-1.0, 1.0);
                    let d2 = (2.0 - 2.0 * cos).clamp(0.0, 4.0);
                    all_align_dists.push(d2);
                    if let Some(&ut) = ctx.user_tier_map.get(&uid) {
                        if (0..=2).contains(&ut) {
                            u_tier_align[ut as usize].push(d2);
                        }
                    }
                    if let Some(&mt) = ctx.movie_tier_map.get(&mid) {
                        if (0..=2).contains(&mt) {
                            m_tier_align[mt as usize].push(d2);
                        }
                    }
                    let ue = per_user_align_acc.entry(uid).or_insert((0.0, 0));
                    ue.0 += d2;
                    ue.1 += 1;
                    let me = per_movie_align_acc.entry(mid).or_insert((0.0, 0));
                    me.0 += d2;
                    me.1 += 1;
                }
            }
        }

        let (alignment_global, _) = sample_mean_and_std(&all_align_dists);
        if !all_align_dists.is_empty() {
            assert_in_range("alignment_global", alignment_global, 0.0, 4.0);
        }

        // Export per-user & per-movie geometry Parquets
        let user_tiers: Vec<i32> = user_ids
            .iter()
            .map(|uid| ctx.user_tier_map.get(uid).copied().unwrap_or(2))
            .collect();
        let user_pos_align_col: Vec<Option<f64>> = user_ids
            .iter()
            .map(|uid| per_user_align_acc.get(uid).map(|&(s, c)| s / (c as f64)))
            .collect();
        let mut user_pq = DataFrame::new(
            user_ids.len(),
            vec![
                Column::new("user_id".into(), user_ids),
                Column::new("user_tier".into(), &user_tiers),
                Column::new("user_uniformity_potential".into(), &user_potentials),
                Column::new("user_pos_alignment".into(), &user_pos_align_col),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir
                .join(format!("user_embedding_hubness_{}.parquet", geo_tag)),
            &mut user_pq,
        )?;

        let movie_tiers: Vec<i32> = movie_ids
            .iter()
            .map(|mid| ctx.movie_tier_map.get(mid).copied().unwrap_or(2))
            .collect();
        let movie_pos_align_col: Vec<Option<f64>> = movie_ids
            .iter()
            .map(|mid| per_movie_align_acc.get(mid).map(|&(s, c)| s / (c as f64)))
            .collect();
        let mut movie_pq = DataFrame::new(
            movie_ids.len(),
            vec![
                Column::new("movie_id".into(), movie_ids),
                Column::new("movie_tier".into(), &movie_tiers),
                Column::new("movie_uniformity_potential".into(), &movie_potentials),
                Column::new("movie_knn_hubness_k20".into(), &movie_k_occ),
                Column::new("movie_pos_alignment".into(), &movie_pos_align_col),
            ],
        )?;
        write_parquet_df(
            &ctx.parquet_dir
                .join(format!("movie_embedding_hubness_{}.parquet", geo_tag)),
            &mut movie_pq,
        )?;

        let mut m = serde_json::Map::new();
        m.insert("uniformity_global_item".to_string(), json!(global_item_uni));
        m.insert("uniformity_global_user".to_string(), json!(global_user_uni));
        m.insert("alignment_global".to_string(), json!(alignment_global));
        m.insert("alignment_n_pairs".to_string(), json!(all_align_dists.len()));
        m.insert("hubness_item_k20_skewness".to_string(), json!(item_hub_skew));
        m.insert("hubness_item_k20_antihub_pct".to_string(), json!(item_antihub_pct));
        m.insert("hubness_item_k20_max_count".to_string(), json!(item_max_hub));

        for mt in 0..3 {
            let mut tier_embs = Vec::new();
            let mut tier_pots = Vec::new();
            let mut tier_occ = Vec::new();
            for (i, &t) in movie_tiers.iter().enumerate() {
                if t == mt as i32 {
                    tier_embs.extend_from_slice(&unit_movie_embs[i * dim..(i + 1) * dim]);
                    tier_pots.push(movie_potentials[i]);
                    tier_occ.push(movie_k_occ[i] as f64);
                }
            }
            let (tier_uni, _) = calc_uniformity_and_potentials(&tier_embs, dim, t_param);
            m.insert(format!("uniformity_movie_tier_{}", mt), json!(tier_uni));
            m.insert(
                format!("movie_potential_mean_tier_{}", mt),
                json!(sample_mean_and_std(&tier_pots).0),
            );
            m.insert(
                format!("hubness_item_k20_mean_movie_tier_{}", mt),
                json!(sample_mean_and_std(&tier_occ).0),
            );
            m.insert(
                format!("alignment_movie_tier_{}", mt),
                json!(sample_mean_and_std(&m_tier_align[mt]).0),
            );
        }

        let mut u_tier_unis = [0.0_f64; 3];
        let mut u_tier_counts = [0usize; 3];
        let mut u_tier_align_means = [0.0_f64; 3];
        for ut in 0..3 {
            let mut tier_embs = Vec::new();
            for (i, &t) in user_tiers.iter().enumerate() {
                if t == ut as i32 {
                    tier_embs.extend_from_slice(&unit_user_embs[i * dim..(i + 1) * dim]);
                    u_tier_counts[ut] += 1;
                }
            }
            let (tier_uni, _) = calc_uniformity_and_potentials(&tier_embs, dim, t_param);
            let align_mean = sample_mean_and_std(&u_tier_align[ut]).0;
            u_tier_unis[ut] = tier_uni;
            u_tier_align_means[ut] = align_mean;
            m.insert(format!("uniformity_user_tier_{}", ut), json!(tier_uni));
            m.insert(format!("alignment_user_tier_{}", ut), json!(align_mean));
        }

        let mut conclusions = Vec::new();
        if global_item_uni > -1.0 {
            conclusions.push(format!(
                "ITEM COLLAPSE WARNING [{}]: Global Item Uniformity is high ({:.2}). Movie embeddings are clumped on S^(d-1).",
                geo_tag, global_item_uni
            ));
        } else if global_item_uni < -2.5 {
            conclusions.push(format!(
                "HEALTHY ITEM DISPERSION [{}]: Global Item Uniformity is excellent ({:.2}).",
                geo_tag, global_item_uni
            ));
        } else {
            conclusions.push(format!(
                "MODERATE ITEM UNIFORMITY [{}]: Global Item Uniformity is {:.2}.",
                geo_tag, global_item_uni
            ));
        }

        if item_hub_skew > 2.0 {
            conclusions.push(format!(
                "HIGH MOVIE HUBNESS WARNING [{}]: Intrinsic k=20 skewness is {:.2} (Anti-hubs: {:.1}%, Max Hub: {}).",
                geo_tag, item_hub_skew, item_antihub_pct * 100.0, item_max_hub
            ));
        } else {
            conclusions.push(format!(
                "LOW MOVIE HUBNESS [{}]: Intrinsic k=20 skewness is well-controlled ({:.2}, Anti-hubs: {:.1}%).",
                geo_tag, item_hub_skew, item_antihub_pct * 100.0
            ));
        }

        if global_user_uni > -2.0 {
            conclusions.push(format!(
                "USER MANIFOLD COLLAPSE WARNING [{}]: Global User Uniformity is high ({:.2}).",
                geo_tag, global_user_uni
            ));
        } else if u_tier_counts[0] >= 2
            && u_tier_counts[2] >= 2
            && u_tier_unis[0] > u_tier_unis[2] + 0.35
        {
            conclusions.push(format!(
                "POWER USER COLLAPSE [{}]: Power users (Tier 0: {:.2}) are notably more clumped than Light users (Tier 2: {:.2}).",
                geo_tag, u_tier_unis[0], u_tier_unis[2]
            ));
        } else {
            conclusions.push(format!(
                "USER GEOMETRY HEALTHY [{}]: Global User Uniformity ({:.2}), Tier 0 ({:.2}), Tier 2 ({:.2}).",
                geo_tag, global_user_uni, u_tier_unis[0], u_tier_unis[2]
            ));
        }

        if !all_align_dists.is_empty() {
            if alignment_global > 1.65 {
                conclusions.push(format!(
                    "WEAK ALIGNMENT WARNING [{}]: Global positive-pair squared distance is {:.2} (> 1.65; random orthogonal = 2.0).",
                    geo_tag, alignment_global
                ));
            } else if alignment_global < 0.70 {
                conclusions.push(format!(
                    "OVERFIT / NARROW CONE WARNING [{}]: Global positive-pair squared distance is unusually tight ({:.2} < 0.70).",
                    geo_tag, alignment_global
                ));
            } else {
                conclusions.push(format!(
                    "HEALTHY MULTI-INTEREST ALIGNMENT [{}]: Global positive-pair squared distance is {:.2} (Tier 0: {:.2}, Tier 1: {:.2}, Tier 2: {:.2}).",
                    geo_tag, alignment_global, u_tier_align_means[0], u_tier_align_means[1], u_tier_align_means[2]
                ));
            }
        }

        Ok((m, conclusions))
    }

    // -------------------------------------------------------------------------
    // Suite 3.5b: Multi-Context Spherical Fidelity & Cross-Modality Geometry
    // -------------------------------------------------------------------------

    struct SphericalFidelityResult {
        metrics: serde_json::Map<String, Value>,
        conclusions: Vec<String>,
        entity_ids: Vec<i32>,
        mean_unit_embs: Vec<f32>,
    }

    /// Computes directional stability across all contextual GATv2 occurrences accumulated per entity:
    /// Mean Resultant Length `R_bar` (mean & P10), spherical variance `1 - R_bar`, Banerjee et al. (2005)
    /// vMF concentration `kappa` (median), geodesic angles (mean, P90, robust MAD), high-fidelity (`R >= 0.90`)
    /// and polysemous (`R < 0.70`) fractions, optional per-tier `mean_resultant_length_<prefix>_<t>` and
    /// `mean_angle_deg_<prefix>_<t>`, plus L2-normalized per-entity mean directions.
    ///
    /// Edge cases & invariance detection: Single-occurrence entities contribute mean directions but are
    /// excluded from multi-occurrence variance averages; when `n_multi_occurrence_entities == 0`
    /// (`R_bar = 1.0`), enforces the single-context invariant `pct_high_fidelity_r_ge_090 = 1.0` and
    /// `pct_context_polysemous_r_lt_070 = 0.0`. Under `context_mode == Some("candidate_subgraph_perturbation")`
    /// with `n_multi > 0`, `mean_angle_deg_avg < 1e-4`, and `R_bar >= 0.999999`, emits
    /// `[CANDIDATE-SUBGRAPH INVARIANT — GATv2 <entity>]` diagnosing unidirectional message passing rather
    /// than generic `[HIGH DIRECTIONAL STABILITY]`. Output `metrics` map is strictly flat numeric (no
    /// `automated_conclusions`).
    fn compute_spherical_fidelity(
        entity_ctx_reprs: &HashMap<i32, Vec<Vec<f32>>>,
        dim: usize,
        entity_label: &str,
        entity_tier_map: Option<&FxHashMap<i32, i32>>,
        tier_key_prefix: Option<&str>,
        context_mode: Option<&str>,
    ) -> SphericalFidelityResult {
        let mut sorted_ids: Vec<i32> = entity_ctx_reprs.keys().copied().collect();
        sorted_ids.sort_unstable();

        let mut out_ids = Vec::with_capacity(sorted_ids.len());
        let mut out_mean_embs = Vec::with_capacity(sorted_ids.len() * dim);

        let mut r_bars = Vec::new();
        let mut sph_vars = Vec::new();
        let mut kappas = Vec::new();
        let mut mean_angles = Vec::new();
        let mut p90_angles = Vec::new();
        let mut mad_angles = Vec::new();
        let mut n_high_fid = 0usize;
        let mut n_polysemous = 0usize;
        let mut tier_r_bars: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut tier_mean_angles: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for uid_or_mid in sorted_ids {
            let occurrences = &entity_ctx_reprs[&uid_or_mid];
            if occurrences.is_empty() {
                continue;
            }
            let mut unit_vecs: Vec<Vec<f64>> = Vec::with_capacity(occurrences.len());
            let mut resultant = vec![0.0_f64; dim];
            for raw in occurrences {
                if raw.len() != dim {
                    continue;
                }
                let norm = raw.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                if norm <= 1e-12 {
                    continue;
                }
                let uv: Vec<f64> = raw.iter().map(|&v| (v as f64) / norm).collect();
                for (r, &u) in resultant.iter_mut().zip(uv.iter()) {
                    *r += u;
                }
                unit_vecs.push(uv);
            }
            let m_occ = unit_vecs.len();
            if m_occ == 0 {
                continue;
            }

            let res_norm = resultant.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let mean_dir: Vec<f64> = if res_norm > 1e-12 {
                resultant.iter().map(|&v| v / res_norm).collect()
            } else {
                unit_vecs[0].clone()
            };

            out_ids.push(uid_or_mid);
            for &v in &mean_dir {
                out_mean_embs.push(v as f32);
            }

            if m_occ >= 2 {
                let r_bar = (res_norm / (m_occ as f64)).clamp(0.0, 1.0);
                let sph_var = (1.0 - r_bar).clamp(0.0, 1.0);
                // Banerjee et al. (2005) vMF concentration approximation
                let r_safe = r_bar.min(0.999999);
                let d_f = dim as f64;
                let kappa = (r_safe * (d_f - r_safe * r_safe)) / (1.0 - r_safe * r_safe);

                let mut angles_deg: Vec<f64> = unit_vecs
                    .iter()
                    .map(|uv| {
                        let dot: f64 = uv.iter().zip(mean_dir.iter()).map(|(&a, &b)| a * b).sum();
                        dot.clamp(-1.0, 1.0).acos().to_degrees()
                    })
                    .collect();
                angles_deg.sort_by(|a, b| a.total_cmp(b));
                let mean_ang = angles_deg.iter().sum::<f64>() / (m_occ as f64);
                let p90_ang = percentile_sorted(&angles_deg, 0.90);
                let med_ang = percentile_sorted(&angles_deg, 0.50);
                let mut abs_devs: Vec<f64> =
                    angles_deg.iter().map(|&a| (a - med_ang).abs()).collect();
                abs_devs.sort_by(|a, b| a.total_cmp(b));
                let mad_ang = 1.4826 * percentile_sorted(&abs_devs, 0.50);

                r_bars.push(r_bar);
                sph_vars.push(sph_var);
                kappas.push(kappa);
                mean_angles.push(mean_ang);
                p90_angles.push(p90_ang);
                mad_angles.push(mad_ang);
                if r_bar >= 0.90 {
                    n_high_fid += 1;
                }
                if r_bar < 0.70 {
                    n_polysemous += 1;
                }
                if let Some(tmap) = entity_tier_map {
                    if let Some(&t) = tmap.get(&uid_or_mid) {
                        if (0..=2).contains(&t) {
                            tier_r_bars[t as usize].push(r_bar);
                            tier_mean_angles[t as usize].push(mean_ang);
                        }
                    }
                }
            }
        }

        let n_multi = r_bars.len();
        let mut r_bars_sorted = r_bars.clone();
        r_bars_sorted.sort_by(|a, b| a.total_cmp(b));
        let mut kappas_sorted = kappas.clone();
        kappas_sorted.sort_by(|a, b| a.total_cmp(b));

        let r_avg = if n_multi > 0 { sample_mean_and_std(&r_bars).0 } else { 1.0 };
        let r_p10 = if n_multi > 0 { percentile_sorted(&r_bars_sorted, 0.10) } else { 1.0 };
        let sph_var_avg = if n_multi > 0 { sample_mean_and_std(&sph_vars).0 } else { 0.0 };
        let kappa_med = if n_multi > 0 { percentile_sorted(&kappas_sorted, 0.50) } else { 0.0 };
        let mean_ang_avg = sample_mean_and_std(&mean_angles).0;
        let p90_ang_avg = sample_mean_and_std(&p90_angles).0;
        let mad_ang_avg = sample_mean_and_std(&mad_angles).0;
        // Single-context edge-case invariant: when n_multi == 0 and R_bar defaults to 1.0,
        // pct_high_fidelity_r_ge_090 MUST be 1.0 and pct_context_polysemous_r_lt_070 MUST be 0.0.
        let pct_high = if n_multi > 0 {
            (n_high_fid as f64) / (n_multi as f64)
        } else {
            1.0
        };
        let pct_poly = if n_multi > 0 {
            (n_polysemous as f64) / (n_multi as f64)
        } else {
            0.0
        };

        // Pure numeric map ONLY (do NOT embed automated_conclusions inside this map)
        let mut m = serde_json::Map::new();
        m.insert("n_unique_entities".to_string(), json!(out_ids.len()));
        m.insert("n_multi_occurrence_entities".to_string(), json!(n_multi));
        m.insert("mean_resultant_length_avg".to_string(), json!(r_avg));
        m.insert("mean_resultant_length_p10".to_string(), json!(r_p10));
        m.insert("spherical_variance_avg".to_string(), json!(sph_var_avg));
        m.insert("vmf_kappa_median".to_string(), json!(kappa_med));
        m.insert("mean_angle_deg_avg".to_string(), json!(mean_ang_avg));
        m.insert("p90_angle_deg_avg".to_string(), json!(p90_ang_avg));
        m.insert("robust_mad_angle_deg_avg".to_string(), json!(mad_ang_avg));
        m.insert("pct_high_fidelity_r_ge_090".to_string(), json!(pct_high));
        m.insert("pct_context_polysemous_r_lt_070".to_string(), json!(pct_poly));

        if let (Some(_), Some(prefix)) = (entity_tier_map, tier_key_prefix) {
            for t in 0..3 {
                let t_r = if !tier_r_bars[t].is_empty() {
                    sample_mean_and_std(&tier_r_bars[t]).0
                } else {
                    1.0
                };
                let t_ang = if !tier_mean_angles[t].is_empty() {
                    sample_mean_and_std(&tier_mean_angles[t]).0
                } else {
                    0.0
                };
                m.insert(format!("mean_resultant_length_{}_{}", prefix, t), json!(t_r));
                m.insert(format!("mean_angle_deg_{}_{}", prefix, t), json!(t_ang));
            }
        }

        let mut conclusions = Vec::new();
        if n_multi == 0 {
            conclusions.push(format!(
                "[GATv2 {} SPHERICAL FIDELITY] Single-occurrence cohort (n_unique={}, n_multi=0); directional variance requires >= 2 contextual occurrences per entity.",
                entity_label, out_ids.len()
            ));
        } else if context_mode == Some("candidate_subgraph_perturbation")
            && mean_ang_avg < 1e-4
            && r_avg >= 0.999999
        {
            conclusions.push(format!(
                "[CANDIDATE-SUBGRAPH INVARIANT — GATv2 {}] Mean R_bar={:.6}, mean angle={:.6} deg (< 1e-4 deg) across perturbed candidate subgraphs (n_multi={}): unidirectional message passing (History -> User, User -> Candidate — candidate pools do not attend back to the user node; testing user-side contextual adaptability requires sub-history slicing).",
                entity_label, r_avg, mean_ang_avg, n_multi
            ));
        } else if r_avg >= 0.90 {
            conclusions.push(format!(
                "[HIGH DIRECTIONAL STABILITY — GATv2 {}] Mean R_bar={:.4} (P10={:.4}, median vMF kappa={:.1}, mean angle={:.1} deg, high-fidelity={:.1}%).",
                entity_label, r_avg, r_p10, kappa_med, mean_ang_avg, pct_high * 100.0
            ));
        } else if r_avg >= 0.75 {
            conclusions.push(format!(
                "[CONTEXTUAL ADAPTATION — GATv2 {}] Mean R_bar={:.4} (P10={:.4}, median vMF kappa={:.1}, mean angle={:.1} deg, polysemous={:.1}%).",
                entity_label, r_avg, r_p10, kappa_med, mean_ang_avg, pct_poly * 100.0
            ));
        } else {
            conclusions.push(format!(
                "[POLYSEMOUS / VOLATILE REPRESENTATIONS — GATv2 {}] Mean R_bar={:.4} (< 0.75; P10={:.4}, polysemous={:.1}%).",
                entity_label, r_avg, r_p10, pct_poly * 100.0
            ));
        }

        SphericalFidelityResult {
            metrics: m,
            conclusions,
            entity_ids: out_ids,
            mean_unit_embs: out_mean_embs,
        }
    }

    /// Builds deterministic Context-2 (Torso/Tail Hybrid: `num_candidates / 2` Warm ANN + Knuth-sampled
    /// `movie_tier in {1, 2}`) and Context-3 (Uniform Catalog: `num_candidates` Knuth-sampled catalog items)
    /// candidate subgraphs per warm user for 3-context GATv2 user spherical fidelity perturbation.
    ///
    /// Preconditions: Deduplicated `catalog_movie_ids.len() >= num_candidates`; falls back to remaining
    /// catalog items if Torso/Tail pool has fewer unique items than needed on small synthetic catalogs.
    fn build_candidate_subgraph_perturbations(
        user_ids: &[i32],
        warm_cand_ids: &[i32],
        num_candidates: usize,
        catalog_movie_ids: &[i32],
        movie_tier_map: &FxHashMap<i32, i32>,
    ) -> (Vec<i32>, Vec<i32>) {
        let n_users = user_ids.len();
        assert_eq!(
            warm_cand_ids.len(),
            n_users * num_candidates,
            "DbC violation: warm_cand_ids len ({}) != n_users ({}) * num_candidates ({})",
            warm_cand_ids.len(),
            n_users,
            num_candidates
        );
        let mut all_pool: Vec<i32> = catalog_movie_ids.to_vec();
        all_pool.sort_unstable();
        all_pool.dedup();
        assert!(
            all_pool.len() >= num_candidates,
            "DbC violation: catalog size ({}) must be >= num_candidates ({}) for candidate-subgraph perturbation",
            all_pool.len(),
            num_candidates
        );
        all_pool.sort_by(|&a, &b| knuth_hash_id(a).cmp(&knuth_hash_id(b)).then_with(|| a.cmp(&b)));

        let mut torso_tail_pool: Vec<i32> = all_pool
            .iter()
            .copied()
            .filter(|mid| matches!(movie_tier_map.get(mid).copied(), Some(1 | 2)))
            .collect();
        torso_tail_pool
            .sort_by(|&a, &b| knuth_hash_id(a).cmp(&knuth_hash_id(b)).then_with(|| a.cmp(&b)));

        let half = num_candidates / 2;
        let mut ctx2_cands = Vec::with_capacity(n_users * num_candidates);
        let mut ctx3_cands = Vec::with_capacity(n_users * num_candidates);
        let mut seen: FxHashSet<i32> = FxHashSet::default();

        for (u_idx, &uid) in user_ids.iter().enumerate() {
            // Context 2: Diverse / Torso-Tail Hybrid (first `half` warm ANN + remaining Knuth-sampled Torso/Tail)
            seen.clear();
            let warm_row = &warm_cand_ids[u_idx * num_candidates..(u_idx + 1) * num_candidates];
            let mut count2 = 0usize;
            for &mid in warm_row.iter().take(half) {
                if seen.insert(mid) {
                    ctx2_cands.push(mid);
                    count2 += 1;
                }
            }
            if !torso_tail_pool.is_empty() && count2 < num_candidates {
                let start = (knuth_hash_id(uid) as usize) % torso_tail_pool.len();
                for offset in 0..torso_tail_pool.len() {
                    if count2 == num_candidates {
                        break;
                    }
                    let mid = torso_tail_pool[(start + offset) % torso_tail_pool.len()];
                    if seen.insert(mid) {
                        ctx2_cands.push(mid);
                        count2 += 1;
                    }
                }
            }
            if count2 < num_candidates {
                let start = (knuth_hash_id(uid) as usize) % all_pool.len();
                for offset in 0..all_pool.len() {
                    if count2 == num_candidates {
                        break;
                    }
                    let mid = all_pool[(start + offset) % all_pool.len()];
                    if seen.insert(mid) {
                        ctx2_cands.push(mid);
                        count2 += 1;
                    }
                }
            }
            assert_eq!(count2, num_candidates, "Context 2 hybrid subgraph must have exact num_candidates items");

            // Context 3: Uniform Random Catalog (`num_candidates` Knuth-sampled unique catalog movies)
            let start3 = (knuth_hash_id(uid.wrapping_add(1_000_003)) as usize) % all_pool.len();
            for offset in 0..num_candidates {
                ctx3_cands.push(all_pool[(start3 + offset) % all_pool.len()]);
            }
        }

        (ctx2_cands, ctx3_cands)
    }

    fn stack_user_context_reprs(
        user_ids: &[i32],
        ctx_user_repr_slices: &[&[f32]],
        out_features: usize,
    ) -> HashMap<i32, Vec<Vec<f32>>> {
        let n_users = user_ids.len();
        let mut out: HashMap<i32, Vec<Vec<f32>>> = HashMap::with_capacity(n_users);
        for &reprs in ctx_user_repr_slices {
            assert_eq!(
                reprs.len(),
                n_users * out_features,
                "DbC violation: context user_reprs len ({}) != n_users ({}) * out_features ({})",
                reprs.len(),
                n_users,
                out_features
            );
            for (u_idx, &uid) in user_ids.iter().enumerate() {
                let start = u_idx * out_features;
                out.entry(uid)
                    .or_default()
                    .push(reprs[start..start + out_features].to_vec());
            }
        }
        out
    }

    /// Computes cross-modality geometry on `S^(d-1)` between unit user and movie embeddings:
    /// Modality Centroid Gap `||u_bar - m_bar||_2 in [0, 2]` (`f64`-accumulated) and mean User->Top1 /
    /// User->Top15 movie cosine similarities.
    fn compute_cross_modality_geometry(
        unit_users: &[f32],
        unit_movies: &[f32],
        dim: usize,
    ) -> serde_json::Map<String, Value> {
        let n_u = unit_users.len() / dim;
        let n_m = unit_movies.len() / dim;
        if n_u == 0 || n_m == 0 {
            let mut m = serde_json::Map::new();
            m.insert("modality_gap_l2".to_string(), json!(0.0));
            m.insert("user_top1_movie_sim".to_string(), json!(0.0));
            m.insert("user_top15_movie_sim".to_string(), json!(0.0));
            m.insert("n_users".to_string(), json!(n_u));
            m.insert("n_movies".to_string(), json!(n_m));
            return m;
        }

        let mut u_bar = vec![0.0_f64; dim];
        for row in unit_users.chunks_exact(dim) {
            for (a, &v) in u_bar.iter_mut().zip(row.iter()) {
                *a += v as f64;
            }
        }
        for a in &mut u_bar {
            *a /= n_u as f64;
        }

        let mut m_bar = vec![0.0_f64; dim];
        for row in unit_movies.chunks_exact(dim) {
            for (a, &v) in m_bar.iter_mut().zip(row.iter()) {
                *a += v as f64;
            }
        }
        for a in &mut m_bar {
            *a /= n_m as f64;
        }

        let gap_l2 = u_bar
            .iter()
            .zip(m_bar.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        assert_in_range("modality_gap_l2", gap_l2, 0.0, 2.0);

        let top_k_cross = 15usize.min(n_m);
        let top_pairs: Vec<(f64, f64)> = (0..n_u)
            .into_par_iter()
            .map(|i| {
                let u_vec = &unit_users[i * dim..(i + 1) * dim];
                let mut sims: Vec<f64> = Vec::with_capacity(n_m);
                for j in 0..n_m {
                    let m_vec = &unit_movies[j * dim..(j + 1) * dim];
                    sims.push(dot_f64(u_vec, m_vec).clamp(-1.0, 1.0));
                }
                if top_k_cross < sims.len() {
                    sims.select_nth_unstable_by(top_k_cross - 1, |a, b| b.total_cmp(a));
                    sims.truncate(top_k_cross);
                }
                let top1 = sims.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let top15 = sims.iter().sum::<f64>() / (sims.len() as f64);
                (top1, top15)
            })
            .collect();

        let top1_mean = top_pairs.iter().map(|&(t1, _)| t1).sum::<f64>() / (n_u as f64);
        let top15_mean = top_pairs.iter().map(|&(_, t15)| t15).sum::<f64>() / (n_u as f64);

        let mut out = serde_json::Map::new();
        out.insert("modality_gap_l2".to_string(), json!(gap_l2));
        out.insert("user_top1_movie_sim".to_string(), json!(top1_mean));
        out.insert("user_top15_movie_sim".to_string(), json!(top15_mean));
        out.insert("n_users".to_string(), json!(n_u));
        out.insert("n_movies".to_string(), json!(n_m));
        out
    }

    // -------------------------------------------------------------------------
    // Suite 3.5c: Pure-Rust Cosine UMAP, Cosine t-SNE & 8-PNG Diagnostic Suite
    // -------------------------------------------------------------------------

    fn pca_2d_init(unit_embs: &[f32], dim: usize) -> Vec<[f64; 2]> {
        let n = unit_embs.len() / dim;
        if n == 0 {
            return Vec::new();
        }
        if n == 1 || dim == 0 {
            return vec![[0.0, 0.0]; n];
        }

        // Center data in f64
        let mut mean = vec![0.0_f64; dim];
        for row in unit_embs.chunks_exact(dim) {
            for (m, &v) in mean.iter_mut().zip(row.iter()) {
                *m += v as f64;
            }
        }
        for m in &mut mean {
            *m /= n as f64;
        }

        // Covariance matrix C = X^T X / n (dim x dim; dim is small: 16..128)
        let mut cov = vec![0.0_f64; dim * dim];
        for row in unit_embs.chunks_exact(dim) {
            for a in 0..dim {
                let da = (row[a] as f64) - mean[a];
                for b in a..dim {
                    let db = (row[b] as f64) - mean[b];
                    cov[a * dim + b] += da * db;
                }
            }
        }
        let inv_n = 1.0 / (n as f64);
        for a in 0..dim {
            for b in a..dim {
                let val = cov[a * dim + b] * inv_n;
                cov[a * dim + b] = val;
                cov[b * dim + a] = val;
            }
        }

        // Deterministic power iteration for top-2 eigenvectors
        let power_iter = |mat: &[f64], seed_shift: usize, orth: Option<&[f64]>| -> Vec<f64> {
            let mut v: Vec<f64> = (0..dim)
                .map(|i| (((i + seed_shift) * 37 + 13) % 101) as f64 / 101.0 - 0.5)
                .collect();
            for _ in 0..30 {
                let mut next = vec![0.0_f64; dim];
                for a in 0..dim {
                    let mut s = 0.0_f64;
                    for b in 0..dim {
                        s += mat[a * dim + b] * v[b];
                    }
                    next[a] = s;
                }
                if let Some(o) = orth {
                    let proj: f64 = next.iter().zip(o.iter()).map(|(&a, &b)| a * b).sum();
                    for (x, &ox) in next.iter_mut().zip(o.iter()) {
                        *x -= proj * ox;
                    }
                }
                let norm = next.iter().map(|&x| x * x).sum::<f64>().sqrt();
                if norm <= 1e-12 {
                    break;
                }
                for x in &mut next {
                    *x /= norm;
                }
                v = next;
            }
            v
        };

        let pc1 = power_iter(&cov, 1, None);
        let pc2 = if dim >= 2 {
            power_iter(&cov, 7, Some(&pc1))
        } else {
            vec![0.0; dim]
        };

        let mut coords = Vec::with_capacity(n);
        let mut rng = SplitMix64::new(1337);
        for row in unit_embs.chunks_exact(dim) {
            let mut c0 = 0.0_f64;
            let mut c1 = 0.0_f64;
            for d in 0..dim {
                let centered = (row[d] as f64) - mean[d];
                c0 += centered * pc1[d];
                c1 += centered * pc2[d];
            }
            let j0 = ((rng.next_u64() as f64) / (u64::MAX as f64) - 0.5) * 1e-3;
            let j1 = ((rng.next_u64() as f64) / (u64::MAX as f64) - 0.5) * 1e-3;
            coords.push([c0 * 10.0 + j0, c1 * 10.0 + j1]);
        }
        coords
    }

    /// Pure-Rust deterministic Cosine UMAP 2D projection on unit-normalized embeddings.
    ///
    /// Uses exact cosine k-NN with smooth binary-search sigmas, fuzzy simplicial set symmetrization,
    /// deterministic PCA initialization, and symmetric edge-weighted negative-sampling repulsion on
    /// both endpoints (`0.5 * alpha * w` each) so weak edges do not over-disperse clusters.
    fn cosine_umap_2d(
        unit_embs: &[f32],
        dim: usize,
        n_neighbors: usize,
        n_epochs: usize,
        seed: u64,
    ) -> Vec<[f64; 2]> {
        let n = unit_embs.len() / dim;
        if n <= 2 {
            return pca_2d_init(unit_embs, dim);
        }
        let k = n_neighbors.min(n - 1).max(2);
        let target = (k as f64).log2();

        // 1. Exact cosine k-NN + smooth k-NN sigma binary search (Rayon parallel)
        let directed_edges: Vec<Vec<(usize, f64)>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vi = &unit_embs[i * dim..(i + 1) * dim];
                let mut dists: Vec<(f64, usize)> = Vec::with_capacity(n - 1);
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let vj = &unit_embs[j * dim..(j + 1) * dim];
                    let d = (1.0 - dot_f64(vi, vj).clamp(-1.0, 1.0)).max(0.0);
                    dists.push((d, j));
                }
                let cmp_asc = |a: &(f64, usize), b: &(f64, usize)| {
                    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                };
                if k < dists.len() {
                    dists.select_nth_unstable_by(k - 1, cmp_asc);
                    dists.truncate(k);
                }
                dists.sort_unstable_by(cmp_asc);

                let rho = dists[0].0;
                let mut lo = 1e-6_f64;
                let mut hi = 100.0_f64;
                let mut sigma = 1.0_f64;
                for _ in 0..32 {
                    sigma = 0.5 * (lo + hi);
                    let sum: f64 = dists
                        .iter()
                        .map(|&(d, _)| {
                            if d <= rho {
                                1.0
                            } else {
                                (-(d - rho) / sigma).exp()
                            }
                        })
                        .sum();
                    if (sum - target).abs() < 1e-5 {
                        break;
                    }
                    if sum > target {
                        hi = sigma;
                    } else {
                        lo = sigma;
                    }
                }
                dists
                    .into_iter()
                    .map(|(d, j)| {
                        let w = if d <= rho {
                            1.0
                        } else {
                            (-(d - rho) / sigma).exp()
                        };
                        (j, w)
                    })
                    .collect()
            })
            .collect();

        // 2. Fuzzy simplicial set symmetrization: w_ij = p_ij + p_ji - p_ij * p_ji
        let mut sym_map: HashMap<(usize, usize), f64> = HashMap::with_capacity(n * k);
        for (i, nbrs) in directed_edges.into_iter().enumerate() {
            for (j, p_ij) in nbrs {
                let key = if i < j { (i, j) } else { (j, i) };
                sym_map
                    .entry(key)
                    .and_modify(|w| *w = *w + p_ij - (*w) * p_ij)
                    .or_insert(p_ij);
            }
        }
        let mut edges: Vec<(usize, usize, f64)> = sym_map
            .into_iter()
            .map(|((i, j), w)| (i, j, w))
            .collect();
        edges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // 3. Deterministic PCA init + edge-weighted SGD (both attraction & repulsion scaled by w)
        let mut y = pca_2d_init(unit_embs, dim);
        let a_param = 1.5769_f64;
        let b_param = 0.8951_f64;
        let n_neg = 5usize;
        let mut rng = SplitMix64::new(seed);

        for epoch in 0..n_epochs {
            let alpha = 1.0 * (1.0 - (epoch as f64) / (n_epochs.max(1) as f64));
            if alpha <= 1e-4 {
                break;
            }
            for &(i, j, w) in &edges {
                if w <= 1e-6 {
                    continue;
                }
                let dx = y[i][0] - y[j][0];
                let dy = y[i][1] - y[j][1];
                let dist_sq = (dx * dx + dy * dy).max(1e-6);
                let grad_coeff =
                    (-2.0 * a_param * b_param * dist_sq.powf(b_param - 1.0)) / (1.0 + a_param * dist_sq.powf(b_param));
                let gx = (grad_coeff * dx).clamp(-4.0, 4.0) * alpha * w;
                let gy = (grad_coeff * dy).clamp(-4.0, 4.0) * alpha * w;
                y[i][0] += gx;
                y[i][1] += gy;
                y[j][0] -= gx;
                y[j][1] -= gy;

                // Symmetric negative-sampling repulsion on BOTH endpoints `i` and `j`,
                // scaled proportionally to edge weight `w` so weak edges never over-disperse
                // clusters and high-index nodes (e.g., movies in joint UMAP) receive equal repulsion.
                let half_step = 0.5 * alpha * w;
                for anchor in [i, j] {
                    for _ in 0..n_neg {
                        let neg = rng.next_usize(n);
                        if neg == anchor {
                            continue;
                        }
                        let rx = y[anchor][0] - y[neg][0];
                        let ry = y[anchor][1] - y[neg][1];
                        let r_sq = (rx * rx + ry * ry).max(1e-4);
                        let rep_coeff = (2.0 * b_param)
                            / ((0.001 + r_sq) * (1.0 + a_param * r_sq.powf(b_param)));
                        let rgx = (rep_coeff * rx).clamp(-4.0, 4.0) * half_step;
                        let rgy = (rep_coeff * ry).clamp(-4.0, 4.0) * half_step;
                        y[anchor][0] += rgx;
                        y[anchor][1] += rgy;
                    }
                }
            }
        }
        y
    }

    fn bipartite_project_users_onto_movies(
        unit_users: &[f32],
        unit_movies: &[f32],
        movie_coords: &[[f64; 2]],
        dim: usize,
        k_cross: usize,
    ) -> Vec<[f64; 2]> {
        let n_u = unit_users.len() / dim;
        let n_m = unit_movies.len() / dim;
        if n_u == 0 || n_m == 0 {
            return vec![[0.0, 0.0]; n_u];
        }
        let k = k_cross.min(n_m).max(1);
        (0..n_u)
            .into_par_iter()
            .map(|i| {
                let u_vec = &unit_users[i * dim..(i + 1) * dim];
                let mut sims: Vec<(f64, usize)> = Vec::with_capacity(n_m);
                for j in 0..n_m {
                    let m_vec = &unit_movies[j * dim..(j + 1) * dim];
                    sims.push((dot_f64(u_vec, m_vec).clamp(-1.0, 1.0), j));
                }
                let cmp_desc = |a: &(f64, usize), b: &(f64, usize)| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                };
                if k < sims.len() {
                    sims.select_nth_unstable_by(k - 1, cmp_desc);
                    sims.truncate(k);
                }
                let max_s = sims.iter().map(|&(s, _)| s).fold(f64::NEG_INFINITY, f64::max);
                let mut w_sum = 0.0_f64;
                let mut cx = 0.0_f64;
                let mut cy = 0.0_f64;
                for (s, m_idx) in sims {
                    let w = ((s - max_s) * 5.0).exp();
                    w_sum += w;
                    cx += w * movie_coords[m_idx][0];
                    cy += w * movie_coords[m_idx][1];
                }
                if w_sum > 1e-12 {
                    [cx / w_sum, cy / w_sum]
                } else {
                    [0.0, 0.0]
                }
            })
            .collect()
    }

    /// Pure-Rust deterministic Cosine t-SNE 2D projection on unit-normalized embeddings.
    ///
    /// Uses exact cosine distances with perplexity binary search, 4x early exaggeration, deterministic
    /// PCA initialization, and hoisted `O(N^2)` affinity/gradient scratch buffers outside the iteration loop.
    fn cosine_tsne_2d(
        unit_embs: &[f32],
        dim: usize,
        perplexity: f64,
        n_iter: usize,
    ) -> Vec<[f64; 2]> {
        let n = unit_embs.len() / dim;
        if n <= 2 {
            return pca_2d_init(unit_embs, dim);
        }
        let target_h = perplexity.min((n - 1) as f64).max(2.0).ln();

        // Compute pairwise conditional probabilities P(j|i) in parallel
        let cond_rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vi = &unit_embs[i * dim..(i + 1) * dim];
                let mut d_sq = vec![0.0_f64; n];
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let vj = &unit_embs[j * dim..(j + 1) * dim];
                    let d = (1.0 - dot_f64(vi, vj).clamp(-1.0, 1.0)).max(0.0);
                    d_sq[j] = d * d;
                }
                let mut beta = 1.0_f64;
                let mut beta_min = 0.0_f64;
                let mut beta_max = f64::INFINITY;
                let mut p_row = vec![0.0_f64; n];
                for _ in 0..40 {
                    let mut sum_p = 0.0_f64;
                    let mut sum_dp = 0.0_f64;
                    for j in 0..n {
                        if i == j {
                            p_row[j] = 0.0;
                            continue;
                        }
                        let v = (-beta * d_sq[j]).exp();
                        p_row[j] = v;
                        sum_p += v;
                        sum_dp += d_sq[j] * v;
                    }
                    if sum_p <= 1e-30 {
                        beta *= 0.5;
                        continue;
                    }
                    let h = sum_p.ln() + beta * (sum_dp / sum_p);
                    let h_diff = h - target_h;
                    if h_diff.abs() < 1e-4 {
                        for v in &mut p_row {
                            *v /= sum_p;
                        }
                        return p_row;
                    }
                    if h_diff > 0.0 {
                        beta_min = beta;
                        beta = if beta_max.is_infinite() {
                            beta * 2.0
                        } else {
                            0.5 * (beta + beta_max)
                        };
                    } else {
                        beta_max = beta;
                        beta = 0.5 * (beta + beta_min);
                    }
                }
                let sum_p: f64 = p_row.iter().sum();
                if sum_p > 1e-30 {
                    for v in &mut p_row {
                        *v /= sum_p;
                    }
                }
                p_row
            })
            .collect();

        // Symmetrized P matrix flattened
        let inv_2n = 1.0 / (2.0 * (n as f64));
        let mut p_sym = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let val = ((cond_rows[i][j] + cond_rows[j][i]) * inv_2n).max(1e-12);
                p_sym[i * n + j] = val;
                p_sym[j * n + i] = val;
            }
        }

        let mut y = pca_2d_init(unit_embs, dim);
        // Scale init down slightly for t-SNE stability
        for pt in &mut y {
            pt[0] *= 0.01;
            pt[1] *= 0.01;
        }

        // Hoist reusable O(N^2) scratch buffers outside the iteration loop!
        let mut q_num = vec![0.0_f64; n * n];
        let mut grads = vec![[0.0_f64; 2]; n];
        let mut vel = vec![[0.0_f64; 2]; n];
        let mut gains = vec![[1.0_f64; 2]; n];
        let lr = 100.0_f64;

        for iter in 0..n_iter {
            let exag = if iter < 50 { 4.0 } else { 1.0 };
            let momentum = if iter < 50 { 0.5 } else { 0.8 };

            // Populate hoisted q_num matrix in parallel by row
            let row_sums: Vec<f64> = q_num
                .par_chunks_mut(n)
                .enumerate()
                .map(|(i, row)| {
                    let yi0 = y[i][0];
                    let yi1 = y[i][1];
                    let mut s = 0.0_f64;
                    for j in 0..n {
                        if i == j {
                            row[j] = 0.0;
                            continue;
                        }
                        let dx = yi0 - y[j][0];
                        let dy = yi1 - y[j][1];
                        let v = 1.0 / (1.0 + dx * dx + dy * dy);
                        row[j] = v;
                        s += v;
                    }
                    s
                })
                .collect();
            let sum_q = row_sums.iter().sum::<f64>().max(1e-12);
            let inv_sum_q = 1.0 / sum_q;

            // Compute gradients into hoisted grads buffer in parallel
            grads.par_iter_mut().enumerate().for_each(|(i, g)| {
                let yi0 = y[i][0];
                let yi1 = y[i][1];
                let p_row = &p_sym[i * n..(i + 1) * n];
                let q_row = &q_num[i * n..(i + 1) * n];
                let mut gx = 0.0_f64;
                let mut gy = 0.0_f64;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let q_ij = (q_row[j] * inv_sum_q).max(1e-12);
                    let mult = 4.0 * (exag * p_row[j] - q_ij) * q_row[j];
                    gx += mult * (yi0 - y[j][0]);
                    gy += mult * (yi1 - y[j][1]);
                }
                g[0] = gx;
                g[1] = gy;
            });

            let mut mean_x = 0.0_f64;
            let mut mean_y = 0.0_f64;
            for i in 0..n {
                for d in 0..2 {
                    let same_sign = (grads[i][d] > 0.0) == (vel[i][d] > 0.0);
                    gains[i][d] = if same_sign {
                        (gains[i][d] * 0.8).max(0.01)
                    } else {
                        gains[i][d] + 0.2
                    };
                    vel[i][d] = momentum * vel[i][d] - lr * gains[i][d] * grads[i][d];
                    y[i][d] += vel[i][d];
                }
                mean_x += y[i][0];
                mean_y += y[i][1];
            }
            mean_x /= n as f64;
            mean_y /= n as f64;
            for pt in &mut y {
                pt[0] -= mean_x;
                pt[1] -= mean_y;
            }
        }
        y
    }

    fn center_and_renormalize(unit_embs: &[f32], dim: usize) -> Vec<f32> {
        let n = unit_embs.len() / dim;
        if n == 0 {
            return Vec::new();
        }
        let mut centroid = vec![0.0_f64; dim];
        for row in unit_embs.chunks_exact(dim) {
            for (c, &v) in centroid.iter_mut().zip(row.iter()) {
                *c += v as f64;
            }
        }
        for c in &mut centroid {
            *c /= n as f64;
        }
        let mut out = vec![0.0f32; unit_embs.len()];
        for (src, dst) in unit_embs.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let mut norm_sq = 0.0_f64;
            for d in 0..dim {
                let v = (src[d] as f64) - centroid[d];
                norm_sq += v * v;
            }
            let norm = norm_sq.sqrt();
            if norm > 1e-12 {
                for d in 0..dim {
                    dst[d] = (((src[d] as f64) - centroid[d]) / norm) as f32;
                }
            }
        }
        out
    }

    fn bounds_with_padding(coords: &[[f64; 2]]) -> (std::ops::Range<f64>, std::ops::Range<f64>) {
        if coords.is_empty() {
            return (-1.0..1.0, -1.0..1.0);
        }
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &[x, y] in coords {
            if x.is_finite() && y.is_finite() {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
        if !min_x.is_finite() {
            return (-1.0..1.0, -1.0..1.0);
        }
        let px = ((max_x - min_x) * 0.08).max(0.5);
        let py = ((max_y - min_y) * 0.08).max(0.5);
        ((min_x - px)..(max_x + px), (min_y - py)..(max_y + py))
    }

    fn render_single_modality_scatter_png(
        coords: &[[f64; 2]],
        tiers: &[i32],
        title: &str,
        x_label: &str,
        y_label: &str,
        tier_names: [&str; 3],
        out_path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        ensure_plotters_font_registered();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let root = BitMapBackend::new(out_path, (960, 720)).into_drawing_area();
        root.fill(&WHITE)?;
        let (xr, yr) = bounds_with_padding(coords);

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 19).into_font())
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(50)
            .build_cartesian_2d(xr, yr)?;
        chart.configure_mesh().x_desc(x_label).y_desc(y_label).draw()?;

        let palette = [
            RGBColor(31, 119, 180),
            RGBColor(255, 127, 14),
            RGBColor(44, 160, 44),
        ];

        for t in 0..3 {
            let color = palette[t];
            let pts: Vec<(f64, f64)> = coords
                .iter()
                .zip(tiers.iter())
                .filter(|&(_, &tier)| tier == t as i32)
                .map(|(&[x, y], _)| (x, y))
                .collect();
            chart
                .draw_series(pts.into_iter().map(|p| Circle::new(p, 3, color.mix(0.75).filled())))?
                .label(tier_names[t])
                .legend(move |(x, y)| Circle::new((x + 8, y), 4, color.filled()));
        }

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()?;
        root.present()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn render_joint_scatter_png(
        user_coords: &[[f64; 2]],
        user_tiers: &[i32],
        movie_coords: &[[f64; 2]],
        movie_tiers: &[i32],
        title: &str,
        x_label: &str,
        y_label: &str,
        out_path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        ensure_plotters_font_registered();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut all_coords = Vec::with_capacity(user_coords.len() + movie_coords.len());
        all_coords.extend_from_slice(user_coords);
        all_coords.extend_from_slice(movie_coords);
        let (xr, yr) = bounds_with_padding(&all_coords);

        let root = BitMapBackend::new(out_path, (1040, 760)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 19).into_font())
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(50)
            .build_cartesian_2d(xr, yr)?;
        chart.configure_mesh().x_desc(x_label).y_desc(y_label).draw()?;

        let user_colors = [
            (0, "User Tier 0 (Power)", RGBColor(31, 119, 180)),
            (1, "User Tier 1 (Mid)", RGBColor(107, 174, 214)),
            (2, "User Tier 2 (Light)", RGBColor(158, 202, 225)),
        ];
        for (tier_id, label, color) in user_colors {
            let pts: Vec<(f64, f64)> = user_coords
                .iter()
                .zip(user_tiers.iter())
                .filter(|&(_, &t)| t == tier_id)
                .map(|(&[x, y], _)| (x, y))
                .collect();
            chart
                .draw_series(pts.into_iter().map(|p| Circle::new(p, 3, color.mix(0.45).filled())))?
                .label(label)
                .legend(move |(x, y)| Circle::new((x + 8, y), 4, color.filled()));
        }

        let movie_colors = [
            (1, "Movie Tier 1 (Torso)", RGBColor(255, 127, 14)),
            (2, "Movie Tier 2 (Tail)", RGBColor(44, 160, 44)),
            (0, "Movie Tier 0 (Head)", RGBColor(214, 39, 40)),
        ];
        for (tier_id, label, color) in movie_colors {
            let pts: Vec<(f64, f64)> = movie_coords
                .iter()
                .zip(movie_tiers.iter())
                .filter(|&(_, &t)| t == tier_id)
                .map(|(&[x, y], _)| (x, y))
                .collect();
            chart
                .draw_series(
                    pts.into_iter()
                        .map(|p| TriangleMarker::new(p, 4, color.mix(0.80).filled())),
                )?
                .label(label)
                .legend(move |(x, y)| TriangleMarker::new((x + 8, y), 5, color.filled()));
        }

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()?;
        root.present()?;
        Ok(())
    }

    fn subsample_embeddings_deterministic(
        ids: &[i32],
        unit_embs: &[f32],
        tier_map: &FxHashMap<i32, i32>,
        dim: usize,
        max_n: usize,
    ) -> (Vec<i32>, Vec<f32>, Vec<i32>) {
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_by(|&a, &b| {
            let ia = ids[a];
            let ib = ids[b];
            knuth_hash_id(ia).cmp(&knuth_hash_id(ib)).then_with(|| ia.cmp(&ib))
        });
        order.truncate(max_n.min(order.len()));
        order.sort_unstable_by_key(|&i| ids[i]);

        let mut out_ids = Vec::with_capacity(order.len());
        let mut out_embs = Vec::with_capacity(order.len() * dim);
        let mut out_tiers = Vec::with_capacity(order.len());
        for idx in order {
            let id = ids[idx];
            out_ids.push(id);
            out_embs.extend_from_slice(&unit_embs[idx * dim..(idx + 1) * dim]);
            out_tiers.push(tier_map.get(&id).copied().unwrap_or(2));
        }
        (out_ids, out_embs, out_tiers)
    }

    /// Renders the full 8-PNG pure-Rust `BitMapBackend` diagnostic suite for an active modality root
    /// (`tower_embed` or `gatv2_embed`): single-modality user/movie UMAP & t-SNE, bipartite catalog-anchored
    /// joint UMAP, raw stacked joint UMAP, and Liang et al. (2022) modality-centered joint UMAP & t-SNE.
    #[allow(clippy::too_many_arguments)]
    fn render_embedding_diagnostic_plots(
        root_name: &str,
        user_ids: &[i32],
        unit_users: &[f32],
        movie_ids: &[i32],
        unit_movies: &[f32],
        dim: usize,
        cross_geom: &serde_json::Map<String, Value>,
        ctx: &OfflineEvalContext,
        max_points_per_modality: usize,
        umap_epochs: usize,
        tsne_iters: usize,
    ) -> Result<Vec<PathBuf>, Box<dyn Error>> {
        let out_dir = ctx.summary_dir.join("embedding_plots");
        fs::create_dir_all(&out_dir)?;

        let (sub_u_ids, sub_u_embs, sub_u_tiers) = subsample_embeddings_deterministic(
            user_ids,
            unit_users,
            &ctx.user_tier_map,
            dim,
            max_points_per_modality,
        );
        let (sub_m_ids, sub_m_embs, sub_m_tiers) = subsample_embeddings_deterministic(
            movie_ids,
            unit_movies,
            &ctx.movie_tier_map,
            dim,
            max_points_per_modality,
        );

        let n_u = sub_u_ids.len();
        let n_m = sub_m_ids.len();
        let top1_sim = cross_geom
            .get("user_top1_movie_sim")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let gap_l2 = cross_geom
            .get("modality_gap_l2")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        let mut written = Vec::with_capacity(8);

        // 1-2. Single-modality User UMAP & t-SNE
        let u_umap = cosine_umap_2d(&sub_u_embs, dim, 15, umap_epochs, 42);
        let p1 = out_dir.join(format!("{}_umap_users_user_tier.png", root_name));
        render_single_modality_scatter_png(
            &u_umap,
            &sub_u_tiers,
            &format!("{}: User UMAP by user_tier (N={})", root_name, n_u),
            "UMAP 1",
            "UMAP 2",
            ["Tier 0 (Power)", "Tier 1 (Mid)", "Tier 2 (Light)"],
            &p1,
        )?;
        written.push(p1);

        let u_tsne = cosine_tsne_2d(&sub_u_embs, dim, 30.0, tsne_iters);
        let p2 = out_dir.join(format!("{}_tsne_users_user_tier.png", root_name));
        render_single_modality_scatter_png(
            &u_tsne,
            &sub_u_tiers,
            &format!("{}: User t-SNE by user_tier (N={})", root_name, n_u),
            "t-SNE 1",
            "t-SNE 2",
            ["Tier 0 (Power)", "Tier 1 (Mid)", "Tier 2 (Light)"],
            &p2,
        )?;
        written.push(p2);

        // 3-4. Single-modality Movie UMAP & t-SNE
        let m_umap = cosine_umap_2d(&sub_m_embs, dim, 15, umap_epochs, 43);
        let p3 = out_dir.join(format!("{}_umap_movies_movie_tier.png", root_name));
        render_single_modality_scatter_png(
            &m_umap,
            &sub_m_tiers,
            &format!("{}: Movie UMAP by movie_tier (N={})", root_name, n_m),
            "UMAP 1",
            "UMAP 2",
            ["Tier 0 (Head)", "Tier 1 (Torso)", "Tier 2 (Tail)"],
            &p3,
        )?;
        written.push(p3);

        let m_tsne = cosine_tsne_2d(&sub_m_embs, dim, 30.0, tsne_iters);
        let p4 = out_dir.join(format!("{}_tsne_movies_movie_tier.png", root_name));
        render_single_modality_scatter_png(
            &m_tsne,
            &sub_m_tiers,
            &format!("{}: Movie t-SNE by movie_tier (N={})", root_name, n_m),
            "t-SNE 1",
            "t-SNE 2",
            ["Tier 0 (Head)", "Tier 1 (Torso)", "Tier 2 (Tail)"],
            &p4,
        )?;
        written.push(p4);

        // 5. Catalog-anchored bipartite joint UMAP
        let bip_u_coords =
            bipartite_project_users_onto_movies(&sub_u_embs, &sub_m_embs, &m_umap, dim, 15);
        let p5 = out_dir.join(format!(
            "{}_umap_catalog_anchored_joint_users_movies.png",
            root_name
        ));
        render_joint_scatter_png(
            &bip_u_coords,
            &sub_u_tiers,
            &m_umap,
            &sub_m_tiers,
            &format!(
                "{}: Catalog-Anchored Joint UMAP (Top1 Sim={:.2}, Gap={:.2})",
                root_name, top1_sim, gap_l2
            ),
            "UMAP 1",
            "UMAP 2",
            &p5,
        )?;
        written.push(p5);

        // 6. Raw stacked joint UMAP (uncentered)
        let mut raw_stacked = Vec::with_capacity(sub_u_embs.len() + sub_m_embs.len());
        raw_stacked.extend_from_slice(&sub_u_embs);
        raw_stacked.extend_from_slice(&sub_m_embs);
        let raw_joint_umap = cosine_umap_2d(&raw_stacked, dim, 15, umap_epochs, 44);
        let p6 = out_dir.join(format!(
            "{}_umap_raw_stacked_joint_users_movies.png",
            root_name
        ));
        render_joint_scatter_png(
            &raw_joint_umap[..n_u],
            &sub_u_tiers,
            &raw_joint_umap[n_u..],
            &sub_m_tiers,
            &format!(
                "{}: Raw Stacked Joint UMAP (Top1 Sim={:.2}, Gap={:.2})",
                root_name, top1_sim, gap_l2
            ),
            "UMAP 1",
            "UMAP 2",
            &p6,
        )?;
        written.push(p6);

        // 7-8. Modality-centered joint UMAP & t-SNE (Liang et al., NeurIPS 2022)
        let centered_u = center_and_renormalize(&sub_u_embs, dim);
        let centered_m = center_and_renormalize(&sub_m_embs, dim);
        let mut centered_joint = Vec::with_capacity(centered_u.len() + centered_m.len());
        centered_joint.extend_from_slice(&centered_u);
        centered_joint.extend_from_slice(&centered_m);

        let cent_umap = cosine_umap_2d(&centered_joint, dim, 15, umap_epochs, 45);
        let p7 = out_dir.join(format!("{}_umap_joint_users_movies.png", root_name));
        render_joint_scatter_png(
            &cent_umap[..n_u],
            &sub_u_tiers,
            &cent_umap[n_u..],
            &sub_m_tiers,
            &format!(
                "{}: Modality-Centered Joint UMAP (Top1 Sim={:.2}, Gap={:.2})",
                root_name, top1_sim, gap_l2
            ),
            "UMAP 1",
            "UMAP 2",
            &p7,
        )?;
        written.push(p7);

        let cent_tsne = cosine_tsne_2d(&centered_joint, dim, 30.0, tsne_iters);
        let p8 = out_dir.join(format!("{}_tsne_joint_users_movies.png", root_name));
        render_joint_scatter_png(
            &cent_tsne[..n_u],
            &sub_u_tiers,
            &cent_tsne[n_u..],
            &sub_m_tiers,
            &format!(
                "{}: Modality-Centered Joint t-SNE (Top1 Sim={:.2}, Gap={:.2})",
                root_name, top1_sim, gap_l2
            ),
            "t-SNE 1",
            "t-SNE 2",
            &p8,
        )?;
        written.push(p8);

        Ok(written)
    }

    // -------------------------------------------------------------------------
    // Suite 3.6: Cross-Metric Synthesis & Master Summary Rollups
    // -------------------------------------------------------------------------

    /// Synthesizes cross-stage diagnostic conclusions for `cross_metric_analysis.json`:
    /// (1) Stage-1 funnel recall retention, (2) Stage-2 NDCG/MRR lift & S1->S2 churn-vs-lift (gated by
    /// `analysis_type.includes_stage2()`), (3) Gini/log-popularity vs. geometric hubness root-cause
    /// diagnosis, (4) Stage-3 Reranked-Only lift, Net Win Rate & S2->S3 churn-vs-lift (gated by
    /// `analysis_type.includes_stage3()`), and (5) matched-cohort cold-start movie (pure
    /// `_cold_start_movies_only` vs. `warm_matched_*` + blended) & cold-start user (vs. paired
    /// `warm_matched_*`) Recall@100 / NDCG@20 retention, Stage-2/3 lifts, item-vs-user bottleneck, and
    /// actionable root-cause diagnoses:
    /// - Stage-1 item ID memorization (`pure Recall@100 retention < 0.85`; sets blended label neutrally to
    ///   `Blended — includes warm items` to avoid contradicting `ID-Memorization Risk` with `Resilient`),
    /// - Stage-2 zero-edge movie starvation (`pure NDCG@20 retention < 0.25` OR `pure Stage-2 lift <= 0`),
    /// - Stage-3 upstream funnel starvation (`ranker_<k>` and `reranker_<k>` pure-item NDCG both `<= 1e-6`),
    /// - Stage-2 empty-history user attenuation (`Recall@100 - NDCG@20 retention > 0.20` OR `lift < 0.005`).
    ///
    /// Edge cases: Zero warm denominators (`base <= 1e-9`) yield `None` retention (`N/A (Zero Warm Baseline)`)
    /// and skip bottleneck comparisons; empty cohorts (`n_samples_global == 0`) suppress starvation/attenuation
    /// alerts.
    #[allow(clippy::too_many_arguments)]
    fn synthesize_cross_metric_analysis(
        analysis_type: AnalysisType,
        num_candidates: usize,
        ranker_top_k: usize,
        reranker_top_k: Option<usize>,
        strat_json: &serde_json::Map<String, Value>,
        cov_json: &serde_json::Map<String, Value>,
        pop_json: &serde_json::Map<String, Value>,
        hub_json: &serde_json::Map<String, Value>,
        rank_agree_s12: Option<&serde_json::Map<String, Value>>,
        rank_agree_s23: Option<&serde_json::Map<String, Value>>,
        reranker_diag: Option<&serde_json::Map<String, Value>>,
        csm_json: &serde_json::Map<String, Value>,
        csu_json: &serde_json::Map<String, Value>,
    ) -> Vec<String> {
        let mut out = Vec::new();
        let get_nested = |root: &serde_json::Map<String, Value>, tag: &str, key: &str| -> Option<f64> {
            root.get(tag)?.get("metrics")?.get(key)?.as_f64()
        };

        let s1_full_tag = format!("retrieval_ann_{}", num_candidates);
        let s1_cut_tag = format!("retrieval_ann_{}", ranker_top_k);
        let s2_tag = format!("ranker_{}", ranker_top_k);

        // 1. Stage-1 funnel recall retention (@100 -> @20)
        if let (Some(r_full), Some(r_cut)) = (
            get_nested(strat_json, &s1_full_tag, &format!("recall_at_{}_mean", num_candidates)),
            get_nested(strat_json, &s1_cut_tag, &format!("recall_at_{}_mean", ranker_top_k)),
        ) {
            let retention = if r_full > 1e-9 { r_cut / r_full } else { 0.0 };
            out.push(format!(
                "[STAGE-1 FUNNEL RETENTION] Recall@{}={:.4} retains {:.1}% of Recall@{}={:.4} ceiling.",
                ranker_top_k, r_cut, retention * 100.0, num_candidates, r_full
            ));
        }

        // 2. Stage-2 NDCG@20 lift, MRR@20 surfacing lift, and Stage-1->2 churn-vs-lift
        if analysis_type.includes_stage2() {
            if let (Some(s1_ndcg), Some(s2_ndcg), Some(s1_mrr), Some(s2_mrr)) = (
                get_nested(strat_json, &s1_cut_tag, &format!("ndcg_at_{}_mean", ranker_top_k)),
                get_nested(strat_json, &s2_tag, &format!("ndcg_at_{}_mean", ranker_top_k)),
                get_nested(strat_json, &s1_cut_tag, &format!("mrr_at_{}_mean", ranker_top_k)),
                get_nested(strat_json, &s2_tag, &format!("mrr_at_{}_mean", ranker_top_k)),
            ) {
                let ndcg_lift = s2_ndcg - s1_ndcg;
                let mrr_lift = s2_mrr - s1_mrr;
                out.push(format!(
                    "[STAGE-2 RANKING LIFT] Ranker@{} vs ANN@{}: NDCG {:+.4} ({:.4} -> {:.4}), MRR surfacing speed {:+.4} ({:.4} -> {:.4}).",
                    ranker_top_k, ranker_top_k, ndcg_lift, s1_ndcg, s2_ndcg, mrr_lift, s1_mrr, s2_mrr
                ));
                if let Some(ra) = rank_agree_s12 {
                    let ov = ra.get(&format!("mean_overlap_at_{}", ranker_top_k)).and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let rho = ra
                        .get(&format!("mean_spearman_rho_at_{}", ranker_top_k))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    let verdict = if ndcg_lift > 0.0 {
                        "Productive churn: Stage-2 re-ordering delivers positive NDCG lift"
                    } else {
                        "Unproductive churn: Stage-2 re-ordering did not improve NDCG@K"
                    };
                    out.push(format!(
                        "[STAGE-1->2 CHURN VS LIFT] Overlap@{}={:.1}%, Spearman rho={:.3} -> {}.",
                        ranker_top_k, ov * 100.0, rho, verdict
                    ));
                }
            }
        }

        // 3. Popularity bias / Gini vs. Geometric hubness root-cause diagnosis
        let primary_tag = if analysis_type.includes_stage2() {
            s2_tag.clone()
        } else {
            s1_cut_tag.clone()
        };
        let primary_k = ranker_top_k;
        if let (Some(gini), Some(amp), Some(skew), Some(corr)) = (
            get_nested(cov_json, &primary_tag, &format!("gini_at_{}_full_{}", primary_k, primary_tag)),
            get_nested(pop_json, &primary_tag, &format!("log_pop_amplification_ratio_k_{}_{}", primary_k, primary_tag)),
            get_nested(hub_json, &primary_tag, &format!("hubness_skewness_k_{}_{}", primary_k, primary_tag)),
            get_nested(hub_json, &primary_tag, &format!("hubness_centroid_corr_k_{}_{}", primary_k, primary_tag)),
        ) {
            let root_cause = if gini > 0.75 && corr > 0.50 {
                "GEOMETRIC HUBNESS ROOT CAUSE: Concentration is driven by embedding vectors collapsing toward the global user centroid."
            } else if gini > 0.75 && amp > 1.15 {
                "ORGANIC POPULARITY BIAS ROOT CAUSE: Concentration reflects head-item popularity amplification rather than geometric collapse."
            } else if gini > 0.75 {
                "CONCENTRATED EXPOSURE (MIXED CAUSE): High exposure Gini without dominant centroid hubness or positive log-popularity amplification."
            } else {
                "BALANCED EXPOSURE & GEOMETRY: Neither severe geometric hubness nor excessive popularity amplification dominates."
            };
            out.push(format!(
                "[BIAS VS HUBNESS DIAGNOSIS — {}] Gini={:.3}, LogPop Ratio={:.2}x, Hubness Skew={:.2}, Centroid r={:.3} => {}",
                primary_tag, gini, amp, skew, corr, root_cause
            ));
        }

        // 4. Stage-3 NDCG/MRR lift, Stage-2->3 churn-vs-lift & query-level Net Win Rate
        if analysis_type.includes_stage3() {
            if let (Some(rr_k), Some(rr_diag)) = (reranker_top_k, reranker_diag) {
                let dn = rr_diag.get(&format!("reranked_only_ndcg_delta_at_{}", rr_k)).and_then(|v| v.as_f64()).unwrap_or(0.0);
                let dm = rr_diag.get(&format!("reranked_only_mrr_delta_at_{}", rr_k)).and_then(|v| v.as_f64()).unwrap_or(0.0);
                let nwr = rr_diag.get("reranked_only_net_win_rate_vs_s2").and_then(|v| v.as_f64()).unwrap_or(0.0);
                out.push(format!(
                    "[STAGE-3 RERANKER LIFT (RERANKED-ONLY @{})] NDCG delta {:+.4}, MRR delta {:+.4}, Query Net Win Rate {:+.1}%.",
                    rr_k, dn, dm, nwr * 100.0
                ));
                if let Some(ra23) = rank_agree_s23 {
                    let ov = ra23.get(&format!("mean_overlap_at_{}", rr_k)).and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let rho = ra23
                        .get(&format!("mean_spearman_rho_at_{}", rr_k))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    out.push(format!(
                        "[STAGE-2->3 CHURN VS LIFT] Overlap@{}={:.1}%, Spearman rho={:.3}, NDCG@{} delta={:+.4}.",
                        rr_k, ov * 100.0, rho, rr_k, dn
                    ));
                }
            }
        }

        // 5. Cold-start movie (pure matched-cohort + blended) & cold-start user (paired warm-matched)
        //    Recall@100 & NDCG@20 retention, Stage-2 & Stage-3 cold-start lift,
        //    actionable root-cause diagnoses, and matched-cohort item-vs-user bottleneck comparison.
        let has_eval_samples = |root: &serde_json::Map<String, Value>, tag: &str| -> bool {
            root.get(tag)
                .and_then(|v| v.get("metrics"))
                .and_then(|m| m.get("n_samples_global"))
                .and_then(|v| v.as_u64())
                .map_or(true, |n| n > 0)
        };
        let safe_ratio = |val: f64, base: f64| -> Option<f64> {
            if base > 1e-9 { Some(val / base) } else { None }
        };

        let r100_key = format!("recall_at_{}_mean", num_candidates);
        let ndcg_k_key = format!("ndcg_at_{}_mean", ranker_top_k);
        let warm_r100 = get_nested(strat_json, &s1_full_tag, &r100_key).unwrap_or(0.0);
        let warm_ndcg_k = get_nested(strat_json, &primary_tag, &ndcg_k_key).unwrap_or(0.0);

        // 5a. Cold-start movies: Pure cold-start-items-only vs paired warm_matched_*_cold_start_movies_only
        let csm_only_r100_tag = format!("{}_cold_start_movies_only", s1_full_tag);
        let wm_csm_only_r100_tag = format!("warm_matched_{}_cold_start_movies_only", s1_full_tag);
        let csm_only_ndcg_tag = format!("{}_cold_start_movies_only", primary_tag);
        let wm_csm_only_ndcg_tag = format!("warm_matched_{}_cold_start_movies_only", primary_tag);

        let csm_only_r100 = get_nested(csm_json, &csm_only_r100_tag, &r100_key);
        let wm_csm_only_r100 = get_nested(csm_json, &wm_csm_only_r100_tag, &r100_key);
        let csm_only_ndcg = get_nested(csm_json, &csm_only_ndcg_tag, &ndcg_k_key);
        let wm_csm_only_ndcg = get_nested(csm_json, &wm_csm_only_ndcg_tag, &ndcg_k_key);

        let csm_only_r100_valid_n =
            has_eval_samples(csm_json, &csm_only_r100_tag) && has_eval_samples(csm_json, &wm_csm_only_r100_tag);
        let csm_only_ndcg_valid_n =
            has_eval_samples(csm_json, &csm_only_ndcg_tag) && has_eval_samples(csm_json, &wm_csm_only_ndcg_tag);

        // Decoupled from @100 presence so Stage-2 retention starvation works even if @100 keys are absent
        let csm_pure_ndcg_ret_opt = match (csm_only_ndcg, wm_csm_only_ndcg) {
            (Some(cs_n), Some(wm_n)) if csm_only_ndcg_valid_n => safe_ratio(cs_n, wm_n),
            _ => None,
        };

        let mut csm_pure_r100_ret_opt = None;
        if let (Some(cs_r), Some(wm_r)) = (csm_only_r100, wm_csm_only_r100) {
            let r_ret_opt = if csm_only_r100_valid_n {
                safe_ratio(cs_r, wm_r)
            } else {
                None
            };
            csm_pure_r100_ret_opt = r_ret_opt;
            let ndcg_clause = match (csm_only_ndcg, wm_csm_only_ndcg, csm_pure_ndcg_ret_opt) {
                (Some(cs_n), Some(wm_n), Some(n_ret)) => format!(
                    "; {} NDCG@{}={:.4} retains {:.1}% of paired warm-matched {:.4}",
                    primary_tag, ranker_top_k, cs_n, n_ret * 100.0, wm_n
                ),
                (Some(cs_n), Some(wm_n), None) => format!(
                    "; {} NDCG@{}={:.4} vs paired warm-matched {:.4} (N/A retention)",
                    primary_tag, ranker_top_k, cs_n, wm_n
                ),
                _ => String::new(),
            };
            match r_ret_opt {
                Some(r_ret) => {
                    out.push(format!(
                        "[COLD-START MOVIES PURE-ITEM RETENTION] Pure cold-start-items-only Recall@{}={:.4} retains {:.1}% of paired warm-matched {:.4}{} ({}).",
                        num_candidates,
                        cs_r,
                        r_ret * 100.0,
                        wm_r,
                        ndcg_clause,
                        if r_ret >= 0.85 { "Resilient" } else { "ID-Memorization Risk" }
                    ));
                    if r_ret < 0.85 {
                        out.push(format!(
                            "[COLD-START MOVIES STAGE-1 ROOT CAUSE — ITEM ID MEMORIZATION] Pure cold-start-items-only Recall@{} retains only {:.1}% (< 85%) of paired warm-matched Recall@{}: Stage-1 candidate tower relies on movie_id memorization over non-ID content features.",
                            num_candidates,
                            r_ret * 100.0,
                            num_candidates
                        ));
                    }
                }
                None => {
                    out.push(format!(
                        "[COLD-START MOVIES PURE-ITEM RETENTION] Pure cold-start-items-only Recall@{}={:.4} vs paired warm-matched {:.4}{} (N/A (Zero Warm Baseline)).",
                        num_candidates, cs_r, wm_r, ndcg_clause
                    ));
                }
            }
        }

        // 5b. Cold-start movies: Full-catalog blended view vs global warm
        let csm_blended_r100_tag = format!("{}_cold_start_movies", s1_full_tag);
        let csm_blended_r100 = get_nested(csm_json, &csm_blended_r100_tag, &r100_key);
        let csm_blended_ndcg = get_nested(
            csm_json,
            &format!("{}_cold_start_movies", primary_tag),
            &ndcg_k_key,
        );
        let mut csm_blended_ret_opt = None;
        if let Some(r) = csm_blended_r100 {
            let ret_opt = if has_eval_samples(csm_json, &csm_blended_r100_tag) {
                safe_ratio(r, warm_r100)
            } else {
                None
            };
            csm_blended_ret_opt = ret_opt;
            let ndcg_clause = match (csm_blended_ndcg, csm_blended_ndcg.and_then(|n| safe_ratio(n, warm_ndcg_k))) {
                (Some(n), Some(n_ret)) => format!(
                    "; {} NDCG@{}={:.4} retains {:.1}% of warm {:.4}",
                    primary_tag, ranker_top_k, n, n_ret * 100.0, warm_ndcg_k
                ),
                (Some(n), None) => format!(
                    "; {} NDCG@{}={:.4} vs warm {:.4} (N/A retention)",
                    primary_tag, ranker_top_k, n, warm_ndcg_k
                ),
                _ => String::new(),
            };
            let pure_has_id_mem_risk = csm_pure_r100_ret_opt.map(|pr| pr < 0.85).unwrap_or(false);
            match ret_opt {
                Some(ret) => {
                    let blended_label = if pure_has_id_mem_risk {
                        "Blended — includes warm items"
                    } else if ret >= 0.85 {
                        "Resilient"
                    } else {
                        "ID-Memorization Risk"
                    };
                    out.push(format!(
                        "[COLD-START MOVIES RETENTION] Blended full-catalog Recall@{}={:.4} retains {:.1}% of warm Recall@{}={:.4}{} ({}).",
                        num_candidates, r, ret * 100.0, num_candidates, warm_r100, ndcg_clause,
                        blended_label
                    ));
                }
                None => {
                    let blended_label = if pure_has_id_mem_risk {
                        "Blended — includes warm items"
                    } else {
                        "N/A (Zero Warm Baseline)"
                    };
                    out.push(format!(
                        "[COLD-START MOVIES RETENTION] Blended full-catalog Recall@{}={:.4} vs warm Recall@{}={:.4}{} ({}).",
                        num_candidates, r, num_candidates, warm_r100, ndcg_clause, blended_label
                    ));
                }
            }
        }

        // 5c. Cold-start users: Paired warm-matched baseline on exact `original_user_ids` cohort
        let csu_r100_tag = format!("{}_cold_start_users", s1_full_tag);
        let wm_csu_r100_tag = format!("warm_matched_{}_cold_start_users", s1_full_tag);
        let csu_ndcg_tag = format!("{}_cold_start_users", primary_tag);
        let wm_csu_ndcg_tag = format!("warm_matched_{}_cold_start_users", primary_tag);

        let csu_r100 = get_nested(csu_json, &csu_r100_tag, &r100_key);
        let wm_csu_r100 = get_nested(csu_json, &wm_csu_r100_tag, &r100_key);
        let csu_ndcg = get_nested(csu_json, &csu_ndcg_tag, &ndcg_k_key);
        let wm_csu_ndcg = get_nested(csu_json, &wm_csu_ndcg_tag, &ndcg_k_key);

        let csu_r100_valid_n = has_eval_samples(csu_json, &csu_r100_tag)
            && (wm_csu_r100.is_none() || has_eval_samples(csu_json, &wm_csu_r100_tag));
        let csu_ndcg_valid_n = has_eval_samples(csu_json, &csu_ndcg_tag)
            && (wm_csu_ndcg.is_none() || has_eval_samples(csu_json, &wm_csu_ndcg_tag));

        let csu_ndcg_ret_opt = match csu_ndcg {
            Some(n) if csu_ndcg_valid_n => safe_ratio(n, wm_csu_ndcg.unwrap_or(warm_ndcg_k)),
            _ => None,
        };
        let mut csu_r100_ret_opt = None;
        if let Some(r) = csu_r100 {
            let (base_r, base_label) = match wm_csu_r100 {
                Some(wm) => (wm, "paired warm-matched"),
                None => (warm_r100, "global warm"),
            };
            let ret_opt = if csu_r100_valid_n {
                safe_ratio(r, base_r)
            } else {
                None
            };
            csu_r100_ret_opt = ret_opt;
            let ndcg_clause = match (csu_ndcg, csu_ndcg_ret_opt) {
                (Some(n), Some(n_ret)) => format!(
                    "; {} NDCG@{}={:.4} retains {:.1}% of {} {:.4}",
                    primary_tag,
                    ranker_top_k,
                    n,
                    n_ret * 100.0,
                    base_label,
                    wm_csu_ndcg.unwrap_or(warm_ndcg_k)
                ),
                (Some(n), None) => format!(
                    "; {} NDCG@{}={:.4} vs {} {:.4} (N/A retention)",
                    primary_tag,
                    ranker_top_k,
                    n,
                    base_label,
                    wm_csu_ndcg.unwrap_or(warm_ndcg_k)
                ),
                _ => String::new(),
            };
            match ret_opt {
                Some(ret) => {
                    out.push(format!(
                        "[COLD-START USERS RETENTION] Recall@{}={:.4} retains {:.1}% of {} Recall@{}={:.4}{} ({}).",
                        num_candidates, r, ret * 100.0, base_label, num_candidates, base_r, ndcg_clause,
                        if ret >= 0.65 { "Strong Demographic Generalization" } else { "Weak Zero-History Generalization" }
                    ));
                }
                None => {
                    out.push(format!(
                        "[COLD-START USERS RETENTION] Recall@{}={:.4} vs {} Recall@{}={:.4}{} (N/A (Zero Warm Baseline)).",
                        num_candidates, r, base_label, num_candidates, base_r, ndcg_clause
                    ));
                }
            }
        }

        // 5d. Stage-2 and Stage-3 cold-start lifts + actionable root-cause diagnoses
        if analysis_type.includes_stage2() {
            let pure_s1_cut_tag = format!("{}_cold_start_movies_only", s1_cut_tag);
            let pure_s2_tag = format!("{}_cold_start_movies_only", s2_tag);
            let pure_s2_valid_n =
                has_eval_samples(csm_json, &pure_s1_cut_tag) && has_eval_samples(csm_json, &pure_s2_tag);
            let pure_s2_pair = match (
                get_nested(csm_json, &pure_s1_cut_tag, &ndcg_k_key),
                get_nested(csm_json, &pure_s2_tag, &ndcg_k_key),
            ) {
                (Some(pa), Some(pr)) => Some((pa, pr, pr - pa)),
                _ => None,
            };
            if let (Some(a_m), Some(r_m)) = (
                get_nested(csm_json, &format!("{}_cold_start_movies", s1_cut_tag), &ndcg_k_key),
                get_nested(csm_json, &format!("{}_cold_start_movies", s2_tag), &ndcg_k_key),
            ) {
                let pure_clause = if let Some((pa, pr, lift)) = pure_s2_pair {
                    format!(" | pure-item NDCG@{} {:+.4} ({:.4} -> {:.4})", ranker_top_k, lift, pa, pr)
                } else {
                    String::new()
                };
                out.push(format!(
                    "[COLD-START MOVIES STAGE-2 LIFT] Blended NDCG@{} {:+.4} ({:.4} -> {:.4}){}.",
                    ranker_top_k, r_m - a_m, a_m, r_m, pure_clause
                ));
            }
            let low_pure_s2_ret = csm_pure_ndcg_ret_opt.map(|r| r < 0.25).unwrap_or(false);
            let non_pos_pure_s2_lift = pure_s2_valid_n
                && pure_s2_pair.map(|(_, _, lift)| lift <= 0.0).unwrap_or(false);
            if low_pure_s2_ret || non_pos_pure_s2_lift {
                let mut details = Vec::new();
                if let Some(n_ret) = csm_pure_ndcg_ret_opt {
                    details.push(format!("pure-item NDCG@{} retention={:.1}%", ranker_top_k, n_ret * 100.0));
                }
                if pure_s2_valid_n {
                    if let Some((pa, pr, lift)) = pure_s2_pair {
                        details.push(format!("pure-item Stage-2 lift={:+.4} ({:.4} -> {:.4})", lift, pa, pr));
                    }
                }
                out.push(format!(
                    "[COLD-START MOVIES STAGE-2 ROOT CAUSE — ZERO-EDGE CANDIDATE STARVATION] Stage-2 zero-edge candidate starvation detected ({}): phantom cold-start items lacking historical graph edges lose to warm candidates in GATv2.",
                    details.join(", ")
                ));
            }

            let csu_s1_cut_tag = format!("{}_cold_start_users", s1_cut_tag);
            let csu_s2_tag = format!("{}_cold_start_users", s2_tag);
            let csu_s2_valid_n =
                has_eval_samples(csu_json, &csu_s1_cut_tag) && has_eval_samples(csu_json, &csu_s2_tag);
            let csu_s2_pair = match (
                get_nested(csu_json, &csu_s1_cut_tag, &ndcg_k_key),
                get_nested(csu_json, &csu_s2_tag, &ndcg_k_key),
            ) {
                (Some(a_u), Some(r_u)) => Some((a_u, r_u, r_u - a_u)),
                _ => None,
            };
            if let Some((a_u, r_u, lift)) = csu_s2_pair {
                out.push(format!(
                    "[COLD-START USERS STAGE-2 LIFT] NDCG@{} {:+.4} ({:.4} -> {:.4}).",
                    ranker_top_k, lift, a_u, r_u
                ));
            }
            let csu_ret_drop = match (csu_r100_ret_opt, csu_ndcg_ret_opt) {
                (Some(r_ret), Some(n_ret)) => Some((r_ret, n_ret, r_ret - n_ret)),
                _ => None,
            };
            let drop_gt_20pp = csu_ret_drop.map(|(_, _, drop)| drop > 0.20).unwrap_or(false);
            let low_csu_s2_lift = csu_s2_valid_n
                && csu_s2_pair.map(|(_, _, lift)| lift < 0.005).unwrap_or(false);
            if drop_gt_20pp || low_csu_s2_lift {
                let mut details = Vec::new();
                if let Some((r_ret, n_ret, drop)) = csu_ret_drop {
                    let change_str = if drop > 0.0 {
                        format!("drop={:.1} pp", drop * 100.0)
                    } else {
                        format!("delta={:+.1} pp", (n_ret - r_ret) * 100.0)
                    };
                    details.push(format!(
                        "Stage-2 NDCG@{} retention ({:.1}%) vs Stage-1 Recall@{} retention ({:.1}%, {})",
                        ranker_top_k,
                        n_ret * 100.0,
                        num_candidates,
                        r_ret * 100.0,
                        change_str
                    ));
                }
                if csu_s2_valid_n {
                    if let Some((a_u, r_u, lift)) = csu_s2_pair {
                        details.push(format!("Stage-2 lift={:+.4} ({:.4} -> {:.4})", lift, a_u, r_u));
                    }
                }
                out.push(format!(
                    "[COLD-START USERS STAGE-2 ROOT CAUSE — EMPTY-HISTORY GRAPH ATTENUATION] Empty-history graph attenuation in Stage-2 GATv2 ({}): zero-history cold-start users lack historical neighbor edges for graph message passing.",
                    details.join(", ")
                ));
            }
        }

        if analysis_type.includes_stage3() {
            if let Some(rr_k) = reranker_top_k {
                let rr_ndcg_key = format!("ndcg_at_{}_mean", rr_k);
                let pure_s3_rnk_tag = format!("ranker_{}_cold_start_movies_only", rr_k);
                let pure_s3_rr_tag = format!("reranker_{}_cold_start_movies_only", rr_k);
                let pure_s3_valid_n = has_eval_samples(csm_json, &pure_s3_rnk_tag)
                    && has_eval_samples(csm_json, &pure_s3_rr_tag);
                let pure_s3_pair = match (
                    get_nested(csm_json, &pure_s3_rnk_tag, &rr_ndcg_key),
                    get_nested(csm_json, &pure_s3_rr_tag, &rr_ndcg_key),
                ) {
                    (Some(ps2), Some(ps3)) => Some((ps2, ps3)),
                    _ => None,
                };
                if let (Some(s2_m), Some(s3_m)) = (
                    get_nested(csm_json, &format!("ranker_{}_cold_start_movies", rr_k), &rr_ndcg_key),
                    get_nested(csm_json, &format!("reranker_{}_cold_start_movies", rr_k), &rr_ndcg_key),
                ) {
                    let pure_clause = if let Some((ps2, ps3)) = pure_s3_pair {
                        format!(" | pure-item NDCG@{} {:+.4} ({:.4} -> {:.4})", rr_k, ps3 - ps2, ps2, ps3)
                    } else {
                        String::new()
                    };
                    out.push(format!(
                        "[COLD-START MOVIES STAGE-3 LIFT] Reranker@{} vs Ranker@{}: blended NDCG {:+.4} ({:.4} -> {:.4}){}.",
                        rr_k, rr_k, s3_m - s2_m, s2_m, s3_m, pure_clause
                    ));
                }
                if pure_s3_valid_n {
                    if let Some((ps2, ps3)) = pure_s3_pair {
                        if ps2 <= 1e-6 && ps3 <= 1e-6 {
                            out.push(format!(
                                "[COLD-START MOVIES STAGE-3 ROOT CAUSE — UPSTREAM FUNNEL STARVATION] Upstream funnel starvation at @{}: both ranker_{}_cold_start_movies_only ({:.4}) and reranker_{}_cold_start_movies_only ({:.4}) NDCG are <= 1e-6; Stage-3 reranker never sees cold-start items at @{} because almost none survive Stage 2's top-{} cut.",
                                rr_k, rr_k, ps2, rr_k, ps3, rr_k, ranker_top_k
                            ));
                        }
                    }
                }
            }
        }

        // 5e. Matched-cohort Item-vs-User cold-start bottleneck (prefers pure matched-cohort movie retention)
        let effective_csm_ret = csm_pure_r100_ret_opt.or(csm_blended_ret_opt);
        if let (Some(ret_m), Some(ret_u)) = (effective_csm_ret, csu_r100_ret_opt) {
            let m_mode = if csm_pure_r100_ret_opt.is_some() {
                "pure matched-cohort"
            } else {
                "blended"
            };
            let ndcg_pair = match (csm_pure_ndcg_ret_opt, csu_ndcg_ret_opt) {
                (Some(nm), Some(nu)) => format!(
                    " | NDCG@{} matched retention: Movie={:.1}% vs User={:.1}%",
                    ranker_top_k,
                    nm * 100.0,
                    nu * 100.0
                ),
                _ => String::new(),
            };
            let bottleneck = if ret_u < ret_m - 0.05 {
                "User cold-start is the primary cold-start bottleneck"
            } else if ret_m < ret_u - 0.05 {
                "Item cold-start is the primary cold-start bottleneck"
            } else {
                "Item and user cold-start retention are balanced"
            };
            out.push(format!(
                "[ITEM VS USER COLD-START BOTTLENECK] Recall@{} ({}): Movie retention={:.1}% vs User retention={:.1}%{} -> {}.",
                num_candidates, m_mode, ret_m * 100.0, ret_u * 100.0, ndcg_pair, bottleneck
            ));
        }

        out
    }

    struct MasterRollupInputs<'a> {
        analysis_meta: &'a AnalysisMetadata,
        data_shifts_metrics: &'a serde_json::Map<String, Value>,
        data_shifts_conclusions: &'a [String],
        strat_json: &'a serde_json::Map<String, Value>,
        cov_json: &'a serde_json::Map<String, Value>,
        pop_json: &'a serde_json::Map<String, Value>,
        div_json: &'a serde_json::Map<String, Value>,
        hub_json: &'a serde_json::Map<String, Value>,
        hypersphere_json: &'a serde_json::Map<String, Value>,
        twotower_diag_json: &'a serde_json::Map<String, Value>,
        csm_json: &'a serde_json::Map<String, Value>,
        csu_json: &'a serde_json::Map<String, Value>,
        ctx_hub_metrics: Option<&'a serde_json::Map<String, Value>>,
        ctx_hub_conclusions: Option<&'a [String]>,
        rank_agree_s12_metrics: Option<&'a serde_json::Map<String, Value>>,
        rank_agree_s12_conclusions: Option<&'a [String]>,
        gatv2_fidelity_json: Option<&'a serde_json::Map<String, Value>>,
        gatv2_fidelity_conclusions: Option<&'a [String]>,
        reranker_diag_metrics: Option<&'a serde_json::Map<String, Value>>,
        reranker_diag_conclusions: Option<&'a [String]>,
        rank_agree_s23_metrics: Option<&'a serde_json::Map<String, Value>>,
        rank_agree_s23_conclusions: Option<&'a [String]>,
        cross_metric_conclusions: &'a [String],
    }

    fn extract_conclusions_map(suite_json: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
        let mut out = serde_json::Map::new();
        for (tag, val) in suite_json {
            if let Some(c) = val.get("automated_conclusions") {
                out.insert(tag.clone(), c.clone());
            }
        }
        out
    }

    /// Persists `cross_metric_analysis.json`, `summary_metrics.json` (with `data_shifts` omitting
    /// `automated_conclusions` while retaining `has_full_test_split`), and `summary_conclusions.json`
    /// (whose `executive_summary` surfaces both `cross_metric_analysis` and, when Stage 2 is active,
    /// `gatv2_spherical_fidelity` movie/user diagnostic conclusions; `gatv2_spherical_fidelity` is
    /// serialized as a flat `Vec<String>`).
    fn write_master_summary_rollups(
        summary_dir: &Path,
        inp: &MasterRollupInputs<'_>,
    ) -> Result<(), Box<dyn Error>> {
        // 1. cross_metric_analysis.json
        let cross_payload = json!({
            "analysis_type": inp.analysis_meta.analysis_type,
            "cross_metric_conclusions": inp.cross_metric_conclusions,
        });
        write_json_pretty(&summary_dir.join("cross_metric_analysis.json"), &cross_payload)?;

        // 2. summary_metrics.json (data_shifts omits automated_conclusions and includes has_full_test_split)
        let mut ds_clean = inp.data_shifts_metrics.clone();
        ds_clean.remove("automated_conclusions");

        let mut sm = serde_json::Map::new();
        sm.insert("analysis_metadata".to_string(), serde_json::to_value(inp.analysis_meta)?);
        sm.insert("data_shifts".to_string(), Value::Object(ds_clean));
        sm.insert("stratified_metrics".to_string(), Value::Object(inp.strat_json.clone()));
        sm.insert("coverage".to_string(), Value::Object(inp.cov_json.clone()));
        sm.insert("popularity_bias".to_string(), Value::Object(inp.pop_json.clone()));
        sm.insert("diversity_metrics".to_string(), Value::Object(inp.div_json.clone()));
        sm.insert("embedding_hubness".to_string(), Value::Object(inp.hub_json.clone()));
        sm.insert("hypersphere_geometry".to_string(), Value::Object(inp.hypersphere_json.clone()));
        sm.insert(
            "twotower_embedding_diagnostics".to_string(),
            Value::Object(inp.twotower_diag_json.clone()),
        );
        sm.insert("cold_start_movies".to_string(), Value::Object(inp.csm_json.clone()));
        sm.insert("cold_start_users".to_string(), Value::Object(inp.csu_json.clone()));

        if let Some(m) = inp.ctx_hub_metrics {
            sm.insert("contextual_hubness".to_string(), Value::Object(m.clone()));
        }
        if let Some(m) = inp.rank_agree_s12_metrics {
            sm.insert("rank_agreement".to_string(), Value::Object(m.clone()));
        }
        if let Some(g) = inp.gatv2_fidelity_json {
            sm.insert("gatv2_spherical_fidelity".to_string(), Value::Object(g.clone()));
        }
        if let Some(m) = inp.reranker_diag_metrics {
            sm.insert("reranker_diagnostics".to_string(), Value::Object(m.clone()));
        }
        if let Some(m) = inp.rank_agree_s23_metrics {
            sm.insert("reranker_rank_agreement".to_string(), Value::Object(m.clone()));
        }
        write_json_pretty(&summary_dir.join("summary_metrics.json"), &sm)?;

        // 3. summary_conclusions.json
        let mut exec_summary: Vec<String> = Vec::new();
        exec_summary.push(format!(
            "Evaluation Depth: {} | Warm Users: {} | Stage-3 Eval Users: {} (Active Rate: {:.1}%).",
            inp.analysis_meta.analysis_type,
            inp.analysis_meta.n_users_total,
            inp.analysis_meta.n_users_reranked_eval,
            inp.analysis_meta.reranker_active_rate * 100.0
        ));
        exec_summary.extend(inp.cross_metric_conclusions.iter().cloned());
        if let Some(c) = inp.gatv2_fidelity_conclusions {
            exec_summary.extend(c.iter().cloned());
        }

        let mut sc = serde_json::Map::new();
        sc.insert("analysis_metadata".to_string(), serde_json::to_value(inp.analysis_meta)?);
        sc.insert("executive_summary".to_string(), json!(exec_summary));
        sc.insert("cross_metric_analysis".to_string(), json!(inp.cross_metric_conclusions));
        sc.insert("data_shifts".to_string(), json!(inp.data_shifts_conclusions));
        sc.insert(
            "stratified_metrics".to_string(),
            Value::Object(extract_conclusions_map(inp.strat_json)),
        );
        sc.insert(
            "coverage_and_gini".to_string(),
            Value::Object(extract_conclusions_map(inp.cov_json)),
        );
        sc.insert(
            "popularity_bias".to_string(),
            Value::Object(extract_conclusions_map(inp.pop_json)),
        );
        sc.insert(
            "diversity_metrics".to_string(),
            Value::Object(extract_conclusions_map(inp.div_json)),
        );
        sc.insert(
            "embedding_hubness".to_string(),
            Value::Object(extract_conclusions_map(inp.hub_json)),
        );
        sc.insert(
            "hypersphere_geometry".to_string(),
            Value::Object(extract_conclusions_map(inp.hypersphere_json)),
        );
        sc.insert(
            "cold_start_movies".to_string(),
            Value::Object(extract_conclusions_map(inp.csm_json)),
        );
        sc.insert(
            "cold_start_users".to_string(),
            Value::Object(extract_conclusions_map(inp.csu_json)),
        );

        if let Some(c) = inp.ctx_hub_conclusions {
            sc.insert("contextual_hubness".to_string(), json!(c));
        }
        if let Some(c) = inp.rank_agree_s12_conclusions {
            sc.insert("rank_agreement_and_churn".to_string(), json!(c));
        }
        if let Some(c) = inp.gatv2_fidelity_conclusions {
            // Flat Vec<String> combining movie and user stability conclusions (NOT a nested object)
            sc.insert("gatv2_spherical_fidelity".to_string(), json!(c));
        }
        if let Some(c) = inp.reranker_diag_conclusions {
            sc.insert("reranker_diagnostics".to_string(), json!(c));
        }
        if let Some(c) = inp.rank_agree_s23_conclusions {
            sc.insert("reranker_rank_agreement_and_churn".to_string(), json!(c));
        }
        write_json_pretty(&summary_dir.join("summary_conclusions.json"), &sc)?;

        Ok(())
    }

    // -------------------------------------------------------------------------
    // Single-Pass Live Stage Runners
    // -------------------------------------------------------------------------

    async fn run_stage1_warm(
        harness: &TestHarness,
        user_ids: &[i32],
        timestamps: &[i64],
        num_candidates: usize,
    ) -> Result<Stage1Output, Box<dyn Error>> {
        let req = harness
            .orchestrator
            .get_users_request(
                user_ids,
                timestamps,
                Some(harness.query_version_num),
                if harness.analysis_type.includes_stage2() {
                    Some(harness.ranker_version_num)
                } else {
                    None
                },
                if harness.analysis_type.includes_stage3() {
                    Some(harness.reranker_version_num)
                } else {
                    None
                },
                Some(num_candidates as u32),
                None,
                None,
            )
            .await?;

        let resp: CandidatesResponse = harness
            .orchestrator
            ._approx_nearest_neighbors(&req.into_inner())
            .await?
            .into_inner();

        assert_eq!(resp.user_ids.len(), user_ids.len());
        assert_eq!(resp.candidate_ids.len(), user_ids.len() * num_candidates);
        assert_eq!(resp.user_embeddings.len(), user_ids.len() * harness.tower_embed_len);

        Ok(Stage1Output {
            user_ids: resp.user_ids,
            timestamps: timestamps.to_vec(),
            user_embeddings: resp.user_embeddings,
            candidate_ids: resp.candidate_ids,
            num_candidates,
            embed_len: harness.tower_embed_len,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_stage2_batched(
        orchestrator: &Orchestrator,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        candidate_ids: &[i32],
        ranker_metadata: &RankerModelMetadata,
        ranker_version_num: i64,
        searcher: &Searcher,
        user_history: &UserHistory,
        collect_all_contexts: bool,
    ) -> Result<Stage2Output, Box<dyn Error>> {
        let n_users = user_ids.len();
        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;
        let ranker_batch_size = ranker_metadata.batch_size.max(1);
        let out_features = ranker_metadata.out_features;
        let embed_len = searcher.get_embed_len();

        let labels = vec![1i32; ranker_batch_size.min(n_users.max(1)) * num_candidates];
        let mut final_movie_ids: Vec<i32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_user_reprs: Vec<f32> = Vec::with_capacity(n_users * out_features);
        let mut final_cand_reprs: Vec<f32> =
            Vec::with_capacity(n_users * ranker_top_k * out_features);

        let mut all_user_ctx_reprs: HashMap<i32, Vec<Vec<f32>>> = HashMap::new();
        let mut all_movie_ctx_reprs: HashMap<i32, Vec<Vec<f32>>> = HashMap::new();

        for start in (0..n_users).step_by(ranker_batch_size) {
            let end = (start + ranker_batch_size).min(n_users);
            let n_batch = end - start;

            let chunk_user_ids = &user_ids[start..end];
            let chunk_timestamps = &timestamps[start..end];
            let chunk_user_emb = &user_embeddings[start * embed_len..end * embed_len];
            let chunk_cand_ids =
                &candidate_ids[start * num_candidates..end * num_candidates];
            let chunk_labels = &labels[..n_batch * num_candidates];

            let (raw_scores, batch_user_reprs, raw_cand_reprs) = orchestrator
                ._make_ranker_request_single_batch(
                    chunk_user_ids,
                    chunk_timestamps,
                    chunk_user_emb,
                    chunk_cand_ids,
                    chunk_labels,
                    ranker_metadata,
                    ranker_version_num,
                    searcher,
                    user_history,
                )
                .await?;

            if collect_all_contexts {
                for local_u in 0..n_batch {
                    let uid = chunk_user_ids[local_u];
                    let u_start = local_u * out_features;
                    all_user_ctx_reprs
                        .entry(uid)
                        .or_default()
                        .push(batch_user_reprs[u_start..u_start + out_features].to_vec());

                    let c_base = local_u * num_candidates;
                    for c_slot in 0..num_candidates {
                        let mid = chunk_cand_ids[c_base + c_slot];
                        let emb_start = (c_base + c_slot) * out_features;
                        all_movie_ctx_reprs
                            .entry(mid)
                            .or_default()
                            .push(raw_cand_reprs[emb_start..emb_start + out_features].to_vec());
                    }
                }
            }

            let (top_movie_ids, top_scores, top_cand_reprs) = get_top_k_desc_diagnostic(
                n_batch,
                chunk_cand_ids,
                &raw_scores,
                &raw_cand_reprs,
                num_candidates,
                ranker_top_k,
                out_features,
            );

            final_movie_ids.extend_from_slice(&top_movie_ids);
            final_scores.extend_from_slice(&top_scores);
            final_user_reprs.extend_from_slice(&batch_user_reprs);
            final_cand_reprs.extend_from_slice(&top_cand_reprs);
        }

        Ok(Stage2Output {
            user_ids: user_ids.to_vec(),
            movie_ids: final_movie_ids,
            scores: final_scores,
            user_reprs: final_user_reprs,
            cand_reprs: final_cand_reprs,
            ranker_top_k,
            out_features,
            all_user_ctx_reprs,
            all_movie_ctx_reprs,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_stage3_batched(
        orchestrator: &Orchestrator,
        eval_user_indices: &[usize],
        stage2: &Stage2Output,
        timestamps: &[i64],
        reranker_metadata: &RerankerModelMetadata,
        reranker_version_num: i64,
        batch_size: usize,
        phantom_to_real: Option<&FxHashMap<i32, i32>>,
    ) -> Result<Stage3Output, Box<dyn Error>> {
        assert_stage3_cutoff_compatible(stage2.ranker_top_k, reranker_metadata.num_candidates);

        let eval_top_k = reranker_metadata.eval_top_k;
        let ranker_top_k = stage2.ranker_top_k;
        let out_features = stage2.out_features;
        let eff_batch_size = batch_size.max(1);
        let n_eval = eval_user_indices.len();

        let mut out_user_ids = Vec::with_capacity(n_eval);
        let mut out_movie_ids = Vec::with_capacity(n_eval * eval_top_k);
        let mut out_scores = Vec::with_capacity(n_eval * eval_top_k);
        let mut out_indicators = Vec::with_capacity(n_eval);

        let mut batch_user_ids = Vec::with_capacity(eff_batch_size);
        let mut batch_timestamps = Vec::with_capacity(eff_batch_size);
        let mut batch_cand_ids = Vec::with_capacity(eff_batch_size * ranker_top_k);
        let mut batch_cand_scores = Vec::with_capacity(eff_batch_size * ranker_top_k);
        let mut batch_user_reprs = Vec::with_capacity(eff_batch_size * out_features);
        let mut batch_cand_reprs = Vec::with_capacity(eff_batch_size * ranker_top_k * out_features);
        let mut batch_reverse_maps: Vec<FxHashMap<i32, i32>> = Vec::with_capacity(eff_batch_size);

        let start_time = Instant::now();

        for chunk in eval_user_indices.chunks(eff_batch_size) {
            batch_user_ids.clear();
            batch_timestamps.clear();
            batch_cand_ids.clear();
            batch_cand_scores.clear();
            batch_user_reprs.clear();
            batch_cand_reprs.clear();
            batch_reverse_maps.clear();

            for &u_idx in chunk {
                let uid = stage2.user_ids[u_idx];
                batch_user_ids.push(uid);
                batch_timestamps.push(timestamps[u_idx]);

                let s2_m_start = u_idx * ranker_top_k;
                let s2_m_slice = &stage2.movie_ids[s2_m_start..s2_m_start + ranker_top_k];
                if let Some(p2r) = phantom_to_real {
                    let (sub_slice, rev_map) = apply_phantom_substitution_for_slate(s2_m_slice, p2r);
                    batch_cand_ids.extend_from_slice(&sub_slice);
                    batch_reverse_maps.push(rev_map);
                } else {
                    batch_cand_ids.extend_from_slice(s2_m_slice);
                }

                batch_cand_scores
                    .extend_from_slice(&stage2.scores[s2_m_start..s2_m_start + ranker_top_k]);

                let u_emb_start = u_idx * out_features;
                batch_user_reprs
                    .extend_from_slice(&stage2.user_reprs[u_emb_start..u_emb_start + out_features]);

                let c_emb_start = s2_m_start * out_features;
                batch_cand_reprs.extend_from_slice(
                    &stage2.cand_reprs[c_emb_start..c_emb_start + ranker_top_k * out_features],
                );
            }

            let resp = orchestrator
                ._make_reranker_request_single_batch(
                    &batch_user_ids,
                    &batch_timestamps,
                    &batch_cand_ids,
                    &batch_cand_scores,
                    &batch_user_reprs,
                    &batch_cand_reprs,
                    ranker_top_k,
                    Some(eval_top_k),
                    Some(reranker_version_num),
                )
                .await?
                .into_inner();

            out_user_ids.extend_from_slice(&batch_user_ids);
            if phantom_to_real.is_some() {
                for (local_u, rev_map) in batch_reverse_maps.iter().enumerate() {
                    let base = local_u * eval_top_k;
                    for &mid in &resp.movie_ids[base..base + eval_top_k] {
                        let restored = rev_map.get(&mid).copied().unwrap_or(mid);
                        out_movie_ids.push(restored);
                    }
                }
            } else {
                out_movie_ids.extend_from_slice(&resp.movie_ids);
            }
            out_scores.extend_from_slice(&resp.scores);
            out_indicators.extend_from_slice(&resp.reranked_indicators);
        }

        let total_inference_ms = start_time.elapsed().as_secs_f64() * 1000.0;

        Ok(Stage3Output {
            eval_user_indices: eval_user_indices.to_vec(),
            user_ids: out_user_ids,
            movie_ids: out_movie_ids,
            scores: out_scores,
            reranked_indicators: out_indicators,
            eval_top_k,
            batch_size: eff_batch_size,
            quantize_mode: reranker_metadata.quantize_mode.clone(),
            total_inference_ms,
        })
    }

    fn build_offline_eval_context(
        harness: &TestHarness,
        summary_dir: PathBuf,
        parquet_dir: PathBuf,
    ) -> Result<OfflineEvalContext, Box<dyn Error>> {
        let pos_train_df = harness.pos_train_df.clone().collect()?;
        let full_train_df = harness.full_train_df.clone().collect()?;
        let pos_val_df = harness.pos_val_df.clone().collect()?;
        let full_val_df = harness.full_val_df.clone().collect()?;
        let pos_test_df = harness.pos_test_df.clone().collect()?;
        let full_test_df = harness.full_test_df.clone().collect()?;
        let train_history_df = harness.train_history_df.clone().collect()?;
        let movie_tiers_df = harness.movie_tiers_df.clone().collect()?;
        let user_tiers_df = harness.user_tiers_df.clone().collect()?;

        assert_unique_i32_keys(&movie_tiers_df, "movie_id", "movie_tiers_df");
        assert_unique_i32_keys(&user_tiers_df, "user_id", "user_tiers_df");

        let movie_tier_map = build_i32_tier_map(&movie_tiers_df, "movie_id", "movie_tier");
        let user_tier_map = build_i32_tier_map(&user_tiers_df, "user_id", "user_tier");
        let (catalog_embs_vec, movie_min_id) = harness.orchestrator._get_movies_embedding_catalog();

        Ok(OfflineEvalContext {
            pos_train_df,
            full_train_df,
            pos_val_df,
            full_val_df,
            pos_test_df,
            full_test_df,
            has_full_test_split: harness.has_full_test_split,
            train_history_df,
            movie_tiers_df,
            user_tiers_df,
            movie_tier_map,
            user_tier_map,
            movie_catalog_embeddings: Arc::new(catalog_embs_vec),
            movie_min_id,
            tower_embed_len: harness.tower_embed_len,
            num_catalog_movies: harness.num_catalog_movies,
            num_catalog_users: harness.num_catalog_users,
            summary_dir,
            parquet_dir,
        })
    }

    fn assemble_evaluated_slates(
        stage1: &Stage1Output,
        stage2: Option<&Stage2Output>,
        stage3: Option<&Stage3Output>,
        ranker_top_k: usize,
    ) -> Vec<SlateData> {
        let num_candidates = stage1.num_candidates;
        let s1_full = SlateData::from_flat(
            format!("retrieval_ann_{}", num_candidates),
            num_candidates,
            stage1.user_ids.clone(),
            stage1.candidate_ids.clone(),
        );
        let mut slates: Vec<SlateData> = vec![s1_full.clone()];
        if ranker_top_k < num_candidates {
            slates.push(s1_full.slice_top_k(format!("retrieval_ann_{}", ranker_top_k), ranker_top_k));
        }
        if let Some(s2) = stage2 {
            let s2_slate = SlateData::from_flat(
                format!("ranker_{}", s2.ranker_top_k),
                s2.ranker_top_k,
                s2.user_ids.clone(),
                s2.movie_ids.clone(),
            );
            slates.push(s2_slate.clone());
            if let Some(s3) = stage3 {
                let rr_k = s3.eval_top_k;
                if rr_k < s2.ranker_top_k {
                    slates.push(s1_full.subset_users_top_k(
                        format!("retrieval_ann_{}", rr_k),
                        &s3.eval_user_indices,
                        rr_k,
                    ));
                    slates.push(s2_slate.subset_users_top_k(
                        format!("ranker_{}", rr_k),
                        &s3.eval_user_indices,
                        rr_k,
                    ));
                }
                slates.push(SlateData::from_flat(
                    format!("reranker_{}", rr_k),
                    rr_k,
                    s3.user_ids.clone(),
                    s3.movie_ids.clone(),
                ));
            }
        }
        slates
    }

    struct WarmSuiteOutputs {
        data_shifts_metrics: serde_json::Map<String, Value>,
        data_shifts_conclusions: Vec<String>,
        strat_json: serde_json::Map<String, Value>,
        cov_json: serde_json::Map<String, Value>,
        pop_json: serde_json::Map<String, Value>,
        div_json: serde_json::Map<String, Value>,
        hub_json: serde_json::Map<String, Value>,
        ctx_hub_metrics: Option<serde_json::Map<String, Value>>,
        ctx_hub_conclusions: Option<Vec<String>>,
        rank_agree_s12_metrics: Option<serde_json::Map<String, Value>>,
        rank_agree_s12_conclusions: Option<Vec<String>>,
        rank_agree_s23_metrics: Option<serde_json::Map<String, Value>>,
        rank_agree_s23_conclusions: Option<Vec<String>>,
        reranker_diag_metrics: Option<serde_json::Map<String, Value>>,
        reranker_diag_conclusions: Option<Vec<String>>,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_warm_offline_suites(
        ctx: &OfflineEvalContext,
        evaluated_slates: &[SlateData],
        stage1: &Stage1Output,
        stage2: Option<&Stage2Output>,
        stage3: Option<&Stage3Output>,
        unit_movie_catalog: &[f32],
        unit_stage1_users: &[f32],
        ranker_top_k: usize,
    ) -> Result<WarmSuiteOutputs, Box<dyn Error>> {
        // Suite 1: Data Shifts
        let (data_shifts_metrics, data_shifts_conclusions) = compute_data_shifts(ctx)?;

        // Suite 2: Stratified Accuracy across all active slates
        let mut strat_json = serde_json::Map::new();
        let mut per_slate_ndcg: HashMap<String, FxHashMap<i32, f64>> = HashMap::new();
        let mut per_slate_mrr: HashMap<String, FxHashMap<i32, f64>> = HashMap::new();
        for slate in evaluated_slates {
            let pq_path = ctx
                .parquet_dir
                .join(format!("stratified_metrics_top_{}_{}.parquet", slate.k, slate.tag));
            let res = evaluate_stratified_metrics_for_slate(
                slate,
                &ctx.pos_test_df,
                &ctx.movie_tier_map,
                &ctx.user_tier_map,
                ctx.num_catalog_movies,
                Some(&pq_path),
            )?;
            per_slate_ndcg.insert(slate.tag.clone(), res.per_user_ndcg);
            per_slate_mrr.insert(slate.tag.clone(), res.per_user_mrr);
            strat_json.insert(
                slate.tag.clone(),
                json!({
                    "metrics": res.metrics,
                    "automated_conclusions": res.conclusions,
                }),
            );
        }
        write_json_pretty(&ctx.summary_dir.join("stratified_metrics.json"), &strat_json)?;

        // Suite 3: Coverage, Unbiased Gini, Entropy & Lorenz
        let mut cov_json = serde_json::Map::new();
        for slate in evaluated_slates {
            let (m, c) = evaluate_coverage_for_slate(slate, ctx)?;
            cov_json.insert(
                slate.tag.clone(),
                json!({
                    "metrics": m,
                    "automated_conclusions": c,
                }),
            );
        }
        write_json_pretty(&ctx.summary_dir.join("coverage.json"), &cov_json)?;

        // Suite 4: Popularity Bias & Log-Popularity Amplification
        let pop_lookup = build_popularity_lookup(ctx)?;
        let mut pop_json = serde_json::Map::new();
        for slate in evaluated_slates {
            let (m, c) = evaluate_popularity_bias_for_slate(slate, &pop_lookup, ctx)?;
            pop_json.insert(
                slate.tag.clone(),
                json!({
                    "metrics": m,
                    "automated_conclusions": c,
                }),
            );
        }
        write_json_pretty(&ctx.summary_dir.join("popularity_bias.json"), &pop_json)?;

        // Suite 5: Inter-List & Intra-List Diversity
        let mut div_json = serde_json::Map::new();
        for slate in evaluated_slates {
            let (m, c) = evaluate_diversity_for_slate(slate, unit_movie_catalog, ctx, 500, 200)?;
            div_json.insert(
                slate.tag.clone(),
                json!({
                    "metrics": m,
                    "automated_conclusions": c,
                }),
            );
        }
        write_json_pretty(&ctx.summary_dir.join("diversity_metrics.json"), &div_json)?;

        // Suite 6: Retrieval Hubness & Stage-2 Contextual Hubness
        let unit_user_centroid =
            compute_unit_centroid_f64(&stage1.user_ids, unit_stage1_users, stage1.embed_len);
        let mut hub_json = serde_json::Map::new();
        for slate in evaluated_slates {
            let (m, c) = evaluate_retrieval_hubness_for_slate(
                slate,
                unit_movie_catalog,
                &unit_user_centroid,
                ctx,
            )?;
            hub_json.insert(
                slate.tag.clone(),
                json!({
                    "metrics": m,
                    "automated_conclusions": c,
                }),
            );
        }
        write_json_pretty(&ctx.summary_dir.join("embedding_hubness.json"), &hub_json)?;

        let (ctx_hub_metrics, ctx_hub_conclusions) = if let Some(s2) = stage2 {
            let (m, c) = evaluate_contextual_hubness(s2, ctx)?;
            (Some(m), Some(c))
        } else {
            (None, None)
        };

        // Suite 7: Rank Agreement & Stage-3 Diagnostics
        let (rank_agree_s12_metrics, rank_agree_s12_conclusions) = if stage2.is_some() {
            let s1_cut_tag = format!("retrieval_ann_{}", ranker_top_k);
            let s2_tag = format!("ranker_{}", ranker_top_k);
            if let (Some(a), Some(b)) = (
                evaluated_slates.iter().find(|s| s.tag == s1_cut_tag),
                evaluated_slates.iter().find(|s| s.tag == s2_tag),
            ) {
                let (m, c) = evaluate_rank_agreement(
                    a,
                    b,
                    ctx,
                    &format!("rank_agreement_k_{}.json", ranker_top_k),
                    &format!("rank_agreement_k_{}.parquet", ranker_top_k),
                    "Stage-1 ANN -> Stage-2 GATv2 Ranker",
                )?;
                (Some(m), Some(c))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let (
            rank_agree_s23_metrics,
            rank_agree_s23_conclusions,
            reranker_diag_metrics,
            reranker_diag_conclusions,
        ) = if let Some(s3) = stage3 {
            let rr_k = s3.eval_top_k;
            let s2_cut_tag = format!("ranker_{}", rr_k);
            let s3_tag = format!("reranker_{}", rr_k);
            let (ra_m, ra_c) = if let (Some(a), Some(b)) = (
                evaluated_slates.iter().find(|s| s.tag == s2_cut_tag),
                evaluated_slates.iter().find(|s| s.tag == s3_tag),
            ) {
                let (m, c) = evaluate_rank_agreement(
                    a,
                    b,
                    ctx,
                    &format!("rank_agreement_k_{}_reranker.json", rr_k),
                    &format!("rank_agreement_k_{}_reranker.parquet", rr_k),
                    "Stage-2 GATv2 Ranker -> Stage-3 Qwen Reranker",
                )?;
                (Some(m), Some(c))
            } else {
                (None, None)
            };

            let (rd_m, rd_c) = evaluate_reranker_diagnostics(
                s3,
                &per_slate_ndcg[&s2_cut_tag],
                &per_slate_mrr[&s2_cut_tag],
                &per_slate_ndcg[&s3_tag],
                &per_slate_mrr[&s3_tag],
                ctx,
            )?;
            (ra_m, ra_c, Some(rd_m), Some(rd_c))
        } else {
            (None, None, None, None)
        };

        Ok(WarmSuiteOutputs {
            data_shifts_metrics,
            data_shifts_conclusions,
            strat_json,
            cov_json,
            pop_json,
            div_json,
            hub_json,
            ctx_hub_metrics,
            ctx_hub_conclusions,
            rank_agree_s12_metrics,
            rank_agree_s12_conclusions,
            rank_agree_s23_metrics,
            rank_agree_s23_conclusions,
            reranker_diag_metrics,
            reranker_diag_conclusions,
        })
    }

    struct GeometrySuiteOutputs {
        hypersphere_json: serde_json::Map<String, Value>,
        twotower_diag_json: serde_json::Map<String, Value>,
        gatv2_fidelity_json: Option<serde_json::Map<String, Value>>,
        gatv2_fidelity_conclusions: Option<Vec<String>>,
    }

    fn run_geometry_and_plot_suites(
        ctx: &OfflineEvalContext,
        stage1: &Stage1Output,
        stage2: Option<&Stage2Output>,
        unit_movie_catalog: &[f32],
        unit_stage1_users: &[f32],
    ) -> Result<GeometrySuiteOutputs, Box<dyn Error>> {
        let mut hypersphere_json = serde_json::Map::new();
        let catalog_movie_ids: Vec<i32> = (0..(unit_movie_catalog.len() / ctx.tower_embed_len))
            .map(|i| (ctx.movie_min_id + i) as i32)
            .collect();

        let (tt_geo_m, tt_geo_c) = evaluate_hypersphere_geometry(
            "twotower",
            &stage1.user_ids,
            unit_stage1_users,
            &catalog_movie_ids,
            unit_movie_catalog,
            ctx.tower_embed_len,
            ctx,
        )?;
        hypersphere_json.insert(
            "twotower".to_string(),
            json!({
                "metrics": tt_geo_m,
                "automated_conclusions": tt_geo_c,
            }),
        );

        let tt_cross_geom = compute_cross_modality_geometry(
            unit_stage1_users,
            unit_movie_catalog,
            ctx.tower_embed_len,
        );
        let mut twotower_diag_json = serde_json::Map::new();
        twotower_diag_json.insert(
            "cross_modality_geometry".to_string(),
            Value::Object(tt_cross_geom.clone()),
        );
        write_json_pretty(
            &ctx.summary_dir.join("twotower_embedding_diagnostics.json"),
            &twotower_diag_json,
        )?;

        // Always render full 8-PNG suite for Stage-1 TwoTower embeddings
        render_embedding_diagnostic_plots(
            "tower_embed",
            &stage1.user_ids,
            unit_stage1_users,
            &catalog_movie_ids,
            unit_movie_catalog,
            ctx.tower_embed_len,
            &tt_cross_geom,
            ctx,
            1200,
            120,
            200,
        )?;

        let (gatv2_fidelity_json, gatv2_fidelity_conclusions) = if let Some(s2) = stage2 {
            let movie_fid = compute_spherical_fidelity(
                &s2.all_movie_ctx_reprs,
                s2.out_features,
                "Movie",
                None,
                None,
                None,
            );
            let user_fid = compute_spherical_fidelity(
                &s2.all_user_ctx_reprs,
                s2.out_features,
                "User",
                Some(&ctx.user_tier_map),
                Some("user_tier"),
                Some("candidate_subgraph_perturbation"),
            );

            // Use Context-1 (Warm ANN) user_reprs and Context-1 deduplicated movie centroids for
            // hypersphere geometry, cross-modality geometry, and UMAP/t-SNE plots so production
            // serving geometry is never diluted by synthetic perturbation Contexts 2 & 3.
            let unit_gatv2_ctx1_users = l2_normalize_matrix(&s2.user_reprs, s2.out_features);

            let (g_geo_m, g_geo_c) = evaluate_hypersphere_geometry(
                "gatv2",
                &s2.user_ids,
                &unit_gatv2_ctx1_users,
                &movie_fid.entity_ids,
                &movie_fid.mean_unit_embs,
                s2.out_features,
                ctx,
            )?;
            hypersphere_json.insert(
                "gatv2".to_string(),
                json!({
                    "metrics": g_geo_m,
                    "automated_conclusions": g_geo_c,
                }),
            );

            let g_cross_geom = compute_cross_modality_geometry(
                &unit_gatv2_ctx1_users,
                &movie_fid.mean_unit_embs,
                s2.out_features,
            );

            let mut fid_json = serde_json::Map::new();
            fid_json.insert(
                "GATv2_spherical_fidelity_movie".to_string(),
                Value::Object(movie_fid.metrics),
            );
            fid_json.insert(
                "GATv2_spherical_fidelity_user".to_string(),
                Value::Object(user_fid.metrics),
            );
            fid_json.insert(
                "user_fidelity_context_mode".to_string(),
                json!("candidate_subgraph_perturbation"),
            );
            fid_json.insert(
                "cross_modality_geometry".to_string(),
                Value::Object(g_cross_geom.clone()),
            );
            write_json_pretty(
                &ctx.summary_dir.join("gatv2_spherical_fidelity.json"),
                &fid_json,
            )?;

            // Render full 8-PNG suite for Stage-2 GATv2 Context-1 embeddings as well
            render_embedding_diagnostic_plots(
                "gatv2_embed",
                &s2.user_ids,
                &unit_gatv2_ctx1_users,
                &movie_fid.entity_ids,
                &movie_fid.mean_unit_embs,
                s2.out_features,
                &g_cross_geom,
                ctx,
                1200,
                120,
                200,
            )?;

            let mut combined_concl = movie_fid.conclusions;
            combined_concl.extend(user_fid.conclusions);
            (Some(fid_json), Some(combined_concl))
        } else {
            (None, None)
        };

        write_json_pretty(
            &ctx.summary_dir.join("hypersphere_geometry.json"),
            &hypersphere_json,
        )?;

        Ok(GeometrySuiteOutputs {
            hypersphere_json,
            twotower_diag_json,
            gatv2_fidelity_json,
            gatv2_fidelity_conclusions,
        })
    }

    /// Deterministic production entrypoint for the full real-data post-training analysis.
    /// Do NOT rename this function or add `#[ignore]`.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_analysis() -> Result<(), Box<dyn Error>> {
        ensure_plotters_font_registered();

        let harness = TestHarness::new().await;
        let analysis_type = harness.analysis_type;
        let suffix = analysis_type.dir_suffix(
            harness.query_version_num,
            harness.ranker_version_num,
            harness.reranker_version_num,
        );

        let bin_dir = get_bin_dir().ok_or("Could not resolve bin/ directory")?;
        let summary_dir = bin_dir.join(format!("post_training_analysis_{}", suffix));
        let parquet_dir = bin_dir.join(format!("parquet_metrics_{}", suffix));

        if summary_dir.exists() {
            fs::remove_dir_all(&summary_dir)?;
        }
        if parquet_dir.exists() {
            fs::remove_dir_all(&parquet_dir)?;
        }
        fs::create_dir_all(summary_dir.join("coverage_plots"))?;
        fs::create_dir_all(summary_dir.join("embedding_plots"))?;
        fs::create_dir_all(&parquet_dir)?;

        // Resolve stage metadata once & assert Stage-3 cutoff compatibility
        let ranker_meta_choice = if analysis_type.includes_stage2() {
            Some(VersionChoice::Version(harness.ranker_version_num))
        } else {
            None
        };
        let ranker_metadata = harness
            .orchestrator
            .get_or_fetch_ranker_metadata(ranker_meta_choice)
            .await
            .map_err(|e| format!("Failed to fetch ranker metadata: {}", e))?;

        let reranker_metadata = if analysis_type.includes_stage3() {
            let meta = harness
                .orchestrator
                .get_or_fetch_reranker_metadata(Some(harness.reranker_version_num))
                .await
                .map_err(|e| format!("Failed to fetch reranker metadata: {}", e))?;
            assert_stage3_cutoff_compatible(ranker_metadata.top_k, meta.num_candidates);
            Some(meta)
        } else {
            None
        };

        let ctx = build_offline_eval_context(&harness, summary_dir, parquet_dir)?;

        // Canonical deterministic warm-user evaluation cohort (sorted by user_id ascending)
        let (raw_user_ids, raw_timestamps) =
            get_unique_user_and_first_timestamp(ctx.pos_test_df.clone().lazy())?;
        let mut user_ts_pairs: Vec<(i32, i64)> =
            raw_user_ids.into_iter().zip(raw_timestamps).collect();
        user_ts_pairs.sort_by_key(|&(uid, _)| uid);
        let warm_user_ids: Vec<i32> = user_ts_pairs.iter().map(|&(u, _)| u).collect();
        let warm_timestamps: Vec<i64> = user_ts_pairs.iter().map(|&(_, ts)| ts).collect();

        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;

        // Single-pass live inference stages (at most once per active stage)
        let stage1 = run_stage1_warm(&harness, &warm_user_ids, &warm_timestamps, num_candidates).await?;
        let stage2 = if analysis_type.includes_stage2() {
            let searcher = harness.orchestrator._get_searcher();
            let user_history = harness.orchestrator._get_user_history();
            let mut warm_s2 = run_stage2_batched(
                &harness.orchestrator,
                &stage1.user_ids,
                &stage1.timestamps,
                &stage1.user_embeddings,
                &stage1.candidate_ids,
                &ranker_metadata,
                harness.ranker_version_num,
                &searcher,
                &user_history,
                true,
            )
            .await?;

            // Candidate-Subgraph Perturbation for GATv2 User Spherical Fidelity:
            // Context 1 = Warm ANN top-100 (already computed above),
            // Context 2 = Diverse / Torso-Tail Hybrid 100 (50 warm ANN + 50 Knuth-sampled Torso/Tail),
            // Context 3 = Uniform Random Catalog 100 (100 Knuth-sampled catalog movies).
            let catalog_movie_ids: Vec<i32> = (0..(ctx.movie_catalog_embeddings.len() / ctx.tower_embed_len))
                .map(|i| (ctx.movie_min_id + i) as i32)
                .collect();
            let (ctx2_cands, ctx3_cands) = build_candidate_subgraph_perturbations(
                &stage1.user_ids,
                &stage1.candidate_ids,
                num_candidates,
                &catalog_movie_ids,
                &ctx.movie_tier_map,
            );
            let ctx2_s2 = run_stage2_batched(
                &harness.orchestrator,
                &stage1.user_ids,
                &stage1.timestamps,
                &stage1.user_embeddings,
                &ctx2_cands,
                &ranker_metadata,
                harness.ranker_version_num,
                &searcher,
                &user_history,
                false,
            )
            .await?;
            let ctx3_s2 = run_stage2_batched(
                &harness.orchestrator,
                &stage1.user_ids,
                &stage1.timestamps,
                &stage1.user_embeddings,
                &ctx3_cands,
                &ranker_metadata,
                harness.ranker_version_num,
                &searcher,
                &user_history,
                false,
            )
            .await?;
            warm_s2.all_user_ctx_reprs = stack_user_context_reprs(
                &warm_s2.user_ids,
                &[&warm_s2.user_reprs, &ctx2_s2.user_reprs, &ctx3_s2.user_reprs],
                warm_s2.out_features,
            );
            Some(warm_s2)
        } else {
            None
        };
        let stage3 = if let (Some(rr_meta), Some(s2)) = (&reranker_metadata, &stage2) {
            let warm_cap = resolve_reranker_user_cap(
                &rr_meta.quantize_mode,
                harness.reranker_max_users_override,
                false,
            );
            let eval_indices = build_stage3_eval_indices(&s2.user_ids, &ctx.user_tier_map, warm_cap);
            let rr_batch_size = harness
                .reranker_batch_size_override
                .unwrap_or(rr_meta.per_device_eval_batch_size)
                .max(1);
            Some(
                run_stage3_batched(
                    &harness.orchestrator,
                    &eval_indices,
                    s2,
                    &stage1.timestamps,
                    rr_meta,
                    harness.reranker_version_num,
                    rr_batch_size,
                    None,
                )
                .await?,
            )
        } else {
            None
        };

        let evaluated_slates =
            assemble_evaluated_slates(&stage1, stage2.as_ref(), stage3.as_ref(), ranker_top_k);
        let (n_users_reranked_eval, reranker_active_rate) = match &stage3 {
            Some(s3) => {
                let n_eval = s3.user_ids.len();
                let n_active = s3.reranked_indicators.iter().filter(|&&x| x == 1).count();
                let rate = if n_eval > 0 { n_active as f64 / n_eval as f64 } else { 0.0 };
                (n_eval, rate)
            }
            None => (0, 0.0),
        };

        let analysis_meta = AnalysisMetadata {
            analysis_type: analysis_type.as_str().to_string(),
            query_version_num: harness.query_version_num,
            ranker_version_num: analysis_type.includes_stage2().then_some(harness.ranker_version_num),
            reranker_version_num: analysis_type.includes_stage3().then_some(harness.reranker_version_num),
            num_candidates,
            ranker_top_k: analysis_type.includes_stage2().then_some(ranker_top_k),
            reranker_top_k: reranker_metadata.as_ref().map(|m| m.eval_top_k),
            reranker_quantize_mode: reranker_metadata.as_ref().map(|m| m.quantize_mode.clone()),
            n_users_total: warm_user_ids.len(),
            n_users_reranked_eval,
            reranker_active_rate,
            evaluated_slates: evaluated_slates
                .iter()
                .map(|s| EvaluatedSlateMeta {
                    tag: s.tag.clone(),
                    k: s.k,
                    n_users: s.user_ids.len(),
                })
                .collect(),
        };
        write_json_pretty(&ctx.summary_dir.join("analysis_metadata.json"), &analysis_meta)?;

        // Offline suites 1..=7, 8 (cold-start), 9 (geometry & 8-PNG plots), 10 (rollups)
        let unit_movie_catalog =
            l2_normalize_matrix(&ctx.movie_catalog_embeddings, ctx.tower_embed_len);
        let unit_stage1_users = l2_normalize_matrix(&stage1.user_embeddings, stage1.embed_len);

        let warm = run_warm_offline_suites(
            &ctx,
            &evaluated_slates,
            &stage1,
            stage2.as_ref(),
            stage3.as_ref(),
            &unit_movie_catalog,
            &unit_stage1_users,
            ranker_top_k,
        )?;
        let (csm_json, _) = run_cold_start_movies_simulation(
            &harness,
            &ctx,
            &stage1,
            &unit_stage1_users,
            stage2.as_ref(),
            stage3.as_ref(),
            &ranker_metadata,
            reranker_metadata.as_deref(),
        )
        .await?;
        let (csu_json, _) = run_cold_start_users_simulation(
            &harness,
            &ctx,
            &stage1,
            stage2.as_ref(),
            &ranker_metadata,
            reranker_metadata.as_deref(),
        )
        .await?;
        let geom = run_geometry_and_plot_suites(
            &ctx,
            &stage1,
            stage2.as_ref(),
            &unit_movie_catalog,
            &unit_stage1_users,
        )?;

        let cross_metric_conclusions = synthesize_cross_metric_analysis(
            analysis_type,
            num_candidates,
            ranker_top_k,
            reranker_metadata.as_ref().map(|m| m.eval_top_k),
            &warm.strat_json,
            &warm.cov_json,
            &warm.pop_json,
            &warm.hub_json,
            warm.rank_agree_s12_metrics.as_ref(),
            warm.rank_agree_s23_metrics.as_ref(),
            warm.reranker_diag_metrics.as_ref(),
            &csm_json,
            &csu_json,
        );
        let rollup_inputs = MasterRollupInputs {
            analysis_meta: &analysis_meta,
            data_shifts_metrics: &warm.data_shifts_metrics,
            data_shifts_conclusions: &warm.data_shifts_conclusions,
            strat_json: &warm.strat_json,
            cov_json: &warm.cov_json,
            pop_json: &warm.pop_json,
            div_json: &warm.div_json,
            hub_json: &warm.hub_json,
            hypersphere_json: &geom.hypersphere_json,
            twotower_diag_json: &geom.twotower_diag_json,
            csm_json: &csm_json,
            csu_json: &csu_json,
            ctx_hub_metrics: warm.ctx_hub_metrics.as_ref(),
            ctx_hub_conclusions: warm.ctx_hub_conclusions.as_deref(),
            rank_agree_s12_metrics: warm.rank_agree_s12_metrics.as_ref(),
            rank_agree_s12_conclusions: warm.rank_agree_s12_conclusions.as_deref(),
            gatv2_fidelity_json: geom.gatv2_fidelity_json.as_ref(),
            gatv2_fidelity_conclusions: geom.gatv2_fidelity_conclusions.as_deref(),
            reranker_diag_metrics: warm.reranker_diag_metrics.as_ref(),
            reranker_diag_conclusions: warm.reranker_diag_conclusions.as_deref(),
            rank_agree_s23_metrics: warm.rank_agree_s23_metrics.as_ref(),
            rank_agree_s23_conclusions: warm.rank_agree_s23_conclusions.as_deref(),
            cross_metric_conclusions: &cross_metric_conclusions,
        };
        write_master_summary_rollups(&ctx.summary_dir, &rollup_inputs)?;

        println!("{}", format_output_location_banner(&ctx.summary_dir, &ctx.parquet_dir));
        Ok(())
    }

    // =========================================================================
    // HERMETIC SYNTHETIC UNIT TESTS (`mod unit_tests`)
    // =========================================================================

    #[cfg(test)]
    mod unit_tests {
        use super::*;

        #[test]
        fn test_analysis_type_parse_cli_accepts_all_aliases_and_case_variants() {
            assert_eq!(AnalysisType::parse_cli("Stage1"), Ok(AnalysisType::Stage1));
            assert_eq!(AnalysisType::parse_cli(" s1 "), Ok(AnalysisType::Stage1));
            assert_eq!(AnalysisType::parse_cli("1"), Ok(AnalysisType::Stage1));

            assert_eq!(
                AnalysisType::parse_cli("Stage1Stage2"),
                Ok(AnalysisType::Stage1Stage2)
            );
            assert_eq!(
                AnalysisType::parse_cli("stage1_stage2"),
                Ok(AnalysisType::Stage1Stage2)
            );
            assert_eq!(AnalysisType::parse_cli("S12"), Ok(AnalysisType::Stage1Stage2));
            assert_eq!(AnalysisType::parse_cli("2"), Ok(AnalysisType::Stage1Stage2));

            assert_eq!(
                AnalysisType::parse_cli("Stage1Stage2Stage3"),
                Ok(AnalysisType::Stage1Stage2Stage3)
            );
            assert_eq!(
                AnalysisType::parse_cli("s123"),
                Ok(AnalysisType::Stage1Stage2Stage3)
            );
            assert_eq!(
                AnalysisType::parse_cli("3"),
                Ok(AnalysisType::Stage1Stage2Stage3)
            );
        }

        #[test]
        fn test_analysis_type_parse_cli_rejects_unknown_stage() {
            let err = AnalysisType::parse_cli("stage4")
                .expect_err("unknown PTA_STAGE value must return an error");
            assert!(
                err.contains("Invalid PTA_STAGE='stage4'"),
                "expected actionable error message mentioning invalid value, got: {}",
                err
            );
        }

        #[test]
        fn test_analysis_type_dir_suffix_matches_active_depth() {
            assert_eq!(AnalysisType::Stage1.dir_suffix(2, 5, 9), "q02");
            assert_eq!(AnalysisType::Stage1Stage2.dir_suffix(2, 5, 9), "q02_r05");
            assert_eq!(
                AnalysisType::Stage1Stage2Stage3.dir_suffix(2, 5, 9),
                "q02_r05_rr09"
            );
        }

        #[test]
        fn test_resolve_reranker_user_cap_applies_quantize_mode_defaults_and_safe_fallback() {
            assert_eq!(
                resolve_reranker_user_cap("smoothquant_w8a8", RerankerCapOverride::DefaultByMode, false),
                Some(250)
            );
            assert_eq!(
                resolve_reranker_user_cap("smoothquant_w8a8", RerankerCapOverride::DefaultByMode, true),
                Some(150)
            );
            assert_eq!(
                resolve_reranker_user_cap("fp32", RerankerCapOverride::DefaultByMode, false),
                Some(1000)
            );
            assert_eq!(
                resolve_reranker_user_cap("fp32", RerankerCapOverride::DefaultByMode, true),
                Some(400)
            );
            assert_eq!(
                resolve_reranker_user_cap("awq_w4a16", RerankerCapOverride::DefaultByMode, false),
                None
            );
            assert_eq!(
                resolve_reranker_user_cap("awq_w4a16", RerankerCapOverride::DefaultByMode, true),
                Some(1000)
            );
            assert_eq!(
                resolve_reranker_user_cap("int4_experimental", RerankerCapOverride::DefaultByMode, false),
                Some(250)
            );
            assert_eq!(
                resolve_reranker_user_cap("int4_experimental", RerankerCapOverride::DefaultByMode, true),
                Some(150)
            );
        }

        #[test]
        fn test_resolve_reranker_user_cap_respects_explicit_overrides() {
            assert_eq!(
                resolve_reranker_user_cap("smoothquant_w8a8", RerankerCapOverride::Unlimited, false),
                None
            );
            assert_eq!(
                resolve_reranker_user_cap("awq_w4a16", RerankerCapOverride::MaxUsers(42), false),
                Some(42)
            );
            assert_eq!(
                parse_cap_override_str("PTA_RERANKER_MAX_USERS", "all"),
                Ok(RerankerCapOverride::Unlimited)
            );
            assert_eq!(
                parse_cap_override_str("PTA_RERANKER_MAX_USERS", "none"),
                Ok(RerankerCapOverride::Unlimited)
            );
            assert_eq!(
                parse_cap_override_str("PTA_RERANKER_MAX_USERS", "300"),
                Ok(RerankerCapOverride::MaxUsers(300))
            );
            assert!(parse_cap_override_str("PTA_RERANKER_MAX_USERS", "abc").is_err());
        }

        #[test]
        fn test_proportional_prefix_subsampling_preserves_tier_ratios_and_strict_prefix() {
            // Population: 20 tier-0 (20%), 55 tier-1 (55%), 25 tier-2 (25%) => total 100 users
            let user_ids: Vec<i32> = (1..=100).collect();
            let mut user_tier_map = FxHashMap::default();
            for &uid in &user_ids {
                let tier = if uid <= 20 {
                    0
                } else if uid <= 75 {
                    1
                } else {
                    2
                };
                user_tier_map.insert(uid, tier);
            }

            let sub10 = proportional_tier_stratified_prefix_indices(&user_ids, &user_tier_map, Some(10));
            let sub25 = proportional_tier_stratified_prefix_indices(&user_ids, &user_tier_map, Some(25));
            let sub60 = proportional_tier_stratified_prefix_indices(&user_ids, &user_tier_map, Some(60));

            // Strict prefix nesting: sub(10) == sub(25)[..10] and sub(25) == sub(60)[..25]
            assert_eq!(sub10, sub25[..10], "sub(10) must be an exact prefix of sub(25)");
            assert_eq!(sub25, sub60[..25], "sub(25) must be an exact prefix of sub(60)");

            // Verify tier counts match population proportions within <= 1 user rounding for cap=25
            // Ideal for 25: tier0=5.0, tier1=13.75, tier2=6.25
            let mut counts25 = [0usize; 3];
            for &idx in &sub25 {
                let t = user_tier_map[&user_ids[idx]] as usize;
                counts25[t] += 1;
            }
            assert!(
                (counts25[0] as isize - 5).abs() <= 1
                    && (counts25[1] as isize - 14).abs() <= 1
                    && (counts25[2] as isize - 6).abs() <= 1,
                "Expected tier counts near [5, 14, 6] for cap=25, got {:?}",
                counts25
            );
        }

        #[test]
        fn test_build_stage3_eval_indices_sorts_selected_users_by_user_id_ascending() {
            // Unsorted input user_ids
            let user_ids = vec![50, 12, 99, 3, 41, 7, 88, 22, 15, 64];
            let mut user_tier_map = FxHashMap::default();
            for (i, &uid) in user_ids.iter().enumerate() {
                user_tier_map.insert(uid, (i % 3) as i32);
            }

            let eval_indices = build_stage3_eval_indices(&user_ids, &user_tier_map, Some(6));
            assert_eq!(eval_indices.len(), 6);
            let selected_uids: Vec<i32> = eval_indices.iter().map(|&i| user_ids[i]).collect();
            let mut expected_sorted = selected_uids.clone();
            expected_sorted.sort_unstable();
            assert_eq!(
                selected_uids, expected_sorted,
                "Stage-3 eval subset must be sorted by user_id ascending before micro-batching"
            );
        }

        #[test]
        fn test_phantom_substitution_maps_phantom_to_real_and_back_without_collisions() {
            let mut phantom_to_real = FxHashMap::default();
            phantom_to_real.insert(9001, 101);
            phantom_to_real.insert(9002, 202);

            let slate = vec![9001, 303, 9002, 404];
            let (substituted, rev_map) = apply_phantom_substitution_for_slate(&slate, &phantom_to_real);

            assert_eq!(substituted, vec![101, 303, 202, 404]);
            assert_eq!(rev_map.get(&101), Some(&9001));
            assert_eq!(rev_map.get(&202), Some(&9002));
        }

        #[test]
        #[should_panic(expected = "DbC violation")]
        fn test_phantom_substitution_panics_on_warm_twin_collision() {
            let mut phantom_to_real = FxHashMap::default();
            phantom_to_real.insert(9002, 202);
            // Warm twin 202 must never co-exist with phantom 9002 after warm-twin exclusion
            let colliding_slate = vec![202, 9002, 303];
            let _ = apply_phantom_substitution_for_slate(&colliding_slate, &phantom_to_real);
        }

        #[test]
        fn test_format_output_location_banner_includes_both_directories() {
            let tmp = tempfile::tempdir().expect("tempdir");
            let summary_dir = tmp.path().join("post_training_analysis_q01_r03_rr01");
            let parquet_dir = tmp.path().join("parquet_metrics_q01_r03_rr01");
            fs::create_dir_all(&summary_dir).expect("create summary_dir");
            fs::create_dir_all(&parquet_dir).expect("create parquet_dir");

            let banner = format_output_location_banner(&summary_dir, &parquet_dir);
            let expected_summary = fs::canonicalize(&summary_dir).unwrap();
            let expected_parquet = fs::canonicalize(&parquet_dir).unwrap();

            assert!(
                banner.contains(&expected_summary.display().to_string()),
                "Banner must contain canonical summary_dir path, got:\n{}",
                banner
            );
            assert!(
                banner.contains(&expected_parquet.display().to_string()),
                "Banner must contain canonical parquet_dir path, got:\n{}",
                banner
            );
        }

        #[test]
        #[should_panic(expected = "DbC violation")]
        fn test_assert_stage3_cutoff_compatible_panics_on_mismatch() {
            assert_stage3_cutoff_compatible(20, 15);
        }

        #[test]
        #[should_panic(expected = "duplicate key")]
        fn test_assert_unique_i32_keys_rejects_duplicates() {
            let df = df!["movie_id" => &[1i32, 2, 2]].expect("df");
            assert_unique_i32_keys(&df, "movie_id", "test_df");
        }

        // ---------------------------------------------------------------------
        // Slice 2 Unit Tests: Data Shifts, Stratified Metrics, Coverage/Gini/Lorenz,
        // Popularity Bias & Diversity (with Parquet & JSON read-back contracts)
        // ---------------------------------------------------------------------

        fn build_tiny_offline_ctx(tmp: &tempfile::TempDir) -> OfflineEvalContext {
            let summary_dir = tmp.path().join("summary");
            let parquet_dir = tmp.path().join("parquet");
            fs::create_dir_all(summary_dir.join("coverage_plots")).unwrap();
            fs::create_dir_all(summary_dir.join("embedding_plots")).unwrap();
            fs::create_dir_all(&parquet_dir).unwrap();

            // 6 movies: ids 101..=106 (2 head=0, 2 torso=1, 2 tail=2), dim=2
            let movie_tiers_df = df![
                "movie_id" => &[101i32, 102, 103, 104, 105, 106],
                "movie_tier" => &[0i32, 0, 1, 1, 2, 2],
            ]
            .unwrap();
            // 3 users: ids 1..=3 (tier 0, 1, 2)
            let user_tiers_df = df![
                "user_id" => &[1i32, 2, 3],
                "user_tier" => &[0i32, 1, 2],
            ]
            .unwrap();

            let pos_train_df = df![
                "user_id" => &[1i32, 1, 2, 2, 3],
                "movie_id" => &[101i32, 101, 102, 103, 105],
                "rating" => &[5i32, 5, 4, 4, 5],
                "timestamp" => &[10i64, 11, 12, 13, 14],
            ]
            .unwrap();
            let full_train_df = df![
                "user_id" => &[1i32, 1, 2, 2, 3, 3],
                "movie_id" => &[101i32, 101, 102, 103, 105, 106],
                "rating" => &[5i32, 5, 4, 4, 5, 1],
                "timestamp" => &[10i64, 11, 12, 13, 14, 15],
            ]
            .unwrap();
            let pos_val_df = pos_train_df.clone();
            let full_val_df = full_train_df.clone();

            // User 1 has pos in tier 0 (101) & tier 2 (105); User 2 has pos in tier 0 (102) only;
            // User 3 has pos in tier 1 (104) only.
            let pos_test_df = df![
                "user_id" => &[1i32, 1, 2, 3],
                "movie_id" => &[101i32, 105, 102, 104],
                "rating" => &[5i32, 5, 4, 5],
                "timestamp" => &[100i64, 101, 102, 103],
            ]
            .unwrap();
            let full_test_df = df![
                "user_id" => &[1i32, 1, 2, 3, 3],
                "movie_id" => &[101i32, 105, 102, 104, 106],
                "rating" => &[5i32, 5, 4, 5, 1],
                "timestamp" => &[100i64, 101, 102, 103, 104],
            ]
            .unwrap();
            let train_history_df = full_train_df.clone();

            // Unit orthogonal/angled 2D embeddings for movies 101..=106
            let movie_catalog_embeddings = Arc::new(vec![
                1.0f32, 0.0, // 101
                0.0, 1.0,    // 102
                -1.0, 0.0,   // 103
                0.0, -1.0,   // 104
                0.70710677, 0.70710677,   // 105
                -0.70710677, -0.70710677, // 106
            ]);

            let movie_tier_map = build_i32_tier_map(&movie_tiers_df, "movie_id", "movie_tier");
            let user_tier_map = build_i32_tier_map(&user_tiers_df, "user_id", "user_tier");

            OfflineEvalContext {
                pos_train_df,
                full_train_df,
                pos_val_df,
                full_val_df,
                pos_test_df,
                full_test_df,
                has_full_test_split: true,
                train_history_df,
                movie_tiers_df,
                user_tiers_df,
                movie_tier_map,
                user_tier_map,
                movie_catalog_embeddings,
                movie_min_id: 101,
                tower_embed_len: 2,
                num_catalog_movies: 6,
                num_catalog_users: 3,
                summary_dir,
                parquet_dir,
            }
        }

        #[test]
        fn test_calc_emd_3_matches_closed_form_analytical_values() {
            // Identical distributions -> EMD = 0.0
            assert!((calc_emd_3(&[0.5, 0.3, 0.2], &[0.5, 0.3, 0.2]) - 0.0).abs() < 1e-12);
            // Polar opposite mass [1, 0, 0] vs [0, 0, 1]: CDFs [1, 1, 1] vs [0, 0, 1] => 0.5*(1+1+0) = 1.0
            assert!((calc_emd_3(&[1.0, 0.0, 0.0], &[0.0, 0.0, 1.0]) - 1.0).abs() < 1e-12);
            // Shift 0.5 mass by 1 bin: [0.5, 0.5, 0.0] vs [0.0, 1.0, 0.0] => 0.5*(0.5 + 0 + 0) = 0.25
            assert!((calc_emd_3(&[0.5, 0.5, 0.0], &[0.0, 1.0, 0.0]) - 0.25).abs() < 1e-12);
        }

        #[test]
        fn test_compute_data_shifts_persists_expected_json_keys_and_shift_flag() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            let (metrics, conclusions) = compute_data_shifts(&ctx).expect("compute_data_shifts");
            assert_eq!(metrics.get("has_full_test_split"), Some(&json!(true)));
            assert!(!conclusions.is_empty());

            // Read back persisted JSON and verify consumer keys
            let on_disk: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("data_shifts.json")).unwrap(),
            )
            .unwrap();
            for key in [
                "has_full_test_split",
                "movie_tier_emd_train_to_test",
                "movie_tier_emd_catalog_to_train",
                "user_tier_emd_train_to_test",
                "P_X_emd_train_to_test",
                "P_Y|X_emd_train_to_test",
                "P_Y_train",
                "P_Y_test",
                "automated_conclusions",
            ] {
                assert!(
                    on_disk.get(key).is_some(),
                    "data_shifts.json missing required key '{}'",
                    key
                );
            }
        }

        #[test]
        fn test_resolve_movie_embeddings_uri_uses_versioned_file_and_fails_fast_when_missing() {
            let tmp = tempfile::tempdir().unwrap();
            let v1_default = tmp.path().join("v1_movie_emb.parquet");
            let v2_file = tmp.path().join("v2_movie_emb.parquet");
            let missing_v3 = tmp.path().join("v3_movie_emb.parquet");
            fs::write(&v1_default, b"v1").unwrap();
            fs::write(&v2_file, b"v2").unwrap();

            // q_ver=2 resolves to v2 file (NOT v1 default)
            let got_v2 = resolve_movie_embeddings_uri(2, &v2_file, v1_default.to_str().unwrap())
                .expect("v2 path exists");
            assert_eq!(got_v2, v2_file.to_string_lossy());

            // q_ver=1 falls back to config default if versioned path missing
            let got_v1 = resolve_movie_embeddings_uri(1, &missing_v3, v1_default.to_str().unwrap())
                .expect("v1 fallback allowed");
            assert_eq!(got_v1, v1_default.to_string_lossy());

            // q_ver=3 MUST fail fast instead of silently mixing v3 queries with v1 movie catalog
            let err = resolve_movie_embeddings_uri(3, &missing_v3, v1_default.to_str().unwrap())
                .expect_err("missing v3 embeddings must fail fast");
            assert!(
                err.contains("PTA_Q_VER=3"),
                "Expected actionable error mentioning PTA_Q_VER=3, got: {}",
                err
            );
        }

        #[test]
        fn test_stratified_metrics_computes_exact_ndcg_mrr_and_null_masks_empty_movie_tiers() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            // k=2 slate:
            // User 1 (gt: 101[t0], 105[t2]): rec=[102, 101] -> hit at rank 2 (101)
            //   Recall=0.5, Prec=0.5, RR=0.5, NDCG = 1/(1+log2(3)) = 0.3868528072345416
            //   Tier 0 (gt:101): hit at rank 2 -> recall_t0=1.0, ndcg_t0=1/log2(3)=0.6309297535714575
            //   Tier 1 (no gt): MUST be Null
            //   Tier 2 (gt:105): miss -> recall_t2=0.0, ndcg_t2=0.0
            // User 2 (gt: 102[t0]): rec=[102, 103] -> hit at rank 1
            //   Recall=1.0, Prec=0.5, NDCG=1.0, RR=1.0; Tier 1 & 2 MUST be Null
            // User 3 (gt: 104[t1]): rec=[101, 102] -> 0 hits
            //   Recall=0.0, Prec=0.0, NDCG=0.0, RR=0.0; Tier 0 & 2 MUST be Null
            let slate = SlateData::from_flat(
                "ranker_2",
                2,
                vec![1, 2, 3],
                vec![102, 101, 102, 103, 101, 102],
            );
            let pq_path = ctx.parquet_dir.join("stratified_metrics_top_2_ranker_2.parquet");
            let res = evaluate_stratified_metrics_for_slate(
                &slate,
                &ctx.pos_test_df,
                &ctx.movie_tier_map,
                &ctx.user_tier_map,
                ctx.num_catalog_movies,
                Some(&pq_path),
            )
            .expect("stratified metrics");

            // Hand-verified closed-form means
            let rec_mean = res.metrics["recall_at_2_mean"].as_f64().unwrap();
            let prec_mean = res.metrics["precision_at_2_mean"].as_f64().unwrap();
            let ndcg_mean = res.metrics["ndcg_at_2_mean"].as_f64().unwrap();
            let mrr_mean = res.metrics["mrr_at_2_mean"].as_f64().unwrap();
            let t0_rec = res.metrics["recall_at_2_mean_movie_tier_0"].as_f64().unwrap();
            let t0_ndcg = res.metrics["ndcg_at_2_mean_movie_tier_0"].as_f64().unwrap();
            let t1_rec = res.metrics["recall_at_2_mean_movie_tier_1"].as_f64().unwrap();
            let t2_rec = res.metrics["recall_at_2_mean_movie_tier_2"].as_f64().unwrap();

            assert!((rec_mean - 0.5).abs() < 1e-12, "Expected recall 0.5, got {}", rec_mean);
            assert!((prec_mean - (1.0 / 3.0)).abs() < 1e-12, "Expected precision 1/3, got {}", prec_mean);
            assert!(
                (ndcg_mean - 0.4622842690781805).abs() < 1e-9,
                "Expected NDCG@2 0.462284269, got {}",
                ndcg_mean
            );
            assert!((mrr_mean - 0.5).abs() < 1e-12, "Expected MRR 0.5, got {}", mrr_mean);
            assert!((t0_rec - 1.0).abs() < 1e-12, "Expected Tier-0 recall 1.0, got {}", t0_rec);
            assert!(
                (t0_ndcg - 0.8154648767857288).abs() < 1e-9,
                "Expected Tier-0 NDCG 0.815464877, got {}",
                t0_ndcg
            );
            assert!(t1_rec.abs() < 1e-12 && t2_rec.abs() < 1e-12);

            assert_eq!(res.metrics["n_samples_movie_tier_0"].as_u64(), Some(2));
            assert_eq!(res.metrics["n_samples_movie_tier_1"].as_u64(), Some(1));
            assert_eq!(res.metrics["n_samples_movie_tier_2"].as_u64(), Some(1));
            assert!(
                res.conclusions.iter().any(|c| c.contains("MRR")),
                "Expected MRR surfacing conclusion"
            );

            // Read back Parquet from disk and assert consumer schema + null-masking
            let read_df = ParquetReader::new(File::open(&pq_path).unwrap()).finish().unwrap();
            for col_name in [
                "user_id",
                "user_tier",
                "recall_global",
                "precision_global",
                "ndcg_global",
                "rr_global",
                "recall_tier_0",
                "recall_tier_1",
                "recall_tier_2",
                "precision_tier_0",
                "precision_tier_1",
                "precision_tier_2",
                "ndcg_tier_0",
                "ndcg_tier_1",
                "ndcg_tier_2",
                "rr_tier_0",
                "rr_tier_1",
                "rr_tier_2",
            ] {
                assert!(
                    read_df.schema().contains(col_name),
                    "Parquet missing required consumer column '{}'",
                    col_name
                );
            }
            assert!(
                read_df.column("recall_tier_1").unwrap().f64().unwrap().get(0).is_none(),
                "User with 0 tier-1 ground-truth positives must have Null recall_tier_1"
            );
            assert!(
                read_df.column("ndcg_tier_2").unwrap().f64().unwrap().get(1).is_none(),
                "User with 0 tier-2 ground-truth positives must have Null ndcg_tier_2"
            );
        }

        #[test]
        fn test_stratified_metrics_zero_signal_guard_emits_no_signal_instead_of_misleading_praise() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            // Every user receives [103, 106], which has zero overlap with any user's held-out positives
            // (u1: {101, 105}, u2: {102}, u3: {104}) -> all user-tier & movie-tier Recall/NDCG = 0.0.
            let zero_hit_slate = SlateData::from_flat(
                "reranker_2_cold_start_movies_only",
                2,
                vec![1, 2, 3],
                vec![103, 106, 103, 106, 103, 106],
            );
            let res = evaluate_stratified_metrics_for_slate(
                &zero_hit_slate,
                &ctx.pos_test_df,
                &ctx.movie_tier_map,
                &ctx.user_tier_map,
                ctx.num_catalog_movies,
                None,
            )
            .expect("zero-hit stratified metrics");

            let joined = res.conclusions.join("\n");
            for expected in [
                "NO SIGNAL / ZERO HITS (USER-TIER RECALL)",
                "NO SIGNAL / ZERO HITS (USER-TIER NDCG)",
                "NO SIGNAL / ZERO HITS (MOVIE-TIER NDCG)",
            ] {
                assert!(
                    joined.contains(expected),
                    "Zero-signal slice must emit '{}', got:\n{}",
                    expected,
                    joined
                );
            }
            for forbidden in [
                "STRONG LIGHT-USER GENERALIZATION",
                "STRONG NICHE USER RANKING",
                "BALANCED ITEM TIER RANKING",
            ] {
                assert!(
                    !joined.contains(forbidden),
                    "Zero-signal slice must NOT emit misleading praise '{}', got:\n{}",
                    forbidden,
                    joined
                );
            }
        }

        #[test]
        fn test_stratified_metrics_missing_tier_coverage_emits_no_signal_instead_of_bias_praise() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            // Evaluate only User 2 (user_tier=1, gt={102 [movie_tier=0]}):
            // n_samples_user_tier_0 == 0, n_samples_user_tier_2 == 0, n_samples_movie_tier_2 == 0,
            // while User 2 hits movie 102 (ndcg_movie_tier_0 = 1.0 > 1e-6).
            // Must NOT emit misleading comparative praise or popularity bias against a 0-sample tier.
            let sparse_slate = SlateData::from_flat("ranker_2_sparse", 2, vec![2], vec![102, 103]);
            let res = evaluate_stratified_metrics_for_slate(
                &sparse_slate,
                &ctx.pos_test_df,
                &ctx.movie_tier_map,
                &ctx.user_tier_map,
                ctx.num_catalog_movies,
                None,
            )
            .expect("sparse-tier stratified metrics");

            let joined = res.conclusions.join("\n");
            for expected in [
                "NO SIGNAL / MISSING TIER COVERAGE (USER-TIER RECALL)",
                "NO SIGNAL / MISSING TIER COVERAGE (USER-TIER NDCG)",
                "NO SIGNAL / MISSING TIER COVERAGE (MOVIE-TIER NDCG)",
            ] {
                assert!(
                    joined.contains(expected),
                    "Missing-tier slice must emit '{}', got:\n{}",
                    expected,
                    joined
                );
            }
            for forbidden in [
                "POPULARITY BIAS DETECTED",
                "STRONG LIGHT-USER GENERALIZATION",
                "STRONG NICHE USER RANKING",
                "BALANCED ITEM TIER RANKING",
            ] {
                assert!(
                    !joined.contains(forbidden),
                    "Missing-tier slice must NOT emit '{}', got:\n{}",
                    forbidden,
                    joined
                );
            }
        }

        #[test]
        fn test_gini_unbiased_and_lorenz_100_match_closed_form_extremes() {
            // Perfect equality: [5, 5, 5, 5] -> Gini = 0.0, Lorenz[79] = 0.80, top_10 = 0.10
            let eq_counts = vec![5u64, 5, 5, 5];
            assert!((calc_gini_unbiased(&eq_counts) - 0.0).abs() < 1e-12);
            let lorenz_eq = calc_lorenz_100(&eq_counts);
            assert!((lorenz_eq[79] - 0.80).abs() < 1e-9);
            assert!(((1.0 - lorenz_eq[89]) - 0.10).abs() < 1e-9);

            // Total monopoly: [0, 0, 0, 10] -> Unbiased Gini = 1.0
            let mono_counts = vec![0u64, 0, 0, 10];
            assert!((calc_gini_unbiased(&mono_counts) - 1.0).abs() < 1e-12);
            let lorenz_mono = calc_lorenz_100(&mono_counts);
            // Anchored at (0,0), (0.25,0), (0.50,0), (0.75,0), (1.0,1.0):
            // at x=0.80 => (0.80 - 0.75)/0.25 = 0.20; at x=0.90 => 0.60 => top_10_share = 0.40
            assert!((lorenz_mono[79] - 0.20).abs() < 1e-9);
            assert!(((1.0 - lorenz_mono[89]) - 0.40).abs() < 1e-9);
        }

        #[test]
        fn test_coverage_writes_item_frequencies_parquet_lorenz_json_and_png() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);
            let slate = SlateData::from_flat(
                "ranker_2",
                2,
                vec![1, 2, 3],
                vec![101, 102, 101, 103, 101, 104],
            );

            let (m, _c) = evaluate_coverage_for_slate(&slate, &ctx).expect("coverage");
            // 4 unique movies out of 6 catalog movies
            let cov = m["coverage_at_2_full_ranker_2"].as_f64().unwrap();
            assert!((cov - (4.0 / 6.0)).abs() < 1e-12);
            assert!(m.contains_key("gini_at_2_full_ranker_2"));
            assert!(m.contains_key("gini_equalized_at_2_user_tier_0_ranker_2"));
            assert!(m.contains_key("uniformity_entropy_at_2_full_ranker_2"));
            assert!(m.contains_key("effective_catalog_size_at_2_full_ranker_2"));
            assert!(m.contains_key("lorenz_at_2_bottom_80_share_ranker_2"));
            assert!(m.contains_key("lorenz_at_2_top_10_share_ranker_2"));

            // Verify persisted Parquet, Lorenz JSON, and PNG
            let pq_path = ctx.parquet_dir.join("item_frequencies_top_2_ranker_2.parquet");
            let pq_df = ParquetReader::new(File::open(&pq_path).unwrap()).finish().unwrap();
            assert_eq!(pq_df.height(), 6, "Must include all 6 catalog items including 0-count items");
            assert!(pq_df.schema().contains("movie_id"));
            assert!(pq_df.schema().contains("movie_tier"));
            assert!(pq_df.schema().contains("retrieval_count"));

            let lorenz_json: Vec<f64> = serde_json::from_reader(
                File::open(ctx.summary_dir.join("lorenz_curve_top_2_ranker_2.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(lorenz_json.len(), 100);

            let png_path = ctx.summary_dir.join("coverage_plots/lorenz_curve_top_2_ranker_2.png");
            assert!(png_path.is_file() && fs::metadata(&png_path).unwrap().len() > 1000);
        }

        #[test]
        fn test_popularity_bias_emits_global_and_per_user_tier_keys_and_parquet() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);
            let lookup = build_popularity_lookup(&ctx).unwrap();
            let slate = SlateData::from_flat(
                "ranker_2",
                2,
                vec![1, 2, 3],
                vec![101, 102, 101, 102, 101, 102],
            );

            let (m, _c) = evaluate_popularity_bias_for_slate(&slate, &lookup, &ctx).unwrap();

            // Hand-verified closed-form values for pos_train counts {101:2, 102:1, 103:1, 105:1}:
            // log2(1+2)=1.5849625007, log2(1+1)=1.0, log2(1+0)=0.0
            let mean_gt = m["mean_ground_truth_log_pop_ranker_2"].as_f64().unwrap();
            let mean_rec = m["mean_retrieved_log_pop_k_2_ranker_2"].as_f64().unwrap();
            let delta_lp = m["delta_log_pop_mean_k_2_ranker_2"].as_f64().unwrap();
            let amp_ratio = m["log_pop_amplification_ratio_k_2_ranker_2"].as_f64().unwrap();
            let raw_delta = m["pop_bias_delta_mean_k_2_ranker_2"].as_f64().unwrap();

            assert!((mean_rec - 1.292481250360578).abs() < 1e-9, "Unexpected mean_rec: {}", mean_rec);
            assert!((mean_gt - 0.7641604167868594).abs() < 1e-9, "Unexpected mean_gt: {}", mean_gt);
            assert!((delta_lp - 0.5283208335737187).abs() < 1e-9, "Unexpected delta_lp: {}", delta_lp);
            assert!((amp_ratio - 1.6913742479088875).abs() < 1e-9, "Unexpected amp_ratio: {}", amp_ratio);
            assert!((raw_delta - (1.0 / 6.0)).abs() < 1e-9, "Unexpected raw_delta: {}", raw_delta);

            for key in [
                "delta_log_pop_std_k_2_ranker_2",
                "pop_bias_hist_mean_ranker_2",
                "pop_bias_rec_mean_k_2_ranker_2",
                "delta_log_pop_mean_k_2_user_tier_0_ranker_2",
                "log_pop_amplification_ratio_k_2_user_tier_2_ranker_2",
                "pop_bias_delta_mean_k_2_user_tier_1_ranker_2",
            ] {
                assert!(m.contains_key(key), "popularity_bias missing required key '{}'", key);
            }

            let pq_path = ctx.parquet_dir.join("popularity_bias_k_2_ranker_2.parquet");
            let pq_df = ParquetReader::new(File::open(&pq_path).unwrap()).finish().unwrap();
            for col_name in [
                "user_id",
                "user_tier",
                "rec_mean_pop",
                "pop_bias_delta",
                "retrieved_log_pop",
                "delta_log_pop",
            ] {
                assert!(pq_df.schema().contains(col_name), "Parquet missing '{}'", col_name);
            }
        }

        #[test]
        fn test_diversity_computes_exact_iud_ild_and_per_user_tier_keys_and_parquet() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);
            let unit_cat = l2_normalize_matrix(&ctx.movie_catalog_embeddings, ctx.tower_embed_len);

            // User 1: [101, 102] (orthogonal -> cos=0 -> ILD=1.0)
            // User 2: [101, 103] (antipodal -> cos=-1 -> ILD=2.0)
            // User 3: [101, 102] (same as User 1 -> ILD=1.0)
            // Pairwise Jaccards:
            //   J(1,3) = 2/2 = 1.0
            //   J(1,2) = 1/3
            //   J(2,3) = 1/3
            // Mean Jaccard = (1 + 1/3 + 1/3)/3 = 5/9 => Global IUD = 4/9
            let slate = SlateData::from_flat(
                "ranker_2",
                2,
                vec![1, 2, 3],
                vec![101, 102, 101, 103, 101, 102],
            );

            let (m, _c) = evaluate_diversity_for_slate(&slate, &unit_cat, &ctx, 500, 200).unwrap();
            let iud = m["interlist_diversity_mean_k_2_ranker_2"].as_f64().unwrap();
            let ild = m["intralist_diversity_mean_k_2_ranker_2"].as_f64().unwrap();
            let exp_rand_j = m["expected_random_jaccard_k_2_ranker_2"].as_f64().unwrap();

            assert!((iud - (4.0 / 9.0)).abs() < 1e-12, "Expected IUD=4/9, got {}", iud);
            assert!((ild - (4.0 / 3.0)).abs() < 1e-6, "Expected ILD=4/3, got {}", ild);
            // E[J_rand] = K / (2M - K) = 2 / (12 - 2) = 0.2
            assert!((exp_rand_j - 0.2).abs() < 1e-12, "Expected E[J_rand]=0.2, got {}", exp_rand_j);

            for key in [
                "interlist_diversity_mean_k_2_user_tier_0_ranker_2",
                "intralist_diversity_mean_k_2_user_tier_2_ranker_2",
                "ild_diversity_ratio_k_2_user_tier_1_ranker_2",
                "jaccard_multiplier_vs_random_k_2_user_tier_0_ranker_2",
                "ild_random_baseline_k_2_ranker_2",
            ] {
                assert!(m.contains_key(key), "diversity_metrics missing required key '{}'", key);
            }

            let pq_path = ctx.parquet_dir.join("diversity_metrics_k_2_ranker_2.parquet");
            let pq_df = ParquetReader::new(File::open(&pq_path).unwrap()).finish().unwrap();
            for col_name in ["user_id", "user_tier", "interlist_diversity", "intralist_diversity"] {
                assert!(pq_df.schema().contains(col_name), "Parquet missing '{}'", col_name);
            }
        }

        // ---------------------------------------------------------------------
        // Slice 3 Unit Tests: Skewness (bias=True), Retrieval & Contextual Hubness,
        // Rank Agreement, Stage-3 Diagnostics, Cold-Start, Hypersphere Geometry,
        // Spherical Fidelity, 8-PNG UMAP/t-SNE Plots & Master Rollups
        // ---------------------------------------------------------------------

        #[test]
        fn test_calc_population_skewness_uses_bias_true_without_sample_adjustment() {
            // Closed-form: [0, 0, 0, 10] -> mean=2.5, m2=18.75, m3=93.75 => g1 = 2/sqrt(3) ≈ 1.154700538
            // (bias=False Fisher-Pearson sample-adjusted would erroneously yield 2.0)
            let skew = calc_population_skewness(&[0.0, 0.0, 0.0, 10.0]);
            let expected = 2.0_f64 / 3.0_f64.sqrt();
            assert!(
                (skew - expected).abs() < 1e-9,
                "Expected population skewness (bias=True) = {:.9}, got {:.9}",
                expected,
                skew
            );
            assert!(
                (skew - 2.0).abs() > 0.5,
                "Must NOT apply bias=False Fisher-Pearson sample adjustment"
            );
        }

        #[test]
        fn test_retrieval_hubness_emits_per_user_tier_nk_and_parquets() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);
            let unit_cat = l2_normalize_matrix(&ctx.movie_catalog_embeddings, ctx.tower_embed_len);
            let unit_users = l2_normalize_matrix(&[1.0f32, 0.0, 0.8, 0.6, 0.9, 0.1], 2);
            let centroid = compute_unit_centroid_f64(&[1, 2, 3], &unit_users, 2);

            let slate = SlateData::from_flat(
                "retrieval_ann_2",
                2,
                vec![1, 2, 3],
                vec![101, 102, 101, 103, 101, 104],
            );

            let (m, _c) = evaluate_retrieval_hubness_for_slate(&slate, &unit_cat, &centroid, &ctx)
                .expect("retrieval hubness");
            assert_eq!(m["hubness_max_nk_k_2_retrieval_ann_2"].as_i64(), Some(3));
            for key in [
                "hubness_skewness_k_2_retrieval_ann_2",
                "hubness_centroid_corr_k_2_retrieval_ann_2",
                "hub_exposure_mean_nk_k_2_retrieval_ann_2",
                "hub_exposure_mean_nk_k_2_user_tier_0_retrieval_ann_2",
                "hub_exposure_mean_nk_k_2_user_tier_1_retrieval_ann_2",
                "hub_exposure_mean_nk_k_2_user_tier_2_retrieval_ann_2",
            ] {
                assert!(m.contains_key(key), "embedding_hubness missing key '{}'", key);
            }

            let u_pq = ParquetReader::new(
                File::open(ctx.parquet_dir.join("hubness_user_stats_k_2_retrieval_ann_2.parquet"))
                    .unwrap(),
            )
            .finish()
            .unwrap();
            for col_name in ["user_id", "user_tier", "avg_slate_nk", "avg_slate_sim_to_centroid"] {
                assert!(u_pq.schema().contains(col_name));
            }
            let i_pq = ParquetReader::new(
                File::open(ctx.parquet_dir.join("hubness_item_stats_k_2_retrieval_ann_2.parquet"))
                    .unwrap(),
            )
            .finish()
            .unwrap();
            for col_name in ["movie_id", "movie_tier", "retrieval_count", "sim_to_user_centroid"] {
                assert!(i_pq.schema().contains(col_name));
            }
        }

        #[test]
        fn test_contextual_hubness_separates_user_anisotropy_and_item_contextual_sim() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            // 2 users, k=2, dim=2:
            // User 1 (tier 0) u=[1, 0], cands=[101:[1,0] (cos=1.0), 102:[0,1] (cos=0.0)] -> aniso=0.5
            // User 2 (tier 1) u=[0, 1], cands=[101:[0,1] (cos=1.0), 103:[1,0] (cos=0.0)] -> aniso=0.5
            // Item 101 appears twice (N_k=2) with mean contextual sim = (1.0+1.0)/2 = 1.0
            // Item 102 appears once (N_k=1) with mean contextual sim = 0.0
            // Item 103 appears once (N_k=1) with mean contextual sim = 0.0
            // => ctx_hubness_mean_sim across unique rec items = (1.0 + 0.0 + 0.0)/3 = 1/3
            // => ctx_hubness_centroid_corr = Pearson([2, 1, 1], [1.0, 0.0, 0.0]) = +1.0!
            let s2 = Stage2Output {
                user_ids: vec![1, 2],
                movie_ids: vec![101, 102, 101, 103],
                scores: vec![0.9, 0.5, 0.8, 0.4],
                user_reprs: vec![1.0, 0.0, 0.0, 1.0],
                cand_reprs: vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
                ranker_top_k: 2,
                out_features: 2,
                all_user_ctx_reprs: HashMap::new(),
                all_movie_ctx_reprs: HashMap::new(),
            };

            let (m, _c) = evaluate_contextual_hubness(&s2, &ctx).expect("contextual hubness");
            let aniso = m["ctx_exposure_mean_anisotropy_ranker_contextual_k_2"].as_f64().unwrap();
            let mean_sim = m["ctx_hubness_mean_sim_ranker_contextual_k_2"].as_f64().unwrap();
            let corr = m["ctx_hubness_centroid_corr_ranker_contextual_k_2"].as_f64().unwrap();

            assert!((aniso - 0.5).abs() < 1e-9, "Expected anisotropy=0.5, got {}", aniso);
            assert!((mean_sim - (1.0 / 3.0)).abs() < 1e-9, "Expected mean_sim=1/3, got {}", mean_sim);
            assert!((corr - 1.0).abs() < 1e-9, "Expected item N_k vs contextual sim r=1.0, got {}", corr);
            assert!(m.contains_key("ctx_exposure_mean_anisotropy_user_tier_0_ranker_contextual_k_2"));
            assert!(m.contains_key("ctx_exposure_mean_nk_user_tier_1_ranker_contextual_k_2"));

            // Verify consumer JSON & Parquet filenames
            let json_on_disk: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("contextual_hubness_k_2.json")).unwrap(),
            )
            .unwrap();
            assert!(json_on_disk.get("metrics").is_some());
            assert!(json_on_disk.get("automated_conclusions").is_some());

            let u_pq = ParquetReader::new(
                File::open(
                    ctx.parquet_dir
                        .join("contextual_hubness_user_stats_k_2_ranker_contextual_k_2.parquet"),
                )
                .unwrap(),
            )
            .finish()
            .unwrap();
            assert!(u_pq.schema().contains("avg_slate_nk"));
            assert!(u_pq.schema().contains("avg_slate_anisotropy"));

            let i_pq = ParquetReader::new(
                File::open(
                    ctx.parquet_dir
                        .join("contextual_hubness_item_stats_k_2_ranker_contextual_k_2.parquet"),
                )
                .unwrap(),
            )
            .finish()
            .unwrap();
            assert!(i_pq.schema().contains("retrieval_count"));
            assert!(i_pq.schema().contains("avg_sim_to_user"));
        }

        #[test]
        fn test_rank_agreement_computes_exact_overlap_and_dense_spearman_rho_with_gaps() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);
            // User 1 (k=5): A=[101, 102, 201, 202, 103], B=[101, 301, 302, 102, 103]
            //   Surviving items: (101, 102, 103) -> overlap = 3/5 = 0.6.
            //   Raw positions have gaps ([1,2,5] vs [1,4,5]), but relative order is identical
            //   => true dense-rank Spearman rho MUST be +1.0 (NOT raw-position Pearson 0.846)!
            // User 2 (k=5): A=[101, 102, 103, 201, 202], B=[103, 301, 102, 302, 101]
            //   Surviving items: (101, 102, 103) -> overlap = 3/5 = 0.6, strictly reversed => rho = -1.0.
            let slate_a = SlateData::from_flat(
                "a",
                5,
                vec![1, 2],
                vec![101, 102, 201, 202, 103, 101, 102, 103, 201, 202],
            );
            let slate_b = SlateData::from_flat(
                "b",
                5,
                vec![1, 2],
                vec![101, 301, 302, 102, 103, 103, 301, 102, 302, 101],
            );

            let (m, _c) = evaluate_rank_agreement(
                &slate_a,
                &slate_b,
                &ctx,
                "rank_agreement_k_5.json",
                "rank_agreement_k_5.parquet",
                "S1->S2",
            )
            .unwrap();
            assert!((m["mean_overlap_at_5"].as_f64().unwrap() - 0.6).abs() < 1e-12);
            assert!((m["mean_spearman_rho_at_5"].as_f64().unwrap() - 0.0).abs() < 1e-12);
            assert!(
                !m.contains_key("mean_spearman_rho"),
                "Must use cutoff-suffixed key mean_spearman_rho_at_<K> instead of bare mean_spearman_rho"
            );

            // Read back Parquet and verify individual dense-rank Spearman values (+1.0 and -1.0)
            let pq = ParquetReader::new(
                File::open(ctx.parquet_dir.join("rank_agreement_k_5.parquet")).unwrap(),
            )
            .finish()
            .unwrap();
            for col_name in ["user_id", "user_tier", "overlap_at_k", "spearman_rho"] {
                assert!(pq.schema().contains(col_name));
            }
            let rhos = pq.column("spearman_rho").unwrap().f64().unwrap();
            assert!(
                (rhos.get(0).unwrap() - 1.0).abs() < 1e-12,
                "Gapped monotone surviving items must yield exact Spearman rho=+1.0, got {:?}",
                rhos.get(0)
            );
            assert!(
                (rhos.get(1).unwrap() + 1.0).abs() < 1e-12,
                "Gapped reversed surviving items must yield exact Spearman rho=-1.0, got {:?}",
                rhos.get(1)
            );

            // Read back JSON from disk and verify consumer schema
            let on_disk: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("rank_agreement_k_5.json")).unwrap(),
            )
            .unwrap();
            assert!(on_disk["metrics"]["mean_overlap_at_5"].is_f64());
            assert!(on_disk["metrics"]["mean_spearman_rho_at_5"].is_f64());
            assert!(on_disk["automated_conclusions"].is_array());
        }

        #[test]
        fn test_reranker_diagnostics_separates_reranked_only_and_cold_start_fallback() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            // 3 users: user 1 (reranked=1, win), user 2 (reranked=1, tie), user 3 (fallback=0, tie)
            let s3 = Stage3Output {
                eval_user_indices: vec![0, 1, 2],
                user_ids: vec![1, 2, 3],
                movie_ids: vec![101, 102, 102, 103, 104, 105],
                scores: vec![0.9, 0.5, 0.8, 0.4, 0.7, 0.3],
                reranked_indicators: vec![1, 1, 0],
                eval_top_k: 2,
                batch_size: 2,
                quantize_mode: "smoothquant_w8a8".to_string(),
                total_inference_ms: 30.0,
            };

            let mut s2_ndcg = FxHashMap::default();
            s2_ndcg.insert(1, 0.4);
            s2_ndcg.insert(2, 0.5);
            s2_ndcg.insert(3, 0.2);
            let mut rr_ndcg = FxHashMap::default();
            rr_ndcg.insert(1, 0.8); // win (+0.4)
            rr_ndcg.insert(2, 0.5); // tie (0.0)
            rr_ndcg.insert(3, 0.2); // fallback (0.0)
            let mut s2_mrr = FxHashMap::default();
            s2_mrr.insert(1, 0.5);
            s2_mrr.insert(2, 1.0);
            s2_mrr.insert(3, 0.0);
            let mut rr_mrr = FxHashMap::default();
            rr_mrr.insert(1, 1.0);
            rr_mrr.insert(2, 1.0);
            rr_mrr.insert(3, 0.0);

            let (m, _c) = evaluate_reranker_diagnostics(&s3, &s2_ndcg, &s2_mrr, &rr_ndcg, &rr_mrr, &ctx)
                .expect("reranker diagnostics");
            assert_eq!(m["n_users_evaluated"].as_u64(), Some(3));
            assert_eq!(m["n_users_reranked"].as_u64(), Some(2));
            assert_eq!(m["n_users_cold_start_fallback"].as_u64(), Some(1));
            assert!((m["ms_per_query"].as_f64().unwrap() - 10.0).abs() < 1e-9);
            assert!((m["reranked_only_ndcg_delta_at_2"].as_f64().unwrap() - 0.2).abs() < 1e-9);
            assert!((m["reranked_only_net_win_rate_vs_s2"].as_f64().unwrap() - 0.5).abs() < 1e-9);
            assert!((m["reranked_only_tie_rate_vs_s2"].as_f64().unwrap() - 0.5).abs() < 1e-9);

            // Verify consumer JSON & Parquet readback
            let diag_json: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("reranker_diagnostics.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(diag_json["quantize_mode"].as_str(), Some("smoothquant_w8a8"));
            assert!(diag_json["metrics"]["all_net_win_rate_vs_s2"].is_f64());

            let pq = ParquetReader::new(
                File::open(ctx.parquet_dir.join("reranker_lift_k_2.parquet")).unwrap(),
            )
            .finish()
            .unwrap();
            for col_name in [
                "user_id",
                "user_tier",
                "s2_ndcg",
                "rr_ndcg",
                "ndcg_delta",
                "s2_mrr",
                "rr_mrr",
                "mrr_delta",
                "win",
                "loss",
                "reranked_indicator",
            ] {
                assert!(pq.schema().contains(col_name), "Parquet missing '{}'", col_name);
            }
        }

        #[test]
        fn test_cold_start_samplers_and_gt_remappers_preserve_row_counts_and_tiers() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            let cs_movies = sample_cold_start_movies(&ctx.pos_test_df, &ctx.movie_tier_map, 10, 1).unwrap();
            assert!(!cs_movies.is_empty());
            let mut m_map = FxHashMap::default();
            m_map.insert(101, 9001);
            let (remapped_m_df, new_m_tiers) =
                remap_cold_start_movies_gt(&ctx.pos_test_df, &ctx.movie_tier_map, &m_map).unwrap();
            assert_eq!(remapped_m_df.height(), ctx.pos_test_df.height());
            assert_eq!(new_m_tiers.get(&9001), ctx.movie_tier_map.get(&101));

            let (cs_users, cs_ts) =
                sample_cold_start_users(&ctx.pos_test_df, &ctx.user_tier_map, 10, 1).unwrap();
            assert_eq!(cs_users.len(), cs_ts.len());
            assert!(!cs_users.is_empty());
            let mut u_map = FxHashMap::default();
            u_map.insert(1, 7001);
            let (remapped_u_df, new_u_tiers) =
                remap_cold_start_users_gt(&ctx.pos_test_df, &ctx.user_tier_map, &u_map).unwrap();
            assert_eq!(remapped_u_df.height(), ctx.pos_test_df.height());
            assert_eq!(new_u_tiers.get(&7001), ctx.user_tier_map.get(&1));
        }

        #[test]
        fn test_sample_cold_start_users_preserves_tier_proportions_with_ge_1_positive() {
            // 100 test users: 20 tier-0 (5 pos each), 50 tier-1 (2 pos each), 30 tier-2 (1 pos each).
            // Requiring >= 1 positive preserves all 30 Light users (Tier 2) instead of starving them.
            let mut uids = Vec::new();
            let mut mids = Vec::new();
            let mut ts = Vec::new();
            let mut user_tier_map = FxHashMap::default();
            for uid in 1..=100i32 {
                let (tier, n_pos) = if uid <= 20 {
                    (0, 5)
                } else if uid <= 70 {
                    (1, 2)
                } else {
                    (2, 1)
                };
                user_tier_map.insert(uid, tier);
                for p in 0..n_pos {
                    uids.push(uid);
                    mids.push(101 + p);
                    ts.push(1000 + (uid as i64) * 10 + (p as i64));
                }
            }
            let pos_df = df![
                "user_id" => &uids,
                "movie_id" => &mids,
                "timestamp" => &ts,
            ]
            .unwrap();

            let (sampled_u, sampled_ts) =
                sample_cold_start_users(&pos_df, &user_tier_map, 20, 1).unwrap();
            assert_eq!(sampled_u.len(), 20);
            assert_eq!(sampled_ts.len(), 20);
            // Output must be sorted by user_id ascending and track min(timestamp) per user
            let mut sorted_u = sampled_u.clone();
            sorted_u.sort_unstable();
            assert_eq!(sampled_u, sorted_u);
            for (&u, &t) in sampled_u.iter().zip(sampled_ts.iter()) {
                assert_eq!(t, 1000 + (u as i64) * 10);
            }

            // Ideal proportional quotas for N=20: tier0=4, tier1=10, tier2=6
            let mut counts = [0usize; 3];
            for &u in &sampled_u {
                counts[user_tier_map[&u] as usize] += 1;
            }
            assert!(
                (counts[0] as isize - 4).abs() <= 1
                    && (counts[1] as isize - 10).abs() <= 1
                    && (counts[2] as isize - 6).abs() <= 1,
                "Expected proportional tier counts near [4, 10, 6], got {:?}",
                counts
            );
        }

        #[test]
        fn test_warm_matched_cold_start_user_slates_align_exact_cohort_and_metrics() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            // Warm outputs cover users [1, 2, 3]; cold-start cohort selects only [1, 3]
            let s1 = Stage1Output {
                user_ids: vec![1, 2, 3],
                timestamps: vec![100, 102, 103],
                user_embeddings: vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
                // k=4 per user
                candidate_ids: vec![
                    102, 101, 103, 105, // u=1 (gt: 101, 105)
                    102, 101, 103, 104, // u=2 (excluded from cohort)
                    101, 102, 103, 104, // u=3 (gt: 104)
                ],
                num_candidates: 4,
                embed_len: 2,
            };
            let s2 = Stage2Output {
                user_ids: vec![1, 2, 3],
                // ranker_top_k = 2
                movie_ids: vec![
                    101, 105, // u=1 -> both gt hits at ranks 1, 2 => Recall@2=1.0, NDCG@2=1.0
                    102, 103, // u=2 (excluded)
                    104, 101, // u=3 -> gt 104 hit at rank 1 => Recall@2=1.0, NDCG@2=1.0
                ],
                scores: vec![0.9, 0.8, 0.9, 0.1, 0.9, 0.1],
                user_reprs: vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
                cand_reprs: vec![1.0; 12],
                ranker_top_k: 2,
                out_features: 2,
                all_user_ctx_reprs: HashMap::new(),
                all_movie_ctx_reprs: HashMap::new(),
            };

            let slates =
                build_warm_matched_cold_start_user_slates(&[1, 3], &s1, Some(&s2), 2, Some(1));
            let tags: Vec<&str> = slates.iter().map(|s| s.tag.as_str()).collect();
            assert_eq!(
                tags,
                vec![
                    "warm_matched_retrieval_ann_4_cold_start_users",
                    "warm_matched_retrieval_ann_2_cold_start_users",
                    "warm_matched_ranker_2_cold_start_users",
                    "warm_matched_retrieval_ann_1_cold_start_users",
                    "warm_matched_ranker_1_cold_start_users",
                ]
            );
            for s in &slates {
                assert_eq!(s.user_ids, vec![1, 3], "Warm-matched slate {} must match exact cohort", s.tag);
            }
            let wm_ranker_2 = slates.iter().find(|s| s.tag == "warm_matched_ranker_2_cold_start_users").unwrap();
            let res = evaluate_stratified_metrics_for_slate(
                wm_ranker_2,
                &ctx.pos_test_df,
                &ctx.movie_tier_map,
                &ctx.user_tier_map,
                ctx.num_catalog_movies,
                None,
            )
            .unwrap();
            assert_eq!(res.metrics["n_samples_global"].as_u64(), Some(2));
            assert!((res.metrics["recall_at_2_mean"].as_f64().unwrap() - 1.0).abs() < 1e-12);
            assert!((res.metrics["ndcg_at_2_mean"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        }

        #[test]
        fn test_warm_twin_excluded_catalog_overwrites_twins_with_anti_aligned_unit_vec() {
            // Warm users point along +x => anti-aligned unit vector MUST be [-1.0, 0.0]
            let anti = compute_anti_aligned_unit_vec(&[1, 2], &[1.0, 0.0, 1.0, 0.0], 2);
            assert!((anti[0] + 1.0).abs() < 1e-6 && anti[1].abs() < 1e-6);

            // Catalog has movies 101..=103; replace 102 with anti-aligned vec and append phantom 104
            let orig_cat = vec![1.0f32, 0.0, 0.0, 1.0, 0.6, 0.8];
            let phantom_emb = vec![0.0f32, -1.0];
            let new_cat =
                build_warm_twin_excluded_catalog(&orig_cat, 101, 2, &[102], &anti, &phantom_emb);
            assert_eq!(new_cat.len(), 8);
            // Slot 0 (101) untouched
            assert_eq!(&new_cat[0..2], &[1.0, 0.0]);
            // Slot 1 (102, warm twin) overwritten with finite anti-aligned unit vector [-1, 0]
            assert!((new_cat[2] + 1.0).abs() < 1e-6 && new_cat[3].abs() < 1e-6);
            // Slot 2 (103) untouched
            assert_eq!(&new_cat[4..6], &[0.6, 0.8]);
            // Slot 3 (104, phantom) appended
            assert_eq!(&new_cat[6..8], &[0.0, -1.0]);

            // Stage-2 catalog preserves authentic original_movie_catalog embeddings for History->User
            // edges while appending phantom embeddings for User->Candidate edges
            let s2_cat = build_stage2_cold_start_catalog(&orig_cat, &phantom_emb);
            assert_eq!(&s2_cat[0..6], &orig_cat[..], "Stage-2 catalog must keep historical embeddings intact");
            assert_eq!(&s2_cat[6..8], &phantom_emb[..]);

            // Degenerate zero-mean user embeddings fall back cleanly to finite unit vector [1, 0]
            let fallback = compute_anti_aligned_unit_vec(&[1, 2], &[1.0, 0.0, -1.0, 0.0], 2);
            assert!((fallback[0] - 1.0).abs() < 1e-6 && fallback[1].abs() < 1e-6);
        }

        #[test]
        fn test_filter_warm_twins_and_truncate_removes_excluded_ids_from_overfetched_slates() {
            let mut excluded = FxHashSet::default();
            excluded.insert(102);
            // 2 users, k_fetch=4, target num_candidates=2
            let raw = vec![102, 101, 104, 103, 105, 102, 106, 101];
            let kept = filter_warm_twins_and_truncate(&raw, 2, 4, 2, &excluded);
            assert_eq!(kept, vec![101, 104, 105, 106]);
        }

        #[test]
        fn test_warm_twin_deficit_retry_recovers_opposite_hemisphere_users_without_panic() {
            let mut excluded = FxHashSet::default();
            excluded.insert(102);
            excluded.insert(103);
            excluded.insert(104);
            // 2 users, k_fetch=3, num_candidates=2:
            //   user 0 gets [101, 102, 105] -> 2 non-excluded (OK)
            //   user 1 gets [102, 103, 104] -> 0 non-excluded (DEFICIT!)
            let raw = vec![101, 102, 105, 102, 103, 104];
            let (mut rows, deficits) =
                filter_warm_twins_collect_deficits(&raw, 2, 3, 2, &excluded);
            assert_eq!(deficits, vec![1]);

            // Wider retry fetch (k_fetch_retry = 5) for deficit user 1 yields 2 non-excluded items
            let retry_raw = vec![102, 103, 104, 106, 107];
            apply_warm_twin_retry_rows(&mut rows, &deficits, &retry_raw, 5, 2, &excluded);
            let finalized = finalize_warm_twin_filtered_slates(&rows, 2, &excluded);
            assert_eq!(finalized, vec![101, 105, 106, 107]);
        }

        #[test]
        fn test_cold_start_movies_only_and_warm_matched_evaluate_identical_user_cohort() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);
            // Sample movie 101 -> phantom 107; only User 1 has 101 in pos_test_df (User 2 has 102, User 3 has 104)
            let mut orig_to_phantom = FxHashMap::default();
            orig_to_phantom.insert(101, 107);
            let (remapped_gt, _remapped_tiers) =
                remap_cold_start_movies_gt(&ctx.pos_test_df, &ctx.movie_tier_map, &orig_to_phantom)
                    .unwrap();

            let mut old_set = FxHashSet::default();
            old_set.insert(101);
            let mut new_set = FxHashSet::default();
            new_set.insert(107);

            let cs_only_gt = filter_pos_df_to_movies(&remapped_gt, &new_set).unwrap();
            let warm_only_gt = filter_pos_df_to_movies(&ctx.pos_test_df, &old_set).unwrap();
            assert_eq!(cs_only_gt.height(), 1);
            assert_eq!(warm_only_gt.height(), 1);

            let s1 = Stage1Output {
                user_ids: vec![1, 2, 3],
                timestamps: vec![100, 102, 103],
                user_embeddings: vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
                candidate_ids: vec![101, 102, 103, 102, 103, 104, 104, 105, 106],
                num_candidates: 3,
                embed_len: 2,
            };
            let s2 = Stage2Output {
                user_ids: vec![1, 2, 3],
                movie_ids: vec![101, 102, 102, 103, 104, 105],
                scores: vec![0.9; 6],
                user_reprs: vec![1.0; 6],
                cand_reprs: vec![1.0; 12],
                ranker_top_k: 2,
                out_features: 2,
                all_user_ctx_reprs: HashMap::new(),
                all_movie_ctx_reprs: HashMap::new(),
            };
            let s3 = Stage3Output {
                eval_user_indices: vec![0, 1],
                user_ids: vec![1, 2],
                movie_ids: vec![101, 102],
                scores: vec![0.9, 0.8],
                reranked_indicators: vec![1, 1],
                eval_top_k: 1,
                batch_size: 2,
                quantize_mode: "smoothquant_w8a8".to_string(),
                total_inference_ms: 10.0,
            };

            let wm_slates = build_warm_matched_cold_start_movie_slates(
                &s1,
                Some(&s2),
                Some(&s3),
                2,
                Some(&[1]),
                Some(1),
            );
            let tags: Vec<&str> = wm_slates.iter().map(|s| s.tag.as_str()).collect();
            assert_eq!(
                tags,
                vec![
                    "warm_matched_retrieval_ann_3_cold_start_movies_only",
                    "warm_matched_retrieval_ann_2_cold_start_movies_only",
                    "warm_matched_ranker_2_cold_start_movies_only",
                    "warm_matched_retrieval_ann_1_cold_start_movies_only",
                    "warm_matched_ranker_1_cold_start_movies_only",
                    "warm_matched_reranker_1_cold_start_movies_only",
                ]
            );

            // When cs_uids contains a user not in warm stage3 (e.g., cs_cap > warm_cap),
            // warm_matched_reranker_* must be omitted rather than silently emitting a mismatched cohort.
            let mismatched_wm = build_warm_matched_cold_start_movie_slates(
                &s1,
                Some(&s2),
                Some(&s3),
                2,
                Some(&[1, 3]), // user 3 not in s3.user_ids=[1, 2]
                Some(1),
            );
            assert!(
                !mismatched_wm
                    .iter()
                    .any(|s| s.tag == "warm_matched_reranker_1_cold_start_movies_only"),
                "Must not emit warm_matched_reranker_* when Stage-3 cohorts are not identical"
            );

            // Persist full cold-start movies JSON + Parquets and read back from disk
            let cs_slates = vec![
                SlateData::from_flat(
                    "retrieval_ann_3_cold_start_movies",
                    3,
                    vec![1, 2, 3],
                    vec![102, 107, 103, 102, 103, 104, 104, 105, 106],
                ),
                SlateData::from_flat(
                    "ranker_2_cold_start_movies",
                    2,
                    vec![1, 2, 3],
                    vec![102, 107, 102, 103, 104, 105],
                ),
            ];
            let (_json_map, _concl_map) = evaluate_and_persist_cold_start_movies(
                &ctx,
                &cs_slates,
                &orig_to_phantom,
                &old_set,
                &new_set,
                ctx.num_catalog_movies,
                &s1,
                Some(&s2),
                Some(&s3),
                2,
                Some(&[1]),
                Some(1),
            )
            .unwrap();

            let on_disk: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("stratified_metrics_cold_start_movies.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                on_disk["ranker_2_cold_start_movies_only"]["metrics"]["n_samples_global"].as_u64(),
                Some(1)
            );
            assert_eq!(
                on_disk["warm_matched_ranker_2_cold_start_movies_only"]["metrics"]["n_samples_global"].as_u64(),
                Some(1)
            );
            assert!(
                (on_disk["ranker_2_cold_start_movies_only"]["metrics"]["ndcg_at_2_mean"]
                    .as_f64()
                    .unwrap()
                    - (1.0 / 3.0_f64.log2()))
                .abs()
                    < 1e-9
            );
            assert!(
                (on_disk["warm_matched_ranker_2_cold_start_movies_only"]["metrics"]["ndcg_at_2_mean"]
                    .as_f64()
                    .unwrap()
                    - 1.0)
                .abs()
                    < 1e-12
            );
            // Verify cold-start blended and pure Parquets exist with consumer schema
            for pq_name in [
                "stratified_metrics_top_2_ranker_2_cold_start_movies.parquet",
                "stratified_metrics_top_2_ranker_2_cold_start_movies_only.parquet",
            ] {
                let pq = ParquetReader::new(File::open(ctx.parquet_dir.join(pq_name)).unwrap())
                    .finish()
                    .unwrap();
                assert!(pq.schema().contains("user_id") && pq.schema().contains("ndcg_global"));
            }
        }

        #[test]
        fn test_cold_start_users_persist_json_and_parquets_with_warm_matched_parity() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);
            let s1 = Stage1Output {
                user_ids: vec![1, 2, 3],
                timestamps: vec![100, 102, 103],
                user_embeddings: vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
                candidate_ids: vec![102, 101, 103, 102, 103, 104, 104, 105, 106],
                num_candidates: 3,
                embed_len: 2,
            };
            let s2 = Stage2Output {
                user_ids: vec![1, 2, 3],
                movie_ids: vec![101, 105, 102, 103, 104, 105],
                scores: vec![0.9; 6],
                user_reprs: vec![1.0; 6],
                cand_reprs: vec![1.0; 12],
                ranker_top_k: 2,
                out_features: 2,
                all_user_ctx_reprs: HashMap::new(),
                all_movie_ctx_reprs: HashMap::new(),
            };
            // Cold-start cohort = orig users [1, 3] mapped to phantoms [4, 5]
            let mut orig_to_phantom = FxHashMap::default();
            orig_to_phantom.insert(1, 4);
            orig_to_phantom.insert(3, 5);
            let cs_slates = vec![
                SlateData::from_flat(
                    "retrieval_ann_3_cold_start_users",
                    3,
                    vec![4, 5],
                    vec![102, 103, 101, 101, 102, 104],
                ),
                SlateData::from_flat(
                    "ranker_2_cold_start_users",
                    2,
                    vec![4, 5],
                    vec![102, 101, 101, 104],
                ),
            ];

            let _ = evaluate_and_persist_cold_start_users(
                &ctx,
                &cs_slates,
                &[1, 3],
                &orig_to_phantom,
                &s1,
                Some(&s2),
                2,
                Some(1),
            )
            .unwrap();

            let on_disk: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("stratified_metrics_cold_start_users.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                on_disk["ranker_2_cold_start_users"]["metrics"]["n_samples_global"].as_u64(),
                Some(2)
            );
            assert_eq!(
                on_disk["warm_matched_ranker_2_cold_start_users"]["metrics"]["n_samples_global"].as_u64(),
                Some(2)
            );
            assert!(on_disk["warm_matched_ranker_1_cold_start_users"]["metrics"]["ndcg_at_1_mean"].is_f64());

            let pq = ParquetReader::new(
                File::open(
                    ctx.parquet_dir
                        .join("stratified_metrics_top_2_ranker_2_cold_start_users.parquet"),
                )
                .unwrap(),
            )
            .finish()
            .unwrap();
            assert_eq!(pq.height(), 2);
            assert!(pq.schema().contains("user_id") && pq.schema().contains("ndcg_global"));
        }

        #[test]
        fn test_spherical_fidelity_computes_exact_r_bar_banerjee_kappa_and_angles() {
            // 3 multi-occurrence movies + 1 single-occurrence movie in dim=2:
            // Movie 101: [1, 0], [1, 0]   -> R_bar = 1.0, angle = 0 deg
            // Movie 102: [1, 0], [0, 1]   -> R_bar = sqrt(2)/2, Banerjee kappa = 3/sqrt(2), angle = 45 deg
            // Movie 104: [0, 1], [-1, 0]  -> R_bar = sqrt(2)/2, Banerjee kappa = 3/sqrt(2), angle = 45 deg
            // Movie 103: [-1, 0]          -> single occurrence (excluded from multi-occ averages)
            let mut ctx_map: HashMap<i32, Vec<Vec<f32>>> = HashMap::new();
            ctx_map.insert(101, vec![vec![1.0, 0.0], vec![1.0, 0.0]]);
            ctx_map.insert(102, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
            ctx_map.insert(104, vec![vec![0.0, 1.0], vec![-1.0, 0.0]]);
            ctx_map.insert(103, vec![vec![-1.0, 0.0]]);

            let fid = compute_spherical_fidelity(&ctx_map, 2, "Movie", None, None, None);
            assert_eq!(fid.metrics["n_unique_entities"].as_u64(), Some(4));
            assert_eq!(fid.metrics["n_multi_occurrence_entities"].as_u64(), Some(3));

            let expected_r_avg = (1.0 + 2.0 * std::f64::consts::FRAC_1_SQRT_2) / 3.0;
            let expected_kappa_med = 3.0 / 2.0_f64.sqrt();
            assert!(
                (fid.metrics["mean_resultant_length_avg"].as_f64().unwrap() - expected_r_avg).abs()
                    < 1e-6
            );
            assert!(
                (fid.metrics["vmf_kappa_median"].as_f64().unwrap() - expected_kappa_med).abs() < 1e-6,
                "Expected median Banerjee kappa {:.6}, got {:?}",
                expected_kappa_med,
                fid.metrics["vmf_kappa_median"]
            );
            assert!(
                (fid.metrics["mean_angle_deg_avg"].as_f64().unwrap() - 30.0).abs() < 1e-6
            );
            assert!(
                (fid.metrics["pct_high_fidelity_r_ge_090"].as_f64().unwrap() - (1.0 / 3.0)).abs()
                    < 1e-9
            );
            // Must NOT embed automated_conclusions inside the pure numeric metric map
            assert!(!fid.metrics.contains_key("automated_conclusions"));
        }

        #[test]
        fn test_spherical_fidelity_single_context_invariant_sets_pct_high_fidelity_to_one() {
            let mut single_ctx: HashMap<i32, Vec<Vec<f32>>> = HashMap::new();
            single_ctx.insert(1, vec![vec![1.0, 0.0]]);
            single_ctx.insert(2, vec![vec![0.0, 1.0]]);

            let fid = compute_spherical_fidelity(&single_ctx, 2, "User", None, None, Some("candidate_subgraph_perturbation"));
            assert_eq!(fid.metrics["n_unique_entities"].as_u64(), Some(2));
            assert_eq!(fid.metrics["n_multi_occurrence_entities"].as_u64(), Some(0));
            assert!((fid.metrics["mean_resultant_length_avg"].as_f64().unwrap() - 1.0).abs() < 1e-12);
            assert!((fid.metrics["mean_resultant_length_p10"].as_f64().unwrap() - 1.0).abs() < 1e-12);
            assert!(
                (fid.metrics["pct_high_fidelity_r_ge_090"].as_f64().unwrap() - 1.0).abs() < 1e-12,
                "Single-context cohort with R_bar=1.0 MUST set pct_high_fidelity_r_ge_090=1.0"
            );
            assert!(
                fid.metrics["pct_context_polysemous_r_lt_070"].as_f64().unwrap().abs() < 1e-12
            );
        }

        #[test]
        fn test_spherical_fidelity_detects_candidate_subgraph_invariance_for_gatv2_users() {
            // Two users whose 3 perturbed candidate-subgraph representations are bit-identical
            // => n_multi = 2, R_bar = 1.0 >= 0.999999, mean_angle_deg_avg = 0.0 < 1e-4
            let mut identical_ctx: HashMap<i32, Vec<Vec<f32>>> = HashMap::new();
            identical_ctx.insert(1, vec![vec![1.0, 0.0], vec![1.0, 0.0], vec![1.0, 0.0]]);
            identical_ctx.insert(2, vec![vec![0.0, 1.0], vec![0.0, 1.0], vec![0.0, 1.0]]);

            let user_fid = compute_spherical_fidelity(
                &identical_ctx,
                2,
                "User",
                None,
                None,
                Some("candidate_subgraph_perturbation"),
            );
            let user_joined = user_fid.conclusions.join("\n");
            assert!(
                user_joined.contains("[CANDIDATE-SUBGRAPH INVARIANT — GATv2 User]"),
                "Expected candidate-subgraph invariance conclusion for GATv2 User, got:\n{}",
                user_joined
            );
            assert!(
                user_joined.contains("unidirectional message passing")
                    && user_joined.contains("sub-history slicing"),
                "Expected unidirectional message passing & sub-history slicing diagnosis, got:\n{}",
                user_joined
            );
            assert!(
                !user_joined.contains("[HIGH DIRECTIONAL STABILITY"),
                "Invariant GATv2 User cohort must not emit generic HIGH DIRECTIONAL STABILITY, got:\n{}",
                user_joined
            );

            // Contrast: identical cross-user Movie occurrences (context_mode = None) retain HIGH DIRECTIONAL STABILITY
            let movie_fid = compute_spherical_fidelity(&identical_ctx, 2, "Movie", None, None, None);
            let movie_joined = movie_fid.conclusions.join("\n");
            assert!(
                movie_joined.contains("[HIGH DIRECTIONAL STABILITY — GATv2 Movie]"),
                "Expected HIGH DIRECTIONAL STABILITY for cross-user GATv2 Movie cohort, got:\n{}",
                movie_joined
            );
            assert!(!movie_joined.contains("[CANDIDATE-SUBGRAPH INVARIANT"));
        }

        #[test]
        fn test_candidate_subgraph_perturbation_and_per_user_tier_fidelity() {
            // 12 catalog movies: 4 head (101..104, tier 0), 4 torso (105..108, tier 1), 4 tail (109..112, tier 2)
            let catalog_ids: Vec<i32> = (101..=112).collect();
            let mut movie_tier_map = FxHashMap::default();
            for &m in &catalog_ids {
                let tier = if m <= 104 {
                    0
                } else if m <= 108 {
                    1
                } else {
                    2
                };
                movie_tier_map.insert(m, tier);
            }
            let user_ids = vec![1, 2, 3];
            let mut user_tier_map = FxHashMap::default();
            user_tier_map.insert(1, 0);
            user_tier_map.insert(2, 1);
            user_tier_map.insert(3, 2);

            // num_candidates = 4 -> half = 2 warm ANN + 2 Torso/Tail for Context 2; 4 uniform catalog for Context 3
            let warm_cands = vec![
                101, 102, 103, 104, // u=1
                102, 103, 104, 101, // u=2
                103, 104, 101, 102, // u=3
            ];
            let (ctx2, ctx3) = build_candidate_subgraph_perturbations(
                &user_ids,
                &warm_cands,
                4,
                &catalog_ids,
                &movie_tier_map,
            );
            assert_eq!(ctx2.len(), 12);
            assert_eq!(ctx3.len(), 12);

            for u_idx in 0..3 {
                let c2_row = &ctx2[u_idx * 4..(u_idx + 1) * 4];
                let c3_row = &ctx3[u_idx * 4..(u_idx + 1) * 4];
                // First 2 items of Context 2 match Warm ANN top-2
                assert_eq!(&c2_row[..2], &warm_cands[u_idx * 4..u_idx * 4 + 2]);
                // Remaining 2 items of Context 2 come strictly from Torso/Tail (tier 1 or 2)
                for &mid in &c2_row[2..] {
                    assert!(
                        matches!(movie_tier_map[&mid], 1 | 2),
                        "Context 2 tail slot must be movie_tier 1 or 2, got {} (tier {})",
                        mid,
                        movie_tier_map[&mid]
                    );
                }
                // All 4 items unique in both Context 2 and Context 3
                let s2: FxHashSet<i32> = c2_row.iter().copied().collect();
                let s3: FxHashSet<i32> = c3_row.iter().copied().collect();
                assert_eq!(s2.len(), 4);
                assert_eq!(s3.len(), 4);
            }

            // Stack 3 contexts per user (dim=2):
            // u=1 (tier 0): stable [1,0], [1,0], [1,0] -> R_bar = 1.0, angle = 0 deg
            // u=2 (tier 1): [1,0], [0,1], [1,0] -> resultant=[2,1], norm=sqrt(5), R_bar=sqrt(5)/3
            // u=3 (tier 2): [1,0], [0,1], [0,1] -> resultant=[1,2], norm=sqrt(5), R_bar=sqrt(5)/3
            let ctx1_u = vec![1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0];
            let ctx2_u = vec![1.0f32, 0.0, 0.0, 1.0, 0.0, 1.0];
            let ctx3_u = vec![1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0];
            let stacked = stack_user_context_reprs(&user_ids, &[&ctx1_u, &ctx2_u, &ctx3_u], 2);
            let fid = compute_spherical_fidelity(
                &stacked,
                2,
                "User",
                Some(&user_tier_map),
                Some("user_tier"),
                Some("candidate_subgraph_perturbation"),
            );
            assert_eq!(fid.metrics["n_unique_entities"].as_u64(), Some(3));
            assert_eq!(fid.metrics["n_multi_occurrence_entities"].as_u64(), Some(3));
            assert!((fid.metrics["mean_resultant_length_user_tier_0"].as_f64().unwrap() - 1.0).abs() < 1e-6);
            assert!(fid.metrics["mean_angle_deg_user_tier_0"].as_f64().unwrap().abs() < 1e-6);
            let expected_r12 = 5.0_f64.sqrt() / 3.0;
            assert!(
                (fid.metrics["mean_resultant_length_user_tier_1"].as_f64().unwrap() - expected_r12)
                    .abs()
                    < 1e-6
            );
            assert!(
                (fid.metrics["mean_resultant_length_user_tier_2"].as_f64().unwrap() - expected_r12)
                    .abs()
                    < 1e-6
            );
            assert!(fid.metrics["mean_angle_deg_user_tier_2"].as_f64().unwrap() > 10.0);
            assert!(!fid.metrics.contains_key("automated_conclusions"));
        }

        #[test]
        fn test_gatv2_geometry_suite_persists_perturbation_mode_and_uses_context1_users() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);
            let unit_cat = l2_normalize_matrix(&ctx.movie_catalog_embeddings, ctx.tower_embed_len);
            // Warm Stage-1 users (3 users, dim=2)
            let s1 = Stage1Output {
                user_ids: vec![1, 2, 3],
                timestamps: vec![100, 102, 103],
                user_embeddings: vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
                candidate_ids: vec![101, 102, 102, 103, 104, 105],
                num_candidates: 2,
                embed_len: 2,
            };
            let unit_s1_users = l2_normalize_matrix(&s1.user_embeddings, 2);

            // Context-1 GATv2 user_reprs align PERFECTLY with movies (u1=[1,0]=m101, u2=[0,1]=m102, u3=[0,-1]=m104)
            // Contexts 2 & 3 point orthogonally/antipodally so if hypersphere geometry mistakenly used
            // perturbed mean user vectors instead of Context-1 user_reprs, alignment_global would jump > 0.5!
            let ctx1_users = vec![1.0f32, 0.0, 0.0, 1.0, 0.0, -1.0];
            let ctx2_users = vec![0.0f32, 1.0, -1.0, 0.0, 1.0, 0.0];
            let ctx3_users = vec![0.0f32, -1.0, 1.0, 0.0, -1.0, 0.0];
            let perturbed_users =
                stack_user_context_reprs(&[1, 2, 3], &[&ctx1_users, &ctx2_users, &ctx3_users], 2);

            let mut movie_ctx: HashMap<i32, Vec<Vec<f32>>> = HashMap::new();
            movie_ctx.insert(101, vec![vec![1.0, 0.0], vec![1.0, 0.0]]);
            movie_ctx.insert(102, vec![vec![0.0, 1.0], vec![0.0, 1.0]]);
            movie_ctx.insert(104, vec![vec![0.0, -1.0], vec![0.0, -1.0]]);

            let s2 = Stage2Output {
                user_ids: vec![1, 2, 3],
                movie_ids: vec![101, 102, 102, 104, 104, 101],
                scores: vec![0.9; 6],
                user_reprs: ctx1_users,
                cand_reprs: vec![1.0; 12],
                ranker_top_k: 2,
                out_features: 2,
                all_user_ctx_reprs: perturbed_users,
                all_movie_ctx_reprs: movie_ctx,
            };

            let geom =
                run_geometry_and_plot_suites(&ctx, &s1, Some(&s2), &unit_cat, &unit_s1_users)
                    .expect("geometry suite");

            // Context-1 alignment for (1,101), (2,102), (3,104) MUST be 0.0 (not polluted by Contexts 2 & 3)
            let gatv2_align = geom.hypersphere_json["gatv2"]["metrics"]["alignment_global"]
                .as_f64()
                .unwrap();
            assert!(
                gatv2_align.abs() < 1e-6,
                "GATv2 hypersphere alignment must use Context-1 user_reprs (expected 0.0), got {}",
                gatv2_align
            );

            // Read back gatv2_spherical_fidelity.json from disk and verify full consumer schema
            let on_disk: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("gatv2_spherical_fidelity.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                on_disk["user_fidelity_context_mode"].as_str(),
                Some("candidate_subgraph_perturbation")
            );
            assert_eq!(
                on_disk["GATv2_spherical_fidelity_user"]["n_multi_occurrence_entities"].as_u64(),
                Some(3)
            );
            for key in [
                "mean_resultant_length_user_tier_0",
                "mean_resultant_length_user_tier_1",
                "mean_resultant_length_user_tier_2",
                "mean_angle_deg_user_tier_0",
                "mean_angle_deg_user_tier_1",
                "mean_angle_deg_user_tier_2",
            ] {
                assert!(
                    on_disk["GATv2_spherical_fidelity_user"].get(key).is_some(),
                    "gatv2_spherical_fidelity.json user map missing '{}'",
                    key
                );
            }
            assert!(on_disk["GATv2_spherical_fidelity_user"].get("automated_conclusions").is_none());
            assert!(on_disk["GATv2_spherical_fidelity_movie"].get("automated_conclusions").is_none());
            assert!(on_disk["cross_modality_geometry"]["modality_gap_l2"].is_f64());

            // Read back hypersphere_geometry.json and twotower_embedding_diagnostics.json from disk
            let hyper_disk: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("hypersphere_geometry.json")).unwrap(),
            )
            .unwrap();
            for space in ["twotower", "gatv2"] {
                for key in [
                    "uniformity_global_item",
                    "uniformity_global_user",
                    "alignment_global",
                    "hubness_item_k20_skewness",
                    "hubness_item_k20_antihub_pct",
                ] {
                    assert!(
                        hyper_disk[space]["metrics"][key].is_f64(),
                        "hypersphere_geometry.json['{}']['metrics'] missing '{}'",
                        space,
                        key
                    );
                }
            }
            assert!(
                hyper_disk["gatv2"]["metrics"]["alignment_global"]
                    .as_f64()
                    .unwrap()
                    .abs()
                    < 1e-6
            );

            let tt_disk: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("twotower_embedding_diagnostics.json")).unwrap(),
            )
            .unwrap();
            assert!(tt_disk["cross_modality_geometry"]["modality_gap_l2"].is_f64());
            assert!(tt_disk["cross_modality_geometry"]["user_top1_movie_sim"].is_f64());
        }

        #[test]
        fn test_hypersphere_geometry_computes_exact_uniformity_alignment_and_writes_parquets() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            // 4 orthonormal-square unit movies (101..=104): every movie has neighbor d^2 = [2, 4, 2]
            // Exact Wang & Isola log-uniformity (t=2): ln((2*exp(-4) + exp(-8)) / 3) = -4.3963490138...
            let movie_ids = vec![101, 102, 103, 104];
            let unit_movies = vec![1.0f32, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
            // Users: 1=[1,0] (gt 101 -> d^2=0), 2=[0,1] (gt 102 -> d^2=0), 3=[1,0] (gt 104=[0,-1] -> d^2=2)
            // => alignment_global = (0 + 0 + 2)/3 = 2/3, alignment_n_pairs = 3
            let unit_users = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 0.0];

            let (geo_m, _geo_c) = evaluate_hypersphere_geometry(
                "twotower",
                &[1, 2, 3],
                &unit_users,
                &movie_ids,
                &unit_movies,
                2,
                &ctx,
            )
            .expect("hypersphere geometry");

            let expected_item_uni = ((2.0 * (-4.0_f64).exp() + (-8.0_f64).exp()) / 3.0).ln();
            let got_item_uni = geo_m["uniformity_global_item"].as_f64().unwrap();
            let got_align = geo_m["alignment_global"].as_f64().unwrap();

            assert!(
                (got_item_uni - expected_item_uni).abs() < 1e-6,
                "Expected item uniformity {:.6}, got {:.6}",
                expected_item_uni,
                got_item_uni
            );
            assert!(
                (got_align - (2.0 / 3.0)).abs() < 1e-6,
                "Expected alignment_global 2/3, got {:.6}",
                got_align
            );
            assert_eq!(geo_m["alignment_n_pairs"].as_u64(), Some(3));
            assert!(geo_m.contains_key("hubness_item_k20_skewness"));
            assert!(geo_m.contains_key("hubness_item_k20_antihub_pct"));

            let u_pq = ParquetReader::new(
                File::open(ctx.parquet_dir.join("user_embedding_hubness_twotower.parquet")).unwrap(),
            )
            .finish()
            .unwrap();
            for col_name in ["user_id", "user_tier", "user_uniformity_potential", "user_pos_alignment"] {
                assert!(u_pq.schema().contains(col_name));
            }
            let m_pq = ParquetReader::new(
                File::open(ctx.parquet_dir.join("movie_embedding_hubness_twotower.parquet")).unwrap(),
            )
            .finish()
            .unwrap();
            for col_name in [
                "movie_id",
                "movie_tier",
                "movie_uniformity_potential",
                "movie_knn_hubness_k20",
                "movie_pos_alignment",
            ] {
                assert!(m_pq.schema().contains(col_name));
            }
        }

        #[test]
        fn test_render_embedding_diagnostic_plots_generates_all_8_pngs_per_modality() {
            let tmp = tempfile::tempdir().unwrap();
            let mut ctx = build_tiny_offline_ctx(&tmp);
            // Expand to 12 synthetic users and 12 synthetic movies in 4D for non-trivial UMAP/t-SNE
            let dim = 4usize;
            let mut u_ids = Vec::new();
            let mut u_embs = Vec::new();
            let mut m_ids = Vec::new();
            let mut m_embs = Vec::new();
            let mut rng = SplitMix64::new(99);
            for i in 0..12 {
                let uid = (i + 1) as i32;
                let mid = (101 + i) as i32;
                u_ids.push(uid);
                m_ids.push(mid);
                ctx.user_tier_map.insert(uid, (i % 3) as i32);
                ctx.movie_tier_map.insert(mid, (i % 3) as i32);
                for _ in 0..dim {
                    u_embs.push(((rng.next_u64() % 1000) as f32) / 500.0 - 1.0);
                    m_embs.push(((rng.next_u64() % 1000) as f32) / 500.0 - 1.0);
                }
            }
            let unit_u = l2_normalize_matrix(&u_embs, dim);
            let unit_m = l2_normalize_matrix(&m_embs, dim);
            let cross = compute_cross_modality_geometry(&unit_u, &unit_m, dim);

            for root_name in ["tower_embed", "gatv2_embed"] {
                let written = render_embedding_diagnostic_plots(
                    root_name, &u_ids, &unit_u, &m_ids, &unit_m, dim, &cross, &ctx, 50, 20, 30,
                )
                .expect("render 8 embedding PNGs");
                assert_eq!(written.len(), 8, "Expected exactly 8 PNG plots for {}", root_name);
                for p in &written {
                    assert!(
                        p.is_file() && fs::metadata(p).unwrap().len() > 1000,
                        "Expected non-empty PNG at {:?}",
                        p
                    );
                }
            }
        }

        #[test]
        fn test_master_summary_rollups_match_consumer_schema_nesting() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            let meta = AnalysisMetadata {
                analysis_type: "Stage1Stage2Stage3".to_string(),
                query_version_num: 1,
                ranker_version_num: Some(3),
                reranker_version_num: Some(1),
                num_candidates: 100,
                ranker_top_k: Some(20),
                reranker_top_k: Some(5),
                reranker_quantize_mode: Some("smoothquant_w8a8".to_string()),
                n_users_total: 100,
                n_users_reranked_eval: 50,
                reranker_active_rate: 0.96,
                evaluated_slates: vec![EvaluatedSlateMeta {
                    tag: "reranker_5".to_string(),
                    k: 5,
                    n_users: 50,
                }],
            };

            let mut ds_metrics = serde_json::Map::new();
            ds_metrics.insert("has_full_test_split".to_string(), json!(true));
            ds_metrics.insert("movie_tier_emd_train_to_test".to_string(), json!(0.01));
            ds_metrics.insert("automated_conclusions".to_string(), json!(["must be stripped"]));

            let empty_map = serde_json::Map::new();
            let mut fid_json = serde_json::Map::new();
            fid_json.insert(
                "GATv2_spherical_fidelity_movie".to_string(),
                json!({"mean_resultant_length_avg": 0.92}),
            );
            let fid_concl = vec![
                "Movie fidelity stable".to_string(),
                "User fidelity stable".to_string(),
            ];
            let cross_concl = vec!["Stage-2 NDCG lift positive".to_string()];

            let inp = MasterRollupInputs {
                analysis_meta: &meta,
                data_shifts_metrics: &ds_metrics,
                data_shifts_conclusions: &["Shift stable".to_string()],
                strat_json: &empty_map,
                cov_json: &empty_map,
                pop_json: &empty_map,
                div_json: &empty_map,
                hub_json: &empty_map,
                hypersphere_json: &empty_map,
                twotower_diag_json: &empty_map,
                csm_json: &empty_map,
                csu_json: &empty_map,
                ctx_hub_metrics: Some(&empty_map),
                ctx_hub_conclusions: Some(&["Ctx ok".to_string()]),
                rank_agree_s12_metrics: Some(&empty_map),
                rank_agree_s12_conclusions: Some(&["S12 ok".to_string()]),
                gatv2_fidelity_json: Some(&fid_json),
                gatv2_fidelity_conclusions: Some(&fid_concl),
                reranker_diag_metrics: Some(&empty_map),
                reranker_diag_conclusions: Some(&["S3 ok".to_string()]),
                rank_agree_s23_metrics: Some(&empty_map),
                rank_agree_s23_conclusions: Some(&["S23 ok".to_string()]),
                cross_metric_conclusions: &cross_concl,
            };
            write_master_summary_rollups(&ctx.summary_dir, &inp).unwrap();

            let sm: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("summary_metrics.json")).unwrap(),
            )
            .unwrap();
            for key in [
                "analysis_metadata",
                "data_shifts",
                "stratified_metrics",
                "coverage",
                "popularity_bias",
                "diversity_metrics",
                "embedding_hubness",
                "hypersphere_geometry",
                "twotower_embedding_diagnostics",
                "cold_start_movies",
                "cold_start_users",
                "contextual_hubness",
                "rank_agreement",
                "gatv2_spherical_fidelity",
                "reranker_diagnostics",
                "reranker_rank_agreement",
            ] {
                assert!(sm.get(key).is_some(), "summary_metrics.json missing '{}'", key);
            }
            assert_eq!(sm["data_shifts"]["has_full_test_split"], json!(true));
            assert!(
                sm["data_shifts"].get("automated_conclusions").is_none(),
                "summary_metrics.json['data_shifts'] must omit automated_conclusions"
            );

            let sc: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("summary_conclusions.json")).unwrap(),
            )
            .unwrap();
            for key in [
                "analysis_metadata",
                "executive_summary",
                "cross_metric_analysis",
                "data_shifts",
                "stratified_metrics",
                "coverage_and_gini",
                "popularity_bias",
                "diversity_metrics",
                "embedding_hubness",
                "hypersphere_geometry",
                "cold_start_movies",
                "cold_start_users",
                "contextual_hubness",
                "rank_agreement_and_churn",
                "gatv2_spherical_fidelity",
                "reranker_diagnostics",
                "reranker_rank_agreement_and_churn",
            ] {
                assert!(sc.get(key).is_some(), "summary_conclusions.json missing '{}'", key);
            }
            assert!(
                sc["gatv2_spherical_fidelity"].is_array(),
                "summary_conclusions.json['gatv2_spherical_fidelity'] must be a flat Vec<String>"
            );

            // Also verify cross_metric_analysis.json on disk
            let cm: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("cross_metric_analysis.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(cm["analysis_type"].as_str(), Some("Stage1Stage2Stage3"));
            assert_eq!(
                cm["cross_metric_conclusions"].as_array().map(|a| a.len()),
                Some(1)
            );
        }

        #[test]
        fn test_master_summary_rollups_surfaces_gatv2_fidelity_in_executive_summary() {
            let tmp = tempfile::tempdir().unwrap();
            let ctx = build_tiny_offline_ctx(&tmp);

            let meta = AnalysisMetadata {
                analysis_type: "Stage1Stage2".to_string(),
                query_version_num: 1,
                ranker_version_num: Some(3),
                reranker_version_num: None,
                num_candidates: 100,
                ranker_top_k: Some(20),
                reranker_top_k: None,
                reranker_quantize_mode: None,
                n_users_total: 100,
                n_users_reranked_eval: 0,
                reranker_active_rate: 0.0,
                evaluated_slates: vec![],
            };
            let empty_map = serde_json::Map::new();
            let mut fid_json = serde_json::Map::new();
            fid_json.insert(
                "GATv2_spherical_fidelity_movie".to_string(),
                json!({"mean_resultant_length_avg": 0.94}),
            );
            let movie_concl =
                "[HIGH DIRECTIONAL STABILITY — GATv2 Movie] Mean R_bar=0.9400.".to_string();
            let user_concl =
                "[CANDIDATE-SUBGRAPH INVARIANT — GATv2 User] Mean R_bar=1.000000.".to_string();
            let fid_concl = vec![movie_concl.clone(), user_concl.clone()];
            let cross_concl = vec!["[STAGE-2 RANKING LIFT] Ranker@20 vs ANN@20: NDCG +0.0500.".to_string()];

            let inp = MasterRollupInputs {
                analysis_meta: &meta,
                data_shifts_metrics: &empty_map,
                data_shifts_conclusions: &[],
                strat_json: &empty_map,
                cov_json: &empty_map,
                pop_json: &empty_map,
                div_json: &empty_map,
                hub_json: &empty_map,
                hypersphere_json: &empty_map,
                twotower_diag_json: &empty_map,
                csm_json: &empty_map,
                csu_json: &empty_map,
                ctx_hub_metrics: Some(&empty_map),
                ctx_hub_conclusions: Some(&[]),
                rank_agree_s12_metrics: Some(&empty_map),
                rank_agree_s12_conclusions: Some(&[]),
                gatv2_fidelity_json: Some(&fid_json),
                gatv2_fidelity_conclusions: Some(&fid_concl),
                reranker_diag_metrics: None,
                reranker_diag_conclusions: None,
                rank_agree_s23_metrics: None,
                rank_agree_s23_conclusions: None,
                cross_metric_conclusions: &cross_concl,
            };
            write_master_summary_rollups(&ctx.summary_dir, &inp).unwrap();

            let sc: Value = serde_json::from_reader(
                File::open(ctx.summary_dir.join("summary_conclusions.json")).unwrap(),
            )
            .unwrap();
            let exec: Vec<&str> = sc["executive_summary"]
                .as_array()
                .expect("executive_summary must be array")
                .iter()
                .filter_map(|v| v.as_str())
                .collect();
            assert!(
                exec.contains(&cross_concl[0].as_str()),
                "executive_summary must surface cross_metric_analysis conclusions, got: {:?}",
                exec
            );
            assert!(
                exec.contains(&movie_concl.as_str()),
                "executive_summary must surface GATv2 movie spherical fidelity conclusion, got: {:?}",
                exec
            );
            assert!(
                exec.contains(&user_concl.as_str()),
                "executive_summary must surface GATv2 user spherical fidelity conclusion, got: {:?}",
                exec
            );
        }

        #[test]
        fn test_cross_modality_geometry_matches_closed_form_gap_and_top1_sim() {
            // Users all at [1, 0], movies all at [0, 1] => gap_l2 = sqrt(2), top1_sim = 0.0
            let unit_users = vec![1.0f32, 0.0, 1.0, 0.0];
            let unit_movies = vec![0.0f32, 1.0, 0.0, 1.0];
            let geom = compute_cross_modality_geometry(&unit_users, &unit_movies, 2);
            let gap = geom["modality_gap_l2"].as_f64().unwrap();
            let top1 = geom["user_top1_movie_sim"].as_f64().unwrap();
            let top15 = geom["user_top15_movie_sim"].as_f64().unwrap();

            assert!(
                (gap - std::f64::consts::SQRT_2).abs() < 1e-6,
                "Expected modality_gap_l2 = sqrt(2), got {}",
                gap
            );
            assert!(top1.abs() < 1e-6, "Expected top1_sim = 0.0, got {}", top1);
            assert!(top15.abs() < 1e-6, "Expected top15_sim = 0.0, got {}", top15);
        }

        #[test]
        fn test_synthesize_cross_metric_analysis_covers_all_five_diagnostic_axes() {
            let mut strat = serde_json::Map::new();
            strat.insert(
                "retrieval_ann_100".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.50}}),
            );
            strat.insert(
                "retrieval_ann_20".to_string(),
                json!({"metrics": {"recall_at_20_mean": 0.30, "ndcg_at_20_mean": 0.20, "mrr_at_20_mean": 0.35}}),
            );
            strat.insert(
                "ranker_20".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.32, "mrr_at_20_mean": 0.55}}),
            );

            let mut cov = serde_json::Map::new();
            cov.insert(
                "ranker_20".to_string(),
                json!({"metrics": {"gini_at_20_full_ranker_20": 0.82}}),
            );
            let mut pop = serde_json::Map::new();
            pop.insert(
                "ranker_20".to_string(),
                json!({"metrics": {"log_pop_amplification_ratio_k_20_ranker_20": 1.25}}),
            );
            let mut hub = serde_json::Map::new();
            hub.insert(
                "ranker_20".to_string(),
                json!({"metrics": {"hubness_skewness_k_20_ranker_20": 3.0, "hubness_centroid_corr_k_20_ranker_20": 0.20}}),
            );

            let mut ra12 = serde_json::Map::new();
            ra12.insert("mean_overlap_at_20".to_string(), json!(0.55));
            ra12.insert("mean_spearman_rho_at_20".to_string(), json!(0.30));

            let mut ra23 = serde_json::Map::new();
            ra23.insert("mean_overlap_at_5".to_string(), json!(0.60));
            ra23.insert("mean_spearman_rho_at_5".to_string(), json!(0.40));

            let mut rr_diag = serde_json::Map::new();
            rr_diag.insert("reranked_only_ndcg_delta_at_5".to_string(), json!(0.02));
            rr_diag.insert("reranked_only_mrr_delta_at_5".to_string(), json!(0.03));
            rr_diag.insert("reranked_only_net_win_rate_vs_s2".to_string(), json!(0.08));

            let mut csm = serde_json::Map::new();
            csm.insert(
                "retrieval_ann_100_cold_start_movies".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.45}}),
            );
            csm.insert(
                "retrieval_ann_20_cold_start_movies".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.15}}),
            );
            csm.insert(
                "ranker_20_cold_start_movies".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.25}}),
            );
            csm.insert(
                "ranker_5_cold_start_movies".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.18}}),
            );
            csm.insert(
                "reranker_5_cold_start_movies".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.21}}),
            );
            csm.insert(
                "retrieval_ann_100_cold_start_movies_only".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.20}}),
            );
            csm.insert(
                "warm_matched_retrieval_ann_100_cold_start_movies_only".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.50}}),
            );
            csm.insert(
                "retrieval_ann_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.08}}),
            );
            csm.insert(
                "ranker_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.12}}),
            );
            csm.insert(
                "warm_matched_ranker_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.30}}),
            );
            csm.insert(
                "ranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.09}}),
            );
            csm.insert(
                "reranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.11}}),
            );

            let mut csu = serde_json::Map::new();
            csu.insert(
                "retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.30}}),
            );
            csu.insert(
                "warm_matched_retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.40}}),
            );
            csu.insert(
                "retrieval_ann_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.10}}),
            );
            csu.insert(
                "ranker_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.16}}),
            );
            csu.insert(
                "warm_matched_ranker_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.32}}),
            );

            let conclusions = synthesize_cross_metric_analysis(
                AnalysisType::Stage1Stage2Stage3,
                100,
                20,
                Some(5),
                &strat,
                &cov,
                &pop,
                &hub,
                Some(&ra12),
                Some(&ra23),
                Some(&rr_diag),
                &csm,
                &csu,
            );
            let joined = conclusions.join("\n");
            for expected_marker in [
                "[STAGE-1 FUNNEL RETENTION]",
                "[STAGE-2 RANKING LIFT]",
                "[STAGE-1->2 CHURN VS LIFT]",
                "[BIAS VS HUBNESS DIAGNOSIS",
                "[STAGE-3 RERANKER LIFT",
                "[STAGE-2->3 CHURN VS LIFT]",
                "[COLD-START MOVIES PURE-ITEM RETENTION]",
                "[COLD-START MOVIES RETENTION]",
                "[COLD-START USERS RETENTION]",
                "[COLD-START MOVIES STAGE-2 LIFT]",
                "[COLD-START USERS STAGE-2 LIFT]",
                "[COLD-START MOVIES STAGE-3 LIFT]",
                "[ITEM VS USER COLD-START BOTTLENECK]",
            ] {
                assert!(
                    joined.contains(expected_marker),
                    "Cross-metric synthesis missing '{}'. Got:\n{}",
                    expected_marker,
                    joined
                );
            }
            // Pure matched-cohort movie retention = 0.20 / 0.50 = 40.0% vs paired warm-matched user = 0.30 / 0.40 = 75.0%
            // => Item cold-start MUST be diagnosed as the bottleneck (whereas blended 90% vs 60% would invert it!)
            assert!(
                joined.contains("Item cold-start is the primary cold-start bottleneck"),
                "Matched-cohort bottleneck must use pure cold-start-items-only (40%) vs paired user (75%), got:\n{}",
                joined
            );
            assert!(
                joined.contains("paired warm-matched"),
                "Cold-start user retention must reference paired warm-matched baseline, got:\n{}",
                joined
            );
        }

        #[test]
        fn test_cross_metric_stage1_item_id_memorization_and_neutral_blended_label() {
            // Pure Recall@100 retention = 0.20 / 0.50 = 40% (< 85%) while blended = 0.46 / 0.50 = 92% (>= 85%).
            // Under Stage1 (even if reranker_top_k=Some(5) is passed), Stage-1 item ID memorization and
            // neutral blended labeling MUST fire, while Stage-2 and Stage-3 root causes MUST stay silent.
            let mut strat = serde_json::Map::new();
            strat.insert(
                "retrieval_ann_100".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.50}}),
            );
            let mut csm = serde_json::Map::new();
            csm.insert(
                "retrieval_ann_100_cold_start_movies_only".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.20}}),
            );
            csm.insert(
                "warm_matched_retrieval_ann_100_cold_start_movies_only".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.50}}),
            );
            csm.insert(
                "retrieval_ann_100_cold_start_movies".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.46}}),
            );
            csm.insert(
                "ranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.0}}),
            );
            csm.insert(
                "reranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.0}}),
            );
            let empty = serde_json::Map::new();

            let conclusions = synthesize_cross_metric_analysis(
                AnalysisType::Stage1,
                100,
                20,
                Some(5),
                &strat,
                &empty,
                &empty,
                &empty,
                None,
                None,
                None,
                &csm,
                &empty,
            );
            let joined = conclusions.join("\n");
            assert!(
                joined.contains("[COLD-START MOVIES STAGE-1 ROOT CAUSE — ITEM ID MEMORIZATION]"),
                "Expected Stage-1 item ID memorization root cause, got:\n{}",
                joined
            );
            let blended = conclusions
                .iter()
                .find(|l| l.starts_with("[COLD-START MOVIES RETENTION]"))
                .expect("Missing blended cold-start movies retention line");
            assert!(
                blended.contains("(Blended — includes warm items)") && !blended.contains("(Resilient)"),
                "Blended line must be neutral when pure-item retention < 0.85, got: {}",
                blended
            );
            assert!(
                !joined.contains("ZERO-EDGE CANDIDATE STARVATION")
                    && !joined.contains("UPSTREAM FUNNEL STARVATION"),
                "AnalysisType::Stage1 must not emit Stage-2/3 root causes, got:\n{}",
                joined
            );
        }

        #[test]
        fn test_cross_metric_stage2_movie_starvation_fires_on_low_retention_alone_without_at100() {
            // Pure Stage-2 NDCG@20 retention = 0.06 / 0.30 = 20% (< 25%), positive Stage-2 lift (+0.02),
            // and @100 keys omitted -> must still flag ZERO-EDGE CANDIDATE STARVATION.
            let mut csm = serde_json::Map::new();
            csm.insert(
                "retrieval_ann_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.04}}),
            );
            csm.insert(
                "ranker_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.06}}),
            );
            csm.insert(
                "warm_matched_ranker_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.30}}),
            );
            let empty = serde_json::Map::new();

            let conclusions = synthesize_cross_metric_analysis(
                AnalysisType::Stage1Stage2,
                100,
                20,
                None,
                &empty,
                &empty,
                &empty,
                &empty,
                None,
                None,
                None,
                &csm,
                &empty,
            );
            assert!(
                conclusions
                    .iter()
                    .any(|c| c.contains("[COLD-START MOVIES STAGE-2 ROOT CAUSE — ZERO-EDGE CANDIDATE STARVATION]")),
                "Expected Stage-2 zero-edge starvation on retention < 0.25 alone, got:\n{}",
                conclusions.join("\n")
            );
        }

        #[test]
        fn test_cross_metric_stage2_movie_starvation_fires_on_non_positive_lift_alone() {
            // Pure Stage-2 NDCG@20 retention = 0.12 / 0.30 = 40% (>= 25%), but lift = 0.12 - 0.12 = 0.0 (<= 0.0)
            // -> must flag ZERO-EDGE CANDIDATE STARVATION via the non-positive lift branch alone.
            let mut csm = serde_json::Map::new();
            csm.insert(
                "retrieval_ann_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.12}}),
            );
            csm.insert(
                "ranker_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.12}}),
            );
            csm.insert(
                "warm_matched_ranker_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.30}}),
            );
            let empty = serde_json::Map::new();

            let conclusions = synthesize_cross_metric_analysis(
                AnalysisType::Stage1Stage2,
                100,
                20,
                None,
                &empty,
                &empty,
                &empty,
                &empty,
                None,
                None,
                None,
                &csm,
                &empty,
            );
            assert!(
                conclusions
                    .iter()
                    .any(|c| c.contains("[COLD-START MOVIES STAGE-2 ROOT CAUSE — ZERO-EDGE CANDIDATE STARVATION]")),
                "Expected Stage-2 zero-edge starvation on lift <= 0 alone, got:\n{}",
                conclusions.join("\n")
            );
        }

        #[test]
        fn test_cross_metric_stage3_upstream_funnel_starvation_requires_both_slates_near_zero() {
            let empty = serde_json::Map::new();

            // Case A: Both ranker_5 and reranker_5 pure-item NDCG <= 1e-6 -> MUST fire
            let mut both_zero = serde_json::Map::new();
            both_zero.insert(
                "ranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.0, "n_samples_global": 50}}),
            );
            both_zero.insert(
                "reranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.0, "n_samples_global": 50}}),
            );
            let out_both = synthesize_cross_metric_analysis(
                AnalysisType::Stage1Stage2Stage3,
                100,
                20,
                Some(5),
                &empty,
                &empty,
                &empty,
                &empty,
                None,
                None,
                None,
                &both_zero,
                &empty,
            );
            assert!(
                out_both
                    .iter()
                    .any(|c| c.contains("[COLD-START MOVIES STAGE-3 ROOT CAUSE — UPSTREAM FUNNEL STARVATION]")),
                "Expected Stage-3 upstream funnel starvation when both slates <= 1e-6, got:\n{}",
                out_both.join("\n")
            );

            // Case B: Half-zero (ranker_5 == 0.0, reranker_5 == 0.05) -> MUST NOT fire
            let mut half_zero = serde_json::Map::new();
            half_zero.insert(
                "ranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.0, "n_samples_global": 50}}),
            );
            half_zero.insert(
                "reranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.05, "n_samples_global": 50}}),
            );
            let out_half = synthesize_cross_metric_analysis(
                AnalysisType::Stage1Stage2Stage3,
                100,
                20,
                Some(5),
                &empty,
                &empty,
                &empty,
                &empty,
                None,
                None,
                None,
                &half_zero,
                &empty,
            );
            assert!(
                !out_half.iter().any(|c| c.contains("UPSTREAM FUNNEL STARVATION")),
                "Half-zero Stage-3 slice must NOT fire upstream funnel starvation, got:\n{}",
                out_half.join("\n")
            );
        }

        #[test]
        fn test_cross_metric_stage2_user_attenuation_fires_on_retention_drop_alone() {
            // Recall@100 retention = 0.32 / 0.40 = 80%, Stage-2 NDCG@20 retention = 0.15 / 0.30 = 50%
            // (drop = 30 pp > 20 pp), while Stage-2 lift = 0.15 - 0.12 = +0.03 (>= 0.005).
            let mut csu = serde_json::Map::new();
            csu.insert(
                "retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.32}}),
            );
            csu.insert(
                "warm_matched_retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.40}}),
            );
            csu.insert(
                "retrieval_ann_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.12}}),
            );
            csu.insert(
                "ranker_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.15}}),
            );
            csu.insert(
                "warm_matched_ranker_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.30}}),
            );
            let empty = serde_json::Map::new();

            let conclusions = synthesize_cross_metric_analysis(
                AnalysisType::Stage1Stage2,
                100,
                20,
                None,
                &empty,
                &empty,
                &empty,
                &empty,
                None,
                None,
                None,
                &empty,
                &csu,
            );
            assert!(
                conclusions
                    .iter()
                    .any(|c| c.contains("[COLD-START USERS STAGE-2 ROOT CAUSE — EMPTY-HISTORY GRAPH ATTENUATION]")),
                "Expected empty-history attenuation on >20pp retention drop alone, got:\n{}",
                conclusions.join("\n")
            );
        }

        #[test]
        fn test_cross_metric_stage2_user_attenuation_fires_on_low_lift_alone() {
            // Recall@100 retention = 80%, Stage-2 NDCG@20 retention = 75% (drop = 5 pp <= 20 pp),
            // while Stage-2 lift = 0.225 - 0.223 = +0.002 (< 0.005).
            let mut csu = serde_json::Map::new();
            csu.insert(
                "retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.32}}),
            );
            csu.insert(
                "warm_matched_retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.40}}),
            );
            csu.insert(
                "retrieval_ann_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.223}}),
            );
            csu.insert(
                "ranker_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.225}}),
            );
            csu.insert(
                "warm_matched_ranker_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.300}}),
            );
            let empty = serde_json::Map::new();

            let conclusions = synthesize_cross_metric_analysis(
                AnalysisType::Stage1Stage2,
                100,
                20,
                None,
                &empty,
                &empty,
                &empty,
                &empty,
                None,
                None,
                None,
                &empty,
                &csu,
            );
            assert!(
                conclusions
                    .iter()
                    .any(|c| c.contains("[COLD-START USERS STAGE-2 ROOT CAUSE — EMPTY-HISTORY GRAPH ATTENUATION]")),
                "Expected empty-history attenuation on Stage-2 lift < 0.005 alone, got:\n{}",
                conclusions.join("\n")
            );
        }

        #[test]
        fn test_cross_metric_guards_zero_warm_baseline_and_empty_eval_cohorts() {
            // Zero warm baselines (0.0 / 0.0) and empty cold-start cohorts (n_samples_global == 0)
            // MUST NOT emit contradictory labels, bogus 0.0% bottleneck verdicts, or starvation root causes.
            let mut strat = serde_json::Map::new();
            strat.insert(
                "retrieval_ann_100".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.50}}),
            );
            let mut csm = serde_json::Map::new();
            csm.insert(
                "retrieval_ann_100_cold_start_movies_only".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.0, "n_samples_global": 10}}),
            );
            csm.insert(
                "warm_matched_retrieval_ann_100_cold_start_movies_only".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.0, "n_samples_global": 10}}),
            );
            csm.insert(
                "retrieval_ann_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.0, "n_samples_global": 0}}),
            );
            csm.insert(
                "ranker_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.0, "n_samples_global": 0}}),
            );
            csm.insert(
                "ranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.0, "n_samples_global": 0}}),
            );
            csm.insert(
                "reranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.0, "n_samples_global": 0}}),
            );

            let mut csu = serde_json::Map::new();
            csu.insert(
                "retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.0, "n_samples_global": 10}}),
            );
            csu.insert(
                "warm_matched_retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.0, "n_samples_global": 10}}),
            );
            csu.insert(
                "retrieval_ann_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.0, "n_samples_global": 0}}),
            );
            csu.insert(
                "ranker_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.0, "n_samples_global": 0}}),
            );

            let empty = serde_json::Map::new();
            let conclusions = synthesize_cross_metric_analysis(
                AnalysisType::Stage1Stage2Stage3,
                100,
                20,
                Some(5),
                &strat,
                &empty,
                &empty,
                &empty,
                None,
                None,
                None,
                &csm,
                &csu,
            );
            let joined = conclusions.join("\n");
            assert!(
                joined.contains("N/A (Zero Warm Baseline)"),
                "Zero warm baseline must report N/A (Zero Warm Baseline), got:\n{}",
                joined
            );
            for forbidden in [
                "ID-Memorization Risk",
                "Weak Zero-History Generalization",
                "ITEM ID MEMORIZATION",
                "ZERO-EDGE CANDIDATE STARVATION",
                "UPSTREAM FUNNEL STARVATION",
                "EMPTY-HISTORY GRAPH ATTENUATION",
                "[ITEM VS USER COLD-START BOTTLENECK]",
            ] {
                assert!(
                    !joined.contains(forbidden),
                    "Zero warm baseline / empty cohort must NOT emit '{}', got:\n{}",
                    forbidden,
                    joined
                );
            }
        }

        #[test]
        fn test_synthesize_cross_metric_analysis_healthy_cold_start_omits_starvation_root_causes() {
            let mut strat = serde_json::Map::new();
            strat.insert(
                "retrieval_ann_100".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.50}}),
            );
            strat.insert(
                "ranker_20".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.30}}),
            );

            // Healthy pure-item retention (90%), positive Stage-2 lift (+0.08) & 80% NDCG retention,
            // non-zero Stage-3 @5 NDCG, and healthy cold-start user Stage-2 lift (+0.05) & 75% NDCG retention.
            let mut csm = serde_json::Map::new();
            csm.insert(
                "retrieval_ann_100_cold_start_movies_only".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.45}}),
            );
            csm.insert(
                "warm_matched_retrieval_ann_100_cold_start_movies_only".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.50}}),
            );
            csm.insert(
                "retrieval_ann_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.16}}),
            );
            csm.insert(
                "ranker_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.24}}),
            );
            csm.insert(
                "warm_matched_ranker_20_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.30}}),
            );
            csm.insert(
                "ranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.15}}),
            );
            csm.insert(
                "reranker_5_cold_start_movies_only".to_string(),
                json!({"metrics": {"ndcg_at_5_mean": 0.18}}),
            );
            csm.insert(
                "retrieval_ann_100_cold_start_movies".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.46}}),
            );

            let mut csu = serde_json::Map::new();
            csu.insert(
                "retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.32}}),
            );
            csu.insert(
                "warm_matched_retrieval_ann_100_cold_start_users".to_string(),
                json!({"metrics": {"recall_at_100_mean": 0.40}}),
            );
            csu.insert(
                "retrieval_ann_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.175}}),
            );
            csu.insert(
                "ranker_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.225}}),
            );
            csu.insert(
                "warm_matched_ranker_20_cold_start_users".to_string(),
                json!({"metrics": {"ndcg_at_20_mean": 0.300}}),
            );

            let empty = serde_json::Map::new();
            let conclusions = synthesize_cross_metric_analysis(
                AnalysisType::Stage1Stage2Stage3,
                100,
                20,
                Some(5),
                &strat,
                &empty,
                &empty,
                &empty,
                None,
                None,
                None,
                &csm,
                &csu,
            );
            let joined = conclusions.join("\n");

            for unexpected in [
                "ITEM ID MEMORIZATION",
                "ZERO-EDGE CANDIDATE STARVATION",
                "UPSTREAM FUNNEL STARVATION",
                "EMPTY-HISTORY GRAPH ATTENUATION",
            ] {
                assert!(
                    !joined.contains(unexpected),
                    "Healthy cold-start cohort must NOT emit '{}', got:\n{}",
                    unexpected,
                    joined
                );
            }
            let blended_line = conclusions
                .iter()
                .find(|line| line.starts_with("[COLD-START MOVIES RETENTION]"))
                .expect("Missing blended cold-start movies retention line");
            assert!(
                blended_line.contains("(Resilient)"),
                "Healthy blended cold-start line should retain (Resilient), got: {}",
                blended_line
            );
        }
    }
}
