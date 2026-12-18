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
//!   - `contextual_hubness_k_<K>.json`          Stage-2 GATv2 user->top-K anisotropy (global & per user-tier), item centroid sim & N_k
//!   - `rank_agreement_k_<K>[_reranker].json`   Stage-1->2 and Stage-2->3 slate overlap & Spearman rho
//!   - `reranker_diagnostics.json`              Stage-3 latency, fallback rate, NDCG/MRR delta, win/loss/tie & net win rates
//!   - `stratified_metrics_cold_start_*.json`   OOV=0 phantom movie & zero-history user simulations (full @100/@20/@5 ladder)
//!   - `twotower_embedding_diagnostics.json`    Stage-1 spherical summary + cross-modality gap (emitted unconditionally)
//!   - `gatv2_spherical_fidelity.json`          Stage-2 all-context multi-occurrence directional stability + cross-modality gap
//!   - `hypersphere_geometry.json`              Wang & Isola Uniformity, Alignment & intrinsic k=20 hubness (TwoTower + GATv2)
//!   - `cross_metric_analysis.json`             Cross-stage lift, churn-vs-lift, bias-vs-hubness & cold-start diagnoses
//!   - `summary_metrics.json` / `summary_conclusions.json`  Master rollup & executive summary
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
//!        * `ctx_hubness_mean_sim` & `ctx_hubness_centroid_corr`: item-level contextual cosine
//!          similarity to the global user centroid and its correlation with item N_k.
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
//!    - GATv2 spherical fidelity aggregates ALL contextual `(entity_id, embedding)` occurrences
//!      emitted across Stage-2 `RankerResponse` batches (for both users and movies):
//!        * Mean Resultant Length R_bar (mean & P10; >= 0.90 directionally stable, 0.75-0.90
//!          contextual adaptation, < 0.75 polysemous; `pct_high_fidelity_r_ge_090` &
//!          `pct_context_polysemous_r_lt_070`), Banerjee et al. (2005) vMF kappa (median),
//!          and geodesic angle stats (mean, P90, robust MAD).
//!    - Cross-modality geometry: Modality Centroid Gap ||u_bar - m_bar||_2 and Mean User->Top1
//!      / Top15 Movie Cosine Similarity.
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
//!     - OOV=0 phantom movies (~501 tier-stratified movies with >= 5 test positives evaluated
//!       against all warm users at @100/@20 and proportionally capped users at @5; >= 85%
//!       Recall@100 retention = resilient).
//!     - OOV=0 zero-history users (up to 167/tier with >= 5 test positives; Stage 3 asserts
//!       instant Stage-2 fallback `reranked_indicator == 0`; >= 65% retention = strong
//!       demographic generalization). Note: Light users (Tier 2) rarely have >= 5 held-out
//!       test positives, so `n_samples_user_tier_2` in cold-start users is typically small.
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
//!    | Cold-Start Users (@100/@20/@5) |   ~348 | >= 0.150   | Good global & Power/Mid-tier power     |
//!    |   - Light user tier (Tier 2)   |    ~14 | >= 0.75+   | (n~167/tier); Light tier is purely     |
//!    |                                |        |            | directional/exploratory only.          |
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
use std::{env, fs, io};

use polars::prelude::{LazyFrame, PolarsResult};
use serde::{Deserialize, Serialize};

pub mod helper {
    // Include helper functions directly
    include!("helper.rs");
    include!("helper_users.rs");
}

use crate::helper::{
    get_bin_dir, get_config_json_uri, get_movie_tiers_df, get_user_tiers_df,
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
    movies_path: String,         // URI to movies parquet file
    query_version_num: i64,      // version number for Stage-1 TwoTowerDNN
    ranker_version_num: i64,     // version number for Stage-2 GraphRanker
    reranker_version_num: i64,   // version number for Stage-3 Qwen-Reranker
    analysis_type: AnalysisType, // funnel depth to execute and analyze
    /// Optional explicit cap on users evaluated through Stage-3 reranker (proportional tier-stratified prefix).
    /// When `None`, a quantize-mode-aware default is chosen from `reranker_metadata.quantize_mode`
    /// (`"smoothquant_w8a8"` -> 250, `"fp32"` -> 1000, `"awq_w4a16"` -> all users,
    /// unrecognized mode -> conservative 250).
    reranker_max_users_override: Option<usize>,
    /// Optional explicit cap on users evaluated through Stage-3 reranker for cold-start movie simulation.
    /// When `None`, defaults by `quantize_mode` (`"smoothquant_w8a8"` / unrecognized -> 150,
    /// `"fp32"` -> 400, `"awq_w4a16"` -> 1000).
    reranker_cold_start_max_users_override: Option<usize>,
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
        let reranker_max_users_override: Option<usize> =
            parse_env_opt_usize("PTA_RERANKER_MAX_USERS", None);
        let reranker_cold_start_max_users_override: Option<usize> =
            parse_env_opt_usize("PTA_RERANKER_COLD_START_MAX_USERS", None);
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
        let movie_embeddings_uri: String = config.movie_embeddings_path.clone();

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
            test_full_uris.push(u.as_str());
        }
        if let Some(u) = ratings_map.get("test_disliked") {
            test_full_uris.push(u.as_str());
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
    use std::collections::{HashMap, HashSet};
    use std::error::Error;
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    use plotters::prelude::*;
    use polars::df;
    use polars::prelude::*;
    use rayon::prelude::*;
    use rustc_hash::FxHashMap;
    use serde::{Deserialize, Serialize};
    use tonic::{Request, Status};

    use super::*;
    use crate::helper::get_unique_user_and_first_timestamp;
    use inference_engine::embeddings_ann::Searcher;
    use inference_engine::model_client::CandidateModelClient;
    use inference_engine::pb::recommender_service_server::RecommenderService;
    use inference_engine::pb::{
        CandidatesResponse, MoviesRequest, RankerResponse, RerankerResponse, UsersRequest,
    };
    use inference_engine::ranker_model_metadata::RankerModelMetadata;
    use inference_engine::reranker_model_metadata::RerankerModelMetadata;
    use inference_engine::tensorflow::serving::model_spec::VersionChoice;
    use inference_engine::user_history::UserHistory;
    use inference_engine::util::get_top_k_desc_diagnostic;

    /// Deterministic production entrypoint for the full real-data post-training analysis.
    /// Do NOT rename this function or add `#[ignore]`.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_analysis() -> Result<(), Box<dyn Error>> {
        let _harness = TestHarness::new().await;
        // TODO: Implement the post-training evaluation suite, persist all JSON/Parquet/PNG
        // artifacts under `bin/`, print the output-directory stdout banner, and add `mod unit_tests`.
        todo!("Implement post-training evaluation suite")
    }
}
