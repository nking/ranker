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
//!        - `PTA_RERANKER_MAX_USERS`            (usize or "none"/"all", default: none)
//!        - `PTA_RERANKER_COLD_START_MAX_USERS` (usize or "none"/"all", default: none)
//!        - `PTA_RERANKER_BATCH_SIZE`           (usize or "none"/"all", default: none)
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
//! JSON Reports (`post_training_analysis_<suffix>/`):
//!   - `analysis_metadata.json`                 Funnel mode, versions, cutoffs, Stage-3 sample/active rates
//!   - `data_shifts.json`                       Train/Val/Test & Catalog tier EMDs + shift taxonomy
//!   - `stratified_metrics.json`                Recall, Precision, NDCG, MRR (global, user-tier, movie-tier)
//!   - `coverage.json`                          Catalog coverage, unbiased Gini, Shannon entropy, Lorenz shares
//!   - `popularity_bias.json`                   Raw popularity delta + log2 popularity amplification vs test GT
//!   - `diversity_metrics.json`                 Inter-list & intra-list diversity + random baselines
//!   - `embedding_hubness.json`                 Retrieval N_k skewness, max hub, centroid correlation
//!   - `contextual_hubness_k_<K>.json`          Stage-2 GATv2 anisotropy, contextual N_k & oversmoothing
//!   - `rank_agreement_k_<K>[_reranker].json`   Stage-1->2 and Stage-2->3 slate overlap & Spearman rho
//!   - `reranker_diagnostics.json`              Stage-3 latency, fallback rate, NDCG/MRR delta, net win rate
//!   - `stratified_metrics_cold_start_*.json`   OOV=0 phantom movie & zero-history user simulations
//!   - `twotower_embedding_diagnostics.json`    Stage-1 spherical summary + cross-modality gap (always emitted)
//!   - `gatv2_spherical_fidelity.json`          Stage-2 multi-context directional stability + cross-modality gap
//!   - `hypersphere_geometry.json`              Wang & Isola Uniformity, Alignment & intrinsic k=20 hubness
//!   - `cross_metric_analysis.json`             Cross-stage lift, churn-vs-lift & root-cause diagnoses
//!   - `summary_metrics.json` / `summary_conclusions.json`  Master rollup & executive summary
//!
//! Diagnostic Figures (PNG):
//!   - `coverage_plots/lorenz_curve_top_<K>_<tag>.png`
//!       Lorenz curve of item impression share with shaded Gini inequality area.
//!   - `embedding_plots/<root>_{umap|tsne}_users_user_tier.png` (2 plots)
//!       Unit-normalized user embeddings colored by activity tier (0=Power, 1=Mid, 2=Light).
//!   - `embedding_plots/<root>_{umap|tsne}_movies_movie_tier.png` (2 plots)
//!       Unit-normalized movie embeddings colored by popularity tier (0=Head, 1=Torso, 2=Tail).
//!   - `embedding_plots/<root>_umap_catalog_anchored_joint_users_movies.png`
//!       Bipartite joint UMAP: users projected onto the movie manifold strictly via
//!       top-15 User->Movie cosine cross-edges (eliminates intra-modality ring artifacts).
//!   - `embedding_plots/<root>_umap_raw_stacked_joint_users_movies.png`
//!       Raw uncentered stacked UMAP showing native modality cone separation on S^(d-1).
//!   - `embedding_plots/<root>_{umap|tsne}_joint_users_movies.png` (2 plots)
//!       Modality-centered joint UMAP & t-SNE (subtracts mean user/movie centroids per
//!       Liang et al., NeurIPS 2022). All 4 joint plots display `Top1 Sim` and `Gap` in title.
//!
//! ----------------------------------------------------------------------------
//! METRIC DEFINITIONS & INTERPRETATION GUIDE
//! ----------------------------------------------------------------------------
//!
//! 1. DATA SHIFT ANALYSIS (`data_shifts.json`)
//!    - Computes catalog movie-tier proportions and splits of P(X, Y) across `train`, `val`,
//!      and `test`: P(X), P(Y=1|X) (raw & normalized), P(Y=1), and P(X|Y=1) for movie & user tiers.
//!    - Normalized 1D Earth Mover's Distance (Wasserstein-1 in [0, 1]) over ordinal tiers:
//!        * < 0.015: Excellent stability | 0.015-0.04: Moderate temporal drift | >= 0.04: High drift
//!        * Catalog -> Train EMD > 0.025: Expected head-item concentration in organic ratings.
//!    - Flags Covariate, Label, Concept, and Manifestation shifts.
//!
//! 2. STRATIFIED ACCURACY & RANKING (`stratified_metrics.json`)
//!    - Recall@K, Precision@K, NDCG@K, MRR@K vs. hypergeometric random baselines (> 3x random =
//!      strong signal), stratified by User Tier (0=Power, 1=Mid, 2=Light) and Movie Tier
//!      (0=Head, 1=Torso, 2=Tail; masked to users with positives in each tier).
//!
//! 3. COVERAGE, GINI, SHANNON ENTROPY & LORENZ CURVE (`coverage.json`, `coverage_plots/`)
//!    - Catalog coverage (global, per movie/user tier, and cross-tier), unbiased Gini [0, 1]
//!      (n/(n-1) scaled over full catalog including 0-count items; > 0.90 echo chamber,
//!      0.45-0.90 healthy balance, < 0.45 very uniform), normalized Shannon entropy [0, 1],
//!      Effective Catalog Size exp(H), sample-size-equalized user-tier Gini, and Lorenz shares
//!      (bottom-80% < 5% dead tail / > 15% strong tail; top-10% > 75% head-heavy).
//!
//! 4. POPULARITY BIAS & LOG-POPULARITY AMPLIFICATION (`popularity_bias.json`)
//!    - Raw delta (`rec_mean_pop - hist_mean_pop`) and log2(1 + pos_train_count) amplification
//!      ratio (`retrieved_log_pop / ground_truth_log_pop`: > 1.15x high bias, 0.85-1.15x neutral,
//!      0.55-0.85x Log-Q tail exploration, < 0.55x aggressive suppression).
//!
//! 5. INTER-LIST & INTRA-LIST DIVERSITY (`diversity_metrics.json`)
//!    - Inter-List Diversity (1 - Mean Pairwise Jaccard) benchmarked against analytical random
//!      Jaccard floor K/(2M - K) (`jaccard_multiplier_vs_random`: < 4x hyper-personalized,
//!      4-15x moderate, >= 15x homogenized).
//!    - Intra-List Diversity (mean pairwise cosine distance within slate) benchmarked against
//!      200 deterministic Monte Carlo random slates (`ild_diversity_ratio`: < 0.20 extreme
//!      clustering, 0.20-0.50 focused, >= 0.50 broad).
//!
//! 6. RETRIEVAL HUBNESS & STAGE-2 CONTEXTUAL HUBNESS
//!    - Retrieval N_k skewness (> 5.0 with centroid r > 0.50 = universal attractors), max N_k,
//!      and Stage-2 GATv2 anisotropy (> 0.90 severe oversmoothing, <= 0.70 healthy expressivity).
//!
//! 7. HYPERSPHERE GEOMETRY (`hypersphere_geometry.json`)
//!    - Wang & Isola Log-Uniformity (t=2.0; lower/more negative = better spread), positive-pair
//!      Alignment E[||u - m||^2] (0.70-1.65 healthy multi-interest, > 1.65 weak, < 0.70 overfit),
//!      and intrinsic k=20 movie k-NN hubness (skewness > 2.0 hub dominance, anti-hub % orphans).
//!
//! 8. SPHERICAL FIDELITY & CROSS-MODALITY GEOMETRY
//!    - GATv2 Mean Resultant Length R_bar (>= 0.90 stable, 0.75-0.90 contextual adaptation,
//!      < 0.75 polysemous), vMF kappa, geodesic angles, Modality Centroid Gap ||u_bar - m_bar||_2,
//!      and Mean User->Top1/Top15 Cosine Similarity.
//!
//! 9. RANK AGREEMENT, CHURN & STAGE-3 RERANKER DIAGNOSTICS
//!    - Stage-1->2 and Stage-2->3 Overlap@K, Spearman rho, Stage-3 latency, cold-start fallback
//!      rate, and Reranked-Only NDCG/MRR deltas + Net Win Rate.
//!
//! 10. COLD-START ITEM & USER SIMULATIONS (`stratified_metrics_cold_start_*.json`)
//!    - OOV=0 phantom movies (>= 85% Recall@100 retention = resilient) and OOV=0 zero-history
//!      users (>= 65% retention = strong demographic generalization).
//! ============================================================================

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

use std::env;
use std::path::PathBuf;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UserCapOverride {
    /// Env var unset/empty -> use quantize-mode default cap.
    Default,
    /// Env var explicitly set to "all" or "none" -> evaluate all users (no cap).
    Uncapped,
    /// Env var explicitly set to integer N -> cap at N users.
    Cap(usize),
}

impl UserCapOverride {
    fn parse_cli(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(UserCapOverride::Default);
        }
        if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("all") {
            return Ok(UserCapOverride::Uncapped);
        }
        trimmed
            .parse::<usize>()
            .map(UserCapOverride::Cap)
            .map_err(|e| format!("expected usize, 'none', or 'all' (parse error: {})", e))
    }

    fn resolve(self, quantize_mode: &str, is_cold_start: bool) -> Option<usize> {
        match self {
            UserCapOverride::Default => default_reranker_user_cap_for_mode(quantize_mode, is_cold_start),
            UserCapOverride::Uncapped => None,
            UserCapOverride::Cap(n) => Some(n),
        }
    }
}

fn default_reranker_user_cap_for_mode(quantize_mode: &str, is_cold_start: bool) -> Option<usize> {
    match quantize_mode.trim().to_ascii_lowercase().as_str() {
        "smoothquant_w8a8" => Some(if is_cold_start { 150 } else { 250 }),
        "fp32" => Some(if is_cold_start { 400 } else { 1000 }),
        "awq_w4a16" => {
            if is_cold_start {
                Some(1000)
            } else {
                None
            }
        }
        _ => Some(if is_cold_start { 150 } else { 250 }),
    }
}

fn parse_env_user_cap_override(var: &str) -> UserCapOverride {
    match env::var(var) {
        Ok(val) if !val.trim().is_empty() => UserCapOverride::parse_cli(&val)
            .unwrap_or_else(|e| panic!("Invalid {}='{}': {}", var, val, e)),
        _ => UserCapOverride::Default,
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

fn resolve_movie_embeddings_uri(config_default_path: &str, q_ver: i64) -> String {
    if q_ver <= 1 {
        return config_default_path.to_string();
    }
    get_embeddings_uris(q_ver as i32).1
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
    /// Optional explicit cap on users evaluated through Stage-3 reranker.
    /// When `Default`, a quantize-mode-aware default is chosen from `reranker_metadata.quantize_mode`
    /// (`"smoothquant_w8a8"` -> 250, `"fp32"` -> 1000, `"awq_w4a16"` -> all users, unknown -> 250).
    /// When `Uncapped` (`PTA_RERANKER_MAX_USERS=all` or `none`), evaluates all users regardless of mode.
    reranker_max_users_override: UserCapOverride,
    /// Optional explicit cap on users evaluated through Stage-3 reranker for cold-start movie simulation.
    reranker_cold_start_max_users_override: UserCapOverride,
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
        let reranker_max_users_override: UserCapOverride =
            parse_env_user_cap_override("PTA_RERANKER_MAX_USERS");
        let reranker_cold_start_max_users_override: UserCapOverride =
            parse_env_user_cap_override("PTA_RERANKER_COLD_START_MAX_USERS");
        let reranker_batch_size_override: Option<usize> =
            parse_env_opt_usize("PTA_RERANKER_BATCH_SIZE", None);
        // =========================================================================

        println!(
            "\n[SETUP]: Initializing post-training analysis harness (analysis_type={:?}, q_ver={}, r_ver={}, rr_ver={})...",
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
        let movie_embeddings_uri: String =
            resolve_movie_embeddings_uri(&config.movie_embeddings_path, q_ver);
        if !movie_embeddings_uri.starts_with("gs://")
            && !std::path::Path::new(&movie_embeddings_uri).is_file()
        {
            panic!(
                "Movie embeddings parquet for PTA_Q_VER={} not found at '{}'. Export candidate embeddings for query version {} before running analysis.",
                q_ver, movie_embeddings_uri, q_ver
            );
        }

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
            if u.starts_with("gs://") || std::path::Path::new(u).is_file() {
                test_full_uris.push(u.as_str());
            }
        }
        if let Some(u) = ratings_map.get("test_disliked") {
            if u.starts_with("gs://") || std::path::Path::new(u).is_file() {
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
    use std::fs::{self, File};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    use plotters::prelude::*;
    use polars::df;
    use polars::prelude::*;
    use rayon::prelude::*;
    use rustc_hash::{FxHashMap, FxHashSet};
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};
    use tonic::Status;

    use super::*;
    use crate::helper::get_unique_user_and_first_timestamp;
    use inference_engine::embeddings_ann::Searcher;
    use inference_engine::model_client::CandidateModelClient;
    use inference_engine::pb::{CandidatesResponse, MoviesRequest, RerankerResponse, UsersRequest};
    use inference_engine::ranker_model_metadata::RankerModelMetadata;
    use inference_engine::reranker_model_metadata::RerankerModelMetadata;
    use inference_engine::tensorflow::serving::model_spec::VersionChoice;
    use inference_engine::user_history::UserHistory;
    use inference_engine::util::get_top_k_desc_diagnostic;

    // =========================================================================
    // SLICE 1: CORE DATA ABSTRACTIONS, DbC INVARIANTS & STAGE RUNNERS
    // =========================================================================

    /// Decoupled pure-data context for all offline evaluation suites (zero gRPC clients).
    #[allow(dead_code)]
    struct OfflineEvalContext {
        train_history_df: LazyFrame,
        pos_train_df: LazyFrame,
        full_train_df: LazyFrame,
        pos_val_df: LazyFrame,
        full_val_df: LazyFrame,
        pos_test_df: LazyFrame,
        full_test_df: LazyFrame,
        has_full_test_split: bool,
        movie_tiers_df: LazyFrame,
        user_tiers_df: LazyFrame,
        num_catalog_users: usize,
        num_catalog_movies: usize,
        tower_embed_len: usize,
        ranker_embed_len: usize,
        movie_catalog_embeddings: Arc<Vec<f32>>,
        min_movie_id: usize,
    }

    impl OfflineEvalContext {
        fn from_harness(harness: &TestHarness) -> Self {
            let (catalog_embs, min_movie_id) = harness.orchestrator._get_movies_embedding_catalog();
            let catalog_movies_from_embs = if harness.tower_embed_len > 0 {
                catalog_embs.len() / harness.tower_embed_len
            } else {
                harness.num_catalog_movies
            };
            let num_catalog_movies = if catalog_movies_from_embs > 0 {
                catalog_movies_from_embs
            } else {
                harness.num_catalog_movies
            };
            Self {
                train_history_df: harness.train_history_df.clone(),
                pos_train_df: harness.pos_train_df.clone(),
                full_train_df: harness.full_train_df.clone(),
                pos_val_df: harness.pos_val_df.clone(),
                full_val_df: harness.full_val_df.clone(),
                pos_test_df: harness.pos_test_df.clone(),
                full_test_df: harness.full_test_df.clone(),
                has_full_test_split: harness.has_full_test_split,
                movie_tiers_df: harness.movie_tiers_df.clone(),
                user_tiers_df: harness.user_tiers_df.clone(),
                num_catalog_users: harness.num_catalog_users,
                num_catalog_movies,
                tower_embed_len: harness.tower_embed_len,
                ranker_embed_len: harness.ranker_embed_len,
                movie_catalog_embeddings: Arc::new(catalog_embs),
                min_movie_id,
            }
        }
    }

    /// Cached Stage-1 Two-Tower + ANN outputs for a cohort (computed once, reused everywhere).
    #[allow(dead_code)]
    struct Stage1Output {
        user_ids: Vec<i32>,
        timestamps: Vec<i64>,
        user_embeddings: Vec<f32>,
        candidate_ids: Vec<i32>,
        num_candidates: usize,
        embed_len: usize,
    }

    /// Cached Stage-2 GATv2 Ranker outputs for a cohort (computed once, reused everywhere).
    #[allow(dead_code)]
    struct Stage2Output {
        user_ids: Vec<i32>,
        movie_ids: Vec<i32>,
        scores: Vec<f32>,
        user_reprs: Vec<f32>,
        cand_reprs: Vec<f32>,
        /// Full multi-context candidate IDs across all scored Stage-2 candidates (`n_users * num_candidates`).
        all_cand_ids: Vec<i32>,
        /// Full multi-context candidate representations across all scored Stage-2 candidates (`n_users * num_candidates * out_features`).
        all_cand_reprs: Vec<f32>,
        ranker_top_k: usize,
        out_features: usize,
    }

    /// Cached Stage-3 Qwen2.5 Reranker outputs for a cohort (computed once, reused everywhere).
    #[allow(dead_code)]
    struct Stage3Output {
        eval_user_ids: Vec<i32>,
        eval_user_indices: Vec<usize>,
        movie_ids: Vec<i32>,
        scores: Vec<f32>,
        reranked_indicators: Vec<i32>,
        reranker_top_k: usize,
        total_inference_ms: f64,
        batch_size: usize,
        quantize_mode: String,
    }

    /// Lightweight borrowed view of a slate evaluated at cutoff `k`.
    #[allow(dead_code)]
    struct SlateView<'a> {
        tag: String,
        k: usize,
        user_ids: &'a [i32],
        movie_ids: &'a [i32],
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct SuiteReport {
        metrics: BTreeMap<String, f64>,
        automated_conclusions: Vec<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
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

    // -------------------------------------------------------------------------
    // Design-by-Contract (DbC) Runtime Invariant Helpers
    // -------------------------------------------------------------------------

    fn assert_finite_in_range(name: &str, val: f64, lo: f64, hi: f64) {
        assert!(
            val.is_finite(),
            "DbC violation: '{}' must be finite, got {}",
            name,
            val
        );
        assert!(
            val >= lo - 1e-9 && val <= hi + 1e-9,
            "DbC violation: '{}' = {} outside [{}, {}]",
            name,
            val,
            lo,
            hi
        );
    }

    #[allow(dead_code)]
    fn assert_lorenz_monotone(curve: &[f64]) {
        assert_eq!(
            curve.len(),
            100,
            "DbC violation: Lorenz curve must have exactly 100 points, got {}",
            curve.len()
        );
        let mut prev = 0.0_f64;
        for (idx, &y) in curve.iter().enumerate() {
            assert_finite_in_range(&format!("lorenz_curve[{}]", idx), y, 0.0, 1.0);
            assert!(
                y + 1e-9 >= prev,
                "DbC violation: Lorenz curve non-monotone at idx {}: prev={} > curr={}",
                idx,
                prev,
                y
            );
            prev = y;
        }
    }

    #[allow(dead_code)]
    fn assert_unique_i32_keys(df: &DataFrame, col_name: &str, label: &str) -> Result<(), Box<dyn Error>> {
        let s = df.column(col_name)?.as_materialized_series().cast(&DataType::Int32)?;
        let n_rows = s.len();
        let n_unique = s.n_unique()?;
        assert_eq!(
            n_rows, n_unique,
            "DbC violation ({}): key column '{}' has duplicate keys ({} rows vs {} unique)",
            label, col_name, n_rows, n_unique
        );
        Ok(())
    }

    #[allow(dead_code)]
    fn assert_left_join_cardinality(before_rows: usize, after_rows: usize, label: &str) {
        assert_eq!(
            before_rows, after_rows,
            "DbC violation ({}): left_join changed row count from {} to {}",
            label, before_rows, after_rows
        );
    }

    fn assert_stage3_cutoff_compatible(ranker_top_k: usize, reranker_num_candidates: usize) {
        assert_eq!(
            ranker_top_k, reranker_num_candidates,
            "DbC violation: ranker_metadata.top_k ({}) must equal reranker_metadata.num_candidates ({}) when Stage 3 is active",
            ranker_top_k, reranker_num_candidates
        );
    }

    // -------------------------------------------------------------------------
    // Deterministic Hashing, Subsampling, Slicing & I/O Helpers
    // -------------------------------------------------------------------------

    #[inline]
    fn knuth_hash_i32(id: i32) -> u64 {
        ((id as u64).wrapping_mul(2654435761)) % 1_000_000_007
    }

    fn build_run_suffix(analysis_type: AnalysisType, q_ver: i64, r_ver: i64, rr_ver: i64) -> String {
        match analysis_type {
            AnalysisType::Stage1 => format!("q{:02}", q_ver),
            AnalysisType::Stage1Stage2 => format!("q{:02}_r{:02}", q_ver, r_ver),
            AnalysisType::Stage1Stage2Stage3 => {
                format!("q{:02}_r{:02}_rr{:02}", q_ver, r_ver, rr_ver)
            }
        }
    }

    fn default_reranker_user_cap(quantize_mode: &str, is_cold_start: bool) -> Option<usize> {
        default_reranker_user_cap_for_mode(quantize_mode, is_cold_start)
    }

    fn resolve_reranker_batch_size(
        override_opt: Option<usize>,
        per_device_eval_batch_size: usize,
    ) -> usize {
        override_opt.unwrap_or(per_device_eval_batch_size).max(1)
    }

    /// Deterministic proportional tier-stratified prefix subsampler.
    ///
    /// Orders each user tier (0, 1, 2, plus any unknown tier bucket) by `(knuth_hash_i32(uid), uid)`
    /// and interleaves buckets via exact integer largest-deficit proportional scheduling so that:
    /// 1. For any cap `N`, selected tier counts match the input population's tier proportions
    ///    within largest-remainder rounding (`<= 1` user per tier).
    /// 2. Smaller caps are strict prefixes of larger caps (`sub(c1) == sub(c2)[..c1]`).
    fn select_tier_stratified_prefix_indices(
        user_ids: &[i32],
        user_tiers: &FxHashMap<i32, i32>,
        max_users: Option<usize>,
    ) -> Vec<usize> {
        let n = user_ids.len();
        let Some(cap) = max_users else {
            return (0..n).collect();
        };
        if cap == 0 || n == 0 {
            return Vec::new();
        }
        let target = cap.min(n);

        let mut buckets: [Vec<(u64, i32, usize)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for (idx, &uid) in user_ids.iter().enumerate() {
            let tier = user_tiers.get(&uid).copied().unwrap_or(-1);
            let b_idx = match tier {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 3,
            };
            buckets[b_idx].push((knuth_hash_i32(uid), uid, idx));
        }
        for bucket in &mut buckets {
            bucket.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }

        let n_i128 = n as i128;
        let mut cursors = [0usize; 4];
        let mut selected = Vec::with_capacity(target);
        for step in 1..=target {
            let step_i128 = step as i128;
            let mut best_b: Option<usize> = None;
            let mut best_deficit = i128::MIN;
            for b in 0..4 {
                if cursors[b] >= buckets[b].len() {
                    continue;
                }
                let deficit = step_i128 * (buckets[b].len() as i128) - (cursors[b] as i128) * n_i128;
                if best_b.is_none() || deficit > best_deficit {
                    best_b = Some(b);
                    best_deficit = deficit;
                }
            }
            let Some(b) = best_b else {
                break;
            };
            selected.push(buckets[b][cursors[b]].2);
            cursors[b] += 1;
        }
        selected
    }

    fn slice_top_k_from_flat(flat: &[i32], n_users: usize, src_k: usize, dst_k: usize) -> Vec<i32> {
        assert!(
            dst_k <= src_k,
            "DbC violation: dst_k ({}) > src_k ({})",
            dst_k,
            src_k
        );
        assert_eq!(
            flat.len(),
            n_users * src_k,
            "DbC violation: flat len ({}) != n_users ({}) * src_k ({})",
            flat.len(),
            n_users,
            src_k
        );
        if dst_k == src_k {
            return flat.to_vec();
        }
        let mut out = Vec::with_capacity(n_users * dst_k);
        for u in 0..n_users {
            let start = u * src_k;
            out.extend_from_slice(&flat[start..start + dst_k]);
        }
        out
    }

    fn gather_user_subset_flat<T: Copy>(flat: &[T], indices: &[usize], stride: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(indices.len() * stride);
        for &u_idx in indices {
            let start = u_idx * stride;
            out.extend_from_slice(&flat[start..start + stride]);
        }
        out
    }

    fn format_output_location_banner(summary_dir: &Path, parquet_dir: &Path) -> String {
        let resolved_summary = fs::canonicalize(summary_dir).unwrap_or_else(|_| summary_dir.to_path_buf());
        let resolved_parquet = fs::canonicalize(parquet_dir).unwrap_or_else(|_| parquet_dir.to_path_buf());
        format!(
            "\n============================================================================\n\
             POST-TRAINING ANALYSIS COMPLETE — PERSISTED ARTIFACTS\n\
             ============================================================================\n\
             Summary JSONs & PNGs : {}\n\
             Parquet Metrics      : {}\n\
             ============================================================================",
            resolved_summary.display(),
            resolved_parquet.display()
        )
    }

    fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        serde_json::to_writer_pretty(file, value)?;
        Ok(())
    }

    #[allow(dead_code)]
    fn write_parquet_file(df: &mut DataFrame, path: &Path) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        ParquetWriter::new(file).finish(df)?;
        Ok(())
    }

    fn collect_tier_map(
        tiers_lf: &LazyFrame,
        id_col: &str,
        tier_col: &str,
    ) -> Result<FxHashMap<i32, i32>, Box<dyn Error>> {
        let df = tiers_lf
            .clone()
            .select([
                col(id_col).cast(DataType::Int32),
                col(tier_col).cast(DataType::Int32),
            ])
            .collect()?;
        assert_unique_i32_keys(&df, id_col, tier_col)?;
        let ids = df.column(id_col)?.i32()?;
        let tiers = df.column(tier_col)?.i32()?;
        let mut map = FxHashMap::with_capacity_and_hasher(df.height(), Default::default());
        for (id_opt, tier_opt) in ids.iter().zip(tiers.iter()) {
            if let (Some(id), Some(tier)) = (id_opt, tier_opt) {
                map.insert(id, tier);
            }
        }
        Ok(map)
    }

    // -------------------------------------------------------------------------
    // Single-Pass Live Stage Runners (Executed At Most Once Per Cohort)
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
        assert_eq!(
            resp.user_embeddings.len(),
            user_ids.len() * harness.tower_embed_len
        );

        Ok(Stage1Output {
            user_ids: resp.user_ids,
            timestamps: timestamps.to_vec(),
            user_embeddings: resp.user_embeddings,
            candidate_ids: resp.candidate_ids,
            num_candidates,
            embed_len: harness.tower_embed_len,
        })
    }

    async fn run_stage2_from_stage1(
        harness: &TestHarness,
        s1: &Stage1Output,
        ranker_metadata: &RankerModelMetadata,
        searcher: &Searcher,
        user_history: &UserHistory,
        collect_all_contexts: bool,
    ) -> Result<Stage2Output, Box<dyn Error>> {
        let n_users = s1.user_ids.len();
        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;
        let out_features = ranker_metadata.out_features;
        let batch_size = ranker_metadata.batch_size.max(1);
        let embed_len = s1.embed_len;

        assert_eq!(
            s1.num_candidates, num_candidates,
            "Stage-1 candidate count ({}) must equal ranker_metadata.num_candidates ({})",
            s1.num_candidates, num_candidates
        );

        let labels = vec![1i32; batch_size.min(n_users.max(1)) * num_candidates];
        let mut final_movie_ids = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_scores = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_user_reprs = Vec::with_capacity(n_users * out_features);
        let mut final_cand_reprs = Vec::with_capacity(n_users * ranker_top_k * out_features);
        let mut all_cand_ids = if collect_all_contexts {
            Vec::with_capacity(n_users * num_candidates)
        } else {
            Vec::new()
        };
        let mut all_cand_reprs = if collect_all_contexts {
            Vec::with_capacity(n_users * num_candidates * out_features)
        } else {
            Vec::new()
        };

        for start in (0..n_users).step_by(batch_size) {
            let end = (start + batch_size).min(n_users);
            let n_batch = end - start;
            let batch_cand_ids = &s1.candidate_ids[start * num_candidates..end * num_candidates];

            let (raw_scores, batch_user_reprs, raw_cand_reprs) = harness
                .orchestrator
                ._make_ranker_request_single_batch(
                    &s1.user_ids[start..end],
                    &s1.timestamps[start..end],
                    &s1.user_embeddings[start * embed_len..end * embed_len],
                    batch_cand_ids,
                    &labels[..n_batch * num_candidates],
                    ranker_metadata,
                    harness.ranker_version_num,
                    searcher,
                    user_history,
                )
                .await?;

            assert_eq!(
                batch_user_reprs.len(),
                n_batch * out_features,
                "DbC violation: Stage-2 batch_user_reprs len ({}) != n_batch ({}) * out_features ({})",
                batch_user_reprs.len(),
                n_batch,
                out_features
            );
            assert_eq!(
                raw_cand_reprs.len(),
                n_batch * num_candidates * out_features,
                "DbC violation: Stage-2 raw_cand_reprs len ({}) != n_batch ({}) * num_candidates ({}) * out_features ({})",
                raw_cand_reprs.len(),
                n_batch,
                num_candidates,
                out_features
            );

            if collect_all_contexts {
                all_cand_ids.extend_from_slice(batch_cand_ids);
                all_cand_reprs.extend_from_slice(&raw_cand_reprs);
            }

            let (top_ids, top_scores, top_cand_reprs) = get_top_k_desc_diagnostic(
                n_batch,
                batch_cand_ids,
                &raw_scores,
                &raw_cand_reprs,
                num_candidates,
                ranker_top_k,
                out_features,
            );

            final_movie_ids.extend_from_slice(&top_ids);
            final_scores.extend_from_slice(&top_scores);
            final_user_reprs.extend_from_slice(&batch_user_reprs);
            final_cand_reprs.extend_from_slice(&top_cand_reprs);
        }

        Ok(Stage2Output {
            user_ids: s1.user_ids.clone(),
            movie_ids: final_movie_ids,
            scores: final_scores,
            user_reprs: final_user_reprs,
            cand_reprs: final_cand_reprs,
            all_cand_ids,
            all_cand_reprs,
            ranker_top_k,
            out_features,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_stage3_from_stage2(
        harness: &TestHarness,
        s2: &Stage2Output,
        timestamps: &[i64],
        eval_user_indices: &[usize],
        ranker_metadata: &RankerModelMetadata,
        reranker_metadata: &RerankerModelMetadata,
    ) -> Result<Stage3Output, Box<dyn Error>> {
        assert_stage3_cutoff_compatible(ranker_metadata.top_k, reranker_metadata.num_candidates);

        let n_eval = eval_user_indices.len();
        let ranker_top_k = s2.ranker_top_k;
        let reranker_top_k = reranker_metadata.eval_top_k;
        let out_features = s2.out_features;
        let batch_size = resolve_reranker_batch_size(
            harness.reranker_batch_size_override,
            reranker_metadata.per_device_eval_batch_size,
        );

        let eval_user_ids = gather_user_subset_flat(&s2.user_ids, eval_user_indices, 1);
        let eval_timestamps = gather_user_subset_flat(timestamps, eval_user_indices, 1);
        let eval_cand_ids = gather_user_subset_flat(&s2.movie_ids, eval_user_indices, ranker_top_k);
        let eval_cand_scores = gather_user_subset_flat(&s2.scores, eval_user_indices, ranker_top_k);
        let eval_user_reprs =
            gather_user_subset_flat(&s2.user_reprs, eval_user_indices, out_features);
        let eval_cand_reprs = gather_user_subset_flat(
            &s2.cand_reprs,
            eval_user_indices,
            ranker_top_k * out_features,
        );

        let mut out_movie_ids = Vec::with_capacity(n_eval * reranker_top_k);
        let mut out_scores = Vec::with_capacity(n_eval * reranker_top_k);
        let mut out_indicators = Vec::with_capacity(n_eval);

        let t0 = Instant::now();
        for start in (0..n_eval).step_by(batch_size) {
            let end = (start + batch_size).min(n_eval);
            let resp: RerankerResponse = harness
                .orchestrator
                ._make_reranker_request_single_batch(
                    &eval_user_ids[start..end],
                    &eval_timestamps[start..end],
                    &eval_cand_ids[start * ranker_top_k..end * ranker_top_k],
                    &eval_cand_scores[start * ranker_top_k..end * ranker_top_k],
                    &eval_user_reprs[start * out_features..end * out_features],
                    &eval_cand_reprs
                        [start * ranker_top_k * out_features..end * ranker_top_k * out_features],
                    ranker_top_k,
                    Some(reranker_top_k),
                    Some(harness.reranker_version_num),
                )
                .await?
                .into_inner();
            out_movie_ids.extend_from_slice(&resp.movie_ids);
            out_scores.extend_from_slice(&resp.scores);
            out_indicators.extend_from_slice(&resp.reranked_indicators);
        }
        let total_inference_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(Stage3Output {
            eval_user_ids,
            eval_user_indices: eval_user_indices.to_vec(),
            movie_ids: out_movie_ids,
            scores: out_scores,
            reranked_indicators: out_indicators,
            reranker_top_k,
            total_inference_ms,
            batch_size,
            quantize_mode: reranker_metadata.quantize_mode.clone(),
        })
    }

    // =========================================================================
    // SLICE 2: DATA SHIFTS, STRATIFIED METRICS, COVERAGE/GINI/LORENZ,
    //          POPULARITY BIAS & DIVERSITY
    // =========================================================================

    fn mean_and_sample_std(vals: &[f64]) -> (f64, f64) {
        let n = vals.len();
        if n == 0 {
            return (0.0, 0.0);
        }
        let mean = vals.iter().sum::<f64>() / (n as f64);
        if n < 2 {
            return (mean, 0.0);
        }
        let var = vals
            .iter()
            .map(|&x| {
                let d = x - mean;
                d * d
            })
            .sum::<f64>()
            / ((n - 1) as f64);
        (mean, var.max(0.0).sqrt())
    }

    fn normalize_3(counts: [f64; 3]) -> [f64; 3] {
        let total = counts[0] + counts[1] + counts[2];
        if total <= 0.0 {
            [0.0, 0.0, 0.0]
        } else {
            [counts[0] / total, counts[1] / total, counts[2] / total]
        }
    }

    /// Normalized 1D Earth Mover's Distance (Wasserstein-1) over 3 ordinal bins in [0, 1].
    fn calc_emd_3(p: &[f64; 3], q: &[f64; 3]) -> f64 {
        let mut cdf_p = 0.0_f64;
        let mut cdf_q = 0.0_f64;
        let mut sum_abs = 0.0_f64;
        for i in 0..3 {
            cdf_p += p[i];
            cdf_q += q[i];
            sum_abs += (cdf_p - cdf_q).abs();
        }
        let emd = (0.5 * sum_abs).clamp(0.0, 1.0);
        assert_finite_in_range("emd_3", emd, 0.0, 1.0);
        emd
    }

    fn count_tiers_3(
        ratings_lf: &LazyFrame,
        tiers_lf: &LazyFrame,
        id_col: &str,
        tier_col: &str,
        label: &str,
    ) -> Result<([u64; 3], usize), Box<dyn Error>> {
        let base_df = ratings_lf
            .clone()
            .select([col(id_col).cast(DataType::Int32)])
            .collect()?;
        let before_rows = base_df.height();

        let tiers_df = tiers_lf
            .clone()
            .select([
                col(id_col).cast(DataType::Int32),
                col(tier_col).cast(DataType::Int32),
            ])
            .collect()?;
        assert_unique_i32_keys(&tiers_df, id_col, label)?;

        let joined = base_df
            .lazy()
            .left_join(tiers_df.lazy(), col(id_col), col(id_col))
            .collect()?;
        assert_left_join_cardinality(before_rows, joined.height(), label);

        let tier_ca = joined.column(tier_col)?.i32()?;
        let mut counts = [0u64; 3];
        for t in tier_ca.iter().flatten() {
            if (0..=2).contains(&t) {
                counts[t as usize] += 1;
            }
        }
        Ok((counts, before_rows))
    }

    /// Suite 1: Data Shift Analysis across train/val/test and catalog->train.
    fn compute_data_shifts(
        ctx: &OfflineEvalContext,
        summary_dir: &Path,
    ) -> Result<Value, Box<dyn Error>> {
        let mut out = serde_json::Map::new();

        // Catalog movie-tier counts & distribution
        let movie_tiers_df = ctx
            .movie_tiers_df
            .clone()
            .select([
                col("movie_id").cast(DataType::Int32),
                col("movie_tier").cast(DataType::Int32),
            ])
            .collect()?;
        assert_unique_i32_keys(&movie_tiers_df, "movie_id", "data_shifts_catalog_movie_tiers")?;

        let mut cat_counts = [0u64; 3];
        for t in movie_tiers_df.column("movie_tier")?.i32()?.iter().flatten() {
            if (0..=2).contains(&t) {
                cat_counts[t as usize] += 1;
            }
        }
        let cat_dist = normalize_3([
            cat_counts[0] as f64,
            cat_counts[1] as f64,
            cat_counts[2] as f64,
        ]);
        for t in 0..3 {
            out.insert(
                format!("movie_tier_{}_catalog_counts", t),
                json!(cat_counts[t]),
            );
        }
        out.insert("movie_tier_catalog_distribution".to_string(), json!(cat_dist));

        let splits = [
            ("train", &ctx.full_train_df, &ctx.pos_train_df),
            ("val", &ctx.full_val_df, &ctx.pos_val_df),
            ("test", &ctx.full_test_df, &ctx.pos_test_df),
        ];

        let mut p_x: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut p_y_given_x: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut p_y: HashMap<&str, f64> = HashMap::new();
        let mut movie_dist: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut user_dist: HashMap<&str, [f64; 3]> = HashMap::new();
        movie_dist.insert("catalog", cat_dist);

        for (name, full_lf, pos_lf) in splits {
            let (full_m_counts, full_height) = count_tiers_3(
                full_lf,
                &ctx.movie_tiers_df,
                "movie_id",
                "movie_tier",
                &format!("data_shifts_full_{}", name),
            )?;
            let (pos_m_counts, pos_height) = count_tiers_3(
                pos_lf,
                &ctx.movie_tiers_df,
                "movie_id",
                "movie_tier",
                &format!("data_shifts_pos_movie_{}", name),
            )?;
            let (pos_u_counts, _) = count_tiers_3(
                pos_lf,
                &ctx.user_tiers_df,
                "user_id",
                "user_tier",
                &format!("data_shifts_pos_user_{}", name),
            )?;

            let px = normalize_3([
                full_m_counts[0] as f64,
                full_m_counts[1] as f64,
                full_m_counts[2] as f64,
            ]);
            let mut hit_rates = [0.0_f64; 3];
            for t in 0..3 {
                hit_rates[t] = if full_m_counts[t] > 0 {
                    (pos_m_counts[t] as f64) / (full_m_counts[t] as f64)
                } else {
                    0.0
                };
            }
            let py_given_x = normalize_3(hit_rates);
            let py = (pos_height as f64) / (full_height.max(1) as f64);
            let m_dist = normalize_3([
                pos_m_counts[0] as f64,
                pos_m_counts[1] as f64,
                pos_m_counts[2] as f64,
            ]);
            let u_dist = normalize_3([
                pos_u_counts[0] as f64,
                pos_u_counts[1] as f64,
                pos_u_counts[2] as f64,
            ]);

            out.insert(format!("P_X_{}", name), json!(px));
            out.insert(format!("P_Y_given_X_raw_{}", name), json!(hit_rates));
            out.insert(format!("P_Y|X_{}", name), json!(py_given_x));
            out.insert(format!("P_Y_{}", name), json!(py));
            out.insert(format!("P_X|Y1_{}", name), json!(m_dist));
            for t in 0..3 {
                out.insert(
                    format!("movie_tier_{}_{}_counts", t, name),
                    json!(pos_m_counts[t]),
                );
                out.insert(
                    format!("user_tier_{}_{}_counts", t, name),
                    json!(pos_u_counts[t]),
                );
            }
            out.insert(format!("movie_tier_{}_distribution", name), json!(m_dist));
            out.insert(format!("user_tier_{}_distribution", name), json!(u_dist));

            p_x.insert(name, px);
            p_y_given_x.insert(name, py_given_x);
            p_y.insert(name, py);
            movie_dist.insert(name, m_dist);
            user_dist.insert(name, u_dist);
        }

        let split_pairs = [("train", "val"), ("val", "test"), ("train", "test")];
        for (a, b) in split_pairs {
            let emd_px = calc_emd_3(&p_x[a], &p_x[b]);
            let emd_pyx = calc_emd_3(&p_y_given_x[a], &p_y_given_x[b]);
            let emd_m = calc_emd_3(&movie_dist[a], &movie_dist[b]);
            let emd_u = calc_emd_3(&user_dist[a], &user_dist[b]);
            out.insert(format!("P_X_emd_{}_to_{}", a, b), json!(emd_px));
            out.insert(format!("P_Y|X_emd_{}_to_{}", a, b), json!(emd_pyx));
            out.insert(format!("movie_tier_emd_{}_to_{}", a, b), json!(emd_m));
            out.insert(format!("user_tier_emd_{}_to_{}", a, b), json!(emd_u));
        }
        let cat_tr_emd = calc_emd_3(&movie_dist["catalog"], &movie_dist["train"]);
        out.insert(
            "movie_tier_emd_catalog_to_train".to_string(),
            json!(cat_tr_emd),
        );

        let m_tv = out["movie_tier_emd_train_to_val"].as_f64().unwrap_or(0.0);
        let m_tt = out["movie_tier_emd_train_to_test"].as_f64().unwrap_or(0.0);
        let u_tv = out["user_tier_emd_train_to_val"].as_f64().unwrap_or(0.0);
        let u_tt = out["user_tier_emd_train_to_test"].as_f64().unwrap_or(0.0);

        let mut conclusions: Vec<String> = Vec::new();
        if !ctx.has_full_test_split {
            conclusions.push(
                "NOTE: Optional `test_3`/`test_disliked` files were unavailable; P(X), P(Y|X), and P(Y) shift taxonomy uses Train->Val full splits while P(X|Y=1) covers Train/Val/Test."
                    .to_string(),
            );
        }

        let max_m = m_tv.max(m_tt);
        if max_m < 0.015 {
            conclusions.push(format!(
                "MOVIE TIER STABILITY EXCELLENT: Minimal drift across dataset splits (Train-Test EMD: {:.4}). Popularity profile is well-balanced across splits.",
                m_tt
            ));
        } else if max_m < 0.04 {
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

        let max_u = u_tv.max(u_tt);
        if max_u < 0.015 {
            conclusions.push(format!(
                "USER TIER STABILITY EXCELLENT: Activity profile distribution remains consistent across splits (Train-Test EMD: {:.4}).",
                u_tt
            ));
        } else if max_u < 0.04 {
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

        if cat_tr_emd > 0.025 {
            conclusions.push(format!(
                "EXPECTED INTERACTION POPULARITY BIAS: Catalog vs. Train EMD is {:.4}. Training interactions heavily concentrate on popular head (Tier 0) items relative to catalog availability.",
                cat_tr_emd
            ));
        } else {
            conclusions.push(format!(
                "UNUSUAL UNIFORM CATALOG COVERAGE: Catalog vs. Train EMD is low ({:.4}), indicating interactions are surprisingly evenly spread across all item tiers.",
                cat_tr_emd
            ));
        }

        let px_tv = out["P_X_emd_train_to_val"].as_f64().unwrap_or(0.0);
        let px_tt = if ctx.has_full_test_split {
            out["P_X_emd_train_to_test"].as_f64().unwrap_or(0.0)
        } else {
            px_tv
        };
        let pyx_tv = out["P_Y|X_emd_train_to_val"].as_f64().unwrap_or(0.0);
        let pyx_tt = if ctx.has_full_test_split {
            out["P_Y|X_emd_train_to_test"].as_f64().unwrap_or(0.0)
        } else {
            pyx_tv
        };
        let py_tv = (p_y["train"] - p_y["val"]).abs();
        let py_tt = if ctx.has_full_test_split {
            (p_y["train"] - p_y["test"]).abs()
        } else {
            py_tv
        };
        let pxy_tv = m_tv;
        let pxy_tt = m_tt;

        let shift_specs = [
            ("P(X) [Marginal Item Exposure]", px_tv, px_tt, "EMD"),
            ("P(Y=1|X) [Conditional Hit-Rate Profile]", pyx_tv, pyx_tt, "EMD"),
            ("P(Y=1) [Global Positive Rating Rate]", py_tv, py_tt, "AbsDiff"),
            ("P(X|Y=1) [Positive Item Tier Distribution]", pxy_tv, pxy_tt, "EMD"),
        ];
        for (label_desc, tv, tt, unit) in shift_specs {
            let max_d = tv.max(tt);
            if max_d < 0.015 {
                conclusions.push(format!(
                    "{} STABILITY EXCELLENT: Distribution remains consistent across splits (Train-Test {}: {:.4}).",
                    label_desc, unit, tt
                ));
            } else if max_d < 0.04 {
                conclusions.push(format!(
                    "{} MODERATE DRIFT: Mild temporal shift across splits (Train-Test {}: {:.4}).",
                    label_desc, unit, tt
                ));
            } else {
                conclusions.push(format!(
                    "{} HIGH DRIFT WARNING: Significant shift between Train and Test splits (Train-Test {}: {:.4}).",
                    label_desc, unit, tt
                ));
            }
        }

        let px_max = px_tv.max(px_tt);
        let pyx_max = pyx_tv.max(pyx_tt);
        let py_max = py_tv.max(py_tt);
        let pxy_max = pxy_tv.max(pxy_tt);

        let mut covariate_shift = false;
        let mut label_shift = false;
        if px_max >= 0.015 && pyx_max < 0.015 {
            conclusions.push("Covariate shift between Train and Test splits.".to_string());
            covariate_shift = true;
        }
        if py_max >= 0.015 && pxy_max < 0.015 {
            conclusions.push("Label shift between Train and Test splits.".to_string());
            label_shift = true;
        }
        if !label_shift && px_max < 0.015 && pyx_max >= 0.015 {
            conclusions.push("Concept shift between Train and Test splits.".to_string());
        }
        if !covariate_shift && py_max < 0.015 && pxy_max >= 0.015 {
            conclusions.push("Manifestation shift between Train and Test splits.".to_string());
        }

        out.insert("automated_conclusions".to_string(), json!(conclusions));
        let val = Value::Object(out);
        write_json_pretty(&summary_dir.join("data_shifts.json"), &val)?;
        Ok(val)
    }

    // -------------------------------------------------------------------------
    // Suite 2: Stratified Accuracy & Ranking (@K)
    // -------------------------------------------------------------------------

    fn precompute_idcg_table(k: usize) -> Vec<f64> {
        let mut table = vec![0.0_f64; k + 1];
        for r in 1..=k {
            table[r] = table[r - 1] + 1.0 / ((r as f64) + 1.0).log2();
        }
        table
    }

    fn evaluate_stratified_metrics(
        pos_test_df: &LazyFrame,
        movie_tiers_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        catalog_size: usize,
        slate: &SlateView<'_>,
        parquet_path: &Path,
    ) -> Result<SuiteReport, Box<dyn Error>> {
        let k = slate.k;
        let n_users = slate.user_ids.len();
        assert_eq!(
            slate.movie_ids.len(),
            n_users * k,
            "DbC violation ({}): slate movie_ids len {} != n_users {} * k {}",
            slate.tag,
            slate.movie_ids.len(),
            n_users,
            k
        );

        let movie_tier_map = collect_tier_map(movie_tiers_df, "movie_id", "movie_tier")?;
        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;

        let gt_df = pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;

        let mut user_gt_all: FxHashMap<i32, FxHashSet<i32>> = FxHashMap::default();
        let mut user_gt_by_tier: [FxHashMap<i32, FxHashSet<i32>>; 3] = [
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
        ];

        let gt_u = gt_df.column("user_id")?.i32()?;
        let gt_m = gt_df.column("movie_id")?.i32()?;
        for (u_opt, m_opt) in gt_u.iter().zip(gt_m.iter()) {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                user_gt_all.entry(u).or_default().insert(m);
                if let Some(&t) = movie_tier_map.get(&m) {
                    if (0..=2).contains(&t) {
                        user_gt_by_tier[t as usize].entry(u).or_default().insert(m);
                    }
                }
            }
        }

        let idcg_table = precompute_idcg_table(k);
        let inv_log2_ranks: Vec<f64> = (1..=k).map(|r| 1.0 / ((r as f64) + 1.0).log2()).collect();
        let m_cat = catalog_size.max(1) as f64;
        let expected_random_recall = ((k as f64) / m_cat).min(1.0);
        let expected_random_dcg_part1 = idcg_table[k] / m_cat;

        // Sort user indices by user_id for deterministic Parquet row order
        let mut sorted_user_indices: Vec<usize> = (0..n_users).collect();
        sorted_user_indices.sort_unstable_by_key(|&idx| slate.user_ids[idx]);

        let mut out_user_id: Vec<i32> = Vec::with_capacity(n_users);
        let mut out_user_tier: Vec<i32> = Vec::with_capacity(n_users);
        let mut out_recall_global: Vec<f64> = Vec::with_capacity(n_users);
        let mut out_precision_global: Vec<f64> = Vec::with_capacity(n_users);
        let mut out_ndcg_global: Vec<f64> = Vec::with_capacity(n_users);
        let mut out_rr_global: Vec<f64> = Vec::with_capacity(n_users);
        let mut out_rand_prec: Vec<f64> = Vec::with_capacity(n_users);
        let mut out_rand_ndcg: Vec<f64> = Vec::with_capacity(n_users);

        let mut out_recall_tier: [Vec<Option<f64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut out_precision_tier: [Vec<Option<f64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut out_ndcg_tier: [Vec<Option<f64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut out_rr_tier: [Vec<Option<f64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        let mut seen_in_slate: FxHashSet<i32> = FxHashSet::default();

        for &u_idx in &sorted_user_indices {
            let uid = slate.user_ids[u_idx];
            let Some(gt_set) = user_gt_all.get(&uid) else {
                continue;
            };
            let total_pos = gt_set.len();
            if total_pos == 0 {
                continue;
            }

            let u_tier = user_tier_map.get(&uid).copied().unwrap_or(-1);
            let row = &slate.movie_ids[u_idx * k..(u_idx + 1) * k];

            seen_in_slate.clear();
            let mut hits_global = 0usize;
            let mut dcg_global = 0.0_f64;
            let mut best_rr_global = 0.0_f64;

            let mut hits_tier = [0usize; 3];
            let mut dcg_tier = [0.0_f64; 3];
            let mut best_rr_tier = [0.0_f64; 3];

            for (pos0, &mid) in row.iter().enumerate() {
                if !seen_in_slate.insert(mid) {
                    continue;
                }
                if gt_set.contains(&mid) {
                    let rank_f = (pos0 + 1) as f64;
                    let rr_val = 1.0 / rank_f;
                    let disc = inv_log2_ranks[pos0];

                    hits_global += 1;
                    dcg_global += disc;
                    if rr_val > best_rr_global {
                        best_rr_global = rr_val;
                    }

                    if let Some(&mt) = movie_tier_map.get(&mid) {
                        if (0..=2).contains(&mt) {
                            let ti = mt as usize;
                            hits_tier[ti] += 1;
                            dcg_tier[ti] += disc;
                            if rr_val > best_rr_tier[ti] {
                                best_rr_tier[ti] = rr_val;
                            }
                        }
                    }
                }
            }

            let recall_g = (hits_global as f64) / (total_pos as f64);
            let prec_g = if k > 0 {
                (hits_global as f64) / (k as f64)
            } else {
                0.0
            };
            let idcg_g = idcg_table[total_pos.min(k)];
            let ndcg_g = if idcg_g > 0.0 {
                (dcg_global / idcg_g).clamp(0.0, 1.0)
            } else {
                0.0
            };

            assert_finite_in_range("recall_global", recall_g, 0.0, 1.0);
            assert_finite_in_range("precision_global", prec_g, 0.0, 1.0);
            assert_finite_in_range("ndcg_global", ndcg_g, 0.0, 1.0);
            assert_finite_in_range("rr_global", best_rr_global, 0.0, 1.0);

            let rand_p = ((total_pos as f64) / m_cat).min(1.0);
            let rand_n = if idcg_g > 0.0 {
                (((total_pos as f64) * expected_random_dcg_part1) / idcg_g).clamp(0.0, 1.0)
            } else {
                0.0
            };

            out_user_id.push(uid);
            out_user_tier.push(u_tier);
            out_recall_global.push(recall_g);
            out_precision_global.push(prec_g);
            out_ndcg_global.push(ndcg_g);
            out_rr_global.push(best_rr_global);
            out_rand_prec.push(rand_p);
            out_rand_ndcg.push(rand_n);

            for t in 0..3 {
                let gt_t_len = user_gt_by_tier[t].get(&uid).map_or(0, |s| s.len());
                if gt_t_len == 0 {
                    out_recall_tier[t].push(None);
                    out_precision_tier[t].push(None);
                    out_ndcg_tier[t].push(None);
                    out_rr_tier[t].push(None);
                } else {
                    let rec_t = (hits_tier[t] as f64) / (gt_t_len as f64);
                    let prec_t = if k > 0 {
                        (hits_tier[t] as f64) / (k as f64)
                    } else {
                        0.0
                    };
                    let idcg_t = idcg_table[gt_t_len.min(k)];
                    let ndcg_t = if idcg_t > 0.0 {
                        (dcg_tier[t] / idcg_t).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let rr_t = best_rr_tier[t];
                    assert_finite_in_range("recall_tier", rec_t, 0.0, 1.0);
                    assert_finite_in_range("precision_tier", prec_t, 0.0, 1.0);
                    assert_finite_in_range("ndcg_tier", ndcg_t, 0.0, 1.0);
                    assert_finite_in_range("rr_tier", rr_t, 0.0, 1.0);

                    out_recall_tier[t].push(Some(rec_t));
                    out_precision_tier[t].push(Some(prec_t));
                    out_ndcg_tier[t].push(Some(ndcg_t));
                    out_rr_tier[t].push(Some(rr_t));
                }
            }
        }

        let n_eval = out_user_id.len();
        let mut parquet_df = DataFrame::new(
            n_eval,
            vec![
                Column::new("user_id".into(), &out_user_id),
                Column::new("user_tier".into(), &out_user_tier),
                Column::new("recall_global".into(), &out_recall_global),
                Column::new("precision_global".into(), &out_precision_global),
                Column::new("ndcg_global".into(), &out_ndcg_global),
                Column::new("rr_global".into(), &out_rr_global),
                Column::new("recall_tier_0".into(), &out_recall_tier[0]),
                Column::new("recall_tier_1".into(), &out_recall_tier[1]),
                Column::new("recall_tier_2".into(), &out_recall_tier[2]),
                Column::new("precision_tier_0".into(), &out_precision_tier[0]),
                Column::new("precision_tier_1".into(), &out_precision_tier[1]),
                Column::new("precision_tier_2".into(), &out_precision_tier[2]),
                Column::new("ndcg_tier_0".into(), &out_ndcg_tier[0]),
                Column::new("ndcg_tier_1".into(), &out_ndcg_tier[1]),
                Column::new("ndcg_tier_2".into(), &out_ndcg_tier[2]),
                Column::new("rr_tier_0".into(), &out_rr_tier[0]),
                Column::new("rr_tier_1".into(), &out_rr_tier[1]),
                Column::new("rr_tier_2".into(), &out_rr_tier[2]),
            ],
        )?;
        assert_unique_i32_keys(&parquet_df, "user_id", &slate.tag)?;
        write_parquet_file(&mut parquet_df, parquet_path)?;

        let mut metrics = BTreeMap::new();
        let (rec_m, rec_s) = mean_and_sample_std(&out_recall_global);
        let (prec_m, prec_s) = mean_and_sample_std(&out_precision_global);
        let (ndcg_m, ndcg_s) = mean_and_sample_std(&out_ndcg_global);
        let (mrr_m, mrr_s) = mean_and_sample_std(&out_rr_global);
        let (rand_p_m, _) = mean_and_sample_std(&out_rand_prec);
        let (rand_n_m, rand_n_s) = mean_and_sample_std(&out_rand_ndcg);

        metrics.insert("n_samples_global".to_string(), n_eval as f64);
        metrics.insert(format!("recall_at_{}_mean", k), rec_m);
        metrics.insert(format!("recall_at_{}_std", k), rec_s);
        metrics.insert(format!("precision_at_{}_mean", k), prec_m);
        metrics.insert(format!("precision_at_{}_std", k), prec_s);
        metrics.insert(format!("ndcg_at_{}_mean", k), ndcg_m);
        metrics.insert(format!("ndcg_at_{}_std", k), ndcg_s);
        metrics.insert(format!("mrr_at_{}_mean", k), mrr_m);
        metrics.insert(format!("mrr_at_{}_std", k), mrr_s);
        metrics.insert(format!("recall_at_{}_mean_random", k), expected_random_recall);
        metrics.insert(format!("precision_at_{}_mean_random", k), rand_p_m);
        metrics.insert(format!("ndcg_at_{}_mean_random", k), rand_n_m);
        metrics.insert(format!("ndcg_at_{}_std_random", k), rand_n_s);

        for t in 0..3 {
            let mut u_rec = Vec::new();
            let mut u_prec = Vec::new();
            let mut u_ndcg = Vec::new();
            let mut u_mrr = Vec::new();
            for idx in 0..n_eval {
                if out_user_tier[idx] == (t as i32) {
                    u_rec.push(out_recall_global[idx]);
                    u_prec.push(out_precision_global[idx]);
                    u_ndcg.push(out_ndcg_global[idx]);
                    u_mrr.push(out_rr_global[idx]);
                }
            }
            let (urm, urs) = mean_and_sample_std(&u_rec);
            let (upm, ups) = mean_and_sample_std(&u_prec);
            let (unm, uns) = mean_and_sample_std(&u_ndcg);
            let (umm, ums) = mean_and_sample_std(&u_mrr);
            metrics.insert(format!("n_samples_user_tier_{}", t), u_rec.len() as f64);
            metrics.insert(format!("recall_at_{}_mean_user_tier_{}", k, t), urm);
            metrics.insert(format!("recall_at_{}_std_user_tier_{}", k, t), urs);
            metrics.insert(format!("precision_at_{}_mean_user_tier_{}", k, t), upm);
            metrics.insert(format!("precision_at_{}_std_user_tier_{}", k, t), ups);
            metrics.insert(format!("ndcg_at_{}_mean_user_tier_{}", k, t), unm);
            metrics.insert(format!("ndcg_at_{}_std_user_tier_{}", k, t), uns);
            metrics.insert(format!("mrr_at_{}_mean_user_tier_{}", k, t), umm);
            metrics.insert(format!("mrr_at_{}_std_user_tier_{}", k, t), ums);

            let mt_rec: Vec<f64> = out_recall_tier[t].iter().flatten().copied().collect();
            let mt_prec: Vec<f64> = out_precision_tier[t].iter().flatten().copied().collect();
            let mt_ndcg: Vec<f64> = out_ndcg_tier[t].iter().flatten().copied().collect();
            let mt_mrr: Vec<f64> = out_rr_tier[t].iter().flatten().copied().collect();
            metrics.insert(format!("n_samples_movie_tier_{}", t), mt_rec.len() as f64);
            metrics.insert(
                format!("recall_at_{}_mean_movie_tier_{}", k, t),
                mean_and_sample_std(&mt_rec).0,
            );
            metrics.insert(
                format!("precision_at_{}_mean_movie_tier_{}", k, t),
                mean_and_sample_std(&mt_prec).0,
            );
            metrics.insert(
                format!("ndcg_at_{}_mean_movie_tier_{}", k, t),
                mean_and_sample_std(&mt_ndcg).0,
            );
            metrics.insert(
                format!("mrr_at_{}_mean_movie_tier_{}", k, t),
                mean_and_sample_std(&mt_mrr).0,
            );
        }

        let mut conclusions = Vec::new();
        if rec_m > expected_random_recall * 3.0 {
            conclusions.push(format!(
                "STRONG RECALL LIFT [{}]: Global Recall@{} ({:.1}%) heavily outperforms the random expected baseline ({:.1}%).",
                slate.tag, k, rec_m * 100.0, expected_random_recall * 100.0
            ));
        } else if rec_m > expected_random_recall {
            conclusions.push(format!(
                "MODERATE RECALL LIFT [{}]: Global Recall@{} ({:.1}%) beats the random baseline ({:.1}%), with room for improvement.",
                slate.tag, k, rec_m * 100.0, expected_random_recall * 100.0
            ));
        } else {
            conclusions.push(format!(
                "RECALL FAILURE [{}]: Global Recall@{} ({:.1}%) fails to outperform random baseline ({:.1}%).",
                slate.tag, k, rec_m * 100.0, expected_random_recall * 100.0
            ));
        }

        if prec_m > rand_p_m * 3.0 {
            conclusions.push(format!(
                "STRONG PRECISION LIFT [{}]: Global Precision@{} ({:.2}%) heavily outperforms random expected precision ({:.2}%).",
                slate.tag, k, prec_m * 100.0, rand_p_m * 100.0
            ));
        } else if prec_m > rand_p_m {
            conclusions.push(format!(
                "MODERATE PRECISION LIFT [{}]: Global Precision@{} ({:.2}%) beats random ({:.2}%).",
                slate.tag, k, prec_m * 100.0, rand_p_m * 100.0
            ));
        } else {
            conclusions.push(format!(
                "PRECISION FAILURE [{}]: Global Precision@{} ({:.2}%) is at or below random ({:.2}%).",
                slate.tag, k, prec_m * 100.0, rand_p_m * 100.0
            ));
        }

        if mrr_m > 0.50 {
            conclusions.push(format!(
                "STRONG TOP-RANK SURFACING (MRR) [{}]: Global MRR@{} is {:.3} (first relevant hit averages inside top-2 slots).",
                slate.tag, k, mrr_m
            ));
        } else if mrr_m > 0.20 {
            conclusions.push(format!(
                "MODERATE TOP-RANK SURFACING (MRR) [{}]: Global MRR@{} is {:.3} (first relevant hit averages inside top-5 slots).",
                slate.tag, k, mrr_m
            ));
        } else {
            conclusions.push(format!(
                "WEAK TOP-RANK SURFACING (MRR) [{}]: Global MRR@{} is {:.3} (relevant hits appear deep in the slate).",
                slate.tag, k, mrr_m
            ));
        }

        let recall_power = metrics[&format!("recall_at_{}_mean_user_tier_0", k)];
        let recall_light = metrics[&format!("recall_at_{}_mean_user_tier_2", k)];
        if recall_power > recall_light * 1.5 {
            conclusions.push(format!(
                "EXCELLENT HISTORY UTILIZATION [{}]: Power users (Tier 0 Recall: {:.1}%) outperform light users (Tier 2 Recall: {:.1}%).",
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

        let ndcg_power = metrics[&format!("ndcg_at_{}_mean_user_tier_0", k)];
        let ndcg_light = metrics[&format!("ndcg_at_{}_mean_user_tier_2", k)];
        if ndcg_power > ndcg_light {
            conclusions.push(format!(
                "POWER USER RANKING ADVANTAGE [{}]: Power users achieve higher NDCG@{} ({:.2}% vs Tier 2 {:.2}%).",
                slate.tag, k, ndcg_power * 100.0, ndcg_light * 100.0
            ));
        } else {
            conclusions.push(format!(
                "STRONG NICHE USER RANKING [{}]: Light users achieve strong NDCG@{} ({:.2}% vs Tier 0 {:.2}%).",
                slate.tag, k, ndcg_light * 100.0, ndcg_power * 100.0
            ));
        }

        let ndcg_head = metrics[&format!("ndcg_at_{}_mean_movie_tier_0", k)];
        let ndcg_tail = metrics[&format!("ndcg_at_{}_mean_movie_tier_2", k)];
        if ndcg_head > ndcg_tail * 1.5 {
            conclusions.push(format!(
                "POPULARITY BIAS DETECTED [{}]: Head movies (Tier 0 NDCG: {:.2}%) heavily outrank long-tail items (Tier 2 NDCG: {:.2}%).",
                slate.tag, ndcg_head * 100.0, ndcg_tail * 100.0
            ));
        } else if ndcg_head > ndcg_tail * 1.15 {
            conclusions.push(format!(
                "MODERATE HEAD FAVORITISM [{}]: Head movies rank higher (Tier 0 NDCG: {:.2}%) than long-tail items (Tier 2 NDCG: {:.2}%).",
                slate.tag, ndcg_head * 100.0, ndcg_tail * 100.0
            ));
        } else if ndcg_tail > ndcg_head * 1.05 {
            conclusions.push(format!(
                "STRONG LONG-TAIL PERFORMANCE [{}]: Tail movies (Tier 2 NDCG: {:.2}%) outrank popular head items (Tier 0 NDCG: {:.2}%).",
                slate.tag, ndcg_tail * 100.0, ndcg_head * 100.0
            ));
        } else {
            conclusions.push(format!(
                "BALANCED ITEM TIER RANKING [{}]: NDCG@{} is consistent across Head ({:.2}%) and Tail ({:.2}%) movie tiers.",
                slate.tag, k, ndcg_head * 100.0, ndcg_tail * 100.0
            ));
        }

        Ok(SuiteReport {
            metrics,
            automated_conclusions: conclusions,
        })
    }

    // -------------------------------------------------------------------------
    // Suite 3: Coverage, Unbiased Gini, Shannon Entropy & Lorenz Curve PNG
    // -------------------------------------------------------------------------

    /// Unbiased discrete Gini coefficient over non-negative counts (including 0-count items).
    fn calculate_unbiased_gini(counts: &[u64]) -> f64 {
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
        assert_finite_in_range("gini_unbiased", g_unbiased, 0.0, 1.0);
        g_unbiased
    }

    /// Computes exact 100-point linearly interpolated Lorenz curve at p = 0.01..=1.00
    /// anchored at (0.0, 0.0), from ascending-sorted non-negative counts.
    fn compute_lorenz_100(sorted_counts: &[u64]) -> Vec<f64> {
        let n = sorted_counts.len();
        let total: f64 = sorted_counts.iter().map(|&c| c as f64).sum();
        if n == 0 || total <= 0.0 {
            return vec![0.0; 100];
        }
        let mut cum_y = Vec::with_capacity(n + 1);
        cum_y.push(0.0_f64);
        let mut running = 0.0_f64;
        for &c in sorted_counts {
            running += c as f64;
            cum_y.push((running / total).clamp(0.0, 1.0));
        }

        let n_f = n as f64;
        let mut lorenz = Vec::with_capacity(100);
        for step in 1..=100 {
            let p = (step as f64) / 100.0;
            let scaled = p * n_f;
            let idx_lo = (scaled.floor() as usize).min(n);
            let idx_hi = (idx_lo + 1).min(n);
            let frac = (scaled - (idx_lo as f64)).clamp(0.0, 1.0);
            let val = if idx_lo == idx_hi {
                cum_y[idx_lo]
            } else {
                cum_y[idx_lo] + frac * (cum_y[idx_hi] - cum_y[idx_lo])
            };
            lorenz.push(val.clamp(0.0, 1.0));
        }
        assert_lorenz_monotone(&lorenz);
        lorenz
    }

    fn plot_lorenz_curve_png(
        lorenz_100: &[f64],
        k: usize,
        tag: &str,
        gini: f64,
        out_path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        ensure_plotters_font_registered();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let root = BitMapBackend::new(out_path, (800, 620)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(
                format!("Catalog Exposure Lorenz Curve ({}, k={}, Gini={:.3})", tag, k, gini),
                ("sans-serif", 19).into_font(),
            )
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(55)
            .build_cartesian_2d(0.0_f64..100.0_f64, 0.0_f64..1.0_f64)?;

        chart
            .configure_mesh()
            .x_desc("Cumulative % of Movie Catalog (Least to Most Popular)")
            .y_desc("Cumulative Share of Recommendations")
            .draw()?;

        let mut pts = Vec::with_capacity(lorenz_100.len() + 1);
        pts.push((0.0_f64, 0.0_f64));
        for (i, &y) in lorenz_100.iter().enumerate() {
            pts.push(((i + 1) as f64, y));
        }

        // Shade Gini area between y = x/100 and the Lorenz curve
        let mut poly: Vec<(f64, f64)> = Vec::with_capacity(pts.len() * 2);
        for &(x, _) in &pts {
            poly.push((x, x / 100.0));
        }
        for &(x, y) in pts.iter().rev() {
            poly.push((x, y));
        }
        chart.draw_series(std::iter::once(Polygon::new(
            poly,
            RGBColor(25, 65, 165).mix(0.15).filled(),
        )))?;

        chart
            .draw_series(LineSeries::new(
                vec![(0.0, 0.0), (100.0, 1.0)],
                RGBColor(128, 128, 128).stroke_width(2),
            ))?
            .label("Perfect Equality (Gini=0.000)")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(128, 128, 128)));

        chart
            .draw_series(LineSeries::new(
                pts,
                RGBColor(20, 50, 150).stroke_width(3),
            ))?
            .label(format!("{} (Gini={:.3})", tag, gini))
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(20, 50, 150)));

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperLeft)
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()?;

        root.present()?;
        Ok(())
    }

    fn evaluate_coverage_and_gini(
        movie_tiers_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        slate: &SlateView<'_>,
        parquet_dir: &Path,
        summary_dir: &Path,
    ) -> Result<SuiteReport, Box<dyn Error>> {
        let k = slate.k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();
        assert_eq!(slate.movie_ids.len(), n_users * k);

        let movie_tier_map = collect_tier_map(movie_tiers_df, "movie_id", "movie_tier")?;
        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;

        let n_catalog = movie_tier_map.len();
        let mut catalog_tier_sizes = [0usize; 3];
        for &mt in movie_tier_map.values() {
            if (0..=2).contains(&mt) {
                catalog_tier_sizes[mt as usize] += 1;
            }
        }

        let mut global_counts: FxHashMap<i32, u64> =
            FxHashMap::with_capacity_and_hasher(n_catalog, Default::default());
        for &mid in movie_tier_map.keys() {
            global_counts.insert(mid, 0);
        }

        let mut unique_global: FxHashSet<i32> = FxHashSet::default();
        let mut unique_by_m_tier: [FxHashSet<i32>; 3] =
            [FxHashSet::default(), FxHashSet::default(), FxHashSet::default()];
        let mut unique_by_u_tier: [FxHashSet<i32>; 3] =
            [FxHashSet::default(), FxHashSet::default(), FxHashSet::default()];
        let mut unique_by_u_m_tier: [[FxHashSet<i32>; 3]; 3] = [
            [FxHashSet::default(), FxHashSet::default(), FxHashSet::default()],
            [FxHashSet::default(), FxHashSet::default(), FxHashSet::default()],
            [FxHashSet::default(), FxHashSet::default(), FxHashSet::default()],
        ];
        let mut counts_by_u_tier: [FxHashMap<i32, u64>; 3] = [
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
        ];
        let mut users_by_u_tier: [Vec<(u64, i32, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for u_idx in 0..n_users {
            let uid = slate.user_ids[u_idx];
            let u_tier = user_tier_map.get(&uid).copied().unwrap_or(-1);
            if (0..=2).contains(&u_tier) {
                users_by_u_tier[u_tier as usize].push((knuth_hash_i32(uid), uid, u_idx));
            }
            let row = &slate.movie_ids[u_idx * k..(u_idx + 1) * k];
            for &mid in row {
                *global_counts.entry(mid).or_insert(0) += 1;
                let mt_opt = movie_tier_map.get(&mid).copied();
                if let Some(mt) = mt_opt {
                    unique_global.insert(mid);
                    if (0..=2).contains(&mt) {
                        unique_by_m_tier[mt as usize].insert(mid);
                    }
                    if (0..=2).contains(&u_tier) {
                        let ut = u_tier as usize;
                        unique_by_u_tier[ut].insert(mid);
                        if (0..=2).contains(&mt) {
                            unique_by_u_m_tier[ut][mt as usize].insert(mid);
                        }
                    }
                }
                if (0..=2).contains(&u_tier) {
                    *counts_by_u_tier[u_tier as usize].entry(mid).or_insert(0) += 1;
                }
            }
        }

        // Deterministic sort by (retrieval_count, movie_id) across FULL catalog (including 0-count items)
        let mut catalog_rows: Vec<(u64, i32, i32)> = movie_tier_map
            .iter()
            .map(|(&mid, &mt)| (global_counts.get(&mid).copied().unwrap_or(0), mid, mt))
            .collect();
        catalog_rows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let pq_movie_ids: Vec<i32> = catalog_rows.iter().map(|r| r.1).collect();
        let pq_movie_tiers: Vec<i32> = catalog_rows.iter().map(|r| r.2).collect();
        let pq_counts: Vec<u64> = catalog_rows.iter().map(|r| r.0).collect();

        let mut freq_df = DataFrame::new(
            catalog_rows.len(),
            vec![
                Column::new("movie_id".into(), &pq_movie_ids),
                Column::new("movie_tier".into(), &pq_movie_tiers),
                Column::new("retrieval_count".into(), &pq_counts),
            ],
        )?;
        assert_unique_i32_keys(&freq_df, "movie_id", &format!("item_freq_{}", tag))?;
        write_parquet_file(
            &mut freq_df,
            &parquet_dir.join(format!("item_frequencies_top_{}_{}.parquet", k, tag)),
        )?;

        let total_recs: u64 = pq_counts.iter().sum();
        let full_gini = calculate_unbiased_gini(&pq_counts);
        let (norm_entropy, effective_catalog_size) = if total_recs > 0 && n_catalog > 1 {
            let total_f = total_recs as f64;
            let h: f64 = pq_counts
                .iter()
                .filter(|&&c| c > 0)
                .map(|&c| {
                    let p = (c as f64) / total_f;
                    -p * p.ln()
                })
                .sum();
            let h_norm = (h / (n_catalog as f64).ln()).clamp(0.0, 1.0);
            let eff = h.exp().clamp(0.0, n_catalog as f64);
            (h_norm, eff)
        } else if total_recs > 0 {
            (0.0, 1.0)
        } else {
            (0.0, 0.0)
        };
        assert_finite_in_range("uniformity_entropy", norm_entropy, 0.0, 1.0);
        assert_finite_in_range(
            "effective_catalog_size",
            effective_catalog_size,
            0.0,
            (n_catalog.max(1)) as f64,
        );

        let lorenz_100 = compute_lorenz_100(&pq_counts);
        let bottom_80_share = lorenz_100[79];
        let top_10_share = (1.0 - lorenz_100[89]).clamp(0.0, 1.0);
        assert_finite_in_range("bottom_80_share", bottom_80_share, 0.0, 1.0);
        assert_finite_in_range("top_10_share", top_10_share, 0.0, 1.0);

        write_json_pretty(
            &summary_dir.join(format!("lorenz_curve_top_{}_{}.json", k, tag)),
            &lorenz_100,
        )?;
        plot_lorenz_curve_png(
            &lorenz_100,
            k,
            tag,
            full_gini,
            &summary_dir
                .join("coverage_plots")
                .join(format!("lorenz_curve_top_{}_{}.png", k, tag)),
        )?;

        let mut metrics = BTreeMap::new();
        let n_cat_f = n_catalog.max(1) as f64;
        let full_cov = (unique_global.len() as f64) / n_cat_f;
        assert_finite_in_range("coverage_full", full_cov, 0.0, 1.0);
        metrics.insert(format!("coverage_at_{}_full_{}", k, tag), full_cov);

        for m_tier in 0..3 {
            let denom = catalog_tier_sizes[m_tier].max(1) as f64;
            let cov = (unique_by_m_tier[m_tier].len() as f64) / denom;
            metrics.insert(
                format!("coverage_at_{}_movie_tier_{}_{}", k, m_tier, tag),
                cov,
            );
            let tier_counts: Vec<u64> = catalog_rows
                .iter()
                .filter(|r| r.2 == m_tier as i32)
                .map(|r| r.0)
                .collect();
            metrics.insert(
                format!("gini_at_{}_movie_tier_{}_{}", k, m_tier, tag),
                calculate_unbiased_gini(&tier_counts),
            );
        }

        // Sample-size equalized user-tier Gini
        for bucket in &mut users_by_u_tier {
            bucket.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }
        let min_tier_users = users_by_u_tier
            .iter()
            .map(|b| b.len())
            .filter(|&c| c > 0)
            .min()
            .unwrap_or(0);

        for u_tier in 0..3 {
            let cov = (unique_by_u_tier[u_tier].len() as f64) / n_cat_f;
            metrics.insert(
                format!("coverage_at_{}_user_tier_{}_{}", k, u_tier, tag),
                cov,
            );
            for m_tier in 0..3 {
                let denom = catalog_tier_sizes[m_tier].max(1) as f64;
                let cross_cov = (unique_by_u_m_tier[u_tier][m_tier].len() as f64) / denom;
                metrics.insert(
                    format!(
                        "coverage_at_{}_user_tier_{}_movie_tier_{}_{}",
                        k, u_tier, m_tier, tag
                    ),
                    cross_cov,
                );
            }

            let raw_u_counts: Vec<u64> = movie_tier_map
                .keys()
                .map(|mid| counts_by_u_tier[u_tier].get(mid).copied().unwrap_or(0))
                .collect();
            metrics.insert(
                format!("gini_at_{}_user_tier_{}_{}", k, u_tier, tag),
                calculate_unbiased_gini(&raw_u_counts),
            );

            let eq_gini = if min_tier_users > 0 && users_by_u_tier[u_tier].len() >= min_tier_users {
                let mut eq_map: FxHashMap<i32, u64> = FxHashMap::default();
                for &(_, _, u_idx) in users_by_u_tier[u_tier].iter().take(min_tier_users) {
                    let row = &slate.movie_ids[u_idx * k..(u_idx + 1) * k];
                    for &mid in row {
                        *eq_map.entry(mid).or_insert(0) += 1;
                    }
                }
                let eq_counts: Vec<u64> = movie_tier_map
                    .keys()
                    .map(|mid| eq_map.get(mid).copied().unwrap_or(0))
                    .collect();
                calculate_unbiased_gini(&eq_counts)
            } else {
                0.0
            };
            metrics.insert(
                format!("gini_equalized_at_{}_user_tier_{}_{}", k, u_tier, tag),
                eq_gini,
            );
        }

        metrics.insert(format!("gini_at_{}_full_{}", k, tag), full_gini);
        metrics.insert(
            format!("uniformity_entropy_at_{}_full_{}", k, tag),
            norm_entropy,
        );
        metrics.insert(
            format!("effective_catalog_size_at_{}_full_{}", k, tag),
            effective_catalog_size,
        );
        metrics.insert(
            format!("lorenz_at_{}_bottom_80_share_{}", k, tag),
            bottom_80_share,
        );
        metrics.insert(format!("lorenz_at_{}_top_10_share_{}", k, tag), top_10_share);

        let mut conclusions = Vec::new();
        if total_recs > 0 {
            if full_gini > 0.90 {
                conclusions.push(format!(
                    "SEVERE POPULARITY CONCENTRATION [{}]: Gini is {:.3} (Effective Catalog: {:.0} items). Recommendations collapse onto blockbuster items.",
                    tag, full_gini, effective_catalog_size
                ));
            } else if full_gini < 0.45 {
                conclusions.push(format!(
                    "HIGHLY UNIFORM EXPOSURE [{}]: Gini is {:.3} (Effective Catalog: {:.0} items). Exposure is spread broadly across the catalog.",
                    tag, full_gini, effective_catalog_size
                ));
            } else {
                conclusions.push(format!(
                    "HEALTHY EXPOSURE BALANCE [{}]: Gini is {:.3} (Effective Catalog: {:.0} items, Normalized Entropy: {:.3}).",
                    tag, full_gini, effective_catalog_size, norm_entropy
                ));
            }

            if bottom_80_share < 0.05 {
                conclusions.push(format!(
                    "DEAD TAIL [{}]: Bottom 80% of catalog receives only {:.1}% of slots.",
                    tag,
                    bottom_80_share * 100.0
                ));
            } else if bottom_80_share > 0.15 {
                conclusions.push(format!(
                    "STRONG TAIL [{}]: Bottom 80% of catalog captures {:.1}% of slots.",
                    tag,
                    bottom_80_share * 100.0
                ));
            } else {
                conclusions.push(format!(
                    "MODERATE TAIL [{}]: Bottom 80% of catalog captures {:.1}% of slots.",
                    tag,
                    bottom_80_share * 100.0
                ));
            }

            if top_10_share > 0.75 {
                conclusions.push(format!(
                    "HEAD HEAVY [{}]: Top 10% of items consume {:.1}% of all recommendation slots.",
                    tag,
                    top_10_share * 100.0
                ));
            } else {
                conclusions.push(format!(
                    "DIVERSE HEAD [{}]: Top 10% of items consume {:.1}% of slots, leaving room for torso/tail.",
                    tag,
                    top_10_share * 100.0
                ));
            }

            let g_power = metrics[&format!("gini_equalized_at_{}_user_tier_0_{}", k, tag)];
            let g_light = metrics[&format!("gini_equalized_at_{}_user_tier_2_{}", k, tag)];
            if g_power < g_light - 0.02 {
                conclusions.push(format!(
                    "POWER USER DIVERSIFICATION [{}]: Power users (Tier 0 Equalized Gini: {:.3}) exhibit broader exposure than light users (Tier 2: {:.3}).",
                    tag, g_power, g_light
                ));
            } else if g_power > g_light + 0.02 {
                conclusions.push(format!(
                    "LIGHT/NICHE USER DIVERSIFICATION [{}]: Light users (Tier 2 Equalized Gini: {:.3}) receive broader exposure than power users (Tier 0: {:.3}).",
                    tag, g_light, g_power
                ));
            } else {
                conclusions.push(format!(
                    "UNIFORM COHORT CONCENTRATION [{}]: Power (Tier 0: {:.3}) and Light (Tier 2: {:.3}) users show similar equalized catalog concentration.",
                    tag, g_power, g_light
                ));
            }
        }

        Ok(SuiteReport {
            metrics,
            automated_conclusions: conclusions,
        })
    }

    // -------------------------------------------------------------------------
    // Suite 4: Popularity Bias & Log-Popularity Amplification
    // -------------------------------------------------------------------------

    fn evaluate_popularity_bias(
        train_history_df: &LazyFrame,
        pos_train_df: &LazyFrame,
        pos_test_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        slate: &SlateView<'_>,
        parquet_dir: &Path,
    ) -> Result<SuiteReport, Box<dyn Error>> {
        let k = slate.k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();
        assert_eq!(slate.movie_ids.len(), n_users * k);

        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;

        // 1. Raw training popularity counts (from train_history_df)
        let hist_df = train_history_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;
        let mut raw_movie_pop: FxHashMap<i32, u64> = FxHashMap::default();
        let mut user_hist_movies: FxHashMap<i32, Vec<i32>> = FxHashMap::default();
        for (u_opt, m_opt) in hist_df
            .column("user_id")?
            .i32()?
            .iter()
            .zip(hist_df.column("movie_id")?.i32()?.iter())
        {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                *raw_movie_pop.entry(m).or_insert(0) += 1;
                user_hist_movies.entry(u).or_default().push(m);
            }
        }

        // 2. Positive-train log2(1 + pos_train_count) map (per recsys-metrics-math.md)
        let pos_tr_df = pos_train_df
            .clone()
            .select([col("movie_id").cast(DataType::Int32)])
            .collect()?;
        let mut pos_train_counts: FxHashMap<i32, u64> = FxHashMap::default();
        for m in pos_tr_df.column("movie_id")?.i32()?.iter().flatten() {
            *pos_train_counts.entry(m).or_insert(0) += 1;
        }
        let log_pop_of = |mid: i32| -> f64 {
            let c = pos_train_counts.get(&mid).copied().unwrap_or(0);
            (1.0 + (c as f64)).log2()
        };

        // 3. Held-out positive test items per user
        let pos_te_df = pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;
        let mut user_gt_movies: FxHashMap<i32, Vec<i32>> = FxHashMap::default();
        for (u_opt, m_opt) in pos_te_df
            .column("user_id")?
            .i32()?
            .iter()
            .zip(pos_te_df.column("movie_id")?.i32()?.iter())
        {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                user_gt_movies.entry(u).or_default().push(m);
            }
        }

        let mut sorted_indices: Vec<usize> = (0..n_users).collect();
        sorted_indices.sort_unstable_by_key(|&i| slate.user_ids[i]);

        let mut out_uid = Vec::with_capacity(n_users);
        let mut out_utier = Vec::with_capacity(n_users);
        let mut out_hist_pop = Vec::with_capacity(n_users);
        let mut out_rec_pop = Vec::with_capacity(n_users);
        let mut out_pop_delta = Vec::with_capacity(n_users);
        let mut out_retr_log_pop = Vec::with_capacity(n_users);
        let mut out_gt_log_pop = Vec::with_capacity(n_users);
        let mut out_delta_log_pop = Vec::with_capacity(n_users);

        for &u_idx in &sorted_indices {
            let uid = slate.user_ids[u_idx];
            let Some(gt_movies) = user_gt_movies.get(&uid) else {
                continue;
            };
            if gt_movies.is_empty() {
                continue;
            }
            let row = &slate.movie_ids[u_idx * k..(u_idx + 1) * k];
            let rec_mean_pop = if k > 0 {
                row.iter()
                    .map(|mid| raw_movie_pop.get(mid).copied().unwrap_or(0) as f64)
                    .sum::<f64>()
                    / (k as f64)
            } else {
                0.0
            };
            let hist_mean_pop = match user_hist_movies.get(&uid) {
                Some(hm) if !hm.is_empty() => {
                    hm.iter()
                        .map(|mid| raw_movie_pop.get(mid).copied().unwrap_or(0) as f64)
                        .sum::<f64>()
                        / (hm.len() as f64)
                }
                _ => 0.0,
            };
            let pop_delta = rec_mean_pop - hist_mean_pop;

            let retr_log = if k > 0 {
                row.iter().map(|&mid| log_pop_of(mid)).sum::<f64>() / (k as f64)
            } else {
                0.0
            };
            let gt_log = gt_movies.iter().map(|&mid| log_pop_of(mid)).sum::<f64>()
                / (gt_movies.len() as f64);
            let delta_log = retr_log - gt_log;

            out_uid.push(uid);
            out_utier.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            out_hist_pop.push(hist_mean_pop);
            out_rec_pop.push(rec_mean_pop);
            out_pop_delta.push(pop_delta);
            out_retr_log_pop.push(retr_log);
            out_gt_log_pop.push(gt_log);
            out_delta_log_pop.push(delta_log);
        }

        let mut pq_df = DataFrame::new(
            out_uid.len(),
            vec![
                Column::new("user_id".into(), &out_uid),
                Column::new("user_tier".into(), &out_utier),
                Column::new("hist_mean_pop".into(), &out_hist_pop),
                Column::new("rec_mean_pop".into(), &out_rec_pop),
                Column::new("pop_bias_delta".into(), &out_pop_delta),
                Column::new("retrieved_log_pop".into(), &out_retr_log_pop),
                Column::new("ground_truth_log_pop".into(), &out_gt_log_pop),
                Column::new("delta_log_pop".into(), &out_delta_log_pop),
            ],
        )?;
        assert_unique_i32_keys(&pq_df, "user_id", &format!("pop_bias_{}", tag))?;
        write_parquet_file(
            &mut pq_df,
            &parquet_dir.join(format!("popularity_bias_k_{}_{}.parquet", k, tag)),
        )?;

        let rec_pop_mean = mean_and_sample_std(&out_rec_pop).0;
        let hist_pop_mean = mean_and_sample_std(&out_hist_pop).0;
        let pop_delta_mean = mean_and_sample_std(&out_pop_delta).0;
        let abs_pop_delta_mean = mean_and_sample_std(
            &out_pop_delta.iter().map(|v| v.abs()).collect::<Vec<_>>(),
        )
        .0;

        let retr_log_mean = mean_and_sample_std(&out_retr_log_pop).0;
        let gt_log_mean = mean_and_sample_std(&out_gt_log_pop).0;
        let (delta_log_mean, delta_log_std) = mean_and_sample_std(&out_delta_log_pop);
        let abs_delta_log_mean = mean_and_sample_std(
            &out_delta_log_pop.iter().map(|v| v.abs()).collect::<Vec<_>>(),
        )
        .0;
        let amp_ratio = if gt_log_mean > 1e-9 {
            retr_log_mean / gt_log_mean
        } else {
            0.0
        };

        let mut metrics = BTreeMap::new();
        metrics.insert(format!("pop_bias_rec_mean_k_{}_{}", k, tag), rec_pop_mean);
        metrics.insert(format!("pop_bias_hist_mean_{}", tag), hist_pop_mean);
        metrics.insert(
            format!("pop_bias_delta_mean_k_{}_{}", k, tag),
            pop_delta_mean,
        );
        metrics.insert(
            format!("abs_pop_bias_delta_mean_k_{}_{}", k, tag),
            abs_pop_delta_mean,
        );
        metrics.insert(
            format!("mean_retrieved_log_pop_k_{}_{}", k, tag),
            retr_log_mean,
        );
        metrics.insert(format!("mean_ground_truth_log_pop_{}", tag), gt_log_mean);
        metrics.insert(
            format!("delta_log_pop_mean_k_{}_{}", k, tag),
            delta_log_mean,
        );
        metrics.insert(format!("delta_log_pop_std_k_{}_{}", k, tag), delta_log_std);
        metrics.insert(
            format!("abs_delta_log_pop_mean_k_{}_{}", k, tag),
            abs_delta_log_mean,
        );
        metrics.insert(
            format!("log_pop_amplification_ratio_k_{}_{}", k, tag),
            amp_ratio,
        );

        for t in 0..3 {
            let mut t_hist = Vec::new();
            let mut t_rec = Vec::new();
            let mut t_pop_delta = Vec::new();
            let mut t_retr = Vec::new();
            let mut t_gt = Vec::new();
            let mut t_delta = Vec::new();
            for i in 0..out_uid.len() {
                if out_utier[i] == t as i32 {
                    t_hist.push(out_hist_pop[i]);
                    t_rec.push(out_rec_pop[i]);
                    t_pop_delta.push(out_pop_delta[i]);
                    t_retr.push(out_retr_log_pop[i]);
                    t_gt.push(out_gt_log_pop[i]);
                    t_delta.push(out_delta_log_pop[i]);
                }
            }
            let th_m = mean_and_sample_std(&t_hist).0;
            let trec_m = mean_and_sample_std(&t_rec).0;
            let tpd_m = mean_and_sample_std(&t_pop_delta).0;
            let tr_m = mean_and_sample_std(&t_retr).0;
            let tg_m = mean_and_sample_std(&t_gt).0;
            let (td_m, td_s) = mean_and_sample_std(&t_delta);

            metrics.insert(format!("pop_bias_hist_mean_user_tier_{}_{}", t, tag), th_m);
            metrics.insert(
                format!("pop_bias_rec_mean_k_{}_user_tier_{}_{}", k, t, tag),
                trec_m,
            );
            metrics.insert(
                format!("pop_bias_delta_mean_k_{}_user_tier_{}_{}", k, t, tag),
                tpd_m,
            );
            metrics.insert(
                format!("mean_ground_truth_log_pop_user_tier_{}_{}", t, tag),
                tg_m,
            );
            metrics.insert(
                format!("mean_retrieved_log_pop_k_{}_user_tier_{}_{}", k, t, tag),
                tr_m,
            );
            metrics.insert(
                format!("delta_log_pop_mean_k_{}_user_tier_{}_{}", k, t, tag),
                td_m,
            );
            metrics.insert(
                format!("delta_log_pop_std_k_{}_user_tier_{}_{}", k, t, tag),
                td_s,
            );
            metrics.insert(
                format!(
                    "log_pop_amplification_ratio_k_{}_user_tier_{}_{}",
                    k, t, tag
                ),
                if tg_m > 1e-9 { tr_m / tg_m } else { 0.0 },
            );
        }

        let mut conclusions = Vec::new();
        if amp_ratio > 1.15 {
            conclusions.push(format!(
                "[HIGH POPULARITY BIAS] [{}]: Amplifies log-popularity by {:.2}x (Delta LogPop: {:+.2}; Retrieved {:.2} vs GT {:.2}).",
                tag, amp_ratio, delta_log_mean, retr_log_mean, gt_log_mean
            ));
        } else if amp_ratio < 0.55 || delta_log_mean < -3.0 {
            conclusions.push(format!(
                "[AGGRESSIVE POPULARITY SUPPRESSION] [{}]: Suppresses log-popularity to {:.2}x (Delta LogPop: {:+.2}; Retrieved {:.2} vs GT {:.2}).",
                tag, amp_ratio, delta_log_mean, retr_log_mean, gt_log_mean
            ));
        } else if amp_ratio < 0.85 {
            conclusions.push(format!(
                "[LOG-Q TAIL EXPLORATION] [{}]: Reaches deeper into torso/tail inventory (Ratio: {:.2}x, Delta LogPop: {:+.2}; Retrieved {:.2} vs GT {:.2}).",
                tag, amp_ratio, delta_log_mean, retr_log_mean, gt_log_mean
            ));
        } else {
            conclusions.push(format!(
                "[NEUTRAL POPULARITY] [{}]: Preserves natural consumption popularity (Ratio: {:.2}x, Delta LogPop: {:+.2}).",
                tag, amp_ratio, delta_log_mean
            ));
        }

        Ok(SuiteReport {
            metrics,
            automated_conclusions: conclusions,
        })
    }

    // -------------------------------------------------------------------------
    // Suite 5: Inter-List (IUD) & Intra-List (ILD) Diversity
    // -------------------------------------------------------------------------

    /// Deterministic SplitMix64 PRNG (zero OS entropy) for Monte Carlo baselines.
    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        #[inline]
        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }

        #[inline]
        fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() as usize) % bound
        }
    }

    fn unit_normalize_catalog(raw_embs: &[f32], embed_len: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; raw_embs.len()];
        if embed_len == 0 {
            return out;
        }
        for (src, dst) in raw_embs
            .chunks_exact(embed_len)
            .zip(out.chunks_exact_mut(embed_len))
        {
            let norm_sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let norm = norm_sq.sqrt();
            if norm > 1e-12 {
                let inv = 1.0 / norm;
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = ((s as f64) * inv) as f32;
                }
            }
        }
        out
    }

    fn compute_slate_ild(norm_catalog: &[f32], embed_len: usize, item_indices: &[usize]) -> f64 {
        let n = item_indices.len();
        if n < 2 || embed_len == 0 {
            return 0.0;
        }
        let mut dist_sum = 0.0_f64;
        let mut pairs = 0usize;
        for a in 0..n {
            let va = &norm_catalog[item_indices[a] * embed_len..(item_indices[a] + 1) * embed_len];
            for b in (a + 1)..n {
                let vb =
                    &norm_catalog[item_indices[b] * embed_len..(item_indices[b] + 1) * embed_len];
                let mut dot = 0.0_f64;
                for d in 0..embed_len {
                    dot += (va[d] as f64) * (vb[d] as f64);
                }
                let cos_dist = (1.0 - dot.clamp(-1.0, 1.0)).clamp(0.0, 2.0);
                dist_sum += cos_dist;
                pairs += 1;
            }
        }
        if pairs > 0 {
            dist_sum / (pairs as f64)
        } else {
            0.0
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_diversity_metrics(
        user_tiers_df: &LazyFrame,
        movie_catalog_embeddings: &[f32],
        embed_len: usize,
        min_movie_id: usize,
        num_catalog_movies: usize,
        slate: &SlateView<'_>,
        parquet_dir: &Path,
    ) -> Result<SuiteReport, Box<dyn Error>> {
        let k = slate.k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();
        assert_eq!(slate.movie_ids.len(), n_users * k);

        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;
        let norm_catalog = unit_normalize_catalog(movie_catalog_embeddings, embed_len);
        let n_emb_movies = if embed_len > 0 {
            norm_catalog.len() / embed_len
        } else {
            0
        };

        // 1. Inter-List Diversity (IUD) on deterministic sample of up to 500 users
        let mut hashed_users: Vec<(u64, i32, usize)> = (0..n_users)
            .map(|idx| {
                let uid = slate.user_ids[idx];
                (knuth_hash_i32(uid), uid, idx)
            })
            .collect();
        hashed_users.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let sample_n = hashed_users.len().min(500);
        let sampled_indices: Vec<usize> = hashed_users[..sample_n].iter().map(|t| t.2).collect();

        // Pre-sort deduplicated slates for fast O(K) merge intersection
        let sampled_slates: Vec<Vec<i32>> = sampled_indices
            .iter()
            .map(|&u_idx| {
                let mut s = slate.movie_ids[u_idx * k..(u_idx + 1) * k].to_vec();
                s.sort_unstable();
                s.dedup();
                s
            })
            .collect();

        let sampled_iud: Vec<f64> = if sample_n >= 2 {
            (0..sample_n)
                .into_par_iter()
                .map(|i| {
                    let si = &sampled_slates[i];
                    let mut j_sum = 0.0_f64;
                    for j in 0..sample_n {
                        if i == j {
                            continue;
                        }
                        let sj = &sampled_slates[j];
                        let mut p = 0usize;
                        let mut q = 0usize;
                        let mut inter = 0usize;
                        while p < si.len() && q < sj.len() {
                            match si[p].cmp(&sj[q]) {
                                Ordering::Equal => {
                                    inter += 1;
                                    p += 1;
                                    q += 1;
                                }
                                Ordering::Less => p += 1,
                                Ordering::Greater => q += 1,
                            }
                        }
                        let union = si.len() + sj.len() - inter;
                        let jacc = if union > 0 {
                            (inter as f64) / (union as f64)
                        } else {
                            0.0
                        };
                        j_sum += jacc;
                    }
                    let mean_j = j_sum / ((sample_n - 1) as f64);
                    (1.0 - mean_j).clamp(0.0, 1.0)
                })
                .collect()
        } else {
            vec![0.0; sample_n]
        };

        let mut iud_by_user_idx: FxHashMap<usize, f64> = FxHashMap::default();
        let (interlist_mean, mean_jaccard) = if sample_n >= 2 && k > 0 {
            for (&u_idx, &val) in sampled_indices.iter().zip(sampled_iud.iter()) {
                assert_finite_in_range("interlist_diversity", val, 0.0, 1.0);
                iud_by_user_idx.insert(u_idx, val);
            }
            let mean_iud = sampled_iud.iter().sum::<f64>() / (sampled_iud.len() as f64);
            (mean_iud, (1.0 - mean_iud).clamp(0.0, 1.0))
        } else {
            (0.0, 0.0)
        };
        let m_cat = num_catalog_movies.max(k);
        let expected_random_jaccard = if k > 0 {
            (k as f64) / (((2 * m_cat).saturating_sub(k)).max(1) as f64)
        } else {
            0.0
        };
        let expected_random_iud = (1.0 - expected_random_jaccard).clamp(0.0, 1.0);
        let jaccard_multiplier = if sample_n >= 2 && expected_random_jaccard > 1e-9 {
            mean_jaccard / expected_random_jaccard
        } else {
            0.0
        };

        // 2. Intra-List Diversity (ILD) across ALL users + 200 deterministic Monte Carlo random slates
        let min_id_i32 = min_movie_id as i32;
        let all_ild: Vec<f64> = (0..n_users)
            .into_par_iter()
            .map(|u_idx| {
                let row = &slate.movie_ids[u_idx * k..(u_idx + 1) * k];
                let mut indices = Vec::with_capacity(k);
                for &mid in row {
                    if mid >= min_id_i32 {
                        let idx = (mid - min_id_i32) as usize;
                        if idx < n_emb_movies {
                            indices.push(idx);
                        }
                    }
                }
                compute_slate_ild(&norm_catalog, embed_len, &indices)
            })
            .collect();

        for &v in &all_ild {
            assert_finite_in_range("intralist_diversity", v, 0.0, 2.0);
        }
        let intralist_mean = if !all_ild.is_empty() {
            all_ild.iter().sum::<f64>() / (all_ild.len() as f64)
        } else {
            0.0
        };

        // 200 deterministic Monte Carlo random slates of size min(k, n_emb_movies)
        let n_mc_slates = 200usize;
        let mc_k = k.min(n_emb_movies);
        let ild_random_baseline = if mc_k >= 2 && n_emb_movies >= 2 {
            let mut rng = SplitMix64::new(42);
            let mut mc_slates: Vec<Vec<usize>> = Vec::with_capacity(n_mc_slates);
            let mut used = FxHashSet::default();
            for _ in 0..n_mc_slates {
                used.clear();
                let mut slate_idx = Vec::with_capacity(mc_k);
                while slate_idx.len() < mc_k {
                    let cand = rng.next_usize(n_emb_movies);
                    if used.insert(cand) {
                        slate_idx.push(cand);
                    }
                }
                mc_slates.push(slate_idx);
            }
            let mc_ilds: Vec<f64> = mc_slates
                .par_iter()
                .map(|s| compute_slate_ild(&norm_catalog, embed_len, s))
                .collect();
            // Sequential sum for bit-reproducible floating-point accumulation
            let sum_mc: f64 = mc_ilds.iter().sum();
            sum_mc / (n_mc_slates as f64)
        } else {
            0.0
        };
        assert_finite_in_range("ild_random_baseline", ild_random_baseline, 0.0, 2.0);
        let ild_diversity_ratio = if ild_random_baseline > 1e-9 {
            intralist_mean / ild_random_baseline
        } else {
            0.0
        };

        // Write per-user Parquet sorted by user_id
        let mut sorted_indices: Vec<usize> = (0..n_users).collect();
        sorted_indices.sort_unstable_by_key(|&i| slate.user_ids[i]);
        let mut out_uid = Vec::with_capacity(n_users);
        let mut out_utier = Vec::with_capacity(n_users);
        let mut out_iud: Vec<Option<f64>> = Vec::with_capacity(n_users);
        let mut out_ild: Vec<f64> = Vec::with_capacity(n_users);
        for &u_idx in &sorted_indices {
            let uid = slate.user_ids[u_idx];
            out_uid.push(uid);
            out_utier.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            out_iud.push(iud_by_user_idx.get(&u_idx).copied());
            out_ild.push(all_ild[u_idx]);
        }

        let mut pq_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), &out_uid),
                Column::new("user_tier".into(), &out_utier),
                Column::new("interlist_diversity".into(), &out_iud),
                Column::new("intralist_diversity".into(), &out_ild),
            ],
        )?;
        assert_unique_i32_keys(&pq_df, "user_id", &format!("diversity_{}", tag))?;
        write_parquet_file(
            &mut pq_df,
            &parquet_dir.join(format!("diversity_metrics_k_{}_{}.parquet", k, tag)),
        )?;

        let mut metrics = BTreeMap::new();
        metrics.insert(
            format!("interlist_diversity_mean_k_{}_{}", k, tag),
            interlist_mean,
        );
        metrics.insert(
            format!("mean_jaccard_similarity_k_{}_{}", k, tag),
            mean_jaccard,
        );
        metrics.insert(
            format!("expected_random_jaccard_k_{}_{}", k, tag),
            expected_random_jaccard,
        );
        metrics.insert(
            format!("expected_random_iud_k_{}_{}", k, tag),
            expected_random_iud,
        );
        metrics.insert(
            format!("jaccard_multiplier_vs_random_k_{}_{}", k, tag),
            jaccard_multiplier,
        );
        metrics.insert(
            format!("intralist_diversity_mean_k_{}_{}", k, tag),
            intralist_mean,
        );
        metrics.insert(
            format!("ild_random_baseline_k_{}_{}", k, tag),
            ild_random_baseline,
        );
        metrics.insert(
            format!("ild_diversity_ratio_k_{}_{}", k, tag),
            ild_diversity_ratio,
        );

        // Per-user_tier IUD & ILD metrics (matching Python tier-stratified diversity)
        for t in 0..3 {
            let mut tier_hashed: Vec<(u64, i32, usize)> = (0..n_users)
                .filter(|&idx| user_tier_map.get(&slate.user_ids[idx]).copied() == Some(t as i32))
                .map(|idx| {
                    let uid = slate.user_ids[idx];
                    (knuth_hash_i32(uid), uid, idx)
                })
                .collect();
            tier_hashed.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let t_sample_n = tier_hashed.len().min(500);
            let t_slates: Vec<Vec<i32>> = tier_hashed[..t_sample_n]
                .iter()
                .map(|&(_, _, u_idx)| {
                    let mut s = slate.movie_ids[u_idx * k..(u_idx + 1) * k].to_vec();
                    s.sort_unstable();
                    s.dedup();
                    s
                })
                .collect();

            let (t_iud_mean, t_jacc_mean, t_jacc_mult) = if t_sample_n >= 2 && k > 0 {
                let t_iuds: Vec<f64> = (0..t_sample_n)
                    .into_par_iter()
                    .map(|i| {
                        let si = &t_slates[i];
                        let mut j_sum = 0.0_f64;
                        for j in 0..t_sample_n {
                            if i == j {
                                continue;
                            }
                            let sj = &t_slates[j];
                            let mut p = 0usize;
                            let mut q = 0usize;
                            let mut inter = 0usize;
                            while p < si.len() && q < sj.len() {
                                match si[p].cmp(&sj[q]) {
                                    Ordering::Equal => {
                                        inter += 1;
                                        p += 1;
                                        q += 1;
                                    }
                                    Ordering::Less => p += 1,
                                    Ordering::Greater => q += 1,
                                }
                            }
                            let union = si.len() + sj.len() - inter;
                            if union > 0 {
                                j_sum += (inter as f64) / (union as f64);
                            }
                        }
                        (1.0 - j_sum / ((t_sample_n - 1) as f64)).clamp(0.0, 1.0)
                    })
                    .collect();
                let m_iud = t_iuds.iter().sum::<f64>() / (t_iuds.len() as f64);
                let m_j = (1.0 - m_iud).clamp(0.0, 1.0);
                let mult = if expected_random_jaccard > 1e-9 {
                    m_j / expected_random_jaccard
                } else {
                    0.0
                };
                (m_iud, m_j, mult)
            } else {
                (0.0, 0.0, 0.0)
            };

            let t_ild_vals: Vec<f64> = tier_hashed.iter().map(|&(_, _, idx)| all_ild[idx]).collect();
            let t_ild_mean = mean_and_sample_std(&t_ild_vals).0;
            let t_ild_ratio = if ild_random_baseline > 1e-9 {
                t_ild_mean / ild_random_baseline
            } else {
                0.0
            };

            metrics.insert(
                format!("interlist_diversity_mean_k_{}_user_tier_{}_{}", k, t, tag),
                t_iud_mean,
            );
            metrics.insert(
                format!("mean_jaccard_similarity_k_{}_user_tier_{}_{}", k, t, tag),
                t_jacc_mean,
            );
            metrics.insert(
                format!(
                    "jaccard_multiplier_vs_random_k_{}_user_tier_{}_{}",
                    k, t, tag
                ),
                t_jacc_mult,
            );
            metrics.insert(
                format!("intralist_diversity_mean_k_{}_user_tier_{}_{}", k, t, tag),
                t_ild_mean,
            );
            metrics.insert(
                format!("ild_diversity_ratio_k_{}_user_tier_{}_{}", k, t, tag),
                t_ild_ratio,
            );
        }

        let mut conclusions = Vec::new();
        if jaccard_multiplier >= 15.0 {
            conclusions.push(format!(
                "[HIGH CATALOG HOMOGENIZATION] [{}]: Mean Jaccard overlap ({:.2}%) is {:.1}x random chance ({:.2}%). Slates are overly homogenized.",
                tag, mean_jaccard * 100.0, jaccard_multiplier, expected_random_jaccard * 100.0
            ));
        } else if jaccard_multiplier >= 4.0 {
            conclusions.push(format!(
                "[MODERATE PERSONALIZATION] [{}]: Mean Jaccard overlap ({:.2}%) is {:.1}x random chance ({:.2}%).",
                tag, mean_jaccard * 100.0, jaccard_multiplier, expected_random_jaccard * 100.0
            ));
        } else {
            conclusions.push(format!(
                "[HYPER-PERSONALIZED SLATES] [{}]: Mean Jaccard overlap ({:.2}%) aligns closely with random chance ({:.2}%, {:.1}x).",
                tag, mean_jaccard * 100.0, expected_random_jaccard * 100.0, jaccard_multiplier
            ));
        }

        if ild_diversity_ratio < 0.20 {
            conclusions.push(format!(
                "[EXTREME CLUSTERING] [{}]: Model ILD ({:.4}) retains only {:.1}% of random catalog diversity ({:.4}).",
                tag, intralist_mean, ild_diversity_ratio * 100.0, ild_random_baseline
            ));
        } else if ild_diversity_ratio < 0.50 {
            conclusions.push(format!(
                "[FOCUSED CANDIDATE POOL] [{}]: Model ILD ({:.4}) retains {:.1}% of random catalog diversity ({:.4}).",
                tag, intralist_mean, ild_diversity_ratio * 100.0, ild_random_baseline
            ));
        } else {
            conclusions.push(format!(
                "[BROAD CANDIDATE POOL] [{}]: Model ILD ({:.4}) retains {:.1}% of random catalog diversity ({:.4}).",
                tag, intralist_mean, ild_diversity_ratio * 100.0, ild_random_baseline
            ));
        }

        Ok(SuiteReport {
            metrics,
            automated_conclusions: conclusions,
        })
    }

    // =========================================================================
    // SLICE 3: HUBNESS, CONTEXTUAL HUBNESS, RANK AGREEMENT, STAGE-3 DIAGNOSTICS,
    //          COLD-START SIMULATIONS, HYPERSPHERE GEOMETRY, PURE-RUST UMAP/t-SNE,
    //          CROSS-METRIC ANALYSIS & MASTER ROLLUP
    // =========================================================================

    /// Population skewness (`bias=True` matching `scipy.stats.skew`).
    fn population_skewness(vals: &[f64]) -> f64 {
        let n = vals.len();
        if n < 3 {
            return 0.0;
        }
        let n_f = n as f64;
        let mean = vals.iter().sum::<f64>() / n_f;
        let mut m2 = 0.0_f64;
        let mut m3 = 0.0_f64;
        for &x in vals {
            let d = x - mean;
            let d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
        }
        m2 /= n_f;
        m3 /= n_f;
        if m2 <= 1e-18 {
            0.0
        } else {
            let s = m3 / m2.powf(1.5);
            if s.is_finite() { s } else { 0.0 }
        }
    }

    fn pearson_corr(xs: &[f64], ys: &[f64]) -> f64 {
        let n = xs.len().min(ys.len());
        if n < 2 {
            return 0.0;
        }
        let n_f = n as f64;
        let mx = xs[..n].iter().sum::<f64>() / n_f;
        let my = ys[..n].iter().sum::<f64>() / n_f;
        let mut num = 0.0_f64;
        let mut dx2 = 0.0_f64;
        let mut dy2 = 0.0_f64;
        for i in 0..n {
            let dx = xs[i] - mx;
            let dy = ys[i] - my;
            num += dx * dy;
            dx2 += dx * dx;
            dy2 += dy * dy;
        }
        let denom = (dx2 * dy2).sqrt();
        if denom <= 1e-18 {
            0.0
        } else {
            (num / denom).clamp(-1.0, 1.0)
        }
    }

    fn median_f64(vals: &[f64]) -> f64 {
        if vals.is_empty() {
            return 0.0;
        }
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let mid = s.len() / 2;
        if s.len() % 2 == 0 {
            0.5 * (s[mid - 1] + s[mid])
        } else {
            s[mid]
        }
    }

    fn percentile_f64(vals: &[f64], p: f64) -> f64 {
        if vals.is_empty() {
            return 0.0;
        }
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let idx = ((p.clamp(0.0, 1.0)) * ((s.len() - 1) as f64)).round() as usize;
        s[idx.min(s.len() - 1)]
    }

    /// Accumulates mean of unit-normalized vectors in `f64` (order-independent when sorted by entity ID).
    fn compute_unit_centroid_f64(
        ids: &[i32],
        embs: &[f32],
        dim: usize,
        normalize_result: bool,
    ) -> Vec<f64> {
        let mut centroid = vec![0.0_f64; dim];
        let n = ids.len();
        if n == 0 || dim == 0 {
            return centroid;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| ids[i]);

        let norm_embs = unit_normalize_catalog(embs, dim);
        for &idx in &order {
            let v = &norm_embs[idx * dim..(idx + 1) * dim];
            for d in 0..dim {
                centroid[d] += v[d] as f64;
            }
        }
        let inv_n = 1.0 / (n as f64);
        for c in &mut centroid {
            *c *= inv_n;
        }
        if normalize_result {
            let norm = centroid.iter().map(|&c| c * c).sum::<f64>().sqrt();
            if norm > 1e-12 {
                for c in &mut centroid {
                    *c /= norm;
                }
            }
        }
        centroid
    }

    // -------------------------------------------------------------------------
    // Suite 6a: Retrieval Hubness (f64 User Centroid + Item/User Hubness Parquets)
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn evaluate_retrieval_hubness(
        movie_tiers_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        user_ids_for_embs: &[i32],
        user_embeddings: &[f32],
        movie_catalog_embeddings: &[f32],
        embed_len: usize,
        min_movie_id: usize,
        slate: &SlateView<'_>,
        parquet_dir: &Path,
    ) -> Result<SuiteReport, Box<dyn Error>> {
        let k = slate.k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();
        assert_eq!(slate.movie_ids.len(), n_users * k);

        let movie_tier_map = collect_tier_map(movie_tiers_df, "movie_id", "movie_tier")?;
        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;

        let u_centroid = compute_unit_centroid_f64(user_ids_for_embs, user_embeddings, embed_len, true);
        let norm_catalog = unit_normalize_catalog(movie_catalog_embeddings, embed_len);
        let n_emb_movies = if embed_len > 0 {
            norm_catalog.len() / embed_len
        } else {
            0
        };
        let min_id_i32 = min_movie_id as i32;

        let mut item_nk: FxHashMap<i32, u64> =
            FxHashMap::with_capacity_and_hasher(movie_tier_map.len(), Default::default());
        for &mid in movie_tier_map.keys() {
            item_nk.insert(mid, 0);
        }
        for &mid in slate.movie_ids {
            *item_nk.entry(mid).or_insert(0) += 1;
        }

        let mut sorted_movie_ids: Vec<i32> = movie_tier_map.keys().copied().collect();
        sorted_movie_ids.sort_unstable();

        let mut item_sim_map: FxHashMap<i32, f64> =
            FxHashMap::with_capacity_and_hasher(sorted_movie_ids.len(), Default::default());
        let mut pq_m_ids = Vec::with_capacity(sorted_movie_ids.len());
        let mut pq_m_tiers = Vec::with_capacity(sorted_movie_ids.len());
        let mut pq_m_nk = Vec::with_capacity(sorted_movie_ids.len());
        let mut pq_m_sim = Vec::with_capacity(sorted_movie_ids.len());
        let mut nk_f64_vec = Vec::with_capacity(sorted_movie_ids.len());

        for &mid in &sorted_movie_ids {
            let sim = if mid >= min_id_i32 && embed_len > 0 {
                let idx = (mid - min_id_i32) as usize;
                if idx < n_emb_movies {
                    let v = &norm_catalog[idx * embed_len..(idx + 1) * embed_len];
                    let mut dot = 0.0_f64;
                    for d in 0..embed_len {
                        dot += (v[d] as f64) * u_centroid[d];
                    }
                    dot.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let nk = item_nk.get(&mid).copied().unwrap_or(0);
            item_sim_map.insert(mid, sim);
            pq_m_ids.push(mid);
            pq_m_tiers.push(movie_tier_map.get(&mid).copied().unwrap_or(-1));
            pq_m_nk.push(nk);
            pq_m_sim.push(sim);
            nk_f64_vec.push(nk as f64);
        }

        let mut item_df = DataFrame::new(
            pq_m_ids.len(),
            vec![
                Column::new("movie_id".into(), &pq_m_ids),
                Column::new("movie_tier".into(), &pq_m_tiers),
                Column::new("retrieval_count".into(), &pq_m_nk),
                Column::new("sim_to_user_centroid".into(), &pq_m_sim),
            ],
        )?;
        assert_unique_i32_keys(&item_df, "movie_id", &format!("hubness_item_{}", tag))?;
        write_parquet_file(
            &mut item_df,
            &parquet_dir.join(format!("hubness_item_stats_k_{}_{}.parquet", k, tag)),
        )?;

        // Per-user hub exposure stats
        let mut sorted_u_idx: Vec<usize> = (0..n_users).collect();
        sorted_u_idx.sort_unstable_by_key(|&i| slate.user_ids[i]);

        let mut pq_u_ids = Vec::with_capacity(n_users);
        let mut pq_u_tiers = Vec::with_capacity(n_users);
        let mut pq_u_nk = Vec::with_capacity(n_users);
        let mut pq_u_sim = Vec::with_capacity(n_users);

        for &u_idx in &sorted_u_idx {
            let uid = slate.user_ids[u_idx];
            let row = &slate.movie_ids[u_idx * k..(u_idx + 1) * k];
            let avg_nk = if k > 0 {
                row.iter()
                    .map(|m| item_nk.get(m).copied().unwrap_or(0) as f64)
                    .sum::<f64>()
                    / (k as f64)
            } else {
                0.0
            };
            let avg_sim = if k > 0 {
                row.iter()
                    .map(|m| item_sim_map.get(m).copied().unwrap_or(0.0))
                    .sum::<f64>()
                    / (k as f64)
            } else {
                0.0
            };
            pq_u_ids.push(uid);
            pq_u_tiers.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            pq_u_nk.push(avg_nk);
            pq_u_sim.push(avg_sim);
        }

        let mut user_df = DataFrame::new(
            pq_u_ids.len(),
            vec![
                Column::new("user_id".into(), &pq_u_ids),
                Column::new("user_tier".into(), &pq_u_tiers),
                Column::new("avg_slate_nk".into(), &pq_u_nk),
                Column::new("avg_slate_sim_to_centroid".into(), &pq_u_sim),
            ],
        )?;
        assert_unique_i32_keys(&user_df, "user_id", &format!("hubness_user_{}", tag))?;
        write_parquet_file(
            &mut user_df,
            &parquet_dir.join(format!("hubness_user_stats_k_{}_{}.parquet", k, tag)),
        )?;

        let skewness = population_skewness(&nk_f64_vec);
        let max_nk = pq_m_nk.iter().copied().max().unwrap_or(0) as f64;
        let centroid_corr = pearson_corr(&nk_f64_vec, &pq_m_sim);
        let mean_u_nk = mean_and_sample_std(&pq_u_nk).0;
        let mean_u_sim = mean_and_sample_std(&pq_u_sim).0;

        let mut metrics = BTreeMap::new();
        metrics.insert(format!("hubness_skewness_k_{}_{}", k, tag), skewness);
        metrics.insert(format!("hubness_max_nk_k_{}_{}", k, tag), max_nk);
        metrics.insert(
            format!("hubness_centroid_corr_k_{}_{}", k, tag),
            centroid_corr,
        );
        metrics.insert(format!("hub_exposure_mean_nk_k_{}_{}", k, tag), mean_u_nk);
        metrics.insert(
            format!("hub_exposure_mean_sim_k_{}_{}", k, tag),
            mean_u_sim,
        );
        for t in 0..3 {
            let t_nks: Vec<f64> = pq_u_tiers
                .iter()
                .zip(pq_u_nk.iter())
                .filter(|&(&tier, _)| tier == t as i32)
                .map(|(_, &v)| v)
                .collect();
            metrics.insert(
                format!("hub_exposure_mean_nk_k_{}_user_tier_{}_{}", k, t, tag),
                mean_and_sample_std(&t_nks).0,
            );
        }

        let mut conclusions = Vec::new();
        if skewness > 5.0 && centroid_corr > 0.50 {
            conclusions.push(format!(
                "UNIVERSAL ATTRACTOR HUBNESS ALERT [{}]: Skewness={:.2} (>5.0) with strong centroid correlation r={:.3} (>0.50); max N_k={:.0}.",
                tag, skewness, centroid_corr, max_nk
            ));
        } else if skewness > 5.0 {
            conclusions.push(format!(
                "HIGH RETRIEVAL HUBNESS WARNING [{}]: Skewness={:.2} (>5.0), centroid r={:.3}, max N_k={:.0}.",
                tag, skewness, centroid_corr, max_nk
            ));
        } else {
            conclusions.push(format!(
                "CONTROLLED RETRIEVAL HUBNESS [{}]: Skewness={:.2}, centroid r={:.3}, max N_k={:.0}.",
                tag, skewness, centroid_corr, max_nk
            ));
        }

        Ok(SuiteReport {
            metrics,
            automated_conclusions: conclusions,
        })
    }

    // -------------------------------------------------------------------------
    // Suite 6b: Stage-2 GATv2 Contextual Hubness & Anisotropy
    // -------------------------------------------------------------------------

    fn evaluate_contextual_hubness(
        movie_tiers_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        s2: &Stage2Output,
        parquet_dir: &Path,
        summary_dir: &Path,
    ) -> Result<SuiteReport, Box<dyn Error>> {
        let n_users = s2.user_ids.len();
        let k = s2.ranker_top_k;
        let dim = s2.out_features;
        let tag = format!("ranker_contextual_k_{}", k);

        let movie_tier_map = collect_tier_map(movie_tiers_df, "movie_id", "movie_tier")?;
        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;

        let norm_u = unit_normalize_catalog(&s2.user_reprs, dim);
        let norm_c = unit_normalize_catalog(&s2.cand_reprs, dim);
        let u_ctx_centroid = compute_unit_centroid_f64(&s2.user_ids, &norm_u, dim, true);

        // Per recsys-metrics-math.md:
        // - `avg_slate_anisotropy` / `ctx_exposure_mean_anisotropy`: mean per-user contextual cosine
        //   similarity between user's GATv2 vector u_hat and its top-K contextual candidates m_hat_{u,1..K}.
        // - `ctx_hubness_mean_sim` / `ctx_hubness_centroid_corr`: item-level contextual cosine similarity
        //   to the global GATv2 user centroid across unique recommended items.
        let per_user_ctx: Vec<(f64, Vec<(i32, f64, f64)>)> = (0..n_users)
            .into_par_iter()
            .map(|u| {
                let u_vec = &norm_u[u * dim..(u + 1) * dim];
                let c_base = u * k;
                let mut c_sims = Vec::with_capacity(k);
                let mut user_sim_sum = 0.0_f64;
                for j in 0..k {
                    let mid = s2.movie_ids[c_base + j];
                    let vj = &norm_c[(c_base + j) * dim..(c_base + j + 1) * dim];
                    let mut dot_user = 0.0_f64;
                    let mut dot_centroid = 0.0_f64;
                    for d in 0..dim {
                        let vd = vj[d] as f64;
                        dot_user += vd * (u_vec[d] as f64);
                        dot_centroid += vd * u_ctx_centroid[d];
                    }
                    let sim_u = dot_user.clamp(-1.0, 1.0);
                    let sim_c = dot_centroid.clamp(-1.0, 1.0);
                    user_sim_sum += sim_u;
                    c_sims.push((mid, sim_u, sim_c));
                }
                let anisotropy = if k > 0 {
                    user_sim_sum / (k as f64)
                } else {
                    0.0
                };
                (anisotropy, c_sims)
            })
            .collect();

        // Accumulate item contextual retrieval counts, sim_to_user, & sim_to_centroid in deterministic user_id order
        let mut sorted_u_idx: Vec<usize> = (0..n_users).collect();
        sorted_u_idx.sort_unstable_by_key(|&i| s2.user_ids[i]);

        let mut item_count: FxHashMap<i32, u64> = FxHashMap::default();
        let mut item_sim_user_sum: FxHashMap<i32, f64> = FxHashMap::default();
        let mut item_sim_cent_sum: FxHashMap<i32, f64> = FxHashMap::default();
        for &mid in movie_tier_map.keys() {
            item_count.insert(mid, 0);
            item_sim_user_sum.insert(mid, 0.0);
            item_sim_cent_sum.insert(mid, 0.0);
        }
        for &u in &sorted_u_idx {
            for &(mid, sim_u, sim_c) in &per_user_ctx[u].1 {
                *item_count.entry(mid).or_insert(0) += 1;
                *item_sim_user_sum.entry(mid).or_insert(0.0) += sim_u;
                *item_sim_cent_sum.entry(mid).or_insert(0.0) += sim_c;
            }
        }

        let mut sorted_m_ids: Vec<i32> = item_count.keys().copied().collect();
        sorted_m_ids.sort_unstable();

        let mut pq_m_ids = Vec::with_capacity(sorted_m_ids.len());
        let mut pq_m_tiers = Vec::with_capacity(sorted_m_ids.len());
        let mut pq_m_nk = Vec::with_capacity(sorted_m_ids.len());
        let mut pq_m_sim: Vec<Option<f64>> = Vec::with_capacity(sorted_m_ids.len());
        let mut nk_f64 = Vec::with_capacity(sorted_m_ids.len());
        let mut corr_nk = Vec::new();
        let mut corr_cent_sim = Vec::new();

        for &mid in &sorted_m_ids {
            let cnt = item_count[&mid];
            let avg_s_opt = if cnt > 0 {
                let s_user = item_sim_user_sum[&mid] / (cnt as f64);
                let s_cent = item_sim_cent_sum[&mid] / (cnt as f64);
                corr_nk.push(cnt as f64);
                corr_cent_sim.push(s_cent);
                Some(s_user)
            } else {
                None
            };
            pq_m_ids.push(mid);
            pq_m_tiers.push(movie_tier_map.get(&mid).copied().unwrap_or(-1));
            pq_m_nk.push(cnt);
            pq_m_sim.push(avg_s_opt);
            nk_f64.push(cnt as f64);
        }

        let mut item_df = DataFrame::new(
            pq_m_ids.len(),
            vec![
                Column::new("movie_id".into(), &pq_m_ids),
                Column::new("movie_tier".into(), &pq_m_tiers),
                Column::new("retrieval_count".into(), &pq_m_nk),
                Column::new("avg_sim_to_user".into(), &pq_m_sim),
            ],
        )?;
        assert_unique_i32_keys(&item_df, "movie_id", &tag)?;
        write_parquet_file(
            &mut item_df,
            &parquet_dir.join(format!("contextual_hubness_item_stats_k_{}_{}.parquet", k, tag)),
        )?;

        let mut pq_u_ids = Vec::with_capacity(n_users);
        let mut pq_u_tiers = Vec::with_capacity(n_users);
        let mut pq_u_nk = Vec::with_capacity(n_users);
        let mut pq_u_aniso = Vec::with_capacity(n_users);

        for &u in &sorted_u_idx {
            let uid = s2.user_ids[u];
            let (aniso, ref c_sims) = per_user_ctx[u];
            let avg_nk = if k > 0 {
                c_sims
                    .iter()
                    .map(|&(m, _, _)| item_count.get(&m).copied().unwrap_or(0) as f64)
                    .sum::<f64>()
                    / (k as f64)
            } else {
                0.0
            };
            pq_u_ids.push(uid);
            pq_u_tiers.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            pq_u_nk.push(avg_nk);
            pq_u_aniso.push(aniso);
        }

        let mut user_df = DataFrame::new(
            pq_u_ids.len(),
            vec![
                Column::new("user_id".into(), &pq_u_ids),
                Column::new("user_tier".into(), &pq_u_tiers),
                Column::new("avg_slate_nk".into(), &pq_u_nk),
                Column::new("avg_slate_anisotropy".into(), &pq_u_aniso),
            ],
        )?;
        assert_unique_i32_keys(&user_df, "user_id", &tag)?;
        write_parquet_file(
            &mut user_df,
            &parquet_dir.join(format!("contextual_hubness_user_stats_k_{}_{}.parquet", k, tag)),
        )?;

        let skewness = population_skewness(&nk_f64);
        let max_nk = pq_m_nk.iter().copied().max().unwrap_or(0) as f64;
        let mean_cent_sim = mean_and_sample_std(&corr_cent_sim).0;
        let corr = pearson_corr(&corr_nk, &corr_cent_sim);
        let mean_u_nk = mean_and_sample_std(&pq_u_nk).0;
        let mean_aniso = mean_and_sample_std(&pq_u_aniso).0;

        let mut metrics = BTreeMap::new();
        metrics.insert(format!("ctx_hubness_skewness_{}", tag), skewness);
        metrics.insert(format!("ctx_hubness_max_nk_{}", tag), max_nk);
        metrics.insert(format!("ctx_hubness_mean_sim_{}", tag), mean_cent_sim);
        metrics.insert(format!("ctx_hubness_centroid_corr_{}", tag), corr);
        metrics.insert(format!("ctx_exposure_mean_nk_{}", tag), mean_u_nk);
        metrics.insert(format!("ctx_exposure_mean_anisotropy_{}", tag), mean_aniso);
        for t in 0..3 {
            let mut t_nks = Vec::new();
            let mut t_anisos = Vec::new();
            for i in 0..pq_u_tiers.len() {
                if pq_u_tiers[i] == t as i32 {
                    t_nks.push(pq_u_nk[i]);
                    t_anisos.push(pq_u_aniso[i]);
                }
            }
            metrics.insert(
                format!("ctx_exposure_mean_nk_user_tier_{}_{}", t, tag),
                mean_and_sample_std(&t_nks).0,
            );
            metrics.insert(
                format!("ctx_exposure_mean_anisotropy_user_tier_{}_{}", t, tag),
                mean_and_sample_std(&t_anisos).0,
            );
        }

        let mut conclusions = Vec::new();
        if mean_aniso > 0.90 {
            conclusions.push(format!(
                "SEVERE GATv2 OVERSMOOTHING ALERT: Mean contextual slate anisotropy is {:.3} (>0.90). Candidate representations collapse onto a narrow cone.",
                mean_aniso
            ));
        } else if mean_aniso > 0.70 {
            conclusions.push(format!(
                "MODERATE GATv2 ANISOTROPY: Mean contextual slate anisotropy is {:.3} (0.70-0.90).",
                mean_aniso
            ));
        } else {
            conclusions.push(format!(
                "HEALTHY GATv2 EXPRESSIVITY: Mean contextual slate anisotropy is {:.3} (<=0.70), indicating distinct candidate representations.",
                mean_aniso
            ));
        }

        let report = SuiteReport {
            metrics,
            automated_conclusions: conclusions,
        };
        write_json_pretty(
            &summary_dir.join(format!("contextual_hubness_k_{}.json", k)),
            &report,
        )?;
        Ok(report)
    }

    // -------------------------------------------------------------------------
    // Suite 7a: Rank Agreement & Churn (Reusable for Stage 1->2 & Stage 2->3)
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn evaluate_rank_agreement(
        user_tiers_df: &LazyFrame,
        user_ids: &[i32],
        base_movie_ids: &[i32],
        next_movie_ids: &[i32],
        k: usize,
        parquet_path: &Path,
        json_path: &Path,
        stage_pair_label: &str,
    ) -> Result<SuiteReport, Box<dyn Error>> {
        let n_users = user_ids.len();
        assert_eq!(base_movie_ids.len(), n_users * k);
        assert_eq!(next_movie_ids.len(), n_users * k);

        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;
        let mut sorted_idx: Vec<usize> = (0..n_users).collect();
        sorted_idx.sort_unstable_by_key(|&i| user_ids[i]);

        let mut out_uid = Vec::with_capacity(n_users);
        let mut out_utier = Vec::with_capacity(n_users);
        let mut out_overlap = Vec::with_capacity(n_users);
        let mut out_rho: Vec<Option<f64>> = Vec::with_capacity(n_users);

        for &u in &sorted_idx {
            let uid = user_ids[u];
            let base_row = &base_movie_ids[u * k..(u + 1) * k];
            let next_row = &next_movie_ids[u * k..(u + 1) * k];

            let mut base_pos: FxHashMap<i32, usize> = FxHashMap::default();
            for (r, &m) in base_row.iter().enumerate() {
                base_pos.entry(m).or_insert(r);
            }
            let mut next_pos: FxHashMap<i32, usize> = FxHashMap::default();
            for (r, &m) in next_row.iter().enumerate() {
                next_pos.entry(m).or_insert(r);
            }

            let mut shared: Vec<(i32, usize, usize)> = Vec::new();
            for (&m, &rb) in &base_pos {
                if let Some(&rn) = next_pos.get(&m) {
                    shared.push((m, rb, rn));
                }
            }
            let overlap = if k > 0 {
                ((shared.len() as f64) / (k as f64)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            assert_finite_in_range("overlap_at_k", overlap, 0.0, 1.0);

            let rho = if shared.len() >= 2 {
                // Convert to dense relative ranks (0..m) among shared items
                let m = shared.len();
                let mut by_base: Vec<usize> = (0..m).collect();
                by_base.sort_unstable_by_key(|&i| shared[i].1);
                let mut rank_b = vec![0.0_f64; m];
                for (r, &idx) in by_base.iter().enumerate() {
                    rank_b[idx] = (r + 1) as f64;
                }

                let mut by_next: Vec<usize> = (0..m).collect();
                by_next.sort_unstable_by_key(|&i| shared[i].2);
                let mut rank_n = vec![0.0_f64; m];
                for (r, &idx) in by_next.iter().enumerate() {
                    rank_n[idx] = (r + 1) as f64;
                }

                let d2_sum: f64 = (0..m)
                    .map(|i| {
                        let d = rank_b[i] - rank_n[i];
                        d * d
                    })
                    .sum();
                let mf = m as f64;
                let r_val = (1.0 - (6.0 * d2_sum) / (mf * (mf * mf - 1.0))).clamp(-1.0, 1.0);
                assert_finite_in_range("spearman_rho", r_val, -1.0, 1.0);
                Some(r_val)
            } else {
                None
            };

            out_uid.push(uid);
            out_utier.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            out_overlap.push(overlap);
            out_rho.push(rho);
        }

        let mut pq_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), &out_uid),
                Column::new("user_tier".into(), &out_utier),
                Column::new("overlap_at_k".into(), &out_overlap),
                Column::new("spearman_rho".into(), &out_rho),
            ],
        )?;
        assert_unique_i32_keys(&pq_df, "user_id", stage_pair_label)?;
        write_parquet_file(&mut pq_df, parquet_path)?;

        let mean_overlap = mean_and_sample_std(&out_overlap).0;
        let valid_rhos: Vec<f64> = out_rho.iter().flatten().copied().collect();
        let mean_rho = mean_and_sample_std(&valid_rhos).0;

        let mut metrics = BTreeMap::new();
        metrics.insert(format!("mean_overlap_at_{}", k), mean_overlap);
        metrics.insert(format!("mean_spearman_rho_at_{}", k), mean_rho);

        let mut conclusions = Vec::new();
        if mean_overlap > 0.85 && mean_rho > 0.85 {
            conclusions.push(format!(
                "LOW CHURN / HIGH AGREEMENT ({} @{}): Overlap={:.1}%, Spearman rho={:.3}. Downstream stage closely echoes upstream ordering.",
                stage_pair_label, k, mean_overlap * 100.0, mean_rho
            ));
        } else if mean_overlap < 0.30 {
            conclusions.push(format!(
                "HIGH CHURN / SUBSTANTIAL RE-ORDERING ({} @{}): Overlap={:.1}%, Spearman rho={:.3}. Downstream stage aggressively reshuffles slates.",
                stage_pair_label, k, mean_overlap * 100.0, mean_rho
            ));
        } else {
            conclusions.push(format!(
                "HEALTHY REFINEMENT CHURN ({} @{}): Overlap={:.1}%, Spearman rho={:.3}. Downstream stage selectively promotes candidates.",
                stage_pair_label, k, mean_overlap * 100.0, mean_rho
            ));
        }

        let report = SuiteReport {
            metrics,
            automated_conclusions: conclusions,
        };
        write_json_pretty(json_path, &report)?;
        Ok(report)
    }

    // -------------------------------------------------------------------------
    // Suite 7b: Stage-3 Reranker Diagnostics & Lift vs Stage 2
    // -------------------------------------------------------------------------

    fn compute_user_ndcg_mrr(
        slate_slice: &[i32],
        gt_set: &FxHashSet<i32>,
        idcg_table: &[f64],
        inv_log2_ranks: &[f64],
    ) -> (f64, f64) {
        let k = slate_slice.len();
        if k == 0 || gt_set.is_empty() {
            return (0.0, 0.0);
        }
        let mut seen = FxHashSet::default();
        let mut dcg = 0.0_f64;
        let mut best_rr = 0.0_f64;
        for (pos0, &mid) in slate_slice.iter().enumerate() {
            if !seen.insert(mid) {
                continue;
            }
            if gt_set.contains(&mid) {
                dcg += inv_log2_ranks[pos0];
                let rr = 1.0 / ((pos0 + 1) as f64);
                if rr > best_rr {
                    best_rr = rr;
                }
            }
        }
        let idcg = idcg_table[gt_set.len().min(k)];
        let ndcg = if idcg > 0.0 {
            (dcg / idcg).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (ndcg, best_rr)
    }

    fn evaluate_reranker_diagnostics(
        pos_test_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        s2: &Stage2Output,
        s3: &Stage3Output,
        parquet_dir: &Path,
        summary_dir: &Path,
    ) -> Result<SuiteReport, Box<dyn Error>> {
        let rr_k = s3.reranker_top_k;
        let s2_k = s2.ranker_top_k;
        let n_eval = s3.eval_user_ids.len();
        assert_eq!(s3.movie_ids.len(), n_eval * rr_k);
        assert_eq!(s3.reranked_indicators.len(), n_eval);
        assert!(rr_k <= s2_k);

        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;
        let gt_df = pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;
        let mut user_gt: FxHashMap<i32, FxHashSet<i32>> = FxHashMap::default();
        for (u_opt, m_opt) in gt_df
            .column("user_id")?
            .i32()?
            .iter()
            .zip(gt_df.column("movie_id")?.i32()?.iter())
        {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                user_gt.entry(u).or_default().insert(m);
            }
        }

        let idcg_table = precompute_idcg_table(rr_k);
        let inv_log2_ranks: Vec<f64> = (1..=rr_k).map(|r| 1.0 / ((r as f64) + 1.0).log2()).collect();

        let mut order: Vec<usize> = (0..n_eval).collect();
        order.sort_unstable_by_key(|&i| s3.eval_user_ids[i]);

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

        let mut rr_only_s2_ndcg = Vec::new();
        let mut rr_only_rr_ndcg = Vec::new();
        let mut rr_only_s2_mrr = Vec::new();
        let mut rr_only_rr_mrr = Vec::new();
        let mut rr_only_wins = 0usize;
        let mut rr_only_losses = 0usize;
        let mut rr_only_ties = 0usize;

        for &i in &order {
            let uid = s3.eval_user_ids[i];
            let s2_u_idx = s3.eval_user_indices[i];
            let ind = s3.reranked_indicators[i];
            let Some(gt_set) = user_gt.get(&uid) else {
                continue;
            };
            if gt_set.is_empty() {
                continue;
            }
            let s2_slice = &s2.movie_ids[s2_u_idx * s2_k..s2_u_idx * s2_k + rr_k];
            let rr_slice = &s3.movie_ids[i * rr_k..(i + 1) * rr_k];

            let (s2_n, s2_m) = compute_user_ndcg_mrr(s2_slice, gt_set, &idcg_table, &inv_log2_ranks);
            let (rr_n, rr_m) = compute_user_ndcg_mrr(rr_slice, gt_set, &idcg_table, &inv_log2_ranks);
            let dn = rr_n - s2_n;
            let dm = rr_m - s2_m;
            let (win, loss) = if dn > 1e-9 || (dn.abs() <= 1e-9 && dm > 1e-9) {
                (1.0_f64, 0.0_f64)
            } else if dn < -1e-9 || (dn.abs() <= 1e-9 && dm < -1e-9) {
                (0.0_f64, 1.0_f64)
            } else {
                (0.0_f64, 0.0_f64)
            };

            out_uid.push(uid);
            out_utier.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            out_s2_ndcg.push(s2_n);
            out_rr_ndcg.push(rr_n);
            out_ndcg_delta.push(dn);
            out_s2_mrr.push(s2_m);
            out_rr_mrr.push(rr_m);
            out_mrr_delta.push(dm);
            out_win.push(win);
            out_loss.push(loss);
            out_ind.push(ind);

            if ind == 1 {
                rr_only_s2_ndcg.push(s2_n);
                rr_only_rr_ndcg.push(rr_n);
                rr_only_s2_mrr.push(s2_m);
                rr_only_rr_mrr.push(rr_m);
                if win > 0.5 {
                    rr_only_wins += 1;
                } else if loss > 0.5 {
                    rr_only_losses += 1;
                } else {
                    rr_only_ties += 1;
                }
            }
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
        assert_unique_i32_keys(&pq_df, "user_id", "reranker_lift")?;
        write_parquet_file(
            &mut pq_df,
            &parquet_dir.join(format!("reranker_lift_k_{}.parquet", rr_k)),
        )?;

        let n_reranked = rr_only_s2_ndcg.len();
        let n_scored = out_uid.len();
        let n_fallback = n_scored.saturating_sub(n_reranked);
        let active_rate = if n_scored > 0 {
            (n_reranked as f64) / (n_scored as f64)
        } else {
            0.0
        };
        let fallback_rate = if n_scored > 0 {
            (n_fallback as f64) / (n_scored as f64)
        } else {
            0.0
        };
        let ms_per_query = if n_eval > 0 {
            s3.total_inference_ms / (n_eval as f64)
        } else {
            0.0
        };

        let all_s2_n = mean_and_sample_std(&out_s2_ndcg).0;
        let all_rr_n = mean_and_sample_std(&out_rr_ndcg).0;
        let all_s2_m = mean_and_sample_std(&out_s2_mrr).0;
        let all_rr_m = mean_and_sample_std(&out_rr_mrr).0;
        let all_denom = n_scored.max(1) as f64;
        let all_win_rate = out_win.iter().filter(|&&w| w > 0.5).count() as f64 / all_denom;
        let all_loss_rate = out_loss.iter().filter(|&&l| l > 0.5).count() as f64 / all_denom;
        let all_net_win_rate = all_win_rate - all_loss_rate;

        let ro_s2_n = mean_and_sample_std(&rr_only_s2_ndcg).0;
        let ro_rr_n = mean_and_sample_std(&rr_only_rr_ndcg).0;
        let ro_dn = ro_rr_n - ro_s2_n;
        let ro_s2_m = mean_and_sample_std(&rr_only_s2_mrr).0;
        let ro_rr_m = mean_and_sample_std(&rr_only_rr_mrr).0;
        let ro_dm = ro_rr_m - ro_s2_m;

        let ro_denom = n_reranked.max(1) as f64;
        let win_rate = (rr_only_wins as f64) / ro_denom;
        let loss_rate = (rr_only_losses as f64) / ro_denom;
        let tie_rate = (rr_only_ties as f64) / ro_denom;
        let net_win_rate = win_rate - loss_rate;

        let mut metrics = BTreeMap::new();
        metrics.insert("n_users_evaluated".to_string(), n_scored as f64);
        metrics.insert("n_users_reranked".to_string(), n_reranked as f64);
        metrics.insert("n_users_cold_start_fallback".to_string(), n_fallback as f64);
        metrics.insert("reranker_active_rate".to_string(), active_rate);
        metrics.insert("cold_start_fallback_rate".to_string(), fallback_rate);
        metrics.insert("total_inference_ms".to_string(), s3.total_inference_ms);
        metrics.insert("ms_per_query".to_string(), ms_per_query);
        metrics.insert("reranker_batch_size".to_string(), s3.batch_size as f64);
        metrics.insert(format!("all_s2_ndcg_at_{}", rr_k), all_s2_n);
        metrics.insert(format!("all_rr_ndcg_at_{}", rr_k), all_rr_n);
        metrics.insert(format!("all_ndcg_delta_at_{}", rr_k), all_rr_n - all_s2_n);
        metrics.insert(format!("all_s2_mrr_at_{}", rr_k), all_s2_m);
        metrics.insert(format!("all_rr_mrr_at_{}", rr_k), all_rr_m);
        metrics.insert(format!("all_mrr_delta_at_{}", rr_k), all_rr_m - all_s2_m);
        metrics.insert("all_win_rate_vs_s2".to_string(), all_win_rate);
        metrics.insert("all_loss_rate_vs_s2".to_string(), all_loss_rate);
        metrics.insert("all_net_win_rate_vs_s2".to_string(), all_net_win_rate);
        metrics.insert(format!("reranked_only_s2_ndcg_at_{}", rr_k), ro_s2_n);
        metrics.insert(format!("reranked_only_rr_ndcg_at_{}", rr_k), ro_rr_n);
        metrics.insert(format!("reranked_only_ndcg_delta_at_{}", rr_k), ro_dn);
        metrics.insert(format!("reranked_only_s2_mrr_at_{}", rr_k), ro_s2_m);
        metrics.insert(format!("reranked_only_rr_mrr_at_{}", rr_k), ro_rr_m);
        metrics.insert(format!("reranked_only_mrr_delta_at_{}", rr_k), ro_dm);
        metrics.insert("reranked_only_win_rate_vs_s2".to_string(), win_rate);
        metrics.insert("reranked_only_loss_rate_vs_s2".to_string(), loss_rate);
        metrics.insert("reranked_only_tie_rate_vs_s2".to_string(), tie_rate);
        metrics.insert("reranked_only_net_win_rate_vs_s2".to_string(), net_win_rate);

        let mut conclusions = Vec::new();
        if ro_dn > 0.005 {
            conclusions.push(format!(
                "POSITIVE STAGE-3 LIFT: Reranker ({}) improves Reranked-Only NDCG@{} by {:+.4} ({:.4} -> {:.4}), MRR@{} by {:+.4}, Net Win Rate {:+.1}% ({:.2} ms/query).",
                s3.quantize_mode, rr_k, ro_dn, ro_s2_n, ro_rr_n, rr_k, ro_dm, net_win_rate * 100.0, ms_per_query
            ));
        } else if ro_dn < -0.005 {
            conclusions.push(format!(
                "NEGATIVE STAGE-3 LIFT WARNING: Reranker ({}) degrades Reranked-Only NDCG@{} by {:+.4} ({:.4} -> {:.4}), Net Win Rate {:+.1}%.",
                s3.quantize_mode, rr_k, ro_dn, ro_s2_n, ro_rr_n, net_win_rate * 100.0
            ));
        } else {
            conclusions.push(format!(
                "NEUTRAL STAGE-3 LIFT: Reranker ({}) yields near-neutral NDCG@{} delta ({:+.4}), Net Win Rate {:+.1}% ({:.2} ms/query).",
                s3.quantize_mode, rr_k, ro_dn, net_win_rate * 100.0, ms_per_query
            ));
        }

        let report = SuiteReport {
            metrics,
            automated_conclusions: conclusions,
        };
        let persisted = json!({
            "quantize_mode": s3.quantize_mode,
            "metrics": report.metrics,
            "automated_conclusions": report.automated_conclusions,
        });
        write_json_pretty(&summary_dir.join("reranker_diagnostics.json"), &persisted)?;
        Ok(report)
    }

    // -------------------------------------------------------------------------
    // Suite 8: Cold-Start Movies & Cold-Start Users Simulations
    // -------------------------------------------------------------------------

    /// Deterministically samples up to `num_per_tier` unique movies per tier with >= `min_pos` test positives.
    fn sample_cold_start_movies_deterministic(
        pos_test_df: &LazyFrame,
        movie_tiers_df: &LazyFrame,
        num_per_tier: usize,
        min_pos: usize,
    ) -> Result<Vec<(i32, i32)>, Box<dyn Error>> {
        let movie_tier_map = collect_tier_map(movie_tiers_df, "movie_id", "movie_tier")?;
        let df = pos_test_df
            .clone()
            .select([col("movie_id").cast(DataType::Int32)])
            .collect()?;
        let mut counts: FxHashMap<i32, usize> = FxHashMap::default();
        for m in df.column("movie_id")?.i32()?.iter().flatten() {
            *counts.entry(m).or_insert(0) += 1;
        }
        let mut buckets: [Vec<(u64, i32)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (&mid, &cnt) in &counts {
            if cnt >= min_pos {
                if let Some(&t) = movie_tier_map.get(&mid) {
                    if (0..=2).contains(&t) {
                        buckets[t as usize].push((knuth_hash_i32(mid), mid));
                    }
                }
            }
        }
        let mut out = Vec::new();
        for (tier, bucket) in buckets.iter_mut().enumerate() {
            bucket.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, mid) in bucket.iter().take(num_per_tier) {
                out.push((mid, tier as i32));
            }
        }
        Ok(out)
    }

    /// Deterministically samples up to `num_per_tier` unique users per tier with >= `min_pos` test positives.
    fn sample_cold_start_users_deterministic(
        pos_test_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        num_per_tier: usize,
        min_pos: usize,
    ) -> Result<Vec<(i32, i64, i32)>, Box<dyn Error>> {
        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;
        let df = pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("timestamp").cast(DataType::Int64),
            ])
            .collect()?;
        let mut stats: FxHashMap<i32, (usize, i64)> = FxHashMap::default();
        for (u_opt, ts_opt) in df
            .column("user_id")?
            .i32()?
            .iter()
            .zip(df.column("timestamp")?.i64()?.iter())
        {
            if let (Some(u), Some(ts)) = (u_opt, ts_opt) {
                let e = stats.entry(u).or_insert((0, i64::MAX));
                e.0 += 1;
                if ts < e.1 {
                    e.1 = ts;
                }
            }
        }
        let mut buckets: [Vec<(u64, i32, i64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (&uid, &(cnt, first_ts)) in &stats {
            if cnt >= min_pos {
                if let Some(&t) = user_tier_map.get(&uid) {
                    if (0..=2).contains(&t) {
                        buckets[t as usize].push((knuth_hash_i32(uid), uid, first_ts));
                    }
                }
            }
        }
        let mut out = Vec::new();
        for (tier, bucket) in buckets.iter_mut().enumerate() {
            bucket.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, uid, ts) in bucket.iter().take(num_per_tier) {
                out.push((uid, ts, tier as i32));
            }
        }
        Ok(out)
    }

    /// Substitutes `phantom_id -> original_movie_id` inside each user's Stage-2 slate ONLY when
    /// `original_movie_id` is NOT already present in that user's slate (avoiding duplicates),
    /// returning the substituted slate and per-user reverse maps `original_movie_id -> phantom_id`.
    fn substitute_phantom_ids_for_reranker(
        slate_ids: &[i32],
        n_users: usize,
        k: usize,
        phantom_to_orig: &FxHashMap<i32, i32>,
    ) -> (Vec<i32>, Vec<FxHashMap<i32, i32>>) {
        assert_eq!(slate_ids.len(), n_users * k);
        let mut out = slate_ids.to_vec();
        let mut reverse_maps = Vec::with_capacity(n_users);
        for u in 0..n_users {
            let row = &mut out[u * k..(u + 1) * k];
            let present: FxHashSet<i32> = row.iter().copied().collect();
            let mut rev: FxHashMap<i32, i32> = FxHashMap::default();
            for slot in row.iter_mut() {
                if let Some(&orig_id) = phantom_to_orig.get(slot) {
                    if !present.contains(&orig_id) && !rev.contains_key(&orig_id) {
                        let phantom_id = *slot;
                        *slot = orig_id;
                        rev.insert(orig_id, phantom_id);
                    }
                }
            }
            reverse_maps.push(rev);
        }
        (out, reverse_maps)
    }

    fn restore_phantom_ids_after_reranker(
        reranked_ids: &mut [i32],
        n_users: usize,
        rr_k: usize,
        reverse_maps: &[FxHashMap<i32, i32>],
    ) {
        assert_eq!(reranked_ids.len(), n_users * rr_k);
        assert_eq!(reverse_maps.len(), n_users);
        for u in 0..n_users {
            let rev = &reverse_maps[u];
            if rev.is_empty() {
                continue;
            }
            let row = &mut reranked_ids[u * rr_k..(u + 1) * rr_k];
            for slot in row.iter_mut() {
                if let Some(&phantom_id) = rev.get(slot) {
                    *slot = phantom_id;
                }
            }
        }
    }

    fn remap_cold_start_movie_gt_and_tiers(
        pos_test_df: &LazyFrame,
        movie_tiers_df: &LazyFrame,
        orig_new_tier: &[(i32, i32, i32)],
    ) -> Result<(LazyFrame, LazyFrame), Box<dyn Error>> {
        let orig_ids: Vec<i32> = orig_new_tier.iter().map(|t| t.0).collect();
        let new_ids: Vec<i32> = orig_new_tier.iter().map(|t| t.1).collect();
        let new_tiers: Vec<i32> = orig_new_tier.iter().map(|t| t.2).collect();

        let map_df = DataFrame::new(
            orig_ids.len(),
            vec![
                Column::new("movie_id".into(), &orig_ids),
                Column::new("new_movie_id".into(), &new_ids),
            ],
        )?;
        let before_gt = pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;
        let n_before = before_gt.height();
        let remapped_gt = before_gt
            .lazy()
            .left_join(map_df.lazy(), col("movie_id"), col("movie_id"))
            .with_columns([coalesce(&[col("new_movie_id"), col("movie_id")]).alias("movie_id")])
            .select([col("user_id"), col("movie_id")])
            .collect()?;
        assert_left_join_cardinality(n_before, remapped_gt.height(), "cold_start_movies_gt");

        let base_tiers = movie_tiers_df
            .clone()
            .select([
                col("movie_id").cast(DataType::Int32),
                col("movie_tier").cast(DataType::Int32),
            ])
            .collect()?;
        let append_tiers = DataFrame::new(
            new_ids.len(),
            vec![
                Column::new("movie_id".into(), &new_ids),
                Column::new("movie_tier".into(), &new_tiers),
            ],
        )?;
        let combined_tiers = concat([base_tiers.lazy(), append_tiers.lazy()], UnionArgs::default())?
            .collect()?;
        assert_unique_i32_keys(&combined_tiers, "movie_id", "cold_start_movie_tiers")?;

        Ok((remapped_gt.lazy(), combined_tiers.lazy()))
    }

    fn remap_cold_start_user_gt_and_tiers(
        pos_test_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        orig_new_tier: &[(i32, i32, i32)],
    ) -> Result<(LazyFrame, LazyFrame), Box<dyn Error>> {
        let orig_ids: Vec<i32> = orig_new_tier.iter().map(|t| t.0).collect();
        let new_ids: Vec<i32> = orig_new_tier.iter().map(|t| t.1).collect();
        let new_tiers: Vec<i32> = orig_new_tier.iter().map(|t| t.2).collect();

        let map_df = DataFrame::new(
            orig_ids.len(),
            vec![
                Column::new("user_id".into(), &orig_ids),
                Column::new("new_user_id".into(), &new_ids),
            ],
        )?;
        let before_gt = pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;
        let n_before = before_gt.height();
        let remapped_gt = before_gt
            .lazy()
            .left_join(map_df.lazy(), col("user_id"), col("user_id"))
            .with_columns([coalesce(&[col("new_user_id"), col("user_id")]).alias("user_id")])
            .select([col("user_id"), col("movie_id")])
            .collect()?;
        assert_left_join_cardinality(n_before, remapped_gt.height(), "cold_start_users_gt");

        let base_tiers = user_tiers_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("user_tier").cast(DataType::Int32),
            ])
            .collect()?;
        let append_tiers = DataFrame::new(
            new_ids.len(),
            vec![
                Column::new("user_id".into(), &new_ids),
                Column::new("user_tier".into(), &new_tiers),
            ],
        )?;
        let combined_tiers = concat([base_tiers.lazy(), append_tiers.lazy()], UnionArgs::default())?
            .collect()?;
        assert_unique_i32_keys(&combined_tiers, "user_id", "cold_start_user_tiers")?;

        Ok((remapped_gt.lazy(), combined_tiers.lazy()))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_cold_start_movies_simulation(
        harness: &TestHarness,
        ctx: &OfflineEvalContext,
        warm_s1: &Stage1Output,
        ranker_metadata: &RankerModelMetadata,
        reranker_metadata: Option<&RerankerModelMetadata>,
        user_tier_map: &FxHashMap<i32, i32>,
        parquet_dir: &Path,
        summary_dir: &Path,
    ) -> Result<BTreeMap<String, SuiteReport>, Box<dyn Error>> {
        let num_per_tier = 167usize;
        let embed_len = ctx.tower_embed_len;
        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;

        let sampled = sample_cold_start_movies_deterministic(
            &ctx.pos_test_df,
            &ctx.movie_tiers_df,
            num_per_tier,
            5,
        )?;
        let original_movie_ids: Vec<i32> = sampled.iter().map(|&(m, _)| m).collect();
        let sampled_tiers: Vec<i32> = sampled.iter().map(|&(_, t)| t).collect();

        let original_movie_catalog = ctx.movie_catalog_embeddings.as_slice();
        let min_movie_id = ctx.min_movie_id;
        let n_cat_movies = original_movie_catalog.len() / embed_len;
        let next_movie_id: i32 = (min_movie_id + n_cat_movies) as i32;
        let movie_oov_id: i32 = (min_movie_id.saturating_sub(1)) as i32;

        let new_movie_ids: Vec<i32> =
            (next_movie_id..next_movie_id + (original_movie_ids.len() as i32)).collect();

        let candidate_model_version = Some(VersionChoice::Version(harness.query_version_num));
        let movie_db = MovieDb::new(harness.movies_path.clone())?;
        let request = movie_db
            .get_request(&original_movie_ids, candidate_model_version.clone())
            .ok_or_else(|| Status::invalid_argument("Error trying to form MoviesRequest"))?;
        let mut movies_request: MoviesRequest = request.into_inner();
        assert_eq!(
            movies_request.genres.len(),
            new_movie_ids.len(),
            "DbC violation: MoviesRequest genres len ({}) != cold-start movie count ({})",
            movies_request.genres.len(),
            new_movie_ids.len()
        );
        movies_request.movie_ids = vec![movie_oov_id; new_movie_ids.len()];

        let query_model_path = harness.orchestrator.get_query_models_path();
        let client = CandidateModelClient::new(
            harness.candidate_uri.clone(),
            query_model_path.to_string(),
        )
        .await;
        let new_movie_embeddings: Vec<f32> = client
            .get_movies_embeddings(movies_request, candidate_model_version)
            .await
            .map_err(|e| format!("CandidateModelClient::get_movies_embeddings failed: {}", e))?;
        assert_eq!(
            new_movie_embeddings.len(),
            new_movie_ids.len() * embed_len,
            "DbC violation: cold-start movie embeddings len ({}) != n_new_movies ({}) * embed_len ({})",
            new_movie_embeddings.len(),
            new_movie_ids.len(),
            embed_len
        );

        let mut new_movies_catalog =
            Vec::with_capacity(original_movie_catalog.len() + new_movie_embeddings.len());
        new_movies_catalog.extend_from_slice(original_movie_catalog);
        new_movies_catalog.extend_from_slice(&new_movie_embeddings);
        let new_catalog_size = new_movies_catalog.len() / embed_len;

        let new_searcher = Searcher::new_detached(
            &new_movies_catalog,
            embed_len,
            num_candidates,
            min_movie_id,
        )
        .map_err(|e| format!("Searcher::new_detached failed: {}", e))?;

        let user_history = harness.orchestrator._get_user_history();
        let cs_candidate_ids = harness
            .orchestrator
            ._get_approx_nearest_neighbors(
                &warm_s1.user_ids,
                &warm_s1.timestamps,
                &warm_s1.user_embeddings,
                &user_history,
                &new_searcher,
                num_candidates,
            )
            .await?
            .into_inner();

        let cs_s1 = Stage1Output {
            user_ids: warm_s1.user_ids.clone(),
            timestamps: warm_s1.timestamps.clone(),
            user_embeddings: warm_s1.user_embeddings.clone(),
            candidate_ids: cs_candidate_ids,
            num_candidates,
            embed_len,
        };

        let cs_s2 = if harness.analysis_type.includes_stage2() {
            Some(
                run_stage2_from_stage1(
                    harness,
                    &cs_s1,
                    ranker_metadata,
                    &new_searcher,
                    &user_history,
                    false,
                )
                .await?,
            )
        } else {
            None
        };

        let mut phantom_to_orig: FxHashMap<i32, i32> = FxHashMap::default();
        let mut orig_new_tier = Vec::with_capacity(original_movie_ids.len());
        for i in 0..original_movie_ids.len() {
            phantom_to_orig.insert(new_movie_ids[i], original_movie_ids[i]);
            orig_new_tier.push((original_movie_ids[i], new_movie_ids[i], sampled_tiers[i]));
        }

        let cs_s3 = if let (Some(s2_out), Some(rr_meta)) = (cs_s2.as_ref(), reranker_metadata) {
            assert_stage3_cutoff_compatible(ranker_metadata.top_k, rr_meta.num_candidates);
            let cap = harness
                .reranker_cold_start_max_users_override
                .resolve(&rr_meta.quantize_mode, true);
            let eval_indices =
                select_tier_stratified_prefix_indices(&s2_out.user_ids, user_tier_map, cap);
            let n_eval = eval_indices.len();
            let eval_s2_ids = gather_user_subset_flat(&s2_out.movie_ids, &eval_indices, ranker_top_k);
            let (sub_ids, rev_maps) = substitute_phantom_ids_for_reranker(
                &eval_s2_ids,
                n_eval,
                ranker_top_k,
                &phantom_to_orig,
            );
            let eval_user_ids = gather_user_subset_flat(&s2_out.user_ids, &eval_indices, 1);
            let eval_timestamps = gather_user_subset_flat(&cs_s1.timestamps, &eval_indices, 1);
            let eval_scores = gather_user_subset_flat(&s2_out.scores, &eval_indices, ranker_top_k);
            let eval_u_reprs =
                gather_user_subset_flat(&s2_out.user_reprs, &eval_indices, s2_out.out_features);
            let eval_c_reprs = gather_user_subset_flat(
                &s2_out.cand_reprs,
                &eval_indices,
                ranker_top_k * s2_out.out_features,
            );

            let rr_k = rr_meta.eval_top_k;
            let batch_size = resolve_reranker_batch_size(
                harness.reranker_batch_size_override,
                rr_meta.per_device_eval_batch_size,
            );
            let mut out_ids = Vec::with_capacity(n_eval * rr_k);
            let mut out_scores = Vec::with_capacity(n_eval * rr_k);
            let mut out_inds = Vec::with_capacity(n_eval);
            let t0 = Instant::now();
            for start in (0..n_eval).step_by(batch_size) {
                let end = (start + batch_size).min(n_eval);
                let resp = harness
                    .orchestrator
                    ._make_reranker_request_single_batch(
                        &eval_user_ids[start..end],
                        &eval_timestamps[start..end],
                        &sub_ids[start * ranker_top_k..end * ranker_top_k],
                        &eval_scores[start * ranker_top_k..end * ranker_top_k],
                        &eval_u_reprs[start * s2_out.out_features..end * s2_out.out_features],
                        &eval_c_reprs[start * ranker_top_k * s2_out.out_features
                            ..end * ranker_top_k * s2_out.out_features],
                        ranker_top_k,
                        Some(rr_k),
                        Some(harness.reranker_version_num),
                    )
                    .await?
                    .into_inner();
                out_ids.extend_from_slice(&resp.movie_ids);
                out_scores.extend_from_slice(&resp.scores);
                out_inds.extend_from_slice(&resp.reranked_indicators);
            }
            restore_phantom_ids_after_reranker(&mut out_ids, n_eval, rr_k, &rev_maps);
            Some(Stage3Output {
                eval_user_ids,
                eval_user_indices: eval_indices,
                movie_ids: out_ids,
                scores: out_scores,
                reranked_indicators: out_inds,
                reranker_top_k: rr_k,
                total_inference_ms: t0.elapsed().as_secs_f64() * 1000.0,
                batch_size,
                quantize_mode: rr_meta.quantize_mode.clone(),
            })
        } else {
            None
        };

        let (remapped_gt, remapped_movie_tiers) = remap_cold_start_movie_gt_and_tiers(
            &ctx.pos_test_df,
            &ctx.movie_tiers_df,
            &orig_new_tier,
        )?;

        let mut reports = BTreeMap::new();
        let s1_full_base = format!("retrieval_ann_{}", num_candidates);
        let s1_full_key = format!("{}_cold_start_movies", s1_full_base);
        reports.insert(
            s1_full_key.clone(),
            evaluate_stratified_metrics(
                &remapped_gt,
                &remapped_movie_tiers,
                &ctx.user_tiers_df,
                new_catalog_size,
                &SlateView {
                    tag: s1_full_key,
                    k: num_candidates,
                    user_ids: &cs_s1.user_ids,
                    movie_ids: &cs_s1.candidate_ids,
                },
                &parquet_dir.join(format!(
                    "stratified_metrics_top_{}_{}_cold_start_movies.parquet",
                    num_candidates, s1_full_base
                )),
            )?,
        );

        if ranker_top_k < num_candidates {
            let cut_ids = slice_top_k_from_flat(
                &cs_s1.candidate_ids,
                cs_s1.user_ids.len(),
                num_candidates,
                ranker_top_k,
            );
            let base_tag = format!("retrieval_ann_{}", ranker_top_k);
            let json_key = format!("{}_cold_start_movies", base_tag);
            reports.insert(
                json_key.clone(),
                evaluate_stratified_metrics(
                    &remapped_gt,
                    &remapped_movie_tiers,
                    &ctx.user_tiers_df,
                    new_catalog_size,
                    &SlateView {
                        tag: json_key,
                        k: ranker_top_k,
                        user_ids: &cs_s1.user_ids,
                        movie_ids: &cut_ids,
                    },
                    &parquet_dir.join(format!(
                        "stratified_metrics_top_{}_{}_cold_start_movies.parquet",
                        ranker_top_k, base_tag
                    )),
                )?,
            );
        }

        if let Some(ref s2_out) = cs_s2 {
            let base_tag = format!("ranker_{}", ranker_top_k);
            let json_key = format!("{}_cold_start_movies", base_tag);
            reports.insert(
                json_key.clone(),
                evaluate_stratified_metrics(
                    &remapped_gt,
                    &remapped_movie_tiers,
                    &ctx.user_tiers_df,
                    new_catalog_size,
                    &SlateView {
                        tag: json_key,
                        k: ranker_top_k,
                        user_ids: &s2_out.user_ids,
                        movie_ids: &s2_out.movie_ids,
                    },
                    &parquet_dir.join(format!(
                        "stratified_metrics_top_{}_{}_cold_start_movies.parquet",
                        ranker_top_k, base_tag
                    )),
                )?,
            );
        }

        if let (Some(s2_out), Some(s3_out)) = (cs_s2.as_ref(), cs_s3.as_ref()) {
            let rr_k = s3_out.reranker_top_k;
            let s1_sub = gather_user_subset_flat(
                &cs_s1.candidate_ids,
                &s3_out.eval_user_indices,
                num_candidates,
            );
            let s1_rr = slice_top_k_from_flat(&s1_sub, s3_out.eval_user_ids.len(), num_candidates, rr_k);
            let s2_sub = gather_user_subset_flat(
                &s2_out.movie_ids,
                &s3_out.eval_user_indices,
                ranker_top_k,
            );
            let s2_rr = slice_top_k_from_flat(&s2_sub, s3_out.eval_user_ids.len(), ranker_top_k, rr_k);

            for (base_tag, ids) in [
                (format!("retrieval_ann_{}", rr_k), s1_rr.as_slice()),
                (format!("ranker_{}", rr_k), s2_rr.as_slice()),
                (format!("reranker_{}", rr_k), s3_out.movie_ids.as_slice()),
            ] {
                let json_key = format!("{}_cold_start_movies", base_tag);
                reports.insert(
                    json_key.clone(),
                    evaluate_stratified_metrics(
                        &remapped_gt,
                        &remapped_movie_tiers,
                        &ctx.user_tiers_df,
                        new_catalog_size,
                        &SlateView {
                            tag: json_key,
                            k: rr_k,
                            user_ids: &s3_out.eval_user_ids,
                            movie_ids: ids,
                        },
                        &parquet_dir.join(format!(
                            "stratified_metrics_top_{}_{}_cold_start_movies.parquet",
                            rr_k, base_tag
                        )),
                    )?,
                );
            }
        }

        write_json_pretty(
            &summary_dir.join("stratified_metrics_cold_start_movies.json"),
            &reports,
        )?;
        Ok(reports)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_cold_start_users_simulation(
        harness: &TestHarness,
        ctx: &OfflineEvalContext,
        ranker_metadata: &RankerModelMetadata,
        reranker_metadata: Option<&RerankerModelMetadata>,
        parquet_dir: &Path,
        summary_dir: &Path,
    ) -> Result<BTreeMap<String, SuiteReport>, Box<dyn Error>> {
        let num_per_tier = 167usize;
        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;

        let sampled = sample_cold_start_users_deterministic(
            &ctx.pos_test_df,
            &ctx.user_tiers_df,
            num_per_tier,
            5,
        )?;
        let original_user_ids: Vec<i32> = sampled.iter().map(|&(u, _, _)| u).collect();
        let first_timestamps: Vec<i64> = sampled.iter().map(|&(_, ts, _)| ts).collect();
        let sampled_tiers: Vec<i32> = sampled.iter().map(|&(_, _, t)| t).collect();

        let id0 = (ctx.num_catalog_users + 1) as i32;
        let new_user_ids: Vec<i32> = (id0..id0 + (original_user_ids.len() as i32)).collect();

        let mut users_request: UsersRequest = harness
            .orchestrator
            .get_users_request(
                &original_user_ids,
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
        users_request.user_ids = vec![0; new_user_ids.len()];
        users_request.k = Some(num_candidates as u32);
        users_request.n_users = original_user_ids.len() as u32;

        let searcher = harness.orchestrator._get_searcher();
        let user_history = harness.orchestrator._get_user_history();
        let resp = harness
            .orchestrator
            ._approx_nearest_neighbors_impl(
                &users_request,
                Some(&original_user_ids),
                &user_history,
                &searcher,
            )
            .await?
            .into_inner();

        let cs_s1 = Stage1Output {
            user_ids: new_user_ids.clone(),
            timestamps: first_timestamps.clone(),
            user_embeddings: resp.user_embeddings,
            candidate_ids: resp.candidate_ids,
            num_candidates,
            embed_len: ctx.tower_embed_len,
        };

        let cs_s2 = if harness.analysis_type.includes_stage2() {
            Some(
                run_stage2_from_stage1(
                    harness,
                    &cs_s1,
                    ranker_metadata,
                    &searcher,
                    &user_history,
                    false,
                )
                .await?,
            )
        } else {
            None
        };

        let cs_s3 = if let (Some(s2_out), Some(rr_meta)) = (cs_s2.as_ref(), reranker_metadata) {
            assert_stage3_cutoff_compatible(ranker_metadata.top_k, rr_meta.num_candidates);
            let all_idx: Vec<usize> = (0..s2_out.user_ids.len()).collect();
            let s3_out = run_stage3_from_stage2(
                harness,
                s2_out,
                &cs_s1.timestamps,
                &all_idx,
                ranker_metadata,
                rr_meta,
            )
            .await?;
            // Cold-start users have empty watch history: Stage 3 MUST take instant Stage-2 fallback
            for (idx, &ind) in s3_out.reranked_indicators.iter().enumerate() {
                assert_eq!(
                    ind, 0,
                    "DbC violation: cold-start user idx {} (id={}) must have reranked_indicator == 0, got {}",
                    idx, s3_out.eval_user_ids[idx], ind
                );
            }
            Some(s3_out)
        } else {
            None
        };

        let orig_new_tier: Vec<(i32, i32, i32)> = original_user_ids
            .iter()
            .zip(new_user_ids.iter())
            .zip(sampled_tiers.iter())
            .map(|((&o, &n), &t)| (o, n, t))
            .collect();
        let (remapped_gt, remapped_user_tiers) = remap_cold_start_user_gt_and_tiers(
            &ctx.pos_test_df,
            &ctx.user_tiers_df,
            &orig_new_tier,
        )?;

        let mut reports = BTreeMap::new();
        let s1_full_base = format!("retrieval_ann_{}", num_candidates);
        let s1_full_key = format!("{}_cold_start_users", s1_full_base);
        reports.insert(
            s1_full_key.clone(),
            evaluate_stratified_metrics(
                &remapped_gt,
                &ctx.movie_tiers_df,
                &remapped_user_tiers,
                ctx.num_catalog_movies,
                &SlateView {
                    tag: s1_full_key,
                    k: num_candidates,
                    user_ids: &cs_s1.user_ids,
                    movie_ids: &cs_s1.candidate_ids,
                },
                &parquet_dir.join(format!(
                    "stratified_metrics_top_{}_{}_cold_start_users.parquet",
                    num_candidates, s1_full_base
                )),
            )?,
        );

        if ranker_top_k < num_candidates {
            let cut_ids = slice_top_k_from_flat(
                &cs_s1.candidate_ids,
                cs_s1.user_ids.len(),
                num_candidates,
                ranker_top_k,
            );
            let base_tag = format!("retrieval_ann_{}", ranker_top_k);
            let json_key = format!("{}_cold_start_users", base_tag);
            reports.insert(
                json_key.clone(),
                evaluate_stratified_metrics(
                    &remapped_gt,
                    &ctx.movie_tiers_df,
                    &remapped_user_tiers,
                    ctx.num_catalog_movies,
                    &SlateView {
                        tag: json_key,
                        k: ranker_top_k,
                        user_ids: &cs_s1.user_ids,
                        movie_ids: &cut_ids,
                    },
                    &parquet_dir.join(format!(
                        "stratified_metrics_top_{}_{}_cold_start_users.parquet",
                        ranker_top_k, base_tag
                    )),
                )?,
            );
        }

        if let Some(ref s2_out) = cs_s2 {
            let base_tag = format!("ranker_{}", ranker_top_k);
            let json_key = format!("{}_cold_start_users", base_tag);
            reports.insert(
                json_key.clone(),
                evaluate_stratified_metrics(
                    &remapped_gt,
                    &ctx.movie_tiers_df,
                    &remapped_user_tiers,
                    ctx.num_catalog_movies,
                    &SlateView {
                        tag: json_key,
                        k: ranker_top_k,
                        user_ids: &s2_out.user_ids,
                        movie_ids: &s2_out.movie_ids,
                    },
                    &parquet_dir.join(format!(
                        "stratified_metrics_top_{}_{}_cold_start_users.parquet",
                        ranker_top_k, base_tag
                    )),
                )?,
            );
        }

        if let (Some(s2_out), Some(s3_out)) = (cs_s2.as_ref(), cs_s3.as_ref()) {
            let rr_k = s3_out.reranker_top_k;
            let s1_rr = slice_top_k_from_flat(&cs_s1.candidate_ids, cs_s1.user_ids.len(), num_candidates, rr_k);
            let s2_rr = slice_top_k_from_flat(&s2_out.movie_ids, s2_out.user_ids.len(), ranker_top_k, rr_k);
            for (base_tag, ids) in [
                (format!("retrieval_ann_{}", rr_k), s1_rr.as_slice()),
                (format!("ranker_{}", rr_k), s2_rr.as_slice()),
                (format!("reranker_{}", rr_k), s3_out.movie_ids.as_slice()),
            ] {
                let json_key = format!("{}_cold_start_users", base_tag);
                reports.insert(
                    json_key.clone(),
                    evaluate_stratified_metrics(
                        &remapped_gt,
                        &ctx.movie_tiers_df,
                        &remapped_user_tiers,
                        ctx.num_catalog_movies,
                        &SlateView {
                            tag: json_key,
                            k: rr_k,
                            user_ids: &s3_out.eval_user_ids,
                            movie_ids: ids,
                        },
                        &parquet_dir.join(format!(
                            "stratified_metrics_top_{}_{}_cold_start_users.parquet",
                            rr_k, base_tag
                        )),
                    )?,
                );
            }
        }

        write_json_pretty(
            &summary_dir.join("stratified_metrics_cold_start_users.json"),
            &reports,
        )?;
        Ok(reports)
    }

    // -------------------------------------------------------------------------
    // Suite 9: Spherical Fidelity, Hypersphere Geometry & Pure-Rust UMAP/t-SNE
    // -------------------------------------------------------------------------

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct CrossModalityGeometry {
        modality_gap_l2: f64,
        user_top1_movie_sim: f64,
        user_top15_movie_sim: f64,
        n_users: usize,
        n_movies: usize,
    }

    /// Deduplicates repeated entity vectors via `f64` unit mean direction and computes
    /// directional spherical fidelity (Mean Resultant Length R_bar + P10, vMF kappa median, geodesic angles).
    fn compute_spherical_fidelity_and_dedup(
        entity_ids: &[i32],
        reprs: &[f32],
        dim: usize,
        entity_label: &str,
    ) -> (Vec<i32>, Vec<f32>, SuiteReport) {
        let n = entity_ids.len();
        assert_eq!(reprs.len(), n * dim);

        let mut grouped: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (i, &eid) in entity_ids.iter().enumerate() {
            grouped.entry(eid).or_default().push(i);
        }

        let mut dedup_ids = Vec::with_capacity(grouped.len());
        let mut dedup_embs = Vec::with_capacity(grouped.len() * dim);

        let mut r_bars = Vec::new();
        let mut sph_vars = Vec::new();
        let mut kappas = Vec::new();
        let mut mean_angles = Vec::new();
        let mut p90_angles = Vec::new();
        let mut mad_angles = Vec::new();
        let mut n_high_fidelity = 0usize;
        let mut n_polysemous = 0usize;

        let d_f = dim as f64;
        for (eid, indices) in &grouped {
            let mut mean_vec = vec![0.0_f64; dim];
            for &idx in indices {
                let raw = &reprs[idx * dim..(idx + 1) * dim];
                let norm = raw
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt();
                if norm > 1e-12 {
                    let inv = 1.0 / norm;
                    for d in 0..dim {
                        mean_vec[d] += (raw[d] as f64) * inv;
                    }
                }
            }
            let m = indices.len() as f64;
            for c in &mut mean_vec {
                *c /= m;
            }
            let r_bar = mean_vec.iter().map(|&c| c * c).sum::<f64>().sqrt().clamp(0.0, 1.0);
            let mut unit_mu = vec![0.0_f64; dim];
            if r_bar > 1e-12 {
                for d in 0..dim {
                    unit_mu[d] = mean_vec[d] / r_bar;
                }
            }
            dedup_ids.push(*eid);
            for d in 0..dim {
                dedup_embs.push(unit_mu[d] as f32);
            }

            if indices.len() >= 2 {
                let r_clamped = r_bar.min(1.0 - 1e-7);
                let kappa = (r_clamped * (d_f - r_clamped * r_clamped))
                    / (1.0 - r_clamped * r_clamped);
                let mut angles_deg = Vec::with_capacity(indices.len());
                for &idx in indices {
                    let raw = &reprs[idx * dim..(idx + 1) * dim];
                    let norm = raw
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        .sqrt();
                    let dot = if norm > 1e-12 {
                        let inv = 1.0 / norm;
                        let mut acc = 0.0_f64;
                        for d in 0..dim {
                            acc += (raw[d] as f64) * inv * unit_mu[d];
                        }
                        acc
                    } else {
                        0.0
                    };
                    let deg = dot.clamp(-1.0, 1.0).acos().to_degrees();
                    angles_deg.push(deg);
                }
                let mean_a = mean_and_sample_std(&angles_deg).0;
                let p90_a = percentile_f64(&angles_deg, 0.90);
                let med_a = median_f64(&angles_deg);
                let abs_devs: Vec<f64> = angles_deg.iter().map(|&a| (a - med_a).abs()).collect();
                let mad_a = 1.4826 * median_f64(&abs_devs);

                r_bars.push(r_bar);
                sph_vars.push(1.0 - r_bar);
                kappas.push(kappa);
                mean_angles.push(mean_a);
                p90_angles.push(p90_a);
                mad_angles.push(mad_a);
                if r_bar >= 0.90 {
                    n_high_fidelity += 1;
                }
                if r_bar < 0.70 {
                    n_polysemous += 1;
                }
            }
        }

        let n_multi = r_bars.len();
        let r_bar_avg = if n_multi > 0 {
            mean_and_sample_std(&r_bars).0
        } else {
            1.0
        };
        let r_bar_p10 = if n_multi > 0 {
            percentile_f64(&r_bars, 0.10)
        } else {
            1.0
        };
        let sph_var_avg = if n_multi > 0 {
            mean_and_sample_std(&sph_vars).0
        } else {
            0.0
        };
        let kappa_median = if n_multi > 0 {
            median_f64(&kappas)
        } else {
            0.0
        };
        let mean_ang_avg = mean_and_sample_std(&mean_angles).0;
        let p90_ang_avg = mean_and_sample_std(&p90_angles).0;
        let mad_ang_avg = mean_and_sample_std(&mad_angles).0;
        let pct_high = if n_multi > 0 {
            (n_high_fidelity as f64) / (n_multi as f64)
        } else {
            1.0
        };
        let pct_poly = if n_multi > 0 {
            (n_polysemous as f64) / (n_multi as f64)
        } else {
            0.0
        };

        let mut metrics = BTreeMap::new();
        metrics.insert("n_unique_entities".to_string(), dedup_ids.len() as f64);
        metrics.insert("n_multi_occurrence_entities".to_string(), n_multi as f64);
        metrics.insert("mean_resultant_length_avg".to_string(), r_bar_avg);
        metrics.insert("mean_resultant_length_p10".to_string(), r_bar_p10);
        metrics.insert("spherical_variance_avg".to_string(), sph_var_avg);
        metrics.insert("vmf_kappa_median".to_string(), kappa_median);
        metrics.insert("mean_angle_deg_avg".to_string(), mean_ang_avg);
        metrics.insert("p90_angle_deg_avg".to_string(), p90_ang_avg);
        metrics.insert("robust_mad_angle_deg_avg".to_string(), mad_ang_avg);
        metrics.insert("pct_high_fidelity_r_ge_090".to_string(), pct_high);
        metrics.insert("pct_context_polysemous_r_lt_070".to_string(), pct_poly);

        let mut conclusions = Vec::new();
        if n_multi == 0 {
            conclusions.push(format!(
                "SINGLE-CONTEXT ENTITIES ({}): All {} entities appeared once; spherical stability R_bar defaults to 1.0.",
                entity_label, dedup_ids.len()
            ));
        } else if r_bar_avg >= 0.90 {
            conclusions.push(format!(
                "HIGH SPHERICAL FIDELITY ({}): R_bar={:.3} (P10={:.3}, >=0.90), mean angle={:.1} deg, median vMF kappa={:.1}. Representations are directionally stable across contexts.",
                entity_label, r_bar_avg, r_bar_p10, mean_ang_avg, kappa_median
            ));
        } else if r_bar_avg >= 0.75 {
            conclusions.push(format!(
                "CONTEXTUAL ADAPTATION ({}): R_bar={:.3} (P10={:.3}, 0.75-0.90), mean angle={:.1} deg, median vMF kappa={:.1}. Representations adapt moderately across user-item neighborhoods.",
                entity_label, r_bar_avg, r_bar_p10, mean_ang_avg, kappa_median
            ));
        } else {
            conclusions.push(format!(
                "HIGH CONTEXTUAL POLYSEMY ({}): R_bar={:.3} (P10={:.3}, <0.75), mean angle={:.1} deg ({:.1}% polysemous R<0.70). Representations shift strongly by context.",
                entity_label, r_bar_avg, r_bar_p10, mean_ang_avg, pct_poly * 100.0
            ));
        }

        (
            dedup_ids,
            dedup_embs,
            SuiteReport {
                metrics,
                automated_conclusions: conclusions,
            },
        )
    }

    fn build_gatv2_spherical_fidelity_json(
        movie_fid: &SuiteReport,
        user_fid: &SuiteReport,
        cross_geo: &CrossModalityGeometry,
    ) -> Value {
        let to_flat_obj = |rep: &SuiteReport| -> Value {
            let mut map = serde_json::Map::new();
            for (k, v) in &rep.metrics {
                map.insert(k.clone(), json!(v));
            }
            map.insert(
                "automated_conclusions".to_string(),
                json!(rep.automated_conclusions),
            );
            Value::Object(map)
        };
        json!({
            "GATv2_spherical_fidelity_movie": to_flat_obj(movie_fid),
            "GATv2_spherical_fidelity_user": to_flat_obj(user_fid),
            "cross_modality_geometry": cross_geo,
        })
    }

    /// Wang & Isola (2020) log-uniformity (t=2.0) and per-entity log radial potentials.
    fn calc_uniformity_and_potentials(unit_embs: &[f32], dim: usize) -> (f64, Vec<f64>) {
        let n = if dim > 0 { unit_embs.len() / dim } else { 0 };
        if n <= 1 {
            return (0.0, vec![0.0; n]);
        }
        let t_param = 2.0_f64;
        let row_means: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vi = &unit_embs[i * dim..(i + 1) * dim];
                let mut sum_exp = 0.0_f64;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let vj = &unit_embs[j * dim..(j + 1) * dim];
                    let mut dot = 0.0_f64;
                    for d in 0..dim {
                        dot += (vi[d] as f64) * (vj[d] as f64);
                    }
                    let dist_sq = (2.0 - 2.0 * dot.clamp(-1.0, 1.0)).max(0.0);
                    sum_exp += (-t_param * dist_sq).exp();
                }
                (sum_exp / ((n - 1) as f64)).max(1e-12)
            })
            .collect();

        let potentials: Vec<f64> = row_means.iter().map(|&rm| rm.ln()).collect();
        let mean_rm = row_means.iter().sum::<f64>() / (n as f64);
        let global_uniformity = mean_rm.max(1e-12).ln();
        assert!(
            global_uniformity.is_finite(),
            "DbC violation: uniformity must be finite"
        );
        (global_uniformity, potentials)
    }

    /// Intrinsic k-NN hubness (Radovanovic et al.) on unit-normalized movie embeddings.
    fn calc_intrinsic_knn_hubness(
        unit_embs: &[f32],
        dim: usize,
        knn_k: usize,
    ) -> (Vec<i32>, f64, f64, i32) {
        let n = if dim > 0 { unit_embs.len() / dim } else { 0 };
        if n <= 1 || knn_k == 0 {
            return (vec![0; n], 0.0, 0.0, 0);
        }
        let k_eff = knn_k.min(n - 1);
        let neighbor_lists: Vec<Vec<usize>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vi = &unit_embs[i * dim..(i + 1) * dim];
                let mut sims: Vec<(f32, usize)> = Vec::with_capacity(n - 1);
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let vj = &unit_embs[j * dim..(j + 1) * dim];
                    let mut dot = 0.0_f64;
                    for d in 0..dim {
                        dot += (vi[d] as f64) * (vj[d] as f64);
                    }
                    sims.push((dot as f32, j));
                }
                let cmp = |a: &(f32, usize), b: &(f32, usize)| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                };
                if k_eff < sims.len() {
                    sims.select_nth_unstable_by(k_eff - 1, cmp);
                    sims.truncate(k_eff);
                }
                sims.into_iter().map(|(_, j)| j).collect()
            })
            .collect();

        let mut occ = vec![0i32; n];
        for list in &neighbor_lists {
            for &j in list {
                occ[j] += 1;
            }
        }
        let occ_f64: Vec<f64> = occ.iter().map(|&c| c as f64).collect();
        let skew = population_skewness(&occ_f64);
        let antihub_pct = (occ.iter().filter(|&&c| c == 0).count() as f64) / (n as f64);
        let max_count = occ.iter().copied().max().unwrap_or(0);
        assert_finite_in_range("hubness_antihub_pct", antihub_pct, 0.0, 1.0);
        (occ, skew, antihub_pct, max_count)
    }

    fn compute_cross_modality_geometry(
        user_ids: &[i32],
        user_embs: &[f32],
        movie_ids: &[i32],
        movie_embs: &[f32],
        dim: usize,
    ) -> CrossModalityGeometry {
        let n_u = user_ids.len();
        let n_m = movie_ids.len();
        if n_u == 0 || n_m == 0 || dim == 0 {
            return CrossModalityGeometry {
                modality_gap_l2: 0.0,
                user_top1_movie_sim: 0.0,
                user_top15_movie_sim: 0.0,
                n_users: n_u,
                n_movies: n_m,
            };
        }
        let u_unit = unit_normalize_catalog(user_embs, dim);
        let m_unit = unit_normalize_catalog(movie_embs, dim);
        let u_bar = compute_unit_centroid_f64(user_ids, &u_unit, dim, false);
        let m_bar = compute_unit_centroid_f64(movie_ids, &m_unit, dim, false);

        let gap_l2 = u_bar
            .iter()
            .zip(m_bar.iter())
            .map(|(&a, &b)| {
                let d = a - b;
                d * d
            })
            .sum::<f64>()
            .sqrt();
        assert_finite_in_range("modality_gap_l2", gap_l2, 0.0, 2.0);

        let top15_k = 15usize.min(n_m);
        let per_user_sims: Vec<(f64, f64)> = (0..n_u)
            .into_par_iter()
            .map(|u| {
                let vu = &u_unit[u * dim..(u + 1) * dim];
                let mut sims = Vec::with_capacity(n_m);
                for m in 0..n_m {
                    let vm = &m_unit[m * dim..(m + 1) * dim];
                    let mut dot = 0.0_f64;
                    for d in 0..dim {
                        dot += (vu[d] as f64) * (vm[d] as f64);
                    }
                    sims.push(dot.clamp(-1.0, 1.0));
                }
                let cmp_desc = |a: &f64, b: &f64| b.total_cmp(a);
                if top15_k < sims.len() {
                    sims.select_nth_unstable_by(top15_k - 1, cmp_desc);
                    sims.truncate(top15_k);
                }
                let top1 = sims.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let top15 = sims.iter().sum::<f64>() / (top15_k as f64);
                (top1, top15)
            })
            .collect();

        let top1_mean = per_user_sims.iter().map(|t| t.0).sum::<f64>() / (n_u as f64);
        let top15_mean = per_user_sims.iter().map(|t| t.1).sum::<f64>() / (n_u as f64);
        assert_finite_in_range("user_top1_movie_sim", top1_mean, -1.0, 1.0);
        assert_finite_in_range("user_top15_movie_sim", top15_mean, -1.0, 1.0);

        CrossModalityGeometry {
            modality_gap_l2: gap_l2,
            user_top1_movie_sim: top1_mean,
            user_top15_movie_sim: top15_mean,
            n_users: n_u,
            n_movies: n_m,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_hypersphere_geometry(
        geo_tag: &str,
        user_ids: &[i32],
        user_embs: &[f32],
        movie_ids: &[i32],
        movie_embs: &[f32],
        dim: usize,
        pos_test_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        movie_tiers_df: &LazyFrame,
        parquet_dir: &Path,
    ) -> Result<SuiteReport, Box<dyn Error>> {
        let user_tier_map = collect_tier_map(user_tiers_df, "user_id", "user_tier")?;
        let movie_tier_map = collect_tier_map(movie_tiers_df, "movie_id", "movie_tier")?;

        let u_unit = unit_normalize_catalog(user_embs, dim);
        let m_unit = unit_normalize_catalog(movie_embs, dim);

        let (uni_global_item, movie_potentials) = calc_uniformity_and_potentials(&m_unit, dim);
        let (movie_k_occ, item_hub_skew, item_antihub_pct, item_max_hub) =
            calc_intrinsic_knn_hubness(&m_unit, dim, 20);
        let (uni_global_user, user_potentials) = calc_uniformity_and_potentials(&u_unit, dim);

        let u_idx_map: FxHashMap<i32, usize> = user_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        let m_idx_map: FxHashMap<i32, usize> = movie_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();

        // Positive-pair alignment E[||u - m||_2^2] = E[2 - 2<u, m>] in [0, 4]
        let pos_df = pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;

        let mut all_align = Vec::new();
        let mut align_by_u_tier: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut align_by_m_tier: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut per_u_align: FxHashMap<i32, (f64, usize)> = FxHashMap::default();
        let mut per_m_align: FxHashMap<i32, (f64, usize)> = FxHashMap::default();

        for (u_opt, m_opt) in pos_df
            .column("user_id")?
            .i32()?
            .iter()
            .zip(pos_df.column("movie_id")?.i32()?.iter())
        {
            if let (Some(uid), Some(mid)) = (u_opt, m_opt) {
                if let (Some(&ui), Some(&mi)) = (u_idx_map.get(&uid), m_idx_map.get(&mid)) {
                    let vu = &u_unit[ui * dim..(ui + 1) * dim];
                    let vm = &m_unit[mi * dim..(mi + 1) * dim];
                    let mut dot = 0.0_f64;
                    for d in 0..dim {
                        dot += (vu[d] as f64) * (vm[d] as f64);
                    }
                    let dist_sq = (2.0 - 2.0 * dot.clamp(-1.0, 1.0)).clamp(0.0, 4.0);
                    assert_finite_in_range("pos_alignment_dist_sq", dist_sq, 0.0, 4.0);
                    all_align.push(dist_sq);

                    if let Some(&ut) = user_tier_map.get(&uid) {
                        if (0..=2).contains(&ut) {
                            align_by_u_tier[ut as usize].push(dist_sq);
                        }
                    }
                    if let Some(&mt) = movie_tier_map.get(&mid) {
                        if (0..=2).contains(&mt) {
                            align_by_m_tier[mt as usize].push(dist_sq);
                        }
                    }
                    let ue = per_u_align.entry(uid).or_insert((0.0, 0));
                    ue.0 += dist_sq;
                    ue.1 += 1;
                    let me = per_m_align.entry(mid).or_insert((0.0, 0));
                    me.0 += dist_sq;
                    me.1 += 1;
                }
            }
        }

        let alignment_global = mean_and_sample_std(&all_align).0;

        // Export per-user and per-movie Parquets sorted by ID
        let mut u_order: Vec<usize> = (0..user_ids.len()).collect();
        u_order.sort_unstable_by_key(|&i| user_ids[i]);
        let mut pq_u_ids = Vec::with_capacity(user_ids.len());
        let mut pq_u_tiers = Vec::with_capacity(user_ids.len());
        let mut pq_u_pot = Vec::with_capacity(user_ids.len());
        let mut pq_u_al: Vec<Option<f64>> = Vec::with_capacity(user_ids.len());
        for &i in &u_order {
            let uid = user_ids[i];
            pq_u_ids.push(uid);
            pq_u_tiers.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            pq_u_pot.push(user_potentials[i]);
            pq_u_al.push(per_u_align.get(&uid).map(|&(s, c)| s / (c as f64)));
        }
        let mut user_pq = DataFrame::new(
            pq_u_ids.len(),
            vec![
                Column::new("user_id".into(), &pq_u_ids),
                Column::new("user_tier".into(), &pq_u_tiers),
                Column::new("user_uniformity_potential".into(), &pq_u_pot),
                Column::new("user_pos_alignment".into(), &pq_u_al),
            ],
        )?;
        assert_unique_i32_keys(&user_pq, "user_id", &format!("user_emb_hub_{}", geo_tag))?;
        write_parquet_file(
            &mut user_pq,
            &parquet_dir.join(format!("user_embedding_hubness_{}.parquet", geo_tag)),
        )?;

        let mut m_order: Vec<usize> = (0..movie_ids.len()).collect();
        m_order.sort_unstable_by_key(|&i| movie_ids[i]);
        let mut pq_m_ids = Vec::with_capacity(movie_ids.len());
        let mut pq_m_tiers = Vec::with_capacity(movie_ids.len());
        let mut pq_m_pot = Vec::with_capacity(movie_ids.len());
        let mut pq_m_knn = Vec::with_capacity(movie_ids.len());
        let mut pq_m_al: Vec<Option<f64>> = Vec::with_capacity(movie_ids.len());
        for &i in &m_order {
            let mid = movie_ids[i];
            pq_m_ids.push(mid);
            pq_m_tiers.push(movie_tier_map.get(&mid).copied().unwrap_or(-1));
            pq_m_pot.push(movie_potentials[i]);
            pq_m_knn.push(movie_k_occ[i]);
            pq_m_al.push(per_m_align.get(&mid).map(|&(s, c)| s / (c as f64)));
        }
        let mut movie_pq = DataFrame::new(
            pq_m_ids.len(),
            vec![
                Column::new("movie_id".into(), &pq_m_ids),
                Column::new("movie_tier".into(), &pq_m_tiers),
                Column::new("movie_uniformity_potential".into(), &pq_m_pot),
                Column::new("movie_knn_hubness_k20".into(), &pq_m_knn),
                Column::new("movie_pos_alignment".into(), &pq_m_al),
            ],
        )?;
        assert_unique_i32_keys(&movie_pq, "movie_id", &format!("movie_emb_hub_{}", geo_tag))?;
        write_parquet_file(
            &mut movie_pq,
            &parquet_dir.join(format!("movie_embedding_hubness_{}.parquet", geo_tag)),
        )?;

        let mut metrics = BTreeMap::new();
        metrics.insert("uniformity_global_item".to_string(), uni_global_item);
        metrics.insert("uniformity_global_user".to_string(), uni_global_user);
        metrics.insert("alignment_global".to_string(), alignment_global);
        metrics.insert("alignment_n_pairs".to_string(), all_align.len() as f64);
        metrics.insert("hubness_item_k20_skewness".to_string(), item_hub_skew);
        metrics.insert("hubness_item_k20_antihub_pct".to_string(), item_antihub_pct);
        metrics.insert("hubness_item_k20_max_count".to_string(), item_max_hub as f64);

        for t in 0..3 {
            let mut tier_m_embs = Vec::new();
            let mut tier_m_pots = Vec::new();
            let mut tier_m_occ = Vec::new();
            for (i, &mid) in movie_ids.iter().enumerate() {
                if movie_tier_map.get(&mid).copied() == Some(t as i32) {
                    tier_m_embs.extend_from_slice(&m_unit[i * dim..(i + 1) * dim]);
                    tier_m_pots.push(movie_potentials[i]);
                    tier_m_occ.push(movie_k_occ[i] as f64);
                }
            }
            let (tm_uni, _) = calc_uniformity_and_potentials(&tier_m_embs, dim);
            metrics.insert(format!("uniformity_movie_tier_{}", t), tm_uni);
            metrics.insert(
                format!("movie_potential_mean_tier_{}", t),
                mean_and_sample_std(&tier_m_pots).0,
            );
            metrics.insert(
                format!("hubness_item_k20_mean_movie_tier_{}", t),
                mean_and_sample_std(&tier_m_occ).0,
            );
            metrics.insert(
                format!("alignment_movie_tier_{}", t),
                mean_and_sample_std(&align_by_m_tier[t]).0,
            );

            let mut tier_u_embs = Vec::new();
            for (i, &uid) in user_ids.iter().enumerate() {
                if user_tier_map.get(&uid).copied() == Some(t as i32) {
                    tier_u_embs.extend_from_slice(&u_unit[i * dim..(i + 1) * dim]);
                }
            }
            let (tu_uni, _) = calc_uniformity_and_potentials(&tier_u_embs, dim);
            metrics.insert(format!("uniformity_user_tier_{}", t), tu_uni);
            metrics.insert(
                format!("alignment_user_tier_{}", t),
                mean_and_sample_std(&align_by_u_tier[t]).0,
            );
        }

        let mut conclusions = Vec::new();
        if movie_ids.len() <= 1 {
            conclusions.push(format!(
                "INSUFFICIENT DATA ({}): Need >1 movies for item uniformity assessment (got {}).",
                geo_tag,
                movie_ids.len()
            ));
        } else if uni_global_item > -1.0 {
            conclusions.push(format!(
                "ITEM COLLAPSE WARNING ({}): Global Item Uniformity is {:.2} (> -1.0). Movie catalog is clumped.",
                geo_tag, uni_global_item
            ));
        } else if uni_global_item < -2.5 {
            conclusions.push(format!(
                "HEALTHY ITEM DISPERSION ({}): Global Item Uniformity is {:.2} (< -2.5).",
                geo_tag, uni_global_item
            ));
        } else {
            conclusions.push(format!(
                "MODERATE ITEM UNIFORMITY ({}): Global Item Uniformity is {:.2}.",
                geo_tag, uni_global_item
            ));
        }

        if item_hub_skew > 2.0 {
            conclusions.push(format!(
                "HIGH MOVIE HUBNESS WARNING ({}): Intrinsic k=20 skewness={:.2} (Anti-hubs={:.1}%, Max={}).",
                geo_tag, item_hub_skew, item_antihub_pct * 100.0, item_max_hub
            ));
        } else {
            conclusions.push(format!(
                "LOW MOVIE HUBNESS ({}): Intrinsic k=20 skewness={:.2} (Anti-hubs={:.1}%).",
                geo_tag, item_hub_skew, item_antihub_pct * 100.0
            ));
        }

        let u_uni_power = metrics["uniformity_user_tier_0"];
        let u_uni_light = metrics["uniformity_user_tier_2"];
        if user_ids.len() <= 1 {
            conclusions.push(format!(
                "INSUFFICIENT DATA ({}): Need >1 users for user uniformity assessment (got {}).",
                geo_tag,
                user_ids.len()
            ));
        } else if uni_global_user > -2.0 {
            conclusions.push(format!(
                "USER MANIFOLD COLLAPSE WARNING ({}): Global User Uniformity is {:.2} (> -2.0).",
                geo_tag, uni_global_user
            ));
        } else if u_uni_power > u_uni_light + 0.35 {
            conclusions.push(format!(
                "POWER USER COLLAPSE ({}): Power users (Tier 0: {:.2}) are more clumped than Light users (Tier 2: {:.2}).",
                geo_tag, u_uni_power, u_uni_light
            ));
        } else {
            conclusions.push(format!(
                "USER GEOMETRY HEALTHY ({}): Global User Uniformity={:.2} (Power={:.2}, Light={:.2}).",
                geo_tag, uni_global_user, u_uni_power, u_uni_light
            ));
        }

        if all_align.is_empty() {
            conclusions.push(format!(
                "INSUFFICIENT DATA ({}): No matched positive test pairs available for alignment assessment.",
                geo_tag
            ));
        } else if alignment_global > 1.65 {
            conclusions.push(format!(
                "WEAK ALIGNMENT WARNING ({}): Mean positive pair dist^2={:.2} (>1.65).",
                geo_tag, alignment_global
            ));
        } else if alignment_global < 0.70 {
            conclusions.push(format!(
                "OVERFIT / NARROW CONE WARNING ({}): Mean positive pair dist^2={:.2} (<0.70).",
                geo_tag, alignment_global
            ));
        } else {
            conclusions.push(format!(
                "HEALTHY MULTI-INTEREST ALIGNMENT ({}): Mean positive pair dist^2={:.2} (0.70-1.65).",
                geo_tag, alignment_global
            ));
        }

        Ok(SuiteReport {
            metrics,
            automated_conclusions: conclusions,
        })
    }

    // -------------------------------------------------------------------------
    // Pure-Rust PCA Init, Cosine UMAP (Edge-Weighted Neg Sampling) & Cosine t-SNE
    // -------------------------------------------------------------------------

    /// Deterministic 2D PCA projection via power iteration with Gram-Schmidt deflation.
    fn pca_init_2d(unit_embs: &[f32], dim: usize) -> Vec<[f64; 2]> {
        let n = if dim > 0 { unit_embs.len() / dim } else { 0 };
        if n == 0 {
            return Vec::new();
        }
        if n == 1 || dim == 0 {
            return vec![[0.0, 0.0]; n];
        }
        let mut mean = vec![0.0_f64; dim];
        for i in 0..n {
            for d in 0..dim {
                mean[d] += unit_embs[i * dim + d] as f64;
            }
        }
        for c in &mut mean {
            *c /= n as f64;
        }
        // Covariance matrix C = X_c^T X_c / n (dim x dim; dim is small: 16..64)
        let mut cov = vec![0.0_f64; dim * dim];
        for i in 0..n {
            let row = &unit_embs[i * dim..(i + 1) * dim];
            for a in 0..dim {
                let da = (row[a] as f64) - mean[a];
                for b in a..dim {
                    cov[a * dim + b] += da * ((row[b] as f64) - mean[b]);
                }
            }
        }
        let inv_n = 1.0 / (n as f64);
        for a in 0..dim {
            for b in a..dim {
                let v = cov[a * dim + b] * inv_n;
                cov[a * dim + b] = v;
                cov[b * dim + a] = v;
            }
        }

        let power_iter = |ortho: Option<&[f64]>, seed: u64| -> Vec<f64> {
            let mut rng = SplitMix64::new(seed);
            let mut v: Vec<f64> = (0..dim)
                .map(|_| ((rng.next_u64() as f64) / (u64::MAX as f64)) - 0.5)
                .collect();
            let norm0 = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm0;
            }
            let mut next = vec![0.0_f64; dim];
            for _ in 0..40 {
                for a in 0..dim {
                    let mut acc = 0.0_f64;
                    for b in 0..dim {
                        acc += cov[a * dim + b] * v[b];
                    }
                    next[a] = acc;
                }
                if let Some(o) = ortho {
                    let dot: f64 = next.iter().zip(o.iter()).map(|(a, b)| a * b).sum();
                    for d in 0..dim {
                        next[d] -= dot * o[d];
                    }
                }
                let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm <= 1e-12 {
                    break;
                }
                for d in 0..dim {
                    v[d] = next[d] / norm;
                }
            }
            v
        };

        let pc1 = power_iter(None, 1337);
        let pc2 = power_iter(Some(&pc1), 7331);

        let mut coords = Vec::with_capacity(n);
        for i in 0..n {
            let row = &unit_embs[i * dim..(i + 1) * dim];
            let mut x = 0.0_f64;
            let mut y = 0.0_f64;
            for d in 0..dim {
                let centered = (row[d] as f64) - mean[d];
                x += centered * pc1[d];
                y += centered * pc2[d];
            }
            coords.push([x, y]);
        }

        // Normalize initial scale for numerical stability
        let max_abs = coords
            .iter()
            .flat_map(|c| [c[0].abs(), c[1].abs()])
            .fold(0.0_f64, f64::max);
        if max_abs > 1e-9 {
            let scale = 1.0 / max_abs;
            for c in &mut coords {
                c[0] *= scale;
                c[1] *= scale;
            }
        }
        coords
    }

    /// Pure-Rust Cosine UMAP 2D projection with edge-weight-scaled negative sampling
    /// (per `recsys-metrics-math.md`: prevents weak fuzzy edges from over-dispersing clusters).
    fn fit_cosine_umap_2d(
        unit_embs: &[f32],
        dim: usize,
        n_neighbors: usize,
        n_epochs: usize,
        seed: u64,
    ) -> Vec<[f64; 2]> {
        let n = if dim > 0 { unit_embs.len() / dim } else { 0 };
        if n <= 2 {
            return (0..n).map(|i| [i as f64, 0.0]).collect();
        }
        let k = n_neighbors.min(n - 1).max(2);

        // 1. Exact cosine distance k-NN graph in parallel
        let knn: Vec<Vec<(usize, f64)>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vi = &unit_embs[i * dim..(i + 1) * dim];
                let mut dists: Vec<(f64, usize)> = Vec::with_capacity(n - 1);
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let vj = &unit_embs[j * dim..(j + 1) * dim];
                    let mut dot = 0.0_f64;
                    for d in 0..dim {
                        dot += (vi[d] as f64) * (vj[d] as f64);
                    }
                    let dist = (1.0 - dot.clamp(-1.0, 1.0)).max(0.0);
                    dists.push((dist, j));
                }
                let cmp = |a: &(f64, usize), b: &(f64, usize)| {
                    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                };
                if k < dists.len() {
                    dists.select_nth_unstable_by(k - 1, cmp);
                    dists.truncate(k);
                }
                dists.sort_unstable_by(cmp);
                dists.into_iter().map(|(d, j)| (j, d)).collect()
            })
            .collect();

        // 2. Smooth k-NN fuzzy simplicial set weights w_ij = p_ij + p_ji - p_ij * p_ji
        let target = (k as f64).log2();
        let mut directed: FxHashMap<(usize, usize), f64> = FxHashMap::default();
        for (i, nbrs) in knn.iter().enumerate() {
            let rho = nbrs
                .iter()
                .map(|&(_, d)| d)
                .find(|&d| d > 0.0)
                .unwrap_or(0.0);
            let mut lo = 1e-6_f64;
            let mut hi = 100.0_f64;
            let mut sigma = 1.0_f64;
            for _ in 0..32 {
                sigma = 0.5 * (lo + hi);
                let s: f64 = nbrs
                    .iter()
                    .map(|&(_, d)| {
                        let diff = (d - rho).max(0.0);
                        (-diff / sigma).exp()
                    })
                    .sum();
                if s > target {
                    hi = sigma;
                } else {
                    lo = sigma;
                }
            }
            for &(j, d) in nbrs {
                let w = (-((d - rho).max(0.0)) / sigma.max(1e-6)).exp();
                directed.insert((i, j), w);
            }
        }

        let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(directed.len());
        let mut seen_pairs: FxHashSet<(usize, usize)> = FxHashSet::default();
        for (&(i, j), &p_ij) in &directed {
            let pair = if i < j { (i, j) } else { (j, i) };
            if !seen_pairs.insert(pair) {
                continue;
            }
            let p_ji = directed.get(&(j, i)).copied().unwrap_or(0.0);
            let w = (p_ij + p_ji - p_ij * p_ji).clamp(0.0, 1.0);
            if w > 1e-4 {
                edges.push((pair.0, pair.1, w));
            }
        }
        edges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // 3. Deterministic PCA init + edge-weighted SGD (a=1.5769, b=0.8951 for min_dist=0.1)
        let mut coords = pca_init_2d(unit_embs, dim);
        let a = 1.5769_f64;
        let b = 0.8951_f64;
        let neg_sample_rate = 5usize;
        let mut rng = SplitMix64::new(seed);

        for epoch in 0..n_epochs {
            let alpha = 1.0 * (1.0 - (epoch as f64) / (n_epochs as f64));
            if alpha <= 1e-5 {
                break;
            }
            for &(i, j, w) in &edges {
                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dist_sq = (dx * dx + dy * dy).max(1e-6);
                let grad_coeff = (-2.0 * a * b * dist_sq.powf(b - 1.0))
                    / (1.0 + a * dist_sq.powf(b));
                let step = alpha * w;
                let gx = (grad_coeff * dx).clamp(-4.0, 4.0) * step;
                let gy = (grad_coeff * dy).clamp(-4.0, 4.0) * step;
                coords[i][0] += gx;
                coords[i][1] += gy;
                coords[j][0] -= gx;
                coords[j][1] -= gy;

                // Symmetric negative sampling scaled proportionally by edge weight `w`
                // so both lower- and higher-indexed endpoints receive equal repulsion.
                let r_step = 0.5 * alpha * w;
                for &anchor in &[i, j] {
                    for _ in 0..neg_sample_rate {
                        let neg = rng.next_usize(n);
                        if neg == anchor {
                            continue;
                        }
                        let rx = coords[anchor][0] - coords[neg][0];
                        let ry = coords[anchor][1] - coords[neg][1];
                        let r_dist_sq = (rx * rx + ry * ry).max(1e-4);
                        let rep_coeff = (2.0 * b)
                            / ((0.001 + r_dist_sq) * (1.0 + a * r_dist_sq.powf(b)));
                        let rgx = (rep_coeff * rx).clamp(-4.0, 4.0) * r_step;
                        let rgy = (rep_coeff * ry).clamp(-4.0, 4.0) * r_step;
                        coords[anchor][0] += rgx;
                        coords[anchor][1] += rgy;
                    }
                }
            }
        }
        coords
    }

    /// Projects users strictly onto a fitted 2D movie manifold via top-15 User->Movie cosine cross-edges.
    fn transform_users_onto_movie_umap(
        u_unit: &[f32],
        m_unit: &[f32],
        movie_coords: &[[f64; 2]],
        dim: usize,
    ) -> Vec<[f64; 2]> {
        let n_u = if dim > 0 { u_unit.len() / dim } else { 0 };
        let n_m = movie_coords.len();
        if n_u == 0 || n_m == 0 || dim == 0 {
            return vec![[0.0, 0.0]; n_u];
        }
        let k = 15usize.min(n_m);
        (0..n_u)
            .into_par_iter()
            .map(|u| {
                let vu = &u_unit[u * dim..(u + 1) * dim];
                let mut dists: Vec<(f64, usize)> = Vec::with_capacity(n_m);
                for m in 0..n_m {
                    let vm = &m_unit[m * dim..(m + 1) * dim];
                    let mut dot = 0.0_f64;
                    for d in 0..dim {
                        dot += (vu[d] as f64) * (vm[d] as f64);
                    }
                    dists.push(((1.0 - dot.clamp(-1.0, 1.0)).max(0.0), m));
                }
                let cmp = |a: &(f64, usize), b: &(f64, usize)| {
                    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                };
                if k < dists.len() {
                    dists.select_nth_unstable_by(k - 1, cmp);
                    dists.truncate(k);
                }
                dists.sort_unstable_by(cmp);
                let min_d = dists[0].0;
                let temp = (dists.last().unwrap().0 - min_d).max(0.05);
                let mut w_sum = 0.0_f64;
                let mut x = 0.0_f64;
                let mut y = 0.0_f64;
                for &(d, m_idx) in &dists {
                    let w = (-(d - min_d) / temp).exp();
                    w_sum += w;
                    x += w * movie_coords[m_idx][0];
                    y += w * movie_coords[m_idx][1];
                }
                if w_sum > 1e-12 {
                    [x / w_sum, y / w_sum]
                } else {
                    movie_coords[dists[0].1]
                }
            })
            .collect()
    }

    /// Pure-Rust Cosine t-SNE 2D projection with hoisted reusable O(N^2) affinity scratch buffers.
    fn fit_cosine_tsne_2d(
        unit_embs: &[f32],
        dim: usize,
        perplexity: f64,
        n_iters: usize,
    ) -> Vec<[f64; 2]> {
        let n = if dim > 0 { unit_embs.len() / dim } else { 0 };
        if n <= 2 {
            return (0..n).map(|i| [i as f64, 0.0]).collect();
        }
        let target_perp = perplexity.min(((n - 1) as f64).max(2.0)).max(2.0);
        let log_perp = target_perp.ln();

        // 1. Compute conditional probabilities P_{j|i} in parallel over rows
        let p_rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vi = &unit_embs[i * dim..(i + 1) * dim];
                let mut dists = vec![0.0_f64; n];
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let vj = &unit_embs[j * dim..(j + 1) * dim];
                    let mut dot = 0.0_f64;
                    for d in 0..dim {
                        dot += (vi[d] as f64) * (vj[d] as f64);
                    }
                    let dist = (1.0 - dot.clamp(-1.0, 1.0)).max(0.0);
                    dists[j] = dist * dist;
                }

                let mut beta = 1.0_f64;
                let mut lo = f64::NEG_INFINITY;
                let mut hi = f64::INFINITY;
                let mut p_row = vec![0.0_f64; n];

                for _ in 0..35 {
                    let mut sum_p = 0.0_f64;
                    let mut sum_dp = 0.0_f64;
                    for j in 0..n {
                        if i == j {
                            p_row[j] = 0.0;
                            continue;
                        }
                        let v = (-dists[j] * beta).exp();
                        p_row[j] = v;
                        sum_p += v;
                        sum_dp += dists[j] * v;
                    }
                    if sum_p <= 1e-18 {
                        beta *= 0.5;
                        continue;
                    }
                    let h = sum_p.ln() + beta * (sum_dp / sum_p);
                    let diff = h - log_perp;
                    if diff.abs() < 1e-4 {
                        break;
                    }
                    if diff > 0.0 {
                        lo = beta;
                        beta = if hi.is_infinite() {
                            beta * 2.0
                        } else {
                            0.5 * (beta + hi)
                        };
                    } else {
                        hi = beta;
                        beta = if lo.is_infinite() {
                            beta * 0.5
                        } else {
                            0.5 * (beta + lo)
                        };
                    }
                }

                let sum_p: f64 = p_row.iter().sum::<f64>().max(1e-18);
                for v in &mut p_row {
                    *v /= sum_p;
                }
                p_row
            })
            .collect();

        // Symmetrize P_ij = (P_{j|i} + P_{i|j}) / (2N)
        let mut p_sym = vec![0.0_f64; n * n];
        let denom = 2.0 * (n as f64);
        for i in 0..n {
            for j in (i + 1)..n {
                let v = ((p_rows[i][j] + p_rows[j][i]) / denom).max(1e-12);
                p_sym[i * n + j] = v;
                p_sym[j * n + i] = v;
            }
        }

        // 2. PCA init + gradient descent with HOISTED reusable O(N^2) scratch buffer
        let mut coords = pca_init_2d(unit_embs, dim);
        for c in &mut coords {
            c[0] *= 1e-2;
            c[1] *= 1e-2;
        }
        let mut velocity = vec![[0.0_f64; 2]; n];
        let mut q_num = vec![0.0_f64; n * n]; // Hoisted outside iteration loop!
        let mut grads = vec![[0.0_f64; 2]; n]; // Hoisted outside iteration loop!

        let lr = ((n as f64) / 12.0).clamp(50.0, 200.0);
        for iter in 0..n_iters {
            let exag = if iter < 50 { 4.0 } else { 1.0 };
            let momentum = if iter < 50 { 0.5 } else { 0.8 };

            // Fill reusable q_num buffer in parallel by rows
            q_num
                .par_chunks_mut(n)
                .enumerate()
                .for_each(|(i, row)| {
                    let xi = coords[i][0];
                    let yi = coords[i][1];
                    for j in 0..n {
                        if i == j {
                            row[j] = 0.0;
                        } else {
                            let dx = xi - coords[j][0];
                            let dy = yi - coords[j][1];
                            row[j] = 1.0 / (1.0 + dx * dx + dy * dy);
                        }
                    }
                });
            // Deterministic reduction: parallel per-row sequential sums, then sequential sum across rows
            let row_sums: Vec<f64> = q_num
                .par_chunks(n)
                .map(|row| row.iter().sum::<f64>())
                .collect();
            let sum_q: f64 = row_sums.iter().sum::<f64>().max(1e-12);

            grads.par_iter_mut().enumerate().for_each(|(i, g)| {
                let xi = coords[i][0];
                let yi = coords[i][1];
                let p_row = &p_sym[i * n..(i + 1) * n];
                let q_row = &q_num[i * n..(i + 1) * n];
                let mut gx = 0.0_f64;
                let mut gy = 0.0_f64;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let q_ij = (q_row[j] / sum_q).max(1e-12);
                    let mult = 4.0 * (exag * p_row[j] - q_ij) * q_row[j];
                    gx += mult * (xi - coords[j][0]);
                    gy += mult * (yi - coords[j][1]);
                }
                g[0] = gx;
                g[1] = gy;
            });

            let mut mean_x = 0.0_f64;
            let mut mean_y = 0.0_f64;
            for i in 0..n {
                velocity[i][0] = momentum * velocity[i][0] - lr * grads[i][0];
                velocity[i][1] = momentum * velocity[i][1] - lr * grads[i][1];
                coords[i][0] += velocity[i][0];
                coords[i][1] += velocity[i][1];
                mean_x += coords[i][0];
                mean_y += coords[i][1];
            }
            mean_x /= n as f64;
            mean_y /= n as f64;
            for c in &mut coords {
                c[0] -= mean_x;
                c[1] -= mean_y;
            }
        }
        coords
    }

    fn bounds_with_padding(coords: &[[f64; 2]]) -> (f64, f64, f64, f64) {
        if coords.is_empty() {
            return (-1.0, 1.0, -1.0, 1.0);
        }
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for c in coords {
            if c[0].is_finite() && c[1].is_finite() {
                min_x = min_x.min(c[0]);
                max_x = max_x.max(c[0]);
                min_y = min_y.min(c[1]);
                max_y = max_y.max(c[1]);
            }
        }
        if !min_x.is_finite() {
            return (-1.0, 1.0, -1.0, 1.0);
        }
        let px = ((max_x - min_x) * 0.08).max(0.25);
        let py = ((max_y - min_y) * 0.08).max(0.25);
        (min_x - px, max_x + px, min_y - py, max_y + py)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_single_modality_scatter_png(
        coords: &[[f64; 2]],
        tiers: &[i32],
        title: &str,
        x_label: &str,
        y_label: &str,
        tier_labels: [&str; 3],
        out_path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        ensure_plotters_font_registered();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let (x0, x1, y0, y1) = bounds_with_padding(coords);
        let root = BitMapBackend::new(out_path, (960, 720)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 19).into_font())
            .margin(22)
            .x_label_area_size(40)
            .y_label_area_size(45)
            .build_cartesian_2d(x0..x1, y0..y1)?;

        chart
            .configure_mesh()
            .x_desc(x_label)
            .y_desc(y_label)
            .draw()?;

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
                .map(|(c, _)| (c[0], c[1]))
                .collect();
            if pts.is_empty() {
                continue;
            }
            chart
                .draw_series(
                    pts.into_iter()
                        .map(|p| Circle::new(p, 3, color.mix(0.75).filled())),
                )?
                .label(tier_labels[t])
                .legend(move |(x, y)| Circle::new((x + 10, y), 4, color.filled()));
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
    fn render_joint_modality_scatter_png(
        coords: &[[f64; 2]],
        n_users: usize,
        user_tiers: &[i32],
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
        let (x0, x1, y0, y1) = bounds_with_padding(coords);
        let root = BitMapBackend::new(out_path, (1040, 760)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 18).into_font())
            .margin(22)
            .x_label_area_size(40)
            .y_label_area_size(45)
            .build_cartesian_2d(x0..x1, y0..y1)?;

        chart
            .configure_mesh()
            .x_desc(x_label)
            .y_desc(y_label)
            .draw()?;

        let user_specs = [
            (0i32, "User Tier 0 (Power)", RGBColor(31, 119, 180)),
            (1i32, "User Tier 1 (Mid)", RGBColor(107, 174, 214)),
            (2i32, "User Tier 2 (Light)", RGBColor(158, 202, 225)),
        ];
        for (tier, lbl, color) in user_specs {
            let pts: Vec<(f64, f64)> = coords[..n_users]
                .iter()
                .zip(user_tiers.iter())
                .filter(|&(_, &t)| t == tier)
                .map(|(c, _)| (c[0], c[1]))
                .collect();
            if pts.is_empty() {
                continue;
            }
            chart
                .draw_series(
                    pts.into_iter()
                        .map(|p| Circle::new(p, 3, color.mix(0.42).filled())),
                )?
                .label(lbl)
                .legend(move |(x, y)| Circle::new((x + 10, y), 4, color.filled()));
        }

        let movie_specs = [
            (1i32, "Movie Tier 1 (Torso)", RGBColor(255, 127, 14)),
            (2i32, "Movie Tier 2 (Tail)", RGBColor(44, 160, 44)),
            (0i32, "Movie Tier 0 (Head)", RGBColor(214, 39, 40)),
        ];
        for (tier, lbl, color) in movie_specs {
            let pts: Vec<(f64, f64)> = coords[n_users..]
                .iter()
                .zip(movie_tiers.iter())
                .filter(|&(_, &t)| t == tier)
                .map(|(c, _)| (c[0], c[1]))
                .collect();
            if pts.is_empty() {
                continue;
            }
            chart
                .draw_series(
                    pts.into_iter()
                        .map(|p| TriangleMarker::new(p, 4, color.mix(0.80).filled())),
                )?
                .label(lbl)
                .legend(move |(x, y)| TriangleMarker::new((x + 10, y), 5, color.filled()));
        }

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .background_style(WHITE.mix(0.88))
            .border_style(BLACK)
            .draw()?;

        root.present()?;
        Ok(())
    }

    /// Generates all 8 pure-Rust PNG projection plots for an embedding modality (`tower_embed` or `gatv2_embed`).
    #[allow(clippy::too_many_arguments)]
    fn generate_embedding_projection_plots(
        root_name: &str,
        user_ids: &[i32],
        user_embs: &[f32],
        user_tiers_map: &FxHashMap<i32, i32>,
        movie_ids: &[i32],
        movie_embs: &[f32],
        movie_tiers_map: &FxHashMap<i32, i32>,
        dim: usize,
        cross_geo: &CrossModalityGeometry,
        output_dir: &Path,
        max_points_per_modality: usize,
        umap_epochs: usize,
        tsne_iters: usize,
    ) -> Result<Vec<PathBuf>, Box<dyn Error>> {
        fs::create_dir_all(output_dir)?;
        if dim == 0 || user_ids.is_empty() || movie_ids.is_empty() {
            return Ok(Vec::new());
        }

        let u_sel = select_tier_stratified_prefix_indices(
            user_ids,
            user_tiers_map,
            Some(max_points_per_modality),
        );
        let m_sel = select_tier_stratified_prefix_indices(
            movie_ids,
            movie_tiers_map,
            Some(max_points_per_modality),
        );

        let sub_u_ids = gather_user_subset_flat(user_ids, &u_sel, 1);
        let sub_u_embs = unit_normalize_catalog(&gather_user_subset_flat(user_embs, &u_sel, dim), dim);
        let sub_u_tiers: Vec<i32> = sub_u_ids
            .iter()
            .map(|id| user_tiers_map.get(id).copied().unwrap_or(2))
            .collect();

        let sub_m_ids = gather_user_subset_flat(movie_ids, &m_sel, 1);
        let sub_m_embs =
            unit_normalize_catalog(&gather_user_subset_flat(movie_embs, &m_sel, dim), dim);
        let sub_m_tiers: Vec<i32> = sub_m_ids
            .iter()
            .map(|id| movie_tiers_map.get(id).copied().unwrap_or(2))
            .collect();

        let n_u = sub_u_ids.len();
        let n_m = sub_m_ids.len();
        let mut written = Vec::with_capacity(8);

        // 1 & 2. User UMAP & t-SNE
        let u_umap = fit_cosine_umap_2d(&sub_u_embs, dim, 15, umap_epochs, 42);
        let p1 = output_dir.join(format!("{}_umap_users_user_tier.png", root_name));
        render_single_modality_scatter_png(
            &u_umap,
            &sub_u_tiers,
            &format!("{}: User Embedding UMAP by user_tier (N={})", root_name, n_u),
            "UMAP 1",
            "UMAP 2",
            ["Tier 0 (Power)", "Tier 1 (Mid)", "Tier 2 (Light)"],
            &p1,
        )?;
        written.push(p1);

        let u_tsne = fit_cosine_tsne_2d(&sub_u_embs, dim, 30.0, tsne_iters);
        let p2 = output_dir.join(format!("{}_tsne_users_user_tier.png", root_name));
        render_single_modality_scatter_png(
            &u_tsne,
            &sub_u_tiers,
            &format!("{}: User Embedding t-SNE by user_tier (N={})", root_name, n_u),
            "t-SNE 1",
            "t-SNE 2",
            ["Tier 0 (Power)", "Tier 1 (Mid)", "Tier 2 (Light)"],
            &p2,
        )?;
        written.push(p2);

        // 3 & 4. Movie UMAP & t-SNE
        let m_umap = fit_cosine_umap_2d(&sub_m_embs, dim, 15, umap_epochs, 43);
        let p3 = output_dir.join(format!("{}_umap_movies_movie_tier.png", root_name));
        render_single_modality_scatter_png(
            &m_umap,
            &sub_m_tiers,
            &format!("{}: Movie Embedding UMAP by movie_tier (N={})", root_name, n_m),
            "UMAP 1",
            "UMAP 2",
            ["Tier 0 (Head)", "Tier 1 (Torso)", "Tier 2 (Tail)"],
            &p3,
        )?;
        written.push(p3);

        let m_tsne = fit_cosine_tsne_2d(&sub_m_embs, dim, 30.0, tsne_iters);
        let p4 = output_dir.join(format!("{}_tsne_movies_movie_tier.png", root_name));
        render_single_modality_scatter_png(
            &m_tsne,
            &sub_m_tiers,
            &format!("{}: Movie Embedding t-SNE by movie_tier (N={})", root_name, n_m),
            "t-SNE 1",
            "t-SNE 2",
            ["Tier 0 (Head)", "Tier 1 (Torso)", "Tier 2 (Tail)"],
            &p4,
        )?;
        written.push(p4);

        let sim_gap_suffix = format!(
            "Users={}, Movies={}, Top1 Sim={:.2}, Gap={:.2}",
            n_u, n_m, cross_geo.user_top1_movie_sim, cross_geo.modality_gap_l2
        );

        // 5. Bipartite Catalog-Anchored Joint UMAP
        let u_on_m = transform_users_onto_movie_umap(&sub_u_embs, &sub_m_embs, &m_umap, dim);
        let mut bipartite_coords = Vec::with_capacity(n_u + n_m);
        bipartite_coords.extend_from_slice(&u_on_m);
        bipartite_coords.extend_from_slice(&m_umap);
        let p5 = output_dir.join(format!(
            "{}_umap_catalog_anchored_joint_users_movies.png",
            root_name
        ));
        render_joint_modality_scatter_png(
            &bipartite_coords,
            n_u,
            &sub_u_tiers,
            &sub_m_tiers,
            &format!(
                "{}: Catalog-Anchored Joint UMAP ({})",
                root_name, sim_gap_suffix
            ),
            "UMAP 1",
            "UMAP 2",
            &p5,
        )?;
        written.push(p5);

        // 6. Raw Uncentered Stacked Joint UMAP
        let mut raw_joint = Vec::with_capacity((n_u + n_m) * dim);
        raw_joint.extend_from_slice(&sub_u_embs);
        raw_joint.extend_from_slice(&sub_m_embs);
        let raw_joint_umap = fit_cosine_umap_2d(&raw_joint, dim, 15, umap_epochs, 44);
        let p6 = output_dir.join(format!(
            "{}_umap_raw_stacked_joint_users_movies.png",
            root_name
        ));
        render_joint_modality_scatter_png(
            &raw_joint_umap,
            n_u,
            &sub_u_tiers,
            &sub_m_tiers,
            &format!(
                "{}: Raw Stacked Joint UMAP ({})",
                root_name, sim_gap_suffix
            ),
            "UMAP 1",
            "UMAP 2",
            &p6,
        )?;
        written.push(p6);

        // Liang et al. (2022) modality-centered joint embeddings
        let u_centroid = compute_unit_centroid_f64(&sub_u_ids, &sub_u_embs, dim, false);
        let m_centroid = compute_unit_centroid_f64(&sub_m_ids, &sub_m_embs, dim, false);
        let center_and_norm = |embs: &[f32], centroid: &[f64]| -> Vec<f32> {
            if dim == 0 {
                return Vec::new();
            }
            let mut shifted = Vec::with_capacity(embs.len());
            for row in embs.chunks_exact(dim) {
                for d in 0..dim {
                    shifted.push(((row[d] as f64) - centroid[d]) as f32);
                }
            }
            unit_normalize_catalog(&shifted, dim)
        };
        let u_centered = center_and_norm(&sub_u_embs, &u_centroid);
        let m_centered = center_and_norm(&sub_m_embs, &m_centroid);
        let mut centered_joint = Vec::with_capacity((n_u + n_m) * dim);
        centered_joint.extend_from_slice(&u_centered);
        centered_joint.extend_from_slice(&m_centered);

        // 7. Modality-Centered Joint UMAP
        let centered_umap = fit_cosine_umap_2d(&centered_joint, dim, 15, umap_epochs, 45);
        let p7 = output_dir.join(format!("{}_umap_joint_users_movies.png", root_name));
        render_joint_modality_scatter_png(
            &centered_umap,
            n_u,
            &sub_u_tiers,
            &sub_m_tiers,
            &format!(
                "{}: Modality-Centered Joint UMAP ({})",
                root_name, sim_gap_suffix
            ),
            "UMAP 1",
            "UMAP 2",
            &p7,
        )?;
        written.push(p7);

        // 8. Modality-Centered Joint t-SNE
        let centered_tsne = fit_cosine_tsne_2d(&centered_joint, dim, 30.0, tsne_iters);
        let p8 = output_dir.join(format!("{}_tsne_joint_users_movies.png", root_name));
        render_joint_modality_scatter_png(
            &centered_tsne,
            n_u,
            &sub_u_tiers,
            &sub_m_tiers,
            &format!(
                "{}: Modality-Centered Joint t-SNE ({})",
                root_name, sim_gap_suffix
            ),
            "t-SNE 1",
            "t-SNE 2",
            &p8,
        )?;
        written.push(p8);

        Ok(written)
    }

    // -------------------------------------------------------------------------
    // Suite 10: Cross-Metric Analysis & Master Summary Rollups
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn compute_cross_metric_analysis(
        analysis_type: AnalysisType,
        num_candidates: usize,
        ranker_top_k: usize,
        reranker_top_k: Option<usize>,
        strat_reports: &BTreeMap<String, SuiteReport>,
        cov_reports: &BTreeMap<String, SuiteReport>,
        pop_reports: &BTreeMap<String, SuiteReport>,
        hub_reports: &BTreeMap<String, SuiteReport>,
        rank_agree_s12: Option<&SuiteReport>,
        rank_agree_s23: Option<&SuiteReport>,
        reranker_diag: Option<&SuiteReport>,
        csm_reports: Option<&BTreeMap<String, SuiteReport>>,
        csu_reports: Option<&BTreeMap<String, SuiteReport>>,
        hypersphere_reports: &BTreeMap<String, SuiteReport>,
        summary_dir: &Path,
    ) -> Result<Value, Box<dyn Error>> {
        let mut conclusions: Vec<String> = Vec::new();
        let ret_full_tag = format!("retrieval_ann_{}", num_candidates);
        let ret_cut_tag = format!("retrieval_ann_{}", ranker_top_k);
        let rnk_tag = format!("ranker_{}", ranker_top_k);

        // 1. Stage-1 Funnel Recall Ceiling & Recall Retention (@100 -> @20)
        if let Some(r_full) = strat_reports.get(&ret_full_tag) {
            let rec_full = r_full
                .metrics
                .get(&format!("recall_at_{}_mean", num_candidates))
                .copied()
                .unwrap_or(0.0);
            conclusions.push(format!(
                "STAGE-1 FUNNEL CEILING: Recall@{} = {:.2}% establishes the upper recall bound for downstream stages.",
                num_candidates,
                rec_full * 100.0
            ));
            if let Some(r_cut) = strat_reports.get(&ret_cut_tag) {
                let rec_cut = r_cut
                    .metrics
                    .get(&format!("recall_at_{}_mean", ranker_top_k))
                    .copied()
                    .unwrap_or(0.0);
                let retention = if rec_full > 1e-9 {
                    rec_cut / rec_full
                } else {
                    0.0
                };
                conclusions.push(format!(
                    "STAGE-1 FUNNEL RECALL RETENTION (@{} -> @{}): Retains {:.1}% of candidate pool recall ({:.2}% -> {:.2}%).",
                    num_candidates,
                    ranker_top_k,
                    retention * 100.0,
                    rec_full * 100.0,
                    rec_cut * 100.0
                ));
            }
        }

        // 2. Stage-2 NDCG@20 Lift, MRR@20 Surfacing Speed Lift & Stage-1->2 Churn-vs-Lift
        if analysis_type.includes_stage2() {
            if let (Some(ret_cut), Some(rnk)) =
                (strat_reports.get(&ret_cut_tag), strat_reports.get(&rnk_tag))
            {
                let ndcg_s1 = ret_cut
                    .metrics
                    .get(&format!("ndcg_at_{}_mean", ranker_top_k))
                    .copied()
                    .unwrap_or(0.0);
                let ndcg_s2 = rnk
                    .metrics
                    .get(&format!("ndcg_at_{}_mean", ranker_top_k))
                    .copied()
                    .unwrap_or(0.0);
                let ndcg_lift = ndcg_s2 - ndcg_s1;
                let mrr_s1 = ret_cut
                    .metrics
                    .get(&format!("mrr_at_{}_mean", ranker_top_k))
                    .copied()
                    .unwrap_or(0.0);
                let mrr_s2 = rnk
                    .metrics
                    .get(&format!("mrr_at_{}_mean", ranker_top_k))
                    .copied()
                    .unwrap_or(0.0);
                let mrr_lift = mrr_s2 - mrr_s1;
                let overlap = rank_agree_s12
                    .and_then(|r| r.metrics.get(&format!("mean_overlap_at_{}", ranker_top_k)))
                    .copied()
                    .unwrap_or(0.0);
                let rho = rank_agree_s12
                    .and_then(|r| r.metrics.get(&format!("mean_spearman_rho_at_{}", ranker_top_k)))
                    .copied()
                    .unwrap_or(0.0);
                if ndcg_lift > 0.005 {
                    conclusions.push(format!(
                        "STAGE-2 RANKER NDCG@{} LIFT CONFIRMED: GATv2 improves NDCG@{} by {:+.4} ({:.4} -> {:.4}).",
                        ranker_top_k, ranker_top_k, ndcg_lift, ndcg_s1, ndcg_s2
                    ));
                } else {
                    conclusions.push(format!(
                        "STAGE-2 RANKER NDCG@{} LIFT ALERT: GATv2 NDCG@{} delta is {:+.4} ({:.4} -> {:.4}).",
                        ranker_top_k, ranker_top_k, ndcg_lift, ndcg_s1, ndcg_s2
                    ));
                }
                conclusions.push(format!(
                    "STAGE-2 SURFACING SPEED (MRR@{} LIFT): GATv2 shifts MRR@{} by {:+.4} ({:.4} -> {:.4}).",
                    ranker_top_k, ranker_top_k, mrr_lift, mrr_s1, mrr_s2
                ));
                conclusions.push(format!(
                    "STAGE-1->2 CHURN-VS-LIFT (@{}): Overlap={:.1}%, Spearman rho={:.3} paired with ΔNDCG={:+.4}.",
                    ranker_top_k, overlap * 100.0, rho, ndcg_lift
                ));
            }
        }

        // 3. Popularity Bias / Gini vs. Geometric Hubness Root-Cause Diagnosis
        let primary_tag = if let Some(rr_k) = reranker_top_k {
            format!("reranker_{}", rr_k)
        } else if analysis_type.includes_stage2() {
            rnk_tag.clone()
        } else {
            ret_cut_tag.clone()
        };
        let primary_k = reranker_top_k.unwrap_or(ranker_top_k);
        let primary_gini = cov_reports
            .get(&primary_tag)
            .and_then(|c| {
                c.metrics
                    .get(&format!("gini_at_{}_full_{}", primary_k, primary_tag))
                    .copied()
            });
        let primary_pop_ratio = pop_reports
            .get(&primary_tag)
            .and_then(|p| {
                p.metrics
                    .get(&format!(
                        "log_pop_amplification_ratio_k_{}_{}",
                        primary_k, primary_tag
                    ))
                    .copied()
            });
        let primary_hub_skew = hub_reports
            .get(&primary_tag)
            .and_then(|h| {
                h.metrics
                    .get(&format!("hubness_skewness_k_{}_{}", primary_k, primary_tag))
                    .copied()
            });
        let primary_hub_corr = hub_reports
            .get(&primary_tag)
            .and_then(|h| {
                h.metrics
                    .get(&format!(
                        "hubness_centroid_corr_k_{}_{}",
                        primary_k, primary_tag
                    ))
                    .copied()
            });
        if let (Some(gini), Some(amp), Some(skew), Some(corr)) = (
            primary_gini,
            primary_pop_ratio,
            primary_hub_skew,
            primary_hub_corr,
        ) {
            let root_cause = if skew > 5.0 && corr > 0.50 {
                "GEOMETRIC HUBNESS ROOT CAUSE (universal attractors near user centroid drive concentration)"
            } else if gini > 0.80 && amp > 1.15 {
                "ORGANIC POPULARITY BIAS ROOT CAUSE (high Gini and log-pop amplification without severe centroid hub collapse)"
            } else {
                "BALANCED EXPOSURE & GEOMETRY (neither organic popularity echo chamber nor geometric hubness dominates)"
            };
            conclusions.push(format!(
                "EXPOSURE ROOT-CAUSE DIAGNOSIS [{}]: {} (Gini={:.3}, LogPop Ratio={:.2}x, Hubness Skew={:.2}, Centroid r={:.3}).",
                primary_tag, root_cause, gini, amp, skew, corr
            ));
        }

        // 4. Stage-3 Reranker NDCG/MRR Lift, Stage-2->3 Churn-vs-Lift & Query-Level Net Win Rate
        if let (Some(rr_k), Some(rr_diag)) = (reranker_top_k, reranker_diag) {
            let ro_dn = rr_diag
                .metrics
                .get(&format!("reranked_only_ndcg_delta_at_{}", rr_k))
                .copied()
                .unwrap_or(0.0);
            let ro_dm = rr_diag
                .metrics
                .get(&format!("reranked_only_mrr_delta_at_{}", rr_k))
                .copied()
                .unwrap_or(0.0);
            let net_win = rr_diag
                .metrics
                .get("reranked_only_net_win_rate_vs_s2")
                .copied()
                .unwrap_or(0.0);
            let overlap = rank_agree_s23
                .and_then(|r| r.metrics.get(&format!("mean_overlap_at_{}", rr_k)))
                .copied()
                .unwrap_or(0.0);
            let rho = rank_agree_s23
                .and_then(|r| r.metrics.get(&format!("mean_spearman_rho_at_{}", rr_k)))
                .copied()
                .unwrap_or(0.0);
            conclusions.push(format!(
                "STAGE-3 RERANKER LIFT & CHURN (@{}, Reranked-Only): ΔNDCG={:+.4}, ΔMRR={:+.4}, Net Win Rate={:+.1}%, Stage-2->3 overlap={:.1}%, Spearman rho={:.3}.",
                rr_k, ro_dn, ro_dm, net_win * 100.0, overlap * 100.0, rho
            ));
        }

        // 5. Cold-Start Retention, Stage-2/3 Cold-Start Lift & Item-vs-User Bottleneck Comparison
        let csm_ret_key = format!("{}_cold_start_movies", ret_full_tag);
        let csu_ret_key = format!("{}_cold_start_users", ret_full_tag);
        let mut csm_retention_opt = None;
        let mut csu_retention_opt = None;

        if let (Some(warm_full), Some(csm)) = (
            strat_reports.get(&ret_full_tag),
            csm_reports.and_then(|m| m.get(&csm_ret_key)),
        ) {
            let w_rec = warm_full
                .metrics
                .get(&format!("recall_at_{}_mean", num_candidates))
                .copied()
                .unwrap_or(0.0);
            let c_rec = csm
                .metrics
                .get(&format!("recall_at_{}_mean", num_candidates))
                .copied()
                .unwrap_or(0.0);
            let retention = if w_rec > 1e-9 { c_rec / w_rec } else { 0.0 };
            csm_retention_opt = Some(retention);
            let status = if retention >= 0.85 {
                "RESILIENT"
            } else {
                "SENSITIVE"
            };
            conclusions.push(format!(
                "COLD-START MOVIES RETENTION ({}): Recall@{} retains {:.1}% of warm baseline ({:.2}% vs {:.2}%).",
                status, num_candidates, retention * 100.0, c_rec * 100.0, w_rec * 100.0
            ));
        }

        if let (Some(warm_full), Some(csu)) = (
            strat_reports.get(&ret_full_tag),
            csu_reports.and_then(|m| m.get(&csu_ret_key)),
        ) {
            let w_rec = warm_full
                .metrics
                .get(&format!("recall_at_{}_mean", num_candidates))
                .copied()
                .unwrap_or(0.0);
            let c_rec = csu
                .metrics
                .get(&format!("recall_at_{}_mean", num_candidates))
                .copied()
                .unwrap_or(0.0);
            let retention = if w_rec > 1e-9 { c_rec / w_rec } else { 0.0 };
            csu_retention_opt = Some(retention);
            let status = if retention >= 0.65 {
                "STRONG DEMOGRAPHIC GENERALIZATION"
            } else {
                "HISTORY-DEPENDENT"
            };
            conclusions.push(format!(
                "COLD-START USERS RETENTION ({}): Recall@{} retains {:.1}% of warm baseline ({:.2}% vs {:.2}%).",
                status, num_candidates, retention * 100.0, c_rec * 100.0, w_rec * 100.0
            ));
        }

        if let (Some(m_ret), Some(u_ret)) = (csm_retention_opt, csu_retention_opt) {
            let bottleneck = if m_ret + 0.03 < u_ret {
                "ITEM COLD-START BOTTLENECK (new movies degrade more severely than zero-history users)"
            } else if u_ret + 0.03 < m_ret {
                "USER COLD-START BOTTLENECK (zero-history users degrade more severely than new movies)"
            } else {
                "BALANCED COLD-START RESILIENCE (similar retention across new movies and zero-history users)"
            };
            conclusions.push(format!(
                "COLD-START BOTTLENECK COMPARISON: {} (Movie Recall@{} retention={:.1}% vs User retention={:.1}%).",
                bottleneck,
                num_candidates,
                m_ret * 100.0,
                u_ret * 100.0
            ));
        }

        if analysis_type.includes_stage2() {
            let csm_s1_cut_key = format!("{}_cold_start_movies", ret_cut_tag);
            let csm_s2_key = format!("{}_cold_start_movies", rnk_tag);
            if let (Some(s1_c), Some(s2_c)) = (
                csm_reports.and_then(|m| m.get(&csm_s1_cut_key)),
                csm_reports.and_then(|m| m.get(&csm_s2_key)),
            ) {
                let n1 = s1_c
                    .metrics
                    .get(&format!("ndcg_at_{}_mean", ranker_top_k))
                    .copied()
                    .unwrap_or(0.0);
                let n2 = s2_c
                    .metrics
                    .get(&format!("ndcg_at_{}_mean", ranker_top_k))
                    .copied()
                    .unwrap_or(0.0);
                conclusions.push(format!(
                    "STAGE-2 COLD-START MOVIES LIFT (@{}): GATv2 shifts NDCG@{} by {:+.4} ({:.4} -> {:.4}).",
                    ranker_top_k, ranker_top_k, n2 - n1, n1, n2
                ));
            }
            let csu_s1_cut_key = format!("{}_cold_start_users", ret_cut_tag);
            let csu_s2_key = format!("{}_cold_start_users", rnk_tag);
            if let (Some(s1_c), Some(s2_c)) = (
                csu_reports.and_then(|m| m.get(&csu_s1_cut_key)),
                csu_reports.and_then(|m| m.get(&csu_s2_key)),
            ) {
                let n1 = s1_c
                    .metrics
                    .get(&format!("ndcg_at_{}_mean", ranker_top_k))
                    .copied()
                    .unwrap_or(0.0);
                let n2 = s2_c
                    .metrics
                    .get(&format!("ndcg_at_{}_mean", ranker_top_k))
                    .copied()
                    .unwrap_or(0.0);
                conclusions.push(format!(
                    "STAGE-2 COLD-START USERS LIFT (@{}): GATv2 shifts NDCG@{} by {:+.4} ({:.4} -> {:.4}).",
                    ranker_top_k, ranker_top_k, n2 - n1, n1, n2
                ));
            }
        }

        if let Some(rr_k) = reranker_top_k {
            let csm_s2_rr_key = format!("ranker_{}_cold_start_movies", rr_k);
            let csm_s3_rr_key = format!("reranker_{}_cold_start_movies", rr_k);
            if let (Some(s2_c), Some(s3_c)) = (
                csm_reports.and_then(|m| m.get(&csm_s2_rr_key)),
                csm_reports.and_then(|m| m.get(&csm_s3_rr_key)),
            ) {
                let n2 = s2_c
                    .metrics
                    .get(&format!("ndcg_at_{}_mean", rr_k))
                    .copied()
                    .unwrap_or(0.0);
                let n3 = s3_c
                    .metrics
                    .get(&format!("ndcg_at_{}_mean", rr_k))
                    .copied()
                    .unwrap_or(0.0);
                conclusions.push(format!(
                    "STAGE-3 COLD-START MOVIES LIFT (@{}): Qwen2.5 shifts NDCG@{} by {:+.4} ({:.4} -> {:.4}).",
                    rr_k, rr_k, n3 - n2, n2, n3
                ));
            }
        }

        // 6. Geometry-to-Exposure Synthesis
        let active_geo_key = if analysis_type.includes_stage2() {
            "gatv2"
        } else {
            "twotower"
        };
        if let Some(geo) = hypersphere_reports.get(active_geo_key) {
            let uni = geo.metrics.get("uniformity_global_item").copied().unwrap_or(0.0);
            let align = geo.metrics.get("alignment_global").copied().unwrap_or(0.0);
            let gini = primary_gini.unwrap_or(0.0);
            conclusions.push(format!(
                "GEOMETRY-TO-EXPOSURE LINK ({}): Item Uniformity={:.2}, Pos Alignment={:.2}, Primary Endpoint Gini={:.3}.",
                active_geo_key, uni, align, gini
            ));
        }

        // IMPORTANT: No top-level "metrics" key so `compare_summary_dirs` reads `cross_metric_conclusions` cleanly!
        let payload = json!({
            "analysis_type": analysis_type.as_str(),
            "cross_metric_conclusions": conclusions,
        });
        write_json_pretty(&summary_dir.join("cross_metric_analysis.json"), &payload)?;
        Ok(payload)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_master_summary_rollups(
        metadata: &AnalysisMetadata,
        data_shifts_json: &Value,
        strat_reports: &BTreeMap<String, SuiteReport>,
        cov_reports: &BTreeMap<String, SuiteReport>,
        pop_reports: &BTreeMap<String, SuiteReport>,
        div_reports: &BTreeMap<String, SuiteReport>,
        hub_reports: &BTreeMap<String, SuiteReport>,
        hypersphere_reports: &BTreeMap<String, SuiteReport>,
        csm_reports: &BTreeMap<String, SuiteReport>,
        csu_reports: &BTreeMap<String, SuiteReport>,
        twotower_diag_json: &Value,
        ctx_hub_report: Option<&SuiteReport>,
        rank_agree_s12: Option<&SuiteReport>,
        gatv2_fid_json: Option<&Value>,
        gatv2_fid_conclusions: Option<&BTreeMap<String, Vec<String>>>,
        reranker_diag: Option<&SuiteReport>,
        rank_agree_s23: Option<&SuiteReport>,
        cross_metric_val: &Value,
    ) -> Result<(BTreeMap<String, Value>, BTreeMap<String, Value>), Box<dyn Error>> {
        let meta_val = serde_json::to_value(metadata)?;
        let mut master_metrics: BTreeMap<String, Value> = BTreeMap::new();
        master_metrics.insert("analysis_metadata".to_string(), meta_val.clone());
        master_metrics.insert("data_shifts".to_string(), data_shifts_json.clone());
        master_metrics.insert("stratified_metrics".to_string(), serde_json::to_value(strat_reports)?);
        master_metrics.insert("coverage".to_string(), serde_json::to_value(cov_reports)?);
        master_metrics.insert("popularity_bias".to_string(), serde_json::to_value(pop_reports)?);
        master_metrics.insert("diversity_metrics".to_string(), serde_json::to_value(div_reports)?);
        master_metrics.insert("embedding_hubness".to_string(), serde_json::to_value(hub_reports)?);
        master_metrics.insert(
            "hypersphere_geometry".to_string(),
            serde_json::to_value(hypersphere_reports)?,
        );
        master_metrics.insert("cold_start_movies".to_string(), serde_json::to_value(csm_reports)?);
        master_metrics.insert("cold_start_users".to_string(), serde_json::to_value(csu_reports)?);
        master_metrics.insert(
            "twotower_embedding_diagnostics".to_string(),
            twotower_diag_json.clone(),
        );

        // Stage-2 active sections (flat metric maps for contextual_hubness & rank_agreement per contract)
        if let Some(ch) = ctx_hub_report {
            master_metrics.insert("contextual_hubness".to_string(), serde_json::to_value(&ch.metrics)?);
        }
        if let Some(ra) = rank_agree_s12 {
            master_metrics.insert("rank_agreement".to_string(), serde_json::to_value(&ra.metrics)?);
        }
        if let Some(gf) = gatv2_fid_json {
            master_metrics.insert("gatv2_spherical_fidelity".to_string(), gf.clone());
        }

        // Stage-3 active sections (flat metric maps per contract)
        if let Some(rr) = reranker_diag {
            master_metrics.insert("reranker_diagnostics".to_string(), serde_json::to_value(&rr.metrics)?);
        }
        if let Some(ra23) = rank_agree_s23 {
            master_metrics.insert(
                "reranker_rank_agreement".to_string(),
                serde_json::to_value(&ra23.metrics)?,
            );
        }

        let map_suite_conclusions = |reports: &BTreeMap<String, SuiteReport>| -> Value {
            let m: BTreeMap<&String, &Vec<String>> = reports
                .iter()
                .map(|(tag, rep)| (tag, &rep.automated_conclusions))
                .collect();
            json!(m)
        };

        let executive_summary: Vec<String> = cross_metric_val
            .get("cross_metric_conclusions")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        let data_shift_conclusions: Vec<String> = data_shifts_json
            .get("automated_conclusions")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        let mut master_conclusions: BTreeMap<String, Value> = BTreeMap::new();
        master_conclusions.insert("analysis_metadata".to_string(), meta_val);
        master_conclusions.insert("executive_summary".to_string(), json!(executive_summary));
        master_conclusions.insert("cross_metric_analysis".to_string(), json!(executive_summary));
        master_conclusions.insert("data_shifts".to_string(), json!(data_shift_conclusions));
        master_conclusions.insert(
            "stratified_metrics".to_string(),
            map_suite_conclusions(strat_reports),
        );
        master_conclusions.insert(
            "coverage_and_gini".to_string(),
            map_suite_conclusions(cov_reports),
        );
        master_conclusions.insert(
            "popularity_bias".to_string(),
            map_suite_conclusions(pop_reports),
        );
        master_conclusions.insert(
            "diversity_metrics".to_string(),
            map_suite_conclusions(div_reports),
        );
        master_conclusions.insert(
            "embedding_hubness".to_string(),
            map_suite_conclusions(hub_reports),
        );
        master_conclusions.insert(
            "hypersphere_geometry".to_string(),
            map_suite_conclusions(hypersphere_reports),
        );
        master_conclusions.insert(
            "cold_start_movies".to_string(),
            map_suite_conclusions(csm_reports),
        );
        master_conclusions.insert(
            "cold_start_users".to_string(),
            map_suite_conclusions(csu_reports),
        );
        if let Some(ch) = ctx_hub_report {
            master_conclusions.insert(
                "contextual_hubness".to_string(),
                json!(ch.automated_conclusions),
            );
        }
        if let Some(ra) = rank_agree_s12 {
            master_conclusions.insert(
                "rank_agreement_and_churn".to_string(),
                json!(ra.automated_conclusions),
            );
        }
        if let Some(gfc) = gatv2_fid_conclusions {
            master_conclusions.insert("gatv2_spherical_fidelity".to_string(), json!(gfc));
        }
        if let Some(rr) = reranker_diag {
            master_conclusions.insert(
                "reranker_diagnostics".to_string(),
                json!(rr.automated_conclusions),
            );
        }
        if let Some(ra23) = rank_agree_s23 {
            master_conclusions.insert(
                "reranker_rank_agreement_and_churn".to_string(),
                json!(ra23.automated_conclusions),
            );
        }

        Ok((master_metrics, master_conclusions))
    }

    fn write_master_summary_rollups(
        summary_dir: &Path,
        summary_metrics: &BTreeMap<String, Value>,
        summary_conclusions: &BTreeMap<String, Value>,
    ) -> Result<(), Box<dyn Error>> {
        write_json_pretty(&summary_dir.join("summary_metrics.json"), summary_metrics)?;
        write_json_pretty(
            &summary_dir.join("summary_conclusions.json"),
            summary_conclusions,
        )?;
        Ok(())
    }

    /// Deterministic production entrypoint for the full real-data post-training analysis.
    /// Do NOT rename this function or add `#[ignore]`.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_analysis() -> Result<(), Box<dyn Error>> {
        ensure_plotters_font_registered();
        let harness = TestHarness::new().await;
        let ctx = OfflineEvalContext::from_harness(&harness);

        let suffix = build_run_suffix(
            harness.analysis_type,
            harness.query_version_num,
            harness.ranker_version_num,
            harness.reranker_version_num,
        );
        let bin_dir = get_bin_dir().expect("Could not determine bin directory");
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

        let ranker_meta_choice = if harness.analysis_type.includes_stage2() {
            Some(VersionChoice::Version(harness.ranker_version_num))
        } else {
            None
        };
        let ranker_metadata = harness
            .orchestrator
            .get_or_fetch_ranker_metadata(ranker_meta_choice)
            .await
            .map_err(|e| format!("Failed to fetch ranker metadata: {}", e))?;

        let reranker_metadata = if harness.analysis_type.includes_stage3() {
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

        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;

        // Deterministic sorted unique test users + first test timestamps
        let (raw_user_ids, raw_timestamps) =
            get_unique_user_and_first_timestamp(ctx.pos_test_df.clone())?;
        let mut user_ts_pairs: Vec<(i32, i64)> = raw_user_ids
            .into_iter()
            .zip(raw_timestamps.into_iter())
            .collect();
        user_ts_pairs.sort_unstable_by_key(|&(uid, _)| uid);
        let user_ids: Vec<i32> = user_ts_pairs.iter().map(|&(u, _)| u).collect();
        let timestamps: Vec<i64> = user_ts_pairs.iter().map(|&(_, ts)| ts).collect();
        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
        let movie_tier_map = collect_tier_map(&ctx.movie_tiers_df, "movie_id", "movie_tier")?;

        // Single-pass Stage 1 (always)
        let s1 = run_stage1_warm(&harness, &user_ids, &timestamps, num_candidates).await?;

        // Single-pass Stage 2 (if active); collect ALL scored candidate contexts for spherical fidelity
        let s2 = if harness.analysis_type.includes_stage2() {
            let searcher = harness.orchestrator._get_searcher();
            let user_history = harness.orchestrator._get_user_history();
            Some(
                run_stage2_from_stage1(
                    &harness,
                    &s1,
                    &ranker_metadata,
                    &searcher,
                    &user_history,
                    true,
                )
                .await?,
            )
        } else {
            None
        };

        // Single-pass Stage 3 (if active)
        let s3 = if let (Some(s2_out), Some(rr_meta)) = (s2.as_ref(), reranker_metadata.as_ref()) {
            let cap = harness
                .reranker_max_users_override
                .resolve(&rr_meta.quantize_mode, false);
            let eval_indices =
                select_tier_stratified_prefix_indices(&s2_out.user_ids, &user_tier_map, cap);
            Some(
                run_stage3_from_stage2(
                    &harness,
                    s2_out,
                    &s1.timestamps,
                    &eval_indices,
                    &ranker_metadata,
                    rr_meta,
                )
                .await?,
            )
        } else {
            None
        };

        // Build all active apples-to-apples slates
        let s1_cut_ids = if ranker_top_k < num_candidates {
            Some(slice_top_k_from_flat(
                &s1.candidate_ids,
                s1.user_ids.len(),
                num_candidates,
                ranker_top_k,
            ))
        } else {
            None
        };
        let (s1_rr_ids, s2_rr_ids) =
            if let (Some(s2_out), Some(s3_out)) = (s2.as_ref(), s3.as_ref()) {
                let rr_k = s3_out.reranker_top_k;
                let s1_sub = gather_user_subset_flat(
                    &s1.candidate_ids,
                    &s3_out.eval_user_indices,
                    num_candidates,
                );
                let s2_sub = gather_user_subset_flat(
                    &s2_out.movie_ids,
                    &s3_out.eval_user_indices,
                    ranker_top_k,
                );
                (
                    Some(slice_top_k_from_flat(
                        &s1_sub,
                        s3_out.eval_user_ids.len(),
                        num_candidates,
                        rr_k,
                    )),
                    Some(slice_top_k_from_flat(
                        &s2_sub,
                        s3_out.eval_user_ids.len(),
                        ranker_top_k,
                        rr_k,
                    )),
                )
            } else {
                (None, None)
            };

        let mut slates: Vec<SlateView<'_>> = vec![SlateView {
            tag: format!("retrieval_ann_{}", num_candidates),
            k: num_candidates,
            user_ids: &s1.user_ids,
            movie_ids: &s1.candidate_ids,
        }];
        if let Some(ref cut_ids) = s1_cut_ids {
            slates.push(SlateView {
                tag: format!("retrieval_ann_{}", ranker_top_k),
                k: ranker_top_k,
                user_ids: &s1.user_ids,
                movie_ids: cut_ids,
            });
        }
        if let Some(ref s2_out) = s2 {
            slates.push(SlateView {
                tag: format!("ranker_{}", ranker_top_k),
                k: ranker_top_k,
                user_ids: &s2_out.user_ids,
                movie_ids: &s2_out.movie_ids,
            });
        }
        if let (Some(s3_out), Some(s1_r), Some(s2_r)) = (&s3, &s1_rr_ids, &s2_rr_ids) {
            let rr_k = s3_out.reranker_top_k;
            slates.push(SlateView {
                tag: format!("retrieval_ann_{}", rr_k),
                k: rr_k,
                user_ids: &s3_out.eval_user_ids,
                movie_ids: s1_r,
            });
            slates.push(SlateView {
                tag: format!("ranker_{}", rr_k),
                k: rr_k,
                user_ids: &s3_out.eval_user_ids,
                movie_ids: s2_r,
            });
            slates.push(SlateView {
                tag: format!("reranker_{}", rr_k),
                k: rr_k,
                user_ids: &s3_out.eval_user_ids,
                movie_ids: &s3_out.movie_ids,
            });
        }

        let evaluated_slates: Vec<EvaluatedSlateMeta> = slates
            .iter()
            .map(|s| EvaluatedSlateMeta {
                tag: s.tag.clone(),
                k: s.k,
                n_users: s.user_ids.len(),
            })
            .collect();
        let (n_users_reranked_eval, reranker_active_rate) = match s3.as_ref() {
            Some(s3_out) => {
                let n_eval = s3_out.eval_user_ids.len();
                let n_active = s3_out
                    .reranked_indicators
                    .iter()
                    .filter(|&&ind| ind == 1)
                    .count();
                let rate = if n_eval > 0 {
                    n_active as f64 / n_eval as f64
                } else {
                    0.0
                };
                (n_eval, rate)
            }
            None => (0, 0.0),
        };

        let metadata = AnalysisMetadata {
            analysis_type: harness.analysis_type.as_str().to_string(),
            query_version_num: harness.query_version_num,
            ranker_version_num: harness
                .analysis_type
                .includes_stage2()
                .then_some(harness.ranker_version_num),
            reranker_version_num: harness
                .analysis_type
                .includes_stage3()
                .then_some(harness.reranker_version_num),
            num_candidates,
            ranker_top_k: harness.analysis_type.includes_stage2().then_some(ranker_top_k),
            reranker_top_k: reranker_metadata.as_ref().map(|m| m.eval_top_k),
            reranker_quantize_mode: reranker_metadata.as_ref().map(|m| m.quantize_mode.clone()),
            n_users_total: user_ids.len(),
            n_users_reranked_eval,
            reranker_active_rate,
            evaluated_slates,
        };
        write_json_pretty(&summary_dir.join("analysis_metadata.json"), &metadata)?;

        // Suite 1: Data Shifts
        let data_shifts_json = compute_data_shifts(&ctx, &summary_dir)?;

        // Suites 2-6a across all active slates
        let mut strat_reports: BTreeMap<String, SuiteReport> = BTreeMap::new();
        let mut cov_reports: BTreeMap<String, SuiteReport> = BTreeMap::new();
        let mut pop_reports: BTreeMap<String, SuiteReport> = BTreeMap::new();
        let mut div_reports: BTreeMap<String, SuiteReport> = BTreeMap::new();
        let mut hub_reports: BTreeMap<String, SuiteReport> = BTreeMap::new();

        for slate in &slates {
            let strat_pq = parquet_dir.join(format!(
                "stratified_metrics_top_{}_{}.parquet",
                slate.k, slate.tag
            ));
            strat_reports.insert(
                slate.tag.clone(),
                evaluate_stratified_metrics(
                    &ctx.pos_test_df,
                    &ctx.movie_tiers_df,
                    &ctx.user_tiers_df,
                    ctx.num_catalog_movies,
                    slate,
                    &strat_pq,
                )?,
            );
            cov_reports.insert(
                slate.tag.clone(),
                evaluate_coverage_and_gini(
                    &ctx.movie_tiers_df,
                    &ctx.user_tiers_df,
                    slate,
                    &parquet_dir,
                    &summary_dir,
                )?,
            );
            pop_reports.insert(
                slate.tag.clone(),
                evaluate_popularity_bias(
                    &ctx.train_history_df,
                    &ctx.pos_train_df,
                    &ctx.pos_test_df,
                    &ctx.user_tiers_df,
                    slate,
                    &parquet_dir,
                )?,
            );
            div_reports.insert(
                slate.tag.clone(),
                evaluate_diversity_metrics(
                    &ctx.user_tiers_df,
                    &ctx.movie_catalog_embeddings,
                    ctx.tower_embed_len,
                    ctx.min_movie_id,
                    ctx.num_catalog_movies,
                    slate,
                    &parquet_dir,
                )?,
            );
            hub_reports.insert(
                slate.tag.clone(),
                evaluate_retrieval_hubness(
                    &ctx.movie_tiers_df,
                    &ctx.user_tiers_df,
                    &s1.user_ids,
                    &s1.user_embeddings,
                    &ctx.movie_catalog_embeddings,
                    ctx.tower_embed_len,
                    ctx.min_movie_id,
                    slate,
                    &parquet_dir,
                )?,
            );
        }

        write_json_pretty(&summary_dir.join("stratified_metrics.json"), &strat_reports)?;
        write_json_pretty(&summary_dir.join("coverage.json"), &cov_reports)?;
        write_json_pretty(&summary_dir.join("popularity_bias.json"), &pop_reports)?;
        write_json_pretty(&summary_dir.join("diversity_metrics.json"), &div_reports)?;
        write_json_pretty(&summary_dir.join("embedding_hubness.json"), &hub_reports)?;

        // Suite 6b & 7a (Stage 2)
        let ctx_hub_report = if let Some(ref s2_out) = s2 {
            Some(evaluate_contextual_hubness(
                &ctx.movie_tiers_df,
                &ctx.user_tiers_df,
                s2_out,
                &parquet_dir,
                &summary_dir,
            )?)
        } else {
            None
        };

        let rank_agree_s12 = if let Some(s2_out) = s2.as_ref() {
            let s1_ref = s1_cut_ids.as_deref().unwrap_or(&s1.candidate_ids);
            Some(evaluate_rank_agreement(
                &ctx.user_tiers_df,
                &s1.user_ids,
                s1_ref,
                &s2_out.movie_ids,
                ranker_top_k,
                &parquet_dir.join(format!("rank_agreement_k_{}.parquet", ranker_top_k)),
                &summary_dir.join(format!("rank_agreement_k_{}.json", ranker_top_k)),
                "Stage1->Stage2",
            )?)
        } else {
            None
        };

        // Suite 7a & 7b (Stage 3)
        let rank_agree_s23 = if let (Some(s2_r), Some(s3_out)) = (s2_rr_ids.as_ref(), s3.as_ref()) {
            let rr_k = s3_out.reranker_top_k;
            Some(evaluate_rank_agreement(
                &ctx.user_tiers_df,
                &s3_out.eval_user_ids,
                s2_r,
                &s3_out.movie_ids,
                rr_k,
                &parquet_dir.join(format!("rank_agreement_k_{}_reranker.parquet", rr_k)),
                &summary_dir.join(format!("rank_agreement_k_{}_reranker.json", rr_k)),
                "Stage2->Stage3",
            )?)
        } else {
            None
        };

        let reranker_diag = if let (Some(s2_out), Some(s3_out)) = (s2.as_ref(), s3.as_ref()) {
            Some(evaluate_reranker_diagnostics(
                &ctx.pos_test_df,
                &ctx.user_tiers_df,
                s2_out,
                s3_out,
                &parquet_dir,
                &summary_dir,
            )?)
        } else {
            None
        };

        // Suite 8: Cold-Start Movies & Cold-Start Users
        let csm_reports = run_cold_start_movies_simulation(
            &harness,
            &ctx,
            &s1,
            &ranker_metadata,
            reranker_metadata.as_deref(),
            &user_tier_map,
            &parquet_dir,
            &summary_dir,
        )
        .await?;

        let csu_reports = run_cold_start_users_simulation(
            &harness,
            &ctx,
            &ranker_metadata,
            reranker_metadata.as_deref(),
            &parquet_dir,
            &summary_dir,
        )
        .await?;

        // Suite 9: Hypersphere Geometry, Spherical Fidelity & 8 PNGs per active modality
        let mut hypersphere_reports: BTreeMap<String, SuiteReport> = BTreeMap::new();
        let catalog_movie_ids: Vec<i32> = (0..ctx.num_catalog_movies)
            .map(|i| (ctx.min_movie_id + i) as i32)
            .collect();

        // Always evaluate & render TwoTower embeddings (even in multi-stage runs per pta-runner-contract.md!)
        let tt_geo = evaluate_hypersphere_geometry(
            "twotower",
            &s1.user_ids,
            &s1.user_embeddings,
            &catalog_movie_ids,
            &ctx.movie_catalog_embeddings,
            ctx.tower_embed_len,
            &ctx.pos_test_df,
            &ctx.user_tiers_df,
            &ctx.movie_tiers_df,
            &parquet_dir,
        )?;
        hypersphere_reports.insert("twotower".to_string(), tt_geo);

        let tt_cross = compute_cross_modality_geometry(
            &s1.user_ids,
            &s1.user_embeddings,
            &catalog_movie_ids,
            &ctx.movie_catalog_embeddings,
            ctx.tower_embed_len,
        );
        let tt_diag_payload = json!({
            "cross_modality_geometry": tt_cross,
            "twotower_spherical_summary": {
                "n_users": s1.user_ids.len(),
                "n_movies": catalog_movie_ids.len(),
                "embed_dim": ctx.tower_embed_len,
            }
        });
        write_json_pretty(
            &summary_dir.join("twotower_embedding_diagnostics.json"),
            &tt_diag_payload,
        )?;

        let plots_dir = summary_dir.join("embedding_plots");
        let _ = generate_embedding_projection_plots(
            "tower_embed",
            &s1.user_ids,
            &s1.user_embeddings,
            &user_tier_map,
            &catalog_movie_ids,
            &ctx.movie_catalog_embeddings,
            &movie_tier_map,
            ctx.tower_embed_len,
            &tt_cross,
            &plots_dir,
            1500,
            150,
            200,
        )?;

        // When Stage 2 is active, also evaluate GATv2 Spherical Fidelity (using all scored candidate contexts),
        // Hypersphere Geometry & 8 PNGs
        let (gatv2_fid_json, gatv2_fid_conclusions) = if let Some(ref s2_out) = s2 {
            let (dedup_u_ids, dedup_u_embs, u_fid) = compute_spherical_fidelity_and_dedup(
                &s2_out.user_ids,
                &s2_out.user_reprs,
                s2_out.out_features,
                "GATv2 User",
            );
            let (cand_ctx_ids, cand_ctx_reprs) = if !s2_out.all_cand_ids.is_empty() {
                (s2_out.all_cand_ids.as_slice(), s2_out.all_cand_reprs.as_slice())
            } else {
                (s2_out.movie_ids.as_slice(), s2_out.cand_reprs.as_slice())
            };
            let (dedup_m_ids, dedup_m_embs, m_fid) = compute_spherical_fidelity_and_dedup(
                cand_ctx_ids,
                cand_ctx_reprs,
                s2_out.out_features,
                "GATv2 Movie",
            );
            let gatv2_cross = compute_cross_modality_geometry(
                &dedup_u_ids,
                &dedup_u_embs,
                &dedup_m_ids,
                &dedup_m_embs,
                s2_out.out_features,
            );
            let gatv2_fid_payload = build_gatv2_spherical_fidelity_json(&m_fid, &u_fid, &gatv2_cross);
            write_json_pretty(
                &summary_dir.join("gatv2_spherical_fidelity.json"),
                &gatv2_fid_payload,
            )?;

            let gatv2_geo = evaluate_hypersphere_geometry(
                "gatv2",
                &dedup_u_ids,
                &dedup_u_embs,
                &dedup_m_ids,
                &dedup_m_embs,
                s2_out.out_features,
                &ctx.pos_test_df,
                &ctx.user_tiers_df,
                &ctx.movie_tiers_df,
                &parquet_dir,
            )?;
            hypersphere_reports.insert("gatv2".to_string(), gatv2_geo);

            let _ = generate_embedding_projection_plots(
                "gatv2_embed",
                &dedup_u_ids,
                &dedup_u_embs,
                &user_tier_map,
                &dedup_m_ids,
                &dedup_m_embs,
                &movie_tier_map,
                s2_out.out_features,
                &gatv2_cross,
                &plots_dir,
                1500,
                150,
                200,
            )?;

            let mut fid_concl = BTreeMap::new();
            fid_concl.insert(
                "GATv2_spherical_fidelity_movie".to_string(),
                m_fid.automated_conclusions,
            );
            fid_concl.insert(
                "GATv2_spherical_fidelity_user".to_string(),
                u_fid.automated_conclusions,
            );
            (Some(gatv2_fid_payload), Some(fid_concl))
        } else {
            (None, None)
        };

        write_json_pretty(
            &summary_dir.join("hypersphere_geometry.json"),
            &hypersphere_reports,
        )?;

        // Suite 10: Cross-Metric Analysis & Master Rollups
        let cross_metric_val = compute_cross_metric_analysis(
            harness.analysis_type,
            num_candidates,
            ranker_top_k,
            reranker_metadata.as_ref().map(|m| m.eval_top_k),
            &strat_reports,
            &cov_reports,
            &pop_reports,
            &hub_reports,
            rank_agree_s12.as_ref(),
            rank_agree_s23.as_ref(),
            reranker_diag.as_ref(),
            Some(&csm_reports),
            Some(&csu_reports),
            &hypersphere_reports,
            &summary_dir,
        )?;

        let (master_metrics, master_conclusions) = build_master_summary_rollups(
            &metadata,
            &data_shifts_json,
            &strat_reports,
            &cov_reports,
            &pop_reports,
            &div_reports,
            &hub_reports,
            &hypersphere_reports,
            &csm_reports,
            &csu_reports,
            &tt_diag_payload,
            ctx_hub_report.as_ref(),
            rank_agree_s12.as_ref(),
            gatv2_fid_json.as_ref(),
            gatv2_fid_conclusions.as_ref(),
            reranker_diag.as_ref(),
            rank_agree_s23.as_ref(),
            &cross_metric_val,
        )?;

        write_master_summary_rollups(&summary_dir, &master_metrics, &master_conclusions)?;

        println!("{}", format_output_location_banner(&summary_dir, &parquet_dir));
        Ok(())
    }

    #[cfg(test)]
    mod unit_tests {
        use super::*;

        #[test]
        fn test_analysis_type_parse_cli_valid_aliases_and_case_insensitivity() {
            for raw in ["Stage1", "stage1", "S1", "1", " s1 "] {
                assert_eq!(
                    AnalysisType::parse_cli(raw),
                    Ok(AnalysisType::Stage1),
                    "expected Stage1 for alias '{}'",
                    raw
                );
            }
            for raw in ["Stage1Stage2", "stage1_stage2", "s12", "12", "2"] {
                assert_eq!(
                    AnalysisType::parse_cli(raw),
                    Ok(AnalysisType::Stage1Stage2),
                    "expected Stage1Stage2 for alias '{}'",
                    raw
                );
            }
            for raw in ["Stage1Stage2Stage3", "stage1_stage2_stage3", "S123", "123", "3"] {
                assert_eq!(
                    AnalysisType::parse_cli(raw),
                    Ok(AnalysisType::Stage1Stage2Stage3),
                    "expected Stage1Stage2Stage3 for alias '{}'",
                    raw
                );
            }
        }

        #[test]
        fn test_analysis_type_parse_cli_invalid_input_returns_error() {
            let err = AnalysisType::parse_cli("stage4")
                .expect_err("expected error for unsupported stage alias 'stage4'");
            assert!(
                err.contains("Invalid PTA_STAGE"),
                "expected actionable error message, got: {}",
                err
            );
        }

        #[test]
        fn test_build_run_suffix_matches_funnel_depth() {
            assert_eq!(build_run_suffix(AnalysisType::Stage1, 2, 5, 9), "q02");
            assert_eq!(
                build_run_suffix(AnalysisType::Stage1Stage2, 2, 5, 9),
                "q02_r05"
            );
            assert_eq!(
                build_run_suffix(AnalysisType::Stage1Stage2Stage3, 2, 5, 9),
                "q02_r05_rr09"
            );
        }

        #[test]
        fn test_default_reranker_user_cap_quantize_modes() {
            assert_eq!(default_reranker_user_cap("smoothquant_w8a8", false), Some(250));
            assert_eq!(default_reranker_user_cap("smoothquant_w8a8", true), Some(150));
            assert_eq!(default_reranker_user_cap("fp32", false), Some(1000));
            assert_eq!(default_reranker_user_cap("fp32", true), Some(400));
            assert_eq!(default_reranker_user_cap("awq_w4a16", false), None);
            assert_eq!(default_reranker_user_cap("awq_w4a16", true), Some(1000));
            // Conservative fail-safe default for unknown/unrecognized quantize modes
            assert_eq!(default_reranker_user_cap("unknown_quant", false), Some(250));
            assert_eq!(default_reranker_user_cap("unknown_quant", true), Some(150));
        }

        #[test]
        fn test_user_cap_override_cli_all_overrides_quantize_mode_default() {
            assert_eq!(UserCapOverride::parse_cli(""), Ok(UserCapOverride::Default));
            assert_eq!(UserCapOverride::parse_cli("all"), Ok(UserCapOverride::Uncapped));
            assert_eq!(UserCapOverride::parse_cli("NONE"), Ok(UserCapOverride::Uncapped));
            assert_eq!(UserCapOverride::parse_cli("75"), Ok(UserCapOverride::Cap(75)));
            assert!(UserCapOverride::parse_cli("invalid_num").is_err());

            // Default respects quantize-mode default cap
            assert_eq!(
                UserCapOverride::Default.resolve("smoothquant_w8a8", false),
                Some(250)
            );
            assert_eq!(
                UserCapOverride::Default.resolve("smoothquant_w8a8", true),
                Some(150)
            );
            // Explicit "all"/"none" MUST override quantize-mode caps to None (evaluate all users)
            assert_eq!(
                UserCapOverride::Uncapped.resolve("smoothquant_w8a8", false),
                None
            );
            assert_eq!(
                UserCapOverride::Uncapped.resolve("smoothquant_w8a8", true),
                None
            );
            assert_eq!(UserCapOverride::Uncapped.resolve("unknown_mode", false), None);
            // Explicit Cap(N) always overrides to Some(N)
            assert_eq!(UserCapOverride::Cap(42).resolve("awq_w4a16", false), Some(42));
        }

        #[test]
        fn test_resolve_reranker_batch_size_respects_override_and_min_one() {
            assert_eq!(resolve_reranker_batch_size(None, 8), 8);
            assert_eq!(resolve_reranker_batch_size(Some(4), 8), 4);
            assert_eq!(resolve_reranker_batch_size(Some(0), 8), 1);
            assert_eq!(resolve_reranker_batch_size(None, 0), 1);
        }

        #[test]
        fn test_tier_stratified_prefix_subsampling_is_strict_prefix_and_proportional() {
            // Skewed population: 100 users = 10% Tier 0, 30% Tier 1, 60% Tier 2
            let user_ids: Vec<i32> = (1..=100).collect();
            let mut tiers = FxHashMap::default();
            for &uid in &user_ids {
                let t = if uid <= 10 {
                    0
                } else if uid <= 40 {
                    1
                } else {
                    2
                };
                tiers.insert(uid, t);
            }

            let sub10 = select_tier_stratified_prefix_indices(&user_ids, &tiers, Some(10));
            let sub25 = select_tier_stratified_prefix_indices(&user_ids, &tiers, Some(25));
            let sub10_repeat = select_tier_stratified_prefix_indices(&user_ids, &tiers, Some(10));

            assert_eq!(sub10, sub10_repeat, "subsampling must be deterministic");
            assert_eq!(sub10.len(), 10);
            assert_eq!(sub25.len(), 25);

            // Strict prefix property: sub(10) == sub(25)[..10]
            assert_eq!(
                sub10.as_slice(),
                &sub25[..10],
                "smaller cap must be an exact prefix of larger cap"
            );

            // Proportional quota check at cap=10: exact [1, 3, 6]
            let mut counts_10 = [0usize; 3];
            for &idx in &sub10 {
                counts_10[tiers[&user_ids[idx]] as usize] += 1;
            }
            assert_eq!(
                counts_10,
                [1, 3, 6],
                "expected proportional [1, 3, 6] allocation for 10/30/60 population at cap=10"
            );

            // Proportional quota check at cap=25: within <= 1 of [2.5, 7.5, 15.0]
            let mut counts_25 = [0usize; 3];
            for &idx in &sub25 {
                counts_25[tiers[&user_ids[idx]] as usize] += 1;
            }
            let expected_25 = [2.5_f64, 7.5, 15.0];
            for t in 0..3 {
                assert!(
                    ((counts_25[t] as f64) - expected_25[t]).abs() <= 1.0 + 1e-9,
                    "tier {} count {} deviates by > 1 from proportional target {}",
                    t,
                    counts_25[t],
                    expected_25[t]
                );
            }
        }

        #[test]
        fn test_slice_top_k_from_flat_extracts_prefix_per_user() {
            let flat = vec![10, 11, 12, 13, 20, 21, 22, 23];
            let sliced = slice_top_k_from_flat(&flat, 2, 4, 2);
            assert_eq!(sliced, vec![10, 11, 20, 21]);
        }

        #[test]
        fn test_dbc_invariants_valid_inputs_pass() {
            assert_finite_in_range("metric", 0.5, 0.0, 1.0);
            let curve: Vec<f64> = (1..=100).map(|i| i as f64 / 100.0).collect();
            assert_lorenz_monotone(&curve);
            assert_left_join_cardinality(10, 10, "unit_test");
            assert_stage3_cutoff_compatible(20, 20);
        }

        #[test]
        #[should_panic(expected = "ranker_metadata.top_k")]
        fn test_dbc_stage3_cutoff_mismatch_panics() {
            assert_stage3_cutoff_compatible(20, 15);
        }

        #[test]
        fn test_format_output_location_banner_includes_both_paths() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let summary_dir = tmp.path().join("post_training_analysis_q01");
            let parquet_dir = tmp.path().join("parquet_metrics_q01");
            fs::create_dir_all(&summary_dir).expect("create summary_dir");
            fs::create_dir_all(&parquet_dir).expect("create parquet_dir");

            let banner = format_output_location_banner(&summary_dir, &parquet_dir);
            let canon_summary = fs::canonicalize(&summary_dir).unwrap();
            let canon_parquet = fs::canonicalize(&parquet_dir).unwrap();

            assert!(
                banner.contains(&canon_summary.display().to_string()),
                "banner missing summary_dir: {}",
                banner
            );
            assert!(
                banner.contains(&canon_parquet.display().to_string()),
                "banner missing parquet_dir: {}",
                banner
            );
        }

        // ---------------------------------------------------------------------
        // Slice 2 Synthetic Unit Tests (Closed-Form, Metamorphic & Disk Read-Back)
        // ---------------------------------------------------------------------

        #[test]
        fn test_calc_emd_3_closed_form_extremes_and_symmetry() {
            let head_only = [1.0, 0.0, 0.0];
            let tail_only = [0.0, 0.0, 1.0];
            let mid_only = [0.0, 1.0, 0.0];

            assert!((calc_emd_3(&head_only, &head_only) - 0.0).abs() < 1e-12);
            assert!((calc_emd_3(&head_only, &tail_only) - 1.0).abs() < 1e-12);
            assert!((calc_emd_3(&head_only, &mid_only) - 0.5).abs() < 1e-12);
            assert!(
                (calc_emd_3(&head_only, &mid_only) - calc_emd_3(&mid_only, &head_only)).abs()
                    < 1e-12
            );
        }

        #[test]
        fn test_compute_data_shifts_writes_expected_emds_and_covariate_shift_flag() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let movie_tiers = df![
                "movie_id" => [101i32, 102, 103],
                "movie_tier" => [0i32, 1, 2],
            ]
            .unwrap()
            .lazy();
            let user_tiers = df![
                "user_id" => [1i32, 2, 3],
                "user_tier" => [0i32, 1, 2],
            ]
            .unwrap()
            .lazy();

            // Pure Covariate Shift: P(Y=1|X) is identical (50% in tier 0 and 50% in tier 2)
            // across Train, Val, and Test, while P(X) shifts from [0.8, 0.0, 0.2] to [0.2, 0.0, 0.8].
            let full_train = df![
                "user_id" => [1i32, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                "movie_id" => [101i32, 101, 101, 101, 101, 101, 101, 101, 103, 103],
                "rating" => [5i32, 5, 5, 5, 1, 1, 1, 1, 5, 1],
                "timestamp" => [1i64, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            ]
            .unwrap()
            .lazy();
            let pos_train = df![
                "user_id" => [1i32, 1, 1, 1, 1],
                "movie_id" => [101i32, 101, 101, 101, 103],
                "rating" => [5i32, 5, 5, 5, 5],
                "timestamp" => [1i64, 2, 3, 4, 9],
            ]
            .unwrap()
            .lazy();

            let full_val = full_train.clone();
            let pos_val = pos_train.clone();

            let full_test = df![
                "user_id" => [1i32, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                "movie_id" => [101i32, 101, 103, 103, 103, 103, 103, 103, 103, 103],
                "rating" => [5i32, 1, 5, 5, 5, 5, 1, 1, 1, 1],
                "timestamp" => [11i64, 12, 13, 14, 15, 16, 17, 18, 19, 20],
            ]
            .unwrap()
            .lazy();
            let pos_test = df![
                "user_id" => [1i32, 1, 1, 1, 1],
                "movie_id" => [101i32, 103, 103, 103, 103],
                "rating" => [5i32, 5, 5, 5, 5],
                "timestamp" => [11i64, 13, 14, 15, 16],
            ]
            .unwrap()
            .lazy();

            let ctx = OfflineEvalContext {
                train_history_df: full_train.clone(),
                pos_train_df: pos_train,
                full_train_df: full_train,
                pos_val_df: pos_val,
                full_val_df: full_val,
                pos_test_df: pos_test,
                full_test_df: full_test,
                has_full_test_split: true,
                movie_tiers_df: movie_tiers,
                user_tiers_df: user_tiers,
                num_catalog_users: 3,
                num_catalog_movies: 3,
                tower_embed_len: 2,
                ranker_embed_len: 2,
                movie_catalog_embeddings: Arc::new(vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0]),
                min_movie_id: 101,
            };

            let _ = compute_data_shifts(&ctx, tmp.path()).expect("compute_data_shifts");

            // Read back persisted JSON artifact from disk and assert consumer keys + covariate shift flag
            let json_path = tmp.path().join("data_shifts.json");
            let parsed: Value =
                serde_json::from_reader(File::open(&json_path).expect("open data_shifts.json"))
                    .expect("parse data_shifts.json");

            assert!(
                (parsed["P_X_emd_train_to_test"].as_f64().unwrap() - 0.6).abs() < 1e-12,
                "expected P(X) train->test EMD = 0.6, got {:?}",
                parsed["P_X_emd_train_to_test"]
            );
            assert!(
                parsed["P_Y|X_emd_train_to_test"].as_f64().unwrap() < 1e-12,
                "expected P(Y|X) train->test EMD = 0.0, got {:?}",
                parsed["P_Y|X_emd_train_to_test"]
            );
            assert!(
                (parsed["movie_tier_emd_train_to_test"].as_f64().unwrap() - 0.6).abs() < 1e-12
            );
            assert!(
                parsed["user_tier_emd_train_to_test"].as_f64().unwrap() < 1e-12,
                "expected user_tier_emd_train_to_test == 0.0, got {:?}",
                parsed["user_tier_emd_train_to_test"]
            );
            assert!((parsed["P_Y_train"].as_f64().unwrap() - 0.5).abs() < 1e-12);
            let conclusions = parsed["automated_conclusions"].as_array().unwrap();
            assert!(
                conclusions
                    .iter()
                    .any(|v| v.as_str().unwrap_or("") == "Covariate shift between Train and Test splits."),
                "expected Covariate shift conclusion, got: {:?}",
                conclusions
            );
        }

        #[test]
        fn test_evaluate_stratified_metrics_closed_form_ndcg_mrr_and_null_masked_movie_tiers() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let movie_tiers = df![
                "movie_id" => [10i32, 20, 30, 40],
                "movie_tier" => [0i32, 1, 2, 0],
            ]
            .unwrap()
            .lazy();
            let user_tiers = df![
                "user_id" => [1i32, 2],
                "user_tier" => [0i32, 2],
            ]
            .unwrap()
            .lazy();
            // User 1 has 1 positive in tier 0 (movie 10), NO positives in tier 1 or 2.
            // User 2 has 1 positive in tier 2 (movie 30), NO positives in tier 0 or 1.
            let pos_test = df![
                "user_id" => [1i32, 2],
                "movie_id" => [10i32, 30],
                "rating" => [5i32, 5],
                "timestamp" => [100i64, 200],
            ]
            .unwrap()
            .lazy();

            // User 1 slate (k=2): [10, 40] -> hit at rank 1 -> Recall=1.0, Prec=0.5, NDCG=1.0, MRR=1.0
            // User 2 slate (k=2): [40, 30] -> hit at rank 2 -> Recall=1.0, Prec=0.5, NDCG=1/log2(3), MRR=0.5
            let user_ids = vec![1i32, 2];
            let movie_ids = vec![10i32, 40, 40, 30];
            let slate = SlateView {
                tag: "ranker_2".to_string(),
                k: 2,
                user_ids: &user_ids,
                movie_ids: &movie_ids,
            };
            let pq_path = tmp.path().join("stratified_metrics_top_2_ranker_2.parquet");

            let report = evaluate_stratified_metrics(
                &pos_test,
                &movie_tiers,
                &user_tiers,
                4,
                &slate,
                &pq_path,
            )
            .expect("evaluate_stratified_metrics");

            let expected_ndcg_u2 = 1.0 / 3.0_f64.log2();
            let expected_ndcg_mean = 0.5 * (1.0 + expected_ndcg_u2);
            let expected_mrr_mean = 0.75; // mean(1.0, 0.5)

            assert!((report.metrics["recall_at_2_mean"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["precision_at_2_mean"] - 0.5).abs() < 1e-12);
            assert!((report.metrics["ndcg_at_2_mean"] - expected_ndcg_mean).abs() < 1e-12);
            assert!((report.metrics["mrr_at_2_mean"] - expected_mrr_mean).abs() < 1e-12);
            assert!((report.metrics["recall_at_2_mean_random"] - 0.5).abs() < 1e-12);

            // Movie-tier null-masking: Tier 0 mean computed ONLY over User 1 (1.0), NOT diluted to 0.5!
            assert!((report.metrics["n_samples_movie_tier_0"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["n_samples_movie_tier_1"] - 0.0).abs() < 1e-12);
            assert!((report.metrics["n_samples_movie_tier_2"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["recall_at_2_mean_movie_tier_0"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["ndcg_at_2_mean_movie_tier_2"] - expected_ndcg_u2).abs() < 1e-12);

            // MRR > 0.50 conclusion must be emitted
            assert!(
                report
                    .automated_conclusions
                    .iter()
                    .any(|c| c.contains("STRONG TOP-RANK SURFACING (MRR)")),
                "expected STRONG TOP-RANK SURFACING (MRR) conclusion"
            );

            // Read back Parquet from disk and assert required consumer columns & null masking
            let pq_df = ParquetReader::new(File::open(&pq_path).unwrap())
                .finish()
                .expect("read stratified parquet");
            for req_col in [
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
                    pq_df.schema().contains(req_col),
                    "missing required consumer column '{}'",
                    req_col
                );
            }
            assert_eq!(pq_df.column("recall_tier_0").unwrap().null_count(), 1);
            assert_eq!(pq_df.column("recall_tier_1").unwrap().null_count(), 2);
            assert_eq!(pq_df.column("recall_tier_2").unwrap().null_count(), 1);
        }

        #[test]
        fn test_evaluate_stratified_metrics_user_row_order_invariance() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let movie_tiers = df!["movie_id" => [10i32, 20, 30], "movie_tier" => [0i32, 1, 2]]
                .unwrap()
                .lazy();
            let user_tiers = df!["user_id" => [1i32, 2], "user_tier" => [0i32, 2]]
                .unwrap()
                .lazy();
            let pos_test = df![
                "user_id" => [1i32, 2],
                "movie_id" => [10i32, 30],
                "rating" => [5i32, 5],
                "timestamp" => [100i64, 200],
            ]
            .unwrap()
            .lazy();

            let u_a = vec![1i32, 2];
            let m_a = vec![10i32, 20, 20, 30];
            let slate_a = SlateView {
                tag: "s_a".to_string(),
                k: 2,
                user_ids: &u_a,
                movie_ids: &m_a,
            };
            let rep_a = evaluate_stratified_metrics(
                &pos_test,
                &movie_tiers,
                &user_tiers,
                3,
                &slate_a,
                &tmp.path().join("a.parquet"),
            )
            .unwrap();

            let u_b = vec![2i32, 1];
            let m_b = vec![20i32, 30, 10, 20];
            let slate_b = SlateView {
                tag: "s_b".to_string(),
                k: 2,
                user_ids: &u_b,
                movie_ids: &m_b,
            };
            let rep_b = evaluate_stratified_metrics(
                &pos_test,
                &movie_tiers,
                &user_tiers,
                3,
                &slate_b,
                &tmp.path().join("b.parquet"),
            )
            .unwrap();

            assert!((rep_a.metrics["ndcg_at_2_mean"] - rep_b.metrics["ndcg_at_2_mean"]).abs() < 1e-12);
            assert!((rep_a.metrics["mrr_at_2_mean"] - rep_b.metrics["mrr_at_2_mean"]).abs() < 1e-12);
        }

        #[test]
        fn test_calculate_unbiased_gini_exact_uniform_and_monopoly_bounds() {
            assert!((calculate_unbiased_gini(&[5, 5, 5, 5]) - 0.0).abs() < 1e-12);
            assert!((calculate_unbiased_gini(&[0, 0, 0, 10]) - 1.0).abs() < 1e-12);
            assert!((calculate_unbiased_gini(&[0, 0, 0]) - 0.0).abs() < 1e-12);
        }

        #[test]
        fn test_evaluate_coverage_and_gini_writes_parquet_lorenz_json_and_png() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let summary_dir = tmp.path().join("summary");
            let parquet_dir = tmp.path().join("parquet");

            // 10 catalog movies across 3 tiers; every user gets only movie 101 -> exact monopoly Gini = 1.0
            let movie_tiers = df![
                "movie_id" => [101i32, 102, 103, 104, 105, 106, 107, 108, 109, 110],
                "movie_tier" => [0i32, 0, 0, 1, 1, 1, 2, 2, 2, 2],
            ]
            .unwrap()
            .lazy();
            let user_tiers = df![
                "user_id" => [1i32, 2, 3],
                "user_tier" => [0i32, 1, 2],
            ]
            .unwrap()
            .lazy();
            let user_ids = vec![1i32, 2, 3];
            let movie_ids = vec![101i32, 101, 101];
            let slate = SlateView {
                tag: "ranker_1".to_string(),
                k: 1,
                user_ids: &user_ids,
                movie_ids: &movie_ids,
            };

            let report = evaluate_coverage_and_gini(
                &movie_tiers,
                &user_tiers,
                &slate,
                &parquet_dir,
                &summary_dir,
            )
            .expect("evaluate_coverage_and_gini");

            assert!((report.metrics["coverage_at_1_full_ranker_1"] - 0.1).abs() < 1e-12);
            assert!((report.metrics["gini_at_1_full_ranker_1"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["uniformity_entropy_at_1_full_ranker_1"] - 0.0).abs() < 1e-12);
            assert!((report.metrics["effective_catalog_size_at_1_full_ranker_1"] - 1.0).abs() < 1e-12);

            // Read back Lorenz JSON and verify bottom_80_share / top_10_share derived directly from lorenz_100
            let lorenz_path = summary_dir.join("lorenz_curve_top_1_ranker_1.json");
            let lorenz_100: Vec<f64> =
                serde_json::from_reader(File::open(&lorenz_path).unwrap()).unwrap();
            assert_eq!(lorenz_100.len(), 100);
            assert!(
                (report.metrics["lorenz_at_1_bottom_80_share_ranker_1"] - lorenz_100[79]).abs()
                    < 1e-12
            );
            assert!(
                (report.metrics["lorenz_at_1_top_10_share_ranker_1"] - (1.0 - lorenz_100[89]))
                    .abs()
                    < 1e-12
            );
            assert!((report.metrics["lorenz_at_1_top_10_share_ranker_1"] - 1.0).abs() < 1e-12);

            // Verify Lorenz PNG exists and is non-empty
            let png_path = summary_dir
                .join("coverage_plots")
                .join("lorenz_curve_top_1_ranker_1.png");
            assert!(
                fs::metadata(&png_path).unwrap().len() > 1000,
                "expected rendered Lorenz PNG > 1KB"
            );

            // Read back item_frequencies Parquet and verify consumer columns & full catalog height
            let pq_path = parquet_dir.join("item_frequencies_top_1_ranker_1.parquet");
            let pq_df = ParquetReader::new(File::open(&pq_path).unwrap())
                .finish()
                .unwrap();
            assert_eq!(pq_df.height(), 10);
            for c in ["movie_id", "movie_tier", "retrieval_count"] {
                assert!(pq_df.schema().contains(c), "missing column '{}'", c);
            }
        }

        #[test]
        fn test_evaluate_popularity_bias_closed_form_raw_and_log_amplification_and_parquet_schema() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            // Movie 10 has 7 positive train ratings -> log2(1 + 7) = 3.0, raw_pop = 7
            // Movie 20 has 1 positive train rating  -> log2(1 + 1) = 1.0, raw_pop = 1
            let pos_train = df![
                "user_id" => [1i32, 2, 3, 4, 5, 6, 7, 1],
                "movie_id" => [10i32, 10, 10, 10, 10, 10, 10, 20],
                "rating" => [5i32, 5, 5, 5, 5, 5, 5, 5],
                "timestamp" => [1i64, 2, 3, 4, 5, 6, 7, 8],
            ]
            .unwrap()
            .lazy();
            let train_history = pos_train.clone();
            // User 1's held-out test positive is niche Movie 20 (log_pop = 1.0)
            let pos_test = df![
                "user_id" => [1i32],
                "movie_id" => [20i32],
                "rating" => [5i32],
                "timestamp" => [99i64],
            ]
            .unwrap()
            .lazy();
            let user_tiers = df!["user_id" => [1i32], "user_tier" => [0i32]]
                .unwrap()
                .lazy();

            // Model retrieves blockbuster Movie 10 (log_pop = 3.0, raw_pop = 7.0)
            // User 1 history movies are [10, 20] -> hist_mean_pop = (7 + 1) / 2 = 4.0 -> pop_bias_delta = 3.0
            let user_ids = vec![1i32];
            let movie_ids = vec![10i32];
            let slate = SlateView {
                tag: "ranker_1".to_string(),
                k: 1,
                user_ids: &user_ids,
                movie_ids: &movie_ids,
            };

            let report = evaluate_popularity_bias(
                &train_history,
                &pos_train,
                &pos_test,
                &user_tiers,
                &slate,
                tmp.path(),
            )
            .expect("evaluate_popularity_bias");

            assert!((report.metrics["pop_bias_rec_mean_k_1_ranker_1"] - 7.0).abs() < 1e-12);
            assert!((report.metrics["pop_bias_hist_mean_ranker_1"] - 4.0).abs() < 1e-12);
            assert!((report.metrics["pop_bias_delta_mean_k_1_ranker_1"] - 3.0).abs() < 1e-12);
            assert!((report.metrics["abs_pop_bias_delta_mean_k_1_ranker_1"] - 3.0).abs() < 1e-12);
            assert!((report.metrics["mean_retrieved_log_pop_k_1_ranker_1"] - 3.0).abs() < 1e-12);
            assert!((report.metrics["mean_ground_truth_log_pop_ranker_1"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["delta_log_pop_mean_k_1_ranker_1"] - 2.0).abs() < 1e-12);
            assert!((report.metrics["log_pop_amplification_ratio_k_1_ranker_1"] - 3.0).abs() < 1e-12);
            // Verify per-user_tier contract keys (User 1 is in tier 0)
            assert!((report.metrics["pop_bias_rec_mean_k_1_user_tier_0_ranker_1"] - 7.0).abs() < 1e-12);
            assert!((report.metrics["pop_bias_hist_mean_user_tier_0_ranker_1"] - 4.0).abs() < 1e-12);
            assert!((report.metrics["pop_bias_delta_mean_k_1_user_tier_0_ranker_1"] - 3.0).abs() < 1e-12);
            assert!((report.metrics["mean_retrieved_log_pop_k_1_user_tier_0_ranker_1"] - 3.0).abs() < 1e-12);
            assert!((report.metrics["mean_ground_truth_log_pop_user_tier_0_ranker_1"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["delta_log_pop_mean_k_1_user_tier_0_ranker_1"] - 2.0).abs() < 1e-12);
            assert!((report.metrics["delta_log_pop_std_k_1_user_tier_0_ranker_1"] - 0.0).abs() < 1e-12);
            assert!(
                (report.metrics["log_pop_amplification_ratio_k_1_user_tier_0_ranker_1"] - 3.0).abs()
                    < 1e-12
            );
            assert!(report
                .automated_conclusions
                .iter()
                .any(|c| c.contains("HIGH POPULARITY BIAS")));

            // Read back Parquet from disk and assert required consumer columns
            let pq_path = tmp.path().join("popularity_bias_k_1_ranker_1.parquet");
            let pq_df = ParquetReader::new(File::open(&pq_path).unwrap())
                .finish()
                .unwrap();
            for c in [
                "user_id",
                "user_tier",
                "hist_mean_pop",
                "rec_mean_pop",
                "pop_bias_delta",
                "retrieved_log_pop",
                "ground_truth_log_pop",
                "delta_log_pop",
            ] {
                assert!(pq_df.schema().contains(c), "missing column '{}'", c);
            }
        }

        #[test]
        fn test_evaluate_diversity_metrics_closed_form_iud_and_ild_and_parquet_schema() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            // 4 orthonormal basis vectors in R^4 -> every distinct pair has cosine distance = 1.0
            let catalog_embs: Vec<f32> = vec![
                1.0, 0.0, 0.0, 0.0, // movie 101
                0.0, 1.0, 0.0, 0.0, // movie 102
                0.0, 0.0, 1.0, 0.0, // movie 103
                0.0, 0.0, 0.0, 1.0, // movie 104
            ];
            let user_tiers = df!["user_id" => [1i32, 2], "user_tier" => [0i32, 2]]
                .unwrap()
                .lazy();
            // Disjoint slates: User 1=[101, 102], User 2=[103, 104] -> Jaccard=0.0, IUD=1.0, ILD=1.0
            let user_ids = vec![1i32, 2];
            let movie_ids = vec![101i32, 102, 103, 104];
            let slate = SlateView {
                tag: "ranker_2".to_string(),
                k: 2,
                user_ids: &user_ids,
                movie_ids: &movie_ids,
            };

            let report = evaluate_diversity_metrics(
                &user_tiers,
                &catalog_embs,
                4,
                101,
                4,
                &slate,
                tmp.path(),
            )
            .expect("evaluate_diversity_metrics");

            // Analytical random Jaccard = K / (2M - K) = 2 / (8 - 2) = 1/3
            let expected_rand_j = 2.0 / 6.0;
            assert!((report.metrics["interlist_diversity_mean_k_2_ranker_2"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["mean_jaccard_similarity_k_2_ranker_2"] - 0.0).abs() < 1e-12);
            assert!(
                (report.metrics["expected_random_jaccard_k_2_ranker_2"] - expected_rand_j).abs()
                    < 1e-12
            );
            assert!((report.metrics["intralist_diversity_mean_k_2_ranker_2"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["ild_random_baseline_k_2_ranker_2"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["ild_diversity_ratio_k_2_ranker_2"] - 1.0).abs() < 1e-12);
            // Verify per-user_tier contract keys are emitted for tiers 0, 1, 2
            for t in 0..3 {
                assert!(report
                    .metrics
                    .contains_key(&format!("interlist_diversity_mean_k_2_user_tier_{}_ranker_2", t)));
                assert!(report
                    .metrics
                    .contains_key(&format!("mean_jaccard_similarity_k_2_user_tier_{}_ranker_2", t)));
                assert!(report.metrics.contains_key(&format!(
                    "jaccard_multiplier_vs_random_k_2_user_tier_{}_ranker_2",
                    t
                )));
                assert!(report
                    .metrics
                    .contains_key(&format!("intralist_diversity_mean_k_2_user_tier_{}_ranker_2", t)));
                assert!(report
                    .metrics
                    .contains_key(&format!("ild_diversity_ratio_k_2_user_tier_{}_ranker_2", t)));
            }
            assert!((report.metrics["intralist_diversity_mean_k_2_user_tier_0_ranker_2"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["ild_diversity_ratio_k_2_user_tier_2_ranker_2"] - 1.0).abs() < 1e-12);

            let pq_path = tmp.path().join("diversity_metrics_k_2_ranker_2.parquet");
            let pq_df = ParquetReader::new(File::open(&pq_path).unwrap())
                .finish()
                .unwrap();
            for c in ["user_id", "user_tier", "interlist_diversity", "intralist_diversity"] {
                assert!(pq_df.schema().contains(c), "missing column '{}'", c);
            }
        }

        #[test]
        fn test_evaluate_diversity_metrics_per_user_tier_pairwise_iud() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let catalog_embs: Vec<f32> = vec![
                1.0, 0.0, 0.0, 0.0, // 101
                0.0, 1.0, 0.0, 0.0, // 102
                0.0, 0.0, 1.0, 0.0, // 103
                0.0, 0.0, 0.0, 1.0, // 104
            ];
            // Two users in tier 0: [101, 102] and [102, 103] -> |inter|=1, |union|=3 -> J = 1/3, IUD = 2/3
            // Analytical expected random Jaccard for K=2, M=4: 2 / (8 - 2) = 1/3 -> multiplier = 1.0
            let user_tiers = df!["user_id" => [1i32, 2], "user_tier" => [0i32, 0]]
                .unwrap()
                .lazy();
            let user_ids = vec![1i32, 2];
            let movie_ids = vec![101i32, 102, 102, 103];
            let slate = SlateView {
                tag: "ranker_2".to_string(),
                k: 2,
                user_ids: &user_ids,
                movie_ids: &movie_ids,
            };

            let report = evaluate_diversity_metrics(
                &user_tiers,
                &catalog_embs,
                4,
                101,
                4,
                &slate,
                tmp.path(),
            )
            .expect("evaluate_diversity_metrics per-tier IUD");

            assert!(
                (report.metrics["interlist_diversity_mean_k_2_user_tier_0_ranker_2"] - (2.0 / 3.0))
                    .abs()
                    < 1e-12
            );
            assert!(
                (report.metrics["mean_jaccard_similarity_k_2_user_tier_0_ranker_2"] - (1.0 / 3.0))
                    .abs()
                    < 1e-12
            );
            assert!(
                (report.metrics["jaccard_multiplier_vs_random_k_2_user_tier_0_ranker_2"] - 1.0)
                    .abs()
                    < 1e-12
            );
        }

        // ---------------------------------------------------------------------
        // Slice 3 & 4 Synthetic Unit Tests (Hubness, Stage-3, Cold-Start,
        // Geometry, Pure-Rust UMAP/t-SNE PNGs, Cross-Metric & Rollups)
        // ---------------------------------------------------------------------

        #[test]
        fn test_evaluate_retrieval_hubness_writes_item_and_user_parquets_with_centroid_similarity() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let movie_tiers = df![
                "movie_id" => [101i32, 102, 103, 104],
                "movie_tier" => [0i32, 0, 1, 2],
            ]
            .unwrap()
            .lazy();
            let user_tiers = df![
                "user_id" => [1i32, 2, 3],
                "user_tier" => [0i32, 1, 2],
            ]
            .unwrap()
            .lazy();

            // All 3 users point along [1, 0]; Movie 101 is [1, 0] (sim=1.0), others [0, 1] (sim=0.0)
            let user_ids = vec![1i32, 2, 3];
            let user_embs = vec![1.0_f32, 0.0, 1.0, 0.0, 1.0, 0.0];
            let movie_embs = vec![
                1.0_f32, 0.0, // 101
                0.0, 1.0, // 102
                0.0, 1.0, // 103
                0.0, 1.0, // 104
            ];
            let movie_ids = vec![101i32, 101, 101];
            let slate = SlateView {
                tag: "retrieval_ann_1".to_string(),
                k: 1,
                user_ids: &user_ids,
                movie_ids: &movie_ids,
            };

            let report = evaluate_retrieval_hubness(
                &movie_tiers,
                &user_tiers,
                &user_ids,
                &user_embs,
                &movie_embs,
                2,
                101,
                &slate,
                tmp.path(),
            )
            .expect("evaluate_retrieval_hubness");

            // nk = [3, 0, 0, 0] -> exact population skewness (bias=True) = 2 / sqrt(3) ≈ 1.154700538
            // (distinct from sample-adjusted bias=False skewness = 2.0)
            let expected_bias_true_skew = 2.0 / 3.0_f64.sqrt();
            assert!(
                (report.metrics["hubness_skewness_k_1_retrieval_ann_1"] - expected_bias_true_skew)
                    .abs()
                    < 1e-12,
                "expected bias=True population skewness {}, got {}",
                expected_bias_true_skew,
                report.metrics["hubness_skewness_k_1_retrieval_ann_1"]
            );
            assert!((report.metrics["hubness_max_nk_k_1_retrieval_ann_1"] - 3.0).abs() < 1e-12);
            assert!((report.metrics["hubness_centroid_corr_k_1_retrieval_ann_1"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["hub_exposure_mean_nk_k_1_retrieval_ann_1"] - 3.0).abs() < 1e-12);
            assert!((report.metrics["hub_exposure_mean_sim_k_1_retrieval_ann_1"] - 1.0).abs() < 1e-12);
            assert!(
                (report.metrics["hub_exposure_mean_nk_k_1_user_tier_0_retrieval_ann_1"] - 3.0).abs()
                    < 1e-12
            );
            assert!(
                (report.metrics["hub_exposure_mean_nk_k_1_user_tier_2_retrieval_ann_1"] - 3.0).abs()
                    < 1e-12
            );

            let item_pq = ParquetReader::new(
                File::open(tmp.path().join("hubness_item_stats_k_1_retrieval_ann_1.parquet"))
                    .unwrap(),
            )
            .finish()
            .unwrap();
            for c in ["movie_id", "movie_tier", "retrieval_count", "sim_to_user_centroid"] {
                assert!(item_pq.schema().contains(c), "missing item col '{}'", c);
            }

            let user_pq = ParquetReader::new(
                File::open(tmp.path().join("hubness_user_stats_k_1_retrieval_ann_1.parquet"))
                    .unwrap(),
            )
            .finish()
            .unwrap();
            for c in ["user_id", "user_tier", "avg_slate_nk", "avg_slate_sim_to_centroid"] {
                assert!(user_pq.schema().contains(c), "missing user col '{}'", c);
            }
        }

        #[test]
        fn test_evaluate_contextual_hubness_detects_oversmoothing_and_writes_parquets() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let parquet_dir = tmp.path().join("pq");
            let summary_dir = tmp.path().join("sum");
            let movie_tiers = df!["movie_id" => [101i32, 102], "movie_tier" => [0i32, 1]]
                .unwrap()
                .lazy();
            let user_tiers = df!["user_id" => [1i32, 2], "user_tier" => [0i32, 2]]
                .unwrap()
                .lazy();

            // Collapsed GATv2 representations: all users and candidates point to [1, 0] -> anisotropy = 1.0
            let s2 = Stage2Output {
                user_ids: vec![1, 2],
                movie_ids: vec![101, 102, 101, 102],
                scores: vec![0.9, 0.8, 0.9, 0.8],
                user_reprs: vec![1.0, 0.0, 1.0, 0.0],
                cand_reprs: vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                all_cand_ids: Vec::new(),
                all_cand_reprs: Vec::new(),
                ranker_top_k: 2,
                out_features: 2,
            };

            let report =
                evaluate_contextual_hubness(&movie_tiers, &user_tiers, &s2, &parquet_dir, &summary_dir)
                    .expect("evaluate_contextual_hubness");

            assert!(
                (report.metrics["ctx_exposure_mean_anisotropy_ranker_contextual_k_2"] - 1.0).abs()
                    < 1e-12
            );
            assert!(
                (report.metrics["ctx_exposure_mean_anisotropy_user_tier_0_ranker_contextual_k_2"] - 1.0)
                    .abs()
                    < 1e-12
            );
            assert!(
                (report.metrics["ctx_exposure_mean_nk_user_tier_0_ranker_contextual_k_2"] - 2.0).abs()
                    < 1e-12
            );
            assert!(report
                .automated_conclusions
                .iter()
                .any(|c| c.contains("SEVERE GATv2 OVERSMOOTHING")));

            // Verify consumer Parquet and JSON artifacts on disk
            let u_pq = ParquetReader::new(
                File::open(
                    parquet_dir.join("contextual_hubness_user_stats_k_2_ranker_contextual_k_2.parquet"),
                )
                .unwrap(),
            )
            .finish()
            .unwrap();
            for c in ["user_id", "user_tier", "avg_slate_nk", "avg_slate_anisotropy"] {
                assert!(u_pq.schema().contains(c));
            }
            let m_pq = ParquetReader::new(
                File::open(
                    parquet_dir.join("contextual_hubness_item_stats_k_2_ranker_contextual_k_2.parquet"),
                )
                .unwrap(),
            )
            .finish()
            .unwrap();
            for c in ["movie_id", "movie_tier", "retrieval_count", "avg_sim_to_user"] {
                assert!(m_pq.schema().contains(c));
            }
            let json_val: Value = serde_json::from_reader(
                File::open(summary_dir.join("contextual_hubness_k_2.json")).unwrap(),
            )
            .unwrap();
            assert!(json_val["metrics"]["ctx_hubness_skewness_ranker_contextual_k_2"].is_f64());
        }

        #[test]
        fn test_evaluate_contextual_hubness_distinguishes_user_to_cand_anisotropy_from_item_item_sim() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let parquet_dir = tmp.path().join("pq");
            let summary_dir = tmp.path().join("sum");
            let movie_tiers = df!["movie_id" => [101i32, 102], "movie_tier" => [0i32, 1]]
                .unwrap()
                .lazy();
            let user_tiers = df!["user_id" => [1i32, 2], "user_tier" => [0i32, 2]]
                .unwrap()
                .lazy();

            // Users point along [1, 0]; both candidates for both users point along [0, 1].
            // - Pairwise item-item similarity is 1.0 (identical candidates),
            // - True user-to-candidate contextual anisotropy dot(u_hat, m_hat) is 0.0!
            // - Global user centroid is [1, 0], so item similarity to global user centroid is 0.0!
            let s2 = Stage2Output {
                user_ids: vec![1, 2],
                movie_ids: vec![101, 102, 101, 102],
                scores: vec![0.9, 0.8, 0.9, 0.8],
                user_reprs: vec![1.0, 0.0, 1.0, 0.0],
                cand_reprs: vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                all_cand_ids: Vec::new(),
                all_cand_reprs: Vec::new(),
                ranker_top_k: 2,
                out_features: 2,
            };

            let report =
                evaluate_contextual_hubness(&movie_tiers, &user_tiers, &s2, &parquet_dir, &summary_dir)
                    .expect("evaluate_contextual_hubness");

            assert!(
                report.metrics["ctx_exposure_mean_anisotropy_ranker_contextual_k_2"].abs() < 1e-12,
                "anisotropy must measure user-to-candidate cosine sim (0.0), not item-item sim (1.0), got {}",
                report.metrics["ctx_exposure_mean_anisotropy_ranker_contextual_k_2"]
            );
            assert!(
                report.metrics["ctx_hubness_mean_sim_ranker_contextual_k_2"].abs() < 1e-12,
                "ctx_hubness_mean_sim must measure item similarity to global user centroid (0.0)"
            );
            assert!(report
                .automated_conclusions
                .iter()
                .any(|c| c.contains("HEALTHY GATv2 EXPRESSIVITY")));
        }

        #[test]
        fn test_evaluate_contextual_hubness_separates_user_to_cand_anisotropy_from_global_centroid_sim() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let parquet_dir = tmp.path().join("pq");
            let summary_dir = tmp.path().join("sum");
            let movie_tiers = df!["movie_id" => [101i32, 102], "movie_tier" => [0i32, 1]]
                .unwrap()
                .lazy();
            let user_tiers = df!["user_id" => [1i32, 2], "user_tier" => [0i32, 2]]
                .unwrap()
                .lazy();

            // User 1 = [1, 0], User 2 = [0, 1] -> normalized global user centroid = [1/sqrt(2), 1/sqrt(2)].
            // Each user's candidate matches that user exactly:
            //   - User-to-candidate anisotropy dot(u_hat, m_hat) = 1.0
            //   - Item similarity to global user centroid = 1/sqrt(2) ≈ 0.70710678
            let s2 = Stage2Output {
                user_ids: vec![1, 2],
                movie_ids: vec![101, 102],
                scores: vec![0.9, 0.9],
                user_reprs: vec![1.0, 0.0, 0.0, 1.0],
                cand_reprs: vec![1.0, 0.0, 0.0, 1.0],
                all_cand_ids: Vec::new(),
                all_cand_reprs: Vec::new(),
                ranker_top_k: 1,
                out_features: 2,
            };

            let report =
                evaluate_contextual_hubness(&movie_tiers, &user_tiers, &s2, &parquet_dir, &summary_dir)
                    .expect("evaluate_contextual_hubness orthogonal users");

            assert!(
                (report.metrics["ctx_exposure_mean_anisotropy_ranker_contextual_k_1"] - 1.0).abs()
                    < 1e-12
            );
            assert!(
                (report.metrics["ctx_hubness_mean_sim_ranker_contextual_k_1"]
                    - std::f64::consts::FRAC_1_SQRT_2)
                    .abs()
                    < 1e-6,
                "ctx_hubness_mean_sim must measure item similarity to global user centroid (1/sqrt(2)), got {}",
                report.metrics["ctx_hubness_mean_sim_ranker_contextual_k_1"]
            );
        }

        #[test]
        fn test_evaluate_rank_agreement_exact_identical_and_reversed_slates() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let user_tiers = df!["user_id" => [1i32, 2], "user_tier" => [0i32, 2]]
                .unwrap()
                .lazy();
            let user_ids = vec![1i32, 2];
            // User 1 identical [10, 20, 30] -> overlap=1.0, rho=+1.0
            // User 2 reversed  [10, 20, 30] vs [30, 20, 10] -> overlap=1.0, rho=-1.0
            let base = vec![10i32, 20, 30, 10, 20, 30];
            let next = vec![10i32, 20, 30, 30, 20, 10];

            let pq_path = tmp.path().join("rank_agreement_k_3.parquet");
            let json_path = tmp.path().join("rank_agreement_k_3.json");
            let report = evaluate_rank_agreement(
                &user_tiers,
                &user_ids,
                &base,
                &next,
                3,
                &pq_path,
                &json_path,
                "Stage1->Stage2",
            )
            .expect("evaluate_rank_agreement");

            assert!((report.metrics["mean_overlap_at_3"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["mean_spearman_rho_at_3"] - 0.0).abs() < 1e-12);

            let pq_df = ParquetReader::new(File::open(&pq_path).unwrap()).finish().unwrap();
            for c in ["user_id", "user_tier", "overlap_at_k", "spearman_rho"] {
                assert!(pq_df.schema().contains(c));
            }
            let rhos: Vec<f64> = pq_df
                .column("spearman_rho")
                .unwrap()
                .f64()
                .unwrap()
                .into_no_null_iter()
                .collect();
            assert!((rhos[0] - 1.0).abs() < 1e-12);
            assert!((rhos[1] - (-1.0)).abs() < 1e-12);

            // Read back rank_agreement JSON from disk and verify consumer schema
            let json_val: Value =
                serde_json::from_reader(File::open(&json_path).unwrap()).unwrap();
            assert!((json_val["metrics"]["mean_overlap_at_3"].as_f64().unwrap() - 1.0).abs() < 1e-12);
            assert!(json_val["metrics"]["mean_spearman_rho_at_3"].as_f64().unwrap().abs() < 1e-12);
            assert!(!json_val["automated_conclusions"].as_array().unwrap().is_empty());
        }

        #[test]
        fn test_evaluate_reranker_diagnostics_separates_reranked_only_lift_from_fallback() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let parquet_dir = tmp.path().join("pq");
            let summary_dir = tmp.path().join("sum");
            let user_tiers = df!["user_id" => [1i32, 2], "user_tier" => [0i32, 2]]
                .unwrap()
                .lazy();
            let pos_test = df![
                "user_id" => [1i32, 2],
                "movie_id" => [102i32, 101],
                "rating" => [5i32, 5],
                "timestamp" => [10i64, 20],
            ]
            .unwrap()
            .lazy();

            // Stage 2 top-2: User 1=[101, 102] (hit at rank 2 -> NDCG=1/log2(3), MRR=0.5)
            //                User 2=[101, 102] (hit at rank 1 -> NDCG=1.0, MRR=1.0)
            let s2 = Stage2Output {
                user_ids: vec![1, 2],
                movie_ids: vec![101, 102, 101, 102],
                scores: vec![0.9, 0.8, 0.9, 0.8],
                user_reprs: vec![1.0, 0.0, 1.0, 0.0],
                cand_reprs: vec![1.0; 8],
                all_cand_ids: Vec::new(),
                all_cand_reprs: Vec::new(),
                ranker_top_k: 2,
                out_features: 2,
            };
            // Stage 3: User 1 reranked (ind=1) -> promoted 102 to rank 1 (NDCG=1.0, MRR=1.0 -> WIN)
            //          User 2 fallback (ind=0) -> unchanged [101, 102]
            let s3 = Stage3Output {
                eval_user_ids: vec![1, 2],
                eval_user_indices: vec![0, 1],
                movie_ids: vec![102, 101, 101, 102],
                scores: vec![0.95, 0.5, 0.9, 0.8],
                reranked_indicators: vec![1, 0],
                reranker_top_k: 2,
                total_inference_ms: 40.0,
                batch_size: 2,
                quantize_mode: "smoothquant_w8a8".to_string(),
            };

            let report = evaluate_reranker_diagnostics(
                &pos_test,
                &user_tiers,
                &s2,
                &s3,
                &parquet_dir,
                &summary_dir,
            )
            .expect("evaluate_reranker_diagnostics");

            let expected_ro_delta = 1.0 - (1.0 / 3.0_f64.log2());
            assert!((report.metrics["n_users_evaluated"] - 2.0).abs() < 1e-12);
            assert!((report.metrics["n_users_reranked"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["n_users_cold_start_fallback"] - 1.0).abs() < 1e-12);
            assert!((report.metrics["reranker_active_rate"] - 0.5).abs() < 1e-12);
            assert!((report.metrics["cold_start_fallback_rate"] - 0.5).abs() < 1e-12);
            assert!((report.metrics["ms_per_query"] - 20.0).abs() < 1e-12);
            assert!((report.metrics["all_net_win_rate_vs_s2"] - 0.5).abs() < 1e-12);
            assert!((report.metrics["reranked_only_ndcg_delta_at_2"] - expected_ro_delta).abs() < 1e-12);
            assert!((report.metrics["reranked_only_mrr_delta_at_2"] - 0.5).abs() < 1e-12);
            assert!((report.metrics["reranked_only_net_win_rate_vs_s2"] - 1.0).abs() < 1e-12);

            let pq_df = ParquetReader::new(
                File::open(parquet_dir.join("reranker_lift_k_2.parquet")).unwrap(),
            )
            .finish()
            .unwrap();
            for c in [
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
                assert!(pq_df.schema().contains(c), "missing reranker_lift col '{}'", c);
            }

            let json_val: Value = serde_json::from_reader(
                File::open(summary_dir.join("reranker_diagnostics.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(json_val["quantize_mode"].as_str(), Some("smoothquant_w8a8"));
            assert!(json_val["metrics"]["n_users_evaluated"].is_f64());
            assert!(json_val["metrics"]["n_users_cold_start_fallback"].is_f64());
            assert!(json_val["metrics"]["all_ndcg_delta_at_2"].is_f64());
            assert!(json_val["metrics"]["all_net_win_rate_vs_s2"].is_f64());
            assert!(json_val["metrics"]["reranked_only_ndcg_delta_at_2"].is_f64());
            assert!(json_val["metrics"]["reranked_only_net_win_rate_vs_s2"].is_f64());
            assert!(json_val["metrics"]["ms_per_query"].is_f64());
        }

        #[test]
        fn test_evaluate_reranker_diagnostics_empty_scored_cohort_reports_zero_fallback_rate() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let user_tiers = df!["user_id" => [1i32], "user_tier" => [0i32]].unwrap().lazy();
            // Ground truth has user 99 (no overlap with evaluated user 1 -> n_scored == 0)
            let pos_test = df![
                "user_id" => [99i32],
                "movie_id" => [101i32],
                "rating" => [5i32],
                "timestamp" => [10i64],
            ]
            .unwrap()
            .lazy();
            let s2 = Stage2Output {
                user_ids: vec![1],
                movie_ids: vec![101, 102],
                scores: vec![0.9, 0.8],
                user_reprs: vec![1.0, 0.0],
                cand_reprs: vec![1.0; 4],
                all_cand_ids: Vec::new(),
                all_cand_reprs: Vec::new(),
                ranker_top_k: 2,
                out_features: 2,
            };
            let s3 = Stage3Output {
                eval_user_ids: vec![1],
                eval_user_indices: vec![0],
                movie_ids: vec![101, 102],
                scores: vec![0.9, 0.8],
                reranked_indicators: vec![1],
                reranker_top_k: 2,
                total_inference_ms: 10.0,
                batch_size: 1,
                quantize_mode: "smoothquant_w8a8".to_string(),
            };

            let report = evaluate_reranker_diagnostics(
                &pos_test,
                &user_tiers,
                &s2,
                &s3,
                &tmp.path().join("pq"),
                &tmp.path().join("sum"),
            )
            .expect("empty scored cohort reranker diagnostics");
            assert!((report.metrics["n_users_evaluated"] - 0.0).abs() < 1e-12);
            assert!((report.metrics["cold_start_fallback_rate"] - 0.0).abs() < 1e-12);
        }

        #[test]
        fn test_cold_start_phantom_id_substitution_avoids_duplicates_and_restores_phantoms() {
            let mut phantom_to_orig = FxHashMap::default();
            phantom_to_orig.insert(9001, 101);

            // User 0 has phantom 9001 and 102 (101 not in slate -> substitute 9001 -> 101)
            // User 1 has phantom 9001 AND 101 already present (must NOT duplicate 101!)
            let slate = vec![9001, 102, 9001, 101];
            let (sub, rev_maps) =
                substitute_phantom_ids_for_reranker(&slate, 2, 2, &phantom_to_orig);
            assert_eq!(sub, vec![101, 102, 9001, 101]);

            let mut reranked = vec![102, 101, 101, 9001];
            restore_phantom_ids_after_reranker(&mut reranked, 2, 2, &rev_maps);
            assert_eq!(reranked, vec![102, 9001, 101, 9001]);
        }

        #[test]
        fn test_cold_start_remapping_preserves_gt_cardinality_and_inherits_tiers() {
            let pos_test = df![
                "user_id" => [1i32, 2, 2],
                "movie_id" => [101i32, 101, 102],
                "rating" => [5i32, 5, 5],
                "timestamp" => [10i64, 20, 30],
            ]
            .unwrap()
            .lazy();
            let movie_tiers = df!["movie_id" => [101i32, 102], "movie_tier" => [0i32, 2]]
                .unwrap()
                .lazy();
            let user_tiers = df!["user_id" => [1i32, 2], "user_tier" => [0i32, 1]]
                .unwrap()
                .lazy();

            let (m_gt, m_tiers) = remap_cold_start_movie_gt_and_tiers(
                &pos_test,
                &movie_tiers,
                &[(101, 9001, 0)],
            )
            .expect("remap movies");
            let m_gt_df = m_gt.collect().unwrap();
            let m_tiers_df = m_tiers.collect().unwrap();
            assert_eq!(m_gt_df.height(), 3);
            assert_eq!(m_tiers_df.height(), 3);
            let remapped_mids: Vec<i32> = m_gt_df
                .column("movie_id")
                .unwrap()
                .i32()
                .unwrap()
                .into_no_null_iter()
                .collect();
            assert_eq!(remapped_mids, vec![9001, 9001, 102]);

            let (u_gt, u_tiers) = remap_cold_start_user_gt_and_tiers(
                &pos_test,
                &user_tiers,
                &[(2, 7001, 1)],
            )
            .expect("remap users");
            let u_gt_df = u_gt.collect().unwrap();
            let u_tiers_df = u_tiers.collect().unwrap();
            assert_eq!(u_gt_df.height(), 3);
            assert_eq!(u_tiers_df.height(), 3);
            let remapped_uids: Vec<i32> = u_gt_df
                .column("user_id")
                .unwrap()
                .i32()
                .unwrap()
                .into_no_null_iter()
                .collect();
            assert_eq!(remapped_uids, vec![1, 7001, 7001]);
        }

        #[test]
        fn test_compute_spherical_fidelity_and_dedup_exact_identical_and_antipodal_occurrences() {
            // Movie 101: two identical unit vectors [1, 0, 0] -> R_bar = 1.0 (>= 0.90), angle = 0 deg
            // Movie 102: two vectors 120 deg apart ([1, 0, 0] and [-0.5, sqrt(3)/2, 0]) -> R_bar = 0.5 (< 0.70), angle = 60 deg
            let s3_2 = (3.0_f32).sqrt() * 0.5;
            let ids = vec![101i32, 101, 102, 102];
            let reprs = vec![
                1.0_f32, 0.0, 0.0,
                1.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                -0.5, s3_2, 0.0,
            ];

            let (dedup_ids, dedup_embs, report) =
                compute_spherical_fidelity_and_dedup(&ids, &reprs, 3, "GATv2 Movie");

            assert_eq!(dedup_ids, vec![101, 102]);
            assert_eq!(dedup_embs.len(), 6);
            assert!((report.metrics["mean_resultant_length_avg"] - 0.75).abs() < 1e-6);
            assert!((report.metrics["mean_resultant_length_p10"] - 0.5).abs() < 1e-6);
            assert!((report.metrics["mean_angle_deg_avg"] - 30.0).abs() < 1e-4);
            assert!(report.metrics["vmf_kappa_median"] > 0.0);
            assert!((report.metrics["pct_high_fidelity_r_ge_090"] - 0.5).abs() < 1e-12);
            assert!((report.metrics["pct_context_polysemous_r_lt_070"] - 0.5).abs() < 1e-12);

            // Verify flat metric map JSON schema required by comparison-schema-contract.md
            let cross = CrossModalityGeometry {
                modality_gap_l2: 0.1,
                user_top1_movie_sim: 0.9,
                user_top15_movie_sim: 0.8,
                n_users: 2,
                n_movies: 2,
            };
            let fid_json = build_gatv2_spherical_fidelity_json(&report, &report, &cross);
            assert!(fid_json["GATv2_spherical_fidelity_movie"]["mean_resultant_length_avg"].is_f64());
            assert!(fid_json["GATv2_spherical_fidelity_movie"]["mean_resultant_length_p10"].is_f64());
            assert!(fid_json["GATv2_spherical_fidelity_movie"]["vmf_kappa_median"].is_f64());
            assert!(fid_json["GATv2_spherical_fidelity_movie"]["pct_high_fidelity_r_ge_090"].is_f64());
            assert!(fid_json["GATv2_spherical_fidelity_movie"]["pct_context_polysemous_r_lt_070"].is_f64());
            assert!(fid_json["GATv2_spherical_fidelity_user"]["mean_resultant_length_avg"].is_f64());
            assert!(fid_json["cross_modality_geometry"]["modality_gap_l2"].is_f64());
        }

        #[test]
        fn test_evaluate_hypersphere_geometry_closed_form_alignment_and_parquet_schemas() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            // 24 movies spaced evenly on unit circle in R^2; 3 users
            let n_m = 24usize;
            let movie_ids: Vec<i32> = (101..101 + n_m as i32).collect();
            let movie_tier_vals: Vec<i32> = (0..n_m).map(|i| (i % 3) as i32).collect();
            let mut movie_embs = Vec::with_capacity(n_m * 2);
            for i in 0..n_m {
                let theta = 2.0 * std::f64::consts::PI * (i as f64) / (n_m as f64);
                movie_embs.push(theta.cos() as f32);
                movie_embs.push(theta.sin() as f32);
            }

            // User 1 matches Movie 101 ([1, 0]) identically -> dist^2 = 0.0
            // User 2 is orthogonal to Movie 101 ([0, 1] vs [1, 0]) -> dist^2 = 2.0
            // User 3 is antipodal to Movie 101 ([-1, 0] vs [1, 0]) -> dist^2 = 4.0
            let user_ids = vec![1i32, 2, 3];
            let user_embs = vec![1.0_f32, 0.0, 0.0, 1.0, -1.0, 0.0];
            let user_tiers = df!["user_id" => [1i32, 2, 3], "user_tier" => [0i32, 1, 2]]
                .unwrap()
                .lazy();
            let movie_tiers = DataFrame::new(
                n_m,
                vec![
                    Column::new("movie_id".into(), &movie_ids),
                    Column::new("movie_tier".into(), &movie_tier_vals),
                ],
            )
            .unwrap()
            .lazy();
            let pos_test = df![
                "user_id" => [1i32, 2, 3],
                "movie_id" => [101i32, 101, 101],
                "rating" => [5i32, 5, 5],
                "timestamp" => [1i64, 2, 3],
            ]
            .unwrap()
            .lazy();

            let report = evaluate_hypersphere_geometry(
                "twotower",
                &user_ids,
                &user_embs,
                &movie_ids,
                &movie_embs,
                2,
                &pos_test,
                &user_tiers,
                &movie_tiers,
                tmp.path(),
            )
            .expect("evaluate_hypersphere_geometry");

            // Mean of [0.0, 2.0, 4.0] = 2.0
            assert!((report.metrics["alignment_global"] - 2.0).abs() < 1e-6);
            assert!((report.metrics["alignment_n_pairs"] - 3.0).abs() < 1e-12);
            assert!(report.metrics["uniformity_global_item"] < -1.0);
            assert!(report.metrics["hubness_item_k20_skewness"].is_finite());

            let u_pq = ParquetReader::new(
                File::open(tmp.path().join("user_embedding_hubness_twotower.parquet")).unwrap(),
            )
            .finish()
            .unwrap();
            for c in ["user_id", "user_tier", "user_uniformity_potential", "user_pos_alignment"] {
                assert!(u_pq.schema().contains(c));
            }
            let m_pq = ParquetReader::new(
                File::open(tmp.path().join("movie_embedding_hubness_twotower.parquet")).unwrap(),
            )
            .finish()
            .unwrap();
            for c in [
                "movie_id",
                "movie_tier",
                "movie_uniformity_potential",
                "movie_knn_hubness_k20",
                "movie_pos_alignment",
            ] {
                assert!(m_pq.schema().contains(c));
            }
        }

        #[test]
        fn test_evaluate_hypersphere_geometry_degenerate_inputs_emit_insufficient_data_not_collapse() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let user_ids = vec![1i32];
            let user_embs = vec![1.0_f32, 0.0];
            let movie_ids = vec![101i32];
            let movie_embs = vec![0.0_f32, 1.0];
            let user_tiers = df!["user_id" => [1i32], "user_tier" => [0i32]].unwrap().lazy();
            let movie_tiers = df!["movie_id" => [101i32], "movie_tier" => [0i32]].unwrap().lazy();
            // No matching positive pair (movie 999 not in movie_ids)
            let pos_test = df![
                "user_id" => [1i32],
                "movie_id" => [999i32],
                "rating" => [5i32],
                "timestamp" => [1i64],
            ]
            .unwrap()
            .lazy();

            let report = evaluate_hypersphere_geometry(
                "twotower",
                &user_ids,
                &user_embs,
                &movie_ids,
                &movie_embs,
                2,
                &pos_test,
                &user_tiers,
                &movie_tiers,
                tmp.path(),
            )
            .expect("degenerate hypersphere geometry");

            assert!(
                !report
                    .automated_conclusions
                    .iter()
                    .any(|c| c.contains("COLLAPSE") || c.contains("OVERFIT")),
                "degenerate inputs must not emit false COLLAPSE/OVERFIT warnings: {:?}",
                report.automated_conclusions
            );
            assert!(
                report
                    .automated_conclusions
                    .iter()
                    .filter(|c| c.contains("INSUFFICIENT DATA"))
                    .count()
                    >= 3,
                "expected INSUFFICIENT DATA conclusions for item/user uniformity and alignment: {:?}",
                report.automated_conclusions
            );
        }

        #[test]
        fn test_compute_cross_modality_geometry_exact_centroid_gap_and_top1_sim() {
            let u_ids = vec![1i32, 2];
            let u_embs = vec![1.0_f32, 0.0, 1.0, 0.0];
            let m_ids = vec![101i32, 102];
            let m_embs = vec![0.0_f32, 1.0, 0.0, 1.0];

            let geo = compute_cross_modality_geometry(&u_ids, &u_embs, &m_ids, &m_embs, 2);
            assert!((geo.modality_gap_l2 - std::f64::consts::SQRT_2).abs() < 1e-6);
            assert!((geo.user_top1_movie_sim - 0.0).abs() < 1e-6);
            assert!((geo.user_top15_movie_sim - 0.0).abs() < 1e-6);
        }

        #[test]
        fn test_generate_embedding_projection_plots_renders_all_8_pngs_and_is_deterministic() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let n = 12usize;
            let u_ids: Vec<i32> = (1..=n as i32).collect();
            let m_ids: Vec<i32> = (101..101 + n as i32).collect();
            let mut u_tiers = FxHashMap::default();
            let mut m_tiers = FxHashMap::default();
            let mut u_embs = Vec::with_capacity(n * 4);
            let mut m_embs = Vec::with_capacity(n * 4);
            for i in 0..n {
                u_tiers.insert(u_ids[i], (i % 3) as i32);
                m_tiers.insert(m_ids[i], (i % 3) as i32);
                let a = (i as f32) * 0.5;
                u_embs.extend_from_slice(&[a.cos(), a.sin(), 0.2, 0.1]);
                m_embs.extend_from_slice(&[(a + 0.1).cos(), (a + 0.1).sin(), -0.2, 0.1]);
            }

            // Determinism check on pure-Rust UMAP & t-SNE
            let u_unit = unit_normalize_catalog(&u_embs, 4);
            let umap_a = fit_cosine_umap_2d(&u_unit, 4, 5, 10, 42);
            let umap_b = fit_cosine_umap_2d(&u_unit, 4, 5, 10, 42);
            assert_eq!(umap_a, umap_b, "UMAP must be bit-deterministic");

            let tsne_a = fit_cosine_tsne_2d(&u_unit, 4, 5.0, 15);
            let tsne_b = fit_cosine_tsne_2d(&u_unit, 4, 5.0, 15);
            assert_eq!(tsne_a, tsne_b, "t-SNE must be bit-deterministic");

            let cross = compute_cross_modality_geometry(&u_ids, &u_embs, &m_ids, &m_embs, 4);
            let paths = generate_embedding_projection_plots(
                "tower_embed",
                &u_ids,
                &u_embs,
                &u_tiers,
                &m_ids,
                &m_embs,
                &m_tiers,
                4,
                &cross,
                tmp.path(),
                50,
                10,
                15,
            )
            .expect("generate_embedding_projection_plots");

            assert_eq!(paths.len(), 8);
            let expected_names = [
                "tower_embed_umap_users_user_tier.png",
                "tower_embed_tsne_users_user_tier.png",
                "tower_embed_umap_movies_movie_tier.png",
                "tower_embed_tsne_movies_movie_tier.png",
                "tower_embed_umap_catalog_anchored_joint_users_movies.png",
                "tower_embed_umap_raw_stacked_joint_users_movies.png",
                "tower_embed_umap_joint_users_movies.png",
                "tower_embed_tsne_joint_users_movies.png",
            ];
            for name in expected_names {
                let p = tmp.path().join(name);
                assert!(
                    p.is_file() && fs::metadata(&p).unwrap().len() > 1000,
                    "expected rendered PNG > 1KB at {:?}",
                    p
                );
            }
        }

        #[test]
        fn test_cross_metric_analysis_and_master_rollups_match_compare_consumer_schema() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let mut strat = BTreeMap::new();
            let mut m100 = BTreeMap::new();
            m100.insert("recall_at_100_mean".to_string(), 0.50);
            strat.insert(
                "retrieval_ann_100".to_string(),
                SuiteReport {
                    metrics: m100,
                    automated_conclusions: vec!["ok".to_string()],
                },
            );
            let mut m20 = BTreeMap::new();
            m20.insert("recall_at_20_mean".to_string(), 0.25);
            m20.insert("ndcg_at_20_mean".to_string(), 0.25);
            m20.insert("mrr_at_20_mean".to_string(), 0.30);
            strat.insert(
                "retrieval_ann_20".to_string(),
                SuiteReport {
                    metrics: m20,
                    automated_conclusions: vec![],
                },
            );
            let mut mr20 = BTreeMap::new();
            mr20.insert("ndcg_at_20_mean".to_string(), 0.35);
            mr20.insert("mrr_at_20_mean".to_string(), 0.45);
            strat.insert(
                "ranker_20".to_string(),
                SuiteReport {
                    metrics: mr20,
                    automated_conclusions: vec![],
                },
            );

            let mut cov = BTreeMap::new();
            let mut cov_m = BTreeMap::new();
            cov_m.insert("gini_at_5_full_reranker_5".to_string(), 0.65);
            cov.insert(
                "reranker_5".to_string(),
                SuiteReport {
                    metrics: cov_m,
                    automated_conclusions: vec!["cov ok".to_string()],
                },
            );
            let mut pop = BTreeMap::new();
            let mut pop_m = BTreeMap::new();
            pop_m.insert("log_pop_amplification_ratio_k_5_reranker_5".to_string(), 1.05);
            pop.insert(
                "reranker_5".to_string(),
                SuiteReport {
                    metrics: pop_m,
                    automated_conclusions: vec!["pop ok".to_string()],
                },
            );
            let mut hub = BTreeMap::new();
            let mut hub_m = BTreeMap::new();
            hub_m.insert("hubness_skewness_k_5_reranker_5".to_string(), 1.5);
            hub_m.insert("hubness_centroid_corr_k_5_reranker_5".to_string(), 0.2);
            hub.insert(
                "reranker_5".to_string(),
                SuiteReport {
                    metrics: hub_m,
                    automated_conclusions: vec!["hub ok".to_string()],
                },
            );

            let mut ra12_m = BTreeMap::new();
            ra12_m.insert("mean_overlap_at_20".to_string(), 0.60);
            ra12_m.insert("mean_spearman_rho_at_20".to_string(), 0.40);
            let ra12 = SuiteReport {
                metrics: ra12_m,
                automated_conclusions: vec!["ra12 ok".to_string()],
            };
            let mut ra23_m = BTreeMap::new();
            ra23_m.insert("mean_overlap_at_5".to_string(), 0.80);
            ra23_m.insert("mean_spearman_rho_at_5".to_string(), 0.70);
            let ra23 = SuiteReport {
                metrics: ra23_m,
                automated_conclusions: vec!["ra23 ok".to_string()],
            };
            let mut rr_m = BTreeMap::new();
            rr_m.insert("reranked_only_ndcg_delta_at_5".to_string(), 0.03);
            rr_m.insert("reranked_only_mrr_delta_at_5".to_string(), 0.04);
            rr_m.insert("reranked_only_net_win_rate_vs_s2".to_string(), 0.12);
            let rr_diag = SuiteReport {
                metrics: rr_m,
                automated_conclusions: vec!["rr ok".to_string()],
            };
            let mut ctx_m = BTreeMap::new();
            ctx_m.insert("ctx_hubness_skewness_ranker_contextual_k_20".to_string(), 1.2);
            let ctx_hub = SuiteReport {
                metrics: ctx_m,
                automated_conclusions: vec!["ctx ok".to_string()],
            };

            let mut csm = BTreeMap::new();
            csm.insert(
                "retrieval_ann_100_cold_start_movies".to_string(),
                SuiteReport {
                    metrics: BTreeMap::from([("recall_at_100_mean".to_string(), 0.45)]),
                    automated_conclusions: vec!["csm ok".to_string()],
                },
            );
            csm.insert(
                "retrieval_ann_20_cold_start_movies".to_string(),
                SuiteReport {
                    metrics: BTreeMap::from([("ndcg_at_20_mean".to_string(), 0.20)]),
                    automated_conclusions: vec![],
                },
            );
            csm.insert(
                "ranker_20_cold_start_movies".to_string(),
                SuiteReport {
                    metrics: BTreeMap::from([("ndcg_at_20_mean".to_string(), 0.28)]),
                    automated_conclusions: vec![],
                },
            );
            csm.insert(
                "ranker_5_cold_start_movies".to_string(),
                SuiteReport {
                    metrics: BTreeMap::from([("ndcg_at_5_mean".to_string(), 0.22)]),
                    automated_conclusions: vec![],
                },
            );
            csm.insert(
                "reranker_5_cold_start_movies".to_string(),
                SuiteReport {
                    metrics: BTreeMap::from([("ndcg_at_5_mean".to_string(), 0.26)]),
                    automated_conclusions: vec![],
                },
            );

            let mut csu = BTreeMap::new();
            csu.insert(
                "retrieval_ann_100_cold_start_users".to_string(),
                SuiteReport {
                    metrics: BTreeMap::from([("recall_at_100_mean".to_string(), 0.35)]),
                    automated_conclusions: vec!["csu ok".to_string()],
                },
            );
            csu.insert(
                "retrieval_ann_20_cold_start_users".to_string(),
                SuiteReport {
                    metrics: BTreeMap::from([("ndcg_at_20_mean".to_string(), 0.15)]),
                    automated_conclusions: vec![],
                },
            );
            csu.insert(
                "ranker_20_cold_start_users".to_string(),
                SuiteReport {
                    metrics: BTreeMap::from([("ndcg_at_20_mean".to_string(), 0.21)]),
                    automated_conclusions: vec![],
                },
            );

            let div = BTreeMap::new();
            let geo = BTreeMap::new();
            let val = compute_cross_metric_analysis(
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
                Some(&csm),
                Some(&csu),
                &geo,
                tmp.path(),
            )
            .expect("compute_cross_metric_analysis");

            let cm_disk: Value = serde_json::from_reader(
                File::open(tmp.path().join("cross_metric_analysis.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(cm_disk["analysis_type"].as_str(), Some("Stage1Stage2Stage3"));
            let cm_concl = cm_disk["cross_metric_conclusions"].as_array().unwrap();
            assert!(cm_concl.iter().any(|v| v.as_str().unwrap_or("").contains("FUNNEL RECALL RETENTION")));
            assert!(cm_concl.iter().any(|v| v.as_str().unwrap_or("").contains("MRR@20 LIFT")));
            assert!(cm_concl.iter().any(|v| v.as_str().unwrap_or("").contains("EXPOSURE ROOT-CAUSE")));
            assert!(cm_concl.iter().any(|v| v.as_str().unwrap_or("").contains("STAGE-3 RERANKER LIFT")));
            assert!(cm_concl.iter().any(|v| v.as_str().unwrap_or("").contains("COLD-START BOTTLENECK")));
            assert!(cm_concl.iter().any(|v| v.as_str().unwrap_or("").contains("STAGE-2 COLD-START MOVIES LIFT")));
            assert!(cm_concl.iter().any(|v| v.as_str().unwrap_or("").contains("STAGE-3 COLD-START MOVIES LIFT")));
            assert!(
                cm_disk.get("metrics").is_none(),
                "cross_metric_analysis.json must not have top-level 'metrics' key so compare_summary_dirs reads cross_metric_conclusions"
            );

            let metadata = AnalysisMetadata {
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
                reranker_active_rate: 0.9,
                evaluated_slates: vec![EvaluatedSlateMeta {
                    tag: "reranker_5".to_string(),
                    k: 5,
                    n_users: 50,
                }],
            };
            let data_shifts = json!({ "automated_conclusions": ["shift ok"] });
            let tt_diag = json!({ "cross_modality_geometry": { "modality_gap_l2": 0.2 } });
            let gatv2_fid = json!({ "GATv2_spherical_fidelity_movie": { "mean_resultant_length_avg": 0.95 } });
            let mut gatv2_fid_c = BTreeMap::new();
            gatv2_fid_c.insert("GATv2_spherical_fidelity_movie".to_string(), vec!["fid ok".to_string()]);

            let (master_m, master_c) = build_master_summary_rollups(
                &metadata,
                &data_shifts,
                &strat,
                &cov,
                &pop,
                &div,
                &hub,
                &geo,
                &csm,
                &csu,
                &tt_diag,
                Some(&ctx_hub),
                Some(&ra12),
                Some(&gatv2_fid),
                Some(&gatv2_fid_c),
                Some(&rr_diag),
                Some(&ra23),
                &val,
            )
            .expect("build_master_summary_rollups");
            write_master_summary_rollups(tmp.path(), &master_m, &master_c)
                .expect("write_master_summary_rollups");

            let sm_disk: Value = serde_json::from_reader(
                File::open(tmp.path().join("summary_metrics.json")).unwrap(),
            )
            .unwrap();
            for req_section in [
                "analysis_metadata",
                "data_shifts",
                "stratified_metrics",
                "coverage",
                "popularity_bias",
                "diversity_metrics",
                "embedding_hubness",
                "hypersphere_geometry",
                "cold_start_movies",
                "cold_start_users",
                "twotower_embedding_diagnostics",
                "contextual_hubness",
                "rank_agreement",
                "gatv2_spherical_fidelity",
                "reranker_diagnostics",
                "reranker_rank_agreement",
            ] {
                assert!(
                    sm_disk.get(req_section).is_some(),
                    "summary_metrics.json missing required section '{}'",
                    req_section
                );
            }
            assert_eq!(sm_disk["analysis_metadata"]["evaluated_slates"][0]["tag"], "reranker_5");
            assert_eq!(sm_disk["analysis_metadata"]["evaluated_slates"][0]["k"], 5);
            assert_eq!(sm_disk["analysis_metadata"]["evaluated_slates"][0]["n_users"], 50);
            assert!(sm_disk["contextual_hubness"]["ctx_hubness_skewness_ranker_contextual_k_20"].is_f64());
            assert!(sm_disk["rank_agreement"]["mean_overlap_at_20"].is_f64());
            assert!(sm_disk["reranker_diagnostics"]["reranked_only_ndcg_delta_at_5"].is_f64());
            assert!(sm_disk["reranker_rank_agreement"]["mean_overlap_at_5"].is_f64());

            let sc_disk: Value = serde_json::from_reader(
                File::open(tmp.path().join("summary_conclusions.json")).unwrap(),
            )
            .unwrap();
            for req_section in [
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
                assert!(
                    sc_disk.get(req_section).is_some(),
                    "summary_conclusions.json missing required section '{}'",
                    req_section
                );
            }
        }

        #[test]
        fn test_resolve_movie_embeddings_uri_switches_version_for_pta_q_ver() {
            let v1 = resolve_movie_embeddings_uri("/cfg/bi-encoder/1/movie_emb.parquet", 1);
            assert_eq!(v1, "/cfg/bi-encoder/1/movie_emb.parquet");
            let v2 = resolve_movie_embeddings_uri("/cfg/bi-encoder/1/movie_emb.parquet", 2);
            assert!(
                v2.contains("bi-encoder/2/movie_emb"),
                "expected version 2 embeddings path, got: {}",
                v2
            );
        }

        #[test]
        fn test_evaluate_diversity_and_popularity_bias_single_user_zero_gt_no_blowup() {
            let tmp = tempfile::tempdir().expect("create tempdir");
            let catalog_embs: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
            let user_tiers = df!["user_id" => [1i32], "user_tier" => [0i32]].unwrap().lazy();
            let user_ids = vec![1i32];
            let movie_ids = vec![101i32, 102];
            let slate = SlateView {
                tag: "single_u".to_string(),
                k: 2,
                user_ids: &user_ids,
                movie_ids: &movie_ids,
            };

            let div_rep = evaluate_diversity_metrics(
                &user_tiers,
                &catalog_embs,
                2,
                101,
                2,
                &slate,
                tmp.path(),
            )
            .expect("single-user diversity");
            assert!((div_rep.metrics["mean_jaccard_similarity_k_2_single_u"] - 0.0).abs() < 1e-12);
            assert!(
                (div_rep.metrics["jaccard_multiplier_vs_random_k_2_single_u"] - 0.0).abs() < 1e-12
            );

            // Cold-start test positive movie 999 has 0 train positives -> gt_log_mean == 0.0 (must not blow up to 1e9)
            let pos_train = df![
                "user_id" => [1i32],
                "movie_id" => [101i32],
                "rating" => [5i32],
                "timestamp" => [1i64],
            ]
            .unwrap()
            .lazy();
            let pos_test = df![
                "user_id" => [1i32],
                "movie_id" => [999i32],
                "rating" => [5i32],
                "timestamp" => [10i64],
            ]
            .unwrap()
            .lazy();
            let pop_rep = evaluate_popularity_bias(
                &pos_train,
                &pos_train,
                &pos_test,
                &user_tiers,
                &slate,
                tmp.path(),
            )
            .expect("zero-gt-log-pop popularity bias");
            assert!(
                (pop_rep.metrics["log_pop_amplification_ratio_k_2_single_u"] - 0.0).abs() < 1e-12
            );
        }
    }
}