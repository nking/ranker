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
//!        - `PTA_RERANKER_MAX_USERS`            (usize or "none", default: none)
//!        - `PTA_RERANKER_COLD_START_MAX_USERS` (usize or "none", default: none)
//!        - `PTA_RERANKER_BATCH_SIZE`           (usize or "none", default: none)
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
//!   - `twotower_embedding_diagnostics.json`    Stage-1 spherical summary + cross-modality gap (Stage1 mode)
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
    /// Optional explicit cap on users evaluated through Stage-3 reranker.
    /// When `None`, a quantize-mode-aware default is chosen from `reranker_metadata.quantize_mode`
    /// (`"smoothquant_w8a8"` -> 250, `"fp32"` -> 1000, `"awq_w4a16"` -> all users).
    reranker_max_users_override: Option<usize>,
    /// Optional explicit cap on users evaluated through Stage-3 reranker for cold-start movie simulation.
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
    #[tokio::test]
    async fn test_analysis() -> Result<(), Box<dyn Error>> {
        let _harness = TestHarness::new().await;
        // TODO: Implement the post-training evaluation suite, persist all JSON/Parquet/PNG
        // artifacts under `bin/`, print the output-directory stdout banner, and add `mod unit_tests`.
        todo!("Implement post-training evaluation suite")
    }
}