//! ============================================================================
//! Post-Training Evaluation & Diagnostic Suite (`post_training_analysis_by_agent.rs`)
//! ============================================================================
//!
//! # Usage
//! # Fast hermetic unit tests (debug cache, matches verify_eval_suite.sh)
//! cd inference_src
//! cargo test -p inference_engine --test post_training_analysis_by_agent unit_tests -- --nocapture
//!
//! # Full real-data post-training analysis (release mode; caches in inference_src/target/release)
//! cd inference_src
//! cargo test -p inference_engine --release --test post_training_analysis_by_agent -- --ignored --nocapture --test-threads=1
//!
//! # List or run a single ignored real-data entrypoint
//! cargo test -p inference_engine --test post_training_analysis_by_agent -- --list --ignored
//! cargo test -p inference_engine --release --test post_training_analysis_by_agent <test_fn_name> -- --exact --ignored --nocapture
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
//!     without running TFS/Triton servers:
//!         `cargo test --test post_training_analysis_by_agent unit_tests`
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
//!   - `twotower_embedding_diagnostics.json`    Stage-1 embedding summary + cross-modality gap (always emitted)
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
//!
//!  USAGE:
//!    Full TestHarness run only:
//!        cargo test --release --test post_training_analysis_by_agent post_training_analysis::test_analysis -- --exact --nocapture
//!        uses the q_ver, r_ver, rr_ver, analysis_type, and Stage-3 override settings at the
//!        top of TestHarness::new() and writes to bin/post_training_analysis_<suffix>/
//!        and bin/parquet_metrics_<suffix>/
//!
//!    Fast synthetic unit tests only (no TFS/Triton servers required):
//!        cargo test --test post_training_analysis_by_agent unit_tests -- --nocapture
//!
//!     Both together:
//!         cargo test --release --test post_training_analysis_by_agent -- --nocapture
//!
//! =============================================================================

use std::path::PathBuf;

use polars::prelude::LazyFrame;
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

    fn includes_stage2(&self) -> bool {
        matches!(self, AnalysisType::Stage1Stage2 | AnalysisType::Stage1Stage2Stage3)
    }

    fn includes_stage3(&self) -> bool {
        matches!(self, AnalysisType::Stage1Stage2Stage3)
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
        // EDIT HERE AS NEEDED
        // =========================================================================
        let q_ver: i64 = 1; // Stage-1 query/candidate TwoTowerDNN version
        let r_ver: i64 = 3; // Stage-2 GATv2 graph-ranker version (ignored in Stage1)
        let rr_ver: i64 = 1; // Stage-3 Qwen2.5 reranker version (ignored unless Stage1Stage2Stage3)
        let analysis_type = AnalysisType::Stage1Stage2Stage3;
        let reranker_max_users_override: Option<usize> = None;
        let reranker_cold_start_max_users_override: Option<usize> = None;
        let reranker_batch_size_override: Option<usize> = None;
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
            if std::path::Path::new(u).is_file() {
                test_full_uris.push(u.as_str());
            }
        }
        if let Some(u) = ratings_map.get("test_disliked") {
            if std::path::Path::new(u).is_file() {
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
    use std::io::BufWriter;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    use plotters::prelude::*;
    use polars::df;
    use polars::prelude::*;
    use rayon::prelude::*;
    use rustc_hash::{FxHashMap, FxHashSet};
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Map as JsonMap, Value as JsonValue};
    use tonic::{Request, Status};

    use super::*;
    use crate::helper::{calc_normalized_emd_3, get_unique_user_and_first_timestamp};
    use inference_engine::embeddings_ann::Searcher;
    use inference_engine::model_client::CandidateModelClient;
    use inference_engine::pb::{
        CandidatesResponse, MoviesRequest, RerankerResponse, UsersRequest,
    };
    use inference_engine::ranker_model_metadata::RankerModelMetadata;
    use inference_engine::reranker_model_metadata::RerankerModelMetadata;
    use inference_engine::tensorflow::serving::model_spec::VersionChoice;
    use inference_engine::user_history::UserHistory;
    use inference_engine::util::get_top_k_desc_diagnostic;

    pub type AnyResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

    // =========================================================================
    // SLICE 1: CORE DATA ABSTRACTIONS, DbC INVARIANTS & STAGE RUNNERS
    // =========================================================================

    /// Pure-data offline evaluation context decoupled from live gRPC/Orchestrator handles.
    /// Every offline metric, shift, hubness, geometry, and plotting routine operates on
    /// this struct (or slices derived from it), enabling fast hermetic unit testing.
    #[derive(Clone)]
    pub struct OfflineEvalContext {
        pub pos_train_df: LazyFrame,
        pub full_train_df: LazyFrame,
        pub pos_val_df: LazyFrame,
        pub full_val_df: LazyFrame,
        pub pos_test_df: LazyFrame,
        pub full_test_df: LazyFrame,
        pub has_full_test_split: bool,
        pub train_history_df: LazyFrame,
        pub movie_tiers_df: LazyFrame,
        pub user_tiers_df: LazyFrame,
        pub movie_catalog_embeddings: Arc<Vec<f32>>,
        pub min_movie_id: usize,
        pub tower_embed_len: usize,
        pub num_catalog_users: usize,
        pub num_catalog_movies: usize,
    }

    impl OfflineEvalContext {
        fn from_harness(harness: &TestHarness) -> Self {
            let (catalog_vecs, min_movie_id) = harness.orchestrator._get_movies_embedding_catalog();
            Self {
                pos_train_df: harness.pos_train_df.clone(),
                full_train_df: harness.full_train_df.clone(),
                pos_val_df: harness.pos_val_df.clone(),
                full_val_df: harness.full_val_df.clone(),
                pos_test_df: harness.pos_test_df.clone(),
                full_test_df: harness.full_test_df.clone(),
                has_full_test_split: harness.has_full_test_split,
                train_history_df: harness.train_history_df.clone(),
                movie_tiers_df: harness.movie_tiers_df.clone(),
                user_tiers_df: harness.user_tiers_df.clone(),
                movie_catalog_embeddings: Arc::new(catalog_vecs),
                min_movie_id,
                tower_embed_len: harness.tower_embed_len,
                num_catalog_users: harness.num_catalog_users,
                num_catalog_movies: harness.num_catalog_movies,
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct Stage1Data {
        pub user_ids: Vec<i32>,
        pub timestamps: Vec<i64>,
        pub user_embeddings: Vec<f32>, // shape: (n_users * embed_len)
        pub candidate_ids: Vec<i32>,   // shape: (n_users * num_candidates)
        pub num_candidates: usize,
        pub embed_len: usize,
    }

    #[derive(Debug, Clone)]
    pub struct Stage2Data {
        pub movie_ids: Vec<i32>,   // shape: (n_users * ranker_top_k), descending by score
        pub scores: Vec<f32>,      // shape: (n_users * ranker_top_k)
        pub user_reprs: Vec<f32>,  // shape: (n_users * out_features)
        pub cand_reprs: Vec<f32>,  // shape: (n_users * ranker_top_k * out_features)
        pub ranker_top_k: usize,
        pub out_features: usize,
    }

    #[derive(Debug, Clone)]
    pub struct Stage3Data {
        /// Indices into `Stage1Data.user_ids` (and `Stage2Data`) evaluated by Stage 3.
        pub user_indices: Vec<usize>,
        pub user_ids: Vec<i32>,
        pub movie_ids: Vec<i32>,           // shape: (n_rr_users * eval_top_k)
        #[allow(dead_code)]
        pub scores: Vec<f32>,              // shape: (n_rr_users * eval_top_k)
        pub reranked_indicators: Vec<i32>, // shape: (n_rr_users), 1=reranked, 0=fallback
        pub eval_top_k: usize,
        pub total_inference_ms: f64,
    }

    /// Cached outputs from single-pass execution of active warm-cohort stages.
    #[derive(Debug, Clone)]
    pub struct WarmStageCache {
        pub stage1: Stage1Data,
        pub stage2: Option<Stage2Data>,
        pub stage3: Option<Stage3Data>,
    }

    /// A slate view ready to feed into any metric suite without redundant clones.
    #[derive(Debug, Clone)]
    pub struct SlateView {
        pub tag: String,
        pub top_k: usize,
        pub user_ids: Vec<i32>,
        pub movie_ids: Vec<i32>, // shape: (user_ids.len() * top_k)
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct AnalysisMetadata {
        pub analysis_type: String,
        pub query_version_num: i64,
        pub ranker_version_num: Option<i64>,
        pub reranker_version_num: Option<i64>,
        pub num_candidates: usize,
        pub ranker_top_k: Option<usize>,
        pub reranker_top_k: Option<usize>,
        pub reranker_quantize_mode: Option<String>,
        pub n_users_total: usize,
        pub n_users_reranked_eval: Option<usize>,
        pub reranker_active_rate: Option<f64>,
        pub evaluated_slates: Vec<String>,
    }

    // -------------------------------------------------------------------------
    // Funnel Naming, Sampling & Stage-3 Cap Helpers (Pure & Deterministic)
    // -------------------------------------------------------------------------

    pub fn build_output_dir_suffix(
        analysis_type: AnalysisType,
        q_ver: i64,
        r_ver: i64,
        rr_ver: i64,
    ) -> String {
        match analysis_type {
            AnalysisType::Stage1 => format!("q{:02}", q_ver),
            AnalysisType::Stage1Stage2 => format!("q{:02}_r{:02}", q_ver, r_ver),
            AnalysisType::Stage1Stage2Stage3 => {
                format!("q{:02}_r{:02}_rr{:02}", q_ver, r_ver, rr_ver)
            }
        }
    }

    /// Deterministic Knuth multiplicative hash used across all subsampling/tie-breaks.
    #[inline]
    pub fn knuth_hash_id(id: i32) -> u64 {
        ((id as u64).wrapping_mul(2654435761)) % 1_000_000_007
    }

    /// Resolves quantize-mode-aware Stage-3 user cap (`None` means evaluate all users).
    pub fn resolve_reranker_user_cap(
        quantize_mode: &str,
        is_cold_start: bool,
        explicit_override: Option<usize>,
    ) -> Option<usize> {
        if let Some(cap) = explicit_override {
            return Some(cap);
        }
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

    /// Resolves Stage-3 micro-batch size from optional override or `per_device_eval_batch_size`.
    pub fn resolve_reranker_batch_size(
        override_batch_size: Option<usize>,
        per_device_eval_batch_size: usize,
    ) -> usize {
        override_batch_size.unwrap_or(per_device_eval_batch_size).max(1)
    }

    /// Deterministic tier-stratified prefix subsampling of user indices.
    ///
    /// Within each tier (0, 1, 2, plus any unknown tier), indices are sorted by
    /// `(knuth_hash_id(user_id), user_id)` and interleaved round-robin into a single
    /// canonical sequence. Taking the first `cap` items guarantees that for any
    /// `cap_small < cap_large`, the smaller selection is a strict prefix and strict
    /// subset of the larger selection while balancing representation across user tiers.
    pub fn select_stratified_prefix_indices(
        user_ids: &[i32],
        user_tier_map: &FxHashMap<i32, i32>,
        max_users: Option<usize>,
    ) -> Vec<usize> {
        let n = user_ids.len();
        if n == 0 {
            return Vec::new();
        }
        if let Some(0) = max_users {
            return Vec::new();
        }
        if max_users.map_or(true, |cap| cap >= n) {
            return (0..n).collect();
        }
        let cap = max_users.unwrap();

        let mut buckets: [Vec<(u64, i32, usize)>; 4] = Default::default();
        for (idx, &uid) in user_ids.iter().enumerate() {
            let tier = user_tier_map.get(&uid).copied().unwrap_or(3);
            let b = match tier {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 3,
            };
            buckets[b].push((knuth_hash_id(uid), uid, idx));
        }
        for bucket in &mut buckets {
            bucket.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }

        let mut selected = Vec::with_capacity(cap);
        let mut cursors = [0usize; 4];
        while selected.len() < cap {
            let mut progressed = false;
            for b in 0..4 {
                if selected.len() >= cap {
                    break;
                }
                if cursors[b] < buckets[b].len() {
                    selected.push(buckets[b][cursors[b]].2);
                    cursors[b] += 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        selected
    }

    /// Extracts the top `new_k` movie IDs per user from a flat `(n_users * old_k)` slate,
    /// optionally restricting to a specific slice of user indices.
    pub fn slice_slate_top_k(
        user_ids: &[i32],
        movie_ids: &[i32],
        old_k: usize,
        new_k: usize,
        selected_indices: Option<&[usize]>,
    ) -> (Vec<i32>, Vec<i32>) {
        assert!(
            new_k > 0 && new_k <= old_k,
            "DbC violation: new_k ({new_k}) must be in 1..={old_k}"
        );
        assert_eq!(
            movie_ids.len(),
            user_ids.len() * old_k,
            "DbC violation: movie_ids len ({}) != n_users ({}) * old_k ({old_k})",
            movie_ids.len(),
            user_ids.len()
        );

        match selected_indices {
            Some(indices) => {
                let mut out_u = Vec::with_capacity(indices.len());
                let mut out_m = Vec::with_capacity(indices.len() * new_k);
                for &idx in indices {
                    out_u.push(user_ids[idx]);
                    let base = idx * old_k;
                    out_m.extend_from_slice(&movie_ids[base..base + new_k]);
                }
                (out_u, out_m)
            }
            None => {
                let mut out_m = Vec::with_capacity(user_ids.len() * new_k);
                for u in 0..user_ids.len() {
                    let base = u * old_k;
                    out_m.extend_from_slice(&movie_ids[base..base + new_k]);
                }
                (user_ids.to_vec(), out_m)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Design by Contract (DbC) Runtime Invariant Helpers
    // -------------------------------------------------------------------------

    pub fn assert_finite(val: f64, name: &str) {
        assert!(
            val.is_finite(),
            "DbC violation: metric '{name}' is not finite (got {val})"
        );
    }

    pub fn assert_in_range(val: f64, lo: f64, hi: f64, name: &str) {
        assert_finite(val, name);
        let eps = 1e-9;
        assert!(
            val >= lo - eps && val <= hi + eps,
            "DbC violation: metric '{name}' = {val} out of range [{lo}, {hi}]"
        );
    }

    pub fn assert_monotonic_lorenz(curve: &[f64], context: &str) {
        assert_eq!(
            curve.len(),
            100,
            "DbC violation ({context}): Lorenz curve must have 100 points, got {}",
            curve.len()
        );
        let mut prev = 0.0_f64;
        for (i, &v) in curve.iter().enumerate() {
            assert_in_range(v, 0.0, 1.0, &format!("{context}.lorenz[{i}]"));
            assert!(
                v + 1e-9 >= prev,
                "DbC violation ({context}): Lorenz curve non-monotonic at index {i}: {v} < {prev}"
            );
            prev = v;
        }
        assert!(
            (curve[99] - 1.0).abs() <= 1e-6,
            "DbC violation ({context}): Lorenz curve must terminate at 1.0, got {}",
            curve[99]
        );
    }

    pub fn assert_unique_keys_i32(df: &DataFrame, key_col: &str, context: &str) -> AnyResult<()> {
        let s = df.column(key_col)?.as_materialized_series().cast(&DataType::Int32)?;
        let ca = s.i32()?;
        let mut seen = FxHashSet::default();
        for (row, opt_v) in ca.iter().enumerate() {
            let v = opt_v.ok_or_else(|| {
                format!("DbC violation ({context}): null key in '{key_col}' at row {row}")
            })?;
            if !seen.insert(v) {
                return Err(format!(
                    "DbC violation ({context}): duplicate key {v} in '{key_col}' at row {row}"
                )
                .into());
            }
        }
        Ok(())
    }

    pub fn assert_join_cardinality_preserved(before: usize, after: usize, context: &str) {
        assert_eq!(
            before, after,
            "DbC violation ({context}): left_join changed row count from {before} to {after}"
        );
    }

    pub fn assert_stage_cutoff_compatible(ranker_top_k: usize, reranker_num_candidates: usize) {
        assert_eq!(
            ranker_top_k, reranker_num_candidates,
            "DbC violation: ranker_metadata.top_k ({ranker_top_k}) must equal reranker_metadata.num_candidates ({reranker_num_candidates}) when Stage 3 is active"
        );
    }

    // -------------------------------------------------------------------------
    // Shared Math, Numerics & IO Utilities
    // -------------------------------------------------------------------------

    pub fn write_json_pretty<T: Serialize + ?Sized>(path: &Path, value: &T) -> AnyResult<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer_pretty(writer, value)?;
        Ok(())
    }

    pub fn write_parquet_file(path: &Path, df: &mut DataFrame) -> AnyResult<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        ParquetWriter::new(file).finish(df)?;
        Ok(())
    }

    pub fn mean_std_f64(values: &[f64]) -> (f64, f64) {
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

    /// Population skewness (`bias = true`), matching `scipy.stats.skew(x)`.
    pub fn population_skewness(values: &[f64]) -> f64 {
        let n = values.len();
        if n < 3 {
            return 0.0;
        }
        let n_f = n as f64;
        let mean = values.iter().sum::<f64>() / n_f;
        let mut m2 = 0.0_f64;
        let mut m3 = 0.0_f64;
        for &v in values {
            let d = v - mean;
            let d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
        }
        m2 /= n_f;
        m3 /= n_f;
        if m2 <= 1e-18 {
            0.0
        } else {
            m3 / m2.powf(1.5)
        }
    }

    pub fn pearson_corr(xs: &[f64], ys: &[f64]) -> f64 {
        let n = xs.len().min(ys.len());
        if n < 2 {
            return 0.0;
        }
        let n_f = n as f64;
        let mx = xs.iter().take(n).sum::<f64>() / n_f;
        let my = ys.iter().take(n).sum::<f64>() / n_f;
        let mut num = 0.0_f64;
        let mut vx = 0.0_f64;
        let mut vy = 0.0_f64;
        for i in 0..n {
            let dx = xs[i] - mx;
            let dy = ys[i] - my;
            num += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
        let denom = (vx * vy).sqrt();
        if denom <= 1e-18 {
            0.0
        } else {
            (num / denom).clamp(-1.0, 1.0)
        }
    }

    /// L2-normalizes every row of a flat `(n_rows * dim)` embedding matrix.
    pub fn l2_normalize_rows(flat: &[f32], dim: usize) -> Vec<f32> {
        assert!(dim > 0, "DbC violation: embedding dim must be > 0");
        assert_eq!(flat.len() % dim, 0, "DbC violation: flat len must be multiple of dim");
        let mut out = Vec::with_capacity(flat.len());
        for row in flat.chunks_exact(dim) {
            let norm_sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = if norm_sq > 1e-24 { 1.0 / norm_sq.sqrt() } else { 0.0 };
            for &v in row {
                out.push(((v as f64) * inv) as f32);
            }
        }
        out
    }

    /// Deterministic `f64`-accumulated centroid over `(n_rows * dim)` vectors, returning `f32`.
    /// When `normalize_unit` is true, normalizes the `f64` centroid to unit L2 length before casting.
    pub fn compute_centroid_f64(flat: &[f32], dim: usize, normalize_unit: bool) -> Vec<f32> {
        assert!(dim > 0, "DbC violation: embedding dim must be > 0");
        if flat.is_empty() {
            return vec![0.0; dim];
        }
        let n_rows = flat.len() / dim;
        let mut acc = vec![0.0_f64; dim];
        for row in flat.chunks_exact(dim) {
            for (d, &v) in row.iter().enumerate() {
                acc[d] += v as f64;
            }
        }
        let inv_n = 1.0 / (n_rows as f64);
        for v in &mut acc {
            *v *= inv_n;
        }
        if normalize_unit {
            let norm = acc.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 1e-12 {
                for v in &mut acc {
                    *v /= norm;
                }
            }
        }
        acc.into_iter().map(|v| v as f32).collect()
    }

    pub fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum()
    }

    pub fn collect_tier_map(
        tiers_lf: &LazyFrame,
        id_col: &str,
        tier_col: &str,
    ) -> AnyResult<FxHashMap<i32, i32>> {
        let df = tiers_lf
            .clone()
            .select([
                col(id_col).cast(DataType::Int32),
                col(tier_col).cast(DataType::Int32),
            ])
            .collect()?;
        assert_unique_keys_i32(&df, id_col, &format!("tier_map({id_col})"))?;
        let id_ca = df.column(id_col)?.i32()?;
        let tier_ca = df.column(tier_col)?.i32()?;
        let mut map = FxHashMap::default();
        for (id_opt, t_opt) in id_ca.iter().zip(tier_ca.iter()) {
            if let (Some(id), Some(t)) = (id_opt, t_opt) {
                map.insert(id, t);
            }
        }
        Ok(map)
    }

    pub fn build_evaluated_slates(
        analysis_type: AnalysisType,
        cache: &WarmStageCache,
        retrieval_cut_k: usize,
    ) -> Vec<SlateView> {
        let s1 = &cache.stage1;
        let mut slates = Vec::new();

        // Always evaluate full Stage-1 ANN slate (e.g. @100)
        slates.push(SlateView {
            tag: format!("retrieval_ann_{}", s1.num_candidates),
            top_k: s1.num_candidates,
            user_ids: s1.user_ids.clone(),
            movie_ids: s1.candidate_ids.clone(),
        });

        // Evaluate Stage-1 cut slate (e.g. @20) when smaller than num_candidates
        let cut_k = retrieval_cut_k.min(s1.num_candidates);
        if cut_k > 0 && cut_k < s1.num_candidates {
            let (u, m) = slice_slate_top_k(&s1.user_ids, &s1.candidate_ids, s1.num_candidates, cut_k, None);
            slates.push(SlateView {
                tag: format!("retrieval_ann_{}", cut_k),
                top_k: cut_k,
                user_ids: u,
                movie_ids: m,
            });
        }

        // Stage-2 GATv2 ranker slate (e.g. @20)
        if analysis_type.includes_stage2() {
            if let Some(s2) = &cache.stage2 {
                slates.push(SlateView {
                    tag: format!("ranker_{}", s2.ranker_top_k),
                    top_k: s2.ranker_top_k,
                    user_ids: s1.user_ids.clone(),
                    movie_ids: s2.movie_ids.clone(),
                });
            }
        }

        // Stage-3 apples-to-apples slates at eval_top_k (e.g. @5) on the exact Stage-3 cohort
        if analysis_type.includes_stage3() {
            if let (Some(s2), Some(s3)) = (&cache.stage2, &cache.stage3) {
                let k3 = s3.eval_top_k;
                let existing_tags: FxHashSet<String> =
                    slates.iter().map(|s| s.tag.clone()).collect();

                let s1_k3_tag = format!("retrieval_ann_{}", k3);
                if !existing_tags.contains(&s1_k3_tag) {
                    let (u_s1_k3, m_s1_k3) = slice_slate_top_k(
                        &s1.user_ids,
                        &s1.candidate_ids,
                        s1.num_candidates,
                        k3,
                        Some(&s3.user_indices),
                    );
                    slates.push(SlateView {
                        tag: s1_k3_tag,
                        top_k: k3,
                        user_ids: u_s1_k3,
                        movie_ids: m_s1_k3,
                    });
                }

                let s2_k3_tag = format!("ranker_{}", k3);
                if !existing_tags.contains(&s2_k3_tag) {
                    let (u_s2_k3, m_s2_k3) = slice_slate_top_k(
                        &s1.user_ids,
                        &s2.movie_ids,
                        s2.ranker_top_k,
                        k3,
                        Some(&s3.user_indices),
                    );
                    slates.push(SlateView {
                        tag: s2_k3_tag,
                        top_k: k3,
                        user_ids: u_s2_k3,
                        movie_ids: m_s2_k3,
                    });
                }

                slates.push(SlateView {
                    tag: format!("reranker_{}", k3),
                    top_k: k3,
                    user_ids: s3.user_ids.clone(),
                    movie_ids: s3.movie_ids.clone(),
                });
            }
        }

        slates
    }

    pub fn build_analysis_metadata(
        analysis_type: AnalysisType,
        q_ver: i64,
        r_ver: i64,
        rr_ver: i64,
        num_candidates: usize,
        ranker_top_k: Option<usize>,
        reranker_top_k: Option<usize>,
        reranker_quantize_mode: Option<String>,
        n_users_total: usize,
        stage3: Option<&Stage3Data>,
        evaluated_slates: Vec<String>,
    ) -> AnalysisMetadata {
        let (n_users_reranked_eval, reranker_active_rate) = match stage3 {
            Some(s3) => {
                let n_eval = s3.user_ids.len();
                let n_active = s3.reranked_indicators.iter().filter(|&&v| v == 1).count();
                let rate = if n_eval > 0 {
                    (n_active as f64) / (n_eval as f64)
                } else {
                    0.0
                };
                assert_in_range(rate, 0.0, 1.0, "reranker_active_rate");
                (Some(n_eval), Some(rate))
            }
            None => (None, None),
        };

        AnalysisMetadata {
            analysis_type: analysis_type.as_str().to_string(),
            query_version_num: q_ver,
            ranker_version_num: analysis_type.includes_stage2().then_some(r_ver),
            reranker_version_num: analysis_type.includes_stage3().then_some(rr_ver),
            num_candidates,
            ranker_top_k: analysis_type.includes_stage2().then_some(ranker_top_k).flatten(),
            reranker_top_k: analysis_type.includes_stage3().then_some(reranker_top_k).flatten(),
            reranker_quantize_mode: analysis_type
                .includes_stage3()
                .then_some(reranker_quantize_mode)
                .flatten(),
            n_users_total,
            n_users_reranked_eval,
            reranker_active_rate,
            evaluated_slates,
        }
    }

    // -------------------------------------------------------------------------
    // Single-Pass Live Stage Runners (Invoked At Most Once Per Cohort)
    // -------------------------------------------------------------------------

    async fn run_stage1_once(
        harness: &TestHarness,
        user_ids: &[i32],
        timestamps: &[i64],
        num_candidates: usize,
        searcher: &Searcher,
        user_history: &UserHistory,
    ) -> AnyResult<Stage1Data> {
        let ranker_ver_opt = harness
            .analysis_type
            .includes_stage2()
            .then_some(harness.ranker_version_num);
        let reranker_ver_opt = harness
            .analysis_type
            .includes_stage3()
            .then_some(harness.reranker_version_num);

        let tonic_req: Request<UsersRequest> = harness
            .orchestrator
            .get_users_request(
                user_ids,
                timestamps,
                Some(harness.query_version_num),
                ranker_ver_opt,
                reranker_ver_opt,
                Some(num_candidates as u32),
                None,
                None,
            )
            .await?;
        let users_req = tonic_req.into_inner();

        let resp: CandidatesResponse = harness
            .orchestrator
            ._approx_nearest_neighbors_impl(&users_req, None, user_history, searcher)
            .await?
            .into_inner();

        let n_users = resp.user_ids.len();
        assert_eq!(n_users, user_ids.len(), "Stage-1 returned mismatched user count");
        assert_eq!(
            resp.candidate_ids.len(),
            n_users * num_candidates,
            "Stage-1 candidate_ids length mismatch"
        );
        assert_eq!(
            resp.user_embeddings.len(),
            n_users * harness.tower_embed_len,
            "Stage-1 user_embeddings length mismatch"
        );

        Ok(Stage1Data {
            user_ids: resp.user_ids,
            timestamps: timestamps.to_vec(),
            user_embeddings: resp.user_embeddings,
            candidate_ids: resp.candidate_ids,
            num_candidates,
            embed_len: harness.tower_embed_len,
        })
    }

    async fn run_stage2_once(
        harness: &TestHarness,
        stage1: &Stage1Data,
        ranker_metadata: &RankerModelMetadata,
        searcher: &Searcher,
        user_history: &UserHistory,
    ) -> AnyResult<Stage2Data> {
        let n_users = stage1.user_ids.len();
        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;
        let out_features = ranker_metadata.out_features;
        let embed_len = stage1.embed_len;
        let batch_size = ranker_metadata.batch_size.max(1);

        assert_eq!(
            stage1.num_candidates, num_candidates,
            "Stage-2 requires stage1.num_candidates == ranker_metadata.num_candidates"
        );

        let labels = vec![1i32; batch_size.min(n_users) * num_candidates];
        let mut final_movie_ids = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_scores = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_user_reprs = Vec::with_capacity(n_users * out_features);
        let mut final_cand_reprs = Vec::with_capacity(n_users * ranker_top_k * out_features);

        for start in (0..n_users).step_by(batch_size) {
            let end = (start + batch_size).min(n_users);
            let n_chunk = end - start;

            let (raw_scores, batch_user_reprs, raw_cand_reprs) = harness
                .orchestrator
                ._make_ranker_request_single_batch(
                    &stage1.user_ids[start..end],
                    &stage1.timestamps[start..end],
                    &stage1.user_embeddings[start * embed_len..end * embed_len],
                    &stage1.candidate_ids[start * num_candidates..end * num_candidates],
                    &labels[..n_chunk * num_candidates],
                    ranker_metadata,
                    harness.ranker_version_num,
                    searcher,
                    user_history,
                )
                .await?;

            let (top_ids, top_scores, top_cand_reprs) = get_top_k_desc_diagnostic(
                n_chunk,
                &stage1.candidate_ids[start * num_candidates..end * num_candidates],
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

        Ok(Stage2Data {
            movie_ids: final_movie_ids,
            scores: final_scores,
            user_reprs: final_user_reprs,
            cand_reprs: final_cand_reprs,
            ranker_top_k,
            out_features,
        })
    }

    async fn run_stage3_once(
        harness: &TestHarness,
        stage1: &Stage1Data,
        stage2: &Stage2Data,
        ranker_metadata: &RankerModelMetadata,
        reranker_metadata: &RerankerModelMetadata,
        selected_indices: &[usize],
    ) -> AnyResult<Stage3Data> {
        assert_stage_cutoff_compatible(ranker_metadata.top_k, reranker_metadata.num_candidates);

        let ranker_top_k = stage2.ranker_top_k;
        let eval_top_k = reranker_metadata.eval_top_k;
        let out_features = stage2.out_features;
        let batch_size = resolve_reranker_batch_size(
            harness.reranker_batch_size_override,
            reranker_metadata.per_device_eval_batch_size,
        );

        let n_sel = selected_indices.len();
        let mut out_user_ids = Vec::with_capacity(n_sel);
        let mut out_movie_ids = Vec::with_capacity(n_sel * eval_top_k);
        let mut out_scores = Vec::with_capacity(n_sel * eval_top_k);
        let mut out_indicators = Vec::with_capacity(n_sel);

        let mut b_uids = Vec::with_capacity(batch_size);
        let mut b_ts = Vec::with_capacity(batch_size);
        let mut b_cands = Vec::with_capacity(batch_size * ranker_top_k);
        let mut b_scores = Vec::with_capacity(batch_size * ranker_top_k);
        let mut b_ureprs = Vec::with_capacity(batch_size * out_features);
        let mut b_creprs = Vec::with_capacity(batch_size * ranker_top_k * out_features);

        let t0 = Instant::now();
        for chunk in selected_indices.chunks(batch_size) {
            b_uids.clear();
            b_ts.clear();
            b_cands.clear();
            b_scores.clear();
            b_ureprs.clear();
            b_creprs.clear();

            for &idx in chunk {
                b_uids.push(stage1.user_ids[idx]);
                b_ts.push(stage1.timestamps[idx]);
                let m_start = idx * ranker_top_k;
                b_cands.extend_from_slice(&stage2.movie_ids[m_start..m_start + ranker_top_k]);
                b_scores.extend_from_slice(&stage2.scores[m_start..m_start + ranker_top_k]);
                let u_start = idx * out_features;
                b_ureprs.extend_from_slice(&stage2.user_reprs[u_start..u_start + out_features]);
                let c_start = idx * ranker_top_k * out_features;
                b_creprs.extend_from_slice(
                    &stage2.cand_reprs[c_start..c_start + ranker_top_k * out_features],
                );
            }

            let resp: RerankerResponse = harness
                .orchestrator
                ._make_reranker_request_single_batch(
                    &b_uids,
                    &b_ts,
                    &b_cands,
                    &b_scores,
                    &b_ureprs,
                    &b_creprs,
                    ranker_top_k,
                    Some(eval_top_k),
                    Some(harness.reranker_version_num),
                )
                .await?
                .into_inner();

            out_user_ids.extend_from_slice(&b_uids);
            out_movie_ids.extend_from_slice(&resp.movie_ids);
            out_scores.extend_from_slice(&resp.scores);
            out_indicators.extend_from_slice(&resp.reranked_indicators);
        }
        let total_inference_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(Stage3Data {
            user_indices: selected_indices.to_vec(),
            user_ids: out_user_ids,
            movie_ids: out_movie_ids,
            scores: out_scores,
            reranked_indicators: out_indicators,
            eval_top_k,
            total_inference_ms,
        })
    }

    // -------------------------------------------------------------------------
    // Live End-to-End Orchestration Entrypoint
    // -------------------------------------------------------------------------

    #[tokio::test(flavor = "multi_thread")]
    async fn test_analysis() -> AnyResult<()> {
        ensure_plotters_font_registered();
        let harness = TestHarness::new().await;
        let ctx = OfflineEvalContext::from_harness(&harness);

        let suffix = build_output_dir_suffix(
            harness.analysis_type,
            harness.query_version_num,
            harness.ranker_version_num,
            harness.reranker_version_num,
        );
        let bin_dir = get_bin_dir().expect("Failed to locate bin directory");
        let summary_dir = bin_dir.join(format!("post_training_analysis_{suffix}"));
        let parquet_dir = bin_dir.join(format!("parquet_metrics_{suffix}"));
        fs::create_dir_all(&summary_dir)?;
        fs::create_dir_all(&parquet_dir)?;

        let ranker_meta_choice = if harness.analysis_type.includes_stage2() {
            Some(VersionChoice::Version(harness.ranker_version_num))
        } else {
            None
        };
        let ranker_metadata = harness
            .orchestrator
            .get_or_fetch_ranker_metadata(ranker_meta_choice)
            .await?;

        let reranker_metadata = if harness.analysis_type.includes_stage3() {
            let meta = harness
                .orchestrator
                .get_or_fetch_reranker_metadata(Some(harness.reranker_version_num))
                .await?;
            assert_stage_cutoff_compatible(ranker_metadata.top_k, meta.num_candidates);
            Some(meta)
        } else {
            None
        };

        let num_candidates = ranker_metadata.num_candidates;
        let retrieval_cut_k = ranker_metadata.top_k;

        // Gather deterministic sorted warm test users and their first test timestamps
        let (mut user_ids, mut timestamps) =
            get_unique_user_and_first_timestamp(ctx.pos_test_df.clone())?;
        let mut pairs: Vec<(i32, i64)> = user_ids.drain(..).zip(timestamps.drain(..)).collect();
        pairs.sort_unstable_by_key(|&(u, _)| u);
        for (u, ts) in pairs {
            user_ids.push(u);
            timestamps.push(ts);
        }

        let searcher = harness.orchestrator._get_searcher();
        let user_history = harness.orchestrator._get_user_history();

        let stage1 = run_stage1_once(
            &harness,
            &user_ids,
            &timestamps,
            num_candidates,
            &searcher,
            &user_history,
        )
        .await?;

        let stage2 = if harness.analysis_type.includes_stage2() {
            Some(
                run_stage2_once(
                    &harness,
                    &stage1,
                    &ranker_metadata,
                    &searcher,
                    &user_history,
                )
                .await?,
            )
        } else {
            None
        };

        let stage3 = if let (Some(s2), Some(rr_meta)) = (&stage2, &reranker_metadata) {
            let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
            let cap = resolve_reranker_user_cap(
                &rr_meta.quantize_mode,
                false,
                harness.reranker_max_users_override,
            );
            let selected = select_stratified_prefix_indices(&stage1.user_ids, &user_tier_map, cap);
            Some(
                run_stage3_once(
                    &harness,
                    &stage1,
                    s2,
                    &ranker_metadata,
                    rr_meta,
                    &selected,
                )
                .await?,
            )
        } else {
            None
        };

        let cache = WarmStageCache {
            stage1,
            stage2,
            stage3,
        };
        let slates = build_evaluated_slates(harness.analysis_type, &cache, retrieval_cut_k);
        let slate_tags: Vec<String> = slates.iter().map(|s| s.tag.clone()).collect();

        let metadata = build_analysis_metadata(
            harness.analysis_type,
            harness.query_version_num,
            harness.ranker_version_num,
            harness.reranker_version_num,
            num_candidates,
            Some(ranker_metadata.top_k),
            reranker_metadata.as_ref().map(|m| m.eval_top_k),
            reranker_metadata.as_ref().map(|m| m.quantize_mode.clone()),
            cache.stage1.user_ids.len(),
            cache.stage3.as_ref(),
            slate_tags,
        );
        write_json_pretty(&summary_dir.join("analysis_metadata.json"), &metadata)?;

        // Suite 1: Data Shifts
        let data_shifts_json = analyze_data_shifts(&ctx, &summary_dir)?;

        // Suite 2: Stratified Accuracy (Warm)
        let mut stratified_map = JsonMap::new();
        for slate in &slates {
            let block = evaluate_stratified_metrics(
                &ctx,
                &ctx.pos_test_df,
                &ctx.user_tiers_df,
                &ctx.movie_tiers_df,
                ctx.num_catalog_movies,
                slate,
                "",
                &parquet_dir,
            )?;
            stratified_map.insert(slate.tag.clone(), block);
        }
        let stratified_json = JsonValue::Object(stratified_map);
        write_json_pretty(&summary_dir.join("stratified_metrics.json"), &stratified_json)?;

        // Suite 3: Coverage, Unbiased Gini, Entropy & Lorenz PNG
        let mut coverage_map = JsonMap::new();
        for slate in &slates {
            let block = evaluate_coverage_and_inequality(
                &ctx,
                slate,
                &summary_dir,
                &parquet_dir,
            )?;
            coverage_map.insert(slate.tag.clone(), block);
        }
        let coverage_json = JsonValue::Object(coverage_map);
        write_json_pretty(&summary_dir.join("coverage.json"), &coverage_json)?;

        // Suite 4: Popularity Bias
        let mut pop_bias_map = JsonMap::new();
        for slate in &slates {
            let block = evaluate_popularity_bias(&ctx, slate, &parquet_dir)?;
            pop_bias_map.insert(slate.tag.clone(), block);
        }
        let pop_bias_json = JsonValue::Object(pop_bias_map);
        write_json_pretty(&summary_dir.join("popularity_bias.json"), &pop_bias_json)?;

        // Suite 5: Inter-list & Intra-list Diversity
        let mut diversity_map = JsonMap::new();
        for slate in &slates {
            let block = evaluate_diversity(&ctx, slate, &parquet_dir)?;
            diversity_map.insert(slate.tag.clone(), block);
        }
        let diversity_json = JsonValue::Object(diversity_map);
        write_json_pretty(&summary_dir.join("diversity_metrics.json"), &diversity_json)?;

        // Suite 6a: Retrieval Embedding Hubness (all evaluated slates)
        let norm_tower_movies =
            l2_normalize_rows(&ctx.movie_catalog_embeddings, ctx.tower_embed_len);
        let norm_tower_users =
            l2_normalize_rows(&cache.stage1.user_embeddings, cache.stage1.embed_len);
        let user_centroid =
            compute_centroid_f64(&norm_tower_users, cache.stage1.embed_len, true);
        let mut emb_hubness_map = JsonMap::new();
        for slate in &slates {
            let block = evaluate_retrieval_hubness(
                &ctx,
                &norm_tower_movies,
                &user_centroid,
                slate,
                &parquet_dir,
            )?;
            emb_hubness_map.insert(slate.tag.clone(), block);
        }
        let emb_hubness_json = JsonValue::Object(emb_hubness_map);
        write_json_pretty(
            &summary_dir.join("embedding_hubness.json"),
            &emb_hubness_json,
        )?;

        // Suite 6b & 7a (Stage 2): Contextual Hubness & Stage 1->2 Rank Agreement
        let mut contextual_hubness_json: Option<JsonValue> = None;
        let mut rank_agreement_s1_s2_json: Option<JsonValue> = None;
        if let Some(s2) = &cache.stage2 {
            let ctx_hub = evaluate_contextual_hubness(
                &ctx,
                &cache.stage1.user_ids,
                s2,
                &summary_dir,
                &parquet_dir,
            )?;
            contextual_hubness_json = Some(ctx_hub);

            let (_, s1_cut_movies) = slice_slate_top_k(
                &cache.stage1.user_ids,
                &cache.stage1.candidate_ids,
                cache.stage1.num_candidates,
                s2.ranker_top_k,
                None,
            );
            let ra = evaluate_rank_agreement(
                &ctx,
                &cache.stage1.user_ids,
                &s1_cut_movies,
                &s2.movie_ids,
                s2.ranker_top_k,
                "",
                "Stage-1 ANN vs Stage-2 GATv2",
                &summary_dir,
                &parquet_dir,
            )?;
            rank_agreement_s1_s2_json = Some(ra);
        }

        // Suite 7b (Stage 3): Stage 2->3 Rank Agreement & Reranker Diagnostics
        let mut rank_agreement_s2_s3_json: Option<JsonValue> = None;
        let mut reranker_diag_json: Option<JsonValue> = None;
        if let (Some(s2), Some(s3)) = (&cache.stage2, &cache.stage3) {
            let (s2_u_k3, s2_m_k3) = slice_slate_top_k(
                &cache.stage1.user_ids,
                &s2.movie_ids,
                s2.ranker_top_k,
                s3.eval_top_k,
                Some(&s3.user_indices),
            );
            let ra_s3 = evaluate_rank_agreement(
                &ctx,
                &s2_u_k3,
                &s2_m_k3,
                &s3.movie_ids,
                s3.eval_top_k,
                "_reranker",
                "Stage-2 GATv2 vs Stage-3 Qwen2.5",
                &summary_dir,
                &parquet_dir,
            )?;
            rank_agreement_s2_s3_json = Some(ra_s3);

            let rr_diag = evaluate_reranker_diagnostics(
                &ctx,
                &s2_m_k3,
                s3,
                &summary_dir,
                &parquet_dir,
            )?;
            reranker_diag_json = Some(rr_diag);
        }

        // Suite 8: Cold-Start Simulations (Movies & Users)
        let cs_movies_json = run_cold_start_movies_simulation(
            &harness,
            &ctx,
            &cache,
            &ranker_metadata,
            reranker_metadata.as_deref(),
            &user_history,
            &summary_dir,
            &parquet_dir,
        )
        .await?;

        let cs_users_json = run_cold_start_users_simulation(
            &harness,
            &ctx,
            &ranker_metadata,
            reranker_metadata.as_deref(),
            &searcher,
            &user_history,
            &summary_dir,
            &parquet_dir,
        )
        .await?;

        // Suite 9: Hypersphere Geometry, Spherical Fidelity, Cross-Modality & 8 PNGs per Active Modality
        let mut hypersphere_map = JsonMap::new();
        let catalog_movie_ids: Vec<i32> = (0..(norm_tower_movies.len() / ctx.tower_embed_len))
            .map(|i| (ctx.min_movie_id + i) as i32)
            .collect();

        let twotower_geo = evaluate_hypersphere_geometry(
            &ctx,
            &cache.stage1.user_ids,
            &norm_tower_users,
            &catalog_movie_ids,
            &norm_tower_movies,
            cache.stage1.embed_len,
            "twotower",
            &parquet_dir,
        )?;
        hypersphere_map.insert("twotower".to_string(), twotower_geo);

        let twotower_cross = compute_cross_modality_geometry(
            &norm_tower_users,
            &norm_tower_movies,
            cache.stage1.embed_len,
        );
        let twotower_diag_json = json!({
            "TwoTower_embedding_summary": {
                "metrics": {
                    "n_users": cache.stage1.user_ids.len() as f64,
                    "n_movies": catalog_movie_ids.len() as f64,
                    "embed_len": cache.stage1.embed_len as f64,
                },
                "automated_conclusions": [
                    format!(
                        "TwoTower Cross-Modality Geometry: Modality Gap ||u_bar - m_bar||_2 = {:.4}, Mean User->Top1 Sim = {:.4}, Mean User->Top15 Sim = {:.4}.",
                        twotower_cross.modality_gap_l2,
                        twotower_cross.user_top1_movie_sim,
                        twotower_cross.user_top15_movie_sim
                    )
                ]
            },
            "cross_modality_geometry": twotower_cross.to_json(),
        });
        write_json_pretty(
            &summary_dir.join("twotower_embedding_diagnostics.json"),
            &twotower_diag_json,
        )?;

        let emb_plot_dir = summary_dir.join("embedding_plots");
        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
        let movie_tier_map = collect_tier_map(&ctx.movie_tiers_df, "movie_id", "movie_tier")?;
        let _ = render_embedding_diagnostic_suite(
            &cache.stage1.user_ids,
            &norm_tower_users,
            &catalog_movie_ids,
            &norm_tower_movies,
            cache.stage1.embed_len,
            &user_tier_map,
            &movie_tier_map,
            &twotower_cross,
            &emb_plot_dir,
            "tower_embed",
            800,
        )?;

        let mut gatv2_fidelity_json: Option<JsonValue> = None;
        if let Some(s2) = &cache.stage2 {
            let (movie_fid, dedup_m_ids, dedup_m_embs) = compute_spherical_fidelity(
                &s2.movie_ids,
                &s2.cand_reprs,
                s2.out_features,
                "movie",
            );
            let (user_fid, dedup_u_ids, dedup_u_embs) = compute_spherical_fidelity(
                &cache.stage1.user_ids,
                &s2.user_reprs,
                s2.out_features,
                "user",
            );
            let gatv2_geo = evaluate_hypersphere_geometry(
                &ctx,
                &dedup_u_ids,
                &dedup_u_embs,
                &dedup_m_ids,
                &dedup_m_embs,
                s2.out_features,
                "gatv2",
                &parquet_dir,
            )?;
            hypersphere_map.insert("gatv2".to_string(), gatv2_geo);

            let gatv2_cross = compute_cross_modality_geometry(
                &dedup_u_embs,
                &dedup_m_embs,
                s2.out_features,
            );
            let fidelity_payload = json!({
                "GATv2_spherical_fidelity_movie": movie_fid,
                "GATv2_spherical_fidelity_user": user_fid,
                "cross_modality_geometry": gatv2_cross.to_json(),
            });
            write_json_pretty(
                &summary_dir.join("gatv2_spherical_fidelity.json"),
                &fidelity_payload,
            )?;
            gatv2_fidelity_json = Some(fidelity_payload);

            let _ = render_embedding_diagnostic_suite(
                &dedup_u_ids,
                &dedup_u_embs,
                &dedup_m_ids,
                &dedup_m_embs,
                s2.out_features,
                &user_tier_map,
                &movie_tier_map,
                &gatv2_cross,
                &emb_plot_dir,
                "gatv2_embed",
                800,
            )?;
        }

        let hypersphere_json = JsonValue::Object(hypersphere_map);
        write_json_pretty(
            &summary_dir.join("hypersphere_geometry.json"),
            &hypersphere_json,
        )?;

        // Suite 10: Cross-Metric Analysis & Master Rollup
        let cross_metric_json = build_cross_metric_analysis(
            harness.analysis_type,
            num_candidates,
            ranker_metadata.top_k,
            reranker_metadata.as_ref().map(|m| m.eval_top_k),
            &stratified_json,
            &coverage_json,
            &emb_hubness_json,
            contextual_hubness_json.as_ref(),
            rank_agreement_s1_s2_json.as_ref(),
            rank_agreement_s2_s3_json.as_ref(),
            reranker_diag_json.as_ref(),
            &cs_movies_json,
            &cs_users_json,
            &hypersphere_json,
            &summary_dir,
        )?;

        write_master_summary_rollups(
            &summary_dir,
            &metadata,
            &data_shifts_json,
            &stratified_json,
            &coverage_json,
            &pop_bias_json,
            &diversity_json,
            &emb_hubness_json,
            contextual_hubness_json.as_ref(),
            rank_agreement_s1_s2_json.as_ref(),
            rank_agreement_s2_s3_json.as_ref(),
            reranker_diag_json.as_ref(),
            &cs_movies_json,
            &cs_users_json,
            &twotower_diag_json,
            gatv2_fidelity_json.as_ref(),
            &hypersphere_json,
            &cross_metric_json,
        )?;

        println!("{}", format_output_location_banner(&summary_dir, &parquet_dir));

        Ok(())
    }

    // =========================================================================
    // SLICE 2: DATA SHIFTS, STRATIFIED ACCURACY, COVERAGE/GINI/LORENZ,
    //          POPULARITY BIAS & DIVERSITY (PURE OFFLINE CORE)
    // =========================================================================

    fn normalize_3(counts: [f64; 3]) -> [f64; 3] {
        let sum = counts[0] + counts[1] + counts[2];
        if sum <= 0.0 {
            [0.0, 0.0, 0.0]
        } else {
            [counts[0] / sum, counts[1] / sum, counts[2] / sum]
        }
    }

    fn count_tiers_via_left_join(
        ratings_lf: &LazyFrame,
        tiers_lf: &LazyFrame,
        key_col: &str,
        tier_col: &str,
        context: &str,
    ) -> AnyResult<([u64; 3], usize)> {
        let base_df = ratings_lf
            .clone()
            .select([col(key_col).cast(DataType::Int32)])
            .collect()?;
        let n_before = base_df.height();

        let tiers_df = tiers_lf
            .clone()
            .select([
                col(key_col).cast(DataType::Int32),
                col(tier_col).cast(DataType::Int32),
            ])
            .collect()?;
        assert_unique_keys_i32(&tiers_df, key_col, context)?;

        let joined = base_df
            .lazy()
            .left_join(tiers_df.lazy(), col(key_col), col(key_col))
            .collect()?;
        assert_join_cardinality_preserved(n_before, joined.height(), context);

        let tier_ca = joined.column(tier_col)?.i32()?;
        let mut counts = [0u64; 3];
        for t in tier_ca.iter().flatten() {
            if (0..=2).contains(&t) {
                counts[t as usize] += 1;
            }
        }
        Ok((counts, n_before))
    }

    /// Suite 1: Evaluates Data Shift EMDs across catalog, train, val, and test splits,
    /// writes `data_shifts.json`, and returns the JSON payload.
    pub fn analyze_data_shifts(
        ctx: &OfflineEvalContext,
        summary_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let mut out = JsonMap::new();

        // Catalog movie-tier counts & distribution
        let m_tiers_df = ctx
            .movie_tiers_df
            .clone()
            .select([
                col("movie_id").cast(DataType::Int32),
                col("movie_tier").cast(DataType::Int32),
            ])
            .collect()?;
        assert_unique_keys_i32(&m_tiers_df, "movie_id", "data_shifts.movie_tiers")?;
        let mut cat_counts = [0u64; 3];
        for t in m_tiers_df.column("movie_tier")?.i32()?.iter().flatten() {
            if (0..=2).contains(&t) {
                cat_counts[t as usize] += 1;
            }
        }
        let cat_dist = normalize_3([cat_counts[0] as f64, cat_counts[1] as f64, cat_counts[2] as f64]);
        for t in 0..3 {
            out.insert(format!("movie_tier_{t}_catalog_counts"), json!(cat_counts[t]));
        }
        out.insert("movie_tier_catalog_distribution".to_string(), json!(cat_dist));

        let splits: [(&str, &LazyFrame, &LazyFrame); 3] = [
            ("train", &ctx.full_train_df, &ctx.pos_train_df),
            ("val", &ctx.full_val_df, &ctx.pos_val_df),
            ("test", &ctx.full_test_df, &ctx.pos_test_df),
        ];

        let mut p_x_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut p_y_given_x_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut p_y_map: HashMap<&str, f64> = HashMap::new();
        let mut movie_dist_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut user_dist_map: HashMap<&str, [f64; 3]> = HashMap::new();
        movie_dist_map.insert("catalog", cat_dist);

        for (name, full_lf, pos_lf) in splits {
            let (full_m_counts, full_height) = count_tiers_via_left_join(
                full_lf,
                &ctx.movie_tiers_df,
                "movie_id",
                "movie_tier",
                &format!("data_shifts.full_{name}_movies"),
            )?;
            let p_x = normalize_3([
                full_m_counts[0] as f64,
                full_m_counts[1] as f64,
                full_m_counts[2] as f64,
            ]);
            out.insert(format!("P_X_{name}"), json!(p_x));
            p_x_map.insert(name, p_x);

            let (pos_m_counts, pos_height) = count_tiers_via_left_join(
                pos_lf,
                &ctx.movie_tiers_df,
                "movie_id",
                "movie_tier",
                &format!("data_shifts.pos_{name}_movies"),
            )?;

            let mut hit_rates = [0.0_f64; 3];
            for t in 0..3 {
                hit_rates[t] = if full_m_counts[t] > 0 {
                    (pos_m_counts[t] as f64) / (full_m_counts[t] as f64)
                } else {
                    0.0
                };
                assert_in_range(hit_rates[t], 0.0, 1.0, &format!("P_Y_given_X_raw_{name}[{t}]"));
            }
            let norm_hit_rates = normalize_3(hit_rates);
            out.insert(format!("P_Y_given_X_raw_{name}"), json!(hit_rates));
            out.insert(format!("P_Y|X_{name}"), json!(norm_hit_rates));
            p_y_given_x_map.insert(name, norm_hit_rates);

            let p_y = (pos_height as f64) / (full_height.max(1) as f64);
            assert_in_range(p_y, 0.0, 1.0, &format!("P_Y_{name}"));
            out.insert(format!("P_Y_{name}"), json!(p_y));
            p_y_map.insert(name, p_y);

            let pos_m_dist = normalize_3([
                pos_m_counts[0] as f64,
                pos_m_counts[1] as f64,
                pos_m_counts[2] as f64,
            ]);
            for t in 0..3 {
                out.insert(format!("movie_tier_{t}_{name}_counts"), json!(pos_m_counts[t]));
            }
            out.insert(format!("P_X|Y1_{name}"), json!(pos_m_dist));
            out.insert(format!("movie_tier_{name}_distribution"), json!(pos_m_dist));
            movie_dist_map.insert(name, pos_m_dist);

            let (pos_u_counts, _) = count_tiers_via_left_join(
                pos_lf,
                &ctx.user_tiers_df,
                "user_id",
                "user_tier",
                &format!("data_shifts.pos_{name}_users"),
            )?;
            let pos_u_dist = normalize_3([
                pos_u_counts[0] as f64,
                pos_u_counts[1] as f64,
                pos_u_counts[2] as f64,
            ]);
            for t in 0..3 {
                out.insert(format!("user_tier_{t}_{name}_counts"), json!(pos_u_counts[t]));
            }
            out.insert(format!("user_tier_{name}_distribution"), json!(pos_u_dist));
            user_dist_map.insert(name, pos_u_dist);
        }

        let split_pairs = [("train", "val"), ("val", "test"), ("train", "test")];
        let mut emd_vals: HashMap<String, f64> = HashMap::new();

        for (a, b) in split_pairs {
            let e_px = calc_normalized_emd_3(&p_x_map[a], &p_x_map[b]);
            assert_in_range(e_px, 0.0, 1.0, &format!("P_X_emd_{a}_to_{b}"));
            out.insert(format!("P_X_emd_{a}_to_{b}"), json!(e_px));
            emd_vals.insert(format!("P_X_emd_{a}_to_{b}"), e_px);

            let e_pyx = calc_normalized_emd_3(&p_y_given_x_map[a], &p_y_given_x_map[b]);
            assert_in_range(e_pyx, 0.0, 1.0, &format!("P_Y|X_emd_{a}_to_{b}"));
            out.insert(format!("P_Y|X_emd_{a}_to_{b}"), json!(e_pyx));
            emd_vals.insert(format!("P_Y|X_emd_{a}_to_{b}"), e_pyx);

            let e_u = calc_normalized_emd_3(&user_dist_map[a], &user_dist_map[b]);
            assert_in_range(e_u, 0.0, 1.0, &format!("user_tier_emd_{a}_to_{b}"));
            out.insert(format!("user_tier_emd_{a}_to_{b}"), json!(e_u));
            emd_vals.insert(format!("user_tier_emd_{a}_to_{b}"), e_u);
        }

        for (a, b) in [
            ("train", "val"),
            ("val", "test"),
            ("train", "test"),
            ("catalog", "train"),
        ] {
            let e_m = calc_normalized_emd_3(&movie_dist_map[a], &movie_dist_map[b]);
            assert_in_range(e_m, 0.0, 1.0, &format!("movie_tier_emd_{a}_to_{b}"));
            out.insert(format!("movie_tier_emd_{a}_to_{b}"), json!(e_m));
            emd_vals.insert(format!("movie_tier_emd_{a}_to_{b}"), e_m);
        }

        // Automated Conclusions (100% parity with reference/retrieval_post_training_analysis.py)
        let mut conclusions = Vec::new();
        if !ctx.has_full_test_split {
            conclusions.push(
                "NOTE: Optional `test_3`/`test_disliked` splits were unavailable; `full_test_df` reflects positive-only test ratings (P(Y=1) and P(Y|X) shift taxonomy evaluated on train->val)."
                    .to_string(),
            );
        }

        let m_tv = emd_vals["movie_tier_emd_train_to_val"];
        let m_tt = emd_vals["movie_tier_emd_train_to_test"];
        let max_m_drift = m_tv.max(m_tt);
        if max_m_drift < 0.015 {
            conclusions.push(format!(
                "MOVIE TIER STABILITY EXCELLENT: Minimal drift across dataset splits (Train-Test EMD: {m_tt:.4}). Popularity profile is well-balanced across splits."
            ));
        } else if max_m_drift < 0.04 {
            conclusions.push(format!(
                "MODERATE MOVIE TIER DRIFT: Slight popularity shift across splits (Train-Test EMD: {m_tt:.4}), typical for temporal evaluation splits."
            ));
        } else {
            conclusions.push(format!(
                "HIGH MOVIE TIER DRIFT WARNING: Significant item popularity shift between Train and Test splits (Train-Test EMD: {m_tt:.4}). Evaluation may be biased."
            ));
        }

        let u_tv = emd_vals["user_tier_emd_train_to_val"];
        let u_tt = emd_vals["user_tier_emd_train_to_test"];
        let max_u_drift = u_tv.max(u_tt);
        if max_u_drift < 0.015 {
            conclusions.push(format!(
                "USER TIER STABILITY EXCELLENT: Activity profile distribution remains consistent across splits (Train-Test EMD: {u_tt:.4})."
            ));
        } else if max_u_drift < 0.04 {
            conclusions.push(format!(
                "MODERATE USER TIER DRIFT: Mild activity profile shift between Train and Test (Train-Test EMD: {u_tt:.4})."
            ));
        } else {
            conclusions.push(format!(
                "HIGH USER TIER DRIFT WARNING: Power vs. light user ratio changes significantly in evaluation splits (Train-Test EMD: {u_tt:.4})."
            ));
        }

        let cat_tr_emd = emd_vals["movie_tier_emd_catalog_to_train"];
        if cat_tr_emd > 0.025 {
            conclusions.push(format!(
                "EXPECTED INTERACTION POPULARITY BIAS: Catalog vs. Train EMD is {cat_tr_emd:.4}. Training interactions heavily concentrate on popular head (Tier 0) items relative to catalog availability."
            ));
        } else {
            conclusions.push(format!(
                "UNUSUAL UNIFORM CATALOG COVERAGE: Catalog vs. Train EMD is low ({cat_tr_emd:.4}), indicating interactions are surprisingly evenly spread across all item tiers."
            ));
        }

        let px_tv = emd_vals["P_X_emd_train_to_val"];
        let px_tt = if ctx.has_full_test_split {
            emd_vals["P_X_emd_train_to_test"]
        } else {
            px_tv
        };
        let pyx_tv = emd_vals["P_Y|X_emd_train_to_val"];
        let pyx_tt = if ctx.has_full_test_split {
            emd_vals["P_Y|X_emd_train_to_test"]
        } else {
            pyx_tv
        };
        let py_tv = (p_y_map["train"] - p_y_map["val"]).abs();
        let py_tt = if ctx.has_full_test_split {
            (p_y_map["train"] - p_y_map["test"]).abs()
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
                    "{label_desc} STABILITY EXCELLENT: Distribution remains consistent across splits (Train-Test {unit}: {tt:.4})."
                ));
            } else if max_d < 0.04 {
                conclusions.push(format!(
                    "{label_desc} MODERATE DRIFT: Mild temporal shift across splits (Train-Test {unit}: {tt:.4})."
                ));
            } else {
                conclusions.push(format!(
                    "{label_desc} HIGH DRIFT WARNING: Significant shift between Train and Test splits (Train-Test {unit}: {tt:.4})."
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
        let payload = JsonValue::Object(out);
        write_json_pretty(&summary_dir.join("data_shifts.json"), &payload)?;
        Ok(payload)
    }

    // -------------------------------------------------------------------------
    // Suite 2: Stratified Accuracy & Ranking (Recall, Precision, NDCG, MRR)
    // -------------------------------------------------------------------------

    fn build_idcg_table(top_k: usize) -> Vec<f64> {
        let mut table = vec![0.0_f64; top_k + 1];
        for r in 1..=top_k {
            table[r] = table[r - 1] + 1.0 / ((r as f64) + 1.0).log2();
        }
        table
    }

    /// Suite 2: Evaluates Global, User-Tier, and null-masked Movie-Tier Recall, Precision,
    /// NDCG, and MRR@K vs. analytical random baselines. Writes per-user Parquet matching
    /// `compare_post_training_analysis.rs` (`PARQUET_TEST_SPECS`) and returns the JSON tag block.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_stratified_metrics(
        _ctx: &OfflineEvalContext,
        pos_gt_df: &LazyFrame,
        user_tiers_lf: &LazyFrame,
        movie_tiers_lf: &LazyFrame,
        catalog_size: usize,
        slate: &SlateView,
        parquet_suffix: &str,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let top_k = slate.top_k;
        let n_users = slate.user_ids.len();
        assert!(top_k > 0, "DbC violation: top_k must be > 0");
        assert!(catalog_size > 0, "DbC violation: catalog_size must be > 0");
        assert_eq!(slate.movie_ids.len(), n_users * top_k);

        let user_tier_map = collect_tier_map(user_tiers_lf, "user_id", "user_tier")?;
        let movie_tier_map = collect_tier_map(movie_tiers_lf, "movie_id", "movie_tier")?;

        // Build per-user ground-truth positive sets (deduplicated per user)
        let gt_df = pos_gt_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;
        let gt_u_ca = gt_df.column("user_id")?.i32()?;
        let gt_m_ca = gt_df.column("movie_id")?.i32()?;

        let mut user_gt: FxHashMap<i32, FxHashSet<i32>> = FxHashMap::default();
        for (u_opt, m_opt) in gt_u_ca.iter().zip(gt_m_ca.iter()) {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                user_gt.entry(u).or_default().insert(m);
            }
        }

        let idcg_table = build_idcg_table(top_k);
        let idcg_k = idcg_table[top_k];
        let cat_f = catalog_size as f64;
        let expected_random_recall = ((top_k as f64) / cat_f).min(1.0);

        let mut col_user_id: Vec<i32> = Vec::with_capacity(n_users);
        let mut col_user_tier: Vec<i32> = Vec::with_capacity(n_users);
        let mut col_total_pos: Vec<u32> = Vec::with_capacity(n_users);
        let mut col_hits_global: Vec<u32> = Vec::with_capacity(n_users);
        let mut col_dcg_global: Vec<f64> = Vec::with_capacity(n_users);
        let mut col_idcg_global: Vec<f64> = Vec::with_capacity(n_users);
        let mut col_recall_global: Vec<f64> = Vec::with_capacity(n_users);
        let mut col_precision_global: Vec<f64> = Vec::with_capacity(n_users);
        let mut col_ndcg_global: Vec<f64> = Vec::with_capacity(n_users);
        let mut col_rr_global: Vec<f64> = Vec::with_capacity(n_users);

        let mut col_gt_pos_tier: [Vec<u32>; 3] = [
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
        ];
        let mut col_recall_tier: [Vec<Option<f64>>; 3] = [
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
        ];
        let mut col_precision_tier: [Vec<Option<f64>>; 3] = [
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
        ];
        let mut col_ndcg_tier: [Vec<Option<f64>>; 3] = [
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
        ];
        let mut col_rr_tier: [Vec<Option<f64>>; 3] = [
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
            Vec::with_capacity(n_users),
        ];
        let mut col_rand_recall: Vec<f64> = Vec::with_capacity(n_users);
        let mut col_rand_precision: Vec<f64> = Vec::with_capacity(n_users);
        let mut col_rand_ndcg: Vec<f64> = Vec::with_capacity(n_users);

        let mut seen_in_slate: FxHashSet<i32> = FxHashSet::default();

        for (u_idx, &uid) in slate.user_ids.iter().enumerate() {
            let Some(gt_set) = user_gt.get(&uid) else {
                continue;
            };
            let n_pos = gt_set.len();
            if n_pos == 0 {
                continue;
            }

            let mut gt_tier_counts = [0usize; 3];
            for &m_id in gt_set {
                if let Some(&t) = movie_tier_map.get(&m_id) {
                    if (0..=2).contains(&t) {
                        gt_tier_counts[t as usize] += 1;
                    }
                }
            }

            let row_slice = &slate.movie_ids[u_idx * top_k..(u_idx + 1) * top_k];
            seen_in_slate.clear();

            let mut hits_g = 0usize;
            let mut dcg_g = 0.0_f64;
            let mut rr_g = 0.0_f64;

            let mut hits_t = [0usize; 3];
            let mut dcg_t = [0.0_f64; 3];
            let mut rr_t = [0.0_f64; 3];

            for (pos0, &m_id) in row_slice.iter().enumerate() {
                if !seen_in_slate.insert(m_id) {
                    continue;
                }
                if gt_set.contains(&m_id) {
                    let rank = (pos0 + 1) as f64;
                    let disc = 1.0 / (rank + 1.0).log2();
                    let inv_rank = 1.0 / rank;

                    hits_g += 1;
                    dcg_g += disc;
                    if inv_rank > rr_g {
                        rr_g = inv_rank;
                    }

                    if let Some(&mt) = movie_tier_map.get(&m_id) {
                        if (0..=2).contains(&mt) {
                            let ti = mt as usize;
                            hits_t[ti] += 1;
                            dcg_t[ti] += disc;
                            if inv_rank > rr_t[ti] {
                                rr_t[ti] = inv_rank;
                            }
                        }
                    }
                }
            }

            let idcg_g = idcg_table[n_pos.min(top_k)];
            let rec_g = (hits_g as f64) / (n_pos as f64);
            let prec_g = (hits_g as f64) / (top_k as f64);
            let ndcg_g = if idcg_g > 0.0 { dcg_g / idcg_g } else { 0.0 };

            assert_in_range(rec_g, 0.0, 1.0, "recall_global");
            assert_in_range(prec_g, 0.0, 1.0, "precision_global");
            assert_in_range(ndcg_g, 0.0, 1.0, "ndcg_global");
            assert_in_range(rr_g, 0.0, 1.0, "rr_global");

            let rand_prec = ((n_pos as f64) / cat_f).min(1.0);
            let rand_dcg = ((n_pos as f64) / cat_f) * idcg_k;
            let rand_ndcg = if idcg_g > 0.0 {
                (rand_dcg / idcg_g).min(1.0)
            } else {
                0.0
            };

            col_user_id.push(uid);
            col_user_tier.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            col_total_pos.push(n_pos as u32);
            col_hits_global.push(hits_g as u32);
            col_dcg_global.push(dcg_g);
            col_idcg_global.push(idcg_g);
            col_recall_global.push(rec_g);
            col_precision_global.push(prec_g);
            col_ndcg_global.push(ndcg_g);
            col_rr_global.push(rr_g);
            col_rand_recall.push(expected_random_recall);
            col_rand_precision.push(rand_prec);
            col_rand_ndcg.push(rand_ndcg);

            for t in 0..3 {
                let gt_ct = gt_tier_counts[t];
                col_gt_pos_tier[t].push(gt_ct as u32);
                if gt_ct == 0 {
                    // Strict null-masking so users without positives in tier t never dilute tier mean
                    col_recall_tier[t].push(None);
                    col_precision_tier[t].push(None);
                    col_ndcg_tier[t].push(None);
                    col_rr_tier[t].push(None);
                } else {
                    let rt = (hits_t[t] as f64) / (gt_ct as f64);
                    let pt = (hits_t[t] as f64) / (top_k as f64);
                    let idcg_tier = idcg_table[gt_ct.min(top_k)];
                    let nt = if idcg_tier > 0.0 {
                        dcg_t[t] / idcg_tier
                    } else {
                        0.0
                    };
                    assert_in_range(rt, 0.0, 1.0, &format!("recall_tier_{t}"));
                    assert_in_range(pt, 0.0, 1.0, &format!("precision_tier_{t}"));
                    assert_in_range(nt, 0.0, 1.0, &format!("ndcg_tier_{t}"));
                    assert_in_range(rr_t[t], 0.0, 1.0, &format!("rr_tier_{t}"));

                    col_recall_tier[t].push(Some(rt));
                    col_precision_tier[t].push(Some(pt));
                    col_ndcg_tier[t].push(Some(nt));
                    col_rr_tier[t].push(Some(rr_t[t]));
                }
            }
        }

        let n_eval = col_user_id.len();
        let mut out_df = DataFrame::new(
            n_eval,
            vec![
                Column::new("user_id".into(), &col_user_id),
                Column::new("user_tier".into(), &col_user_tier),
                Column::new("total_positives".into(), &col_total_pos),
                Column::new("hits_global".into(), &col_hits_global),
                Column::new("dcg_global".into(), &col_dcg_global),
                Column::new("idcg_global".into(), &col_idcg_global),
                Column::new("recall_global".into(), &col_recall_global),
                Column::new("precision_global".into(), &col_precision_global),
                Column::new("ndcg_global".into(), &col_ndcg_global),
                Column::new("rr_global".into(), &col_rr_global),
                Column::new("gt_pos_tier_0".into(), &col_gt_pos_tier[0]),
                Column::new("gt_pos_tier_1".into(), &col_gt_pos_tier[1]),
                Column::new("gt_pos_tier_2".into(), &col_gt_pos_tier[2]),
                Column::new("recall_tier_0".into(), &col_recall_tier[0]),
                Column::new("recall_tier_1".into(), &col_recall_tier[1]),
                Column::new("recall_tier_2".into(), &col_recall_tier[2]),
                Column::new("precision_tier_0".into(), &col_precision_tier[0]),
                Column::new("precision_tier_1".into(), &col_precision_tier[1]),
                Column::new("precision_tier_2".into(), &col_precision_tier[2]),
                Column::new("ndcg_tier_0".into(), &col_ndcg_tier[0]),
                Column::new("ndcg_tier_1".into(), &col_ndcg_tier[1]),
                Column::new("ndcg_tier_2".into(), &col_ndcg_tier[2]),
                Column::new("rr_tier_0".into(), &col_rr_tier[0]),
                Column::new("rr_tier_1".into(), &col_rr_tier[1]),
                Column::new("rr_tier_2".into(), &col_rr_tier[2]),
                Column::new("expected_random_recall".into(), &col_rand_recall),
                Column::new("expected_random_precision".into(), &col_rand_precision),
                Column::new("expected_random_ndcg".into(), &col_rand_ndcg),
            ],
        )?;

        let pq_name = format!(
            "stratified_metrics_top_{}_{}{}.parquet",
            top_k, slate.tag, parquet_suffix
        );
        write_parquet_file(&parquet_dir.join(pq_name), &mut out_df)?;

        // Aggregate summary JSON metrics matching compare_post_training_analysis.rs
        let (rec_mean, rec_std) = mean_std_f64(&col_recall_global);
        let (prec_mean, prec_std) = mean_std_f64(&col_precision_global);
        let (ndcg_mean, ndcg_std) = mean_std_f64(&col_ndcg_global);
        let (mrr_mean, mrr_std) = mean_std_f64(&col_rr_global);
        let (rand_rec_mean, _) = mean_std_f64(&col_rand_recall);
        let (rand_prec_mean, _) = mean_std_f64(&col_rand_precision);
        let (rand_ndcg_mean, rand_ndcg_std) = mean_std_f64(&col_rand_ndcg);

        let mut metrics = JsonMap::new();
        metrics.insert("n_samples_global".to_string(), json!(n_eval as f64));
        metrics.insert(format!("recall_at_{top_k}_mean"), json!(rec_mean));
        metrics.insert(format!("recall_at_{top_k}_std"), json!(rec_std));
        metrics.insert(format!("precision_at_{top_k}_mean"), json!(prec_mean));
        metrics.insert(format!("precision_at_{top_k}_std"), json!(prec_std));
        metrics.insert(format!("ndcg_at_{top_k}_mean"), json!(ndcg_mean));
        metrics.insert(format!("ndcg_at_{top_k}_std"), json!(ndcg_std));
        metrics.insert(format!("mrr_at_{top_k}_mean"), json!(mrr_mean));
        metrics.insert(format!("mrr_at_{top_k}_std"), json!(mrr_std));
        metrics.insert(format!("recall_at_{top_k}_mean_random"), json!(rand_rec_mean));
        metrics.insert(format!("precision_at_{top_k}_mean_random"), json!(rand_prec_mean));
        metrics.insert(format!("ndcg_at_{top_k}_mean_random"), json!(rand_ndcg_mean));
        metrics.insert(format!("ndcg_at_{top_k}_std_random"), json!(rand_ndcg_std));

        let mut u_rec_means = [0.0_f64; 3];
        let mut u_ndcg_means = [0.0_f64; 3];
        let mut m_ndcg_means = [0.0_f64; 3];

        for t in 0..3 {
            let mut ur = Vec::new();
            let mut up = Vec::new();
            let mut un = Vec::new();
            let mut um = Vec::new();
            for i in 0..n_eval {
                if col_user_tier[i] == t as i32 {
                    ur.push(col_recall_global[i]);
                    up.push(col_precision_global[i]);
                    un.push(col_ndcg_global[i]);
                    um.push(col_rr_global[i]);
                }
            }
            let (urm, urs) = mean_std_f64(&ur);
            let (upm, ups) = mean_std_f64(&up);
            let (unm, uns) = mean_std_f64(&un);
            let (umm, ums) = mean_std_f64(&um);
            u_rec_means[t] = urm;
            u_ndcg_means[t] = unm;

            metrics.insert(format!("n_samples_user_tier_{t}"), json!(ur.len() as f64));
            metrics.insert(format!("recall_at_{top_k}_mean_user_tier_{t}"), json!(urm));
            metrics.insert(format!("recall_at_{top_k}_std_user_tier_{t}"), json!(urs));
            metrics.insert(format!("precision_at_{top_k}_mean_user_tier_{t}"), json!(upm));
            metrics.insert(format!("precision_at_{top_k}_std_user_tier_{t}"), json!(ups));
            metrics.insert(format!("ndcg_at_{top_k}_mean_user_tier_{t}"), json!(unm));
            metrics.insert(format!("ndcg_at_{top_k}_std_user_tier_{t}"), json!(uns));
            metrics.insert(format!("mrr_at_{top_k}_mean_user_tier_{t}"), json!(umm));
            metrics.insert(format!("mrr_at_{top_k}_std_user_tier_{t}"), json!(ums));

            let mr: Vec<f64> = col_recall_tier[t].iter().copied().flatten().collect();
            let mp: Vec<f64> = col_precision_tier[t].iter().copied().flatten().collect();
            let mn: Vec<f64> = col_ndcg_tier[t].iter().copied().flatten().collect();
            let mm: Vec<f64> = col_rr_tier[t].iter().copied().flatten().collect();
            let (mrm, _) = mean_std_f64(&mr);
            let (mpm, _) = mean_std_f64(&mp);
            let (mnm, _) = mean_std_f64(&mn);
            let (mmm, _) = mean_std_f64(&mm);
            m_ndcg_means[t] = mnm;

            metrics.insert(format!("n_samples_movie_tier_{t}"), json!(mr.len() as f64));
            metrics.insert(format!("recall_at_{top_k}_mean_movie_tier_{t}"), json!(mrm));
            metrics.insert(format!("precision_at_{top_k}_mean_movie_tier_{t}"), json!(mpm));
            metrics.insert(format!("ndcg_at_{top_k}_mean_movie_tier_{t}"), json!(mnm));
            metrics.insert(format!("mrr_at_{top_k}_mean_movie_tier_{t}"), json!(mmm));
        }

        // Automated Conclusions (Recall, Precision, MRR surfacing, User-tier, Movie-tier)
        let mut conclusions = Vec::new();
        if rec_mean > rand_rec_mean * 3.0 {
            conclusions.push(format!(
                "STRONG RECALL LIFT [{}]: Global Recall@{} ({:.1}%) heavily outperforms the random expected baseline ({:.1}%). The model extracts meaningful semantic signal.",
                slate.tag, top_k, rec_mean * 100.0, rand_rec_mean * 100.0
            ));
        } else if rec_mean > rand_rec_mean {
            conclusions.push(format!(
                "MODERATE RECALL LIFT [{}]: Global Recall@{} ({:.1}%) beats the random baseline ({:.1}%), with room for improvement.",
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
                "STRONG PRECISION LIFT [{}]: Global Precision@{} ({:.2}%) heavily outperforms random ({:.2}%), indicating high relevance density.",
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
                "STRONG TOP-RANK SURFACING (MRR) [{}]: Global MRR@{} is {:.4} (> 0.50, placing the first relevant item inside the top-2 slots on average).",
                slate.tag, top_k, mrr_mean
            ));
        } else if mrr_mean > 0.20 {
            conclusions.push(format!(
                "MODERATE TOP-RANK SURFACING (MRR) [{}]: Global MRR@{} is {:.4} (> 0.20, placing the first relevant item inside the top-5 slots on average).",
                slate.tag, top_k, mrr_mean
            ));
        } else {
            conclusions.push(format!(
                "WEAK TOP-RANK SURFACING (MRR) [{}]: Global MRR@{} is {:.4} (<= 0.20); relevant items rarely surface near the top of the slate.",
                slate.tag, top_k, mrr_mean
            ));
        }

        let recall_power = u_rec_means[0];
        let recall_light = u_rec_means[2];
        if recall_power > recall_light * 1.5 {
            conclusions.push(format!(
                "EXCELLENT HISTORY UTILIZATION [{}]: Power users (Tier 0 Recall: {:.1}%) outperform light users (Tier 2 Recall: {:.1}%).",
                slate.tag, recall_power * 100.0, recall_light * 100.0
            ));
        } else if recall_power > recall_light {
            conclusions.push(format!(
                "MODERATE HISTORY UTILIZATION [{}]: Power users (Tier 0: {:.1}%) see better recall than light users (Tier 2: {:.1}%).",
                slate.tag, recall_power * 100.0, recall_light * 100.0
            ));
        } else {
            conclusions.push(format!(
                "STRONG LIGHT-USER GENERALIZATION [{}]: Light users (Tier 2 Recall: {:.1}%) match or exceed power users (Tier 0 Recall: {:.1}%).",
                slate.tag, recall_light * 100.0, recall_power * 100.0
            ));
        }

        if u_ndcg_means[0] > u_ndcg_means[2] {
            conclusions.push(format!(
                "POWER USER RANKING ADVANTAGE [{}]: NDCG is higher for power users (Tier 0: {:.2}% vs Tier 2: {:.2}%).",
                slate.tag, u_ndcg_means[0] * 100.0, u_ndcg_means[2] * 100.0
            ));
        } else {
            conclusions.push(format!(
                "STRONG NICHE USER RANKING [{}]: Light/niche users achieve strong top-{} ranking quality (Tier 2 NDCG: {:.2}% vs Tier 0: {:.2}%).",
                slate.tag, top_k, u_ndcg_means[2] * 100.0, u_ndcg_means[0] * 100.0
            ));
        }

        let ndcg_head = m_ndcg_means[0];
        let ndcg_tail = m_ndcg_means[2];
        if ndcg_head > ndcg_tail * 1.5 {
            conclusions.push(format!(
                "POPULARITY BIAS DETECTED [{}]: Ranking quality favors head movies (Tier 0 NDCG: {:.2}%) over long-tail items (Tier 2 NDCG: {:.2}%).",
                slate.tag, ndcg_head * 100.0, ndcg_tail * 100.0
            ));
        } else if ndcg_head > ndcg_tail * 1.15 {
            conclusions.push(format!(
                "MODERATE HEAD FAVORITISM [{}]: Head movies rank higher (Tier 0 NDCG: {:.2}%) than long-tail items (Tier 2 NDCG: {:.2}%).",
                slate.tag, ndcg_head * 100.0, ndcg_tail * 100.0
            ));
        } else if ndcg_tail > ndcg_head * 1.05 {
            conclusions.push(format!(
                "STRONG LONG-TAIL PERFORMANCE [{}]: Niche/long-tail items (Tier 2 NDCG: {:.2}%) rank higher than head items (Tier 0 NDCG: {:.2}%).",
                slate.tag, ndcg_tail * 100.0, ndcg_head * 100.0
            ));
        } else {
            conclusions.push(format!(
                "BALANCED ITEM TIER RANKING [{}]: NDCG remains consistent across movie tiers (Head Tier 0: {:.2}%, Tail Tier 2: {:.2}%).",
                slate.tag, ndcg_head * 100.0, ndcg_tail * 100.0
            ));
        }

        Ok(json!({
            "metrics": JsonValue::Object(metrics),
            "automated_conclusions": conclusions,
        }))
    }

    // -------------------------------------------------------------------------
    // Suite 3: Coverage, Unbiased Gini, Shannon Entropy & Lorenz Curve PNG
    // -------------------------------------------------------------------------

    /// Unbiased discrete Gini coefficient over sorted-ascending counts (including zeros).
    pub fn calculate_gini_unbiased(counts: &[u64]) -> f64 {
        let n = counts.len();
        if n <= 1 {
            return 0.0;
        }
        let mut sorted: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let total: f64 = sorted.iter().sum();
        if total <= 0.0 {
            return 0.0;
        }
        let n_f = n as f64;
        let weighted_sum: f64 = sorted
            .iter()
            .enumerate()
            .map(|(idx, &y)| ((idx + 1) as f64) * y)
            .sum();
        let g_pop = (2.0 * weighted_sum) / (n_f * total) - (n_f + 1.0) / n_f;
        let g_unbiased = g_pop * (n_f / (n_f - 1.0));
        g_unbiased.clamp(0.0, 1.0)
    }

    /// Computes exact 100-point linear interpolation of the Lorenz curve evaluated at
    /// `p = 0.01, 0.02, ..., 1.00`, anchored at `(0.0, 0.0)`.
    /// Input `sorted_counts` must be sorted ascending.
    pub fn compute_interpolated_lorenz_100(sorted_counts: &[u64]) -> Vec<f64> {
        let n = sorted_counts.len();
        let total: u64 = sorted_counts.iter().sum();
        if n == 0 || total == 0 {
            return Vec::new();
        }
        let n_f = n as f64;
        let total_f = total as f64;

        // Build cumulative points anchored at (0.0, 0.0)
        let mut xs = Vec::with_capacity(n + 1);
        let mut ys = Vec::with_capacity(n + 1);
        xs.push(0.0_f64);
        ys.push(0.0_f64);
        let mut cum = 0u64;
        for (i, &c) in sorted_counts.iter().enumerate() {
            cum += c;
            xs.push(((i + 1) as f64) / n_f);
            ys.push((cum as f64) / total_f);
        }

        let mut out = Vec::with_capacity(100);
        let mut seg = 0usize;
        for step in 1..=100 {
            let p = (step as f64) / 100.0;
            while seg + 1 < xs.len() && xs[seg + 1] < p {
                seg += 1;
            }
            let val = if seg + 1 >= xs.len() {
                1.0
            } else {
                let x0 = xs[seg];
                let x1 = xs[seg + 1];
                let y0 = ys[seg];
                let y1 = ys[seg + 1];
                if (x1 - x0).abs() <= 1e-15 {
                    y1
                } else {
                    let frac = ((p - x0) / (x1 - x0)).clamp(0.0, 1.0);
                    y0 + frac * (y1 - y0)
                }
            };
            out.push(val.clamp(0.0, 1.0));
        }
        out[99] = 1.0;
        out
    }

    pub fn render_lorenz_plot_png(
        lorenz_100: &[f64],
        top_k: usize,
        tag: &str,
        gini: f64,
        out_path: &Path,
    ) -> AnyResult<()> {
        if lorenz_100.is_empty() {
            return Ok(());
        }
        ensure_plotters_font_registered();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let root = BitMapBackend::new(out_path, (820, 620)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(
                format!("Catalog Recommendation Inequality ({tag}, k={top_k})"),
                ("sans-serif", 20).into_font(),
            )
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(55)
            .build_cartesian_2d(0.0_f64..100.0_f64, 0.0_f64..1.0_f64)?;

        chart
            .configure_mesh()
            .x_desc("Cumulative % of Movie Catalog (Least to Most Popular)")
            .y_desc("Cumulative Share of Recommendation Slots")
            .draw()?;

        let mut curve_pts = Vec::with_capacity(101);
        curve_pts.push((0.0_f64, 0.0_f64));
        for (i, &y) in lorenz_100.iter().enumerate() {
            curve_pts.push(((i + 1) as f64, y));
        }

        // Shade the Gini area between the line of perfect equality and the Lorenz curve
        let mut poly_pts = Vec::with_capacity(202);
        for &(x, _) in &curve_pts {
            poly_pts.push((x, x / 100.0));
        }
        for &(x, y) in curve_pts.iter().rev() {
            poly_pts.push((x, y));
        }
        chart.draw_series(std::iter::once(Polygon::new(
            poly_pts,
            RGBColor(25, 65, 145).mix(0.14).filled(),
        )))?;

        // Line of perfect equality
        chart
            .draw_series(LineSeries::new(
                vec![(0.0, 0.0), (100.0, 1.0)],
                RGBColor(120, 120, 120).stroke_width(2),
            ))?
            .legend(|(x, y)| {
                PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(120, 120, 120))
            })
            .label("Perfect Equality (Gini=0.00)");

        // Model Lorenz curve
        chart
            .draw_series(LineSeries::new(
                curve_pts,
                RGBColor(18, 52, 138).stroke_width(3),
            ))?
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(18, 52, 138)))
            .label(format!("{tag} (Gini={gini:.3})"));

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperLeft)
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()?;

        root.present()?;
        Ok(())
    }

    /// Suite 3: Evaluates full/tier/cross-tier coverage, unbiased Gini, normalized Shannon
    /// entropy, Effective Catalog Size, 100-pt interpolated Lorenz JSON + PNG, and
    /// deterministic sample-size-equalized user-tier Gini.
    pub fn evaluate_coverage_and_inequality(
        ctx: &OfflineEvalContext,
        slate: &SlateView,
        summary_dir: &Path,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let top_k = slate.top_k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();
        assert!(top_k > 0, "DbC violation: top_k must be > 0");
        assert_eq!(slate.movie_ids.len(), n_users * top_k);

        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
        let movie_tier_map = collect_tier_map(&ctx.movie_tiers_df, "movie_id", "movie_tier")?;

        // All catalog movies deterministically ordered by movie_id
        let mut catalog_movies: Vec<(i32, i32)> = movie_tier_map
            .iter()
            .map(|(&mid, &mt)| (mid, mt))
            .collect();
        catalog_movies.sort_unstable_by_key(|&(mid, _)| mid);
        let n_catalog = catalog_movies.len().max(1);

        let mut catalog_tier_sizes = [0usize; 3];
        for &(_, mt) in &catalog_movies {
            if (0..=2).contains(&mt) {
                catalog_tier_sizes[mt as usize] += 1;
            }
        }

        // Count global item frequencies & track unique items by tier/cross-tier
        let mut global_counts: FxHashMap<i32, u64> = FxHashMap::default();
        let mut user_tier_counts: [FxHashMap<i32, u64>; 3] = Default::default();
        let mut user_tier_indices: [Vec<usize>; 3] = Default::default();
        let mut cross_unique: [[FxHashSet<i32>; 3]; 3] = Default::default();
        let mut m_tier_unique: [FxHashSet<i32>; 3] = Default::default();
        let mut u_tier_unique: [FxHashSet<i32>; 3] = Default::default();

        for (u_idx, &uid) in slate.user_ids.iter().enumerate() {
            let ut = user_tier_map.get(&uid).copied().unwrap_or(-1);
            if (0..=2).contains(&ut) {
                user_tier_indices[ut as usize].push(u_idx);
            }
            let row = &slate.movie_ids[u_idx * top_k..(u_idx + 1) * top_k];
            for &mid in row {
                *global_counts.entry(mid).or_insert(0) += 1;
                let mt = movie_tier_map.get(&mid).copied().unwrap_or(-1);
                if (0..=2).contains(&mt) {
                    m_tier_unique[mt as usize].insert(mid);
                }
                if (0..=2).contains(&ut) {
                    let ut_i = ut as usize;
                    *user_tier_counts[ut_i].entry(mid).or_insert(0) += 1;
                    if movie_tier_map.contains_key(&mid) {
                        u_tier_unique[ut_i].insert(mid);
                    }
                    if (0..=2).contains(&mt) {
                        cross_unique[ut_i][mt as usize].insert(mid);
                    }
                }
            }
        }

        // Build full-catalog item frequency table sorted deterministically by (retrieval_count, movie_id)
        let mut item_rows: Vec<(u64, i32, i32)> = catalog_movies
            .iter()
            .map(|&(mid, mt)| (global_counts.get(&mid).copied().unwrap_or(0), mid, mt))
            .collect();
        item_rows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let sorted_counts: Vec<u64> = item_rows.iter().map(|r| r.0).collect();
        let freq_mids: Vec<i32> = item_rows.iter().map(|r| r.1).collect();
        let freq_mtiers: Vec<i32> = item_rows.iter().map(|r| r.2).collect();
        let freq_cnt_i64: Vec<i64> = sorted_counts.iter().map(|&c| c as i64).collect();

        let mut freq_df = DataFrame::new(
            item_rows.len(),
            vec![
                Column::new("movie_id".into(), &freq_mids),
                Column::new("movie_tier".into(), &freq_mtiers),
                Column::new("retrieval_count".into(), &freq_cnt_i64),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!("item_frequencies_top_{top_k}_{tag}.parquet")),
            &mut freq_df,
        )?;

        let total_recs: u64 = sorted_counts.iter().sum();
        let unique_in_catalog = sorted_counts.iter().filter(|&&c| c > 0).count();
        let full_coverage = (unique_in_catalog as f64) / (n_catalog as f64);
        assert_in_range(full_coverage, 0.0, 1.0, &format!("coverage_full_{tag}"));

        let mut metrics = JsonMap::new();
        metrics.insert(format!("coverage_at_{top_k}_full_{tag}"), json!(full_coverage));

        for mt in 0..3 {
            let denom = catalog_tier_sizes[mt].max(1) as f64;
            let cov = (m_tier_unique[mt].len() as f64) / denom;
            assert_in_range(cov, 0.0, 1.0, &format!("coverage_movie_tier_{mt}_{tag}"));
            metrics.insert(format!("coverage_at_{top_k}_movie_tier_{mt}_{tag}"), json!(cov));
        }

        for ut in 0..3 {
            let cov_u = (u_tier_unique[ut].len() as f64) / (n_catalog as f64);
            assert_in_range(cov_u, 0.0, 1.0, &format!("coverage_user_tier_{ut}_{tag}"));
            metrics.insert(format!("coverage_at_{top_k}_user_tier_{ut}_{tag}"), json!(cov_u));
            for mt in 0..3 {
                let denom = catalog_tier_sizes[mt].max(1) as f64;
                let cov_um = (cross_unique[ut][mt].len() as f64) / denom;
                assert_in_range(cov_um, 0.0, 1.0, &format!("coverage_u{ut}_m{mt}_{tag}"));
                metrics.insert(
                    format!("coverage_at_{top_k}_user_tier_{ut}_movie_tier_{mt}_{tag}"),
                    json!(cov_um),
                );
            }
        }

        let (full_gini, norm_entropy, effective_catalog_size, bottom_80_share, top_10_share, lorenz_100) =
            if total_recs > 0 {
                let g = calculate_gini_unbiased(&sorted_counts);
                assert_in_range(g, 0.0, 1.0, &format!("gini_full_{tag}"));

                let total_f = total_recs as f64;
                let shannon_h: f64 = sorted_counts
                    .iter()
                    .filter(|&&c| c > 0)
                    .map(|&c| {
                        let p = (c as f64) / total_f;
                        -p * p.ln()
                    })
                    .sum();
                let norm_h = if n_catalog > 1 {
                    (shannon_h / (n_catalog as f64).ln()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let eff_cat = shannon_h.exp();
                assert_in_range(norm_h, 0.0, 1.0, &format!("uniformity_entropy_{tag}"));
                assert_in_range(
                    eff_cat,
                    1.0 - 1e-6,
                    (n_catalog as f64) + 1e-6,
                    &format!("effective_catalog_size_{tag}"),
                );

                let lorenz = compute_interpolated_lorenz_100(&sorted_counts);
                assert_monotonic_lorenz(&lorenz, tag);

                // Derive shares directly from the 100-point interpolated Lorenz curve
                let b80 = lorenz[79];
                let t10 = (1.0 - lorenz[89]).clamp(0.0, 1.0);
                assert_in_range(b80, 0.0, 1.0, &format!("bottom_80_share_{tag}"));
                assert_in_range(t10, 0.0, 1.0, &format!("top_10_share_{tag}"));
                (g, norm_h, eff_cat, b80, t10, lorenz)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, Vec::new())
            };

        metrics.insert(format!("gini_at_{top_k}_full_{tag}"), json!(full_gini));
        metrics.insert(
            format!("uniformity_entropy_at_{top_k}_full_{tag}"),
            json!(norm_entropy),
        );
        metrics.insert(
            format!("effective_catalog_size_at_{top_k}_full_{tag}"),
            json!(effective_catalog_size),
        );
        metrics.insert(
            format!("lorenz_at_{top_k}_bottom_80_share_{tag}"),
            json!(bottom_80_share),
        );
        metrics.insert(
            format!("lorenz_at_{top_k}_top_10_share_{tag}"),
            json!(top_10_share),
        );

        // Within-movie-tier Gini
        for mt in 0..3 {
            let tier_counts: Vec<u64> = item_rows
                .iter()
                .filter(|r| r.2 == mt as i32)
                .map(|r| r.0)
                .collect();
            let g_mt = calculate_gini_unbiased(&tier_counts);
            assert_in_range(g_mt, 0.0, 1.0, &format!("gini_movie_tier_{mt}_{tag}"));
            metrics.insert(format!("gini_at_{top_k}_movie_tier_{mt}_{tag}"), json!(g_mt));
        }

        // User-tier Gini (raw + deterministic sample-size-equalized across tiers)
        let min_tier_users = user_tier_indices
            .iter()
            .map(Vec::len)
            .filter(|&c| c > 0)
            .min()
            .unwrap_or(0);

        let mut eq_user_tier_ginis = [0.0_f64; 3];
        for ut in 0..3 {
            let full_cat_u_counts: Vec<u64> = catalog_movies
                .iter()
                .map(|&(mid, _)| user_tier_counts[ut].get(&mid).copied().unwrap_or(0))
                .collect();
            let g_ut = calculate_gini_unbiased(&full_cat_u_counts);
            assert_in_range(g_ut, 0.0, 1.0, &format!("gini_user_tier_{ut}_{tag}"));
            metrics.insert(format!("gini_at_{top_k}_user_tier_{ut}_{tag}"), json!(g_ut));

            let g_eq = if min_tier_users > 0 && !user_tier_indices[ut].is_empty() {
                let mut ordered: Vec<(u64, i32, usize)> = user_tier_indices[ut]
                    .iter()
                    .map(|&idx| {
                        let uid = slate.user_ids[idx];
                        (knuth_hash_id(uid), uid, idx)
                    })
                    .collect();
                ordered.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                let mut eq_counts: FxHashMap<i32, u64> = FxHashMap::default();
                for &(_, _, u_idx) in ordered.iter().take(min_tier_users) {
                    let row = &slate.movie_ids[u_idx * top_k..(u_idx + 1) * top_k];
                    for &mid in row {
                        *eq_counts.entry(mid).or_insert(0) += 1;
                    }
                }
                let eq_vec: Vec<u64> = catalog_movies
                    .iter()
                    .map(|&(mid, _)| eq_counts.get(&mid).copied().unwrap_or(0))
                    .collect();
                calculate_gini_unbiased(&eq_vec)
            } else {
                g_ut
            };
            assert_in_range(g_eq, 0.0, 1.0, &format!("gini_equalized_user_tier_{ut}_{tag}"));
            eq_user_tier_ginis[ut] = g_eq;
            metrics.insert(
                format!("gini_equalized_at_{top_k}_user_tier_{ut}_{tag}"),
                json!(g_eq),
            );
        }

        // Export Lorenz 100-point JSON (consumed by compare_post_training_analysis.rs) & PNG
        if !lorenz_100.is_empty() {
            write_json_pretty(
                &summary_dir.join(format!("lorenz_curve_top_{top_k}_{tag}.json")),
                &lorenz_100,
            )?;
            let plot_path = summary_dir
                .join("coverage_plots")
                .join(format!("lorenz_curve_top_{top_k}_{tag}.png"));
            render_lorenz_plot_png(&lorenz_100, top_k, tag, full_gini, &plot_path)?;
        }

        // Automated Conclusions
        let mut conclusions = Vec::new();
        if total_recs > 0 {
            if full_gini > 0.90 {
                conclusions.push(format!(
                    "SEVERE POPULARITY CONCENTRATION [{tag}]: Gini is {full_gini:.2} (Effective Catalog: {effective_catalog_size:.0} items). The model collapses onto blockbuster items."
                ));
            } else if full_gini < 0.45 {
                conclusions.push(format!(
                    "HIGHLY UNIFORM EXPOSURE [{tag}]: Gini is {full_gini:.2} (Effective Catalog: {effective_catalog_size:.0} items). Recommendations spread broadly across the catalog."
                ));
            } else {
                conclusions.push(format!(
                    "HEALTHY EXPOSURE BALANCE [{tag}]: Gini is {full_gini:.2} (Effective Catalog: {effective_catalog_size:.0} items, Normalized Entropy: {norm_entropy:.3})."
                ));
            }

            if bottom_80_share < 0.05 {
                conclusions.push(format!(
                    "DEAD TAIL [{tag}]: Bottom 80% of catalog receives only {:.1}% of slots; niche items are effectively invisible.",
                    bottom_80_share * 100.0
                ));
            } else if bottom_80_share > 0.15 {
                conclusions.push(format!(
                    "STRONG TAIL [{tag}]: Bottom 80% captures {:.1}% of traffic, indicating strong long-tail surfacing.",
                    bottom_80_share * 100.0
                ));
            } else {
                conclusions.push(format!(
                    "MODERATE TAIL [{tag}]: Bottom 80% captures {:.1}% of traffic.",
                    bottom_80_share * 100.0
                ));
            }

            if top_10_share > 0.75 {
                conclusions.push(format!(
                    "HEAD HEAVY [{tag}]: Top 10% of items consume {:.1}% of all recommendation slots.",
                    top_10_share * 100.0
                ));
            } else {
                conclusions.push(format!(
                    "DIVERSE HEAD [{tag}]: Top 10% consume {:.1}% of slots, leaving room for torso/tail inventory.",
                    top_10_share * 100.0
                ));
            }

            let g_power = eq_user_tier_ginis[0];
            let g_light = eq_user_tier_ginis[2];
            if g_power < g_light - 0.02 {
                conclusions.push(format!(
                    "POWER USER DIVERSIFICATION [{tag}]: Power users (Tier 0 Equalized Gini: {g_power:.3}) exhibit lower catalog concentration than light users (Tier 2: {g_light:.3})."
                ));
            } else if g_power > g_light + 0.02 {
                conclusions.push(format!(
                    "LIGHT/NICHE USER DIVERSIFICATION [{tag}]: Light users (Tier 2 Equalized Gini: {g_light:.3}) receive broader catalog exposure than power users (Tier 0: {g_power:.3})."
                ));
            } else {
                conclusions.push(format!(
                    "UNIFORM COHORT CONCENTRATION [{tag}]: Power (Tier 0: {g_power:.3}) and Light (Tier 2: {g_light:.3}) users experience similar catalog concentration."
                ));
            }
        }

        Ok(json!({
            "metrics": JsonValue::Object(metrics),
            "automated_conclusions": conclusions,
        }))
    }

    // -------------------------------------------------------------------------
    // Suite 4: Popularity Bias & Log-Popularity Amplification
    // -------------------------------------------------------------------------

    /// Suite 4: Evaluates both raw popularity delta vs. user watch history AND
    /// `log2(1 + pos_train_count)` popularity amplification vs. held-out test positives.
    pub fn evaluate_popularity_bias(
        ctx: &OfflineEvalContext,
        slate: &SlateView,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let top_k = slate.top_k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();
        assert!(top_k > 0, "DbC violation: top_k must be > 0");
        assert_eq!(slate.movie_ids.len(), n_users * top_k);

        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;

        // 1. Raw item popularity from full train+val history & per-user historical mean pop
        let hist_df = ctx
            .train_history_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;
        let hist_u_ca = hist_df.column("user_id")?.i32()?;
        let hist_m_ca = hist_df.column("movie_id")?.i32()?;

        let mut raw_item_pop: FxHashMap<i32, u64> = FxHashMap::default();
        for m in hist_m_ca.iter().flatten() {
            *raw_item_pop.entry(m).or_insert(0) += 1;
        }
        let mut user_hist_sum_cnt: FxHashMap<i32, (f64, usize)> = FxHashMap::default();
        for (u_opt, m_opt) in hist_u_ca.iter().zip(hist_m_ca.iter()) {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                let p = raw_item_pop.get(&m).copied().unwrap_or(0) as f64;
                let entry = user_hist_sum_cnt.entry(u).or_insert((0.0, 0));
                entry.0 += p;
                entry.1 += 1;
            }
        }

        // 2. Log-popularity log2(1 + pos_train_count) from positive training interactions
        let pos_tr_df = ctx
            .pos_train_df
            .clone()
            .select([col("movie_id").cast(DataType::Int32)])
            .collect()?;
        let mut pos_train_counts: FxHashMap<i32, u64> = FxHashMap::default();
        for m in pos_tr_df.column("movie_id")?.i32()?.iter().flatten() {
            *pos_train_counts.entry(m).or_insert(0) += 1;
        }
        let mut log_pop_map: FxHashMap<i32, f64> = FxHashMap::default();
        for (&m, &c) in &pos_train_counts {
            log_pop_map.insert(m, (1.0 + (c as f64)).log2());
        }

        // Held-out test positives log-popularity per user
        let pos_te_df = ctx
            .pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;
        let mut user_gt_log_sum_cnt: FxHashMap<i32, (f64, usize)> = FxHashMap::default();
        for (u_opt, m_opt) in pos_te_df
            .column("user_id")?
            .i32()?
            .iter()
            .zip(pos_te_df.column("movie_id")?.i32()?.iter())
        {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                let lp = log_pop_map.get(&m).copied().unwrap_or(0.0);
                let entry = user_gt_log_sum_cnt.entry(u).or_insert((0.0, 0));
                entry.0 += lp;
                entry.1 += 1;
            }
        }

        let mut col_uid = Vec::with_capacity(n_users);
        let mut col_utier = Vec::with_capacity(n_users);
        let mut col_rec_pop = Vec::with_capacity(n_users);
        let mut col_hist_pop = Vec::with_capacity(n_users);
        let mut col_pop_delta = Vec::with_capacity(n_users);
        let mut col_retr_log_pop = Vec::with_capacity(n_users);
        let mut col_gt_log_pop = Vec::with_capacity(n_users);
        let mut col_delta_log_pop = Vec::with_capacity(n_users);

        for (u_idx, &uid) in slate.user_ids.iter().enumerate() {
            let row = &slate.movie_ids[u_idx * top_k..(u_idx + 1) * top_k];
            let rec_pop = row
                .iter()
                .map(|m| raw_item_pop.get(m).copied().unwrap_or(0) as f64)
                .sum::<f64>()
                / (top_k as f64);
            let hist_pop = match user_hist_sum_cnt.get(&uid) {
                Some(&(s, c)) if c > 0 => s / (c as f64),
                _ => 0.0,
            };
            let pop_delta = rec_pop - hist_pop;

            let retr_log = row
                .iter()
                .map(|m| log_pop_map.get(m).copied().unwrap_or(0.0))
                .sum::<f64>()
                / (top_k as f64);
            let gt_log = match user_gt_log_sum_cnt.get(&uid) {
                Some(&(s, c)) if c > 0 => s / (c as f64),
                _ => 0.0,
            };
            let delta_log = retr_log - gt_log;

            assert_finite(rec_pop, "rec_mean_pop");
            assert_finite(pop_delta, "pop_bias_delta");
            assert_finite(retr_log, "retrieved_log_pop");
            assert_finite(delta_log, "delta_log_pop");

            col_uid.push(uid);
            col_utier.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            col_rec_pop.push(rec_pop);
            col_hist_pop.push(hist_pop);
            col_pop_delta.push(pop_delta);
            col_retr_log_pop.push(retr_log);
            col_gt_log_pop.push(gt_log);
            col_delta_log_pop.push(delta_log);
        }

        let mut out_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), &col_uid),
                Column::new("user_tier".into(), &col_utier),
                Column::new("rec_mean_pop".into(), &col_rec_pop),
                Column::new("hist_mean_pop".into(), &col_hist_pop),
                Column::new("pop_bias_delta".into(), &col_pop_delta),
                Column::new("retrieved_log_pop".into(), &col_retr_log_pop),
                Column::new("ground_truth_log_pop".into(), &col_gt_log_pop),
                Column::new("delta_log_pop".into(), &col_delta_log_pop),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!("popularity_bias_k_{top_k}_{tag}.parquet")),
            &mut out_df,
        )?;

        let (rec_mean, _) = mean_std_f64(&col_rec_pop);
        let (hist_mean, _) = mean_std_f64(&col_hist_pop);
        let (delta_mean, delta_std) = mean_std_f64(&col_pop_delta);

        let (retr_log_mean, _) = mean_std_f64(&col_retr_log_pop);
        let (gt_log_mean, _) = mean_std_f64(&col_gt_log_pop);
        let (delta_log_mean, delta_log_std) = mean_std_f64(&col_delta_log_pop);
        let amp_ratio = retr_log_mean / gt_log_mean.max(1e-9);
        assert_finite(amp_ratio, "log_pop_amplification_ratio");

        let mut metrics = JsonMap::new();
        metrics.insert(format!("pop_bias_rec_mean_k_{top_k}_{tag}"), json!(rec_mean));
        metrics.insert(format!("pop_bias_hist_mean_{tag}"), json!(hist_mean));
        metrics.insert(
            format!("pop_bias_delta_mean_k_{top_k}_{tag}"),
            json!(delta_mean),
        );
        metrics.insert(
            format!("pop_bias_delta_std_k_{top_k}_{tag}"),
            json!(delta_std),
        );
        metrics.insert(
            format!("mean_retrieved_log_pop_k_{top_k}_{tag}"),
            json!(retr_log_mean),
        );
        metrics.insert(
            format!("mean_ground_truth_log_pop_k_{top_k}_{tag}"),
            json!(gt_log_mean),
        );
        metrics.insert(
            format!("delta_log_pop_mean_k_{top_k}_{tag}"),
            json!(delta_log_mean),
        );
        metrics.insert(
            format!("delta_log_pop_std_k_{top_k}_{tag}"),
            json!(delta_log_std),
        );
        metrics.insert(
            format!("log_pop_amplification_ratio_k_{top_k}_{tag}"),
            json!(amp_ratio),
        );

        for t in 0..3 {
            let mut t_delta = Vec::new();
            let mut t_retr_lp = Vec::new();
            let mut t_gt_lp = Vec::new();
            let mut t_delta_lp = Vec::new();
            for i in 0..n_users {
                if col_utier[i] == t as i32 {
                    t_delta.push(col_pop_delta[i]);
                    t_retr_lp.push(col_retr_log_pop[i]);
                    t_gt_lp.push(col_gt_log_pop[i]);
                    t_delta_lp.push(col_delta_log_pop[i]);
                }
            }
            let (tdm, _) = mean_std_f64(&t_delta);
            let (trl, _) = mean_std_f64(&t_retr_lp);
            let (tgl, _) = mean_std_f64(&t_gt_lp);
            let (tdl, _) = mean_std_f64(&t_delta_lp);
            let t_amp = trl / tgl.max(1e-9);
            metrics.insert(
                format!("pop_bias_delta_mean_k_{top_k}_user_tier_{t}_{tag}"),
                json!(tdm),
            );
            metrics.insert(
                format!("delta_log_pop_mean_k_{top_k}_user_tier_{t}_{tag}"),
                json!(tdl),
            );
            metrics.insert(
                format!("log_pop_amplification_ratio_k_{top_k}_user_tier_{t}_{tag}"),
                json!(t_amp),
            );
        }

        let mut conclusions = Vec::new();
        if amp_ratio > 1.15 {
            conclusions.push(format!(
                "[HIGH POPULARITY BIAS] [{tag}]: Model amplifies popularity by {amp_ratio:.2}x (Delta LogPop: {delta_log_mean:+.2}). Retrieved slates (LogPop: {retr_log_mean:.2}) exceed natural test consumption ({gt_log_mean:.2})."
            ));
        } else if amp_ratio < 0.55 || delta_log_mean < -3.0 {
            conclusions.push(format!(
                "[AGGRESSIVE POPULARITY SUPPRESSION] [{tag}]: Model suppresses popularity to {amp_ratio:.2}x (Delta LogPop: {delta_log_mean:+.2}), pushing heavily into obscure items."
            ));
        } else if amp_ratio < 0.85 {
            conclusions.push(format!(
                "[LOG-Q TAIL EXPLORATION] [{tag}]: Retrieved top-{top_k} slates reach deeper into torso/tail inventory (LogPop: {retr_log_mean:.2}, Ratio: {amp_ratio:.2}x, Delta: {delta_log_mean:+.2}) than test positives ({gt_log_mean:.2})."
            ));
        } else {
            conclusions.push(format!(
                "[NEUTRAL POPULARITY] [{tag}]: Model preserves user consumption habits (Ratio: {amp_ratio:.2}x, Delta LogPop: {delta_log_mean:+.2}, Raw Delta: {delta_mean:+.1})."
            ));
        }

        Ok(json!({
            "metrics": JsonValue::Object(metrics),
            "automated_conclusions": conclusions,
        }))
    }

    // -------------------------------------------------------------------------
    // Suite 5: Inter-List Diversity (IUD) & Intra-List Diversity (ILD)
    // -------------------------------------------------------------------------

    /// Deterministic SplitMix64 PRNG (zero OS entropy) for Monte Carlo baselines & projections.
    #[derive(Debug, Clone)]
    pub struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        pub fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        #[inline]
        pub fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }

        #[inline]
        pub fn next_usize(&mut self, upper_exclusive: usize) -> usize {
            if upper_exclusive <= 1 {
                0
            } else {
                (self.next_u64() as usize) % upper_exclusive
            }
        }

        #[inline]
        pub fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    /// Computes exact pairwise Jaccard similarity between two sorted unique slices.
    #[inline]
    fn sorted_jaccard(a: &[i32], b: &[i32]) -> f64 {
        if a.is_empty() && b.is_empty() {
            return 1.0;
        }
        let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                Ordering::Equal => {
                    inter += 1;
                    i += 1;
                    j += 1;
                }
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
            }
        }
        let union = a.len() + b.len() - inter;
        if union == 0 {
            0.0
        } else {
            (inter as f64) / (union as f64)
        }
    }

    /// Computes mean pairwise cosine distance `1 - <e_i, e_j>` within a single slate.
    fn compute_slate_ild(
        slate_movie_ids: &[i32],
        norm_catalog: &[f32],
        embed_len: usize,
        min_movie_id: usize,
        num_catalog_movies: usize,
    ) -> f64 {
        let mut valid_offsets: Vec<usize> = Vec::with_capacity(slate_movie_ids.len());
        for &mid in slate_movie_ids {
            if mid >= min_movie_id as i32 {
                let idx = (mid as usize) - min_movie_id;
                if idx < num_catalog_movies {
                    valid_offsets.push(idx * embed_len);
                }
            }
        }
        let m = valid_offsets.len();
        if m < 2 {
            return 0.0;
        }
        let mut dist_sum = 0.0_f64;
        let mut pair_count = 0usize;
        for i in 0..m {
            let vi = &norm_catalog[valid_offsets[i]..valid_offsets[i] + embed_len];
            for j in (i + 1)..m {
                let vj = &norm_catalog[valid_offsets[j]..valid_offsets[j] + embed_len];
                let cos = dot_f64(vi, vj).clamp(-1.0, 1.0);
                dist_sum += (1.0 - cos).clamp(0.0, 2.0);
                pair_count += 1;
            }
        }
        if pair_count == 0 {
            0.0
        } else {
            dist_sum / (pair_count as f64)
        }
    }

    /// Suite 5: Evaluates Inter-List Diversity (1 - Mean Pairwise Jaccard) against the
    /// analytical hypergeometric floor `K / (2M - K)`, and Intra-List Diversity (mean
    /// pairwise cosine distance) against 200 deterministic Monte Carlo random slates.
    pub fn evaluate_diversity(
        ctx: &OfflineEvalContext,
        slate: &SlateView,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let top_k = slate.top_k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();
        assert!(top_k > 0, "DbC violation: top_k must be > 0");
        assert_eq!(slate.movie_ids.len(), n_users * top_k);

        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
        let embed_len = ctx.tower_embed_len;
        let n_cat_emb = ctx.movie_catalog_embeddings.len() / embed_len;
        let norm_catalog = l2_normalize_rows(&ctx.movie_catalog_embeddings, embed_len);

        // Pre-sort & deduplicate each user's slate for O(K) exact Jaccard intersections
        let sorted_slates: Vec<Vec<i32>> = (0..n_users)
            .into_par_iter()
            .map(|u| {
                let mut v = slate.movie_ids[u * top_k..(u + 1) * top_k].to_vec();
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();

        // Deterministic reference sample of up to 500 users for scalable IUD
        let ref_sample_cap = 500usize.min(n_users);
        let ref_indices: Vec<usize> = if n_users <= ref_sample_cap {
            (0..n_users).collect()
        } else {
            let mut ordered: Vec<(u64, i32, usize)> = slate
                .user_ids
                .iter()
                .enumerate()
                .map(|(idx, &uid)| (knuth_hash_id(uid), uid, idx))
                .collect();
            ordered.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            ordered.into_iter().take(ref_sample_cap).map(|x| x.2).collect()
        };

        // Per-user Inter-List Diversity in parallel via Rayon
        let col_iud: Vec<f64> = (0..n_users)
            .into_par_iter()
            .map(|u| {
                if n_users <= 1 {
                    return 0.0;
                }
                let mut j_sum = 0.0_f64;
                let mut count = 0usize;
                for &r in &ref_indices {
                    if r == u {
                        continue;
                    }
                    j_sum += sorted_jaccard(&sorted_slates[u], &sorted_slates[r]);
                    count += 1;
                }
                if count == 0 {
                    0.0
                } else {
                    (1.0 - (j_sum / (count as f64))).clamp(0.0, 1.0)
                }
            })
            .collect();

        // Per-user Intra-List Diversity in parallel via Rayon
        let col_ild: Vec<f64> = (0..n_users)
            .into_par_iter()
            .map(|u| {
                let row = &slate.movie_ids[u * top_k..(u + 1) * top_k];
                compute_slate_ild(row, &norm_catalog, embed_len, ctx.min_movie_id, n_cat_emb)
            })
            .collect();

        for &v in &col_iud {
            assert_in_range(v, 0.0, 1.0, &format!("interlist_diversity_{tag}"));
        }
        for &v in &col_ild {
            assert_in_range(v, 0.0, 2.0, &format!("intralist_diversity_{tag}"));
        }

        let col_utier: Vec<i32> = slate
            .user_ids
            .iter()
            .map(|uid| user_tier_map.get(uid).copied().unwrap_or(-1))
            .collect();

        let mut out_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), &slate.user_ids),
                Column::new("user_tier".into(), &col_utier),
                Column::new("interlist_diversity".into(), &col_iud),
                Column::new("intralist_diversity".into(), &col_ild),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!("diversity_metrics_k_{top_k}_{tag}.parquet")),
            &mut out_df,
        )?;

        let (iud_mean, iud_std) = mean_std_f64(&col_iud);
        let catalog_m = ctx.num_catalog_movies.max(top_k);
        let expected_random_jaccard =
            (top_k as f64) / ((2 * catalog_m).saturating_sub(top_k).max(1) as f64);
        let expected_random_iud = (1.0 - expected_random_jaccard).clamp(0.0, 1.0);
        let (mean_jaccard, jaccard_multiplier) = if n_users <= 1 {
            (0.0, 0.0)
        } else {
            let mj = (1.0 - iud_mean).clamp(0.0, 1.0);
            (mj, mj / expected_random_jaccard.max(1e-9))
        };

        // 200 deterministic Monte Carlo random slates for ILD baseline (strictly without replacement)
        let n_mc_slates = 200usize;
        let mc_k = top_k.min(n_cat_emb);
        let mut rng = SplitMix64::new(42);
        let mut mc_slates: Vec<Vec<i32>> = Vec::with_capacity(n_mc_slates);
        let mut drawn_set: FxHashSet<usize> = FxHashSet::default();
        let mut shuffle_pool: Vec<usize> = (0..n_cat_emb).collect();
        for _ in 0..n_mc_slates {
            let mut mc_row = Vec::with_capacity(mc_k);
            if mc_k <= n_cat_emb / 2 && n_cat_emb > 0 {
                drawn_set.clear();
                while mc_row.len() < mc_k {
                    let idx = rng.next_usize(n_cat_emb);
                    if drawn_set.insert(idx) {
                        mc_row.push((idx + ctx.min_movie_id) as i32);
                    }
                }
            } else if n_cat_emb > 0 {
                // Deterministic partial Fisher-Yates shuffle guarantees sampling without replacement
                for i in 0..mc_k {
                    let j = i + rng.next_usize(n_cat_emb - i);
                    shuffle_pool.swap(i, j);
                    mc_row.push((shuffle_pool[i] + ctx.min_movie_id) as i32);
                }
            }
            mc_slates.push(mc_row);
        }
        let mc_ilds: Vec<f64> = mc_slates
            .par_iter()
            .map(|row| {
                compute_slate_ild(row, &norm_catalog, embed_len, ctx.min_movie_id, n_cat_emb)
            })
            .collect();
        let (ild_random_baseline, _) = mean_std_f64(&mc_ilds);

        let (ild_mean, ild_std) = mean_std_f64(&col_ild);
        let ild_diversity_ratio = if ild_random_baseline > 1e-12 {
            ild_mean / ild_random_baseline
        } else {
            0.0
        };

        assert_in_range(iud_mean, 0.0, 1.0, &format!("iud_mean_{tag}"));
        assert_in_range(ild_mean, 0.0, 2.0, &format!("ild_mean_{tag}"));
        assert_finite(jaccard_multiplier, &format!("jaccard_multiplier_{tag}"));
        assert_finite(ild_diversity_ratio, &format!("ild_diversity_ratio_{tag}"));

        let mut metrics = JsonMap::new();
        metrics.insert(
            format!("interlist_diversity_mean_k_{top_k}_{tag}"),
            json!(iud_mean),
        );
        metrics.insert(
            format!("interlist_diversity_std_k_{top_k}_{tag}"),
            json!(iud_std),
        );
        metrics.insert(
            format!("mean_jaccard_similarity_k_{top_k}_{tag}"),
            json!(mean_jaccard),
        );
        metrics.insert(
            format!("expected_random_jaccard_k_{top_k}_{tag}"),
            json!(expected_random_jaccard),
        );
        metrics.insert(
            format!("expected_random_iud_k_{top_k}_{tag}"),
            json!(expected_random_iud),
        );
        metrics.insert(
            format!("jaccard_multiplier_vs_random_k_{top_k}_{tag}"),
            json!(jaccard_multiplier),
        );
        metrics.insert(
            format!("intralist_diversity_mean_k_{top_k}_{tag}"),
            json!(ild_mean),
        );
        metrics.insert(
            format!("intralist_diversity_std_k_{top_k}_{tag}"),
            json!(ild_std),
        );
        metrics.insert(
            format!("ild_random_baseline_k_{top_k}_{tag}"),
            json!(ild_random_baseline),
        );
        metrics.insert(
            format!("ild_diversity_ratio_k_{top_k}_{tag}"),
            json!(ild_diversity_ratio),
        );

        for t in 0..3 {
            let t_iud: Vec<f64> = (0..n_users)
                .filter(|&i| col_utier[i] == t as i32)
                .map(|i| col_iud[i])
                .collect();
            let t_ild: Vec<f64> = (0..n_users)
                .filter(|&i| col_utier[i] == t as i32)
                .map(|i| col_ild[i])
                .collect();
            let (tiud_m, _) = mean_std_f64(&t_iud);
            let (tild_m, _) = mean_std_f64(&t_ild);
            metrics.insert(
                format!("interlist_diversity_mean_k_{top_k}_user_tier_{t}_{tag}"),
                json!(tiud_m),
            );
            metrics.insert(
                format!("intralist_diversity_mean_k_{top_k}_user_tier_{t}_{tag}"),
                json!(tild_m),
            );
        }

        let mut conclusions = Vec::new();
        if n_users <= 1 {
            conclusions.push(format!(
                "[INSUFFICIENT COHORT FOR IUD] [{tag}]: Fewer than 2 users evaluated (n={n_users}); pairwise inter-list diversity is undefined."
            ));
        } else if jaccard_multiplier >= 15.0 {
            conclusions.push(format!(
                "[HIGH CATALOG HOMOGENIZATION] [{tag}]: Mean Jaccard overlap ({:.2}%) is {jaccard_multiplier:.1}x random chance ({:.2}%). Slates are heavily homogenized across users.",
                mean_jaccard * 100.0, expected_random_jaccard * 100.0
            ));
        } else if jaccard_multiplier >= 4.0 {
            conclusions.push(format!(
                "[MODERATE PERSONALIZATION] [{tag}]: Mean Jaccard overlap ({:.2}%) is {jaccard_multiplier:.1}x random chance ({:.2}%). Slates share popular hubs while retaining user targeting.",
                mean_jaccard * 100.0, expected_random_jaccard * 100.0
            ));
        } else {
            conclusions.push(format!(
                "[HYPER-PERSONALIZED SLATES] [{tag}]: Mean Jaccard overlap ({:.2}%) aligns closely with random chance ({:.2}%, {jaccard_multiplier:.1}x).",
                mean_jaccard * 100.0, expected_random_jaccard * 100.0
            ));
        }

        if ild_diversity_ratio < 0.20 {
            conclusions.push(format!(
                "[EXTREME CLUSTERING] [{tag}]: Model ILD ({ild_mean:.4}) retains only {:.1}% of random catalog diversity ({ild_random_baseline:.4}).",
                ild_diversity_ratio * 100.0
            ));
        } else if ild_diversity_ratio < 0.50 {
            conclusions.push(format!(
                "[FOCUSED CANDIDATE POOL] [{tag}]: Model ILD ({ild_mean:.4}) retains {:.1}% of random catalog diversity ({ild_random_baseline:.4}), showing coherent preference targeting.",
                ild_diversity_ratio * 100.0
            ));
        } else {
            conclusions.push(format!(
                "[BROAD CANDIDATE POOL] [{tag}]: Model ILD ({ild_mean:.4}) retains {:.1}% of random catalog diversity ({ild_random_baseline:.4}), spanning distinct semantic regions.",
                ild_diversity_ratio * 100.0
            ));
        }

        Ok(json!({
            "metrics": JsonValue::Object(metrics),
            "automated_conclusions": conclusions,
        }))
    }

    // =========================================================================
    // SLICE 3: HUBNESS, CONTEXTUAL HUBNESS, RANK AGREEMENT, STAGE-3 DIAGNOSTICS,
    //          COLD-START SIMULATIONS, HYPERSPHERE GEOMETRY, UMAP/t-SNE PNGs,
    //          CROSS-METRIC ANALYSIS & MASTER ROLLUP
    // =========================================================================

    // -------------------------------------------------------------------------
    // Suite 6a: Retrieval Embedding Hubness
    // -------------------------------------------------------------------------

    /// Suite 6a: Evaluates retrieval N_k skewness, max hub count, and correlation with
    /// cosine similarity to the `f64`-accumulated user query centroid.
    pub fn evaluate_retrieval_hubness(
        ctx: &OfflineEvalContext,
        norm_movie_catalog: &[f32],
        user_centroid: &[f32],
        slate: &SlateView,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let top_k = slate.top_k;
        let tag = &slate.tag;
        let n_users = slate.user_ids.len();
        let embed_len = ctx.tower_embed_len;
        assert!(top_k > 0, "DbC violation: retrieval hubness top_k must be > 0");
        assert!(embed_len > 0, "DbC violation: retrieval hubness embed_len must be > 0");
        let n_cat_emb = norm_movie_catalog.len() / embed_len;
        assert_eq!(user_centroid.len(), embed_len);
        assert_eq!(slate.movie_ids.len(), n_users * top_k);

        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
        let movie_tier_map = collect_tier_map(&ctx.movie_tiers_df, "movie_id", "movie_tier")?;

        let mut catalog_movies: Vec<(i32, i32)> = movie_tier_map
            .iter()
            .map(|(&mid, &mt)| (mid, mt))
            .collect();
        catalog_movies.sort_unstable_by_key(|&(mid, _)| mid);

        let mut item_counts: FxHashMap<i32, u64> = FxHashMap::default();
        for &mid in &slate.movie_ids {
            *item_counts.entry(mid).or_insert(0) += 1;
        }

        let mut item_mids = Vec::with_capacity(catalog_movies.len());
        let mut item_mtiers = Vec::with_capacity(catalog_movies.len());
        let mut item_nks_i64 = Vec::with_capacity(catalog_movies.len());
        let mut item_nks_f64 = Vec::with_capacity(catalog_movies.len());
        let mut item_sims = Vec::with_capacity(catalog_movies.len());
        let mut sim_lookup: FxHashMap<i32, f64> = FxHashMap::default();

        for &(mid, mt) in &catalog_movies {
            let nk = item_counts.get(&mid).copied().unwrap_or(0);
            let sim = if mid >= ctx.min_movie_id as i32 {
                let idx = (mid as usize) - ctx.min_movie_id;
                if idx < n_cat_emb {
                    let vec = &norm_movie_catalog[idx * embed_len..(idx + 1) * embed_len];
                    dot_f64(vec, user_centroid).clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            assert_in_range(sim, -1.0, 1.0, "sim_to_user_centroid");
            item_mids.push(mid);
            item_mtiers.push(mt);
            item_nks_i64.push(nk as i64);
            item_nks_f64.push(nk as f64);
            item_sims.push(sim);
            sim_lookup.insert(mid, sim);
        }

        let mut item_df = DataFrame::new(
            item_mids.len(),
            vec![
                Column::new("movie_id".into(), &item_mids),
                Column::new("movie_tier".into(), &item_mtiers),
                Column::new("retrieval_count".into(), &item_nks_i64),
                Column::new("sim_to_user_centroid".into(), &item_sims),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!("hubness_item_stats_k_{top_k}_{tag}.parquet")),
            &mut item_df,
        )?;

        let mut user_utiers = Vec::with_capacity(n_users);
        let mut avg_slate_nk = Vec::with_capacity(n_users);
        let mut avg_slate_sim = Vec::with_capacity(n_users);

        for (u_idx, &uid) in slate.user_ids.iter().enumerate() {
            let row = &slate.movie_ids[u_idx * top_k..(u_idx + 1) * top_k];
            let mean_nk = row
                .iter()
                .map(|m| item_counts.get(m).copied().unwrap_or(0) as f64)
                .sum::<f64>()
                / (top_k as f64);
            let mean_sim = row
                .iter()
                .map(|m| sim_lookup.get(m).copied().unwrap_or(0.0))
                .sum::<f64>()
                / (top_k as f64);
            assert_finite(mean_nk, "avg_slate_nk");
            assert_in_range(mean_sim, -1.0, 1.0, "avg_slate_sim_to_centroid");
            user_utiers.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            avg_slate_nk.push(mean_nk);
            avg_slate_sim.push(mean_sim);
        }

        let mut user_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), &slate.user_ids),
                Column::new("user_tier".into(), &user_utiers),
                Column::new("avg_slate_nk".into(), &avg_slate_nk),
                Column::new("avg_slate_sim_to_centroid".into(), &avg_slate_sim),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!("hubness_user_stats_k_{top_k}_{tag}.parquet")),
            &mut user_df,
        )?;

        let skewness = population_skewness(&item_nks_f64);
        let max_nk = item_nks_f64.iter().copied().fold(0.0_f64, f64::max);
        let centroid_corr = pearson_corr(&item_nks_f64, &item_sims);
        let (exposure_mean_nk, _) = mean_std_f64(&avg_slate_nk);
        let (exposure_mean_sim, _) = mean_std_f64(&avg_slate_sim);

        assert_finite(skewness, "hubness_skewness");
        assert_in_range(centroid_corr, -1.0, 1.0, "hubness_centroid_corr");

        let mut metrics = JsonMap::new();
        metrics.insert(format!("hubness_skewness_k_{top_k}_{tag}"), json!(skewness));
        metrics.insert(format!("hubness_max_nk_k_{top_k}_{tag}"), json!(max_nk));
        metrics.insert(
            format!("hubness_centroid_corr_k_{top_k}_{tag}"),
            json!(centroid_corr),
        );
        metrics.insert(
            format!("hub_exposure_mean_nk_k_{top_k}_{tag}"),
            json!(exposure_mean_nk),
        );
        metrics.insert(
            format!("hub_exposure_mean_sim_k_{top_k}_{tag}"),
            json!(exposure_mean_sim),
        );

        let mut conclusions = Vec::new();
        if skewness > 5.0 && centroid_corr > 0.50 {
            conclusions.push(format!(
                "UNIVERSAL ATTRACTOR HUBS DETECTED [{tag}]: Retrieval N_k skewness is {skewness:.2} (max N_k={max_nk:.0}) with strong centroid correlation r={centroid_corr:.3}. Items near the global user centroid dominate retrieval."
            ));
        } else if skewness > 5.0 {
            conclusions.push(format!(
                "HIGH RETRIEVAL HUBNESS [{tag}]: Retrieval N_k skewness is {skewness:.2} (max N_k={max_nk:.0}, centroid r={centroid_corr:.3})."
            ));
        } else if skewness > 2.0 {
            conclusions.push(format!(
                "MODERATE RETRIEVAL HUBNESS [{tag}]: Retrieval N_k skewness is {skewness:.2} (max N_k={max_nk:.0}, centroid r={centroid_corr:.3})."
            ));
        } else {
            conclusions.push(format!(
                "WELL-CONTROLLED RETRIEVAL HUBNESS [{tag}]: Retrieval N_k skewness is {skewness:.2} (max N_k={max_nk:.0}, centroid r={centroid_corr:.3})."
            ));
        }

        Ok(json!({
            "metrics": JsonValue::Object(metrics),
            "automated_conclusions": conclusions,
        }))
    }

    // -------------------------------------------------------------------------
    // Suite 6b: Stage-2 GATv2 Contextual Hubness & Oversmoothing Diagnostics
    // -------------------------------------------------------------------------

    /// Suite 6b: Evaluates Stage-2 GATv2 contextual hubness, anisotropy, and oversmoothing.
    /// Writes `contextual_hubness_k_{k}.json` and per-user/per-item Parquet tables.
    pub fn evaluate_contextual_hubness(
        ctx: &OfflineEvalContext,
        user_ids: &[i32],
        stage2: &Stage2Data,
        summary_dir: &Path,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let k = stage2.ranker_top_k;
        let d = stage2.out_features;
        let n_users = user_ids.len();
        let ctx_tag = format!("ranker_contextual_k_{k}");

        assert!(k > 0, "DbC violation: contextual hubness ranker_top_k must be > 0");
        assert!(d > 0, "DbC violation: contextual hubness out_features must be > 0");
        assert_eq!(stage2.movie_ids.len(), n_users * k);
        assert_eq!(stage2.user_reprs.len(), n_users * d);
        assert_eq!(stage2.cand_reprs.len(), n_users * k * d);

        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
        let movie_tier_map = collect_tier_map(&ctx.movie_tiers_df, "movie_id", "movie_tier")?;

        let norm_u = l2_normalize_rows(&stage2.user_reprs, d);
        let norm_c = l2_normalize_rows(&stage2.cand_reprs, d);

        let mut item_counts: FxHashMap<i32, u64> = FxHashMap::default();
        let mut item_sim_sum: FxHashMap<i32, f64> = FxHashMap::default();

        for u in 0..n_users {
            let u_vec = &norm_u[u * d..(u + 1) * d];
            for j in 0..k {
                let mid = stage2.movie_ids[u * k + j];
                let c_offset = (u * k + j) * d;
                let c_vec = &norm_c[c_offset..c_offset + d];
                let sim = dot_f64(u_vec, c_vec).clamp(-1.0, 1.0);
                *item_counts.entry(mid).or_insert(0) += 1;
                *item_sim_sum.entry(mid).or_insert(0.0) += sim;
            }
        }

        // Per-user slate contextual anisotropy (mean pairwise cosine similarity among candidates)
        let user_anisotropy: Vec<f64> = (0..n_users)
            .into_par_iter()
            .map(|u| {
                if k < 2 {
                    return 0.0;
                }
                let base = u * k * d;
                let mut sum = 0.0_f64;
                let mut pairs = 0usize;
                for i in 0..k {
                    let vi = &norm_c[base + i * d..base + (i + 1) * d];
                    for j in (i + 1)..k {
                        let vj = &norm_c[base + j * d..base + (j + 1) * d];
                        sum += dot_f64(vi, vj).clamp(-1.0, 1.0);
                        pairs += 1;
                    }
                }
                if pairs == 0 {
                    0.0
                } else {
                    (sum / (pairs as f64)).clamp(-1.0, 1.0)
                }
            })
            .collect();

        let mut user_utiers = Vec::with_capacity(n_users);
        let mut user_avg_nk = Vec::with_capacity(n_users);
        for (u_idx, &uid) in user_ids.iter().enumerate() {
            let row = &stage2.movie_ids[u_idx * k..(u_idx + 1) * k];
            let mean_nk = row
                .iter()
                .map(|m| item_counts.get(m).copied().unwrap_or(0) as f64)
                .sum::<f64>()
                / (k as f64);
            assert_finite(mean_nk, "ctx.avg_slate_nk");
            assert_in_range(user_anisotropy[u_idx], -1.0, 1.0, "ctx.avg_slate_anisotropy");
            user_utiers.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            user_avg_nk.push(mean_nk);
        }

        let mut u_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), user_ids),
                Column::new("user_tier".into(), &user_utiers),
                Column::new("avg_slate_nk".into(), &user_avg_nk),
                Column::new("avg_slate_anisotropy".into(), &user_anisotropy),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!(
                "contextual_hubness_user_stats_k_{k}_{ctx_tag}.parquet"
            )),
            &mut u_df,
        )?;

        let mut catalog_movies: Vec<(i32, i32)> = movie_tier_map
            .iter()
            .map(|(&mid, &mt)| (mid, mt))
            .collect();
        catalog_movies.sort_unstable_by_key(|&(mid, _)| mid);

        let mut item_mids = Vec::with_capacity(catalog_movies.len());
        let mut item_mtiers = Vec::with_capacity(catalog_movies.len());
        let mut item_nks_i64 = Vec::with_capacity(catalog_movies.len());
        let mut item_nks_f64 = Vec::with_capacity(catalog_movies.len());
        let mut item_avg_sim = Vec::with_capacity(catalog_movies.len());
        let mut retrieved_sims = Vec::new();
        let mut retrieved_nks = Vec::new();

        for &(mid, mt) in &catalog_movies {
            let nk = item_counts.get(&mid).copied().unwrap_or(0);
            let avg_sim = if nk > 0 {
                (item_sim_sum.get(&mid).copied().unwrap_or(0.0) / (nk as f64)).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            if nk > 0 {
                retrieved_sims.push(avg_sim);
                retrieved_nks.push(nk as f64);
            }
            item_mids.push(mid);
            item_mtiers.push(mt);
            item_nks_i64.push(nk as i64);
            item_nks_f64.push(nk as f64);
            item_avg_sim.push(avg_sim);
        }

        let mut i_df = DataFrame::new(
            item_mids.len(),
            vec![
                Column::new("movie_id".into(), &item_mids),
                Column::new("movie_tier".into(), &item_mtiers),
                Column::new("retrieval_count".into(), &item_nks_i64),
                Column::new("avg_sim_to_user".into(), &item_avg_sim),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!(
                "contextual_hubness_item_stats_k_{k}_{ctx_tag}.parquet"
            )),
            &mut i_df,
        )?;

        let ctx_skew = population_skewness(&item_nks_f64);
        let ctx_max_nk = item_nks_f64.iter().copied().fold(0.0_f64, f64::max);
        let (ctx_mean_sim, _) = mean_std_f64(&retrieved_sims);
        let ctx_corr = pearson_corr(&retrieved_nks, &retrieved_sims);
        let (ctx_exp_nk, _) = mean_std_f64(&user_avg_nk);
        let (ctx_exp_aniso, _) = mean_std_f64(&user_anisotropy);

        let mut metrics = JsonMap::new();
        metrics.insert(format!("ctx_hubness_skewness_{ctx_tag}"), json!(ctx_skew));
        metrics.insert(format!("ctx_hubness_max_nk_{ctx_tag}"), json!(ctx_max_nk));
        metrics.insert(format!("ctx_hubness_mean_sim_{ctx_tag}"), json!(ctx_mean_sim));
        metrics.insert(
            format!("ctx_hubness_centroid_corr_{ctx_tag}"),
            json!(ctx_corr),
        );
        metrics.insert(
            format!("ctx_exposure_mean_nk_{ctx_tag}"),
            json!(ctx_exp_nk),
        );
        metrics.insert(
            format!("ctx_exposure_mean_anisotropy_{ctx_tag}"),
            json!(ctx_exp_aniso),
        );

        let mut conclusions = Vec::new();
        if ctx_exp_aniso > 0.90 {
            conclusions.push(format!(
                "SEVERE GATv2 OVERSMOOTHING WARNING (k={k}): Mean contextual slate anisotropy is {ctx_exp_aniso:.3} (> 0.90). Candidate graph representations are collapsing toward a single direction."
            ));
        } else if ctx_exp_aniso > 0.70 {
            conclusions.push(format!(
                "MODERATE GATv2 ANISOTROPY (k={k}): Mean contextual slate anisotropy is {ctx_exp_aniso:.3} (0.70-0.90). Monitor message-passing depth and residual scaling."
            ));
        } else {
            conclusions.push(format!(
                "HEALTHY GATv2 EXPRESSIVITY (k={k}): Mean contextual slate anisotropy is {ctx_exp_aniso:.3} (<= 0.70), preserving strong candidate differentiation."
            ));
        }

        if ctx_skew > 5.0 {
            conclusions.push(format!(
                "HIGH CONTEXTUAL HUBNESS (k={k}): Stage-2 item N_k skewness is {ctx_skew:.2} (max N_k={ctx_max_nk:.0})."
            ));
        } else {
            conclusions.push(format!(
                "CONTROLLED CONTEXTUAL HUBNESS (k={k}): Stage-2 item N_k skewness is {ctx_skew:.2} (max N_k={ctx_max_nk:.0})."
            ));
        }

        let payload = json!({
            "metrics": JsonValue::Object(metrics),
            "automated_conclusions": conclusions,
        });
        write_json_pretty(
            &summary_dir.join(format!("contextual_hubness_k_{k}.json")),
            &payload,
        )?;
        Ok(payload)
    }

    // -------------------------------------------------------------------------
    // Suite 7a: Rank Agreement & Churn (Stage 1->2 and Stage 2->3)
    // -------------------------------------------------------------------------

    /// Computes Spearman's rank correlation over items common to `slate_a` and `slate_b`.
    /// Returns `None` when fewer than 2 items overlap.
    fn compute_overlap_and_spearman(slate_a: &[i32], slate_b: &[i32]) -> (f64, Option<f64>) {
        let k = slate_a.len().max(1);
        let mut pos_a: FxHashMap<i32, usize> = FxHashMap::default();
        for (idx, &mid) in slate_a.iter().enumerate() {
            pos_a.entry(mid).or_insert(idx);
        }
        let mut common_pairs: Vec<(usize, usize)> = Vec::new();
        let mut seen_b: FxHashSet<i32> = FxHashSet::default();
        for (idx_b, &mid) in slate_b.iter().enumerate() {
            if !seen_b.insert(mid) {
                continue;
            }
            if let Some(&idx_a) = pos_a.get(&mid) {
                common_pairs.push((idx_a, idx_b));
            }
        }
        let m = common_pairs.len();
        let overlap = (m as f64) / (k as f64);
        if m < 2 {
            return (overlap.clamp(0.0, 1.0), None);
        }

        // Convert raw positions among common items into 1..=m relative ranks
        let mut order_a: Vec<usize> = (0..m).collect();
        order_a.sort_unstable_by_key(|&i| common_pairs[i].0);
        let mut rank_a = vec![0.0_f64; m];
        for (r, &idx) in order_a.iter().enumerate() {
            rank_a[idx] = (r + 1) as f64;
        }

        let mut order_b: Vec<usize> = (0..m).collect();
        order_b.sort_unstable_by_key(|&i| common_pairs[i].1);
        let mut rank_b = vec![0.0_f64; m];
        for (r, &idx) in order_b.iter().enumerate() {
            rank_b[idx] = (r + 1) as f64;
        }

        let m_f = m as f64;
        let sum_d2: f64 = (0..m)
            .map(|i| {
                let d = rank_a[i] - rank_b[i];
                d * d
            })
            .sum();
        let rho = 1.0 - (6.0 * sum_d2) / (m_f * (m_f * m_f - 1.0));
        (overlap.clamp(0.0, 1.0), Some(rho.clamp(-1.0, 1.0)))
    }

    /// Suite 7a: Reusable rank agreement calculator for Stage-1->2 and Stage-2->3 transitions.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_rank_agreement(
        ctx: &OfflineEvalContext,
        user_ids: &[i32],
        slates_a: &[i32],
        slates_b: &[i32],
        top_k: usize,
        file_suffix: &str,
        transition_label: &str,
        summary_dir: &Path,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let n_users = user_ids.len();
        assert!(top_k > 0, "DbC violation: top_k must be > 0");
        assert_eq!(slates_a.len(), n_users * top_k);
        assert_eq!(slates_b.len(), n_users * top_k);

        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
        let mut col_utier = Vec::with_capacity(n_users);
        let mut col_overlap = Vec::with_capacity(n_users);
        let mut col_rho: Vec<Option<f64>> = Vec::with_capacity(n_users);

        for (u_idx, &uid) in user_ids.iter().enumerate() {
            let a = &slates_a[u_idx * top_k..(u_idx + 1) * top_k];
            let b = &slates_b[u_idx * top_k..(u_idx + 1) * top_k];
            let (ov, rho_opt) = compute_overlap_and_spearman(a, b);
            assert_in_range(ov, 0.0, 1.0, "overlap_at_k");
            if let Some(r) = rho_opt {
                assert_in_range(r, -1.0, 1.0, "spearman_rho");
            }
            col_utier.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            col_overlap.push(ov);
            col_rho.push(rho_opt);
        }

        let mut df_out = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), user_ids),
                Column::new("user_tier".into(), &col_utier),
                Column::new("overlap_at_k".into(), &col_overlap),
                Column::new("spearman_rho".into(), &col_rho),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!("rank_agreement_k_{top_k}{file_suffix}.parquet")),
            &mut df_out,
        )?;

        let (mean_ov, _) = mean_std_f64(&col_overlap);
        let valid_rhos: Vec<f64> = col_rho.iter().copied().flatten().collect();
        let (mean_rho, _) = mean_std_f64(&valid_rhos);

        let mut metrics = JsonMap::new();
        metrics.insert(format!("mean_overlap_at_{top_k}"), json!(mean_ov));
        metrics.insert(format!("mean_spearman_rho_at_{top_k}"), json!(mean_rho));

        let mut conclusions = Vec::new();
        if mean_ov > 0.85 && mean_rho > 0.80 {
            conclusions.push(format!(
                "LOW RE-ORDERING CHURN ({transition_label} @{top_k}): Overlap={:.1}%, Spearman rho={mean_rho:.3}. Downstream stage largely preserves upstream order.",
                mean_ov * 100.0
            ));
        } else if mean_ov < 0.30 {
            conclusions.push(format!(
                "AGGRESSIVE SLATE REWRITING ({transition_label} @{top_k}): Overlap={:.1}%, Spearman rho={mean_rho:.3}. Downstream stage substantially reshapes top-{top_k} slates.",
                mean_ov * 100.0
            ));
        } else {
            conclusions.push(format!(
                "MODERATE RE-RANKING CHURN ({transition_label} @{top_k}): Overlap={:.1}%, Spearman rho={mean_rho:.3}. Downstream stage meaningfully re-orders candidates while preserving core relevance.",
                mean_ov * 100.0
            ));
        }

        let payload = json!({
            "metrics": JsonValue::Object(metrics),
            "automated_conclusions": conclusions,
        });
        write_json_pretty(
            &summary_dir.join(format!("rank_agreement_k_{top_k}{file_suffix}.json")),
            &payload,
        )?;
        Ok(payload)
    }

    // -------------------------------------------------------------------------
    // Suite 7b: Stage-3 Qwen2.5 Reranker Diagnostics
    // -------------------------------------------------------------------------

    fn compute_user_ndcg_mrr(
        slate: &[i32],
        gt_set: &FxHashSet<i32>,
        idcg_table: &[f64],
    ) -> (f64, f64) {
        let k = slate.len();
        let n_pos = gt_set.len();
        if k == 0 || n_pos == 0 {
            return (0.0, 0.0);
        }
        let mut seen = FxHashSet::default();
        let mut dcg = 0.0_f64;
        let mut rr = 0.0_f64;
        for (pos0, &mid) in slate.iter().enumerate() {
            if !seen.insert(mid) {
                continue;
            }
            if gt_set.contains(&mid) {
                let rank = (pos0 + 1) as f64;
                dcg += 1.0 / (rank + 1.0).log2();
                let inv = 1.0 / rank;
                if inv > rr {
                    rr = inv;
                }
            }
        }
        let idcg = idcg_table[n_pos.min(k)];
        let ndcg = if idcg > 0.0 { dcg / idcg } else { 0.0 };
        (ndcg.clamp(0.0, 1.0), rr.clamp(0.0, 1.0))
    }

    /// Suite 7b: Evaluates Stage-3 Qwen2.5 latency, active/fallback rate, and Reranked-Only
    /// NDCG/MRR delta + Win/Loss/Net-Win rates over Stage-2 at `eval_top_k`.
    pub fn evaluate_reranker_diagnostics(
        ctx: &OfflineEvalContext,
        s2_top_k_movie_ids: &[i32],
        stage3: &Stage3Data,
        summary_dir: &Path,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let k = stage3.eval_top_k;
        let n_users = stage3.user_ids.len();
        assert_eq!(s2_top_k_movie_ids.len(), n_users * k);
        assert_eq!(stage3.movie_ids.len(), n_users * k);
        assert_eq!(stage3.reranked_indicators.len(), n_users);

        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
        let gt_df = ctx
            .pos_test_df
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

        let idcg_table = build_idcg_table(k);
        let empty_set = FxHashSet::default();

        let mut col_utier = Vec::with_capacity(n_users);
        let mut col_s2_ndcg = Vec::with_capacity(n_users);
        let mut col_rr_ndcg = Vec::with_capacity(n_users);
        let mut col_ndcg_delta = Vec::with_capacity(n_users);
        let mut col_s2_mrr = Vec::with_capacity(n_users);
        let mut col_rr_mrr = Vec::with_capacity(n_users);
        let mut col_mrr_delta = Vec::with_capacity(n_users);
        let mut col_win = Vec::with_capacity(n_users);
        let mut col_loss = Vec::with_capacity(n_users);

        let mut rr_only_s2_ndcg = Vec::new();
        let mut rr_only_rr_ndcg = Vec::new();
        let mut rr_only_ndcg_delta = Vec::new();
        let mut rr_only_s2_mrr = Vec::new();
        let mut rr_only_rr_mrr = Vec::new();
        let mut rr_only_mrr_delta = Vec::new();
        let mut rr_only_wins = 0usize;
        let mut rr_only_losses = 0usize;
        let mut rr_only_ties = 0usize;

        for (i, &uid) in stage3.user_ids.iter().enumerate() {
            let gt_set = user_gt.get(&uid).unwrap_or(&empty_set);
            let s2_row = &s2_top_k_movie_ids[i * k..(i + 1) * k];
            let rr_row = &stage3.movie_ids[i * k..(i + 1) * k];
            let (s2_n, s2_m) = compute_user_ndcg_mrr(s2_row, gt_set, &idcg_table);
            let (rr_n, rr_m) = compute_user_ndcg_mrr(rr_row, gt_set, &idcg_table);
            let d_n = rr_n - s2_n;
            let d_m = rr_m - s2_m;
            let is_win = if d_n > 1e-9 { 1.0 } else { 0.0 };
            let is_loss = if d_n < -1e-9 { 1.0 } else { 0.0 };

            col_utier.push(user_tier_map.get(&uid).copied().unwrap_or(-1));
            col_s2_ndcg.push(s2_n);
            col_rr_ndcg.push(rr_n);
            col_ndcg_delta.push(d_n);
            col_s2_mrr.push(s2_m);
            col_rr_mrr.push(rr_m);
            col_mrr_delta.push(d_m);
            col_win.push(is_win);
            col_loss.push(is_loss);

            if stage3.reranked_indicators[i] == 1 {
                rr_only_s2_ndcg.push(s2_n);
                rr_only_rr_ndcg.push(rr_n);
                rr_only_ndcg_delta.push(d_n);
                rr_only_s2_mrr.push(s2_m);
                rr_only_rr_mrr.push(rr_m);
                rr_only_mrr_delta.push(d_m);
                if d_n > 1e-9 {
                    rr_only_wins += 1;
                } else if d_n < -1e-9 {
                    rr_only_losses += 1;
                } else {
                    rr_only_ties += 1;
                }
            }
        }

        let mut lift_df = DataFrame::new(
            n_users,
            vec![
                Column::new("user_id".into(), &stage3.user_ids),
                Column::new("user_tier".into(), &col_utier),
                Column::new("s2_ndcg".into(), &col_s2_ndcg),
                Column::new("rr_ndcg".into(), &col_rr_ndcg),
                Column::new("ndcg_delta".into(), &col_ndcg_delta),
                Column::new("s2_mrr".into(), &col_s2_mrr),
                Column::new("rr_mrr".into(), &col_rr_mrr),
                Column::new("mrr_delta".into(), &col_mrr_delta),
                Column::new("win".into(), &col_win),
                Column::new("loss".into(), &col_loss),
                Column::new("reranked_indicator".into(), &stage3.reranked_indicators),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!("reranker_lift_k_{k}.parquet")),
            &mut lift_df,
        )?;

        let n_reranked = rr_only_ndcg_delta.len();
        let n_fallback = n_users.saturating_sub(n_reranked);
        let active_rate = if n_users > 0 {
            (n_reranked as f64) / (n_users as f64)
        } else {
            0.0
        };
        let fallback_rate = if n_users > 0 {
            (n_fallback as f64) / (n_users as f64)
        } else {
            0.0
        };
        let ms_per_query = if n_users > 0 {
            stage3.total_inference_ms / (n_users as f64)
        } else {
            0.0
        };
        let qps = if stage3.total_inference_ms > 1e-9 {
            (n_users as f64) / (stage3.total_inference_ms / 1000.0)
        } else {
            0.0
        };

        let (all_s2_n, _) = mean_std_f64(&col_s2_ndcg);
        let (all_rr_n, _) = mean_std_f64(&col_rr_ndcg);
        let (all_dn, _) = mean_std_f64(&col_ndcg_delta);
        let (all_s2_m, _) = mean_std_f64(&col_s2_mrr);
        let (all_rr_m, _) = mean_std_f64(&col_rr_mrr);
        let (all_dm, _) = mean_std_f64(&col_mrr_delta);

        let (ro_s2_n, _) = mean_std_f64(&rr_only_s2_ndcg);
        let (ro_rr_n, _) = mean_std_f64(&rr_only_rr_ndcg);
        let (ro_dn, _) = mean_std_f64(&rr_only_ndcg_delta);
        let (ro_s2_m, _) = mean_std_f64(&rr_only_s2_mrr);
        let (ro_rr_m, _) = mean_std_f64(&rr_only_rr_mrr);
        let (ro_dm, _) = mean_std_f64(&rr_only_mrr_delta);

        let (win_rate, loss_rate, tie_rate, net_win_rate) = if n_reranked > 0 {
            let nr = n_reranked as f64;
            let w = (rr_only_wins as f64) / nr;
            let l = (rr_only_losses as f64) / nr;
            let t = (rr_only_ties as f64) / nr;
            (w, l, t, w - l)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        assert_in_range(active_rate, 0.0, 1.0, "reranker_active_rate");
        assert_in_range(fallback_rate, 0.0, 1.0, "cold_start_fallback_rate");
        assert_in_range(net_win_rate, -1.0, 1.0, "reranked_only_net_win_rate_vs_s2");

        let mut metrics = JsonMap::new();
        metrics.insert("n_users_evaluated".to_string(), json!(n_users as f64));
        metrics.insert("n_users_reranked".to_string(), json!(n_reranked as f64));
        metrics.insert("n_users_fallback".to_string(), json!(n_fallback as f64));
        metrics.insert("reranker_active_rate".to_string(), json!(active_rate));
        metrics.insert("cold_start_fallback_rate".to_string(), json!(fallback_rate));
        metrics.insert(
            "total_inference_ms".to_string(),
            json!(stage3.total_inference_ms),
        );
        metrics.insert("ms_per_query".to_string(), json!(ms_per_query));
        metrics.insert("queries_per_sec".to_string(), json!(qps));
        metrics.insert("all_s2_ndcg_mean".to_string(), json!(all_s2_n));
        metrics.insert("all_rr_ndcg_mean".to_string(), json!(all_rr_n));
        metrics.insert("all_ndcg_delta_mean".to_string(), json!(all_dn));
        metrics.insert("all_s2_mrr_mean".to_string(), json!(all_s2_m));
        metrics.insert("all_rr_mrr_mean".to_string(), json!(all_rr_m));
        metrics.insert("all_mrr_delta_mean".to_string(), json!(all_dm));
        metrics.insert("reranked_only_s2_ndcg_mean".to_string(), json!(ro_s2_n));
        metrics.insert("reranked_only_rr_ndcg_mean".to_string(), json!(ro_rr_n));
        metrics.insert("reranked_only_ndcg_delta_mean".to_string(), json!(ro_dn));
        metrics.insert("reranked_only_s2_mrr_mean".to_string(), json!(ro_s2_m));
        metrics.insert("reranked_only_rr_mrr_mean".to_string(), json!(ro_rr_m));
        metrics.insert("reranked_only_mrr_delta_mean".to_string(), json!(ro_dm));
        metrics.insert("reranked_only_win_rate_vs_s2".to_string(), json!(win_rate));
        metrics.insert("reranked_only_loss_rate_vs_s2".to_string(), json!(loss_rate));
        metrics.insert("reranked_only_tie_rate_vs_s2".to_string(), json!(tie_rate));
        metrics.insert(
            "reranked_only_net_win_rate_vs_s2".to_string(),
            json!(net_win_rate),
        );

        let mut conclusions = Vec::new();
        if ro_dn > 0.005 && net_win_rate > 0.0 {
            conclusions.push(format!(
                "POSITIVE STAGE-3 RERANKER LIFT (@{k}): Reranked-only NDCG delta={ro_dn:+.4}, MRR delta={ro_dm:+.4}, Net Win Rate={:+.1}% (Win={:.1}%, Loss={:.1}%).",
                net_win_rate * 100.0, win_rate * 100.0, loss_rate * 100.0
            ));
        } else if ro_dn < -0.005 {
            conclusions.push(format!(
                "STAGE-3 RERANKER REGRESSION (@{k}): Reranked-only NDCG delta={ro_dn:+.4}, MRR delta={ro_dm:+.4}, Net Win Rate={:+.1}% vs Stage-2.",
                net_win_rate * 100.0
            ));
        } else {
            conclusions.push(format!(
                "NEUTRAL STAGE-3 RERANKER IMPACT (@{k}): Reranked-only NDCG delta={ro_dn:+.4}, Net Win Rate={:+.1}%.",
                net_win_rate * 100.0
            ));
        }
        conclusions.push(format!(
            "STAGE-3 SERVING PROFILE: Active rate={:.1}% ({n_reranked}/{n_users}), Fallback rate={:.1}%, Latency={ms_per_query:.2} ms/query ({qps:.1} QPS).",
            active_rate * 100.0, fallback_rate * 100.0
        ));

        let payload = json!({
            "metrics": JsonValue::Object(metrics),
            "automated_conclusions": conclusions,
        });
        write_json_pretty(&summary_dir.join("reranker_diagnostics.json"), &payload)?;
        Ok(payload)
    }

    // -------------------------------------------------------------------------
    // Suite 8: Cold-Start Simulations (Pure Helpers + Live Orchestrators)
    // -------------------------------------------------------------------------

    /// Deterministically selects up to `num_per_tier` entities per tier (0, 1, 2)
    /// having at least `min_positives` rows in `pos_test_df`, ordered via Knuth hash.
    /// Returns `(entity_ids, first_timestamps)`.
    pub fn sample_cold_start_entities_per_tier(
        pos_test_df: &LazyFrame,
        tiers_df: &LazyFrame,
        id_col: &str,
        tier_col: &str,
        min_positives: u32,
        num_per_tier: usize,
    ) -> AnyResult<(Vec<i32>, Vec<i64>)> {
        let joined = pos_test_df
            .clone()
            .select([
                col(id_col).cast(DataType::Int32),
                col("timestamp").cast(DataType::Int64),
            ])
            .left_join(
                tiers_df.clone().select([
                    col(id_col).cast(DataType::Int32),
                    col(tier_col).cast(DataType::Int32),
                ]),
                col(id_col),
                col(id_col),
            )
            .group_by([col(id_col), col(tier_col)])
            .agg([
                len().alias("test_interaction_count"),
                col("timestamp").min().alias("first_timestamp"),
            ])
            .filter(col("test_interaction_count").gt_eq(lit(min_positives)))
            .collect()?;

        let id_ca = joined.column(id_col)?.i32()?;
        let tier_ca = joined.column(tier_col)?.i32()?;
        let ts_ca = joined.column("first_timestamp")?.i64()?;

        let mut by_tier: [Vec<(u64, i32, i64)>; 3] = Default::default();
        for ((id_opt, t_opt), ts_opt) in id_ca.iter().zip(tier_ca.iter()).zip(ts_ca.iter()) {
            if let (Some(id), Some(t), Some(ts)) = (id_opt, t_opt, ts_opt) {
                if (0..=2).contains(&t) {
                    by_tier[t as usize].push((knuth_hash_id(id), id, ts));
                }
            }
        }

        let mut selected_ids = Vec::new();
        let mut selected_ts = Vec::new();
        for bucket in &mut by_tier {
            bucket.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, id, ts) in bucket.iter().take(num_per_tier) {
                selected_ids.push(id);
                selected_ts.push(ts);
            }
        }
        Ok((selected_ids, selected_ts))
    }

    /// Remaps `pos_test_df` and appends inherited tier rows for phantom cold-start entities
    /// (works for both `id_col = "movie_id"` and `id_col = "user_id"`).
    pub fn remap_cold_start_ground_truth(
        pos_test_df: &LazyFrame,
        tiers_df: &LazyFrame,
        id_col: &str,
        tier_col: &str,
        original_ids: &[i32],
        new_ids: &[i32],
    ) -> AnyResult<(LazyFrame, LazyFrame)> {
        assert_eq!(original_ids.len(), new_ids.len());
        let orig_tier_map = collect_tier_map(tiers_df, id_col, tier_col)?;
        let inherited_tiers: Vec<i32> = original_ids
            .iter()
            .map(|oid| orig_tier_map.get(oid).copied().unwrap_or(2))
            .collect();

        let appended_tiers = DataFrame::new(
            new_ids.len(),
            vec![
                Column::new(id_col.into(), new_ids),
                Column::new(tier_col.into(), &inherited_tiers),
            ],
        )?
        .lazy();

        let augmented_tiers = concat(
            [
                tiers_df.clone().select([
                    col(id_col).cast(DataType::Int32),
                    col(tier_col).cast(DataType::Int32),
                ]),
                appended_tiers,
            ],
            UnionArgs::default(),
        )?;

        let mapping_df = DataFrame::new(
            original_ids.len(),
            vec![
                Column::new(id_col.into(), original_ids),
                Column::new("__phantom_id".into(), new_ids),
            ],
        )?
        .lazy();

        let base_df = pos_test_df
            .clone()
            .with_column(col(id_col).cast(DataType::Int32))
            .collect()?;
        let n_before = base_df.height();

        let remapped = base_df
            .lazy()
            .left_join(mapping_df, col(id_col), col(id_col))
            .with_column(
                when(col("__phantom_id").is_not_null())
                    .then(col("__phantom_id"))
                    .otherwise(col(id_col))
                    .alias(id_col),
            )
            .drop(by_name(["__phantom_id"], true, false))
            .collect()?;
        assert_join_cardinality_preserved(
            n_before,
            remapped.height(),
            &format!("remap_cold_start_gt({id_col})"),
        );

        Ok((remapped.lazy(), augmented_tiers))
    }

    /// Stage-3 Cold-Start Movies phantom ID substitution:
    /// Substitutes `phantom_id -> original_movie_id` inside each user's `ranker_top_k` slate
    /// ONLY when `original_movie_id` is not already present in that user's slate (to avoid
    /// duplicates in the Qwen2.5 prompt). Returns `(substituted_flat_ids, per_user_restore_maps)`.
    pub fn substitute_phantom_ids_for_reranker(
        s2_movie_ids: &[i32],
        ranker_top_k: usize,
        phantom_to_orig: &FxHashMap<i32, i32>,
    ) -> (Vec<i32>, Vec<FxHashMap<i32, i32>>) {
        assert_eq!(s2_movie_ids.len() % ranker_top_k, 0);
        let n_users = s2_movie_ids.len() / ranker_top_k;
        let mut substituted = s2_movie_ids.to_vec();
        let mut restore_maps = Vec::with_capacity(n_users);

        for u in 0..n_users {
            let row = &mut substituted[u * ranker_top_k..(u + 1) * ranker_top_k];
            let mut present: FxHashSet<i32> = row.iter().copied().collect();
            let mut restore: FxHashMap<i32, i32> = FxHashMap::default();
            for slot in row.iter_mut() {
                if let Some(&orig_id) = phantom_to_orig.get(slot) {
                    if !present.contains(&orig_id) {
                        let phantom = *slot;
                        *slot = orig_id;
                        present.insert(orig_id);
                        restore.insert(orig_id, phantom);
                    }
                }
            }
            restore_maps.push(restore);
        }
        (substituted, restore_maps)
    }

    /// Restores substituted `original_movie_id -> phantom_id` in Stage-3 reranker outputs.
    pub fn restore_phantom_ids_from_reranker(
        rr_movie_ids: &[i32],
        eval_top_k: usize,
        restore_maps: &[FxHashMap<i32, i32>],
    ) -> Vec<i32> {
        assert_eq!(rr_movie_ids.len(), restore_maps.len() * eval_top_k);
        let mut restored = rr_movie_ids.to_vec();
        for (u, restore) in restore_maps.iter().enumerate() {
            if restore.is_empty() {
                continue;
            }
            let row = &mut restored[u * eval_top_k..(u + 1) * eval_top_k];
            for slot in row.iter_mut() {
                if let Some(&phantom) = restore.get(slot) {
                    *slot = phantom;
                }
            }
        }
        restored
    }

    /// Live Cold-Start Movies Simulation following `cold-start-movies-simulation-recipe`.
    #[allow(clippy::too_many_arguments)]
    async fn run_cold_start_movies_simulation(
        harness: &TestHarness,
        ctx: &OfflineEvalContext,
        warm_cache: &WarmStageCache,
        ranker_metadata: &RankerModelMetadata,
        reranker_metadata: Option<&RerankerModelMetadata>,
        user_history: &UserHistory,
        summary_dir: &Path,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let num_per_tier: usize = 167;
        let embed_len = ctx.tower_embed_len;
        let num_candidates = ranker_metadata.num_candidates;
        let (original_movie_catalog, min_movie_id) =
            harness.orchestrator._get_movies_embedding_catalog();
        let num_catalog_movies = original_movie_catalog.len() / embed_len;
        let next_movie_id: i32 = (min_movie_id + num_catalog_movies) as i32;
        let movie_oov_id: i32 = (min_movie_id - 1) as i32;

        let (original_movie_ids, _) = sample_cold_start_entities_per_tier(
            &ctx.pos_test_df,
            &ctx.movie_tiers_df,
            "movie_id",
            "movie_tier",
            5,
            num_per_tier,
        )?;
        let new_movie_ids: Vec<i32> =
            (next_movie_id..next_movie_id + (original_movie_ids.len() as i32)).collect();

        // Encode cold-start movie embeddings with `movie_oov_id` and real genre metadata
        let candidate_model_version = Some(VersionChoice::Version(harness.query_version_num));
        let movie_db = MovieDb::new(harness.movies_path.clone())?;
        let request = movie_db
            .get_request(&original_movie_ids, candidate_model_version.clone())
            .ok_or_else(|| Status::invalid_argument("Error trying to form MoviesRequest"))?;
        let mut movies_request: MoviesRequest = request.into_inner();
        movies_request.movie_ids = vec![movie_oov_id; new_movie_ids.len()];

        let query_model_path = harness.orchestrator.get_query_models_path();
        let client = CandidateModelClient::new(
            harness.candidate_uri.clone(),
            query_model_path.to_string(),
        )
        .await;
        let new_movie_embeddings: Vec<f32> = client
            .get_movies_embeddings(movies_request, candidate_model_version)
            .await?;

        let mut new_movies_catalog =
            Vec::with_capacity(original_movie_catalog.len() + new_movie_embeddings.len());
        new_movies_catalog.extend_from_slice(&original_movie_catalog);
        new_movies_catalog.extend_from_slice(&new_movie_embeddings);
        let new_catalog_size = new_movies_catalog.len() / embed_len;

        let new_searcher = Searcher::new_detached(
            &new_movies_catalog,
            embed_len,
            num_candidates,
            min_movie_id,
        )?;

        // Stage 1: reuse warm user embeddings against detached searcher
        let cs_candidate_ids = harness
            .orchestrator
            ._get_approx_nearest_neighbors(
                &warm_cache.stage1.user_ids,
                &warm_cache.stage1.timestamps,
                &warm_cache.stage1.user_embeddings,
                user_history,
                &new_searcher,
                num_candidates,
            )
            .await?
            .into_inner();

        let cs_stage1 = Stage1Data {
            user_ids: warm_cache.stage1.user_ids.clone(),
            timestamps: warm_cache.stage1.timestamps.clone(),
            user_embeddings: warm_cache.stage1.user_embeddings.clone(),
            candidate_ids: cs_candidate_ids,
            num_candidates,
            embed_len,
        };

        // Stage 2 (if active): run batched GATv2 ranker against detached searcher
        let cs_stage2 = if harness.analysis_type.includes_stage2() {
            Some(
                run_stage2_once(
                    harness,
                    &cs_stage1,
                    ranker_metadata,
                    &new_searcher,
                    user_history,
                )
                .await?,
            )
        } else {
            None
        };

        // Stage 3 (if active): phantom->original ID substitution + restoration
        let cs_stage3 = if let (Some(s2), Some(rr_meta)) = (&cs_stage2, reranker_metadata) {
            assert_stage_cutoff_compatible(ranker_metadata.top_k, rr_meta.num_candidates);
            let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
            let cap = resolve_reranker_user_cap(
                &rr_meta.quantize_mode,
                true,
                harness.reranker_cold_start_max_users_override,
            );
            let selected =
                select_stratified_prefix_indices(&cs_stage1.user_ids, &user_tier_map, cap);

            let phantom_to_orig: FxHashMap<i32, i32> = new_movie_ids
                .iter()
                .copied()
                .zip(original_movie_ids.iter().copied())
                .collect();
            let (sub_s2_movies, all_restore_maps) = substitute_phantom_ids_for_reranker(
                &s2.movie_ids,
                s2.ranker_top_k,
                &phantom_to_orig,
            );
            let sub_s2 = Stage2Data {
                movie_ids: sub_s2_movies,
                scores: s2.scores.clone(),
                user_reprs: s2.user_reprs.clone(),
                cand_reprs: s2.cand_reprs.clone(),
                ranker_top_k: s2.ranker_top_k,
                out_features: s2.out_features,
            };
            let mut s3_out = run_stage3_once(
                harness,
                &cs_stage1,
                &sub_s2,
                ranker_metadata,
                rr_meta,
                &selected,
            )
            .await?;
            let sel_restore_maps: Vec<FxHashMap<i32, i32>> = selected
                .iter()
                .map(|&idx| all_restore_maps[idx].clone())
                .collect();
            s3_out.movie_ids = restore_phantom_ids_from_reranker(
                &s3_out.movie_ids,
                s3_out.eval_top_k,
                &sel_restore_maps,
            );
            Some(s3_out)
        } else {
            None
        };

        let (remapped_gt, augmented_movie_tiers) = remap_cold_start_ground_truth(
            &ctx.pos_test_df,
            &ctx.movie_tiers_df,
            "movie_id",
            "movie_tier",
            &original_movie_ids,
            &new_movie_ids,
        )?;

        let cs_cache = WarmStageCache {
            stage1: cs_stage1,
            stage2: cs_stage2,
            stage3: cs_stage3,
        };
        let cs_slates =
            build_evaluated_slates(harness.analysis_type, &cs_cache, ranker_metadata.top_k);
        let mut out_map = JsonMap::new();
        for slate in &cs_slates {
            let block = evaluate_stratified_metrics(
                ctx,
                &remapped_gt,
                &ctx.user_tiers_df,
                &augmented_movie_tiers,
                new_catalog_size,
                slate,
                "_cold_start_movies",
                parquet_dir,
            )?;
            out_map.insert(slate.tag.clone(), block);
        }
        let payload = JsonValue::Object(out_map);
        write_json_pretty(
            &summary_dir.join("stratified_metrics_cold_start_movies.json"),
            &payload,
        )?;
        Ok(payload)
    }

    /// Live Cold-Start Users Simulation following `cold-start-users-simulation-recipe`.
    #[allow(clippy::too_many_arguments)]
    async fn run_cold_start_users_simulation(
        harness: &TestHarness,
        ctx: &OfflineEvalContext,
        ranker_metadata: &RankerModelMetadata,
        reranker_metadata: Option<&RerankerModelMetadata>,
        searcher: &Searcher,
        user_history: &UserHistory,
        summary_dir: &Path,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let num_per_tier: usize = 167;
        let num_candidates = ranker_metadata.num_candidates;
        let embed_len = ctx.tower_embed_len;

        let (original_user_ids, first_timestamps) = sample_cold_start_entities_per_tier(
            &ctx.pos_test_df,
            &ctx.user_tiers_df,
            "user_id",
            "user_tier",
            5,
            num_per_tier,
        )?;
        let id0: i32 = (ctx.num_catalog_users + 1) as i32;
        let new_user_ids: Vec<i32> = (id0..id0 + (original_user_ids.len() as i32)).collect();

        // Stage 1: real demographics from UserDb, OOV user_id = 0, history masked by original_user_ids
        let ranker_ver_opt = harness
            .analysis_type
            .includes_stage2()
            .then_some(harness.ranker_version_num);
        let reranker_ver_opt = harness
            .analysis_type
            .includes_stage3()
            .then_some(harness.reranker_version_num);

        let mut users_request = harness
            .orchestrator
            .get_users_request(
                &original_user_ids,
                &first_timestamps,
                Some(harness.query_version_num),
                ranker_ver_opt,
                reranker_ver_opt,
                Some(num_candidates as u32),
                None,
                None,
            )
            .await?
            .into_inner();
        users_request.user_ids = vec![0i32; new_user_ids.len()];
        users_request.k = Some(num_candidates as u32);
        users_request.n_users = original_user_ids.len() as u32;

        let ann_resp: CandidatesResponse = harness
            .orchestrator
            ._approx_nearest_neighbors_impl(
                &users_request,
                Some(&original_user_ids),
                user_history,
                searcher,
            )
            .await?
            .into_inner();

        let cs_stage1 = Stage1Data {
            user_ids: new_user_ids.clone(),
            timestamps: first_timestamps,
            user_embeddings: ann_resp.user_embeddings,
            candidate_ids: ann_resp.candidate_ids,
            num_candidates,
            embed_len,
        };

        // Stage 2 (if active): run with phantom new_user_ids (zero history in UserHistory)
        let cs_stage2 = if harness.analysis_type.includes_stage2() {
            Some(
                run_stage2_once(harness, &cs_stage1, ranker_metadata, searcher, user_history)
                    .await?,
            )
        } else {
            None
        };

        // Stage 3 (if active): run with phantom new_user_ids and assert 100% Stage-2 fallback
        let cs_stage3 = if let (Some(s2), Some(rr_meta)) = (&cs_stage2, reranker_metadata) {
            assert_stage_cutoff_compatible(ranker_metadata.top_k, rr_meta.num_candidates);
            let all_idx: Vec<usize> = (0..cs_stage1.user_ids.len()).collect();
            let s3_out = run_stage3_once(
                harness,
                &cs_stage1,
                s2,
                ranker_metadata,
                rr_meta,
                &all_idx,
            )
            .await?;
            assert!(
                s3_out.reranked_indicators.iter().all(|&ind| ind == 0),
                "DbC violation: cold-start zero-history users must all take Stage-3 fallback (reranked_indicator == 0)"
            );
            Some(s3_out)
        } else {
            None
        };

        let (remapped_gt, augmented_user_tiers) = remap_cold_start_ground_truth(
            &ctx.pos_test_df,
            &ctx.user_tiers_df,
            "user_id",
            "user_tier",
            &original_user_ids,
            &new_user_ids,
        )?;

        let cs_cache = WarmStageCache {
            stage1: cs_stage1,
            stage2: cs_stage2,
            stage3: cs_stage3,
        };
        let cs_slates =
            build_evaluated_slates(harness.analysis_type, &cs_cache, ranker_metadata.top_k);
        let mut out_map = JsonMap::new();
        for slate in &cs_slates {
            let block = evaluate_stratified_metrics(
                ctx,
                &remapped_gt,
                &augmented_user_tiers,
                &ctx.movie_tiers_df,
                ctx.num_catalog_movies,
                slate,
                "_cold_start_users",
                parquet_dir,
            )?;
            out_map.insert(slate.tag.clone(), block);
        }
        let payload = JsonValue::Object(out_map);
        write_json_pretty(
            &summary_dir.join("stratified_metrics_cold_start_users.json"),
            &payload,
        )?;
        Ok(payload)
    }

    // -------------------------------------------------------------------------
    // Suite 9: Hypersphere Geometry, Spherical Fidelity, Cross-Modality &
    //          Pure-Rust Cosine UMAP / t-SNE + 8 PNGs per Active Modality
    // -------------------------------------------------------------------------

    /// Computes Wang & Isola log-uniformity (`t = 2.0`) and pointwise log-potentials `u_i`
    /// over unit-normalized `(N * dim)` embeddings in parallel via Rayon.
    pub fn compute_uniformity_and_potentials(
        unit_embs: &[f32],
        dim: usize,
        t_param: f64,
    ) -> (f64, Vec<f64>) {
        assert!(dim > 0, "DbC violation: uniformity dim must be > 0");
        let n = unit_embs.len() / dim;
        if n <= 1 {
            return (0.0, vec![0.0; n]);
        }
        let inv_nm1 = 1.0 / ((n - 1) as f64);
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
                (sum * inv_nm1).max(1e-12)
            })
            .collect();

        let potentials: Vec<f64> = row_means.iter().map(|&rm| rm.ln()).collect();
        let mean_of_means = (row_means.iter().sum::<f64>() / (n as f64)).max(1e-12);
        let global_uniformity = mean_of_means.ln();
        assert_finite(global_uniformity, "wang_isola_uniformity");
        (global_uniformity, potentials)
    }

    /// Computes intrinsic `k`-NN hubness counts `N_k(i)` over unit-normalized embeddings,
    /// returning `(counts, population_skewness, antihub_pct, max_count)`.
    pub fn compute_intrinsic_knn_hubness(
        unit_embs: &[f32],
        dim: usize,
        knn_k: usize,
    ) -> (Vec<i32>, f64, f64, i32) {
        assert!(dim > 0, "DbC violation: intrinsic k-NN hubness dim must be > 0");
        let n = unit_embs.len() / dim;
        if n <= 1 || knn_k == 0 {
            return (vec![0i32; n], 0.0, 0.0, 0);
        }
        let eff_k = knn_k.min(n - 1);

        let all_neighbors: Vec<Vec<usize>> = (0..n)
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
                if eff_k < sims.len() {
                    sims.select_nth_unstable_by(eff_k - 1, |a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                }
                sims.into_iter().take(eff_k).map(|(_, j)| j).collect()
            })
            .collect();

        let mut counts = vec![0i32; n];
        for row in all_neighbors {
            for j in row {
                counts[j] += 1;
            }
        }
        let counts_f: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
        let skew = population_skewness(&counts_f);
        let antihubs = counts.iter().filter(|&&c| c == 0).count();
        let antihub_pct = (antihubs as f64) / (n as f64);
        let max_count = counts.iter().copied().max().unwrap_or(0);
        assert_finite(skew, "intrinsic_knn_skewness");
        assert_in_range(antihub_pct, 0.0, 1.0, "intrinsic_knn_antihub_pct");
        (counts, skew, antihub_pct, max_count)
    }

    /// Suite 9a: Evaluates Wang & Isola Uniformity (`t=2.0`), Positive-Pair Alignment,
    /// and intrinsic `k=20` movie hubness/anti-hubs. Exports consumer Parquets
    /// `user_embedding_hubness_{geo_tag}.parquet` and `movie_embedding_hubness_{geo_tag}.parquet`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_hypersphere_geometry(
        ctx: &OfflineEvalContext,
        user_ids: &[i32],
        user_embs: &[f32],
        movie_ids: &[i32],
        movie_embs: &[f32],
        dim: usize,
        geo_tag: &str,
        parquet_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let norm_u = l2_normalize_rows(user_embs, dim);
        let norm_m = l2_normalize_rows(movie_embs, dim);
        let n_u = user_ids.len();
        let n_m = movie_ids.len();
        assert_eq!(norm_u.len(), n_u * dim);
        assert_eq!(norm_m.len(), n_m * dim);

        let user_tier_map = collect_tier_map(&ctx.user_tiers_df, "user_id", "user_tier")?;
        let movie_tier_map = collect_tier_map(&ctx.movie_tiers_df, "movie_id", "movie_tier")?;

        let t_param = 2.0_f64;
        let knn_k = 20usize;

        let (global_item_uni, movie_potentials) =
            compute_uniformity_and_potentials(&norm_m, dim, t_param);
        let (movie_k_occ, item_hub_skew, item_antihub_pct, item_max_hub) =
            compute_intrinsic_knn_hubness(&norm_m, dim, knn_k);
        let (global_user_uni, user_potentials) =
            compute_uniformity_and_potentials(&norm_u, dim, t_param);

        let mut metrics = JsonMap::new();
        metrics.insert("uniformity_global_item".to_string(), json!(global_item_uni));
        metrics.insert("uniformity_global_user".to_string(), json!(global_user_uni));
        metrics.insert("hubness_item_k20_skewness".to_string(), json!(item_hub_skew));
        metrics.insert(
            "hubness_item_k20_antihub_pct".to_string(),
            json!(item_antihub_pct),
        );
        metrics.insert(
            "hubness_item_k20_max_count".to_string(),
            json!(item_max_hub as f64),
        );

        let m_tiers: Vec<i32> = movie_ids
            .iter()
            .map(|mid| movie_tier_map.get(mid).copied().unwrap_or(-1))
            .collect();
        let u_tiers: Vec<i32> = user_ids
            .iter()
            .map(|uid| user_tier_map.get(uid).copied().unwrap_or(-1))
            .collect();

        // Movie-tier uniformity, potential mean, and k-NN hubness mean
        for mt in 0..3 {
            let mut sub_embs = Vec::new();
            let mut sub_pots = Vec::new();
            let mut sub_kocc = Vec::new();
            for i in 0..n_m {
                if m_tiers[i] == mt as i32 {
                    sub_embs.extend_from_slice(&norm_m[i * dim..(i + 1) * dim]);
                    sub_pots.push(movie_potentials[i]);
                    sub_kocc.push(movie_k_occ[i] as f64);
                }
            }
            let (tier_uni, _) = if !sub_pots.is_empty() {
                compute_uniformity_and_potentials(&sub_embs, dim, t_param)
            } else {
                (0.0, Vec::new())
            };
            let (pot_m, _) = mean_std_f64(&sub_pots);
            let (kocc_m, _) = mean_std_f64(&sub_kocc);
            metrics.insert(format!("uniformity_movie_tier_{mt}"), json!(tier_uni));
            metrics.insert(format!("movie_potential_mean_tier_{mt}"), json!(pot_m));
            metrics.insert(
                format!("hubness_item_k20_mean_movie_tier_{mt}"),
                json!(kocc_m),
            );
        }

        // User-tier uniformity
        let mut u_tier_unis = [0.0_f64; 3];
        for ut in 0..3 {
            let mut sub_embs = Vec::new();
            let mut count = 0usize;
            for i in 0..n_u {
                if u_tiers[i] == ut as i32 {
                    sub_embs.extend_from_slice(&norm_u[i * dim..(i + 1) * dim]);
                    count += 1;
                }
            }
            let (tier_uni, _) = if count > 1 {
                compute_uniformity_and_potentials(&sub_embs, dim, t_param)
            } else {
                (0.0, Vec::new())
            };
            u_tier_unis[ut] = tier_uni;
            metrics.insert(format!("uniformity_user_tier_{ut}"), json!(tier_uni));
        }

        // Positive-pair alignment E[||u - m||^2] = E[2 - 2<u, m>] in [0, 4]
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

        let pos_df = ctx
            .pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;

        let mut all_align = Vec::new();
        let mut u_tier_align: [Vec<f64>; 3] = Default::default();
        let mut m_tier_align: [Vec<f64>; 3] = Default::default();
        let mut per_user_align_acc: FxHashMap<i32, (f64, usize)> = FxHashMap::default();
        let mut per_movie_align_acc: FxHashMap<i32, (f64, usize)> = FxHashMap::default();

        for (u_opt, m_opt) in pos_df
            .column("user_id")?
            .i32()?
            .iter()
            .zip(pos_df.column("movie_id")?.i32()?.iter())
        {
            if let (Some(uid), Some(mid)) = (u_opt, m_opt) {
                if let (Some(&ui), Some(&mi)) = (u_idx_map.get(&uid), m_idx_map.get(&mid)) {
                    let vu = &norm_u[ui * dim..(ui + 1) * dim];
                    let vm = &norm_m[mi * dim..(mi + 1) * dim];
                    let cos = dot_f64(vu, vm).clamp(-1.0, 1.0);
                    let dist_sq = (2.0 - 2.0 * cos).clamp(0.0, 4.0);
                    assert_in_range(dist_sq, 0.0, 4.0, "pos_alignment_dist_sq");

                    all_align.push(dist_sq);
                    let ut = u_tiers[ui];
                    if (0..=2).contains(&ut) {
                        u_tier_align[ut as usize].push(dist_sq);
                    }
                    let mt = m_tiers[mi];
                    if (0..=2).contains(&mt) {
                        m_tier_align[mt as usize].push(dist_sq);
                    }
                    let eu = per_user_align_acc.entry(uid).or_insert((0.0, 0));
                    eu.0 += dist_sq;
                    eu.1 += 1;
                    let em = per_movie_align_acc.entry(mid).or_insert((0.0, 0));
                    em.0 += dist_sq;
                    em.1 += 1;
                }
            }
        }

        let (align_global, _) = mean_std_f64(&all_align);
        assert_in_range(align_global, 0.0, 4.0, "alignment_global");
        metrics.insert("alignment_global".to_string(), json!(align_global));
        metrics.insert("alignment_n_pairs".to_string(), json!(all_align.len() as f64));

        let mut u_tier_align_means = [0.0_f64; 3];
        for t in 0..3 {
            let (ua, _) = mean_std_f64(&u_tier_align[t]);
            let (ma, _) = mean_std_f64(&m_tier_align[t]);
            u_tier_align_means[t] = ua;
            metrics.insert(format!("alignment_user_tier_{t}"), json!(ua));
            metrics.insert(format!("alignment_movie_tier_{t}"), json!(ma));
        }

        // Export consumer Parquets: user_embedding_hubness_{geo_tag}.parquet & movie_embedding_hubness_{geo_tag}.parquet
        let col_user_align: Vec<Option<f64>> = user_ids
            .iter()
            .map(|uid| per_user_align_acc.get(uid).map(|&(s, c)| s / (c as f64)))
            .collect();
        let mut user_geo_df = DataFrame::new(
            n_u,
            vec![
                Column::new("user_id".into(), user_ids),
                Column::new("user_tier".into(), &u_tiers),
                Column::new("user_uniformity_potential".into(), &user_potentials),
                Column::new("user_pos_alignment".into(), &col_user_align),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!("user_embedding_hubness_{geo_tag}.parquet")),
            &mut user_geo_df,
        )?;

        let col_movie_align: Vec<Option<f64>> = movie_ids
            .iter()
            .map(|mid| per_movie_align_acc.get(mid).map(|&(s, c)| s / (c as f64)))
            .collect();
        let mut movie_geo_df = DataFrame::new(
            n_m,
            vec![
                Column::new("movie_id".into(), movie_ids),
                Column::new("movie_tier".into(), &m_tiers),
                Column::new("movie_uniformity_potential".into(), &movie_potentials),
                Column::new("movie_knn_hubness_k20".into(), &movie_k_occ),
                Column::new("movie_pos_alignment".into(), &col_movie_align),
            ],
        )?;
        write_parquet_file(
            &parquet_dir.join(format!("movie_embedding_hubness_{geo_tag}.parquet")),
            &mut movie_geo_df,
        )?;

        // Automated Conclusions (100% parity with reference/retrieval_post_training_analysis.py)
        let mut conclusions = Vec::new();
        if global_item_uni > -1.0 {
            conclusions.push(format!(
                "ITEM COLLAPSE WARNING [{geo_tag}]: Global Item Uniformity is high ({global_item_uni:.2}). Movie embeddings are densely clumped."
            ));
        } else if global_item_uni < -2.5 {
            conclusions.push(format!(
                "HEALTHY ITEM DISPERSION [{geo_tag}]: Global Item Uniformity is excellent ({global_item_uni:.2}). Movies spread cleanly across S^(d-1)."
            ));
        } else {
            conclusions.push(format!(
                "MODERATE ITEM UNIFORMITY [{geo_tag}]: Items are adequately distributed ({global_item_uni:.2})."
            ));
        }

        if item_hub_skew > 2.0 {
            conclusions.push(format!(
                "HIGH MOVIE HUBNESS WARNING [{geo_tag}]: Intrinsic k=20 hubness skewness is {item_hub_skew:.2} (Anti-hubs: {:.1}%, Max Hub: {item_max_hub}).",
                item_antihub_pct * 100.0
            ));
        } else {
            conclusions.push(format!(
                "LOW MOVIE HUBNESS [{geo_tag}]: Intrinsic k=20 hubness skewness is well-controlled ({item_hub_skew:.2}, Anti-hubs: {:.1}%).",
                item_antihub_pct * 100.0
            ));
        }

        if global_user_uni > -2.0 {
            conclusions.push(format!(
                "USER MANIFOLD COLLAPSE WARNING [{geo_tag}]: Global User Uniformity is high ({global_user_uni:.2})."
            ));
        } else if u_tier_unis[0] > u_tier_unis[2] + 0.35 {
            conclusions.push(format!(
                "POWER USER COLLAPSE [{geo_tag}]: Power users (Tier 0: {:.2}) are significantly more clumped than Light users (Tier 2: {:.2}).",
                u_tier_unis[0], u_tier_unis[2]
            ));
        } else {
            conclusions.push(format!(
                "USER GEOMETRY HEALTHY [{geo_tag}]: Global User Uniformity ({global_user_uni:.2}), Power ({:.2}), and Light ({:.2}) users spread cleanly.",
                u_tier_unis[0], u_tier_unis[2]
            ));
        }

        if all_align.is_empty() {
            conclusions.push(format!(
                "NO POSITIVE TEST PAIRS FOR ALIGNMENT [{geo_tag}]: Zero matching user-movie positive test pairs found in embedding space."
            ));
        } else if align_global > 1.65 {
            conclusions.push(format!(
                "WEAK ALIGNMENT WARNING [{geo_tag}]: Average positive pair squared distance is {align_global:.2} (> 1.65; orthogonal is 2.0)."
            ));
        } else if align_global < 0.70 {
            conclusions.push(format!(
                "OVERFIT / NARROW CONE WARNING [{geo_tag}]: Average positive pair squared distance is {align_global:.2} (< 0.70)."
            ));
        } else {
            conclusions.push(format!(
                "HEALTHY MULTI-INTEREST ALIGNMENT [{geo_tag}]: Average positive pair squared distance is {align_global:.2} (Tier 0: {:.2}, Tier 1: {:.2}, Tier 2: {:.2}).",
                u_tier_align_means[0], u_tier_align_means[1], u_tier_align_means[2]
            ));
        }

        Ok(json!({
            "metrics": JsonValue::Object(metrics),
            "automated_conclusions": conclusions,
        }))
    }

    fn median_f64(values: &[f64]) -> f64 {
        if values.is_empty() {
            return 0.0;
        }
        let mut v = values.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        let mid = v.len() / 2;
        if v.len() % 2 == 0 {
            0.5 * (v[mid - 1] + v[mid])
        } else {
            v[mid]
        }
    }

    fn percentile_f64(values: &[f64], q: f64) -> f64 {
        if values.is_empty() {
            return 0.0;
        }
        let mut v = values.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        let pos = (q.clamp(0.0, 1.0) * ((v.len() - 1) as f64)).round() as usize;
        v[pos.min(v.len() - 1)]
    }

    /// Suite 9b: Deduplicated Spherical Fidelity (Mean Resultant Length `R_bar`,
    /// Banerjee et al. (2005) vMF `kappa`, mean/P90/MAD geodesic angles) + returns
    /// deterministically ordered deduplicated `(entity_ids, unit_mean_embs)`.
    pub fn compute_spherical_fidelity(
        entity_ids: &[i32],
        raw_embs: &[f32],
        dim: usize,
        entity_label: &str,
    ) -> (JsonValue, Vec<i32>, Vec<f32>) {
        assert!(dim > 0, "DbC violation: spherical fidelity dim must be > 0");
        let n = entity_ids.len();
        assert_eq!(raw_embs.len(), n * dim);
        let unit = l2_normalize_rows(raw_embs, dim);

        let mut grouped: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (idx, &eid) in entity_ids.iter().enumerate() {
            grouped.entry(eid).or_default().push(idx);
        }

        let mut dedup_ids = Vec::with_capacity(grouped.len());
        let mut dedup_embs = Vec::with_capacity(grouped.len() * dim);

        let mut r_bars = Vec::new();
        let mut sph_vars = Vec::new();
        let mut kappas = Vec::new();
        let mut mean_angles = Vec::new();
        let mut p90_angles = Vec::new();
        let mut mad_angles = Vec::new();
        let mut high_fid_cnt = 0usize;
        let mut polysemous_cnt = 0usize;
        let mut multi_occ_cnt = 0usize;

        for (eid, indices) in grouped {
            let mut sum = vec![0.0_f64; dim];
            for &idx in &indices {
                let row = &unit[idx * dim..(idx + 1) * dim];
                for d_i in 0..dim {
                    sum[d_i] += row[d_i] as f64;
                }
            }
            let sum_norm = sum.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let c_f = indices.len() as f64;
            let r_bar = (sum_norm / c_f).clamp(0.0, 1.0);
            let mean_dir: Vec<f32> = if sum_norm > 1e-12 {
                sum.iter().map(|&v| (v / sum_norm) as f32).collect()
            } else {
                unit[indices[0] * dim..(indices[0] + 1) * dim].to_vec()
            };

            dedup_ids.push(eid);
            dedup_embs.extend_from_slice(&mean_dir);

            if indices.len() >= 2 {
                multi_occ_cnt += 1;
                let sph_var = (1.0 - r_bar).clamp(0.0, 1.0);
                let d_f = dim as f64;
                let kappa = (r_bar * (d_f - r_bar * r_bar)) / (1.0 - r_bar * r_bar).max(1e-6);

                let angles: Vec<f64> = indices
                    .iter()
                    .map(|&idx| {
                        let row = &unit[idx * dim..(idx + 1) * dim];
                        dot_f64(row, &mean_dir).clamp(-1.0, 1.0).acos().to_degrees()
                    })
                    .collect();
                let (m_ang, _) = mean_std_f64(&angles);
                let p90 = percentile_f64(&angles, 0.90);
                let med_ang = median_f64(&angles);
                let abs_devs: Vec<f64> = angles.iter().map(|&a| (a - med_ang).abs()).collect();
                let mad = 1.4826 * median_f64(&abs_devs);

                r_bars.push(r_bar);
                sph_vars.push(sph_var);
                kappas.push(kappa);
                mean_angles.push(m_ang);
                p90_angles.push(p90);
                mad_angles.push(mad);
                if r_bar >= 0.90 {
                    high_fid_cnt += 1;
                }
                if r_bar < 0.75 {
                    polysemous_cnt += 1;
                }
            }
        }

        let (r_bar_avg, sph_var_avg, kappa_med, m_ang_avg, p90_avg, mad_avg, pct_hf, pct_poly) =
            if dedup_ids.is_empty() {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            } else if multi_occ_cnt > 0 {
                (
                    mean_std_f64(&r_bars).0,
                    mean_std_f64(&sph_vars).0,
                    median_f64(&kappas),
                    mean_std_f64(&mean_angles).0,
                    mean_std_f64(&p90_angles).0,
                    mean_std_f64(&mad_angles).0,
                    (high_fid_cnt as f64) / (multi_occ_cnt as f64),
                    (polysemous_cnt as f64) / (multi_occ_cnt as f64),
                )
            } else {
                // Single-occurrence entities (e.g. unique users): exact directional fidelity
                (1.0, 0.0, (dim as f64) * 1e6, 0.0, 0.0, 0.0, 1.0, 0.0)
            };

        assert_in_range(r_bar_avg, 0.0, 1.0, "mean_resultant_length_avg");
        assert_in_range(sph_var_avg, 0.0, 1.0, "spherical_variance_avg");
        assert_in_range(pct_hf, 0.0, 1.0, "pct_high_fidelity");
        assert_in_range(pct_poly, 0.0, 1.0, "pct_context_polysemous");

        let conclusion = if dedup_ids.is_empty() {
            format!("NO ENTITIES FOR SPHERICAL FIDELITY ({entity_label}): Empty embedding input.")
        } else if r_bar_avg >= 0.90 {
            format!(
                "HIGH DIRECTIONAL STABILITY ({entity_label}): Mean Resultant Length R_bar={r_bar_avg:.3} (>= 0.90, mean angle={m_ang_avg:.1} deg, vMF kappa={kappa_med:.1})."
            )
        } else if r_bar_avg >= 0.75 {
            format!(
                "CONTEXTUAL ADAPTATION ({entity_label}): Mean Resultant Length R_bar={r_bar_avg:.3} (0.75-0.90, mean angle={m_ang_avg:.1} deg)."
            )
        } else {
            format!(
                "POLYSEMOUS / HIGH CONTEXTUAL DRIFT ({entity_label}): Mean Resultant Length R_bar={r_bar_avg:.3} (< 0.75, polysemous={:.1}%).",
                pct_poly * 100.0
            )
        };

        let block = json!({
            "metrics": {
                "n_unique_entities": dedup_ids.len() as f64,
                "n_multi_occurrence_entities": multi_occ_cnt as f64,
                "mean_resultant_length_avg": r_bar_avg,
                "spherical_variance_avg": sph_var_avg,
                "vmf_kappa_median": kappa_med,
                "mean_angle_deg_avg": m_ang_avg,
                "p90_angle_deg_avg": p90_avg,
                "robust_mad_angle_deg_avg": mad_avg,
                "pct_high_fidelity": pct_hf,
                "pct_context_polysemous": pct_poly,
            },
            "automated_conclusions": [conclusion],
        });
        (block, dedup_ids, dedup_embs)
    }

    /// Cross-modality geometry summary on `S^(d-1)` (Modality Centroid Gap + User->Top1/Top15 Cosine Sim).
    #[derive(Debug, Clone)]
    pub struct CrossModalityGeometry {
        pub modality_gap_l2: f64,
        pub user_top1_movie_sim: f64,
        pub user_top15_movie_sim: f64,
        pub n_users: usize,
        pub n_movies: usize,
    }

    impl CrossModalityGeometry {
        pub fn to_json(&self) -> JsonValue {
            json!({
                "modality_gap_l2": self.modality_gap_l2,
                "user_top1_movie_sim": self.user_top1_movie_sim,
                "user_top15_movie_sim": self.user_top15_movie_sim,
                "n_users": self.n_users as f64,
                "n_movies": self.n_movies as f64,
            })
        }
    }

    pub fn compute_cross_modality_geometry(
        unit_users: &[f32],
        unit_movies: &[f32],
        dim: usize,
    ) -> CrossModalityGeometry {
        assert!(dim > 0, "DbC violation: cross-modality geometry dim must be > 0");
        let n_u = unit_users.len() / dim;
        let n_m = unit_movies.len() / dim;
        if n_u == 0 || n_m == 0 {
            return CrossModalityGeometry {
                modality_gap_l2: 0.0,
                user_top1_movie_sim: 0.0,
                user_top15_movie_sim: 0.0,
                n_users: n_u,
                n_movies: n_m,
            };
        }

        // Mean vectors on the ball (unnormalized centroids, matching Liang et al. 2022 & Python ref)
        let u_cent = compute_centroid_f64(unit_users, dim, false);
        let m_cent = compute_centroid_f64(unit_movies, dim, false);
        let gap_sq: f64 = u_cent
            .iter()
            .zip(m_cent.iter())
            .map(|(&a, &b)| {
                let d = (a as f64) - (b as f64);
                d * d
            })
            .sum();
        let modality_gap_l2 = gap_sq.sqrt().clamp(0.0, 2.0);

        let top_k = 15usize.min(n_m);
        let per_user_sims: Vec<(f64, f64)> = (0..n_u)
            .into_par_iter()
            .map(|u| {
                let vu = &unit_users[u * dim..(u + 1) * dim];
                let mut sims: Vec<f64> = (0..n_m)
                    .map(|m| {
                        let vm = &unit_movies[m * dim..(m + 1) * dim];
                        dot_f64(vu, vm).clamp(-1.0, 1.0)
                    })
                    .collect();
                let top1 = sims.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if top_k < sims.len() {
                    sims.select_nth_unstable_by(top_k - 1, |a, b| b.total_cmp(a));
                }
                let top15 = sims.iter().take(top_k).sum::<f64>() / (top_k as f64);
                (top1, top15)
            })
            .collect();

        let user_top1 = per_user_sims.iter().map(|x| x.0).sum::<f64>() / (n_u as f64);
        let user_top15 = per_user_sims.iter().map(|x| x.1).sum::<f64>() / (n_u as f64);

        assert_in_range(modality_gap_l2, 0.0, 2.0, "modality_gap_l2");
        assert_in_range(user_top1, -1.0, 1.0, "user_top1_movie_sim");
        assert_in_range(user_top15, -1.0, 1.0, "user_top15_movie_sim");

        CrossModalityGeometry {
            modality_gap_l2,
            user_top1_movie_sim: user_top1,
            user_top15_movie_sim: user_top15,
            n_users: n_u,
            n_movies: n_m,
        }
    }

    // -------------------------------------------------------------------------
    // Pure-Rust 2D PCA Init, Edge-Weighted Cosine UMAP, Hoisted-Buffer Cosine t-SNE
    // & 8-PNG Diagnostic Embedding Suite
    // -------------------------------------------------------------------------

    /// Deterministic 2D PCA initialization via power iteration on the centered covariance.
    fn pca_init_2d(unit_embs: &[f32], dim: usize) -> Vec<[f64; 2]> {
        let n = unit_embs.len() / dim;
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![[0.0, 0.0]];
        }
        let mean = compute_centroid_f64(unit_embs, dim, false);
        let mut centered = vec![0.0_f64; n * dim];
        for i in 0..n {
            for d in 0..dim {
                centered[i * dim + d] = (unit_embs[i * dim + d] as f64) - (mean[d] as f64);
            }
        }

        let power_iter = |data: &[f64], ortho: Option<&[f64]>, seed: u64| -> Vec<f64> {
            let mut rng = SplitMix64::new(seed);
            let mut v: Vec<f64> = (0..dim).map(|_| rng.next_f64() - 0.5).collect();
            let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm;
            }
            let mut w = vec![0.0_f64; dim];
            for _ in 0..25 {
                w.fill(0.0);
                for i in 0..n {
                    let row = &data[i * dim..(i + 1) * dim];
                    let proj: f64 = row.iter().zip(v.iter()).map(|(&r, &vk)| r * vk).sum();
                    for d in 0..dim {
                        w[d] += proj * row[d];
                    }
                }
                if let Some(o) = ortho {
                    let dot_o: f64 = w.iter().zip(o.iter()).map(|(&a, &b)| a * b).sum();
                    for d in 0..dim {
                        w[d] -= dot_o * o[d];
                    }
                }
                let wn = w.iter().map(|&x| x * x).sum::<f64>().sqrt();
                if wn <= 1e-12 {
                    break;
                }
                for d in 0..dim {
                    v[d] = w[d] / wn;
                }
            }
            v
        };

        let pc1 = power_iter(&centered, None, 101);
        let pc2 = power_iter(&centered, Some(&pc1), 202);
        let mut coords = Vec::with_capacity(n);
        for i in 0..n {
            let row = &centered[i * dim..(i + 1) * dim];
            let x: f64 = row.iter().zip(pc1.iter()).map(|(&r, &p)| r * p).sum();
            let y: f64 = row.iter().zip(pc2.iter()).map(|(&r, &p)| r * p).sum();
            coords.push([x, y]);
        }
        // Standardize initial scale to ~1.0
        let std_x = mean_std_f64(&coords.iter().map(|c| c[0]).collect::<Vec<_>>()).1.max(1e-6);
        let std_y = mean_std_f64(&coords.iter().map(|c| c[1]).collect::<Vec<_>>()).1.max(1e-6);
        for c in &mut coords {
            c[0] /= std_x;
            c[1] /= std_y;
        }
        coords
    }

    /// Pure-Rust Cosine UMAP 2D projection.
    /// Per `rules/recsys-metrics-math.md`, negative-sampling repulsive updates are scaled
    /// proportionally to edge weight `w` so weak fuzzy edges do not over-disperse clusters.
    pub fn fit_cosine_umap_2d(
        unit_embs: &[f32],
        dim: usize,
        n_neighbors: usize,
        n_epochs: usize,
        seed: u64,
    ) -> Vec<[f64; 2]> {
        let n = unit_embs.len() / dim;
        if n == 0 {
            return Vec::new();
        }
        if n <= 2 {
            return (0..n).map(|i| [i as f64, 0.0]).collect();
        }
        let k = n_neighbors.min(n - 1).max(1);

        // 1. Exact cosine k-NN distances in parallel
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
                    let cos_dist = (1.0 - dot_f64(vi, vj).clamp(-1.0, 1.0)).max(0.0);
                    dists.push((cos_dist, j));
                }
                if k < dists.len() {
                    dists.select_nth_unstable_by(k - 1, |a, b| {
                        a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                    });
                    dists.truncate(k);
                }
                dists.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                dists.into_iter().map(|(d, j)| (j, d)).collect()
            })
            .collect();

        // 2. Smooth k-NN distances (rho_i, sigma_i) -> fuzzy simplicial set
        let target_log2 = ((k as f64).log2()).max(1e-6);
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
                    .map(|&(_, d)| (-((d - rho).max(0.0)) / sigma).exp())
                    .sum();
                if s > target_log2 {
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

        // Symmetrize fuzzy union: w_sym = w_ij + w_ji - w_ij * w_ji
        let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(directed.len());
        let mut seen_pair: FxHashSet<(usize, usize)> = FxHashSet::default();
        let mut keys: Vec<(usize, usize)> = directed.keys().copied().collect();
        keys.sort_unstable();
        for (i, j) in keys {
            let pair = if i < j { (i, j) } else { (j, i) };
            if !seen_pair.insert(pair) {
                continue;
            }
            let wij = directed.get(&(pair.0, pair.1)).copied().unwrap_or(0.0);
            let wji = directed.get(&(pair.1, pair.0)).copied().unwrap_or(0.0);
            let w = (wij + wji - wij * wji).clamp(0.0, 1.0);
            if w > 1e-5 {
                edges.push((pair.0, pair.1, w));
            }
        }

        // 3. PCA initialization + edge-weighted SGD layout optimization
        let mut coords = pca_init_2d(unit_embs, dim);
        let a = 1.5769_f64;
        let b = 0.8951_f64;
        let neg_samples = 5usize;
        let mut rng = SplitMix64::new(seed);

        for epoch in 0..n_epochs {
            let lr = 1.0 - (epoch as f64) / (n_epochs.max(1) as f64);
            for &(i, j, w) in &edges {
                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dist_sq = (dx * dx + dy * dy).max(1e-6);
                let grad_coeff = (-2.0 * a * b * dist_sq.powf(b - 1.0))
                    / (1.0 + a * dist_sq.powf(b));
                let step_x = (grad_coeff * dx * w * lr).clamp(-4.0, 4.0);
                let step_y = (grad_coeff * dy * w * lr).clamp(-4.0, 4.0);
                coords[i][0] += step_x;
                coords[i][1] += step_y;
                coords[j][0] -= step_x;
                coords[j][1] -= step_y;

                // Symmetric repulsive negative samples for BOTH endpoints `i` and `j`,
                // scaled proportionally to edge weight `w` so weak edges do not over-disperse
                // clusters and high-index nodes (e.g., movies in joint plots) are never starved.
                for anchor in [i, j] {
                    for _ in 0..neg_samples {
                        let neg = rng.next_usize(n);
                        if neg == anchor {
                            continue;
                        }
                        let rx = coords[anchor][0] - coords[neg][0];
                        let ry = coords[anchor][1] - coords[neg][1];
                        let r_sq = (rx * rx + ry * ry).max(1e-4);
                        let rep_coeff = (2.0 * b) / ((0.001 + r_sq) * (1.0 + a * r_sq.powf(b)));
                        let r_step_x = (rep_coeff * rx * w * lr).clamp(-4.0, 4.0);
                        let r_step_y = (rep_coeff * ry * w * lr).clamp(-4.0, 4.0);
                        coords[anchor][0] += r_step_x;
                        coords[anchor][1] += r_step_y;
                    }
                }
            }
        }
        coords
    }

    /// Bipartite catalog-anchored projection: maps users onto the fitted 2D movie manifold
    /// strictly via top-`k` User->Movie cosine cross-edges (eliminates intra-modality ring artifacts).
    pub fn transform_bipartite_umap_2d(
        unit_users: &[f32],
        unit_movies: &[f32],
        movie_coords_2d: &[[f64; 2]],
        dim: usize,
        top_k: usize,
    ) -> Vec<[f64; 2]> {
        let n_u = unit_users.len() / dim;
        let n_m = unit_movies.len() / dim;
        if n_u == 0 || n_m == 0 {
            return vec![[0.0, 0.0]; n_u];
        }
        let k = top_k.min(n_m).max(1);

        (0..n_u)
            .into_par_iter()
            .map(|u| {
                let vu = &unit_users[u * dim..(u + 1) * dim];
                let mut sims: Vec<(f64, usize)> = (0..n_m)
                    .map(|m| {
                        let vm = &unit_movies[m * dim..(m + 1) * dim];
                        (dot_f64(vu, vm).clamp(-1.0, 1.0), m)
                    })
                    .collect();
                if k < sims.len() {
                    sims.select_nth_unstable_by(k - 1, |a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                    sims.truncate(k);
                }
                let max_s = sims.iter().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max);
                let mut w_sum = 0.0_f64;
                let mut x_acc = 0.0_f64;
                let mut y_acc = 0.0_f64;
                for &(s, m_idx) in &sims {
                    let w = ((s - max_s) * 5.0).exp();
                    w_sum += w;
                    x_acc += w * movie_coords_2d[m_idx][0];
                    y_acc += w * movie_coords_2d[m_idx][1];
                }
                if w_sum > 1e-12 {
                    [x_acc / w_sum, y_acc / w_sum]
                } else {
                    [0.0, 0.0]
                }
            })
            .collect()
    }

    /// Pure-Rust Cosine t-SNE 2D projection with hoisted O(N^2) Student-t affinity scratch
    /// buffers outside the optimization loop (zero per-iteration heap allocations).
    pub fn fit_cosine_tsne_2d(
        unit_embs: &[f32],
        dim: usize,
        perplexity: f64,
        n_iters: usize,
    ) -> Vec<[f64; 2]> {
        let n = unit_embs.len() / dim;
        if n == 0 {
            return Vec::new();
        }
        if n <= 2 {
            return (0..n).map(|i| [i as f64, 0.0]).collect();
        }

        let target_perp = perplexity.min(((n - 1) as f64).max(2.0)).max(2.0);
        let log_perp = target_perp.ln();

        // 1. Compute conditional probabilities P_{j|i} in parallel via binary search on beta_i
        let p_cond_rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let vi = &unit_embs[i * dim..(i + 1) * dim];
                let mut dists = vec![0.0_f64; n];
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let vj = &unit_embs[j * dim..(j + 1) * dim];
                    dists[j] = (1.0 - dot_f64(vi, vj).clamp(-1.0, 1.0)).max(0.0);
                }

                let mut lo = 1e-6_f64;
                let mut hi = 1e4_f64;
                let mut row = vec![0.0_f64; n];
                for _ in 0..35 {
                    let beta = 0.5 * (lo + hi);
                    let mut sum = 0.0_f64;
                    for j in 0..n {
                        if i == j {
                            row[j] = 0.0;
                        } else {
                            let v = (-beta * dists[j]).exp();
                            row[j] = v;
                            sum += v;
                        }
                    }
                    let sum_safe = sum.max(1e-12);
                    let mut h = 0.0_f64;
                    for j in 0..n {
                        if i != j {
                            let pj = row[j] / sum_safe;
                            row[j] = pj;
                            if pj > 1e-12 {
                                h -= pj * pj.ln();
                            }
                        }
                    }
                    if h > log_perp {
                        lo = beta;
                    } else {
                        hi = beta;
                    }
                }
                row
            })
            .collect();

        // Symmetrize joint probability matrix P_ij = (P_{j|i} + P_{i|j}) / (2N)
        let mut p_sym = vec![0.0_f64; n * n];
        let inv_2n = 1.0 / (2.0 * (n as f64));
        for i in 0..n {
            for j in (i + 1)..n {
                let val = ((p_cond_rows[i][j] + p_cond_rows[j][i]) * inv_2n).max(1e-12);
                p_sym[i * n + j] = val;
                p_sym[j * n + i] = val;
            }
        }

        // 2. PCA initialization + hoisted reusable scratch buffers (zero inner-loop allocations)
        let mut y = pca_init_2d(unit_embs, dim);
        for pt in &mut y {
            pt[0] *= 1e-2;
            pt[1] *= 1e-2;
        }
        let mut q_num = vec![0.0_f64; n * n];
        let mut grad = vec![[0.0_f64; 2]; n];
        let mut vel = vec![[0.0_f64; 2]; n];
        let mut gains = vec![[1.0_f64; 2]; n];
        let lr = 50.0_f64;

        for iter in 0..n_iters {
            let exag = if iter < 40 { 4.0 } else { 1.0 };
            let momentum = if iter < 40 { 0.5 } else { 0.8 };

            // Populate hoisted Student-t numerator matrix Q_num
            let mut sum_q = 0.0_f64;
            for i in 0..n {
                q_num[i * n + i] = 0.0;
                let yi0 = y[i][0];
                let yi1 = y[i][1];
                for j in (i + 1)..n {
                    let dx = yi0 - y[j][0];
                    let dy = yi1 - y[j][1];
                    let inv = 1.0 / (1.0 + dx * dx + dy * dy);
                    q_num[i * n + j] = inv;
                    q_num[j * n + i] = inv;
                    sum_q += 2.0 * inv;
                }
            }
            let inv_sum_q = 1.0 / sum_q.max(1e-12);

            // Compute gradients in parallel over rows into hoisted `grad` buffer
            grad.par_iter_mut().enumerate().for_each(|(i, g_i)| {
                let mut gx = 0.0_f64;
                let mut gy = 0.0_f64;
                let yi0 = y[i][0];
                let yi1 = y[i][1];
                let row_off = i * n;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let q_ij = (q_num[row_off + j] * inv_sum_q).max(1e-12);
                    let mult = 4.0 * (exag * p_sym[row_off + j] - q_ij) * q_num[row_off + j];
                    gx += mult * (yi0 - y[j][0]);
                    gy += mult * (yi1 - y[j][1]);
                }
                g_i[0] = gx;
                g_i[1] = gy;
            });

            // Adaptive gain + momentum update + re-centering
            let mut mean_x = 0.0_f64;
            let mut mean_y = 0.0_f64;
            for i in 0..n {
                for axis in 0..2 {
                    let same_sign = (grad[i][axis] > 0.0) == (vel[i][axis] > 0.0);
                    gains[i][axis] = if same_sign {
                        (gains[i][axis] * 0.8).max(0.01)
                    } else {
                        gains[i][axis] + 0.2
                    };
                    vel[i][axis] =
                        momentum * vel[i][axis] - lr * gains[i][axis] * grad[i][axis];
                    y[i][axis] += vel[i][axis];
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

    fn compute_plot_bounds(coords: &[[f64; 2]]) -> (f64, f64, f64, f64) {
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
            return (-1.0, 1.0, -1.0, 1.0);
        }
        let pad_x = ((max_x - min_x) * 0.08).max(0.25);
        let pad_y = ((max_y - min_y) * 0.08).max(0.25);
        (min_x - pad_x, max_x + pad_x, min_y - pad_y, max_y + pad_y)
    }

    fn render_single_modality_scatter_png(
        coords: &[[f64; 2]],
        tiers: &[i32],
        title: &str,
        x_label: &str,
        y_label: &str,
        tier_labels: [&str; 3],
        out_path: &Path,
    ) -> AnyResult<()> {
        ensure_plotters_font_registered();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let (x0, x1, y0, y1) = compute_plot_bounds(coords);
        let root = BitMapBackend::new(out_path, (960, 720)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 20).into_font())
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(50)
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
                .map(|(&c, _)| (c[0], c[1]))
                .collect();
            if !pts.is_empty() {
                chart
                    .draw_series(pts.into_iter().map(|pt| Circle::new(pt, 3, color.mix(0.75).filled())))?
                    .legend(move |(x, y)| Circle::new((x + 10, y), 4, color.filled()))
                    .label(tier_labels[t]);
            }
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
        coords: &[[f64; 2]],
        n_users: usize,
        user_tiers: &[i32],
        movie_tiers: &[i32],
        title: &str,
        x_label: &str,
        y_label: &str,
        out_path: &Path,
    ) -> AnyResult<()> {
        ensure_plotters_font_registered();
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let (x0, x1, y0, y1) = compute_plot_bounds(coords);
        let root = BitMapBackend::new(out_path, (1080, 760)).into_drawing_area();
        root.fill(&WHITE)?;

        // Font size 19 prevents clipping of long joint titles containing Top1 Sim & Gap
        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 19).into_font())
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(50)
            .build_cartesian_2d(x0..x1, y0..y1)?;
        chart
            .configure_mesh()
            .x_desc(x_label)
            .y_desc(y_label)
            .draw()?;

        let user_specs = [
            (0, "User Tier 0 (Power)", RGBColor(31, 119, 180)),
            (1, "User Tier 1 (Mid)", RGBColor(107, 174, 214)),
            (2, "User Tier 2 (Light)", RGBColor(158, 202, 225)),
        ];
        for (tier, lbl, color) in user_specs {
            let pts: Vec<(f64, f64)> = coords[..n_users]
                .iter()
                .zip(user_tiers.iter())
                .filter(|&(_, &t)| t == tier)
                .map(|(&c, _)| (c[0], c[1]))
                .collect();
            if !pts.is_empty() {
                chart
                    .draw_series(pts.into_iter().map(|pt| Circle::new(pt, 3, color.mix(0.45).filled())))?
                    .legend(move |(x, y)| Circle::new((x + 10, y), 4, color.filled()))
                    .label(lbl);
            }
        }

        let movie_specs = [
            (1, "Movie Tier 1 (Torso)", RGBColor(255, 127, 14)),
            (2, "Movie Tier 2 (Tail)", RGBColor(44, 160, 44)),
            (0, "Movie Tier 0 (Head)", RGBColor(214, 39, 40)),
        ];
        for (tier, lbl, color) in movie_specs {
            let pts: Vec<(f64, f64)> = coords[n_users..]
                .iter()
                .zip(movie_tiers.iter())
                .filter(|&(_, &t)| t == tier)
                .map(|(&c, _)| (c[0], c[1]))
                .collect();
            if !pts.is_empty() {
                chart
                    .draw_series(
                        pts.into_iter()
                            .map(|pt| TriangleMarker::new(pt, 4, color.mix(0.80).filled())),
                    )?
                    .legend(move |(x, y)| TriangleMarker::new((x + 10, y), 5, color.filled()))
                    .label(lbl);
            }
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

    fn subsample_embeddings_for_plot(
        ids: &[i32],
        unit_embs: &[f32],
        dim: usize,
        tier_map: &FxHashMap<i32, i32>,
        max_points: usize,
    ) -> (Vec<i32>, Vec<f32>, Vec<i32>) {
        let indices = select_stratified_prefix_indices(ids, tier_map, Some(max_points));
        let mut out_ids = Vec::with_capacity(indices.len());
        let mut out_embs = Vec::with_capacity(indices.len() * dim);
        let mut out_tiers = Vec::with_capacity(indices.len());
        for idx in indices {
            let id = ids[idx];
            out_ids.push(id);
            out_embs.extend_from_slice(&unit_embs[idx * dim..(idx + 1) * dim]);
            out_tiers.push(tier_map.get(&id).copied().unwrap_or(2));
        }
        (out_ids, out_embs, out_tiers)
    }

    /// Renders the full 8-PNG embedding diagnostic suite for an active representation space
    /// (`tower_embed` always, plus `gatv2_embed` when Stage 2 is active).
    /// Returns the list of 8 generated PNG paths.
    #[allow(clippy::too_many_arguments)]
    pub fn render_embedding_diagnostic_suite(
        user_ids: &[i32],
        unit_users: &[f32],
        movie_ids: &[i32],
        unit_movies: &[f32],
        dim: usize,
        user_tier_map: &FxHashMap<i32, i32>,
        movie_tier_map: &FxHashMap<i32, i32>,
        cross_geo: &CrossModalityGeometry,
        output_dir: &Path,
        root_name: &str,
        max_points_per_modality: usize,
    ) -> AnyResult<Vec<PathBuf>> {
        fs::create_dir_all(output_dir)?;

        let (_, sub_u_embs, sub_u_tiers) = subsample_embeddings_for_plot(
            user_ids,
            unit_users,
            dim,
            user_tier_map,
            max_points_per_modality,
        );
        let (_, sub_m_embs, sub_m_tiers) = subsample_embeddings_for_plot(
            movie_ids,
            unit_movies,
            dim,
            movie_tier_map,
            max_points_per_modality,
        );
        let n_u = sub_u_tiers.len();
        let n_m = sub_m_tiers.len();
        if n_u == 0 || n_m == 0 {
            return Ok(Vec::new());
        }

        let umap_epochs = if n_u.max(n_m) > 300 { 60 } else { 100 };
        let tsne_iters = if n_u.max(n_m) > 300 { 120 } else { 160 };

        let mut paths = Vec::with_capacity(8);

        // 1 & 2: User UMAP & t-SNE by user_tier
        let u_umap = fit_cosine_umap_2d(&sub_u_embs, dim, 15, umap_epochs, 42);
        let p1 = output_dir.join(format!("{root_name}_umap_users_user_tier.png"));
        render_single_modality_scatter_png(
            &u_umap,
            &sub_u_tiers,
            &format!("{root_name}: User Embedding UMAP by user_tier (N={n_u})"),
            "UMAP 1",
            "UMAP 2",
            ["Tier 0 (Power)", "Tier 1 (Mid)", "Tier 2 (Light)"],
            &p1,
        )?;
        paths.push(p1);

        let u_tsne = fit_cosine_tsne_2d(&sub_u_embs, dim, 30.0, tsne_iters);
        let p2 = output_dir.join(format!("{root_name}_tsne_users_user_tier.png"));
        render_single_modality_scatter_png(
            &u_tsne,
            &sub_u_tiers,
            &format!("{root_name}: User Embedding t-SNE by user_tier (N={n_u})"),
            "t-SNE 1",
            "t-SNE 2",
            ["Tier 0 (Power)", "Tier 1 (Mid)", "Tier 2 (Light)"],
            &p2,
        )?;
        paths.push(p2);

        // 3 & 4: Movie UMAP & t-SNE by movie_tier
        let m_umap = fit_cosine_umap_2d(&sub_m_embs, dim, 15, umap_epochs, 42);
        let p3 = output_dir.join(format!("{root_name}_umap_movies_movie_tier.png"));
        render_single_modality_scatter_png(
            &m_umap,
            &sub_m_tiers,
            &format!("{root_name}: Movie Embedding UMAP by movie_tier (N={n_m})"),
            "UMAP 1",
            "UMAP 2",
            ["Tier 0 (Head)", "Tier 1 (Torso)", "Tier 2 (Tail)"],
            &p3,
        )?;
        paths.push(p3);

        let m_tsne = fit_cosine_tsne_2d(&sub_m_embs, dim, 30.0, tsne_iters);
        let p4 = output_dir.join(format!("{root_name}_tsne_movies_movie_tier.png"));
        render_single_modality_scatter_png(
            &m_tsne,
            &sub_m_tiers,
            &format!("{root_name}: Movie Embedding t-SNE by movie_tier (N={n_m})"),
            "t-SNE 1",
            "t-SNE 2",
            ["Tier 0 (Head)", "Tier 1 (Torso)", "Tier 2 (Tail)"],
            &p4,
        )?;
        paths.push(p4);

        let geo_suffix = format!(
            "(U={n_u}, M={n_m}, Top1 Sim={:.2}, Gap={:.2})",
            cross_geo.user_top1_movie_sim, cross_geo.modality_gap_l2
        );

        // 5: Bipartite Catalog-Anchored Joint UMAP
        let u_on_m = transform_bipartite_umap_2d(&sub_u_embs, &sub_m_embs, &m_umap, dim, 15);
        let mut bipartite_coords = Vec::with_capacity(n_u + n_m);
        bipartite_coords.extend_from_slice(&u_on_m);
        bipartite_coords.extend_from_slice(&m_umap);
        let p5 =
            output_dir.join(format!("{root_name}_umap_catalog_anchored_joint_users_movies.png"));
        render_joint_scatter_png(
            &bipartite_coords,
            n_u,
            &sub_u_tiers,
            &sub_m_tiers,
            &format!("{root_name}: Joint UMAP [Catalog-Anchored Cross-Edges] {geo_suffix}"),
            "UMAP 1",
            "UMAP 2",
            &p5,
        )?;
        paths.push(p5);

        // 6: Raw Stacked Joint UMAP (native uncentered modality cones)
        let mut joint_raw = Vec::with_capacity((n_u + n_m) * dim);
        joint_raw.extend_from_slice(&sub_u_embs);
        joint_raw.extend_from_slice(&sub_m_embs);
        let raw_joint_umap = fit_cosine_umap_2d(&joint_raw, dim, 15, umap_epochs, 42);
        let p6 = output_dir.join(format!("{root_name}_umap_raw_stacked_joint_users_movies.png"));
        render_joint_scatter_png(
            &raw_joint_umap,
            n_u,
            &sub_u_tiers,
            &sub_m_tiers,
            &format!("{root_name}: Joint UMAP [Raw Stacked] {geo_suffix}"),
            "UMAP 1",
            "UMAP 2",
            &p6,
        )?;
        paths.push(p6);

        // 7 & 8: Liang et al. (2022) Modality-Centered Joint UMAP & t-SNE
        let u_cent = compute_centroid_f64(&sub_u_embs, dim, false);
        let m_cent = compute_centroid_f64(&sub_m_embs, dim, false);
        let mut centered_u_raw = Vec::with_capacity(n_u * dim);
        for row in sub_u_embs.chunks_exact(dim) {
            for d_i in 0..dim {
                centered_u_raw.push(row[d_i] - u_cent[d_i]);
            }
        }
        let mut centered_m_raw = Vec::with_capacity(n_m * dim);
        for row in sub_m_embs.chunks_exact(dim) {
            for d_i in 0..dim {
                centered_m_raw.push(row[d_i] - m_cent[d_i]);
            }
        }
        let mut joint_centered = Vec::with_capacity((n_u + n_m) * dim);
        joint_centered.extend_from_slice(&l2_normalize_rows(&centered_u_raw, dim));
        joint_centered.extend_from_slice(&l2_normalize_rows(&centered_m_raw, dim));

        let centered_joint_umap = fit_cosine_umap_2d(&joint_centered, dim, 15, umap_epochs, 42);
        let p7 = output_dir.join(format!("{root_name}_umap_joint_users_movies.png"));
        render_joint_scatter_png(
            &centered_joint_umap,
            n_u,
            &sub_u_tiers,
            &sub_m_tiers,
            &format!("{root_name}: Joint UMAP [Modality-Centered] {geo_suffix}"),
            "UMAP 1",
            "UMAP 2",
            &p7,
        )?;
        paths.push(p7);

        let centered_joint_tsne = fit_cosine_tsne_2d(&joint_centered, dim, 30.0, tsne_iters);
        let p8 = output_dir.join(format!("{root_name}_tsne_joint_users_movies.png"));
        render_joint_scatter_png(
            &centered_joint_tsne,
            n_u,
            &sub_u_tiers,
            &sub_m_tiers,
            &format!("{root_name}: Joint t-SNE [Modality-Centered] {geo_suffix}"),
            "t-SNE 1",
            "t-SNE 2",
            &p8,
        )?;
        paths.push(p8);

        Ok(paths)
    }

    // -------------------------------------------------------------------------
    // Suite 10: Cross-Metric Analysis & Master Summary Rollups
    // -------------------------------------------------------------------------

    fn get_nested_f64(root: &JsonValue, path: &[&str]) -> Option<f64> {
        let mut cur = root;
        for &seg in path {
            cur = cur.get(seg)?;
        }
        cur.as_f64()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_cross_metric_analysis(
        analysis_type: AnalysisType,
        num_candidates: usize,
        ranker_top_k: usize,
        reranker_top_k: Option<usize>,
        stratified_json: &JsonValue,
        coverage_json: &JsonValue,
        emb_hubness_json: &JsonValue,
        contextual_hubness_json: Option<&JsonValue>,
        rank_agreement_s1_s2_json: Option<&JsonValue>,
        rank_agreement_s2_s3_json: Option<&JsonValue>,
        reranker_diag_json: Option<&JsonValue>,
        cs_movies_json: &JsonValue,
        cs_users_json: &JsonValue,
        hypersphere_json: &JsonValue,
        summary_dir: &Path,
    ) -> AnyResult<JsonValue> {
        let mut conclusions = Vec::new();
        let ret_full_tag = format!("retrieval_ann_{num_candidates}");
        let ret_cut_tag = format!("retrieval_ann_{ranker_top_k}");
        let rnk_tag = format!("ranker_{ranker_top_k}");

        // 1. Stage-1 -> Stage-2 Lift & Churn Diagnosis
        if let (Some(r100), Some(r20_s1)) = (
            get_nested_f64(
                stratified_json,
                &[&ret_full_tag, "metrics", &format!("recall_at_{num_candidates}_mean")],
            ),
            get_nested_f64(
                stratified_json,
                &[&ret_cut_tag, "metrics", &format!("recall_at_{ranker_top_k}_mean")],
            ),
        ) {
            let ret_ratio = if r100 > 1e-9 { r20_s1 / r100 } else { 0.0 };
            conclusions.push(format!(
                "STAGE-1 FUNNEL RETENTION: Recall@{ranker_top_k} ({:.2}%) retains {:.1}% of Recall@{num_candidates} ceiling ({:.2}%).",
                r20_s1 * 100.0, ret_ratio * 100.0, r100 * 100.0
            ));
        }

        if analysis_type.includes_stage2() {
            if let (Some(s1_ndcg), Some(s2_ndcg)) = (
                get_nested_f64(
                    stratified_json,
                    &[&ret_cut_tag, "metrics", &format!("ndcg_at_{ranker_top_k}_mean")],
                ),
                get_nested_f64(
                    stratified_json,
                    &[&rnk_tag, "metrics", &format!("ndcg_at_{ranker_top_k}_mean")],
                ),
            ) {
                let lift_pct = if s1_ndcg > 1e-9 {
                    ((s2_ndcg - s1_ndcg) / s1_ndcg) * 100.0
                } else {
                    0.0
                };
                let ov = rank_agreement_s1_s2_json
                    .and_then(|v| {
                        get_nested_f64(v, &["metrics", &format!("mean_overlap_at_{ranker_top_k}")])
                    })
                    .unwrap_or(0.0);
                conclusions.push(format!(
                    "STAGE-2 RANKER LIFT VS STAGE-1 (@{ranker_top_k}): NDCG {s1_ndcg:.4} -> {s2_ndcg:.4} ({lift_pct:+.2}%) with Overlap@{ranker_top_k}={:.1}%.",
                    ov * 100.0
                ));
            }
        }

        // 2. Stage-3 Reranker Lift & Churn Diagnosis
        if analysis_type.includes_stage3() {
            if let (Some(k3), Some(rr_diag)) = (reranker_top_k, reranker_diag_json) {
                let dn = get_nested_f64(rr_diag, &["metrics", "reranked_only_ndcg_delta_mean"])
                    .unwrap_or(0.0);
                let net_win =
                    get_nested_f64(rr_diag, &["metrics", "reranked_only_net_win_rate_vs_s2"])
                        .unwrap_or(0.0);
                let ov = rank_agreement_s2_s3_json
                    .and_then(|v| get_nested_f64(v, &["metrics", &format!("mean_overlap_at_{k3}")]))
                    .unwrap_or(0.0);
                conclusions.push(format!(
                    "STAGE-3 RERANKER LIFT VS STAGE-2 (@{k3}): Reranked-only ΔNDCG={dn:+.4}, Net Win Rate={:+.1}%, S2->S3 Overlap@{k3}={:.1}%.",
                    net_win * 100.0, ov * 100.0
                ));
            }
        }

        // 3. Cold-Start Resilience Retention
        if let (Some(warm_r), Some(csm_r)) = (
            get_nested_f64(
                stratified_json,
                &[&ret_full_tag, "metrics", &format!("recall_at_{num_candidates}_mean")],
            ),
            get_nested_f64(
                cs_movies_json,
                &[&ret_full_tag, "metrics", &format!("recall_at_{num_candidates}_mean")],
            ),
        ) {
            let retention = if warm_r > 1e-9 { csm_r / warm_r } else { 0.0 };
            let status = if retention >= 0.85 {
                "RESILIENT"
            } else {
                "DEGRADED"
            };
            conclusions.push(format!(
                "COLD-START MOVIES RETENTION ({status}): Recall@{num_candidates} retention is {:.1}% (Warm {:.2}% -> Cold-Start {:.2}%).",
                retention * 100.0, warm_r * 100.0, csm_r * 100.0
            ));
        }

        if let (Some(warm_r), Some(csu_r)) = (
            get_nested_f64(
                stratified_json,
                &[&ret_full_tag, "metrics", &format!("recall_at_{num_candidates}_mean")],
            ),
            get_nested_f64(
                cs_users_json,
                &[&ret_full_tag, "metrics", &format!("recall_at_{num_candidates}_mean")],
            ),
        ) {
            let retention = if warm_r > 1e-9 { csu_r / warm_r } else { 0.0 };
            let status = if retention >= 0.65 {
                "STRONG DEMOGRAPHIC GENERALIZATION"
            } else {
                "WEAK ZERO-HISTORY GENERALIZATION"
            };
            conclusions.push(format!(
                "COLD-START USERS RETENTION ({status}): Recall@{num_candidates} retention is {:.1}% (Warm {:.2}% -> Cold-Start {:.2}%).",
                retention * 100.0, warm_r * 100.0, csu_r * 100.0
            ));
        }

        // 4. Geometry vs Exposure Root-Cause Synthesis
        let primary_tag = match analysis_type {
            AnalysisType::Stage1 => ret_cut_tag.clone(),
            AnalysisType::Stage1Stage2 => rnk_tag.clone(),
            AnalysisType::Stage1Stage2Stage3 => {
                format!("reranker_{}", reranker_top_k.unwrap_or(5))
            }
        };
        let primary_k = match analysis_type {
            AnalysisType::Stage1 | AnalysisType::Stage1Stage2 => ranker_top_k,
            AnalysisType::Stage1Stage2Stage3 => reranker_top_k.unwrap_or(5),
        };
        let gini = get_nested_f64(
            coverage_json,
            &[
                &primary_tag,
                "metrics",
                &format!("gini_at_{primary_k}_full_{primary_tag}"),
            ],
        )
        .unwrap_or(0.0);
        let hub_skew = get_nested_f64(
            emb_hubness_json,
            &[
                &primary_tag,
                "metrics",
                &format!("hubness_skewness_k_{primary_k}_{primary_tag}"),
            ],
        )
        .unwrap_or(0.0);
        let item_uni = get_nested_f64(
            hypersphere_json,
            &["twotower", "metrics", "uniformity_global_item"],
        )
        .unwrap_or(0.0);
        if let Some(ctx_hub) = contextual_hubness_json {
            let aniso = get_nested_f64(
                ctx_hub,
                &[
                    "metrics",
                    &format!("ctx_exposure_mean_anisotropy_ranker_contextual_k_{ranker_top_k}"),
                ],
            )
            .unwrap_or(0.0);
            conclusions.push(format!(
                "GEOMETRY-EXPOSURE SYNTHESIS [{primary_tag}]: Gini={gini:.3}, Hubness Skew={hub_skew:.2}, TwoTower Item Uniformity={item_uni:.2}, GATv2 Anisotropy={aniso:.3}."
            ));
        } else {
            conclusions.push(format!(
                "GEOMETRY-EXPOSURE SYNTHESIS [{primary_tag}]: Gini={gini:.3}, Hubness Skew={hub_skew:.2}, TwoTower Item Uniformity={item_uni:.2}."
            ));
        }

        let payload = json!({
            "cross_metric_conclusions": conclusions,
        });
        write_json_pretty(&summary_dir.join("cross_metric_analysis.json"), &payload)?;
        Ok(payload)
    }

    fn collect_conclusions_from_json(val: &JsonValue, out: &mut Vec<String>) {
        if let Some(obj) = val.as_object() {
            if let Some(arr) = obj.get("automated_conclusions").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        out.push(s.to_string());
                    }
                }
            }
            if let Some(arr) = obj.get("cross_metric_conclusions").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        out.push(s.to_string());
                    }
                }
            }
            for (k, v) in obj {
                if k != "automated_conclusions" && k != "cross_metric_conclusions" {
                    collect_conclusions_from_json(v, out);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_master_summary_rollups(
        summary_dir: &Path,
        metadata: &AnalysisMetadata,
        data_shifts_json: &JsonValue,
        stratified_json: &JsonValue,
        coverage_json: &JsonValue,
        pop_bias_json: &JsonValue,
        diversity_json: &JsonValue,
        emb_hubness_json: &JsonValue,
        contextual_hubness_json: Option<&JsonValue>,
        rank_agreement_s1_s2_json: Option<&JsonValue>,
        rank_agreement_s2_s3_json: Option<&JsonValue>,
        reranker_diag_json: Option<&JsonValue>,
        cs_movies_json: &JsonValue,
        cs_users_json: &JsonValue,
        twotower_diag_json: &JsonValue,
        gatv2_fidelity_json: Option<&JsonValue>,
        hypersphere_json: &JsonValue,
        cross_metric_json: &JsonValue,
    ) -> AnyResult<()> {
        let mut master_metrics = JsonMap::new();
        master_metrics.insert("analysis_metadata".to_string(), serde_json::to_value(metadata)?);
        master_metrics.insert("data_shifts".to_string(), data_shifts_json.clone());
        master_metrics.insert("stratified_metrics".to_string(), stratified_json.clone());
        master_metrics.insert("coverage".to_string(), coverage_json.clone());
        master_metrics.insert("popularity_bias".to_string(), pop_bias_json.clone());
        master_metrics.insert("diversity_metrics".to_string(), diversity_json.clone());
        master_metrics.insert("embedding_hubness".to_string(), emb_hubness_json.clone());
        if let Some(v) = contextual_hubness_json {
            master_metrics.insert("contextual_hubness".to_string(), v.clone());
        }
        if let Some(v) = rank_agreement_s1_s2_json {
            master_metrics.insert("rank_agreement_s1_to_s2".to_string(), v.clone());
        }
        if let Some(v) = rank_agreement_s2_s3_json {
            master_metrics.insert("rank_agreement_s2_to_s3".to_string(), v.clone());
        }
        if let Some(v) = reranker_diag_json {
            master_metrics.insert("reranker_diagnostics".to_string(), v.clone());
        }
        master_metrics.insert(
            "stratified_metrics_cold_start_movies".to_string(),
            cs_movies_json.clone(),
        );
        master_metrics.insert(
            "stratified_metrics_cold_start_users".to_string(),
            cs_users_json.clone(),
        );
        master_metrics.insert(
            "twotower_embedding_diagnostics".to_string(),
            twotower_diag_json.clone(),
        );
        if let Some(v) = gatv2_fidelity_json {
            master_metrics.insert("gatv2_spherical_fidelity".to_string(), v.clone());
        }
        master_metrics.insert("hypersphere_geometry".to_string(), hypersphere_json.clone());
        master_metrics.insert("cross_metric_analysis".to_string(), cross_metric_json.clone());

        write_json_pretty(
            &summary_dir.join("summary_metrics.json"),
            &JsonValue::Object(master_metrics),
        )?;

        let mut executive_summary = Vec::new();
        collect_conclusions_from_json(cross_metric_json, &mut executive_summary);

        let mut by_suite = JsonMap::new();
        let suite_pairs: Vec<(&str, &JsonValue)> = vec![
            ("data_shifts", data_shifts_json),
            ("stratified_metrics", stratified_json),
            ("coverage", coverage_json),
            ("popularity_bias", pop_bias_json),
            ("diversity_metrics", diversity_json),
            ("embedding_hubness", emb_hubness_json),
            ("cold_start_movies", cs_movies_json),
            ("cold_start_users", cs_users_json),
            ("twotower_embedding_diagnostics", twotower_diag_json),
            ("hypersphere_geometry", hypersphere_json),
            ("cross_metric_analysis", cross_metric_json),
        ];
        for (name, val) in suite_pairs {
            let mut list = Vec::new();
            collect_conclusions_from_json(val, &mut list);
            by_suite.insert(name.to_string(), json!(list));
        }
        for (name, opt_val) in [
            ("contextual_hubness", contextual_hubness_json),
            ("rank_agreement_s1_to_s2", rank_agreement_s1_s2_json),
            ("rank_agreement_s2_to_s3", rank_agreement_s2_s3_json),
            ("reranker_diagnostics", reranker_diag_json),
            ("gatv2_spherical_fidelity", gatv2_fidelity_json),
        ] {
            if let Some(val) = opt_val {
                let mut list = Vec::new();
                collect_conclusions_from_json(val, &mut list);
                by_suite.insert(name.to_string(), json!(list));
            }
        }

        let conclusions_payload = json!({
            "executive_summary": executive_summary,
            "by_suite": JsonValue::Object(by_suite),
        });
        write_json_pretty(
            &summary_dir.join("summary_conclusions.json"),
            &conclusions_payload,
        )?;
        Ok(())
    }

    /// Formats a concise completion banner displaying resolved paths for persisted
    /// summary JSON/PNG artifacts and Parquet metric tables.
    pub fn format_output_location_banner(summary_dir: &Path, parquet_dir: &Path) -> String {
        let resolved_summary =
            fs::canonicalize(summary_dir).unwrap_or_else(|_| summary_dir.to_path_buf());
        let resolved_parquet =
            fs::canonicalize(parquet_dir).unwrap_or_else(|_| parquet_dir.to_path_buf());
        format!(
            "\n================================================================================\n\
             [POST-TRAINING ANALYSIS COMPLETE] Persisted artifacts written to:\n\
             \x20 - Summary JSONs & Diagnostic PNGs: {}\n\
             \x20 - Parquet Metrics:                 {}\n\
             ================================================================================",
            resolved_summary.display(),
            resolved_parquet.display()
        )
    }

    // =========================================================================
    // FAST SYNTHETIC UNIT TESTS (Google Testing Best Practices — Hermetic)
    // =========================================================================

    #[cfg(test)]
    mod unit_tests {
        use super::*;
        use std::io::BufReader;

        #[test]
        fn test_output_dir_suffix_matches_active_funnel_depth() {
            assert_eq!(build_output_dir_suffix(AnalysisType::Stage1, 1, 3, 2), "q01");
            assert_eq!(
                build_output_dir_suffix(AnalysisType::Stage1Stage2, 1, 3, 2),
                "q01_r03"
            );
            assert_eq!(
                build_output_dir_suffix(AnalysisType::Stage1Stage2Stage3, 1, 3, 2),
                "q01_r03_rr02"
            );
        }

        #[test]
        fn test_reranker_default_caps_respect_quantize_mode_and_overrides() {
            assert_eq!(resolve_reranker_user_cap("smoothquant_w8a8", false, None), Some(250));
            assert_eq!(resolve_reranker_user_cap("smoothquant_w8a8", true, None), Some(150));
            assert_eq!(resolve_reranker_user_cap("fp32", false, None), Some(1000));
            assert_eq!(resolve_reranker_user_cap("fp32", true, None), Some(400));
            assert_eq!(resolve_reranker_user_cap("awq_w4a16", false, None), None);
            assert_eq!(resolve_reranker_user_cap("awq_w4a16", true, None), Some(1000));
            assert_eq!(resolve_reranker_user_cap("awq_w4a16", false, Some(77)), Some(77));
            assert_eq!(resolve_reranker_batch_size(None, 4), 4);
            assert_eq!(resolve_reranker_batch_size(Some(8), 4), 8);
            assert_eq!(resolve_reranker_batch_size(None, 0), 1);
        }

        #[test]
        fn test_stratified_prefix_subsampling_smaller_cap_is_strict_prefix_and_tier_balanced() {
            let user_ids: Vec<i32> = (1..=30).collect();
            let mut tier_map = FxHashMap::default();
            for &uid in &user_ids {
                tier_map.insert(uid, (uid - 1) % 3);
            }

            let small = select_stratified_prefix_indices(&user_ids, &tier_map, Some(9));
            let medium = select_stratified_prefix_indices(&user_ids, &tier_map, Some(18));
            let small_repeat = select_stratified_prefix_indices(&user_ids, &tier_map, Some(9));

            assert_eq!(small, small_repeat, "subsampling must be bit-deterministic");
            assert_eq!(small.len(), 9);
            assert_eq!(medium.len(), 18);
            assert_eq!(
                &medium[..9],
                &small[..],
                "smaller cap must be an exact prefix of larger cap"
            );

            let mut tier_counts = [0usize; 3];
            for &idx in &small {
                tier_counts[tier_map[&user_ids[idx]] as usize] += 1;
            }
            assert_eq!(tier_counts, [3, 3, 3], "9 sampled users should balance 3 per tier");
        }

        #[test]
        #[should_panic(expected = "ranker_metadata.top_k")]
        fn test_stage_cutoff_compatibility_panics_on_mismatch() {
            assert_stage_cutoff_compatible(20, 15);
        }

        #[test]
        fn test_dbc_invariants_validate_bounds_lorenz_and_unique_keys() -> AnyResult<()> {
            assert_in_range(0.5, 0.0, 1.0, "unit_ratio");
            let linear_lorenz: Vec<f64> = (1..=100).map(|i| (i as f64) / 100.0).collect();
            assert_monotonic_lorenz(&linear_lorenz, "perfect_equality");
            assert_join_cardinality_preserved(10, 10, "left_join_test");
            assert_stage_cutoff_compatible(20, 20);

            let df_unique = df!["user_id" => &[1i32, 2, 3]]?;
            assert_unique_keys_i32(&df_unique, "user_id", "unique_users")?;

            let df_dup = df!["user_id" => &[1i32, 2, 2]]?;
            assert!(
                assert_unique_keys_i32(&df_dup, "user_id", "dup_users").is_err(),
                "duplicate keys must be rejected by DbC guard"
            );
            Ok(())
        }

        #[test]
        fn test_analysis_metadata_json_roundtrip_contract() -> AnyResult<()> {
            let tmp = tempfile::tempdir()?;
            let s3 = Stage3Data {
                user_indices: vec![0, 1, 2, 3],
                user_ids: vec![10, 20, 30, 40],
                movie_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
                scores: vec![0.9; 8],
                reranked_indicators: vec![1, 1, 1, 0],
                eval_top_k: 2,
                total_inference_ms: 12.5,
            };
            let meta = build_analysis_metadata(
                AnalysisType::Stage1Stage2Stage3,
                1,
                3,
                2,
                100,
                Some(20),
                Some(5),
                Some("awq_w4a16".to_string()),
                10,
                Some(&s3),
                vec!["retrieval_ann_100".to_string(), "reranker_5".to_string()],
            );
            let path = tmp.path().join("analysis_metadata.json");
            write_json_pretty(&path, &meta)?;

            let loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(&path)?))?;
            assert_eq!(loaded["analysis_type"].as_str(), Some("Stage1Stage2Stage3"));
            assert_eq!(loaded["num_candidates"].as_u64(), Some(100));
            assert_eq!(loaded["ranker_top_k"].as_u64(), Some(20));
            assert_eq!(loaded["reranker_top_k"].as_u64(), Some(5));
            assert_eq!(loaded["reranker_quantize_mode"].as_str(), Some("awq_w4a16"));
            assert_eq!(loaded["n_users_total"].as_u64(), Some(10));
            assert_eq!(loaded["n_users_reranked_eval"].as_u64(), Some(4));
            assert!((loaded["reranker_active_rate"].as_f64().unwrap() - 0.75).abs() < 1e-12);
            assert_eq!(loaded["evaluated_slates"].as_array().unwrap().len(), 2);
            Ok(())
        }

        #[test]
        fn test_build_evaluated_slates_enforces_funnel_depth_isolation() {
            let s1 = Stage1Data {
                user_ids: vec![1, 2],
                timestamps: vec![10, 20],
                user_embeddings: vec![1.0, 0.0, 0.0, 1.0],
                candidate_ids: vec![101, 102, 103, 104, 102, 103, 104, 101],
                num_candidates: 4,
                embed_len: 2,
            };
            let s2 = Stage2Data {
                movie_ids: vec![102, 101, 103, 104],
                scores: vec![0.9, 0.8, 0.7, 0.6],
                user_reprs: vec![1.0, 0.0, 0.0, 1.0],
                cand_reprs: vec![0.5; 8],
                ranker_top_k: 2,
                out_features: 2,
            };
            let s3 = Stage3Data {
                user_indices: vec![0],
                user_ids: vec![1],
                movie_ids: vec![101],
                scores: vec![0.99],
                reranked_indicators: vec![1],
                eval_top_k: 1,
                total_inference_ms: 5.0,
            };
            let cache = WarmStageCache {
                stage1: s1,
                stage2: Some(s2),
                stage3: Some(s3),
            };

            let tags_s1: Vec<String> = build_evaluated_slates(AnalysisType::Stage1, &cache, 2)
                .into_iter()
                .map(|s| s.tag)
                .collect();
            assert_eq!(tags_s1, vec!["retrieval_ann_4", "retrieval_ann_2"]);

            let tags_s2: Vec<String> = build_evaluated_slates(AnalysisType::Stage1Stage2, &cache, 2)
                .into_iter()
                .map(|s| s.tag)
                .collect();
            assert_eq!(tags_s2, vec!["retrieval_ann_4", "retrieval_ann_2", "ranker_2"]);

            let tags_s3: Vec<String> =
                build_evaluated_slates(AnalysisType::Stage1Stage2Stage3, &cache, 2)
                    .into_iter()
                    .map(|s| s.tag)
                    .collect();
            assert_eq!(
                tags_s3,
                vec![
                    "retrieval_ann_4",
                    "retrieval_ann_2",
                    "ranker_2",
                    "retrieval_ann_1",
                    "ranker_1",
                    "reranker_1",
                ]
            );
        }

        /// Minimal synthetic `OfflineEvalContext` builder for background fields;
        /// individual tests inline and assert directly on the inputs that matter.
        fn build_minimal_eval_context(
            movie_ids: Vec<i32>,
            movie_tiers: Vec<i32>,
            user_ids: Vec<i32>,
            user_tiers: Vec<i32>,
            pos_train_df: DataFrame,
            full_train_df: DataFrame,
            pos_val_df: DataFrame,
            full_val_df: DataFrame,
            pos_test_df: DataFrame,
            full_test_df: DataFrame,
            has_full_test_split: bool,
            movie_catalog_embeddings: Vec<f32>,
            min_movie_id: usize,
            tower_embed_len: usize,
        ) -> AnyResult<OfflineEvalContext> {
            let num_catalog_movies = movie_ids.len();
            let num_catalog_users = user_ids.len();
            let movie_tiers_df = df![
                "movie_id" => &movie_ids,
                "movie_tier" => &movie_tiers,
            ]?
            .lazy();
            let user_tiers_df = df![
                "user_id" => &user_ids,
                "user_tier" => &user_tiers,
            ]?
            .lazy();
            let train_history_df = concat(
                [full_train_df.clone().lazy(), full_val_df.clone().lazy()],
                UnionArgs::default(),
            )?;

            Ok(OfflineEvalContext {
                pos_train_df: pos_train_df.lazy(),
                full_train_df: full_train_df.lazy(),
                pos_val_df: pos_val_df.lazy(),
                full_val_df: full_val_df.lazy(),
                pos_test_df: pos_test_df.lazy(),
                full_test_df: full_test_df.lazy(),
                has_full_test_split,
                train_history_df,
                movie_tiers_df,
                user_tiers_df,
                movie_catalog_embeddings: Arc::new(movie_catalog_embeddings),
                min_movie_id,
                tower_embed_len,
                num_catalog_users,
                num_catalog_movies,
            })
        }

        #[test]
        fn test_data_shifts_exact_emd_and_covariate_shift_detection() -> AnyResult<()> {
            // Pure covariate shift: P(Y=1|X=tier) == 0.5 identically across all 3 tiers in both train & test,
            // so P_Y|X_emd == 0.0 and P_Y == 0.5 identically, while P(X) shifts from [0.6, 0.2, 0.2] to [0.2, 0.2, 0.6].
            // Analytical EMD([0.6, 0.2, 0.2], [0.2, 0.2, 0.6]) = (|0.6-0.2| + |0.8-0.4|) / 2 = 0.4.
            // Catalog is [1/3, 1/3, 1/3] -> Train positive dist [0.6, 0.2, 0.2]:
            //   EMD = (|1/3 - 0.6| + |2/3 - 0.8|) / 2 = (4/15 + 2/15) / 2 = 0.2.
            let full_train = df![
                "user_id" => &[1i32, 1, 1, 1, 2, 2, 1, 2, 1, 2],
                "movie_id" => &[101i32, 101, 101, 101, 101, 101, 102, 102, 103, 103],
                "rating" => &[5i32, 1, 5, 1, 5, 1, 5, 1, 5, 1],
                "timestamp" => &[1i64, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            ]?;
            let pos_train = df![
                "user_id" => &[1i32, 1, 2, 1, 1],
                "movie_id" => &[101i32, 101, 101, 102, 103],
                "rating" => &[5i32, 5, 5, 5, 5],
                "timestamp" => &[1i64, 3, 5, 7, 9],
            ]?;
            let full_test = df![
                "user_id" => &[1i32, 2, 1, 2, 1, 1, 1, 1, 2, 2],
                "movie_id" => &[101i32, 101, 102, 102, 103, 103, 103, 103, 103, 103],
                "rating" => &[5i32, 1, 5, 1, 5, 1, 5, 1, 5, 1],
                "timestamp" => &[11i64, 12, 13, 14, 15, 16, 17, 18, 19, 20],
            ]?;
            let pos_test = df![
                "user_id" => &[1i32, 1, 1, 1, 2],
                "movie_id" => &[101i32, 102, 103, 103, 103],
                "rating" => &[5i32, 5, 5, 5, 5],
                "timestamp" => &[11i64, 13, 15, 17, 19],
            ]?;

            let ctx = build_minimal_eval_context(
                vec![101, 102, 103],
                vec![0, 1, 2],
                vec![1, 2],
                vec![0, 2],
                pos_train.clone(),
                full_train.clone(),
                pos_train,
                full_train,
                pos_test,
                full_test,
                true,
                vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                101,
                2,
            )?;

            let tmp = tempfile::tempdir()?;
            analyze_data_shifts(&ctx, tmp.path())?;

            let loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(
                tmp.path().join("data_shifts.json"),
            )?))?;

            assert!(
                (loaded["P_X_emd_train_to_test"].as_f64().unwrap() - 0.4).abs() < 1e-9,
                "expected P_X_emd_train_to_test == 0.4, got {:?}",
                loaded["P_X_emd_train_to_test"]
            );
            assert!(
                (loaded["P_Y|X_emd_train_to_test"].as_f64().unwrap() - 0.0).abs() < 1e-9,
                "identical 50% hit rates across tiers must give P_Y|X_emd == 0.0"
            );
            assert!(
                (loaded["movie_tier_emd_catalog_to_train"].as_f64().unwrap() - 0.2).abs() < 1e-9,
                "catalog [1/3,1/3,1/3] -> train [0.6,0.2,0.2] has analytical EMD 0.2"
            );
            let concls = loaded["automated_conclusions"].as_array().unwrap();
            assert!(
                concls
                    .iter()
                    .any(|c| c.as_str().unwrap_or("").contains("Covariate shift")),
                "expected explicit Covariate shift diagnosis, got {:?}",
                concls
            );
            Ok(())
        }

        #[test]
        fn test_data_shifts_detects_concept_shift_when_hit_rates_invert() -> AnyResult<()> {
            // Identical P(X) = [0.5, 0.0, 0.5] in train & test (P_X_emd == 0.0), identical P(Y) = 0.5,
            // while P(Y=1|X) inverts from [1.0, 0.0, 0.0] in train to [0.0, 0.0, 1.0] in test -> Concept shift!
            let full_split = df![
                "user_id" => &[1i32, 2],
                "movie_id" => &[101i32, 103],
                "rating" => &[5i32, 1],
                "timestamp" => &[1i64, 2],
            ]?;
            let pos_train = df![
                "user_id" => &[1i32],
                "movie_id" => &[101i32],
                "rating" => &[5i32],
                "timestamp" => &[1i64],
            ]?;
            let pos_test = df![
                "user_id" => &[2i32],
                "movie_id" => &[103i32],
                "rating" => &[5i32],
                "timestamp" => &[2i64],
            ]?;
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103],
                vec![0, 1, 2],
                vec![1, 2],
                vec![0, 2],
                pos_train.clone(),
                full_split.clone(),
                pos_train,
                full_split.clone(),
                pos_test,
                full_split,
                true,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0],
                101,
                2,
            )?;

            let tmp = tempfile::tempdir()?;
            analyze_data_shifts(&ctx, tmp.path())?;
            let loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(
                tmp.path().join("data_shifts.json"),
            )?))?;
            assert!((loaded["P_X_emd_train_to_test"].as_f64().unwrap() - 0.0).abs() < 1e-9);
            assert!((loaded["P_Y|X_emd_train_to_test"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!(
                loaded["automated_conclusions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|c| c.as_str().unwrap_or("").contains("Concept shift")),
                "expected Concept shift diagnosis"
            );
            Ok(())
        }

        #[test]
        fn test_data_shifts_handles_missing_full_test_split_gracefully() -> AnyResult<()> {
            let full_train = df![
                "user_id" => &[1i32, 2],
                "movie_id" => &[101i32, 101],
                "rating" => &[5i32, 1],
                "timestamp" => &[1i64, 2],
            ]?;
            let pos_only = df![
                "user_id" => &[1i32],
                "movie_id" => &[101i32],
                "rating" => &[5i32],
                "timestamp" => &[1i64],
            ]?;
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103],
                vec![0, 1, 2],
                vec![1, 2],
                vec![0, 2],
                pos_only.clone(),
                full_train.clone(),
                pos_only.clone(),
                full_train,
                pos_only.clone(),
                pos_only,
                false,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0],
                101,
                2,
            )?;

            let tmp = tempfile::tempdir()?;
            analyze_data_shifts(&ctx, tmp.path())?;
            let loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(
                tmp.path().join("data_shifts.json"),
            )?))?;
            let concls = loaded["automated_conclusions"].as_array().unwrap();
            assert!(
                concls
                    .iter()
                    .any(|c| c.as_str().unwrap_or("").contains("test_3")),
                "expected graceful note when full test split is unavailable"
            );
            assert!(
                !concls
                    .iter()
                    .any(|c| c.as_str().unwrap_or("").contains("Label shift")),
                "missing test negatives must not trigger a false Label shift alarm"
            );
            Ok(())
        }

        #[test]
        fn test_stratified_metrics_exact_ranking_null_masking_and_parquet_contract() -> AnyResult<()> {
            // 2 users, 4 catalog movies: 101(tier0), 102(tier1), 103(tier2), 104(tier0)
            // User 1 (tier 0) has positives: {101 (tier0), 103 (tier2)} — NO tier 1 positives -> tier 1 MUST be Null!
            // User 1 slate @2: [103, 102] -> rank 1 is 103 (hit, tier2), rank 2 is 102 (miss)
            //   Global: hits=1/2 -> Recall=0.5, Precision=0.5, DCG=1/log2(2)=1.0, IDCG(2)=1+1/log2(3)=1.63092975357,
            //           NDCG=1.0/1.63092975357 = 0.6131471927654584, RR=1.0
            //   Tier 0: gt=1, hits=0 -> Recall=0, Prec=0, NDCG=0, RR=0
            //   Tier 1: gt=0 -> Null
            //   Tier 2: gt=1, hits=1 at rank 1 -> Recall=1.0, Prec=0.5, NDCG=1.0, RR=1.0
            // User 2 (tier 2) has positive: {102 (tier1)} — NO tier 0 or tier 2 positives -> tier 0 & 2 MUST be Null!
            // User 2 slate @2: [104, 102] -> rank 2 is 102 (hit, tier1)
            //   Global: hits=1/1 -> Recall=1.0, Precision=0.5, DCG=1/log2(3)=0.63092975357, IDCG(1)=1.0,
            //           NDCG=0.63092975357, RR=0.5
            let dummy = df![
                "user_id" => &[1i32, 2],
                "movie_id" => &[101i32, 102],
                "rating" => &[5i32, 5],
                "timestamp" => &[1i64, 2],
            ]?;
            let pos_test = df![
                "user_id" => &[1i32, 1, 2],
                "movie_id" => &[101i32, 103, 102],
                "rating" => &[5i32, 5, 5],
                "timestamp" => &[10i64, 11, 12],
            ]?;

            let ctx = build_minimal_eval_context(
                vec![101, 102, 103, 104],
                vec![0, 1, 2, 0],
                vec![1, 2],
                vec![0, 2],
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                pos_test.clone(),
                pos_test,
                false,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
                101,
                2,
            )?;

            let slate = SlateView {
                tag: "ranker_2".to_string(),
                top_k: 2,
                user_ids: vec![1, 2],
                movie_ids: vec![103, 102, 104, 102],
            };

            let tmp = tempfile::tempdir()?;
            let block = evaluate_stratified_metrics(
                &ctx,
                &ctx.pos_test_df,
                &ctx.user_tiers_df,
                &ctx.movie_tiers_df,
                4,
                &slate,
                "",
                tmp.path(),
            )?;

            // Assert exact analytical summary metrics
            let m = &block["metrics"];
            let expected_ndcg_mean = 0.5 * (0.6131471927654584 + 0.6309297535714575);
            assert!((m["recall_at_2_mean"].as_f64().unwrap() - 0.75).abs() < 1e-9);
            assert!((m["precision_at_2_mean"].as_f64().unwrap() - 0.50).abs() < 1e-9);
            assert!(
                (m["ndcg_at_2_mean"].as_f64().unwrap() - expected_ndcg_mean).abs() < 1e-9,
                "expected exact analytical ndcg_at_2_mean {expected_ndcg_mean}, got {:?}",
                m["ndcg_at_2_mean"]
            );
            assert!((m["mrr_at_2_mean"].as_f64().unwrap() - 0.75).abs() < 1e-9);
            assert!((m["recall_at_2_mean_random"].as_f64().unwrap() - 0.50).abs() < 1e-9);
            // Null-masked movie tier means (only users with positives in that tier count!)
            assert_eq!(m["n_samples_movie_tier_0"].as_f64(), Some(1.0));
            assert_eq!(m["n_samples_movie_tier_1"].as_f64(), Some(1.0));
            assert_eq!(m["n_samples_movie_tier_2"].as_f64(), Some(1.0));
            assert!((m["recall_at_2_mean_movie_tier_0"].as_f64().unwrap() - 0.0).abs() < 1e-9);
            assert!((m["recall_at_2_mean_movie_tier_1"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!((m["recall_at_2_mean_movie_tier_2"].as_f64().unwrap() - 1.0).abs() < 1e-9);

            // Assert MRR top-rank surfacing automated conclusion triggered (> 0.50)
            assert!(
                block["automated_conclusions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|c| c.as_str().unwrap_or("").contains("STRONG TOP-RANK SURFACING")),
                "expected STRONG TOP-RANK SURFACING conclusion for MRR=0.75"
            );

            // Read back Parquet from disk and verify consumer schema + exact null-masking
            let pq_path = tmp.path().join("stratified_metrics_top_2_ranker_2.parquet");
            let df_back = ParquetReader::new(File::open(&pq_path)?).finish()?;
            for required_col in [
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
                    df_back.schema().contains(required_col),
                    "missing required consumer Parquet column '{required_col}'"
                );
            }
            assert_eq!(df_back.column("recall_tier_1")?.f64()?.get(0), None, "User 1 tier 1 must be Null");
            assert_eq!(df_back.column("recall_tier_0")?.f64()?.get(1), None, "User 2 tier 0 must be Null");
            assert_eq!(df_back.column("recall_tier_2")?.f64()?.get(1), None, "User 2 tier 2 must be Null");
            Ok(())
        }

        #[test]
        fn test_coverage_unbiased_gini_lorenz_json_and_png_contract() -> AnyResult<()> {
            // 4 catalog items: 101(t0), 102(t1), 103(t2), 104(t2)
            // Case A: Extreme monopoly — all 4 slots go to item 101 -> unbiased Gini MUST be 1.0,
            // coverage = 0.25, normalized entropy = 0.0, effective catalog size = 1.0.
            // Linear interpolated Lorenz over sorted counts [0, 0, 0, 4]:
            //   segment [0.75, 1.0] goes linearly from 0.0 to 1.0 ->
            //   at p=0.80: (0.80 - 0.75)/0.25 = 0.20 (bottom_80_share)
            //   at p=0.90: (0.90 - 0.75)/0.25 = 0.60 -> top_10_share = 1 - 0.60 = 0.40
            let dummy = df![
                "user_id" => &[1i32, 2],
                "movie_id" => &[101i32, 102],
                "rating" => &[5i32, 5],
                "timestamp" => &[1i64, 2],
            ]?;
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103, 104],
                vec![0, 1, 2, 2],
                vec![1, 2],
                vec![0, 2],
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
                false,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
                101,
                2,
            )?;

            let monopoly_slate = SlateView {
                tag: "retrieval_ann_2".to_string(),
                top_k: 2,
                user_ids: vec![1, 2],
                movie_ids: vec![101, 101, 101, 101],
            };
            let tmp = tempfile::tempdir()?;
            let summary_dir = tmp.path().join("summary");
            let parquet_dir = tmp.path().join("parquet");
            let block = evaluate_coverage_and_inequality(
                &ctx,
                &monopoly_slate,
                &summary_dir,
                &parquet_dir,
            )?;
            let m = &block["metrics"];

            assert!((m["coverage_at_2_full_retrieval_ann_2"].as_f64().unwrap() - 0.25).abs() < 1e-9);
            assert!((m["gini_at_2_full_retrieval_ann_2"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!((m["uniformity_entropy_at_2_full_retrieval_ann_2"].as_f64().unwrap() - 0.0).abs() < 1e-9);
            assert!((m["effective_catalog_size_at_2_full_retrieval_ann_2"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!((m["lorenz_at_2_bottom_80_share_retrieval_ann_2"].as_f64().unwrap() - 0.20).abs() < 1e-9);
            assert!((m["lorenz_at_2_top_10_share_retrieval_ann_2"].as_f64().unwrap() - 0.40).abs() < 1e-9);

            // Read back Lorenz JSON, PNG, and item_frequencies Parquet
            let lorenz_path = summary_dir.join("lorenz_curve_top_2_retrieval_ann_2.json");
            let lorenz_vec: Vec<f64> =
                serde_json::from_reader(BufReader::new(File::open(&lorenz_path)?))?;
            assert_eq!(lorenz_vec.len(), 100);
            assert!((lorenz_vec[79] - 0.20).abs() < 1e-9);

            let png_path = summary_dir
                .join("coverage_plots")
                .join("lorenz_curve_top_2_retrieval_ann_2.png");
            let png_bytes = fs::read(&png_path)?;
            assert!(png_bytes.starts_with(&[0x89, b'P', b'N', b'G']), "Lorenz plot must be a valid PNG");

            let freq_pq = ParquetReader::new(File::open(
                parquet_dir.join("item_frequencies_top_2_retrieval_ann_2.parquet"),
            )?)
            .finish()?;
            assert_eq!(freq_pq.height(), 4, "must include all 4 catalog movies including 0-count items");
            assert!(freq_pq.schema().contains("movie_id"));
            assert!(freq_pq.schema().contains("movie_tier"));
            assert!(freq_pq.schema().contains("retrieval_count"));

            // Perfect equality check: [1, 1, 1, 1] -> Gini == 0.0
            assert!((calculate_gini_unbiased(&[1, 1, 1, 1]) - 0.0).abs() < 1e-12);
            Ok(())
        }

        #[test]
        fn test_popularity_bias_raw_delta_log_amplification_and_parquet_contract() -> AnyResult<()> {
            // pos_train: movie 101 appears 7 times -> log2(1+7) = 3.0; movie 102 appears 1 time -> log2(1+1) = 1.0
            // full_train == pos_train, val empty-like (1 row on 102) -> train_history counts: 101->7, 102->2
            // User 1 history: 1x movie 102 -> hist_mean_pop = 2.0
            // User 1 test GT: movie 102 -> ground_truth_log_pop = 1.0
            // User 1 slate @1: [101] -> rec_mean_pop = 7.0, pop_bias_delta = +5.0,
            //   retrieved_log_pop = 3.0, delta_log_pop = +2.0, amplification_ratio = 3.0 / 1.0 = 3.0
            let pos_train = df![
                "user_id" => &[2i32, 2, 2, 2, 2, 2, 2, 1],
                "movie_id" => &[101i32, 101, 101, 101, 101, 101, 101, 102],
                "rating" => &[5i32, 5, 5, 5, 5, 5, 5, 5],
                "timestamp" => &[1i64, 2, 3, 4, 5, 6, 7, 8],
            ]?;
            let pos_val = df![
                "user_id" => &[2i32],
                "movie_id" => &[102i32],
                "rating" => &[5i32],
                "timestamp" => &[9i64],
            ]?;
            let pos_test = df![
                "user_id" => &[1i32],
                "movie_id" => &[102i32],
                "rating" => &[5i32],
                "timestamp" => &[10i64],
            ]?;

            let ctx = build_minimal_eval_context(
                vec![101, 102],
                vec![0, 2],
                vec![1, 2],
                vec![2, 0],
                pos_train.clone(),
                pos_train,
                pos_val.clone(),
                pos_val,
                pos_test.clone(),
                pos_test,
                false,
                vec![1.0, 0.0, 0.0, 1.0],
                101,
                2,
            )?;

            let slate = SlateView {
                tag: "ranker_1".to_string(),
                top_k: 1,
                user_ids: vec![1],
                movie_ids: vec![101],
            };
            let tmp = tempfile::tempdir()?;
            let block = evaluate_popularity_bias(&ctx, &slate, tmp.path())?;
            let m = &block["metrics"];

            assert!((m["pop_bias_rec_mean_k_1_ranker_1"].as_f64().unwrap() - 7.0).abs() < 1e-9);
            assert!((m["pop_bias_hist_mean_ranker_1"].as_f64().unwrap() - 2.0).abs() < 1e-9);
            assert!((m["pop_bias_delta_mean_k_1_ranker_1"].as_f64().unwrap() - 5.0).abs() < 1e-9);
            assert!((m["mean_retrieved_log_pop_k_1_ranker_1"].as_f64().unwrap() - 3.0).abs() < 1e-9);
            assert!((m["mean_ground_truth_log_pop_k_1_ranker_1"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!((m["delta_log_pop_mean_k_1_ranker_1"].as_f64().unwrap() - 2.0).abs() < 1e-9);
            assert!((m["log_pop_amplification_ratio_k_1_ranker_1"].as_f64().unwrap() - 3.0).abs() < 1e-9);

            let df_back = ParquetReader::new(File::open(
                tmp.path().join("popularity_bias_k_1_ranker_1.parquet"),
            )?)
            .finish()?;
            for required_col in [
                "user_id",
                "user_tier",
                "rec_mean_pop",
                "pop_bias_delta",
                "retrieved_log_pop",
                "delta_log_pop",
            ] {
                assert!(df_back.schema().contains(required_col), "missing '{required_col}'");
            }
            Ok(())
        }

        #[test]
        fn test_diversity_exact_interlist_intralist_and_parquet_contract() -> AnyResult<()> {
            // 4 orthogonal/antipodal unit embeddings in R^2:
            //   101: [1, 0], 102: [0, 1], 103: [-1, 0], 104: [0, -1]
            // User 1 slate: [101, 102] -> cos=0 -> ILD = 1.0
            // User 2 slate: [103, 104] -> cos=0 -> ILD = 1.0
            // Slates are completely disjoint -> Jaccard = 0.0 -> IUD = 1.0
            // Analytical random Jaccard for K=2, M=4: 2 / (2*4 - 2) = 2/6 = 1/3
            let dummy = df![
                "user_id" => &[1i32, 2],
                "movie_id" => &[101i32, 102],
                "rating" => &[5i32, 5],
                "timestamp" => &[1i64, 2],
            ]?;
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103, 104],
                vec![0, 1, 2, 2],
                vec![1, 2],
                vec![0, 2],
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
                false,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
                101,
                2,
            )?;

            let slate = SlateView {
                tag: "ranker_2".to_string(),
                top_k: 2,
                user_ids: vec![1, 2],
                movie_ids: vec![101, 102, 103, 104],
            };
            let tmp = tempfile::tempdir()?;
            let block = evaluate_diversity(&ctx, &slate, tmp.path())?;
            let m = &block["metrics"];

            assert!((m["interlist_diversity_mean_k_2_ranker_2"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!((m["mean_jaccard_similarity_k_2_ranker_2"].as_f64().unwrap() - 0.0).abs() < 1e-9);
            assert!(
                (m["expected_random_jaccard_k_2_ranker_2"].as_f64().unwrap() - (1.0 / 3.0)).abs() < 1e-9
            );
            assert!((m["intralist_diversity_mean_k_2_ranker_2"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!(m["ild_random_baseline_k_2_ranker_2"].as_f64().unwrap() > 0.5);

            let df_back = ParquetReader::new(File::open(
                tmp.path().join("diversity_metrics_k_2_ranker_2.parquet"),
            )?)
            .finish()?;
            for required_col in ["user_id", "user_tier", "interlist_diversity", "intralist_diversity"] {
                assert!(df_back.schema().contains(required_col), "missing '{required_col}'");
            }
            Ok(())
        }

        #[test]
        fn test_retrieval_hubness_centroid_corr_skewness_and_parquet_contract() -> AnyResult<()> {
            // 4 catalog items on S^1: 101=[1,0], 102=[0,1], 103=[-1,0], 104=[0,-1]
            // User centroid = [1, 0] -> sim_to_user_centroid: 101->1.0, 102->0.0, 103->-1.0, 104->0.0
            // All 3 users retrieve [101, 102] -> counts: 101->3, 102->3, 103->0, 104->0
            let dummy = df![
                "user_id" => &[1i32, 2, 3],
                "movie_id" => &[101i32, 102, 103],
                "rating" => &[5i32, 5, 5],
                "timestamp" => &[1i64, 2, 3],
            ]?;
            let embs = vec![1.0f32, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103, 104],
                vec![0, 1, 2, 2],
                vec![1, 2, 3],
                vec![0, 1, 2],
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
                false,
                embs.clone(),
                101,
                2,
            )?;
            let slate = SlateView {
                tag: "retrieval_ann_2".to_string(),
                top_k: 2,
                user_ids: vec![1, 2, 3],
                movie_ids: vec![101, 102, 101, 102, 101, 102],
            };
            let user_centroid = vec![1.0f32, 0.0];
            let tmp = tempfile::tempdir()?;
            let block = evaluate_retrieval_hubness(&ctx, &embs, &user_centroid, &slate, tmp.path())?;
            let m = &block["metrics"];

            assert!((m["hubness_max_nk_k_2_retrieval_ann_2"].as_f64().unwrap() - 3.0).abs() < 1e-9);
            assert!((m["hub_exposure_mean_nk_k_2_retrieval_ann_2"].as_f64().unwrap() - 3.0).abs() < 1e-9);
            assert!((m["hub_exposure_mean_sim_k_2_retrieval_ann_2"].as_f64().unwrap() - 0.5).abs() < 1e-9);
            assert!(
                m["hubness_centroid_corr_k_2_retrieval_ann_2"].as_f64().unwrap() > 0.5,
                "positive alignment between hub counts and centroid similarity expected"
            );

            let u_pq = ParquetReader::new(File::open(
                tmp.path().join("hubness_user_stats_k_2_retrieval_ann_2.parquet"),
            )?)
            .finish()?;
            for col_name in ["user_id", "user_tier", "avg_slate_nk", "avg_slate_sim_to_centroid"] {
                assert!(u_pq.schema().contains(col_name), "missing '{col_name}'");
            }
            let i_pq = ParquetReader::new(File::open(
                tmp.path().join("hubness_item_stats_k_2_retrieval_ann_2.parquet"),
            )?)
            .finish()?;
            for col_name in ["movie_id", "movie_tier", "retrieval_count", "sim_to_user_centroid"] {
                assert!(i_pq.schema().contains(col_name), "missing '{col_name}'");
            }
            Ok(())
        }

        #[test]
        fn test_contextual_hubness_detects_oversmoothing_and_matches_parquet_contract() -> AnyResult<()> {
            // Identical GATv2 candidate representations [1, 0] -> pairwise cosine similarity = 1.0 (> 0.90)
            let dummy = df![
                "user_id" => &[1i32, 2],
                "movie_id" => &[101i32, 102],
                "rating" => &[5i32, 5],
                "timestamp" => &[1i64, 2],
            ]?;
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103],
                vec![0, 1, 2],
                vec![1, 2],
                vec![0, 2],
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
                false,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0],
                101,
                2,
            )?;
            let s2 = Stage2Data {
                movie_ids: vec![101, 102, 101, 102],
                scores: vec![0.9, 0.8, 0.7, 0.6],
                user_reprs: vec![1.0, 0.0, 1.0, 0.0],
                cand_reprs: vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                ranker_top_k: 2,
                out_features: 2,
            };
            let tmp = tempfile::tempdir()?;
            let summary_dir = tmp.path().join("summary");
            let parquet_dir = tmp.path().join("parquet");
            evaluate_contextual_hubness(&ctx, &[1, 2], &s2, &summary_dir, &parquet_dir)?;

            let loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(
                summary_dir.join("contextual_hubness_k_2.json"),
            )?))?;
            assert!(
                (loaded["metrics"]["ctx_exposure_mean_anisotropy_ranker_contextual_k_2"]
                    .as_f64()
                    .unwrap()
                    - 1.0)
                    .abs()
                    < 1e-9
            );
            assert!(
                loaded["automated_conclusions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|c| c.as_str().unwrap_or("").contains("SEVERE GATv2 OVERSMOOTHING")),
                "expected SEVERE GATv2 OVERSMOOTHING alert for anisotropy=1.0"
            );

            let u_pq = ParquetReader::new(File::open(
                parquet_dir.join("contextual_hubness_user_stats_k_2_ranker_contextual_k_2.parquet"),
            )?)
            .finish()?;
            for col_name in ["user_id", "user_tier", "avg_slate_nk", "avg_slate_anisotropy"] {
                assert!(u_pq.schema().contains(col_name), "missing '{col_name}'");
            }
            let i_pq = ParquetReader::new(File::open(
                parquet_dir.join("contextual_hubness_item_stats_k_2_ranker_contextual_k_2.parquet"),
            )?)
            .finish()?;
            for col_name in ["movie_id", "movie_tier", "retrieval_count", "avg_sim_to_user"] {
                assert!(i_pq.schema().contains(col_name), "missing '{col_name}'");
            }
            Ok(())
        }

        #[test]
        fn test_rank_agreement_exact_overlap_spearman_and_parquet_contract() -> AnyResult<()> {
            // User 1: identical slates [101, 102, 103] vs [101, 102, 103] -> overlap=1.0, rho=+1.0
            // User 2: reversed slates  [101, 102, 103] vs [103, 102, 101] -> overlap=1.0, rho=-1.0
            // Mean overlap = 1.0, mean Spearman rho = 0.0
            let dummy = df![
                "user_id" => &[1i32, 2],
                "movie_id" => &[101i32, 102],
                "rating" => &[5i32, 5],
                "timestamp" => &[1i64, 2],
            ]?;
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103],
                vec![0, 1, 2],
                vec![1, 2],
                vec![0, 2],
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
                false,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0],
                101,
                2,
            )?;
            let tmp = tempfile::tempdir()?;
            let summary_dir = tmp.path().join("summary");
            let parquet_dir = tmp.path().join("parquet");
            evaluate_rank_agreement(
                &ctx,
                &[1, 2],
                &[101, 102, 103, 101, 102, 103],
                &[101, 102, 103, 103, 102, 101],
                3,
                "_reranker",
                "Stage-2 vs Stage-3",
                &summary_dir,
                &parquet_dir,
            )?;

            let loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(
                summary_dir.join("rank_agreement_k_3_reranker.json"),
            )?))?;
            assert!((loaded["metrics"]["mean_overlap_at_3"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!(
                (loaded["metrics"]["mean_spearman_rho_at_3"].as_f64().unwrap() - 0.0).abs() < 1e-9
            );

            let pq = ParquetReader::new(File::open(
                parquet_dir.join("rank_agreement_k_3_reranker.parquet"),
            )?)
            .finish()?;
            for col_name in ["user_id", "user_tier", "overlap_at_k", "spearman_rho"] {
                assert!(pq.schema().contains(col_name), "missing '{col_name}'");
            }
            Ok(())
        }

        #[test]
        fn test_reranker_diagnostics_reranked_only_lift_fallback_and_parquet_contract() -> AnyResult<()> {
            // User 1 (reranked_indicator=1, GT={101}): S2=[102,101] (NDCG=1/log2(3), MRR=0.5) -> RR=[101,102] (NDCG=1.0, MRR=1.0) => WIN
            // User 2 (reranked_indicator=1, GT={102}): S2=[102,101] (NDCG=1.0) -> RR=[102,101] (NDCG=1.0) => TIE
            // User 3 (reranked_indicator=0, fallback, GT={103}): S2=[103,101] -> RR=[103,101] (excluded from reranked_only!)
            let dummy = df![
                "user_id" => &[1i32, 2, 3],
                "movie_id" => &[101i32, 102, 103],
                "rating" => &[5i32, 5, 5],
                "timestamp" => &[1i64, 2, 3],
            ]?;
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103],
                vec![0, 1, 2],
                vec![1, 2, 3],
                vec![0, 1, 2],
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
                false,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0],
                101,
                2,
            )?;
            let s3 = Stage3Data {
                user_indices: vec![0, 1, 2],
                user_ids: vec![1, 2, 3],
                movie_ids: vec![101, 102, 102, 101, 103, 101],
                scores: vec![0.9, 0.1, 0.9, 0.1, 0.9, 0.1],
                reranked_indicators: vec![1, 1, 0],
                eval_top_k: 2,
                total_inference_ms: 30.0,
            };
            let s2_movies = vec![102, 101, 102, 101, 103, 101];
            let tmp = tempfile::tempdir()?;
            let summary_dir = tmp.path().join("summary");
            let parquet_dir = tmp.path().join("parquet");
            evaluate_reranker_diagnostics(&ctx, &s2_movies, &s3, &summary_dir, &parquet_dir)?;

            let loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(
                summary_dir.join("reranker_diagnostics.json"),
            )?))?;
            let m = &loaded["metrics"];
            assert!((m["reranker_active_rate"].as_f64().unwrap() - (2.0 / 3.0)).abs() < 1e-9);
            assert!((m["cold_start_fallback_rate"].as_f64().unwrap() - (1.0 / 3.0)).abs() < 1e-9);
            assert!((m["ms_per_query"].as_f64().unwrap() - 10.0).abs() < 1e-9);
            assert!((m["reranked_only_win_rate_vs_s2"].as_f64().unwrap() - 0.5).abs() < 1e-9);
            assert!((m["reranked_only_loss_rate_vs_s2"].as_f64().unwrap() - 0.0).abs() < 1e-9);
            assert!((m["reranked_only_net_win_rate_vs_s2"].as_f64().unwrap() - 0.5).abs() < 1e-9);
            assert!(m["reranked_only_ndcg_delta_mean"].as_f64().unwrap() > 0.15);

            let pq = ParquetReader::new(File::open(
                parquet_dir.join("reranker_lift_k_2.parquet"),
            )?)
            .finish()?;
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
                assert!(pq.schema().contains(col_name), "missing '{col_name}'");
            }
            Ok(())
        }

        #[test]
        fn test_cold_start_phantom_substitution_avoids_duplicates_and_restores_ids() {
            // Phantom 500 -> Orig 101; Phantom 501 -> Orig 102
            // User 0 slate: [500, 103, 501] -> neither 101 nor 102 present -> substituted to [101, 103, 102]
            // User 1 slate: [500, 101, 103] -> 101 already present -> 500 MUST NOT be substituted (avoids duplicate 101!)
            let mut map = FxHashMap::default();
            map.insert(500, 101);
            map.insert(501, 102);

            let s2_ids = vec![500, 103, 501, 500, 101, 103];
            let (sub_ids, restore_maps) = substitute_phantom_ids_for_reranker(&s2_ids, 3, &map);
            assert_eq!(sub_ids, vec![101, 103, 102, 500, 101, 103]);

            // Suppose reranker re-orders User 0 to [102, 101] and User 1 to [101, 500]
            let rr_out = vec![102, 101, 101, 500];
            let restored = restore_phantom_ids_from_reranker(&rr_out, 2, &restore_maps);
            assert_eq!(
                restored,
                vec![501, 500, 101, 500],
                "User 0's substituted IDs must restore to phantoms while User 1's real 101 stays intact"
            );
        }

        #[test]
        fn test_cold_start_ground_truth_remapping_preserves_cardinality_and_inherits_tiers() -> AnyResult<()> {
            let pos_test = df![
                "user_id" => &[1i32, 1, 2],
                "movie_id" => &[101i32, 102, 101],
                "rating" => &[5i32, 5, 5],
                "timestamp" => &[10i64, 11, 12],
            ]?;
            let movie_tiers = df![
                "movie_id" => &[101i32, 102],
                "movie_tier" => &[0i32, 2],
            ]?;

            let (remapped_gt, aug_tiers) = remap_cold_start_ground_truth(
                &pos_test.lazy(),
                &movie_tiers.lazy(),
                "movie_id",
                "movie_tier",
                &[101],
                &[999],
            )?;
            let gt_df = remapped_gt.collect()?;
            let tiers_df = aug_tiers.collect()?;

            assert_eq!(gt_df.height(), 3, "ground truth row count must be preserved");
            let mids: Vec<i32> = gt_df.column("movie_id")?.i32()?.into_no_null_iter().collect();
            assert_eq!(mids, vec![999, 102, 999]);

            let tier_map = collect_tier_map(&tiers_df.lazy(), "movie_id", "movie_tier")?;
            assert_eq!(tier_map.get(&999), Some(&0), "phantom 999 must inherit tier 0 from movie 101");
            Ok(())
        }

        #[test]
        fn test_hypersphere_geometry_uniformity_alignment_knn_hubness_and_parquet_contract() -> AnyResult<()> {
            // 4 perfectly symmetric unit vectors on S^1: [1,0], [0,1], [-1,0], [0,-1]
            // For each point i, distances^2 to the other 3 are {2, 4, 2}.
            // Analytic Wang & Isola uniformity (t=2):
            //   row_mean = (2*exp(-4) + exp(-8)) / 3
            //   global_uniformity = ln(row_mean)
            // Positive pairs: user 1 ([1,0]) likes movie 101 ([1,0]) -> dist_sq = 0.0
            //                 user 2 ([0,1]) likes movie 101 ([1,0]) -> dist_sq = 2.0
            // Mean alignment_global = 1.0
            let expected_uni = ((2.0 * (-4.0_f64).exp() + (-8.0_f64).exp()) / 3.0).ln();
            let pos_test = df![
                "user_id" => &[1i32, 2],
                "movie_id" => &[101i32, 101],
                "rating" => &[5i32, 5],
                "timestamp" => &[10i64, 11],
            ]?;
            let embs = vec![1.0f32, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103, 104],
                vec![0, 1, 2, 2],
                vec![1, 2],
                vec![0, 2],
                pos_test.clone(),
                pos_test.clone(),
                pos_test.clone(),
                pos_test.clone(),
                pos_test.clone(),
                pos_test,
                false,
                embs.clone(),
                101,
                2,
            )?;
            let tmp = tempfile::tempdir()?;
            let block = evaluate_hypersphere_geometry(
                &ctx,
                &[1, 2],
                &[1.0, 0.0, 0.0, 1.0],
                &[101, 102, 103, 104],
                &embs,
                2,
                "twotower",
                tmp.path(),
            )?;
            let m = &block["metrics"];

            assert!(
                (m["uniformity_global_item"].as_f64().unwrap() - expected_uni).abs() < 1e-6,
                "expected item uniformity {expected_uni}, got {:?}",
                m["uniformity_global_item"]
            );
            assert!((m["alignment_global"].as_f64().unwrap() - 1.0).abs() < 1e-6);
            assert_eq!(m["alignment_n_pairs"].as_f64(), Some(2.0));

            let u_pq = ParquetReader::new(File::open(
                tmp.path().join("user_embedding_hubness_twotower.parquet"),
            )?)
            .finish()?;
            for col_name in [
                "user_id",
                "user_tier",
                "user_uniformity_potential",
                "user_pos_alignment",
            ] {
                assert!(u_pq.schema().contains(col_name), "missing '{col_name}'");
            }
            let m_pq = ParquetReader::new(File::open(
                tmp.path().join("movie_embedding_hubness_twotower.parquet"),
            )?)
            .finish()?;
            for col_name in [
                "movie_id",
                "movie_tier",
                "movie_uniformity_potential",
                "movie_knn_hubness_k20",
                "movie_pos_alignment",
            ] {
                assert!(m_pq.schema().contains(col_name), "missing '{col_name}'");
            }
            Ok(())
        }

        #[test]
        fn test_spherical_fidelity_closed_form_resultant_length_and_angles() {
            // Movie 101 appears twice with identical unit vector [1, 0] -> R_bar = 1.0, angle = 0 deg
            // Movie 102 appears twice with orthogonal vectors [1, 0] and [0, 1] -> sum = [1, 1], ||sum|| = sqrt(2),
            //   R_bar = sqrt(2)/2 = 0.70710678, angle = 45 deg
            // Average R_bar = (1.0 + 0.70710678) / 2 = 0.85355339
            let (fid_json, dedup_ids, dedup_embs) = compute_spherical_fidelity(
                &[102, 101, 102, 101],
                &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                2,
                "movie",
            );
            assert_eq!(dedup_ids, vec![101, 102], "dedup IDs must be sorted deterministically");
            assert_eq!(dedup_embs.len(), 4);
            let expected_r_bar = 0.5 * (1.0 + std::f64::consts::FRAC_1_SQRT_2);
            assert!(
                (fid_json["metrics"]["mean_resultant_length_avg"].as_f64().unwrap() - expected_r_bar)
                    .abs()
                    < 1e-6
            );
            assert!(
                (fid_json["metrics"]["mean_angle_deg_avg"].as_f64().unwrap() - 22.5).abs() < 1e-5
            );
            assert!(
                (fid_json["metrics"]["pct_high_fidelity"].as_f64().unwrap() - 0.5).abs() < 1e-9
            );
            assert!(
                (fid_json["metrics"]["pct_context_polysemous"].as_f64().unwrap() - 0.5).abs() < 1e-9
            );
        }

        #[test]
        fn test_cross_modality_geometry_closed_form_gap_and_top1_sim() {
            // Users all at [1, 0], movies all at [0, 1]
            // Modality gap ||[1,0] - [0,1]||_2 = sqrt(2), Top1 cosine sim = 0.0
            let cg = compute_cross_modality_geometry(
                &[1.0, 0.0, 1.0, 0.0],
                &[0.0, 1.0, 0.0, 1.0],
                2,
            );
            assert!((cg.modality_gap_l2 - std::f64::consts::SQRT_2).abs() < 1e-6);
            assert!((cg.user_top1_movie_sim - 0.0).abs() < 1e-6);
            assert!((cg.user_top15_movie_sim - 0.0).abs() < 1e-6);
            let cg_json = cg.to_json();
            assert!(cg_json.get("modality_gap_l2").and_then(|v| v.as_f64()).is_some());
            assert!(cg_json.get("user_top1_movie_sim").and_then(|v| v.as_f64()).is_some());
            assert!(cg_json.get("user_top15_movie_sim").and_then(|v| v.as_f64()).is_some());
        }

        #[test]
        fn test_intrinsic_knn_hubness_detects_positive_skewness_and_antihubs() {
            // 6 unit vectors in R^3 with k=1 forming a star hub around item 0:
            //   item 0: [1, 0, 0] (central hub; cos to every spoke = 0.8)
            //   items 1..=4: [0.8, +/-0.6, 0] and [0.8, 0, +/-0.6] (spoke-to-spoke max cos = 0.64 < 0.8)
            //     => all 4 spokes pick item 0 as their unique 1-NN!
            //   item 5: [-1, 0, 0] (isolated outlier; picks spoke 1 by smallest-index tie-break, nobody picks 5)
            //   item 0 picks spoke 1 by smallest-index tie-break.
            // Exact analytical N_1 counts: [4, 2, 0, 0, 0, 0] -> max=4, antihub_pct=4/6, skew=4/(14/6)^1.5.
            let raw = vec![
                1.0f32, 0.0, 0.0,   // 0: central hub
                0.8, 0.6, 0.0,      // 1: spoke +y
                0.8, -0.6, 0.0,     // 2: spoke -y
                0.8, 0.0, 0.6,      // 3: spoke +z
                0.8, 0.0, -0.6,     // 4: spoke -z
                -1.0, 0.0, 0.0,     // 5: isolated anti-hub
            ];
            let unit = l2_normalize_rows(&raw, 3);
            let (counts, skew, antihub_pct, max_count) = compute_intrinsic_knn_hubness(&unit, 3, 1);

            let expected_skew = 4.0_f64 / (14.0_f64 / 6.0_f64).powf(1.5);
            assert_eq!(counts, vec![4, 2, 0, 0, 0, 0]);
            assert_eq!(max_count, 4);
            assert!((antihub_pct - (4.0 / 6.0)).abs() < 1e-9);
            assert!(
                (skew - expected_skew).abs() < 1e-6,
                "expected analytical hubness skewness {expected_skew}, got {skew}"
            );
        }

        #[test]
        fn test_rank_agreement_masks_spearman_rho_to_null_when_overlap_below_two() -> AnyResult<()> {
            // Disjoint slates [101, 102] vs [103, 104] -> overlap=0.0, spearman_rho=Null
            let dummy = df![
                "user_id" => &[1i32],
                "movie_id" => &[101i32],
                "rating" => &[5i32],
                "timestamp" => &[1i64],
            ]?;
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103, 104],
                vec![0, 1, 2, 2],
                vec![1],
                vec![0],
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
                false,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
                101,
                2,
            )?;
            let tmp = tempfile::tempdir()?;
            evaluate_rank_agreement(
                &ctx,
                &[1],
                &[101, 102],
                &[103, 104],
                2,
                "",
                "Disjoint",
                &tmp.path().join("summary"),
                &tmp.path().join("parquet"),
            )?;

            let pq = ParquetReader::new(File::open(
                tmp.path().join("parquet").join("rank_agreement_k_2.parquet"),
            )?)
            .finish()?;
            assert_eq!(pq.column("overlap_at_k")?.f64()?.get(0), Some(0.0));
            assert_eq!(
                pq.column("spearman_rho")?.f64()?.get(0),
                None,
                "fewer than 2 overlapping items must mask spearman_rho to Null"
            );
            Ok(())
        }

        #[test]
        fn test_diversity_single_user_cohort_avoids_false_homogenization_alert() -> AnyResult<()> {
            let dummy = df![
                "user_id" => &[1i32],
                "movie_id" => &[101i32],
                "rating" => &[5i32],
                "timestamp" => &[1i64],
            ]?;
            let ctx = build_minimal_eval_context(
                vec![101, 102, 103],
                vec![0, 1, 2],
                vec![1],
                vec![0],
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
                false,
                vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0],
                101,
                2,
            )?;
            let slate = SlateView {
                tag: "ranker_2".to_string(),
                top_k: 2,
                user_ids: vec![1],
                movie_ids: vec![101, 102],
            };
            let tmp = tempfile::tempdir()?;
            let block = evaluate_diversity(&ctx, &slate, tmp.path())?;
            let m = &block["metrics"];
            assert!((m["mean_jaccard_similarity_k_2_ranker_2"].as_f64().unwrap() - 0.0).abs() < 1e-9);
            assert!((m["jaccard_multiplier_vs_random_k_2_ranker_2"].as_f64().unwrap() - 0.0).abs() < 1e-9);
            assert!(
                block["automated_conclusions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|c| c.as_str().unwrap_or("").contains("INSUFFICIENT COHORT")),
                "1-user cohort must emit INSUFFICIENT COHORT instead of false homogenization alarm"
            );
            Ok(())
        }

        #[test]
        fn test_umap_and_tsne_projections_are_bit_deterministic() {
            let dim = 3usize;
            let mut u_raw = Vec::with_capacity(10 * dim);
            for i in 0..10 {
                let theta = (i as f32) * 0.63;
                u_raw.extend_from_slice(&[theta.cos(), theta.sin(), 0.2 * ((i % 3) as f32 - 1.0)]);
            }
            let unit_u = l2_normalize_rows(&u_raw, dim);

            let umap_a = fit_cosine_umap_2d(&unit_u, dim, 4, 20, 42);
            let umap_b = fit_cosine_umap_2d(&unit_u, dim, 4, 20, 42);
            assert_eq!(umap_a, umap_b, "Cosine UMAP must be bit-deterministic");

            let tsne_a = fit_cosine_tsne_2d(&unit_u, dim, 4.0, 20);
            let tsne_b = fit_cosine_tsne_2d(&unit_u, dim, 4.0, 20);
            assert_eq!(tsne_a, tsne_b, "Cosine t-SNE must be bit-deterministic");
        }

        #[test]
        fn test_embedding_diagnostic_suite_renders_all_8_pngs() -> AnyResult<()> {
            let dim = 3usize;
            let user_ids: Vec<i32> = (1..=12).collect();
            let movie_ids: Vec<i32> = (101..=112).collect();
            let mut u_raw = Vec::with_capacity(12 * dim);
            let mut m_raw = Vec::with_capacity(12 * dim);
            let mut u_tier_map = FxHashMap::default();
            let mut m_tier_map = FxHashMap::default();
            for i in 0..12 {
                let theta = (i as f32) * 0.52;
                u_raw.extend_from_slice(&[theta.cos(), theta.sin(), 0.25 * ((i % 3) as f32 - 1.0)]);
                m_raw.extend_from_slice(&[(theta + 0.1).cos(), (theta + 0.1).sin(), 0.2]);
                u_tier_map.insert(user_ids[i], (i % 3) as i32);
                m_tier_map.insert(movie_ids[i], (i % 3) as i32);
            }
            let unit_u = l2_normalize_rows(&u_raw, dim);
            let unit_m = l2_normalize_rows(&m_raw, dim);
            let cross = compute_cross_modality_geometry(&unit_u, &unit_m, dim);

            let tmp = tempfile::tempdir()?;
            let paths = render_embedding_diagnostic_suite(
                &user_ids,
                &unit_u,
                &movie_ids,
                &unit_m,
                dim,
                &u_tier_map,
                &m_tier_map,
                &cross,
                tmp.path(),
                "tower_embed",
                50,
            )?;

            assert_eq!(paths.len(), 8, "must emit exactly 8 diagnostic PNGs per active modality");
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
                let bytes = fs::read(&p)?;
                assert!(
                    bytes.starts_with(&[0x89, b'P', b'N', b'G']) && bytes.len() > 500,
                    "expected valid non-empty PNG at {:?}",
                    p
                );
            }
            Ok(())
        }

        #[test]
        fn test_cross_metric_analysis_and_master_rollups_match_consumer_json_nesting() -> AnyResult<()> {
            let tmp = tempfile::tempdir()?;
            let stratified = json!({
                "retrieval_ann_100": { "metrics": { "recall_at_100_mean": 0.50 } },
                "retrieval_ann_20":  { "metrics": { "recall_at_20_mean": 0.30, "ndcg_at_20_mean": 0.25 } },
                "ranker_20":         { "metrics": { "recall_at_20_mean": 0.35, "ndcg_at_20_mean": 0.32 } },
            });
            let coverage = json!({
                "ranker_20": { "metrics": { "gini_at_20_full_ranker_20": 0.62 } }
            });
            let emb_hub = json!({
                "ranker_20": { "metrics": { "hubness_skewness_k_20_ranker_20": 1.8 } }
            });
            let ctx_hub = json!({
                "metrics": { "ctx_exposure_mean_anisotropy_ranker_contextual_k_20": 0.45 },
                "automated_conclusions": ["HEALTHY GATv2 EXPRESSIVITY"]
            });
            let ra_12 = json!({
                "metrics": { "mean_overlap_at_20": 0.55 },
                "automated_conclusions": ["MODERATE CHURN"]
            });
            let csm = json!({
                "retrieval_ann_100": { "metrics": { "recall_at_100_mean": 0.45 } }
            });
            let csu = json!({
                "retrieval_ann_100": { "metrics": { "recall_at_100_mean": 0.38 } }
            });
            let hyper = json!({
                "twotower": { "metrics": { "uniformity_global_item": -2.8 } }
            });

            let cross = build_cross_metric_analysis(
                AnalysisType::Stage1Stage2,
                100,
                20,
                None,
                &stratified,
                &coverage,
                &emb_hub,
                Some(&ctx_hub),
                Some(&ra_12),
                None,
                None,
                &csm,
                &csu,
                &hyper,
                tmp.path(),
            )?;

            let meta = build_analysis_metadata(
                AnalysisType::Stage1Stage2,
                1,
                3,
                1,
                100,
                Some(20),
                None,
                None,
                100,
                None,
                vec![
                    "retrieval_ann_100".to_string(),
                    "retrieval_ann_20".to_string(),
                    "ranker_20".to_string(),
                ],
            );
            write_master_summary_rollups(
                tmp.path(),
                &meta,
                &json!({"automated_conclusions": ["DATA SHIFT OK"]}),
                &stratified,
                &coverage,
                &json!({}),
                &json!({}),
                &emb_hub,
                Some(&ctx_hub),
                Some(&ra_12),
                None,
                None,
                &csm,
                &csu,
                &json!({"cross_modality_geometry": {"modality_gap_l2": 0.5}}),
                None,
                &hyper,
                &cross,
            )?;

            let cm_loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(
                tmp.path().join("cross_metric_analysis.json"),
            )?))?;
            let cm_arr = cm_loaded["cross_metric_conclusions"].as_array().unwrap();
            assert!(cm_arr.len() >= 4, "expected >= 4 synthesized cross-metric conclusions");
            assert!(cm_arr
                .iter()
                .any(|v| v.as_str().unwrap_or("").contains("COLD-START MOVIES RETENTION (RESILIENT)")));
            assert!(cm_arr
                .iter()
                .any(|v| v.as_str().unwrap_or("").contains("COLD-START USERS RETENTION (STRONG DEMOGRAPHIC GENERALIZATION)")));

            let sc_loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(
                tmp.path().join("summary_conclusions.json"),
            )?))?;
            assert!(
                !sc_loaded["executive_summary"].as_array().unwrap().is_empty(),
                "summary_conclusions.json must expose non-empty executive_summary for compare_summary_dirs"
            );
            assert!(sc_loaded["by_suite"].is_object());

            let sm_loaded: JsonValue = serde_json::from_reader(BufReader::new(File::open(
                tmp.path().join("summary_metrics.json"),
            )?))?;
            assert!(sm_loaded["analysis_metadata"].is_object());
            assert!(sm_loaded["cross_metric_analysis"].is_object());
            Ok(())
        }

        #[test]
        fn test_format_output_location_banner_displays_resolved_summary_and_parquet_paths()
        -> AnyResult<()> {
            let tmp = tempfile::tempdir()?;
            let summary_dir = tmp.path().join("post_training_analysis_q01_r03_rr01");
            let parquet_dir = tmp.path().join("parquet_metrics_q01_r03_rr01");
            fs::create_dir_all(&summary_dir)?;
            fs::create_dir_all(&parquet_dir)?;

            let banner = format_output_location_banner(&summary_dir, &parquet_dir);

            let expected_summary = fs::canonicalize(&summary_dir)?;
            let expected_parquet = fs::canonicalize(&parquet_dir)?;
            assert!(
                banner.contains(&expected_summary.display().to_string()),
                "expected canonicalized summary_dir {:?} in banner, got:\n{}",
                expected_summary,
                banner
            );
            assert!(
                banner.contains(&expected_parquet.display().to_string()),
                "expected canonicalized parquet_dir {:?} in banner, got:\n{}",
                expected_parquet,
                banner
            );
            Ok(())
        }

        #[test]
        fn test_format_output_location_banner_falls_back_when_dirs_do_not_exist() {
            let missing_summary = PathBuf::from("nonexistent_dir/post_training_analysis_q01");
            let missing_parquet = PathBuf::from("nonexistent_dir/parquet_metrics_q01");

            let banner = format_output_location_banner(&missing_summary, &missing_parquet);

            assert!(
                banner.contains("nonexistent_dir/post_training_analysis_q01"),
                "expected fallback summary_dir in banner, got:\n{}",
                banner
            );
            assert!(
                banner.contains("nonexistent_dir/parquet_metrics_q01"),
                "expected fallback parquet_dir in banner, got:\n{}",
                banner
            );
        }
    }
}

