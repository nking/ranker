//! ============================================================================
//! Post-Training Evaluation & Diagnostic Suite (`post_training_analysis.rs`)
//! ============================================================================
//!
//! # Usage
//! # Fast hermetic unit tests (debug cache, matches verify_eval_suite.sh)
//! cd inference_src
//! cargo test -p inference_engine --test post_training_analysis unit_tests -- --nocapture
//!
//! # Full real-data post-training analysis (release mode; caches in inference_src/target/release)
//! cd inference_src
//! cargo test -p inference_engine --release --test post_training_analysis -- --ignored --nocapture --test-threads=1
//!
//! # List or run a single ignored real-data entrypoint
//! cargo test -p inference_engine --test post_training_analysis -- --list --ignored
//! cargo test -p inference_engine --release --test post_training_analysis <test_fn_name> -- --exact --ignored --nocapture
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
//!   - Pure offline metric calculators accept `&EvalDataContext` (DataFrames +
//!     catalog embeddings, zero gRPC clients), enabling fast synthetic unit tests
//!     without running TFS/Triton servers:
//!         `cargo test --test post_training_analysis unit_tests`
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
//!
//!  USAGE:
//!    Full TestHarness run only:
//!        cargo test --release --test post_training_analysis post_training_analysis::test_analysis -- --exact --nocapture
//!        uses the q_ver, r_ver, rr_ver, analysis_type, and reranker_batch_size settings at the
//!        top of TestHarness::new() and writes to bin/post_training_analysis_<suffix>/
//!        and bin/parquet_metrics_<suffix>/
//!
//!    Fast synthetic unit tests only (no TFS/Triton servers required):
//!        cargo test --test post_training_analysis unit_tests -- --nocapture
//!
//!     Both together:
//!         cargo test --release --test post_training_analysis -- --nocapture
//!
//! =============================================================================

use std::path::PathBuf;
use std::{fs, io};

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

/// Pure-data evaluation context decoupled from live gRPC/Orchestrator clients.
/// Allows every offline metric, shift, hubness, and geometry calculator to be
/// unit-tested directly against synthetic in-memory DataFrames and embeddings.
#[derive(Clone)]
struct EvalDataContext {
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
    movie_catalog_embs: Vec<f32>,
    movie_id_offset_to_0: usize,
    tower_embed_len: usize,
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
    /// (`"smoothquant_w8a8"` -> 250, `"fp32"` -> 1000, `"awq_w4a16"` -> all users).`awq_w4a16` / `awq` / `int4`: mixed-precision FP16 graph -> 4-bit MatMulNBits (true W4A16)
    /// `smoothquant_w8a8` / `smoothquant` / `int8` /
    /// `awq_w4a16` / `awq` / `int4`: mixed-precision FP16 graph -> 4-bit MatMulNBits (true W4A16)
    reranker_max_users_override: Option<usize>,
    /// Optional explicit cap on users evaluated through Stage-3 reranker for cold-start movie simulation.
    reranker_cold_start_max_users_override: Option<usize>,
    /// Micro-batch size for Stage-3 reranker calls during analysis.
    reranker_batch_size: usize,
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
        let reranker_batch_size: usize = 2;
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

        let user_parquet = config.user_db_path.to_string_lossy().replace("bin", "parquet");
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
            reranker_batch_size,
        }
    }

    /// Extracts a pure-data `EvalDataContext` snapshot (cloning the movie catalog
    /// embedding buffer once) so all offline metric calculators run without touching
    /// live gRPC clients and can be unit-tested independently.
    fn to_eval_data_context(&self) -> EvalDataContext {
        let (movie_catalog_embs, movie_id_offset_to_0) =
            self.orchestrator._get_movies_embedding_catalog();
        EvalDataContext {
            train_history_df: self.train_history_df.clone(),
            pos_train_df: self.pos_train_df.clone(),
            full_train_df: self.full_train_df.clone(),
            pos_val_df: self.pos_val_df.clone(),
            full_val_df: self.full_val_df.clone(),
            pos_test_df: self.pos_test_df.clone(),
            full_test_df: self.full_test_df.clone(),
            has_full_test_split: self.has_full_test_split,
            movie_tiers_df: self.movie_tiers_df.clone(),
            user_tiers_df: self.user_tiers_df.clone(),
            movie_catalog_embs,
            movie_id_offset_to_0,
            tower_embed_len: self.tower_embed_len,
        }
    }

    fn output_dir_suffix(&self) -> String {
        match self.analysis_type {
            AnalysisType::Stage1 => format!("q{:02}", self.query_version_num),
            AnalysisType::Stage1Stage2 => {
                format!("q{:02}_r{:02}", self.query_version_num, self.ranker_version_num)
            }
            AnalysisType::Stage1Stage2Stage3 => format!(
                "q{:02}_r{:02}_rr{:02}",
                self.query_version_num, self.ranker_version_num, self.reranker_version_num
            ),
        }
    }
}

fn recreate_directory(dir_path: &str) -> io::Result<()> {
    match fs::remove_dir_all(dir_path) {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    fs::create_dir_all(dir_path)?;
    Ok(())
}

#[allow(dead_code)]
fn print_lazyframe_columns(lf: &mut LazyFrame) -> PolarsResult<()> {
    let schema = lf.collect_schema()?;
    let column_names: Vec<_> = schema.iter_names().collect();
    println!("\n\nLazyFrame Columns: {:?}", column_names);
    for name in schema.iter_names() {
        println!("- {}", name);
    }
    Ok(())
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

    /// Summary directional statistics on the unit hypersphere S^(d-1) quantifying
    /// how faithfully the L2-normalized centroid represents an entity's multi-context
    /// GATv2 embedding distribution.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct SphericalFidelitySummary {
        pub n_unique_entities: usize,
        pub n_multi_occurrence_entities: usize,
        pub mean_resultant_length_avg: f64,
        pub mean_resultant_length_p10: f64,
        pub spherical_variance_avg: f64,
        pub vmf_kappa_median: f64,
        pub mean_angle_deg_avg: f64,
        pub p90_angle_deg_avg: f64,
        pub robust_mad_angle_deg_avg: f64,
        pub pct_high_fidelity_r_ge_090: f64,
        pub pct_context_polysemous_r_lt_070: f64,
    }

    /// Cross-modality alignment and centroid separation diagnostics on the unit hypersphere S^(d-1)
    /// matching `retrieval_post_training_analysis.py::_create_umap_tsne_plots`.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct CrossModalityGeometrySummary {
        pub n_users: usize,
        pub n_movies: usize,
        /// Euclidean gap between raw mean unit centroids: ||u_bar - m_bar||_2
        pub modality_gap_l2: f64,
        /// Mean over users of max_m <u, m>
        pub user_top1_movie_sim: f64,
        /// Mean over users of average cosine similarity to their top-15 nearest movies
        pub user_top15_movie_sim: f64,
    }

    // =========================================================================
    // RUNTIME INVARIANT & JOIN-CARDINALITY ASSERTION HELPERS
    // =========================================================================

    fn assert_all_finite(metrics: &HashMap<String, f64>, context: &str) {
        for (k, &v) in metrics {
            assert!(
                v.is_finite(),
                "[Invariant Failed: {}] Non-finite metric '{}' = {}",
                context,
                k,
                v
            );
        }
    }

    fn assert_unit_interval(val: f64, name: &str, context: &str) {
        assert!(
            val.is_finite() && (-1e-9..=1.0 + 1e-9).contains(&val),
            "[Invariant Failed: {}] Expected '{}' in [0, 1], got {}",
            context,
            name,
            val
        );
    }

    fn assert_join_preserved_rows(expected: usize, actual: usize, context: &str) {
        assert_eq!(
            expected, actual,
            "[Join Cardinality Invariant Failed: {}] Row count changed across left_join (expected {}, got {}) — check for duplicate keys in tier/catalog tables",
            context, expected, actual
        );
    }

    fn assert_unique_key_column(df: &DataFrame, key_col: &str, context: &str) -> PolarsResult<()> {
        let n_rows = df.height();
        let n_uniq = df.column(key_col)?.n_unique()?;
        assert_eq!(
            n_rows, n_uniq,
            "[Key Uniqueness Invariant Failed: {}] Column '{}' has {} rows but only {} unique values",
            context, key_col, n_rows, n_uniq
        );
        Ok(())
    }

    // =========================================================================
    // SINGLE-PASS STAGE OUTPUT CONTAINERS
    // =========================================================================

    struct Stage1Output {
        user_ids: Vec<i32>,        // n_users
        timestamps: Vec<i64>,      // n_users
        user_embeddings: Vec<f32>, // n_users * tower_embed_len
        ann_full_ids: Vec<i32>,    // n_users * num_candidates (e.g. 100)
        ann_rank_k_ids: Vec<i32>,  // n_users * ranker_top_k (e.g. 20)
        num_candidates: usize,
        ranker_top_k: usize,
    }

    struct Stage2Output {
        movie_ids: Vec<i32>,  // n_users * ranker_top_k (sorted descending by score)
        scores: Vec<f32>,     // n_users * ranker_top_k
        user_reprs: Vec<f32>, // n_users * out_features
        cand_reprs: Vec<f32>, // n_users * ranker_top_k * out_features
        ranker_top_k: usize,
        out_features: usize,
    }

    struct Stage3Output {
        #[allow(dead_code)]
        selected_indices: Vec<usize>,
        user_ids: Vec<i32>,           // n_rr_users
        #[allow(dead_code)]
        timestamps: Vec<i64>,         // n_rr_users
        user_embeddings: Vec<f32>,    // n_rr_users * tower_embed_len
        ann_rr_k_ids: Vec<i32>,       // n_rr_users * reranker_top_k (apples-to-apples Stage-1 @rr_k)
        ranker_rr_k_ids: Vec<i32>,    // n_rr_users * reranker_top_k (apples-to-apples Stage-2 @rr_k)
        reranker_movie_ids: Vec<i32>, // n_rr_users * reranker_top_k
        #[allow(dead_code)]
        reranker_scores: Vec<f32>,    // n_rr_users * reranker_top_k
        reranked_indicators: Vec<i32>, // n_rr_users (1=reranked, 0=cold-start Stage-2 fallback)
        reranker_top_k: usize,
        quantize_mode: String,
        elapsed_secs: f64,
    }

    /// Describes one evaluated slate `(k, tag, user_ids, user_embeddings, movie_ids)` fed into
    /// each metric calculator.
    struct EvalSlate<'a> {
        k: usize,
        tag: String,
        user_ids: &'a [i32],
        user_embeddings: &'a [f32],
        movie_ids: &'a [i32],
    }

    // =========================================================================
    // QUANTIZE-MODE-AWARE DETERMINISTIC SUBSAMPLING HELPERS
    // =========================================================================

    /// Default warm-user cap for Stage-3 reranker evaluation based on `quantize_mode`.
    /// Keeps analysis runtime practical on CPU/GPU while maintaining statistical power.
    fn default_reranker_sample_cap(quantize_mode: &str) -> Option<usize> {
        match quantize_mode.trim().to_ascii_lowercase().as_str() {
            "smoothquant_w8a8" | "w8a8" => Some(250),
            "fp32" | "none" => Some(1_000),
            "awq_w4a16" | "int4" | "awq" => None, // Fast on GPU (~35 ms/q); evaluate all test users
            _ => Some(500),
        }
    }

    /// Default cold-start movie user cap for Stage-3 reranker evaluation based on `quantize_mode`.
    fn default_reranker_cold_start_cap(quantize_mode: &str) -> Option<usize> {
        match quantize_mode.trim().to_ascii_lowercase().as_str() {
            "smoothquant_w8a8" | "w8a8" => Some(150),
            "fp32" | "none" => Some(400),
            "awq_w4a16" | "int4" | "awq" => Some(1_000),
            _ => Some(300),
        }
    }

    /// Deterministic tier-stratified prefix subsampling of `user_ids`.
    /// Because indices within each tier are ordered by a fixed Knuth hash of `user_id`,
    /// taking any cap `N1 <= N2` guarantees `subset(N1) ⊆ subset(N2)` for paired comparisons!
    fn select_stratified_user_indices(
        user_ids: &[i32],
        user_tiers_df: &LazyFrame,
        max_users: Option<usize>,
    ) -> PolarsResult<Vec<usize>> {
        let n = user_ids.len();
        let Some(cap) = max_users else {
            return Ok((0..n).collect());
        };
        if cap == 0 || cap >= n {
            return Ok((0..n).collect());
        }

        let ids_df = df!("user_id" => user_ids)?.lazy();
        let aligned = ids_df
            .left_join(user_tiers_df.clone(), col("user_id"), col("user_id"))
            .with_columns([col("user_tier").cast(DataType::Int32).fill_null(lit(2i32))])
            .collect()?;
        let tiers_ca = aligned.column("user_tier")?.i32()?;

        let mut buckets: [Vec<(u64, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (idx, &uid) in user_ids.iter().enumerate() {
            let tier = tiers_ca.get(idx).unwrap_or(2).clamp(0, 2) as usize;
            let hash = ((uid as u64).wrapping_mul(2654435761u64)) % 1_000_000_007u64;
            buckets[tier].push((hash, idx));
        }

        for b in &mut buckets {
            b.sort_unstable_by_key(|&(h, idx)| (h, user_ids[idx]));
        }

        // Proportional allocation across non-empty tiers
        let mut take_counts = [0usize; 3];
        let mut allocated = 0usize;
        for t in 0..3 {
            if !buckets[t].is_empty() {
                let proportional = ((cap as f64) * (buckets[t].len() as f64) / (n as f64)).round() as usize;
                let count = proportional.max(1).min(buckets[t].len());
                take_counts[t] = count;
                allocated += count;
            }
        }

        // Adjust rounding delta deterministically
        while allocated > cap {
            if let Some(t) = (0..3).max_by_key(|&t| take_counts[t]) {
                if take_counts[t] > 1 {
                    take_counts[t] -= 1;
                    allocated -= 1;
                } else {
                    break;
                }
            }
        }
        while allocated < cap {
            let mut added = false;
            for t in 0..3 {
                if allocated < cap && take_counts[t] < buckets[t].len() {
                    take_counts[t] += 1;
                    allocated += 1;
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        let mut selected: Vec<usize> = Vec::with_capacity(allocated);
        for t in 0..3 {
            selected.extend(buckets[t].iter().take(take_counts[t]).map(|&(_, idx)| idx));
        }
        selected.sort_unstable();
        Ok(selected)
    }

    fn slice_per_user_i32(flat: &[i32], n_users: usize, src_k: usize, dst_k: usize) -> Vec<i32> {
        assert!(dst_k <= src_k);
        assert_eq!(flat.len(), n_users * src_k);
        let mut out = Vec::with_capacity(n_users * dst_k);
        for u in 0..n_users {
            let base = u * src_k;
            out.extend_from_slice(&flat[base..base + dst_k]);
        }
        out
    }

    fn gather_user_slices_i32(flat: &[i32], indices: &[usize], src_k: usize, dst_k: usize) -> Vec<i32> {
        assert!(dst_k <= src_k);
        let mut out = Vec::with_capacity(indices.len() * dst_k);
        for &u in indices {
            let base = u * src_k;
            out.extend_from_slice(&flat[base..base + dst_k]);
        }
        out
    }

    fn gather_user_slices_f32(flat: &[f32], indices: &[usize], stride: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(indices.len() * stride);
        for &u in indices {
            let base = u * stride;
            out.extend_from_slice(&flat[base..base + stride]);
        }
        out
    }

    // =========================================================================
    // SINGLE-PASS STAGE RUNNERS (STAGE 1, STAGE 2, STAGE 3)
    // =========================================================================

    async fn run_stage1_warm(
        harness: &TestHarness,
        user_ids: &[i32],
        timestamps: &[i64],
        num_candidates: usize,
        ranker_top_k: usize,
        reranker_top_k: Option<usize>,
    ) -> Result<Stage1Output, Box<dyn Error + Send + Sync>> {
        let n_users = user_ids.len();
        let ranker_ver_opt = harness.analysis_type.includes_stage2().then_some(harness.ranker_version_num);
        let reranker_ver_opt = harness.analysis_type.includes_stage3().then_some(harness.reranker_version_num);

        let tonic_request: Request<UsersRequest> = harness
            .orchestrator
            .get_users_request(
                user_ids,
                timestamps,
                Some(harness.query_version_num),
                ranker_ver_opt,
                reranker_ver_opt,
                Some(num_candidates as u32),
                Some(ranker_top_k as u32),
                reranker_top_k.map(|v| v as u32),
            )
            .await?;

        let mut users_request: UsersRequest = tonic_request.into_inner();
        users_request.k = Some(num_candidates as u32);
        users_request.n_users = n_users as u32;

        let ann_res: CandidatesResponse = harness
            .orchestrator
            ._approx_nearest_neighbors(&users_request)
            .await?
            .into_inner();

        assert_eq!(ann_res.candidate_ids.len(), n_users * num_candidates);
        assert_eq!(ann_res.user_embeddings.len(), n_users * harness.tower_embed_len);

        let ann_rank_k_ids =
            slice_per_user_i32(&ann_res.candidate_ids, n_users, num_candidates, ranker_top_k);

        Ok(Stage1Output {
            user_ids: user_ids.to_vec(),
            timestamps: timestamps.to_vec(),
            user_embeddings: ann_res.user_embeddings,
            ann_full_ids: ann_res.candidate_ids,
            ann_rank_k_ids,
            num_candidates,
            ranker_top_k,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_stage2_batched(
        harness: &TestHarness,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        candidate_ids: &[i32],
        ranker_metadata: &RankerModelMetadata,
        ranker_top_k: usize,
        searcher: &Searcher,
        user_history: &UserHistory,
    ) -> Result<Stage2Output, Box<dyn Error + Send + Sync>> {
        let n_users = user_ids.len();
        let ranker_batch_size = ranker_metadata.batch_size;
        let num_candidates = ranker_metadata.num_candidates;
        let out_features = ranker_metadata.out_features;
        let embed_len = searcher.get_embed_len();

        assert_eq!(candidate_ids.len(), n_users * num_candidates);
        assert_eq!(user_embeddings.len(), n_users * embed_len);

        let labels = vec![1i32; ranker_batch_size.min(n_users) * num_candidates];

        let mut movie_ids = Vec::with_capacity(n_users * ranker_top_k);
        let mut scores = Vec::with_capacity(n_users * ranker_top_k);
        let mut user_reprs = Vec::with_capacity(n_users * out_features);
        let mut cand_reprs = Vec::with_capacity(n_users * ranker_top_k * out_features);

        for start in (0..n_users).step_by(ranker_batch_size) {
            let end = (start + ranker_batch_size).min(n_users);
            let n_users_i = end - start;

            let chunk_cands = &candidate_ids[start * num_candidates..end * num_candidates];
            let chunk_embs = &user_embeddings[start * embed_len..end * embed_len];
            let chunk_labels = &labels[..n_users_i * num_candidates];

            let (raw_scores, batch_user_reprs, raw_cand_reprs) = harness
                .orchestrator
                ._make_ranker_request_single_batch(
                    &user_ids[start..end],
                    &timestamps[start..end],
                    chunk_embs,
                    chunk_cands,
                    chunk_labels,
                    ranker_metadata,
                    harness.ranker_version_num,
                    searcher,
                    user_history,
                )
                .await
                .map_err(|e| {
                    eprintln!(
                        "\n[ERROR] Stage-2 ranker request failed for batch {}..{} (n_users={}): {:#?}",
                        start, end, n_users_i, e
                    );
                    e
                })?;

            let (top_ids, top_scores, top_cand_reprs) = get_top_k_desc_diagnostic(
                n_users_i,
                chunk_cands,
                &raw_scores,
                &raw_cand_reprs,
                num_candidates,
                ranker_top_k,
                out_features,
            );

            movie_ids.extend_from_slice(&top_ids);
            scores.extend_from_slice(&top_scores);
            user_reprs.extend_from_slice(&batch_user_reprs);
            cand_reprs.extend_from_slice(&top_cand_reprs);
        }

        assert_eq!(movie_ids.len(), n_users * ranker_top_k);
        assert_eq!(scores.len(), n_users * ranker_top_k);
        assert_eq!(user_reprs.len(), n_users * out_features);
        assert_eq!(cand_reprs.len(), n_users * ranker_top_k * out_features);

        Ok(Stage2Output {
            movie_ids,
            scores,
            user_reprs,
            cand_reprs,
            ranker_top_k,
            out_features,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_stage3_batched(
        harness: &TestHarness,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        ann_rank_k_ids: &[i32],
        stage2: &Stage2Output,
        reranker_metadata: &RerankerModelMetadata,
        user_tiers_df: &LazyFrame,
        max_users: Option<usize>,
        phantom_to_real_movie_map: Option<&FxHashMap<i32, i32>>,
        cohort_label: &str,
    ) -> Result<Stage3Output, Box<dyn Error + Send + Sync>> {
        let reranker_top_k = reranker_metadata.eval_top_k;
        let ranker_top_k = stage2.ranker_top_k;
        let out_features = stage2.out_features;
        let embed_len = harness.tower_embed_len;

        assert_eq!(
            ranker_top_k, reranker_metadata.num_candidates,
            "Stage-2 top_k ({ranker_top_k}) must equal reranker num_candidates ({})",
            reranker_metadata.num_candidates
        );

        let selected_indices = select_stratified_user_indices(user_ids, user_tiers_df, max_users)?;
        let n_sel = selected_indices.len();
        println!(
            "[Stage-3 {}]: Evaluating {} / {} users (quantize_mode='{}', batch_size={}, top_k={} -> {})...",
            cohort_label,
            n_sel,
            user_ids.len(),
            reranker_metadata.quantize_mode,
            harness.reranker_batch_size,
            ranker_top_k,
            reranker_top_k
        );

        let sel_user_ids: Vec<i32> = selected_indices.iter().map(|&i| user_ids[i]).collect();
        let sel_timestamps: Vec<i64> = selected_indices.iter().map(|&i| timestamps[i]).collect();
        let sel_user_embs = gather_user_slices_f32(user_embeddings, &selected_indices, embed_len);
        let sel_ann_rr_k_ids =
            gather_user_slices_i32(ann_rank_k_ids, &selected_indices, ranker_top_k, reranker_top_k);
        let sel_ranker_rr_k_ids =
            gather_user_slices_i32(&stage2.movie_ids, &selected_indices, ranker_top_k, reranker_top_k);

        let sel_s2_movie_ids =
            gather_user_slices_i32(&stage2.movie_ids, &selected_indices, ranker_top_k, ranker_top_k);
        let sel_s2_scores =
            gather_user_slices_f32(&stage2.scores, &selected_indices, ranker_top_k);
        let sel_s2_user_reprs =
            gather_user_slices_f32(&stage2.user_reprs, &selected_indices, out_features);
        let sel_s2_cand_reprs =
            gather_user_slices_f32(&stage2.cand_reprs, &selected_indices, ranker_top_k * out_features);

        let mut reranker_movie_ids = Vec::with_capacity(n_sel * reranker_top_k);
        let mut reranker_scores = Vec::with_capacity(n_sel * reranker_top_k);
        let mut reranked_indicators = Vec::with_capacity(n_sel);

        let t0 = Instant::now();
        let batch_size = harness.reranker_batch_size.max(1);

        for start in (0..n_sel).step_by(batch_size) {
            let end = (start + batch_size).min(n_sel);
            let n_b = end - start;

            let raw_cand_slice = &sel_s2_movie_ids[start * ranker_top_k..end * ranker_top_k];

            // For cold-start movie simulation: temporarily substitute phantom_id -> real_movie_id
            // when the real_movie_id is not already present in that user's 20-slate so
            // MovieCatalog renders the new movie's real title/genres while using its cold-start
            // GATv2 embedding; then map returned IDs back to phantom_id for exact ground-truth scoring.
            let (prompt_cand_ids, reverse_maps): (Vec<i32>, Vec<FxHashMap<i32, i32>>) =
                if let Some(p2r) = phantom_to_real_movie_map {
                    let mut mapped = Vec::with_capacity(raw_cand_slice.len());
                    let mut rev_per_user = Vec::with_capacity(n_b);
                    for u in 0..n_b {
                        let row = &raw_cand_slice[u * ranker_top_k..(u + 1) * ranker_top_k];
                        let row_set: HashSet<i32> = row.iter().copied().collect();
                        let mut rev = FxHashMap::default();
                        for &cid in row {
                            if let Some(&real_id) = p2r.get(&cid) {
                                if !row_set.contains(&real_id) && !rev.contains_key(&real_id) {
                                    mapped.push(real_id);
                                    rev.insert(real_id, cid);
                                } else {
                                    mapped.push(cid);
                                }
                            } else {
                                mapped.push(cid);
                            }
                        }
                        rev_per_user.push(rev);
                    }
                    (mapped, rev_per_user)
                } else {
                    (raw_cand_slice.to_vec(), Vec::new())
                };

            let resp: RerankerResponse = harness
                .orchestrator
                ._make_reranker_request_single_batch(
                    &sel_user_ids[start..end],
                    &sel_timestamps[start..end],
                    &prompt_cand_ids,
                    &sel_s2_scores[start * ranker_top_k..end * ranker_top_k],
                    &sel_s2_user_reprs[start * out_features..end * out_features],
                    &sel_s2_cand_reprs
                        [start * ranker_top_k * out_features..end * ranker_top_k * out_features],
                    ranker_top_k,
                    Some(reranker_top_k),
                    Some(harness.reranker_version_num),
                )
                .await?
                .into_inner();

            if !reverse_maps.is_empty() {
                for u in 0..n_b {
                    let rev = &reverse_maps[u];
                    for &mid in &resp.movie_ids[u * reranker_top_k..(u + 1) * reranker_top_k] {
                        reranker_movie_ids.push(*rev.get(&mid).unwrap_or(&mid));
                    }
                }
            } else {
                reranker_movie_ids.extend_from_slice(&resp.movie_ids);
            }
            reranker_scores.extend_from_slice(&resp.scores);
            reranked_indicators.extend_from_slice(&resp.reranked_indicators);

            if (end % 100 == 0) || end == n_sel {
                let elapsed = t0.elapsed().as_secs_f64();
                let ms_per_q = (elapsed * 1000.0) / (end.max(1) as f64);
                println!(
                    "  [Stage-3 {}] {}/{} users ({:.1}%) | {:.1} ms/user",
                    cohort_label,
                    end,
                    n_sel,
                    (end as f64) * 100.0 / (n_sel.max(1) as f64),
                    ms_per_q
                );
            }
        }

        let elapsed_secs = t0.elapsed().as_secs_f64();
        assert_eq!(reranker_movie_ids.len(), n_sel * reranker_top_k);
        assert_eq!(reranker_scores.len(), n_sel * reranker_top_k);
        assert_eq!(reranked_indicators.len(), n_sel);

        Ok(Stage3Output {
            selected_indices,
            user_ids: sel_user_ids,
            timestamps: sel_timestamps,
            user_embeddings: sel_user_embs,
            ann_rr_k_ids: sel_ann_rr_k_ids,
            ranker_rr_k_ids: sel_ranker_rr_k_ids,
            reranker_movie_ids,
            reranker_scores,
            reranked_indicators,
            reranker_top_k,
            quantize_mode: reranker_metadata.quantize_mode.clone(),
            elapsed_secs,
        })
    }

    // =========================================================================
    // MAIN TEST ENTRYPOINT
    // =========================================================================

    #[tokio::test(flavor = "multi_thread")]
    pub async fn test_analysis() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let harness = TestHarness::new().await;

        let output_base_dir = get_bin_dir().unwrap().to_string_lossy().into_owned();
        let suffix = harness.output_dir_suffix();
        let summary_output_dir = format!(
            "{}/post_training_analysis_{}",
            output_base_dir.trim_end_matches('/'),
            suffix
        );
        recreate_directory(&summary_output_dir)?;

        let parquet_output_dir = format!(
            "{}/parquet_metrics_{}",
            output_base_dir.trim_end_matches('/'),
            suffix
        );
        recreate_directory(&parquet_output_dir)?;

        calc_metrics_at_k(&harness, &summary_output_dir, &parquet_output_dir).await?;

        println!(
            "Analysis ({:?}) complete. Wrote to:\n  {}\n  {}",
            harness.analysis_type, &summary_output_dir, &parquet_output_dir
        );

        Ok(())
    }

    async fn calc_metrics_at_k(
        harness: &TestHarness,
        summary_output_dir: &str,
        parquet_output_dir: &str,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let ranker_meta_choice = if harness.analysis_type.includes_stage2() {
            Some(VersionChoice::Version(harness.ranker_version_num))
        } else {
            None
        };
        let ranker_metadata = harness
            .orchestrator
            .get_or_fetch_ranker_metadata(ranker_meta_choice)
            .await
            .expect("Error fetching ranker metadata");

        let reranker_metadata: Option<Arc<RerankerModelMetadata>> =
            if harness.analysis_type.includes_stage3() {
                Some(
                    harness
                        .orchestrator
                        .get_or_fetch_reranker_metadata(Some(harness.reranker_version_num))
                        .await
                        .expect("Error fetching reranker metadata"),
                )
            } else {
                None
            };

        let num_candidates = ranker_metadata.num_candidates;
        // When Stage-3 is active, ensure Stage-2 outputs match `reranker_metadata.num_candidates`
        let ranker_top_k = reranker_metadata
            .as_ref()
            .map(|m| m.num_candidates)
            .unwrap_or(ranker_metadata.top_k);
        let reranker_top_k_opt = reranker_metadata.as_ref().map(|m| m.eval_top_k);

        let pos_test_movie_tiered = harness.pos_test_df.clone().left_join(
            harness.movie_tiers_df.clone(),
            col("movie_id"),
            col("movie_id"),
        );

        let user_gt_counts = pos_test_movie_tiered
            .group_by([col("user_id")])
            .agg([
                len().alias("total_positives"),
                col("movie_tier").eq(lit(0)).sum().alias("gt_pos_tier_0"),
                col("movie_tier").eq(lit(1)).sum().alias("gt_pos_tier_1"),
                col("movie_tier").eq(lit(2)).sum().alias("gt_pos_tier_2"),
            ]);

        let (user_ids, timestamps) = get_unique_user_and_first_timestamp(harness.pos_test_df.clone())
            .expect("Error fetching user_ids and first timestamps");

        // Sort deterministically by user_id so f32 reductions and subsampling are reproducible
        let mut user_ts_pairs: Vec<(i32, i64)> = user_ids.into_iter().zip(timestamps).collect();
        user_ts_pairs.sort_unstable_by_key(|&(uid, _)| uid);
        let (user_ids, timestamps): (Vec<i32>, Vec<i64>) = user_ts_pairs.into_iter().unzip();

        let n_users = user_ids.len();
        println!("test n_unique_users={}", n_users);

        // =====================================================================
        // SINGLE-PASS FORWARD EXECUTION FOR WARM TEST USERS
        // =====================================================================

        // 1. Stage-1 Retrieval (Query Tower + ANN) — ALWAYS executed
        let stage1 = run_stage1_warm(
            harness,
            &user_ids,
            &timestamps,
            num_candidates,
            ranker_top_k,
            reranker_top_k_opt,
        )
        .await?;

        // 2. Stage-2 Ranking (GATv2 Ranker) — executed once for Stage1Stage2 & Stage1Stage2Stage3
        let stage2: Option<Stage2Output> = if harness.analysis_type.includes_stage2() {
            let searcher = harness.orchestrator._get_searcher();
            let user_history = harness.orchestrator._get_user_history();
            Some(
                run_stage2_batched(
                    harness,
                    &stage1.user_ids,
                    &stage1.timestamps,
                    &stage1.user_embeddings,
                    &stage1.ann_full_ids,
                    &ranker_metadata,
                    ranker_top_k,
                    &searcher,
                    &user_history,
                )
                .await?,
            )
        } else {
            None
        };

        // 3. Stage-3 Reranking (Qwen2.5 Reranker) — executed once for Stage1Stage2Stage3
        let stage3: Option<Stage3Output> = if let (Some(s2), Some(rr_meta)) =
            (stage2.as_ref(), reranker_metadata.as_ref())
        {
            let cap = harness
                .reranker_max_users_override
                .or_else(|| default_reranker_sample_cap(&rr_meta.quantize_mode));
            Some(
                run_stage3_batched(
                    harness,
                    &stage1.user_ids,
                    &stage1.timestamps,
                    &stage1.user_embeddings,
                    &stage1.ann_rank_k_ids,
                    s2,
                    rr_meta,
                    &harness.user_tiers_df,
                    cap,
                    None,
                    "warm",
                )
                .await?,
            )
        } else {
            None
        };

        // =====================================================================
        // BUILD EVALUATION SLATES FOR CURRENT ANALYSIS TYPE
        // =====================================================================
        let mut eval_slates: Vec<EvalSlate<'_>> = vec![
            EvalSlate {
                k: stage1.num_candidates,
                tag: format!("retrieval_ann_{}", stage1.num_candidates),
                user_ids: &stage1.user_ids,
                user_embeddings: &stage1.user_embeddings,
                movie_ids: &stage1.ann_full_ids,
            },
            EvalSlate {
                k: stage1.ranker_top_k,
                tag: format!("retrieval_ann_{}", stage1.ranker_top_k),
                user_ids: &stage1.user_ids,
                user_embeddings: &stage1.user_embeddings,
                movie_ids: &stage1.ann_rank_k_ids,
            },
        ];

        if let Some(s2) = stage2.as_ref() {
            eval_slates.push(EvalSlate {
                k: s2.ranker_top_k,
                tag: format!("ranker_{}", s2.ranker_top_k),
                user_ids: &stage1.user_ids,
                user_embeddings: &stage1.user_embeddings,
                movie_ids: &s2.movie_ids,
            });
        }

        if let Some(s3) = stage3.as_ref() {
            eval_slates.push(EvalSlate {
                k: s3.reranker_top_k,
                tag: format!("retrieval_ann_{}", s3.reranker_top_k),
                user_ids: &s3.user_ids,
                user_embeddings: &s3.user_embeddings,
                movie_ids: &s3.ann_rr_k_ids,
            });
            eval_slates.push(EvalSlate {
                k: s3.reranker_top_k,
                tag: format!("ranker_{}", s3.reranker_top_k),
                user_ids: &s3.user_ids,
                user_embeddings: &s3.user_embeddings,
                movie_ids: &s3.ranker_rr_k_ids,
            });
            eval_slates.push(EvalSlate {
                k: s3.reranker_top_k,
                tag: format!("reranker_{}", s3.reranker_top_k),
                user_ids: &s3.user_ids,
                user_embeddings: &s3.user_embeddings,
                movie_ids: &s3.reranker_movie_ids,
            });
        }

        // Write `analysis_metadata.json` so `compare_post_training_analysis.rs` knows the exact
        // AnalysisType, funnel cutoffs, quantization mode, and evaluated stage tags.
        let stage_tag_records: Vec<serde_json::Value> = eval_slates
            .iter()
            .map(|s| {
                serde_json::json!({
                    "tag": s.tag,
                    "k": s.k,
                    "n_users": s.user_ids.len(),
                })
            })
            .collect();

        let analysis_metadata = serde_json::json!({
            "analysis_type": harness.analysis_type.as_str(),
            "query_version_num": harness.query_version_num,
            "ranker_version_num": harness.analysis_type.includes_stage2().then_some(harness.ranker_version_num),
            "reranker_version_num": harness.analysis_type.includes_stage3().then_some(harness.reranker_version_num),
            "num_candidates": num_candidates,
            "ranker_top_k": ranker_top_k,
            "reranker_top_k": reranker_top_k_opt,
            "reranker_quantize_mode": stage3.as_ref().map(|s| s.quantize_mode.clone()),
            "n_users_total": n_users,
            "n_users_reranked_eval": stage3.as_ref().map(|s| s.user_ids.len()),
            "reranker_active_rate": stage3.as_ref().map(|s| {
                let active = s.reranked_indicators.iter().filter(|&&v| v == 1).count();
                (active as f64) / (s.reranked_indicators.len().max(1) as f64)
            }),
            "evaluated_slates": stage_tag_records,
        });
        let meta_path = Path::new(summary_output_dir).join("analysis_metadata.json");
        serde_json::to_writer_pretty(File::create(&meta_path)?, &analysis_metadata)?;
        println!("Wrote analysis metadata to {:?}", meta_path);

        // =====================================================================
        // COMPUTE ALL METRIC SUITES FROM CACHED FORWARD PASSES
        // =====================================================================
        let eval_ctx = harness.to_eval_data_context();
        let catalog_size = ranker_metadata.num_catalog_movies;

        let data_shifts = calc_data_shifts(&eval_ctx, summary_output_dir)?;

        let base_metrics = calc_and_write(
            &eval_ctx,
            catalog_size,
            &user_gt_counts,
            &eval_slates,
            parquet_output_dir,
            summary_output_dir,
            "stratified_metrics.json",
            "metrics",
            _metrics,
        )
        .await?;

        let coverage = calc_and_write(
            &eval_ctx,
            catalog_size,
            &user_gt_counts,
            &eval_slates,
            parquet_output_dir,
            summary_output_dir,
            "coverage.json",
            "coverage",
            _coverage_and_gini,
        )
        .await?;

        let pop_bias = calc_and_write(
            &eval_ctx,
            catalog_size,
            &user_gt_counts,
            &eval_slates,
            parquet_output_dir,
            summary_output_dir,
            "popularity_bias.json",
            "popularity_bias",
            _popularity_bias,
        )
        .await?;

        let diversity = calc_and_write(
            &eval_ctx,
            catalog_size,
            &user_gt_counts,
            &eval_slates,
            parquet_output_dir,
            summary_output_dir,
            "diversity_metrics.json",
            "diversity_metrics",
            _diversity_metrics,
        )
        .await?;

        let emb_hubness = calc_and_write(
            &eval_ctx,
            catalog_size,
            &user_gt_counts,
            &eval_slates,
            parquet_output_dir,
            summary_output_dir,
            "embedding_hubness.json",
            "embedding_hubness",
            _embedding_hubness,
        )
        .await?;

        // Stage-2 Contextual Hubness (reuses Stage2Output directly — zero extra RPCs!)
        let ctx_hubness: Option<serde_json::Value> = if let Some(s2) = stage2.as_ref() {
            Some(
                contextual_hubness(
                    &eval_ctx,
                    &stage1.user_ids,
                    s2,
                    parquet_output_dir,
                    summary_output_dir,
                )
                .await?,
            )
        } else {
            None
        };

        // Rank Agreement & Churn: Stage-1 vs Stage-2
        let rank_agreement_s1_s2: Option<serde_json::Value> = if let Some(s2) = stage2.as_ref() {
            Some(
                rank_agreement_and_churn(
                    ranker_top_k,
                    &stage1.user_ids,
                    &stage1.ann_rank_k_ids,
                    &s2.movie_ids,
                    "",
                    "Retriever",
                    "Ranker",
                    parquet_output_dir,
                    summary_output_dir,
                )
                .await?,
            )
        } else {
            None
        };

        // Rank Agreement & Churn: Stage-2 vs Stage-3 + Stage-3 Reranker Lift Diagnostics
        let rank_agreement_s2_s3: Option<serde_json::Value> = if let Some(s3) = stage3.as_ref() {
            Some(
                rank_agreement_and_churn(
                    s3.reranker_top_k,
                    &s3.user_ids,
                    &s3.ranker_rr_k_ids,
                    &s3.reranker_movie_ids,
                    "_reranker",
                    "Ranker",
                    "Reranker",
                    parquet_output_dir,
                    summary_output_dir,
                )
                .await?,
            )
        } else {
            None
        };

        let reranker_diagnostics: Option<serde_json::Value> = if let Some(s3) = stage3.as_ref() {
            Some(
                calc_reranker_diagnostics(
                    &eval_ctx,
                    s3,
                    &user_gt_counts,
                    parquet_output_dir,
                    summary_output_dir,
                )
                .await?,
            )
        } else {
            None
        };

        // Cold-Start Movie Simulation (runs up to harness.analysis_type depth in a single pass)
        let cold_start_movie_metrics = calc_cold_start_movie_metrics(
            harness,
            &ranker_metadata,
            reranker_metadata.as_deref(),
            num_candidates,
            ranker_top_k,
            &stage1.user_ids,
            &stage1.timestamps,
            &stage1.user_embeddings,
            parquet_output_dir,
            summary_output_dir,
        )
        .await?;

        // Cold-Start User Simulation (runs up to harness.analysis_type depth in a single pass)
        let cold_start_user_metrics = calc_cold_start_user_metrics(
            harness,
            &ranker_metadata,
            reranker_metadata.as_deref(),
            num_candidates,
            ranker_top_k,
            parquet_output_dir,
            summary_output_dir,
        )
        .await?;

        // Embedding Diagnostics (TwoTower UMAP/t-SNE + Uniformity/Alignment/k-NN Hubness;
        // plus GATv2 spherical fidelity, cross-modality gap & geometry in >= Stage2)
        let (embedding_diagnostics, hypersphere_geometry) = calc_embedding_diagnostics(
            harness,
            &eval_ctx,
            &stage1,
            &ranker_metadata,
            parquet_output_dir,
            summary_output_dir,
        ).await?;

        let cross_metrics_concl = cross_metric_analysis(
            harness.analysis_type,
            &base_metrics,
            &coverage,
            &pop_bias,
            &diversity,
            &emb_hubness,
            ctx_hubness.as_ref(),
            rank_agreement_s1_s2.as_ref(),
            rank_agreement_s2_s3.as_ref(),
            reranker_diagnostics.as_ref(),
            &cold_start_movie_metrics,
            &cold_start_user_metrics,
            num_candidates,
            ranker_top_k,
            reranker_top_k_opt,
            summary_output_dir,
        )
        .await?;

        write_master_summary_and_conclusions(
            harness.analysis_type,
            &analysis_metadata,
            &data_shifts,
            &base_metrics,
            &coverage,
            &pop_bias,
            &diversity,
            &emb_hubness,
            ctx_hubness.as_ref(),
            rank_agreement_s1_s2.as_ref(),
            rank_agreement_s2_s3.as_ref(),
            reranker_diagnostics.as_ref(),
            &cold_start_movie_metrics,
            &cold_start_user_metrics,
            &embedding_diagnostics,
            &hypersphere_geometry,
            &cross_metrics_concl,
            num_candidates,
            ranker_top_k,
            reranker_top_k_opt,
            summary_output_dir,
        )?;

        Ok(())
    }

    // =========================================================================
    // STAGE-3 RERANKER LIFT & COLD-START FALLBACK DIAGNOSTICS
    // =========================================================================

    async fn calc_reranker_diagnostics(
        ctx: &EvalDataContext,
        stage3: &Stage3Output,
        user_gt_counts: &LazyFrame,
        parquet_output_dir: &str,
        summary_output_dir: &str,
    ) -> Result<serde_json::Value, Box<dyn Error + Send + Sync>> {
        let k = stage3.reranker_top_k;
        let n_users = stage3.user_ids.len();

        // Build per-user ground truth movie set from `pos_test_df`
        let pos_df = ctx
            .pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;

        let mut user_pos_sets: FxHashMap<i32, HashSet<i32>> = FxHashMap::default();
        let p_uid = pos_df.column("user_id")?.i32()?;
        let p_mid = pos_df.column("movie_id")?.i32()?;
        for (u_opt, m_opt) in p_uid.iter().zip(p_mid.iter()) {
            if let (Some(u), Some(m)) = (u_opt, m_opt) {
                user_pos_sets.entry(u).or_default().insert(m);
            }
        }

        let gt_df = user_gt_counts
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("total_positives").cast(DataType::UInt32),
            ])
            .collect()?;
        let mut gt_counts_map: FxHashMap<i32, usize> = FxHashMap::default();
        for (u_opt, c_opt) in gt_df
            .column("user_id")?
            .i32()?
            .iter()
            .zip(gt_df.column("total_positives")?.u32()?.iter())
        {
            if let (Some(u), Some(c)) = (u_opt, c_opt) {
                gt_counts_map.insert(u, c as usize);
            }
        }

        let ids_df = df!("user_id" => &stage3.user_ids)?.lazy();
        let tiers_df = ids_df
            .left_join(ctx.user_tiers_df.clone(), col("user_id"), col("user_id"))
            .with_columns([col("user_tier").cast(DataType::Int32).fill_null(lit(2i32))])
            .collect()?;
        assert_join_preserved_rows(n_users, tiers_df.height(), "calc_reranker_diagnostics:user_tiers");
        let user_tiers: Vec<i32> = tiers_df
            .column("user_tier")?
            .i32()?
            .iter()
            .map(|o| o.unwrap_or(2))
            .collect();

        let idcg_cache = build_idcg_cache(k);
        let eval_slate_ndcg_mrr = |slate: &[i32], pos_set: &HashSet<i32>, total_pos: usize| -> (f64, f64) {
            if total_pos == 0 || pos_set.is_empty() {
                return (0.0, 0.0);
            }
            let mut dcg = 0.0;
            let mut mrr = 0.0;
            for (rank_0, &mid) in slate.iter().enumerate() {
                if pos_set.contains(&mid) {
                    let rank_1 = (rank_0 + 1) as f64;
                    dcg += 1.0 / (rank_1 + 1.0).log2();
                    if mrr == 0.0 {
                        mrr = 1.0 / rank_1;
                    }
                }
            }
            let idcg = idcg_cache[total_pos.min(k)];
            let ndcg = if idcg > 0.0 { dcg / idcg } else { 0.0 };
            (ndcg, mrr)
        };

        let mut s2_ndcgs = Vec::with_capacity(n_users);
        let mut rr_ndcgs = Vec::with_capacity(n_users);
        let mut ndcg_deltas = Vec::with_capacity(n_users);
        let mut s2_mrrs = Vec::with_capacity(n_users);
        let mut rr_mrrs = Vec::with_capacity(n_users);
        let mut mrr_deltas = Vec::with_capacity(n_users);
        let mut wins = Vec::with_capacity(n_users);
        let mut losses = Vec::with_capacity(n_users);

        let empty_set: HashSet<i32> = HashSet::new();
        for u in 0..n_users {
            let uid = stage3.user_ids[u];
            let pos_set = user_pos_sets.get(&uid).unwrap_or(&empty_set);
            let total_pos = *gt_counts_map.get(&uid).unwrap_or(&pos_set.len());

            let s2_slate = &stage3.ranker_rr_k_ids[u * k..(u + 1) * k];
            let rr_slate = &stage3.reranker_movie_ids[u * k..(u + 1) * k];

            let (s2_n, s2_m) = eval_slate_ndcg_mrr(s2_slate, pos_set, total_pos);
            let (rr_n, rr_m) = eval_slate_ndcg_mrr(rr_slate, pos_set, total_pos);
            let dn = rr_n - s2_n;
            let dm = rr_m - s2_m;

            s2_ndcgs.push(s2_n);
            rr_ndcgs.push(rr_n);
            ndcg_deltas.push(dn);
            s2_mrrs.push(s2_m);
            rr_mrrs.push(rr_m);
            mrr_deltas.push(dm);
            wins.push(if dn > 1e-9 { 1.0 } else { 0.0 });
            losses.push(if dn < -1e-9 { 1.0 } else { 0.0 });
        }

        let mut lift_df = df!(
            "user_id" => &stage3.user_ids,
            "user_tier" => &user_tiers,
            "reranked_indicator" => &stage3.reranked_indicators,
            "s2_ndcg" => &s2_ndcgs,
            "rr_ndcg" => &rr_ndcgs,
            "ndcg_delta" => &ndcg_deltas,
            "s2_mrr" => &s2_mrrs,
            "rr_mrr" => &rr_mrrs,
            "mrr_delta" => &mrr_deltas,
            "win" => &wins,
            "loss" => &losses,
        )?;

        let parquet_path = Path::new(parquet_output_dir).join(format!("reranker_lift_k_{}.parquet", k));
        let mut pfile = File::create(&parquet_path)?;
        ParquetWriter::new(&mut pfile).finish(&mut lift_df)?;

        let n_reranked = stage3.reranked_indicators.iter().filter(|&&v| v == 1).count();
        let n_fallback = n_users.saturating_sub(n_reranked);
        let fallback_rate = (n_fallback as f64) / (n_users.max(1) as f64);
        let ms_per_query = (stage3.elapsed_secs * 1000.0) / (n_users.max(1) as f64);

        let mean_of = |vals: &[f64], only_reranked: bool| -> f64 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for (i, &v) in vals.iter().enumerate() {
                if !only_reranked || stage3.reranked_indicators[i] == 1 {
                    sum += v;
                    cnt += 1;
                }
            }
            if cnt > 0 { sum / (cnt as f64) } else { 0.0 }
        };

        let all_win = mean_of(&wins, false);
        let all_loss = mean_of(&losses, false);
        let rr_only_win = mean_of(&wins, true);
        let rr_only_loss = mean_of(&losses, true);
        let rr_only_ndcg_delta = mean_of(&ndcg_deltas, true);
        let rr_only_mrr_delta = mean_of(&mrr_deltas, true);

        let mut metrics_map: HashMap<String, f64> = HashMap::new();
        metrics_map.insert("n_users_evaluated".to_string(), n_users as f64);
        metrics_map.insert("n_users_reranked".to_string(), n_reranked as f64);
        metrics_map.insert("n_users_cold_start_fallback".to_string(), n_fallback as f64);
        metrics_map.insert("cold_start_fallback_rate".to_string(), fallback_rate);
        metrics_map.insert("ms_per_query".to_string(), ms_per_query);
        metrics_map.insert(format!("all_s2_ndcg_at_{}", k), mean_of(&s2_ndcgs, false));
        metrics_map.insert(format!("all_rr_ndcg_at_{}", k), mean_of(&rr_ndcgs, false));
        metrics_map.insert(format!("all_ndcg_delta_at_{}", k), mean_of(&ndcg_deltas, false));
        metrics_map.insert(format!("all_mrr_delta_at_{}", k), mean_of(&mrr_deltas, false));
        metrics_map.insert("all_win_rate_vs_s2".to_string(), all_win);
        metrics_map.insert("all_loss_rate_vs_s2".to_string(), all_loss);
        metrics_map.insert("all_net_win_rate_vs_s2".to_string(), all_win - all_loss);
        metrics_map.insert(format!("reranked_only_s2_ndcg_at_{}", k), mean_of(&s2_ndcgs, true));
        metrics_map.insert(format!("reranked_only_rr_ndcg_at_{}", k), mean_of(&rr_ndcgs, true));
        metrics_map.insert(format!("reranked_only_ndcg_delta_at_{}", k), rr_only_ndcg_delta);
        metrics_map.insert(format!("reranked_only_mrr_delta_at_{}", k), rr_only_mrr_delta);
        metrics_map.insert("reranked_only_win_rate_vs_s2".to_string(), rr_only_win);
        metrics_map.insert("reranked_only_loss_rate_vs_s2".to_string(), rr_only_loss);
        metrics_map.insert("reranked_only_net_win_rate_vs_s2".to_string(), rr_only_win - rr_only_loss);

        let mut conclusions = Vec::new();
        conclusions.push(format!(
            "STAGE-3 SERVING TELEMETRY ({}, k={}): Evaluated {} users ({} reranked, {} cold-start Stage-2 fallbacks = {:.1}%) in {:.1}s ({:.1} ms/query).",
            stage3.quantize_mode, k, n_users, n_reranked, n_fallback, fallback_rate * 100.0, stage3.elapsed_secs, ms_per_query
        ));
        if rr_only_ndcg_delta > 0.002 {
            conclusions.push(format!(
                "POSITIVE RERANKER LIFT (Reranked-Only Cohort): Qwen2.5 improved NDCG@{} by {:+.4} and MRR@{} by {:+.4} over Stage-2 (Win={:.1}%, Loss={:.1}%, NetWin={:+.1}%).",
                k, rr_only_ndcg_delta, k, rr_only_mrr_delta, rr_only_win * 100.0, rr_only_loss * 100.0, (rr_only_win - rr_only_loss) * 100.0
            ));
        } else if rr_only_ndcg_delta < -0.002 {
            conclusions.push(format!(
                "RERANKER REGRESSION (Reranked-Only Cohort): Qwen2.5 degraded NDCG@{} by {:+.4} and MRR@{} by {:+.4} vs Stage-2 (Win={:.1}%, Loss={:.1}%, NetWin={:+.1}%).",
                k, rr_only_ndcg_delta, k, rr_only_mrr_delta, rr_only_win * 100.0, rr_only_loss * 100.0, (rr_only_win - rr_only_loss) * 100.0
            ));
        } else {
            conclusions.push(format!(
                "NEUTRAL RERANKER LIFT (Reranked-Only Cohort): Qwen2.5 NDCG@{} delta is {:+.4} (Win={:.1}%, Loss={:.1}%).",
                k, rr_only_ndcg_delta, rr_only_win * 100.0, rr_only_loss * 100.0
            ));
        }

        assert_eq!(n_reranked + n_fallback, n_users);
        assert_unit_interval(fallback_rate, "cold_start_fallback_rate", "calc_reranker_diagnostics");
        assert_all_finite(&metrics_map, "calc_reranker_diagnostics");

        let payload = serde_json::json!({
            "quantize_mode": stage3.quantize_mode,
            "metrics": metrics_map,
            "automated_conclusions": conclusions,
        });
        let out_path = Path::new(summary_output_dir).join("reranker_diagnostics.json");
        serde_json::to_writer_pretty(File::create(&out_path)?, &payload)?;
        println!("Wrote reranker diagnostics to {:?}", out_path);

        Ok(payload)
    }

    // =========================================================================
    // COLD-START MOVIE SIMULATION (STAGE-1 / STAGE-2 / STAGE-3 AWARE)
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    async fn calc_cold_start_movie_metrics(
        harness: &TestHarness,
        ranker_metadata: &Arc<RankerModelMetadata>,
        reranker_metadata: Option<&RerankerModelMetadata>,
        num_candidates: usize,
        ranker_top_k: usize,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        parquet_output_dir: &str,
        summary_output_dir: &str,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        let embed_len = harness.tower_embed_len;
        let candidate_model_version = Some(VersionChoice::Version(harness.query_version_num));

        // Copy original movie embeddings and append OOV=0 phantom cold-start embeddings
        let (original_movie_catalog, min_movie_id): (Vec<f32>, usize) =
            harness.orchestrator._get_movies_embedding_catalog();

        let num_catalog_movies = original_movie_catalog.len() / embed_len;
        let next_movie_id = min_movie_id + num_catalog_movies;
        let movie_oov_id = min_movie_id - 1;

        let (old_movie_ids, new_movie_ids, new_movie_embeddings) = get_cold_start_movies(
            harness,
            candidate_model_version,
            embed_len,
            next_movie_id as i32,
            movie_oov_id as i32,
        )
        .await
        .expect("Error while simulating cold-start movies");

        let mut new_movies_catalog: Vec<f32> =
            Vec::with_capacity(original_movie_catalog.len() + new_movie_embeddings.len());
        new_movies_catalog.extend_from_slice(&original_movie_catalog);
        new_movies_catalog.extend_from_slice(&new_movie_embeddings);

        let new_searcher: Searcher = Searcher::new_detached(
            &new_movies_catalog,
            embed_len,
            num_candidates,
            min_movie_id,
        )
        .expect("Error while constructing detached Searcher for cold-start movies");

        let n_users = user_ids.len();
        let user_history = harness.orchestrator._get_user_history();

        // Stage-1 ANN on cold-start catalog (reuses already-computed warm `user_embeddings`)
        let new_candidate_movie_ids: Vec<i32> = harness
            .orchestrator
            ._get_approx_nearest_neighbors(
                user_ids,
                timestamps,
                user_embeddings,
                &user_history,
                &new_searcher,
                num_candidates,
            )
            .await
            .expect("Error while making cold-start movie ANN search")
            .into_inner();
        assert_eq!(new_candidate_movie_ids.len(), n_users * num_candidates);

        let new_top_k_movie_ids =
            slice_per_user_i32(&new_candidate_movie_ids, n_users, num_candidates, ranker_top_k);

        // Stage-2 Ranker (single pass, only for >= Stage1Stage2)
        let cs_stage2: Option<Stage2Output> = if harness.analysis_type.includes_stage2() {
            Some(
                run_stage2_batched(
                    harness,
                    user_ids,
                    timestamps,
                    user_embeddings,
                    &new_candidate_movie_ids,
                    ranker_metadata,
                    ranker_top_k,
                    &new_searcher,
                    &user_history,
                )
                .await?,
            )
        } else {
            None
        };

        // Stage-3 Reranker (single pass, only for Stage1Stage2Stage3)
        let cs_stage3: Option<Stage3Output> =
            if let (Some(s2), Some(rr_meta)) = (cs_stage2.as_ref(), reranker_metadata) {
                let mut phantom_to_real: FxHashMap<i32, i32> =
                    FxHashMap::with_capacity_and_hasher(old_movie_ids.len(), Default::default());
                for (&old_id, &new_id) in old_movie_ids.iter().zip(new_movie_ids.iter()) {
                    phantom_to_real.insert(new_id, old_id);
                }
                let cap = harness
                    .reranker_cold_start_max_users_override
                    .or_else(|| default_reranker_cold_start_cap(&rr_meta.quantize_mode));
                Some(
                    run_stage3_batched(
                        harness,
                        user_ids,
                        timestamps,
                        user_embeddings,
                        &new_top_k_movie_ids,
                        s2,
                        rr_meta,
                        &harness.user_tiers_df,
                        cap,
                        Some(&phantom_to_real),
                        "cold_start_movies",
                    )
                    .await?,
                )
            } else {
                None
            };

        // Build updated movie_tiers_df and pos_test_df with phantom movie IDs
        let new_catalog_size = new_movies_catalog.len() / embed_len;
        let id_map_lf = df!(
            "old_movie_id" => &old_movie_ids,
            "new_movie_id" => &new_movie_ids,
        )?
        .lazy();

        let base_movie_tiers_lf = harness.movie_tiers_df.clone().select([
            col("movie_id").cast(DataType::Int32),
            col("movie_tier").cast(DataType::Int32),
        ]);

        let phantom_movie_tiers_lf = id_map_lf
            .clone()
            .inner_join(base_movie_tiers_lf.clone(), col("old_movie_id"), col("movie_id"))
            .select([col("new_movie_id").alias("movie_id"), col("movie_tier")]);

        let new_movie_tiers_df = concat(
            [base_movie_tiers_lf, phantom_movie_tiers_lf],
            UnionArgs::default(),
        )?;

        let new_pos_test_df = harness
            .pos_test_df
            .clone()
            .with_columns([col("movie_id").cast(DataType::Int32)])
            .left_join(id_map_lf, col("movie_id"), col("old_movie_id"))
            .with_columns([coalesce(&[col("new_movie_id"), col("movie_id")]).alias("movie_id")])
            .drop(by_name(["new_movie_id"], true, false));

        let new_pos_test_tiered = new_pos_test_df.clone().left_join(
            new_movie_tiers_df.clone(),
            col("movie_id"),
            col("movie_id"),
        );

        let user_gt_counts = new_pos_test_tiered
            .group_by([col("user_id")])
            .agg([
                len().alias("total_positives"),
                col("movie_tier").eq(lit(0)).sum().alias("gt_pos_tier_0"),
                col("movie_tier").eq(lit(1)).sum().alias("gt_pos_tier_1"),
                col("movie_tier").eq(lit(2)).sum().alias("gt_pos_tier_2"),
            ]);

        let mut agg_map = serde_json::Map::new();
        let mut eval_and_insert = |k: usize,
                                   tag: String,
                                   uids: &[i32],
                                   uembs: &[f32],
                                   mids: &[i32]|
         -> Result<(), Box<dyn Error + Send + Sync>> {
            let (res, concl) = _metrics0(
                k,
                new_catalog_size,
                &new_pos_test_df,
                &new_movie_tiers_df,
                &harness.user_tiers_df,
                &user_gt_counts,
                uids,
                uembs,
                mids,
                parquet_output_dir,
                summary_output_dir,
                &tag,
            )?;
            agg_map.insert(
                tag,
                serde_json::json!({
                    "metrics": res,
                    "automated_conclusions": concl,
                }),
            );
            Ok(())
        };

        eval_and_insert(
            num_candidates,
            format!("retrieval_ann_{}_cold_start_movies", num_candidates),
            user_ids,
            user_embeddings,
            &new_candidate_movie_ids,
        )?;
        eval_and_insert(
            ranker_top_k,
            format!("retrieval_ann_{}_cold_start_movies", ranker_top_k),
            user_ids,
            user_embeddings,
            &new_top_k_movie_ids,
        )?;

        if let Some(s2) = cs_stage2.as_ref() {
            eval_and_insert(
                s2.ranker_top_k,
                format!("ranker_{}_cold_start_movies", s2.ranker_top_k),
                user_ids,
                user_embeddings,
                &s2.movie_ids,
            )?;
        }

        if let Some(s3) = cs_stage3.as_ref() {
            eval_and_insert(
                s3.reranker_top_k,
                format!("ranker_{}_cold_start_movies", s3.reranker_top_k),
                &s3.user_ids,
                &s3.user_embeddings,
                &s3.ranker_rr_k_ids,
            )?;
            eval_and_insert(
                s3.reranker_top_k,
                format!("reranker_{}_cold_start_movies", s3.reranker_top_k),
                &s3.user_ids,
                &s3.user_embeddings,
                &s3.reranker_movie_ids,
            )?;
        }

        let agg_res = serde_json::Value::Object(agg_map);
        let output_file_path =
            Path::new(summary_output_dir).join("stratified_metrics_cold_start_movies.json");
        serde_json::to_writer_pretty(File::create(&output_file_path)?, &agg_res)?;
        println!("wrote to {:?}", output_file_path);

        Ok(agg_res)
    }

    async fn get_cold_start_movies(
        harness: &TestHarness,
        candidate_model_version: Option<VersionChoice>,
        _embed_len: usize,
        next_movie_id: i32,
        oov_movie_id: i32,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>), Box<dyn std::error::Error + Send + Sync>> {
        let num_per_tier: usize = 167; // 167 * 3 tiers = 501 total

        let pos_test_movie_tiered = harness.pos_test_df.clone().left_join(
            harness.movie_tiers_df.clone(),
            col("movie_id"),
            col("movie_id"),
        );

        let candidate_pool_df = pos_test_movie_tiered
            .group_by([col("movie_id").cast(DataType::Int32), col("movie_tier")])
            .agg([len().alias("test_interaction_count")])
            .filter(col("test_interaction_count").gt_eq(lit(5u32)))
            .with_columns([
                ((col("movie_id").cast(DataType::UInt64) * lit(2654435761u64))
                    % lit(1_000_000_007u64))
                .alias("_shuffle_key"),
            ])
            .sort(["_shuffle_key"], SortMultipleOptions::default())
            .group_by([col("movie_tier")])
            .head(Some(num_per_tier))
            .collect()?;

        let original_movie_ids: Vec<i32> = candidate_pool_df
            .column("movie_id")?
            .i32()?
            .into_no_null_iter()
            .collect();

        let n_sampled = original_movie_ids.len();
        let new_movie_ids: Vec<i32> = (next_movie_id..next_movie_id + (n_sampled as i32)).collect();

        let movie_db: MovieDb = MovieDb::new(harness.movies_path.clone()).unwrap();
        let movies_request_opt: Option<Request<MoviesRequest>> =
            movie_db.get_request(&original_movie_ids, candidate_model_version.clone());

        let request = movies_request_opt
            .ok_or_else(|| Status::invalid_argument("Error trying to form MoviesRequest"))?;

        let mut movies_request = request.into_inner();
        movies_request.movie_ids = vec![oov_movie_id; new_movie_ids.len()];

        let query_model_path = harness.orchestrator.get_query_models_path();
        let client =
            CandidateModelClient::new(harness.candidate_uri.clone(), query_model_path.to_string())
                .await;

        let new_embeddings: Vec<f32> = client
            .get_movies_embeddings(movies_request, candidate_model_version)
            .await
            .expect("Error trying to create movie embeddings with OOV 0 for movie_ids");

        Ok((original_movie_ids, new_movie_ids, new_embeddings))
    }

    // =========================================================================
    // COLD-START USER SIMULATION (STAGE-1 / STAGE-2 / STAGE-3 AWARE)
    // =========================================================================

    async fn get_cold_start_users(
        harness: &TestHarness,
        num_candidates: usize,
        ranker_top_k: usize,
        reranker_top_k: Option<usize>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<i64>, Vec<i32>, Vec<f32>), Box<dyn Error + Send + Sync>>
    {
        let num_per_tier: usize = 167; // 167 * 3 tiers = 501 total

        let pos_test_user_tiered = harness.pos_test_df.clone().left_join(
            harness.user_tiers_df.clone(),
            col("user_id"),
            col("user_id"),
        );

        let candidate_pool_df = pos_test_user_tiered
            .group_by([col("user_id").cast(DataType::Int32), col("user_tier")])
            .agg([
                len().alias("test_interaction_count"),
                col("timestamp")
                    .cast(DataType::Int64)
                    .min()
                    .alias("first_timestamp"),
            ])
            .filter(col("test_interaction_count").gt_eq(lit(5u32)))
            .with_columns([
                ((col("user_id").cast(DataType::UInt64) * lit(2654435761u64))
                    % lit(1_000_000_007u64))
                .alias("_shuffle_key"),
            ])
            .sort(["_shuffle_key"], SortMultipleOptions::default())
            .group_by([col("user_tier")])
            .head(Some(num_per_tier))
            .collect()?;

        let original_user_ids: Vec<i32> = candidate_pool_df
            .column("user_id")?
            .i32()?
            .into_no_null_iter()
            .collect();

        let first_timestamps: Vec<i64> = candidate_pool_df
            .column("first_timestamp")?
            .i64()?
            .into_no_null_iter()
            .collect();

        let n_sampled = original_user_ids.len();
        let id0 = (harness.num_catalog_users + 1) as i32;
        let new_user_ids: Vec<i32> = (id0..id0 + (n_sampled as i32)).collect();

        let ranker_ver_opt = harness.analysis_type.includes_stage2().then_some(harness.ranker_version_num);
        let reranker_ver_opt = harness.analysis_type.includes_stage3().then_some(harness.reranker_version_num);

        let request: Request<UsersRequest> = harness
            .orchestrator
            .get_users_request(
                &original_user_ids,
                &first_timestamps,
                Some(harness.query_version_num),
                ranker_ver_opt,
                reranker_ver_opt,
                Some(num_candidates as u32),
                Some(ranker_top_k as u32),
                reranker_top_k.map(|v| v as u32),
            )
            .await
            .expect("Error trying to form UsersRequest for cold-start users");

        let mut users_request: UsersRequest = request.into_inner();
        users_request.user_ids = vec![0; new_user_ids.len()];
        users_request.k = Some(num_candidates as u32);
        users_request.n_users = n_sampled as u32;

        let searcher = harness.orchestrator._get_searcher();
        let ann: CandidatesResponse = harness
            .orchestrator
            ._approx_nearest_neighbors_impl(
                &users_request,
                Some(&original_user_ids),
                &harness.orchestrator._get_user_history(),
                &searcher,
            )
            .await
            .expect("Error during cold-start user Query + ANN search")
            .into_inner();

        debug_assert_eq!(n_sampled, original_user_ids.len());
        debug_assert_eq!(n_sampled, new_user_ids.len());
        debug_assert_eq!(n_sampled * num_candidates, ann.candidate_ids.len());
        debug_assert_eq!(n_sampled * harness.tower_embed_len, ann.user_embeddings.len());

        Ok((
            original_user_ids,
            new_user_ids,
            first_timestamps,
            ann.candidate_ids,
            ann.user_embeddings,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    async fn calc_cold_start_user_metrics(
        harness: &TestHarness,
        ranker_metadata: &Arc<RankerModelMetadata>,
        reranker_metadata: Option<&RerankerModelMetadata>,
        num_candidates: usize,
        ranker_top_k: usize,
        parquet_output_dir: &str,
        summary_output_dir: &str,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        let embed_len = harness.tower_embed_len;
        let reranker_top_k_opt = reranker_metadata.map(|m| m.eval_top_k);

        let (
            original_user_ids,
            new_user_ids,
            new_timestamps,
            new_candidate_ids,
            new_user_embeddings,
        ) = get_cold_start_users(harness, num_candidates, ranker_top_k, reranker_top_k_opt)
            .await
            .expect("Error while simulating cold-start users");

        let n_cold_users = new_user_ids.len();
        assert_eq!(new_candidate_ids.len(), n_cold_users * num_candidates);
        assert_eq!(new_user_embeddings.len(), n_cold_users * embed_len);

        let new_top_k_movie_ids =
            slice_per_user_i32(&new_candidate_ids, n_cold_users, num_candidates, ranker_top_k);

        // Stage-2 Ranker (single pass, only for >= Stage1Stage2)
        let cs_stage2: Option<Stage2Output> = if harness.analysis_type.includes_stage2() {
            let user_history = harness.orchestrator._get_user_history();
            let searcher = harness.orchestrator._get_searcher();
            Some(
                run_stage2_batched(
                    harness,
                    &new_user_ids,
                    &new_timestamps,
                    &new_user_embeddings,
                    &new_candidate_ids,
                    ranker_metadata,
                    ranker_top_k,
                    &searcher,
                    &user_history,
                )
                .await?,
            )
        } else {
            None
        };

        // Build phantom user_tiers_df and pos_test_df before Stage-3 so stratification works cleanly
        let user_id_map_lf = df!(
            "old_user_id" => &original_user_ids,
            "new_user_id" => &new_user_ids,
        )?
        .lazy();

        let base_user_tiers_lf = harness.user_tiers_df.clone().select([
            col("user_id").cast(DataType::Int32),
            col("user_tier").cast(DataType::Int32),
        ]);

        let phantom_user_tiers_lf = user_id_map_lf
            .clone()
            .inner_join(base_user_tiers_lf.clone(), col("old_user_id"), col("user_id"))
            .select([col("new_user_id").alias("user_id"), col("user_tier")]);

        let new_user_tiers_df = concat(
            [base_user_tiers_lf, phantom_user_tiers_lf],
            UnionArgs::default(),
        )?;

        // Stage-3 Reranker (for cold-start users with empty watch history, Orchestrator takes the
        // zero-latency cold-start fallback path with `reranked_indicator == 0` for every user).
        let cs_stage3: Option<Stage3Output> =
            if let (Some(s2), Some(rr_meta)) = (cs_stage2.as_ref(), reranker_metadata) {
                let s3 = run_stage3_batched(
                    harness,
                    &new_user_ids,
                    &new_timestamps,
                    &new_user_embeddings,
                    &new_top_k_movie_ids,
                    s2,
                    rr_meta,
                    &new_user_tiers_df,
                    None, // Instant fallback (empty history); evaluate all ~501 cold-start users
                    None,
                    "cold_start_users",
                )
                .await?;
                debug_assert!(
                    s3.reranked_indicators.iter().all(|&ind| ind == 0),
                    "Expected all cold-start users (empty history) to have reranked_indicator == 0"
                );
                Some(s3)
            } else {
                None
            };

        let new_pos_test_df = harness
            .pos_test_df
            .clone()
            .with_columns([col("user_id").cast(DataType::Int32)])
            .left_join(user_id_map_lf, col("user_id"), col("old_user_id"))
            .with_columns([coalesce(&[col("new_user_id"), col("user_id")]).alias("user_id")])
            .drop(by_name(["new_user_id"], true, false));

        let new_pos_test_tiered = new_pos_test_df.clone().left_join(
            harness.movie_tiers_df.clone(),
            col("movie_id"),
            col("movie_id"),
        );

        let user_gt_counts = new_pos_test_tiered
            .group_by([col("user_id")])
            .agg([
                len().alias("total_positives"),
                col("movie_tier").eq(lit(0)).sum().alias("gt_pos_tier_0"),
                col("movie_tier").eq(lit(1)).sum().alias("gt_pos_tier_1"),
                col("movie_tier").eq(lit(2)).sum().alias("gt_pos_tier_2"),
            ]);

        let catalog_size = harness.num_catalog_movies;
        let mut agg_map = serde_json::Map::new();
        let mut eval_and_insert = |k: usize,
                                   tag: String,
                                   uids: &[i32],
                                   uembs: &[f32],
                                   mids: &[i32]|
         -> Result<(), Box<dyn Error + Send + Sync>> {
            let (res, concl) = _metrics0(
                k,
                catalog_size,
                &new_pos_test_df,
                &harness.movie_tiers_df,
                &new_user_tiers_df,
                &user_gt_counts,
                uids,
                uembs,
                mids,
                parquet_output_dir,
                summary_output_dir,
                &tag,
            )?;
            agg_map.insert(
                tag,
                serde_json::json!({
                    "metrics": res,
                    "automated_conclusions": concl,
                }),
            );
            Ok(())
        };

        eval_and_insert(
            num_candidates,
            format!("retrieval_ann_{}_cold_start_users", num_candidates),
            &new_user_ids,
            &new_user_embeddings,
            &new_candidate_ids,
        )?;
        eval_and_insert(
            ranker_top_k,
            format!("retrieval_ann_{}_cold_start_users", ranker_top_k),
            &new_user_ids,
            &new_user_embeddings,
            &new_top_k_movie_ids,
        )?;

        if let Some(s2) = cs_stage2.as_ref() {
            eval_and_insert(
                s2.ranker_top_k,
                format!("ranker_{}_cold_start_users", s2.ranker_top_k),
                &new_user_ids,
                &new_user_embeddings,
                &s2.movie_ids,
            )?;
        }

        if let Some(s3) = cs_stage3.as_ref() {
            eval_and_insert(
                s3.reranker_top_k,
                format!("ranker_{}_cold_start_users", s3.reranker_top_k),
                &s3.user_ids,
                &s3.user_embeddings,
                &s3.ranker_rr_k_ids,
            )?;
            eval_and_insert(
                s3.reranker_top_k,
                format!("reranker_{}_cold_start_users", s3.reranker_top_k),
                &s3.user_ids,
                &s3.user_embeddings,
                &s3.reranker_movie_ids,
            )?;
        }

        let agg_res = serde_json::Value::Object(agg_map);
        let output_file_path =
            Path::new(summary_output_dir).join("stratified_metrics_cold_start_users.json");
        serde_json::to_writer_pretty(File::create(&output_file_path)?, &agg_res)?;
        println!("wrote to {:?}", output_file_path);

        Ok(agg_res)
    }

    // =========================================================================
    // CONTEXTUAL HUBNESS (ZERO EXTRA RPCs — CONSUMES CACHED STAGE-2 OUTPUT)
    // =========================================================================

    async fn contextual_hubness(
        ctx: &EvalDataContext,
        user_ids: &[i32],
        stage2: &Stage2Output,
        parquet_output_dir: &str,
        summary_output_dir: &str,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        let n_users = user_ids.len();
        let eval_k = stage2.ranker_top_k;
        let out_features = stage2.out_features;
        assert!(eval_k > 0, "contextual_hubness requires eval_k > 0");
        assert_eq!(stage2.user_reprs.len(), out_features * n_users);
        assert_eq!(stage2.cand_reprs.len(), out_features * n_users * eval_k);
        assert_eq!(stage2.movie_ids.len(), n_users * eval_k);

        let tag = format!("ranker_contextual_k_{}", eval_k);
        let mut agg_res: HashMap<String, f64> = HashMap::new();
        let mut conclusions: Vec<String> = Vec::new();

        let mut similarities = Vec::with_capacity(n_users * eval_k);
        for u in 0..n_users {
            let u_start = u * out_features;
            let user_vec = &stage2.user_reprs[u_start..(u_start + out_features)];
            let cand_base = u * eval_k;
            for c in 0..eval_k {
                let c_start = (cand_base + c) * out_features;
                let cand_vec = &stage2.cand_reprs[c_start..(c_start + out_features)];
                similarities.push(cosine_similarity(user_vec, cand_vec) as f64);
            }
        }

        let repeated_users: Vec<i32> = user_ids
            .iter()
            .flat_map(|&u| std::iter::repeat(u).take(eval_k))
            .collect();

        let base_df = df!(
            "user_id" => repeated_users,
            "movie_id" => &stage2.movie_ids,
            "similarity_to_user" => similarities
        )?
        .lazy();

        // Item-Level Contextual Hubness
        let item_pop_lf = base_df.clone().group_by([col("movie_id")]).agg([
            len().alias("retrieval_count"),
            col("similarity_to_user").mean().alias("avg_sim_to_user"),
        ]);

        let mut full_item_df = ctx
            .movie_tiers_df
            .clone()
            .select([col("movie_id"), col("movie_tier")])
            .left_join(item_pop_lf, col("movie_id"), col("movie_id"))
            .with_columns([col("retrieval_count").fill_null(lit(0u32))])
            .collect()?;

        let item_parquet_path = Path::new(parquet_output_dir)
            .join(format!("contextual_hubness_item_stats_k_{}_{}.parquet", eval_k, tag));
        ParquetWriter::new(&mut File::create(&item_parquet_path)?).finish(&mut full_item_df)?;

        let counts_series = full_item_df.column("retrieval_count")?.cast(&DataType::Float64)?;
        let counts_ca = counts_series.f64()?;
        let sims_ca = full_item_df.column("avg_sim_to_user")?.f64()?;

        let (skewness, max_nk, mean_global_sim, pearson_r) =
            _calculate_hubness_stats(counts_ca, sims_ca);

        agg_res.insert(format!("ctx_hubness_skewness_{}", tag), skewness);
        agg_res.insert(format!("ctx_hubness_max_nk_{}", tag), max_nk);
        agg_res.insert(format!("ctx_hubness_mean_sim_{}", tag), mean_global_sim);
        agg_res.insert(format!("ctx_hubness_centroid_corr_{}", tag), pearson_r);

        // User-Level Contextual Exposure
        let mut user_hub_df = base_df
            .left_join(full_item_df.clone().lazy(), col("movie_id"), col("movie_id"))
            .group_by([col("user_id")])
            .agg([
                col("retrieval_count").cast(DataType::Float64).mean().alias("avg_slate_nk"),
                col("similarity_to_user").mean().alias("avg_slate_anisotropy"),
            ])
            .left_join(ctx.user_tiers_df.clone(), col("user_id"), col("user_id"))
            .collect()?;
        assert_join_preserved_rows(n_users, user_hub_df.height(), "contextual_hubness:user_hub_df");

        let user_parquet_path = Path::new(parquet_output_dir)
            .join(format!("contextual_hubness_user_stats_k_{}_{}.parquet", eval_k, tag));
        ParquetWriter::new(&mut File::create(&user_parquet_path)?).finish(&mut user_hub_df)?;

        let extract_mean = |df: &DataFrame, c: &str| -> f64 {
            df.column(c)
                .ok()
                .and_then(|col| col.cast(&DataType::Float64).ok())
                .and_then(|col| col.f64().ok().map(|ca| ca.mean().unwrap_or(0.0)))
                .unwrap_or(0.0)
        };

        agg_res.insert(format!("ctx_exposure_mean_nk_{}", tag), extract_mean(&user_hub_df, "avg_slate_nk"));
        agg_res.insert(
            format!("ctx_exposure_mean_anisotropy_{}", tag),
            extract_mean(&user_hub_df, "avg_slate_anisotropy"),
        );

        for t in 0..=2 {
            let mask = user_hub_df
                .column("user_tier")?
                .as_materialized_series()
                .i32()?
                .equal(t as i32);
            let tier_df = user_hub_df.filter(&mask)?;

            agg_res.insert(
                format!("ctx_exposure_mean_nk_user_tier_{}_{}", t, tag),
                extract_mean(&tier_df, "avg_slate_nk"),
            );
            agg_res.insert(
                format!("ctx_exposure_mean_anisotropy_user_tier_{}_{}", t, tag),
                extract_mean(&tier_df, "avg_slate_anisotropy"),
            );
        }

        if mean_global_sim > 0.90 {
            conclusions.push(format!(
                "SEVERE OVERSMOOTHING ({}): Global mean cosine similarity between users and recommended candidates is {:.2}.",
                tag, mean_global_sim
            ));
        } else if mean_global_sim > 0.70 {
            conclusions.push(format!(
                "MODERATE ANISOTROPY ({}): Representations exhibit high contextual similarity ({:.2}), maintaining moderate angular diversity.",
                tag, mean_global_sim
            ));
        } else {
            conclusions.push(format!(
                "HEALTHY EXPRESSIVITY ({}): Mean contextual similarity is {:.2}. GATv2 layers preserve geometric breadth between users and candidates.",
                tag, mean_global_sim
            ));
        }

        if pearson_r > 0.5 {
            conclusions.push(format!(
                "CONTEXTUAL HUBNESS ({}): Recommendation frequency strongly correlates with representation collapse (r={:.2}).",
                tag, pearson_r
            ));
        }

        let power_anisotropy = *agg_res
            .get(&format!("ctx_exposure_mean_anisotropy_user_tier_0_{}", tag))
            .unwrap_or(&0.0);
        let light_anisotropy = *agg_res
            .get(&format!("ctx_exposure_mean_anisotropy_user_tier_2_{}", tag))
            .unwrap_or(&0.0);

        if power_anisotropy > light_anisotropy + 0.05 {
            conclusions.push(format!(
                "COHORT COLLAPSE WARNING ({}): Power users (Tier 0 Anisotropy: {:.2}) experience higher oversmoothing than Light users (Tier 2: {:.2}).",
                tag, power_anisotropy, light_anisotropy
            ));
        }

        assert_all_finite(&agg_res, "contextual_hubness");

        let summary_payload = serde_json::json!({
            "metrics": agg_res,
            "automated_conclusions": conclusions
        });
        let summary_path =
            Path::new(summary_output_dir).join(format!("contextual_hubness_k_{}.json", eval_k));
        serde_json::to_writer_pretty(File::create(&summary_path)?, &summary_payload)?;
        println!("Wrote contextual hubness metrics to {:?}", summary_path);

        Ok(summary_payload)
    }

    // =========================================================================
    // DYNAMIC SLATE RUNNER (`calc_and_write`)
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    async fn calc_and_write(
        ctx: &EvalDataContext,
        catalog_size: usize,
        user_gt_counts: &LazyFrame,
        slates: &[EvalSlate<'_>],
        parquet_output_dir: &str,
        summary_output_dir: &str,
        output_json_file_name: &str,
        keyword: &str,
        metric_func: impl Fn(
            usize,
            usize,
            &EvalDataContext,
            &LazyFrame,
            &[i32],
            &[f32],
            &[i32],
            &str,
            &str,
            &str,
        ) -> PolarsResult<(HashMap<String, f64>, Vec<String>)>,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        let mut agg_map = serde_json::Map::new();

        for slate in slates {
            let (res, concl) = metric_func(
                slate.k,
                catalog_size,
                ctx,
                user_gt_counts,
                slate.user_ids,
                slate.user_embeddings,
                slate.movie_ids,
                parquet_output_dir,
                summary_output_dir,
                &slate.tag,
            )
            .map_err(|e| format!("{} failed for tag '{}': {}", keyword, slate.tag, e))?;

            agg_map.insert(
                slate.tag.clone(),
                serde_json::json!({
                    "metrics": res,
                    "automated_conclusions": concl,
                }),
            );
        }

        let agg_res = serde_json::Value::Object(agg_map);
        let output_file_path = Path::new(summary_output_dir).join(output_json_file_name);
        serde_json::to_writer_pretty(File::create(&output_file_path)?, &agg_res)?;
        println!("wrote to {:?}", output_file_path);

        Ok(agg_res)
    }


    // =========================================================================
    // DATA SHIFT ANALYSIS (ITEM 2 — PARITY WITH retrieval_post_training_analysis.py)
    // Evaluates P(X), P(Y=1|X), P(Y=1), P(X|Y=1) across train/val/test splits
    // using 1D Wasserstein / Earth Mover's Distance (EMD) over ordinal tiers [0, 1, 2].
    // =========================================================================

    #[inline]
    fn normalize_tier_counts(counts: [f64; 3]) -> [f64; 3] {
        let sum = counts[0] + counts[1] + counts[2];
        if sum > 0.0 {
            [counts[0] / sum, counts[1] / sum, counts[2] / sum]
        } else {
            [0.0, 0.0, 0.0]
        }
    }

    /// Normalized 1D Earth Mover's Distance (Wasserstein-1) between two 3-bin ordinal
    /// probability distributions, scaled to [0, 1] via max_emd = 2.0.
    #[inline]
    fn calc_earth_mover_distance_3(p: [f64; 3], q: [f64; 3]) -> f64 {
        let cdf_p = [p[0], p[0] + p[1], p[0] + p[1] + p[2]];
        let cdf_q = [q[0], q[0] + q[1], q[0] + q[1] + q[2]];
        let diff_sum = (cdf_p[0] - cdf_q[0]).abs()
            + (cdf_p[1] - cdf_q[1]).abs()
            + (cdf_p[2] - cdf_q[2]).abs();
        diff_sum / 2.0
    }

    fn count_by_tier_col(df: &DataFrame, tier_col: &str) -> PolarsResult<[u64; 3]> {
        let s = df.column(tier_col)?.cast(&DataType::Int32)?;
        let ca = s.i32()?;
        let mut counts = [0u64; 3];
        for t in 0..=2_i32 {
            counts[t as usize] = ca.equal(t).sum().unwrap_or(0) as u64;
        }
        Ok(counts)
    }

    fn calc_data_shifts(
        ctx: &EvalDataContext,
        summary_output_dir: &str,
    ) -> Result<serde_json::Value, Box<dyn Error + Send + Sync>> {
        let mut res = serde_json::Map::new();

        let movie_tiers_clean = ctx.movie_tiers_df.clone().select([
            col("movie_id").cast(DataType::Int32),
            col("movie_tier").cast(DataType::Int32),
        ]);
        let user_tiers_clean = ctx.user_tiers_df.clone().select([
            col("user_id").cast(DataType::Int32),
            col("user_tier").cast(DataType::Int32),
        ]);

        // Catalog baseline movie tier distribution + uniqueness invariants
        let cat_df = movie_tiers_clean.clone().collect()?;
        assert_unique_key_column(&cat_df, "movie_id", "calc_data_shifts:movie_tiers_df")?;
        let user_cat_df = user_tiers_clean.clone().collect()?;
        assert_unique_key_column(&user_cat_df, "user_id", "calc_data_shifts:user_tiers_df")?;
        let cat_counts = count_by_tier_col(&cat_df, "movie_tier")?;
        let cat_fracs = normalize_tier_counts([
            cat_counts[0] as f64,
            cat_counts[1] as f64,
            cat_counts[2] as f64,
        ]);
        for t in 0..3 {
            res.insert(
                format!("movie_tier_{}_catalog_counts", t),
                serde_json::json!(cat_counts[t]),
            );
        }
        res.insert(
            "movie_tier_catalog_distribution".to_string(),
            serde_json::json!(cat_fracs.to_vec()),
        );
        res.insert(
            "has_full_test_split".to_string(),
            serde_json::json!(ctx.has_full_test_split),
        );

        let mut p_x_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut p_y_given_x_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut p_y_map: HashMap<&str, f64> = HashMap::new();
        let mut movie_dist_map: HashMap<&str, [f64; 3]> = HashMap::new();
        let mut user_dist_map: HashMap<&str, [f64; 3]> = HashMap::new();
        movie_dist_map.insert("catalog", cat_fracs);

        let splits: [(&str, &LazyFrame, &LazyFrame); 3] = [
            ("train", &ctx.full_train_df, &ctx.pos_train_df),
            ("val", &ctx.full_val_df, &ctx.pos_val_df),
            ("test", &ctx.full_test_df, &ctx.pos_test_df),
        ];

        for (name, full_lf, pos_lf) in splits {
            // Full split (pos + rating 3 + disliked) -> P(X)
            let full_joined = full_lf
                .clone()
                .select([col("movie_id").cast(DataType::Int32)])
                .left_join(movie_tiers_clean.clone(), col("movie_id"), col("movie_id"))
                .collect()?;
            let full_movie_counts = count_by_tier_col(&full_joined, "movie_tier")?;
            let full_movie_fracs = normalize_tier_counts([
                full_movie_counts[0] as f64,
                full_movie_counts[1] as f64,
                full_movie_counts[2] as f64,
            ]);
            p_x_map.insert(name, full_movie_fracs);
            res.insert(
                format!("P_X_{}", name),
                serde_json::json!(full_movie_fracs.to_vec()),
            );

            // Positive split (Y=1) -> P(X|Y=1), P(Y=1|X), P(Y=1)
            let pos_joined = pos_lf
                .clone()
                .select([
                    col("user_id").cast(DataType::Int32),
                    col("movie_id").cast(DataType::Int32),
                ])
                .left_join(movie_tiers_clean.clone(), col("movie_id"), col("movie_id"))
                .left_join(user_tiers_clean.clone(), col("user_id"), col("user_id"))
                .collect()?;

            let pos_movie_counts = count_by_tier_col(&pos_joined, "movie_tier")?;
            let hit_rates: [f64; 3] = [
                if full_movie_counts[0] > 0 {
                    (pos_movie_counts[0] as f64) / (full_movie_counts[0] as f64)
                } else {
                    0.0
                },
                if full_movie_counts[1] > 0 {
                    (pos_movie_counts[1] as f64) / (full_movie_counts[1] as f64)
                } else {
                    0.0
                },
                if full_movie_counts[2] > 0 {
                    (pos_movie_counts[2] as f64) / (full_movie_counts[2] as f64)
                } else {
                    0.0
                },
            ];
            let norm_hit_rates = normalize_tier_counts(hit_rates);
            p_y_given_x_map.insert(name, norm_hit_rates);
            res.insert(
                format!("P_Y_given_X_raw_{}", name),
                serde_json::json!(hit_rates.to_vec()),
            );
            res.insert(
                format!("P_Y|X_{}", name),
                serde_json::json!(norm_hit_rates.to_vec()),
            );

            let ratings_count = full_joined.height().max(1) as f64;
            let p_y = (pos_joined.height() as f64) / ratings_count;
            p_y_map.insert(name, p_y);
            res.insert(format!("P_Y_{}", name), serde_json::json!(p_y));

            let pos_movie_fracs = normalize_tier_counts([
                pos_movie_counts[0] as f64,
                pos_movie_counts[1] as f64,
                pos_movie_counts[2] as f64,
            ]);
            movie_dist_map.insert(name, pos_movie_fracs);
            for t in 0..3 {
                res.insert(
                    format!("movie_tier_{}_{}_counts", t, name),
                    serde_json::json!(pos_movie_counts[t]),
                );
            }
            res.insert(
                format!("P_X|Y1_{}", name),
                serde_json::json!(pos_movie_fracs.to_vec()),
            );
            res.insert(
                format!("movie_tier_{}_distribution", name),
                serde_json::json!(pos_movie_fracs.to_vec()),
            );

            let pos_user_counts = count_by_tier_col(&pos_joined, "user_tier")?;
            let pos_user_fracs = normalize_tier_counts([
                pos_user_counts[0] as f64,
                pos_user_counts[1] as f64,
                pos_user_counts[2] as f64,
            ]);
            user_dist_map.insert(name, pos_user_fracs);
            for t in 0..3 {
                res.insert(
                    format!("user_tier_{}_{}_counts", t, name),
                    serde_json::json!(pos_user_counts[t]),
                );
            }
            res.insert(
                format!("user_tier_{}_distribution", name),
                serde_json::json!(pos_user_fracs.to_vec()),
            );
        }

        // Pairwise EMDs for P(X) and P(Y=1|X)
        let split_pairs = [("train", "val"), ("val", "test"), ("train", "test")];
        for (a, b) in split_pairs {
            let emd_px = calc_earth_mover_distance_3(p_x_map[a], p_x_map[b]);
            let emd_pyx = calc_earth_mover_distance_3(p_y_given_x_map[a], p_y_given_x_map[b]);
            res.insert(format!("P_X_emd_{}_to_{}", a, b), serde_json::json!(emd_px));
            res.insert(
                format!("P_Y|X_emd_{}_to_{}", a, b),
                serde_json::json!(emd_pyx),
            );
        }

        // Pairwise Movie Tier EMDs (including catalog -> train)
        let movie_pairs = [
            ("train", "val"),
            ("val", "test"),
            ("train", "test"),
            ("catalog", "train"),
        ];
        for (a, b) in movie_pairs {
            let emd_m = calc_earth_mover_distance_3(movie_dist_map[a], movie_dist_map[b]);
            res.insert(
                format!("movie_tier_emd_{}_to_{}", a, b),
                serde_json::json!(emd_m),
            );
        }

        // Pairwise User Tier EMDs
        for (a, b) in split_pairs {
            let emd_u = calc_earth_mover_distance_3(user_dist_map[a], user_dist_map[b]);
            res.insert(
                format!("user_tier_emd_{}_to_{}", a, b),
                serde_json::json!(emd_u),
            );
        }

        // Invariant checks on all EMDs and P(Y=1) priors
        for (k_name, v) in &res {
            if k_name.contains("_emd_") || k_name.starts_with("P_Y_") {
                if let Some(f) = v.as_f64() {
                    assert_unit_interval(f, k_name, "calc_data_shifts");
                }
            }
        }

        // Automated Conclusions (exact parity with retrieval_post_training_analysis.py)
        let mut conclusions: Vec<String> = Vec::new();
        if !ctx.has_full_test_split {
            conclusions.push(
                "DATA SHIFT NOTE: `test_3` / `test_disliked` URIs were absent from `ratings_map`; test P(X), P(Y=1), and P(Y=1|X) reflect `test_liked` only."
                    .to_string(),
            );
        }

        let get_f64 = |m: &serde_json::Map<String, serde_json::Value>, key: &str| -> f64 {
            m.get(key).and_then(|v| v.as_f64()).unwrap_or(0.0)
        };

        let m_train_to_val = get_f64(&res, "movie_tier_emd_train_to_val");
        let m_train_to_test = get_f64(&res, "movie_tier_emd_train_to_test");
        let u_train_to_val = get_f64(&res, "user_tier_emd_train_to_val");
        let u_train_to_test = get_f64(&res, "user_tier_emd_train_to_test");
        let cat_tr_emd = get_f64(&res, "movie_tier_emd_catalog_to_train");

        // Rule 1: Movie Tier Split Drift
        let max_m_split_drift = m_train_to_val.max(m_train_to_test);
        if max_m_split_drift < 0.015 {
            conclusions.push(format!(
                "MOVIE TIER STABILITY EXCELLENT: Minimal drift across dataset splits (Train-Test EMD: {:.4}). Popularity profile is well-balanced across splits.",
                m_train_to_test
            ));
        } else if max_m_split_drift < 0.04 {
            conclusions.push(format!(
                "MODERATE MOVIE TIER DRIFT: Slight popularity shift across splits (Train-Test EMD: {:.4}), typical for temporal evaluation splits.",
                m_train_to_test
            ));
        } else {
            conclusions.push(format!(
                "HIGH MOVIE TIER DRIFT WARNING: Significant item popularity shift between Train and Test splits (Train-Test EMD: {:.4}). Evaluation may be biased.",
                m_train_to_test
            ));
        }

        // Rule 2: User Tier Split Drift
        let max_u_split_drift = u_train_to_val.max(u_train_to_test);
        if max_u_split_drift < 0.015 {
            conclusions.push(format!(
                "USER TIER STABILITY EXCELLENT: Activity profile distribution remains consistent across splits (Train-Test EMD: {:.4}).",
                u_train_to_test
            ));
        } else if max_u_split_drift < 0.04 {
            conclusions.push(format!(
                "MODERATE USER TIER DRIFT: Mild activity profile shift between Train and Test (Train-Test EMD: {:.4}).",
                u_train_to_test
            ));
        } else {
            conclusions.push(format!(
                "HIGH USER TIER DRIFT WARNING: Power vs. light user ratio changes significantly in evaluation splits (Train-Test EMD: {:.4}).",
                u_train_to_test
            ));
        }

        // Rule 3: Catalog Interaction Bias (Catalog vs Train)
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

        // Rule 4: Factorized Joint Distribution Shift Diagnostics
        let p_x_tv = get_f64(&res, "P_X_emd_train_to_val");
        let p_x_tt = get_f64(&res, "P_X_emd_train_to_test");
        let p_yx_tv = get_f64(&res, "P_Y|X_emd_train_to_val");
        let p_yx_tt = get_f64(&res, "P_Y|X_emd_train_to_test");
        let p_y_tv = (p_y_map["train"] - p_y_map["val"]).abs();
        let p_y_tt = (p_y_map["train"] - p_y_map["test"]).abs();
        let p_xy_tv = m_train_to_val;
        let p_xy_tt = m_train_to_test;

        let shift_specs = [
            ("P(X) [Marginal Item Exposure]", p_x_tv, p_x_tt, "EMD"),
            ("P(Y=1|X) [Conditional Hit-Rate Profile]", p_yx_tv, p_yx_tt, "EMD"),
            ("P(Y=1) [Global Positive Rating Rate]", p_y_tv, p_y_tt, "AbsDiff"),
            ("P(X|Y=1) [Positive Item Tier Distribution]", p_xy_tv, p_xy_tt, "EMD"),
        ];
        for (label_desc, tv, tt, metric_unit) in shift_specs {
            let max_drift = tv.max(tt);
            if max_drift < 0.015 {
                conclusions.push(format!(
                    "{} STABILITY EXCELLENT: Distribution remains consistent across splits (Train-Test {}: {:.4}).",
                    label_desc, metric_unit, tt
                ));
            } else if max_drift < 0.04 {
                conclusions.push(format!(
                    "{} MODERATE DRIFT: Mild temporal shift across splits (Train-Test {}: {:.4}).",
                    label_desc, metric_unit, tt
                ));
            } else {
                conclusions.push(format!(
                    "{} HIGH DRIFT WARNING: Significant shift between Train and Test splits (Train-Test {}: {:.4}).",
                    label_desc, metric_unit, tt
                ));
            }
        }

        // Rule 5: Shift Taxonomy (Covariate / Label / Concept / Manifestation)
        let mut covariate_shift = false;
        let mut label_shift = false;
        if p_x_tv.max(p_x_tt) >= 0.015 && p_yx_tv.max(p_yx_tt) < 0.015 {
            conclusions.push("Covariate shift detected between Train and Test splits.".to_string());
            covariate_shift = true;
        }
        if p_y_tv.max(p_y_tt) >= 0.015 && p_xy_tv.max(p_xy_tt) < 0.015 {
            conclusions.push("Label shift detected between Train and Test splits.".to_string());
            label_shift = true;
        }
        if !label_shift && p_x_tv.max(p_x_tt) < 0.015 && p_yx_tv.max(p_yx_tt) >= 0.015 {
            conclusions.push("Concept shift detected between Train and Test splits.".to_string());
        }
        if !covariate_shift && p_y_tv.max(p_y_tt) < 0.015 && p_xy_tv.max(p_xy_tt) >= 0.015 {
            conclusions.push("Manifestation shift detected between Train and Test splits.".to_string());
        }

        res.insert("automated_conclusions".to_string(), serde_json::json!(conclusions));

        let payload = serde_json::Value::Object(res);
        let out_path = Path::new(summary_output_dir).join("data_shifts.json");
        serde_json::to_writer_pretty(File::create(&out_path)?, &payload)?;
        println!("Wrote data shift EMD analysis to {:?}", out_path);

        Ok(payload)
    }

    /// calculate retrieval or ranking catalog coverage,
    /// gini, and lorenz curve where
    /// lorenz curve shows the discrete frequency distribution of items appearing in the
    /// generated recommendation user slates across all users.
    /// The lorenz curve X axis is the cumulative percentage of items sorted from least
    /// recommended to most recommended.
    /// The lorenz curve Y axis is the total number of recommendations (or impressions) that that item
    /// received.
    /// if every item in the catalog receives the exact same number of recommendations, then
    /// the lorenz curve is a 45 degree line due to it being a cumulated sum.
    /// That 45 degree line is the line of Perfect Equality (the bottom 50% receive 50% of recommendations).
    /// The gini coefficient is a measure of concentration (essentially the opposite of the
    /// information entropy which measures dispersion).
    /// The gini coefficient is in range [0,1] inclusive where 0 is perfect equality where all
    /// items are recommended the same number of times and a gini of 1 means that 1 item represents
    /// 100% of the recommendations.
    /// The gini coefficient is derived as (the abs value of area between the lorenz 45 degree perfect equality
    /// curve and the real observed lorenz curve) divided by (the area under the perfect equality curve)..
    ///
    ///
    /// # Arguments
    ///
    /// * `top_k`:
    /// * `catalog_size`:
    /// * `pos_test_df`:
    /// * `movie_tiers_df`:
    /// * `user_tiers_df`:
    /// * `user_gt_counts`:
    /// * `user_ids`:
    /// * `neighbors`:
    /// * `parquet_output_dir`:
    /// * `tag`:
    ///
    /// returns: Result<(HashMap<String, f64, RandomState, Global>, Vec<String, Global>), PolarsError>
    pub fn _coverage_and_gini(
        k: usize,                    // either num_candidates or top_k
        catalog_size: usize,         // number of catalog movies
        ctx: &EvalDataContext,
        _user_gt_counts: &LazyFrame,  // [user_id, total_positives, gt_pos_tier_0, ...] for tier being movie_tiers 0, 1, 2
        user_ids: &[i32],            // shape: (n_users)
        _user_embeddings: &[f32],     // shape (n_users * embed_len)
        neighbors: &[i32],           // shape: (n_users * ks)   these are the retrieved or ranked movie_ids
        parquet_output_dir: &str,
        summary_output_dir: &str,
        tag: &str,
    ) -> PolarsResult<(HashMap<String, f64>, Vec<String>)> {
        let n_users = user_ids.len();
        let mut agg_res: HashMap<String, f64> = HashMap::new();
        let mut conclusions: Vec<String> = Vec::new();

        //  Explode neighbors into a flat dataframe
        let repeated_users: Vec<i32> = user_ids.iter()
            .flat_map(|&u| std::iter::repeat(u).take(k))
            .collect();
        let ranks: Vec<i32> = (0..n_users)
            .flat_map(|_| 1..=k as i32)
            .collect();

        let retrieval_df = df!(
            "user_id" => repeated_users,
            "movie_id" => neighbors,
            "rank" => ranks,
        )?.lazy();

        let mut joined_df = retrieval_df
            .left_join(ctx.movie_tiers_df.clone(), col("movie_id"), col("movie_id"))
            .left_join(ctx.user_tiers_df.clone(), col("user_id"), col("user_id"))
            .collect()?;
        assert_join_preserved_rows(n_users * k, joined_df.height(), "_coverage_and_gini:joined_df");

        // Evaluate catalog counts per tier once
        let mt_collected = ctx.movie_tiers_df.clone().collect()?;
        let mt_series = mt_collected.column("movie_tier")?.i32()?;
        let mut cat_counts = vec![0.0; 3];
        for t in 0..=2 {
            cat_counts[t as usize] = mt_series.equal(t).sum().unwrap_or(0) as f64;
        }

        // --- COVERAGE CALCS ---
        let total_unique = joined_df.column("movie_id")?.n_unique()? as f64;
        agg_res.insert(format!("coverage_at_{}_full_{}", k, tag), total_unique / (catalog_size as f64));

        for m_tier in 0..=2 {
            let filtered = joined_df.filter(&joined_df.column("movie_tier")?.i32()?.equal(m_tier))?;
            let count = filtered.column("movie_id")?.n_unique()? as f64;
            let cat_count = cat_counts[m_tier as usize];
            let cov = if cat_count > 0.0 { count / cat_count } else { 0.0 };
            agg_res.insert(format!("coverage_at_{}_movie_tier_{}_{}", k, m_tier, tag), cov);
        }

        for u_tier in 0..=2 {
            let u_filtered = joined_df.filter(&joined_df.column("user_tier")?.i32()?.equal(u_tier))?;
            let count = u_filtered.column("movie_id")?.n_unique()? as f64;
            agg_res.insert(format!("coverage_at_{}_user_tier_{}_{}", k, u_tier, tag), count / (catalog_size as f64));

            for m_tier in 0..=2 {
                let um_filtered = u_filtered.filter(&u_filtered.column("movie_tier")?.i32()?.equal(m_tier))?;
                let um_count = um_filtered.column("movie_id")?.n_unique()? as f64;
                let cat_count = cat_counts[m_tier as usize];
                let cov = if cat_count > 0.0 { um_count / cat_count } else { 0.0 };
                agg_res.insert(format!("coverage_at_{}_user_tier_{}_movie_tier_{}_{}", k, u_tier, m_tier, tag), cov);
            }
        }

        // Export user retrievals
        let retrieval_path = Path::new(parquet_output_dir).join(format!("user_coverage_top_{}_{}.parquet", k, tag));
        let mut file = File::create(&retrieval_path)?;
        ParquetWriter::new(&mut file).finish(&mut joined_df)?;

        // --- GINI COEFFICIENT, SHANNON ENTROPY & LORENZ CURVE CALCS ---

        // Create base item frequency frame against the FULL catalog (deterministic tie-break by movie_id)
        let mut freq_df = ctx.movie_tiers_df.clone()
            .select([col("movie_id").cast(DataType::Int32), col("movie_tier").cast(DataType::Int32)])
            .left_join(
                joined_df.clone().lazy().group_by([col("movie_id")]).agg([len().alias("retrieval_count")]),
                col("movie_id"),
                col("movie_id"),
            )
            .with_columns([col("retrieval_count").fill_null(lit(0u32))])
            .sort(
                ["retrieval_count", "movie_id"],
                SortMultipleOptions::default().with_order_descending(false),
            )
            .collect()?;

        let freq_path = Path::new(parquet_output_dir).join(format!("item_frequencies_top_{}_{}.parquet", k, tag));
        let mut file = File::create(&freq_path)?;
        ParquetWriter::new(&mut file).finish(&mut freq_df)?;

        // Native Rust Closure for Unbiased Gini, Normalized Shannon Entropy, Effective Catalog Size & Exact Interpolated Lorenz Curve
        // Returns: (unbiased_gini, norm_entropy, effective_catalog_size, bottom_80_share, top_10_share, lorenz_curve_100)
        let calc_gini_and_lorenz = |df: &DataFrame, count_col: &str, extract_extras: bool| -> PolarsResult<(f64, f64, f64, f64, f64, Vec<f64>)> {
            let n_usize = df.height();
            let n = n_usize as f64;
            if n_usize <= 1 {
                return Ok((0.0, 0.0, 0.0, 0.0, 0.0, vec![]));
            }

            let sorted = if df.schema().contains("movie_id") {
                df.sort(
                    [count_col, "movie_id"],
                    SortMultipleOptions::default().with_order_descending(false),
                )?
            } else {
                df.sort(
                    [count_col],
                    SortMultipleOptions::default().with_order_descending(false),
                )?
            };

            let counts = sorted.column(count_col)?.cast(&DataType::Float64)?;
            let counts_ca = counts.f64()?;
            let total_recs = counts_ca.sum().unwrap_or(0.0);
            if total_recs <= 0.0 {
                return Ok((0.0, 0.0, 0.0, 0.0, 0.0, vec![]));
            }

            let mut sum_rank_count = 0.0_f64;
            let mut shannon_entropy = 0.0_f64;
            let mut current_cum_sum = 0.0_f64;
            let mut bottom_80 = 0.0_f64;
            let mut top_10 = 0.0_f64;
            let mut cum_items_vec = if extract_extras { Vec::with_capacity(n_usize) } else { Vec::new() };
            let mut cum_recs_vec = if extract_extras { Vec::with_capacity(n_usize) } else { Vec::new() };

            for (i, val_opt) in counts_ca.iter().enumerate() {
                let val = val_opt.unwrap_or(0.0);
                let rank = (i + 1) as f64;
                sum_rank_count += rank * val;

                if extract_extras {
                    if val > 0.0 {
                        let p = val / total_recs;
                        shannon_entropy -= p * p.ln();
                    }
                    current_cum_sum += val;
                    let cum_recs_pct = current_cum_sum / total_recs;
                    let cum_items_pct = rank / n;
                    cum_items_vec.push(cum_items_pct);
                    cum_recs_vec.push(cum_recs_pct);

                    if cum_items_pct <= 0.80 {
                        bottom_80 = cum_recs_pct;
                    }
                    if cum_items_pct <= 0.90 {
                        top_10 = 1.0 - cum_recs_pct;
                    }
                }
            }

            let gini_pop = (2.0 * sum_rank_count) / (n * total_recs) - ((n + 1.0) / n);
            let gini_unbiased = (gini_pop * (n / (n - 1.0))).clamp(0.0, 1.0);

            if !extract_extras {
                return Ok((gini_unbiased, 0.0, 0.0, 0.0, 0.0, vec![]));
            }

            let norm_entropy = shannon_entropy / n.ln();
            let effective_catalog_size = shannon_entropy.exp();

            // Exact 100-point linear interpolation (matches np.interp(np.linspace(0.01, 1.00, 100), ...))
            let mut lorenz_curve = Vec::with_capacity(100);
            let mut idx = 0usize;
            for p_step in 1..=100 {
                let target_x = (p_step as f64) / 100.0;
                while idx + 1 < n_usize && cum_items_vec[idx + 1] < target_x {
                    idx += 1;
                }
                let y_interp = if target_x <= cum_items_vec[0] {
                    cum_recs_vec[0]
                } else if idx + 1 >= n_usize {
                    cum_recs_vec[n_usize - 1]
                } else {
                    let x0 = cum_items_vec[idx];
                    let x1 = cum_items_vec[idx + 1];
                    let y0 = cum_recs_vec[idx];
                    let y1 = cum_recs_vec[idx + 1];
                    let denom = (x1 - x0).max(1e-12);
                    y0 + (y1 - y0) * ((target_x - x0) / denom)
                };
                lorenz_curve.push(y_interp);
            }

            Ok((gini_unbiased, norm_entropy, effective_catalog_size, bottom_80, top_10, lorenz_curve))
        };

        // Calculate Full Catalog Gini, Entropy, Effective Catalog Size & Lorenz
        let (full_gini, norm_entropy, effective_catalog_size, bottom_80_share, top_10_share, lorenz_curve) =
            calc_gini_and_lorenz(&freq_df, "retrieval_count", true)?;

        agg_res.insert(format!("gini_at_{}_full_{}", k, tag), full_gini);
        agg_res.insert(format!("uniformity_entropy_at_{}_full_{}", k, tag), norm_entropy);
        agg_res.insert(format!("effective_catalog_size_at_{}_full_{}", k, tag), effective_catalog_size);
        agg_res.insert(format!("lorenz_at_{}_bottom_80_share_{}", k, tag), bottom_80_share);
        agg_res.insert(format!("lorenz_at_{}_top_10_share_{}", k, tag), top_10_share);

        // Write Lorenz curve JSON (for compare_post_training_analysis) AND render PNG plot
        if !lorenz_curve.is_empty() {
            let lorenz_path = Path::new(summary_output_dir).join(format!("lorenz_curve_top_{}_{}.json", k, tag));
            let lorenz_file = File::create(lorenz_path)?;
            serde_json::to_writer_pretty(lorenz_file, &lorenz_curve).expect("Failed to write Lorenz JSON");

            let cov_plots_dir = Path::new(summary_output_dir).join("coverage_plots");
            let _ = std::fs::create_dir_all(&cov_plots_dir);
            let lorenz_png_path = cov_plots_dir.join(format!("lorenz_curve_top_{}_{}.png", k, tag));
            if let Err(e) = render_lorenz_curve_png(&lorenz_curve, k, tag, full_gini, &lorenz_png_path) {
                eprintln!("[Lorenz Plot] Warning: failed to render {:?}: {}", lorenz_png_path, e);
            }
        }

        // Gini by Movie Tier (Within-Tier Exposure Inequality)
        for m_tier in 0..=2 {
            let m_tier_freq = freq_df.filter(&freq_df.column("movie_tier")?.i32()?.equal(m_tier))?;
            let (tier_gini, _, _, _, _, _) = calc_gini_and_lorenz(&m_tier_freq, "retrieval_count", false)?;
            agg_res.insert(format!("gini_at_{}_movie_tier_{}_{}", k, m_tier, tag), tier_gini);
        }

        // Gini by User Tier (Raw + Sample-Size Equalized to Prevent N-Cohort Bias)
        let mut tier_unique_users: [Vec<i32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for u_tier in 0..=2_i32 {
            let tier_retrievals = joined_df.filter(&joined_df.column("user_tier")?.i32()?.equal(u_tier))?;
            let mut unique_uids: Vec<i32> = tier_retrievals
                .column("user_id")?
                .cast(&DataType::Int32)?
                .i32()?
                .unique()?
                .into_no_null_iter()
                .collect();
            // Deterministic Knuth-hash ordering so equalized sampling requires no optional Polars `random` feature
            unique_uids.sort_unstable_by_key(|&uid| {
                (((uid as u64).wrapping_mul(2654435761u64)) % 1_000_000_007u64, uid)
            });
            tier_unique_users[u_tier as usize] = unique_uids;
        }
        let min_tier_users = tier_unique_users
            .iter()
            .map(Vec::len)
            .filter(|&c| c > 0)
            .min()
            .unwrap_or(0);

        for u_tier in 0..=2_i32 {
            let tier_retrievals = joined_df.filter(&joined_df.column("user_tier")?.i32()?.equal(u_tier))?;

            let u_tier_freq = ctx.movie_tiers_df.clone().select([col("movie_id").cast(DataType::Int32)])
                .left_join(
                    tier_retrievals.clone().lazy().group_by([col("movie_id")]).agg([len().alias("u_retrieval_count")]),
                    col("movie_id"),
                    col("movie_id"),
                )
                .with_columns([col("u_retrieval_count").fill_null(lit(0u32))])
                .collect()?;

            let (u_tier_gini, _, _, _, _, _) = calc_gini_and_lorenz(&u_tier_freq, "u_retrieval_count", false)?;
            agg_res.insert(format!("gini_at_{}_user_tier_{}_{}", k, u_tier, tag), u_tier_gini);

            // Equalized cohort sample-size Gini
            if min_tier_users > 0 && tier_unique_users[u_tier as usize].len() >= min_tier_users {
                let sampled_slice = &tier_unique_users[u_tier as usize][..min_tier_users];
                let sampled_df = df!("user_id" => sampled_slice)?.lazy();
                let eq_freq_df = ctx.movie_tiers_df.clone().select([col("movie_id").cast(DataType::Int32)])
                    .left_join(
                        tier_retrievals
                            .lazy()
                            .inner_join(sampled_df, col("user_id"), col("user_id"))
                            .group_by([col("movie_id")])
                            .agg([len().alias("u_retrieval_count")]),
                        col("movie_id"),
                        col("movie_id"),
                    )
                    .with_columns([col("u_retrieval_count").fill_null(lit(0u32))])
                    .collect()?;

                let (eq_gini, _, _, _, _, _) = calc_gini_and_lorenz(&eq_freq_df, "u_retrieval_count", false)?;
                agg_res.insert(format!("gini_equalized_at_{}_user_tier_{}_{}", k, u_tier, tag), eq_gini);
            }
        }

        // --- AUTOMATED INSIGHTS & CONCLUSIONS ---

        let total_recs_series = freq_df.column("retrieval_count")?.cast(&DataType::Float64)?;
        let total_recs = total_recs_series.f64()?.sum().unwrap_or(0.0);

        if total_recs > 0.0 {
            if full_gini > 0.90 {
                conclusions.push(format!(
                    "SEVERE POPULARITY CONCENTRATION at_{} ({}): Gini is {:.2} (Effective Catalog: {:.0} items, Normalized Entropy: {:.3}). The model is acting as a popularity echo chamber, collapsing onto blockbuster items.",
                    k, tag, full_gini, effective_catalog_size, norm_entropy
                ));
            } else if full_gini < 0.45 {
                conclusions.push(format!(
                    "HIGHLY UNIFORM EXPOSURE at_{} ({}): Gini is {:.2} (Effective Catalog: {:.0} items, Normalized Entropy: {:.3}). Recommendations are spread very broadly across the catalog.",
                    k, tag, full_gini, effective_catalog_size, norm_entropy
                ));
            } else {
                conclusions.push(format!(
                    "HEALTHY EXPOSURE BALANCE at_{} ({}): Gini is {:.2} (Effective Catalog: {:.0} items, Normalized Entropy: {:.3}). The model successfully balances mainstream relevance with catalog exploration.",
                    k, tag, full_gini, effective_catalog_size, norm_entropy
                ));
            }

            if bottom_80_share < 0.05 {
                conclusions.push(format!("DEAD TAIL at_{} ({}): The bottom 80% of the catalog receives only {:.1}% of recommendations. Niche items are effectively invisible.", k, tag, bottom_80_share * 100.0));
            } else if bottom_80_share > 0.15 {
                conclusions.push(format!("STRONG TAIL at_{} ({}): The bottom 80% captures {:.1}% of traffic, indicating excellent long-tail surfacing capability.", k, tag, bottom_80_share * 100.0));
            } else {
                conclusions.push(format!("MODERATE TAIL at_{} ({}): The bottom 80% captures {:.1}% of traffic.", k, tag, bottom_80_share * 100.0));
            }

            if top_10_share > 0.75 {
                conclusions.push(format!("HEAD HEAVY at_{} ({}): The top 10% of items consume {:.1}% of all recommendation slots.", k, tag, top_10_share * 100.0));
            } else {
                conclusions.push(format!("DIVERSE HEAD at_{} ({}): The top 10% consume {:.1}% of slots, leaving plenty of room for the torso/tail.", k, tag, top_10_share * 100.0));
            }

            // Tier 0 = Power users, Tier 2 = Light users (prefer sample-size-equalized Gini)
            let gini_power = agg_res
                .get(&format!("gini_equalized_at_{}_user_tier_0_{}", k, tag))
                .or_else(|| agg_res.get(&format!("gini_at_{}_user_tier_0_{}", k, tag)))
                .copied()
                .unwrap_or(1.0);
            let gini_light = agg_res
                .get(&format!("gini_equalized_at_{}_user_tier_2_{}", k, tag))
                .or_else(|| agg_res.get(&format!("gini_at_{}_user_tier_2_{}", k, tag)))
                .copied()
                .unwrap_or(1.0);

            if gini_power < gini_light - 0.02 {
                conclusions.push(format!(
                    "POWER USER DIVERSIFICATION at_{} ({}): Power users (Tier 0 Equalized Gini: {:.3}) exhibit lower catalog concentration than light users (Tier 2 Equalized Gini: {:.3}), leveraging rich interaction histories to explore broader inventory.",
                    k, tag, gini_power, gini_light
                ));
            } else if gini_power > gini_light + 0.02 {
                conclusions.push(format!(
                    "LIGHT/NICHE USER DIVERSIFICATION at_{} ({}): Light/niche users (Tier 2 Equalized Gini: {:.3}) receive more broadly distributed catalog exposure than power users (Tier 0 Equalized Gini: {:.3}).",
                    k, tag, gini_light, gini_power
                ));
            } else {
                conclusions.push(format!(
                    "UNIFORM COHORT CONCENTRATION at_{} ({}): Power (Tier 0: {:.3}) and Light (Tier 2: {:.3}) users experience roughly the same level of catalog concentration.",
                    k, tag, gini_power, gini_light
                ));
            }
        }

        if total_recs > 0.0 {
            assert_unit_interval(full_gini, "full_gini", tag);
            assert_unit_interval(norm_entropy, "norm_entropy", tag);
            assert_unit_interval(bottom_80_share, "bottom_80_share", tag);
            assert_unit_interval(top_10_share, "top_10_share", tag);
            assert!(
                bottom_80_share + top_10_share <= 1.0 + 1e-9,
                "[Invariant Failed: _coverage_and_gini/{}] bottom_80_share ({}) + top_10_share ({}) > 1.0",
                tag, bottom_80_share, top_10_share
            );
            for w in lorenz_curve.windows(2) {
                assert!(
                    w[1] + 1e-9 >= w[0],
                    "[Invariant Failed: _coverage_and_gini/{}] Lorenz curve not monotonic: {} -> {}",
                    tag, w[0], w[1]
                );
            }
            if let Some(&last_y) = lorenz_curve.last() {
                assert!(
                    (last_y - 1.0).abs() <= 1e-6,
                    "[Invariant Failed: _coverage_and_gini/{}] Lorenz curve end != 1.0 (got {})",
                    tag, last_y
                );
            }
        }
        assert_all_finite(&agg_res, &format!("_coverage_and_gini:{}", tag));

        Ok((agg_res, conclusions))
    }

    pub fn _popularity_bias(
        k: usize,                // either num_candidates or top_k
        _catalog_size: usize,
        ctx: &EvalDataContext,
        _user_gt_counts: &LazyFrame,  // [user_id, total_positives, gt_pos_tier_0, ...] for tier being movie_tiers 0, 1, 2
        user_ids: &[i32],            // shape: (n_users)
        _user_embeddings: &[f32],     // shape (n_users * embed_len)
        neighbors: &[i32],           // shape: (n_users * k)   these are the retrieved or ranked movie_ids
        parquet_output_dir: &str,
        _summary_output_dir: &str,
        tag: &str,
    ) -> PolarsResult<(HashMap<String, f64>, Vec<String>)> {

        let mut agg_res: HashMap<String, f64> = HashMap::new();
        let mut conclusions: Vec<String> = Vec::new();

        // Calculate Global Item Popularity from Full Training History (raw count)
        let item_pop_lf = ctx.train_history_df.clone()
            .select([col("movie_id").cast(DataType::Int32)])
            .group_by([col("movie_id")])
            .agg([len().alias("global_pop_count")]);

        // Calculate Log2(1 + count) Item Popularity from Positive Training History
        // (exact parity with `retrieval_post_training_analysis.py::evaluate_popularity_bias`)
        let item_log_pop_lf = ctx.pos_train_df.clone()
            .select([col("movie_id").cast(DataType::Int32)])
            .group_by([col("movie_id")])
            .agg([len().alias("pos_train_pop_count")])
            .with_columns([
                (col("pos_train_pop_count").cast(DataType::Float64) + lit(1.0))
                    .log(lit(2.0))
                    .alias("log_pop"),
            ])
            .select([col("movie_id"), col("log_pop")]);

        // Build Recommendation LazyFrame
        let n_users = user_ids.len();
        let repeated_users: Vec<i32> = user_ids.iter()
            .flat_map(|&u| std::iter::repeat(u).take(k))
            .collect();
        let ranks: Vec<i32> = (0..n_users)
            .flat_map(|_| 1..=k as i32)
            .collect();
        let rec_lf = df!(
            "user_id" => repeated_users,
            "movie_id" => neighbors,
            "rank" => ranks,
        )?.lazy();

        // Calculate Average Raw & Log-Popularity of Recommended Slates per User
        let user_rec_pop_lf = rec_lf
            .left_join(item_pop_lf.clone(), col("movie_id"), col("movie_id"))
            .left_join(item_log_pop_lf.clone(), col("movie_id"), col("movie_id"))
            .with_columns([
                col("global_pop_count").fill_null(lit(0u32)),
                col("log_pop").fill_null(lit(0.0_f64)),
            ])
            .group_by([col("user_id")])
            .agg([
                col("global_pop_count").mean().alias("rec_mean_pop"),
                col("log_pop").mean().alias("retrieved_log_pop"),
            ]);

        // Calculate Average Raw Popularity of Organic User History
        let user_hist_pop_lf = ctx.train_history_df.clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .left_join(item_pop_lf, col("movie_id"), col("movie_id"))
            .group_by([col("user_id")])
            .agg([col("global_pop_count").mean().alias("hist_mean_pop")]);

        // Calculate Average Log-Popularity of Ground-Truth Held-Out Test Positives per User
        let user_gt_log_pop_lf = ctx.pos_test_df.clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .left_join(item_log_pop_lf, col("movie_id"), col("movie_id"))
            .with_columns([col("log_pop").fill_null(lit(0.0_f64))])
            .group_by([col("user_id")])
            .agg([col("log_pop").mean().alias("ground_truth_log_pop")]);

        // Combine Raw + Log-Popularity Metrics, Calculate Deltas, and Stratify by User Tier
        // Columns: ["user_id", "rec_mean_pop", "retrieved_log_pop", "hist_mean_pop",
        //           "ground_truth_log_pop", "user_tier", "pop_bias_delta", "delta_log_pop"]
        let mut user_bias_df = user_rec_pop_lf
            .left_join(user_hist_pop_lf, col("user_id"), col("user_id"))
            .left_join(user_gt_log_pop_lf, col("user_id"), col("user_id"))
            .left_join(ctx.user_tiers_df.clone(), col("user_id"), col("user_id"))
            .with_columns([
                // Positive delta means model amplifies popularity; Negative means model explores niche
                (col("rec_mean_pop") - col("hist_mean_pop")).alias("pop_bias_delta"),
                (col("retrieved_log_pop") - col("ground_truth_log_pop")).alias("delta_log_pop"),
            ])
            .collect()?;
        assert_join_preserved_rows(n_users, user_bias_df.height(), "_popularity_bias:user_bias_df");

        // Write User-Level Metrics to Parquet for Pairwise T-Tests
        let parquet_path = Path::new(parquet_output_dir).join(format!("popularity_bias_k_{}_{}.parquet", k, tag));
        let mut file = File::create(&parquet_path)?;
        ParquetWriter::new(&mut file).finish(&mut user_bias_df)?;

        // Aggregate Global Statistics (Raw + Log-Popularity Amplification)
        let global_rec_pop = get_col_mean(&user_bias_df, "rec_mean_pop");
        let global_hist_pop = get_col_mean(&user_bias_df, "hist_mean_pop");
        let global_delta = get_col_mean(&user_bias_df, "pop_bias_delta");

        let global_retr_log_pop = get_col_mean(&user_bias_df, "retrieved_log_pop");
        let global_gt_log_pop = get_col_mean(&user_bias_df, "ground_truth_log_pop");
        let global_delta_log_pop = get_col_mean(&user_bias_df, "delta_log_pop");
        let global_std_delta_log_pop = get_col_std(&user_bias_df, "delta_log_pop");
        let global_amp_ratio = global_retr_log_pop / global_gt_log_pop.max(1e-9);

        agg_res.insert(format!("pop_bias_rec_mean_k_{}_{}", k, tag), global_rec_pop);
        agg_res.insert(format!("pop_bias_hist_mean_{}", tag), global_hist_pop);
        agg_res.insert(format!("pop_bias_delta_mean_k_{}_{}", k, tag), global_delta);

        agg_res.insert(format!("mean_retrieved_log_pop_k_{}_{}", k, tag), global_retr_log_pop);
        agg_res.insert(format!("mean_ground_truth_log_pop_{}", tag), global_gt_log_pop);
        agg_res.insert(format!("delta_log_pop_mean_k_{}_{}", k, tag), global_delta_log_pop);
        agg_res.insert(format!("delta_log_pop_std_k_{}_{}", k, tag), global_std_delta_log_pop);
        agg_res.insert(format!("log_pop_amplification_ratio_k_{}_{}", k, tag), global_amp_ratio);

        // Aggregate Stratified Statistics by User Tier
        for t in 0..=2 {
            let mask = user_bias_df.column("user_tier")?.as_materialized_series().i32()?.equal(t);
            let tier_df = user_bias_df.filter(&mask)?;

            let t_rec = get_col_mean(&tier_df, "rec_mean_pop");
            let t_hist = get_col_mean(&tier_df, "hist_mean_pop");
            let t_delta = get_col_mean(&tier_df, "pop_bias_delta");

            let t_retr_log = get_col_mean(&tier_df, "retrieved_log_pop");
            let t_gt_log = get_col_mean(&tier_df, "ground_truth_log_pop");
            let t_delta_log = get_col_mean(&tier_df, "delta_log_pop");
            let t_std_delta_log = get_col_std(&tier_df, "delta_log_pop");
            let t_amp_ratio = t_retr_log / t_gt_log.max(1e-9);

            agg_res.insert(format!("pop_bias_rec_mean_k_{}_user_tier_{}_{}", k, t, tag), t_rec);
            agg_res.insert(format!("pop_bias_hist_mean_user_tier_{}_{}", t, tag), t_hist);
            agg_res.insert(format!("pop_bias_delta_mean_k_{}_user_tier_{}_{}", k, t, tag), t_delta);

            agg_res.insert(format!("mean_retrieved_log_pop_k_{}_user_tier_{}_{}", k, t, tag), t_retr_log);
            agg_res.insert(format!("mean_ground_truth_log_pop_user_tier_{}_{}", t, tag), t_gt_log);
            agg_res.insert(format!("delta_log_pop_mean_k_{}_user_tier_{}_{}", k, t, tag), t_delta_log);
            agg_res.insert(format!("delta_log_pop_std_k_{}_user_tier_{}_{}", k, t, tag), t_std_delta_log);
            agg_res.insert(format!("log_pop_amplification_ratio_k_{}_user_tier_{}_{}", k, t, tag), t_amp_ratio);
        }

        // Automated Conclusions (Raw Popularity Delta + Log-Popularity Amplification vs Held-Out Positives)
        let delta_pct = if global_hist_pop > 1e-9 {
            (global_delta / global_hist_pop) * 100.0
        } else {
            0.0
        };

        if delta_pct > 25.0 {
            conclusions.push(format!("SEVERE POPULARITY AMPLIFICATION ({}): The model recommends items that are {:.1}% more popular than users naturally consume. It is acting as a popularity echo chamber.", tag, delta_pct));
        } else if delta_pct > 5.0 {
            conclusions.push(format!("MODERATE POPULARITY BIAS ({}): The model leans toward popular items, inflating slate popularity by {:.1}% over historical behavior.", tag, delta_pct));
        } else if delta_pct < -10.0 {
            conclusions.push(format!("NICHE EXPLORATION ({}): The model actively suppresses popularity, surfacing items {:.1}% less popular than organic consumption.", tag, delta_pct.abs()));
        } else {
            conclusions.push(format!("POPULARITY CALIBRATED ({}): The model perfectly mirrors organic user popularity preferences (Delta: {:.1}%).", tag, delta_pct));
        }

        if global_amp_ratio > 1.15 {
            conclusions.push(format!(
                "[HIGH POPULARITY BIAS] ({}): Model amplifies log-popularity by {:.2}x (Delta LogPop: {:+.2}). Retrieved slates (LogPop: {:.2}) are significantly more popular than users' held-out test consumption (LogPop: {:.2}).",
                tag, global_amp_ratio, global_delta_log_pop, global_retr_log_pop, global_gt_log_pop
            ));
        } else if global_amp_ratio < 0.55 || global_delta_log_pop < -3.0 {
            conclusions.push(format!(
                "[AGGRESSIVE POPULARITY SUPPRESSION] ({}): Model suppresses log-popularity to {:.2}x (Delta LogPop: {:+.2}). Retrieved slates (LogPop: {:.2}) push heavily into obscure items relative to held-out test positives ({:.2}).",
                tag, global_amp_ratio, global_delta_log_pop, global_retr_log_pop, global_gt_log_pop
            ));
        } else if global_amp_ratio < 0.85 {
            conclusions.push(format!(
                "[LOG-Q TAIL EXPLORATION] ({}): Retrieved top-{} slates reach deeper into torso/tail inventory (LogPop: {:.2}, Ratio: {:.2}x, Delta: {:+.2}) than held-out test positives ({:.2}), counteracting training popularity bias.",
                tag, k, global_retr_log_pop, global_amp_ratio, global_delta_log_pop, global_gt_log_pop
            ));
        } else {
            conclusions.push(format!(
                "[NEUTRAL POPULARITY] ({}): Model preserves user consumption habits (LogPop Ratio: {:.2}x, Delta LogPop: {:+.2}; Retrieved: {:.2} vs Test GT: {:.2}).",
                tag, global_amp_ratio, global_delta_log_pop, global_retr_log_pop, global_gt_log_pop
            ));
        }

        // Tier 0 = Power users, Tier 2 = Light users
        let power_delta = *agg_res.get(&format!("pop_bias_delta_mean_k_{}_user_tier_0_{}", k, tag)).unwrap_or(&0.0);
        let light_delta = *agg_res.get(&format!("pop_bias_delta_mean_k_{}_user_tier_2_{}", k, tag)).unwrap_or(&0.0);

        if power_delta > light_delta + (global_hist_pop * 0.1) {
            conclusions.push(format!("POWER USER PENALTY ({}): Power users (Tier 0) experience significantly worse popularity bias than Light users (Tier 2). The model ignores their rich histories and defaults to blockbusters.", tag));
        } else if power_delta < light_delta {
            conclusions.push(format!("SUCCESSFUL PERSONALIZATION ({}): The model leverages the rich histories of Power users (Tier 0) to surface less mainstream, personalized items compared to Light users (Tier 2).", tag));
        }

        assert_all_finite(&agg_res, &format!("_popularity_bias:{}", tag));

        Ok((agg_res, conclusions))
    }

    /// Calculates Inter-List Diversity (personalization via pairwise slate Jaccard distance,
    /// benchmarked against the analytical hypergeometric random floor E[J] = K / (2M - K))
    /// and Intra-List Diversity (within-slate semantic breadth via cosine distance, benchmarked
    /// against a Monte Carlo random catalog ILD baseline).
    pub fn _diversity_metrics(
        k: usize,                    // either num_candidates or top_k
        catalog_size: usize,
        ctx: &EvalDataContext,
        _user_gt_counts: &LazyFrame,  // [user_id, total_positives, gt_pos_tier_0, ...] for tier being movie_tiers 0, 1, 2
        user_ids: &[i32],            // shape: (n_users)
        _user_embeddings: &[f32],     // shape (n_users * embed_len)
        neighbors: &[i32],           // shape: (n_users * k)   these are the retrieved or ranked movie_ids
        parquet_output_dir: &str,
        _summary_output_dir: &str,
        tag: &str,
    ) -> PolarsResult<(HashMap<String, f64>, Vec<String>)> {

        let mut agg_res: HashMap<String, f64> = HashMap::new();
        let mut conclusions: Vec<String> = Vec::new();
        let n_users = user_ids.len();

        let mut slates: Vec<Vec<i32>> = Vec::with_capacity(n_users);
        for chunk in neighbors.chunks_exact(k) {
            let mut slate = chunk.to_vec();
            slate.sort_unstable();
            slates.push(slate);
        }

        let ids_df = df!("user_id" => user_ids)?.lazy();
        let aligned_tiers_df = ids_df
            .left_join(ctx.user_tiers_df.clone(), col("user_id"), col("user_id"))
            .with_columns([col("user_tier").fill_null(lit(0i32))])
            .collect()?;

        let user_tiers: Vec<i32> = aligned_tiers_df
            .column("user_tier")?
            .i32()?
            .iter()
            .map(|opt| opt.unwrap_or(0))
            .collect();

        // =================================================================
        // INTER-LIST DIVERSITY (Personalization)
        // =================================================================
        println!("Calculating Inter-list diversity (Statistically Sampled)...");

        let max_samples = 1_000;
        let step = (n_users / max_samples).max(1);

        // Sort indices by user_id before stepping so identical slates always compare
        // against the exact same reference users across runs.
        let mut sorted_user_order: Vec<usize> = (0..n_users).collect();
        sorted_user_order.sort_unstable_by_key(|&idx| user_ids[idx]);
        let sample_indices: Vec<usize> = sorted_user_order.into_iter().step_by(step).collect();

        let interlist_diversity_scores: Vec<f64> = slates.par_iter().map(|slate_a| {
            let mut total_jaccard = 0.0;
            let mut valid_comparisons = 0.0;

            for &b_idx in &sample_indices {
                let slate_b = &slates[b_idx];
                let mut i = 0;
                let mut j = 0;
                let mut intersection = 0;

                while i < k && j < k {
                    if slate_a[i] == slate_b[j] {
                        intersection += 1;
                        i += 1;
                        j += 1;
                    } else if slate_a[i] < slate_b[j] {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }

                // Skip identical slates (self-comparisons)
                if intersection == k { continue; }

                let union = (2 * k) - intersection;
                total_jaccard += (intersection as f64) / (union as f64);
                valid_comparisons += 1.0;
            }

            if valid_comparisons > 0.0 {
                1.0 - (total_jaccard / valid_comparisons)
            } else {
                0.0
            }
        }).collect();

        // =================================================================
        // INTRA-LIST DIVERSITY (Breadth) + MONTE CARLO RANDOM ILD BASELINE
        // =================================================================
        println!("Calculating Intra-list diversity...");

        let movie_embeddings: &[f32] = &ctx.movie_catalog_embs;
        let movie_id_offset_to_0 = ctx.movie_id_offset_to_0;
        let embed_len = ctx.tower_embed_len;
        let n_catalog_embs = movie_embeddings.len() / embed_len;

        let intralist_diversity_scores: Vec<f64> = slates.par_iter().map(|slate| {
            let mut total_distance = 0.0;
            let num_pairs = (k * k.saturating_sub(1)) / 2;

            for i in 0..k {
                for j in (i + 1)..k {
                    let raw_a = slate[i] as usize;
                    let raw_b = slate[j] as usize;

                    let idx_a = raw_a - movie_id_offset_to_0;
                    let idx_b = raw_b - movie_id_offset_to_0;

                    let start_a = idx_a * embed_len;
                    let start_b = idx_b * embed_len;

                    if start_a + embed_len > movie_embeddings.len() {
                        panic!(
                            "out of bounds: {}, raw={}, offset={}, i={}, j={}, k={}, movie_embeddings.len={}",
                            start_a, raw_a, movie_id_offset_to_0, i, j, k, movie_embeddings.len()
                        );
                    }
                    if start_b + embed_len > movie_embeddings.len() {
                        panic!(
                            "out of bounds: {}, raw={}, offset={}, i={}, j={}, k={}, movie_embeddings.len={}",
                            start_b, raw_b, movie_id_offset_to_0, i, j, k, movie_embeddings.len()
                        );
                    }

                    let emb_a = &movie_embeddings[start_a..(start_a + embed_len)];
                    let emb_b = &movie_embeddings[start_b..(start_b + embed_len)];

                    let sim = cosine_similarity(emb_a, emb_b);
                    total_distance += 1.0 - (sim as f64);
                }
            }

            if num_pairs > 0 {
                total_distance / (num_pairs as f64)
            } else {
                0.0
            }
        }).collect();

        // Deterministic Monte Carlo Random Catalog ILD Baseline (200 random slates of size k)
        let random_ild: f64 = if k >= 2 && n_catalog_embs >= 2 {
            let num_random_samples: usize = 200;
            let sample_k = k.min(n_catalog_embs);
            let num_pairs = (sample_k * (sample_k - 1)) / 2;
            let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15_u64 ^ ((k as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let mut rand_slates: Vec<Vec<usize>> = Vec::with_capacity(num_random_samples);
            let mut used: HashSet<usize> = HashSet::with_capacity(sample_k * 2);

            for _ in 0..num_random_samples {
                used.clear();
                let mut slate = Vec::with_capacity(sample_k);
                while slate.len() < sample_k {
                    rng_state ^= rng_state << 13;
                    rng_state ^= rng_state >> 7;
                    rng_state ^= rng_state << 17;
                    let idx = (rng_state as usize) % n_catalog_embs;
                    if used.insert(idx) {
                        slate.push(idx);
                    }
                }
                rand_slates.push(slate);
            }

            let total_rand_ild: f64 = rand_slates
                .par_iter()
                .map(|slate| {
                    let mut dist_sum = 0.0_f64;
                    for i in 0..sample_k {
                        let ea = &movie_embeddings[slate[i] * embed_len..(slate[i] + 1) * embed_len];
                        for j in (i + 1)..sample_k {
                            let eb = &movie_embeddings[slate[j] * embed_len..(slate[j] + 1) * embed_len];
                            dist_sum += 1.0 - (cosine_similarity(ea, eb) as f64);
                        }
                    }
                    dist_sum / (num_pairs as f64)
                })
                .sum();
            total_rand_ild / (num_random_samples as f64)
        } else {
            0.0
        };

        // =================================================================
        // METRICS AGGREGATION & EXPORT
        // =================================================================
        let mut metrics_df = df!(
            "user_id" => user_ids,
            "user_tier" => user_tiers,
            "interlist_diversity" => &interlist_diversity_scores,
            "intralist_diversity" => &intralist_diversity_scores
        )?;

        let parquet_path = Path::new(parquet_output_dir).join(format!("diversity_metrics_k_{}_{}.parquet", k, tag));
        let mut file = File::create(&parquet_path)?;
        ParquetWriter::new(&mut file).finish(&mut metrics_df)?;

        let global_interlist = get_col_mean(&metrics_df, "interlist_diversity");
        let global_intralist = get_col_mean(&metrics_df, "intralist_diversity");

        // Analytical Expected Random Jaccard Floor: E[J_random] = K / (2M - K)
        let mean_jaccard = (1.0 - global_interlist).clamp(0.0, 1.0);
        let expected_random_jaccard =
            (k as f64) / ((2 * catalog_size).saturating_sub(k).max(1) as f64);
        let expected_random_iud = 1.0 - expected_random_jaccard;
        let jaccard_multiplier = mean_jaccard / expected_random_jaccard.max(1e-9);
        let ild_diversity_ratio = if random_ild > 1e-12 {
            global_intralist / random_ild
        } else {
            0.0
        };

        agg_res.insert(format!("interlist_diversity_mean_k_{}_{}", k, tag), global_interlist);
        agg_res.insert(format!("mean_jaccard_similarity_k_{}_{}", k, tag), mean_jaccard);
        agg_res.insert(format!("expected_random_jaccard_k_{}_{}", k, tag), expected_random_jaccard);
        agg_res.insert(format!("expected_random_iud_k_{}_{}", k, tag), expected_random_iud);
        agg_res.insert(format!("jaccard_multiplier_vs_random_k_{}_{}", k, tag), jaccard_multiplier);

        agg_res.insert(format!("intralist_diversity_mean_k_{}_{}", k, tag), global_intralist);
        agg_res.insert(format!("ild_random_baseline_k_{}_{}", k, tag), random_ild);
        agg_res.insert(format!("ild_diversity_ratio_k_{}_{}", k, tag), ild_diversity_ratio);

        for t in 0..=2 {
            let mask = metrics_df.column("user_tier")?.as_materialized_series().i32()?.equal(t as i32);
            let tier_df = metrics_df.filter(&mask)?;

            let t_inter = get_col_mean(&tier_df, "interlist_diversity");
            let t_intra = get_col_mean(&tier_df, "intralist_diversity");
            let t_jaccard = (1.0 - t_inter).clamp(0.0, 1.0);
            let t_jaccard_mult = t_jaccard / expected_random_jaccard.max(1e-9);
            let t_ild_ratio = if random_ild > 1e-12 { t_intra / random_ild } else { 0.0 };

            agg_res.insert(format!("interlist_diversity_mean_k_{}_user_tier_{}_{}", k, t, tag), t_inter);
            agg_res.insert(format!("mean_jaccard_similarity_k_{}_user_tier_{}_{}", k, t, tag), t_jaccard);
            agg_res.insert(format!("jaccard_multiplier_vs_random_k_{}_user_tier_{}_{}", k, t, tag), t_jaccard_mult);
            agg_res.insert(format!("intralist_diversity_mean_k_{}_user_tier_{}_{}", k, t, tag), t_intra);
            agg_res.insert(format!("ild_diversity_ratio_k_{}_user_tier_{}_{}", k, t, tag), t_ild_ratio);
        }

        // Automated Conclusions (Absolute + Random-Baseline Relative)
        if global_interlist > 0.90 {
            conclusions.push(format!("HIGH PERSONALIZATION ({}): Global Inter-list Diversity is {:.2}%. The model successfully delivers highly unique slates customized to individual users.", tag, global_interlist * 100.0));
        } else if global_interlist > 0.60 {
            conclusions.push(format!("MODERATE PERSONALIZATION ({}): Inter-list Diversity is {:.2}%. Users receive a mix of personalized items and global blockbusters.", tag, global_interlist * 100.0));
        } else {
            conclusions.push(format!("LOW PERSONALIZATION WARNING ({}): Inter-list Diversity is only {:.2}%. The model is serving almost identical slates to everyone, indicating severe popularity bias or catastrophic forgetting.", tag, global_interlist * 100.0));
        }

        if jaccard_multiplier >= 15.0 {
            conclusions.push(format!(
                "[HIGH CATALOG HOMOGENIZATION] ({}): Mean Jaccard overlap ({:.2}%) is {:.1}x higher than random chance ({:.2}%). Slates over-index on shared popular hubs.",
                tag, mean_jaccard * 100.0, jaccard_multiplier, expected_random_jaccard * 100.0
            ));
        } else if jaccard_multiplier >= 4.0 {
            conclusions.push(format!(
                "[MODERATE PERSONALIZATION VS RANDOM] ({}): Mean Jaccard overlap ({:.2}%) is {:.1}x random chance ({:.2}%). Slates share core popular hubs while retaining user-specific targeting.",
                tag, mean_jaccard * 100.0, jaccard_multiplier, expected_random_jaccard * 100.0
            ));
        } else {
            conclusions.push(format!(
                "[HYPER-PERSONALIZED SLATES] ({}): Mean Jaccard overlap ({:.2}%) aligns closely with random chance ({:.2}%, {:.1}x). Candidate slates are highly individualized across users.",
                tag, mean_jaccard * 100.0, expected_random_jaccard * 100.0, jaccard_multiplier
            ));
        }

        if global_intralist < 0.10 {
            conclusions.push(format!("MONOTONOUS SLATES ({}): Global Intra-list Diversity is very low ({:.2}). The model is recommending walls of virtually identical items (e.g., 20 Marvel movies in a row).", tag, global_intralist));
        } else if global_intralist > 0.35 {
            conclusions.push(format!("HIGH BREADTH ({}): Intra-list Diversity is high ({:.2}), indicating slates feature a wide variety of semantic genres/topics.", tag, global_intralist));
        }

        if random_ild > 0.0 {
            if ild_diversity_ratio < 0.20 {
                conclusions.push(format!(
                    "[EXTREME CLUSTERING] ({}): Model ILD ({:.4}) retains only {:.1}% of random catalog diversity ({:.4}). Risk of severe candidate bottlenecking into a single sub-genre.",
                    tag, global_intralist, ild_diversity_ratio * 100.0, random_ild
                ));
            } else if ild_diversity_ratio < 0.50 {
                conclusions.push(format!(
                    "[FOCUSED CANDIDATE POOL] ({}): Model ILD ({:.4}) retains {:.1}% of random catalog diversity ({:.4}), indicating coherent cluster targeting around user preferences.",
                    tag, global_intralist, ild_diversity_ratio * 100.0, random_ild
                ));
            } else {
                conclusions.push(format!(
                    "[BROAD CANDIDATE POOL] ({}): Model ILD ({:.4}) retains {:.1}% of random catalog diversity ({:.4}), spanning multiple distinct semantic regions in the embedding space.",
                    tag, global_intralist, ild_diversity_ratio * 100.0, random_ild
                ));
            }
        }

        // Tier 0 = Power users, Tier 2 = Light users
        let power_inter = *agg_res.get(&format!("interlist_diversity_mean_k_{}_user_tier_0_{}", k, tag)).unwrap_or(&0.0);
        let light_inter = *agg_res.get(&format!("interlist_diversity_mean_k_{}_user_tier_2_{}", k, tag)).unwrap_or(&0.0);

        if power_inter > light_inter + 0.05 {
            conclusions.push(format!("TIERED PERSONALIZATION ({}): Power users (Tier 0: {:.2}%) receive significantly more personalized (diverse) slates than Light users (Tier 2: {:.2}%), effectively leveraging their rich interaction histories.", tag, power_inter * 100.0, light_inter * 100.0));
        }

        assert_join_preserved_rows(n_users, metrics_df.height(), "_diversity_metrics:metrics_df");
        assert_unit_interval(global_interlist, "global_interlist", tag);
        assert!(
            global_intralist.is_finite() && (-1e-6..=2.0 + 1e-6).contains(&global_intralist),
            "[Invariant Failed: _diversity_metrics/{}] global_intralist out of [0, 2]: {}",
            tag, global_intralist
        );
        assert_all_finite(&agg_res, &format!("_diversity_metrics:{}", tag));

        Ok((agg_res, conclusions))
    }

    pub fn _embedding_hubness(
        k: usize,                    // either num_candidates or top_k
        _catalog_size: usize,
        ctx: &EvalDataContext,
        _user_gt_counts: &LazyFrame,  // [user_id, total_positives, gt_pos_tier_0, ...]
        user_ids: &[i32],            // shape: (n_users)
        user_embeddings: &[f32],     // shape (n_users * embed_len)
        neighbors: &[i32],           // shape: (n_users * k)
        parquet_output_dir: &str,
        #[allow(dead_code)]
        _summary_output_dir: &str,
        tag: &str,
    ) -> PolarsResult<(HashMap<String, f64>, Vec<String>)> {

        /*
        TwoTower embeddings:
           - relevant pairs should have good alignment, measured by coine sim or dot product
           - as a whole, all embeddings should be well distributed over the latent space.
             if the embeddings are normalized, the latent space is a hypersphere and the
             embeddings are on the surface of it.  negative pairs should have good separation
             and positive pairs should proximally close.
           - stratified partitions of the embeddings for movies by popularity or user by popularity
             should all be co-spatial too, that is, they share the same natural semantic clusters.
             The differences in spatial mappings on the hyper-sphere are from the latent
             meaning of the features (e.g. genre, occupation, city).
             - an error in popularity stratification can be seen as popular items being centrally
               clusters on the hypersphere with medium popular items a little further away and
               least popular items even further away from the central popular items.
               - to correct for such an error:
                  - log Q correction
                  - hard negative sampling
                  - temperature scaling
        Hubness:
           - an error in filling the embedding space where one sees that a small number of
             vector embeddings (hubs) are the nearest neighbors to the rest of the embeddings.
             This cone-like appearance should be avoided:
                - apply more regularization to avoid popularity bias, etc.
         */

        let mut agg_res: HashMap<String, f64> = HashMap::new();
        let mut conclusions: Vec<String> = Vec::new();
        let n_users = user_ids.len();

        let movie_embeddings: &[f32] = &ctx.movie_catalog_embs;
        let movie_id_offset_to_0 = ctx.movie_id_offset_to_0;
        let embed_len = ctx.tower_embed_len;

        // =================================================================
        // CALCULATE GLOBAL USER CENTROID
        // =================================================================
        // =================================================================
        // CALCULATE GLOBAL USER CENTROID
        // =================================================================
        let mut user_centroid_f64 = vec![0.0f64; embed_len];
        for chunk in user_embeddings.chunks_exact(embed_len) {
            for (i, &val) in chunk.iter().enumerate() {
                user_centroid_f64[i] += val as f64;
            }
        }
        let user_centroid: Vec<f32> = user_centroid_f64
            .into_iter()
            .map(|val| (val / n_users as f64) as f32)
            .collect();

        // =================================================================
        //ITEM-LEVEL HUBNESS (N_k & Centroid Proximity)
        // =================================================================

        let item_pop_lf = df!("movie_id" => neighbors)?.lazy()
            .group_by([col("movie_id")])
            .agg([len().alias("retrieval_count")]);

        let mut full_item_df = ctx.movie_tiers_df.clone()
            .select([col("movie_id").cast(DataType::Int32), col("movie_tier")])
            .left_join(item_pop_lf, col("movie_id"), col("movie_id"))
            .with_columns([col("retrieval_count").fill_null(lit(0u32))])
            .collect()?;

        let movie_ids_series = full_item_df.column("movie_id")?.cast(&DataType::Int32)?;
        let movie_ids_ca = movie_ids_series.i32()?;
        let mut similarities = Vec::with_capacity(movie_ids_ca.len());

        for opt_id in movie_ids_ca.iter() {
            let sim = if let Some(id) = opt_id {
                let raw_id = id as usize;
                let idx = raw_id - movie_id_offset_to_0;
                let start = idx * embed_len;

                if start + embed_len <= movie_embeddings.len() {
                    cosine_similarity(&movie_embeddings[start..(start + embed_len)], &user_centroid)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            similarities.push(sim as f64);
        }

        full_item_df.with_column(Column::from(Series::new("sim_to_user_centroid".into(), similarities)))?;

        // Export Item-Level stats to Parquet
        let item_parquet_path = Path::new(parquet_output_dir).join(format!("hubness_item_stats_k_{}_{}.parquet", k, tag));
        let mut file = File::create(&item_parquet_path)?;
        ParquetWriter::new(&mut file).finish(&mut full_item_df)?;

        // Delegate statistical math to the helper
        let counts_series = full_item_df.column("retrieval_count")?.cast(&DataType::Float64)?;
        let counts_ca = counts_series.f64()?;
        let sims_ca = full_item_df.column("sim_to_user_centroid")?.f64()?;

        let (skewness, max_nk, _mean_sim, pearson_r) = _calculate_hubness_stats(counts_ca, sims_ca);

        agg_res.insert(format!("hubness_skewness_k_{}_{}", k, tag), skewness);
        agg_res.insert(format!("hubness_max_nk_k_{}_{}", k, tag), max_nk);
        agg_res.insert(format!("hubness_centroid_corr_k_{}_{}", k, tag), pearson_r);

        // =================================================================
        // USER-LEVEL HUB EXPOSURE
        // =================================================================

        let repeated_users: Vec<i32> = user_ids.iter().flat_map(|&u| std::iter::repeat(u).take(k)).collect();
        let retrieval_df = df!(
            "user_id" => repeated_users,
            "movie_id" => neighbors
        )?.lazy();

        let mut user_hub_df = retrieval_df
            .left_join(full_item_df.clone().lazy(), col("movie_id"), col("movie_id"))
            .group_by([col("user_id")])
            .agg([
                col("retrieval_count").cast(DataType::Float64).mean().alias("avg_slate_nk"),
                col("sim_to_user_centroid").mean().alias("avg_slate_sim_to_centroid")
            ])
            .left_join(ctx.user_tiers_df.clone(), col("user_id"), col("user_id"))
            .collect()?;

        // Export User-Level stats to Parquet
        let user_parquet_path = Path::new(parquet_output_dir).join(format!("hubness_user_stats_k_{}_{}.parquet", k, tag));
        let mut file2 = File::create(&user_parquet_path)?;
        ParquetWriter::new(&mut file2).finish(&mut user_hub_df)?;

        // Stratify User-Level Metrics
        let extract_mean = |df: &DataFrame, c: &str| -> f64 {
            df.column(c).ok().and_then(|col| col.cast(&DataType::Float64).ok()).and_then(|col| col.f64().ok().map(|ca| ca.mean().unwrap_or(0.0))).unwrap_or(0.0)
        };

        agg_res.insert(format!("hub_exposure_mean_nk_k_{}_{}", k, tag), extract_mean(&user_hub_df, "avg_slate_nk"));
        agg_res.insert(format!("hub_exposure_mean_sim_k_{}_{}", k, tag), extract_mean(&user_hub_df, "avg_slate_sim_to_centroid"));

        for t in 0..=2 {
            let mask = user_hub_df.column("user_tier")?.as_materialized_series().i32()?.equal(t as i32);
            let tier_df = user_hub_df.filter(&mask)?;
            agg_res.insert(format!("hub_exposure_mean_nk_k_{}_user_tier_{}_{}", k, t, tag), extract_mean(&tier_df, "avg_slate_nk"));
        }

        // =================================================================
        // AUTOMATED CONCLUSIONS
        // =================================================================

        let max_nk_pct = (max_nk / n_users as f64) * 100.0;

        if skewness > 5.0 && pearson_r > 0.5 {
            conclusions.push(format!("SEVERE GEOMETRIC HUBNESS ({}): The retrieval distribution is highly skewed (Skewness: {:.1}), and retrieval frequency heavily correlates (r={:.2}) with proximity to the global user centroid. The space has collapsed into a few universal attractors.", tag, skewness, pearson_r));
        } else if skewness > 3.0 {
            conclusions.push(format!("MODERATE HUBNESS ({}): The retrieval distribution is moderately right-skewed (Skewness: {:.1}). A handful of items are dominating slates, but they are not strictly tied to the global user centroid (r={:.2}).", tag, skewness, pearson_r));
        } else {
            conclusions.push(format!("HEALTHY LATENT SPACE ({}): Skewness is low ({:.1}), indicating recommendation volume is naturally distributed without geometric black holes.", tag, skewness));
        }

        if max_nk_pct > 50.0 {
            conclusions.push(format!("CRITICAL HUB ALERT ({}): A single item was recommended to {:.1}% of all users. Review item embeddings for missing normalization or excessive popularity biases.", tag, max_nk_pct));
        }

        // Tier 0 = Power users, Tier 2 = Light users
        let power_exposure = *agg_res.get(&format!("hub_exposure_mean_nk_k_{}_user_tier_0_{}", k, tag)).unwrap_or(&0.0);
        let light_exposure = *agg_res.get(&format!("hub_exposure_mean_nk_k_{}_user_tier_2_{}", k, tag)).unwrap_or(&0.0);

        if power_exposure > light_exposure * 1.5 {
            conclusions.push(format!("TIERED HUB VULNERABILITY ({}): Power users (Tier 0 Avg N_k: {:.0}) are being aggressively funneled into hub items far more than Light users (Tier 2 Avg N_k: {:.0}). The dense history of Power users is pulling them into the center of the latent space.", tag, power_exposure, light_exposure));
        }

        assert_join_preserved_rows(n_users, user_hub_df.height(), "_embedding_hubness:user_hub_df");
        assert_all_finite(&agg_res, &format!("_embedding_hubness:{}", tag));

        Ok((agg_res, conclusions))
    }

    /// Calculates the Hubness statistics for a given distribution of retrieval counts
    /// and their associated geometric risk (e.g., distance to centroid or anisotropy score).
    ///
    /// Returns: (skewness, max_nk, mean_geometric_risk, pearson_correlation)
    pub fn _calculate_hubness_stats(
        counts_ca: &Float64Chunked,
        risk_ca: &Float64Chunked,
    ) -> (f64, f64, f64, f64) {

        let mean_nk = counts_ca.mean().unwrap_or(0.0);
        let std_nk = counts_ca.std(1).unwrap_or(0.0);
        let max_nk = counts_ca.max().unwrap_or(0.0);

        // 1. Compute 3rd standardized moment (Skewness) across the FULL catalog (including 0-count items)
        let mut skewness = 0.0;
        let mut n_counts = 0.0;
        if std_nk > 0.0 {
            for opt_nk in counts_ca.iter() {
                if let Some(nk) = opt_nk {
                    let z = (nk - mean_nk) / std_nk;
                    skewness += z * z * z;
                    n_counts += 1.0;
                }
            }
        }
        let final_skewness = if n_counts > 0.0 { skewness / n_counts } else { 0.0 };

        // 2. Compute mean_risk and Pearson correlation strictly over items with non-null risk
        //    (so unretrieved items in contextual_hubness do not inject dummy 0.0s)
        let valid_pairs: Vec<(f64, f64)> = counts_ca
            .iter()
            .zip(risk_ca.iter())
            .filter_map(|(opt_nk, opt_risk)| match (opt_nk, opt_risk) {
                (Some(nk), Some(risk)) => Some((nk, risk)),
                _ => None,
            })
            .collect();

        let n_valid = valid_pairs.len() as f64;
        if n_valid <= 1.0 {
            return (final_skewness, max_nk, 0.0, 0.0);
        }

        let mean_nk_valid = valid_pairs.iter().map(|(nk, _)| *nk).sum::<f64>() / n_valid;
        let mean_risk = valid_pairs.iter().map(|(_, r)| *r).sum::<f64>() / n_valid;

        let mut var_nk = 0.0;
        let mut var_risk = 0.0;
        let mut cov = 0.0;
        for &(nk, r) in &valid_pairs {
            let d_nk = nk - mean_nk_valid;
            let d_r = r - mean_risk;
            var_nk += d_nk * d_nk;
            var_risk += d_r * d_r;
            cov += d_nk * d_r;
        }
        let denom = (var_nk * var_risk).sqrt();
        let pearson_r = if denom > 1e-12 { cov / denom } else { 0.0 };

        (final_skewness, max_nk, mean_risk, pearson_r)
    }

    fn _metrics(
        k: usize,                    // either num_candidates or top_k
        catalog_size: usize,
        ctx: &EvalDataContext,
        user_gt_counts: &LazyFrame,  // [user_id, total_positives, gt_pos_tier_0, ...]
        user_ids: &[i32],            // shape: (n_users)
        user_embeddings: &[f32],     // shape (n_users * embed_len)
        neighbors: &[i32],           // shape: (n_users * k)
        parquet_output_dir: &str,
        summary_output_dir: &str,
        tag: &str,
    ) -> PolarsResult<(HashMap<String, f64>, Vec<String>)> {

        _metrics0(k, catalog_size,
            &ctx.pos_test_df, &ctx.movie_tiers_df, &ctx.user_tiers_df,
            user_gt_counts,
            user_ids, user_embeddings, neighbors, parquet_output_dir, summary_output_dir, tag)

    }


    /// Evaluates Retrieval or Ranker output and returns a tuple of (Metrics Dictionary, Conclusions List)
    /// Evaluates Retrieval or Ranker output and returns a tuple of (Metrics Dictionary, Conclusions List)
    fn _metrics0(
        k: usize,                    // either num_candidates or top_k
        catalog_size: usize,
        pos_test_df: &LazyFrame,
        movie_tiers_df: &LazyFrame,
        user_tiers_df: &LazyFrame,
        user_gt_counts: &LazyFrame,  // [user_id, total_positives, gt_pos_tier_0, ...]
        user_ids: &[i32],            // shape: (n_users)
        _user_embeddings: &[f32],    // shape (n_users * embed_len)
        neighbors: &[i32],           // shape: (n_users * k)
        parquet_output_dir: &str,
        _summary_output_dir: &str,
        tag: &str,
    ) -> PolarsResult<(HashMap<String, f64>, Vec<String>)> {

        let n_users = user_ids.len();

        // Build Base Metrics Data Structures (Expected baselines & IDCG Cache)
        let expected_random_recall = (k as f64) / (catalog_size as f64);
        let idcg_cache = build_idcg_cache(k);
        let expected_random_dcg_part1 = idcg_cache[k] / (catalog_size as f64);

        // Efficiently construct the flat retrieval DataFrame from vectors
        let repeated_users: Vec<i32> = user_ids.iter()
            .flat_map(|&u| std::iter::repeat(u).take(k))
            .collect();

        let ranks: Vec<i32> = (0..n_users)
            .flat_map(|_| 1..=k as i32)
            .collect();

        let retrieval_df = df!(
            "user_id" => repeated_users,
            "movie_id" => neighbors,
            "rank" => ranks,
        )?.lazy();

        // Standardize join key types to Int32 to prevent Polars schema mismatch errors
        let pos_test_clean = pos_test_df.clone().with_columns([
            col("user_id").cast(DataType::Int32),
            col("movie_id").cast(DataType::Int32),
        ]);
        let movie_tiers_clean = movie_tiers_df.clone().with_columns([
            col("movie_id").cast(DataType::Int32),
            col("movie_tier").cast(DataType::Int32),
        ]);

        // Join with truth datasets
        let joined_lf = retrieval_df
            .join_builder()
            .with(pos_test_clean)
            .left_on([col("user_id"), col("movie_id")])
            .right_on([col("user_id"), col("movie_id")])
            .how(JoinType::Left)
            .finish()
            .left_join(movie_tiers_clean, col("movie_id"), col("movie_id"));

        // Construct Aggregation Expressions
        // Note: Use `.max()` instead of `.first()` for Reciprocal Rank (`1.0 / rank`)
        // because hash joins do not preserve row order by `rank`, and `max(1/rank) == 1/min(rank)`.
        let is_hit = col("rating").is_not_null();
        let dcg_expr = lit(1.0) / (col("rank").cast(DataType::Float64) + lit(1.0)).log(lit(2.0));
        let rr_expr = lit(1.0) / col("rank").cast(DataType::Float64);

        let mut agg_exprs = vec![
            is_hit.clone().sum().alias("hits_global"),
            dcg_expr.clone().filter(is_hit.clone()).sum().alias("dcg_global"),
            rr_expr.clone().filter(is_hit.clone()).max().fill_null(lit(0.0)).alias("rr_global"),
        ];

        for t in 0..=2 {
            let tier_hit = is_hit.clone().and(col("movie_tier").eq(lit(t)));
            agg_exprs.push(tier_hit.clone().sum().alias(format!("hits_tier_{}", t)));
            agg_exprs.push(dcg_expr.clone().filter(tier_hit.clone()).sum().alias(format!("dcg_tier_{}", t)));
            agg_exprs.push(rr_expr.clone().filter(tier_hit).max().alias(format!("rr_tier_raw_{}", t)));
        }

        // Group by User ID and Apply Metrics
        let metrics_lf = joined_lf
            .group_by([col("user_id")])
            .agg(agg_exprs)
            .left_join(user_tiers_df.clone(), col("user_id"), col("user_id"))
            .inner_join(user_gt_counts.clone(), col("user_id"), col("user_id"));

        // Extract IDCG cache logic into a map closure
        let idcg_cache_clone = idcg_cache.clone();
        let apply_idcg = move |col: Column| -> PolarsResult<Column> {
            let s = col.as_materialized_series().cast(&DataType::UInt32)?;
            let ca = s.u32()?;
            let out: Float64Chunked = ca.iter().map(|opt_val| {
                let count = opt_val.unwrap_or(0) as usize;
                Some(idcg_cache_clone[count.min(k)])
            }).collect();
            Ok(Column::from(out.into_series()))
        };

        let mut col_exprs = vec![
            // Global base metrics
            col("total_positives")
                .map(
                    apply_idcg.clone(),
                    |_, f| Ok(Field::new(f.name().clone(), DataType::Float64))
                )
                .alias("idcg_global"),
            (col("hits_global").cast(DataType::Float64) / col("total_positives").cast(DataType::Float64)).alias("recall_global"),
            (col("hits_global").cast(DataType::Float64) / lit(k as f64)).alias("precision_global"),

            // Random baselines
            lit(expected_random_recall).alias("expected_random_recall"),
            (col("total_positives").cast(DataType::Float64) / lit(catalog_size as f64)).alias("expected_random_precision"),
        ];

        // Create a second vector for expressions that depend on the columns created above
        let mut ndcg_exprs = vec![
            (col("dcg_global") / col("idcg_global")).fill_nan(lit(0.0)).alias("ndcg_global"),
            (col("total_positives").cast(DataType::Float64) * lit(expected_random_dcg_part1) / col("idcg_global"))
                .alias("expected_random_ndcg"),
        ];

        // Add Movie Tier specific derivations (masked to users who actually have gt_pos_tier_{t} > 0)
        for t in 0..=2 {
            let gt_col = format!("gt_pos_tier_{}", t);
            let idcg_col = format!("idcg_tier_{}", t);

            // PHASE 1: Add to col_exprs
            col_exprs.push(
                when(col(&gt_col).gt(lit(0)))
                    .then(col(&gt_col).map(
                        apply_idcg.clone(),
                        |_, f| Ok(Field::new(f.name().clone(), DataType::Float64))
                    ))
                    .otherwise(lit(Null{}))
                    .alias(&idcg_col)
            );

            col_exprs.push(
                when(col(&gt_col).gt(lit(0)))
                    .then(col(&format!("hits_tier_{}", t)).cast(DataType::Float64) / col(&gt_col).cast(DataType::Float64))
                    .otherwise(lit(Null{}))
                    .alias(format!("recall_tier_{}", t))
            );

            col_exprs.push(
                when(col(&gt_col).gt(lit(0)))
                    .then(col(&format!("hits_tier_{}", t)).cast(DataType::Float64) / lit(k as f64))
                    .otherwise(lit(Null{}))
                    .alias(format!("precision_tier_{}", t))
            );

            col_exprs.push(
                when(col(&gt_col).gt(lit(0)))
                    .then(col(&format!("rr_tier_raw_{}", t)).fill_null(lit(0.0)))
                    .otherwise(lit(Null{}))
                    .alias(format!("rr_tier_{}", t))
            );

            // PHASE 2: Add dependent calculations to ndcg_exprs
            ndcg_exprs.push(
                when(col(&idcg_col).is_not_null())
                    .then(col(&format!("dcg_tier_{}", t)) / col(&idcg_col))
                    .otherwise(lit(Null{}))
                    .fill_nan(lit(0.0))
                    .alias(format!("ndcg_tier_{}", t))
            );
        }

        // Apply calculations in two sequential steps using `ndcg_exprs`
        let mut metrics_df = metrics_lf
            .with_columns(col_exprs)
            .with_columns(ndcg_exprs)
            .collect()?;

        // Write to Parquet
        let parquet_path = Path::new(parquet_output_dir).join(format!("stratified_metrics_top_{}_{}.parquet", k, tag));
        let mut file = File::create(&parquet_path)?;
        ParquetWriter::new(&mut file).finish(&mut metrics_df)?;

        // Extract Aggregated Results into HashMap
        let mut agg_res = HashMap::new();
        agg_res.insert("n_samples_global".to_string(), metrics_df.height() as f64);

        agg_res.insert(format!("recall_at_{}_mean", k), get_col_mean(&metrics_df, "recall_global"));
        agg_res.insert(format!("recall_at_{}_std", k), get_col_std(&metrics_df, "recall_global"));
        agg_res.insert(format!("precision_at_{}_mean", k), get_col_mean(&metrics_df, "precision_global"));
        agg_res.insert(format!("precision_at_{}_std", k), get_col_std(&metrics_df, "precision_global"));
        agg_res.insert(format!("ndcg_at_{}_mean", k), get_col_mean(&metrics_df, "ndcg_global"));
        agg_res.insert(format!("ndcg_at_{}_std", k), get_col_std(&metrics_df, "ndcg_global"));
        agg_res.insert(format!("mrr_at_{}_mean", k), get_col_mean(&metrics_df, "rr_global"));
        agg_res.insert(format!("mrr_at_{}_std", k), get_col_std(&metrics_df, "rr_global"));

        agg_res.insert(format!("recall_at_{}_mean_random", k), get_col_mean(&metrics_df, "expected_random_recall"));
        agg_res.insert(format!("precision_at_{}_mean_random", k), get_col_mean(&metrics_df, "expected_random_precision"));
        agg_res.insert(format!("ndcg_at_{}_mean_random", k), get_col_mean(&metrics_df, "expected_random_ndcg"));

        // User Tier & Movie Tier Extractions
        for t in 0..=2 {
            let mask = metrics_df
                .column("user_tier")?
                .as_materialized_series()
                .i32()?
                .equal(t as i32);

            let filtered_df = metrics_df.filter(&mask)?;

            agg_res.insert(format!("n_samples_user_tier_{}", t), filtered_df.height() as f64);
            agg_res.insert(format!("recall_at_{}_mean_user_tier_{}", k, t), get_col_mean(&filtered_df, "recall_global"));
            agg_res.insert(format!("recall_at_{}_std_user_tier_{}", k, t), get_col_std(&filtered_df, "recall_global"));
            agg_res.insert(format!("precision_at_{}_mean_user_tier_{}", k, t), get_col_mean(&filtered_df, "precision_global"));
            agg_res.insert(format!("precision_at_{}_std_user_tier_{}", k, t), get_col_std(&filtered_df, "precision_global"));
            agg_res.insert(format!("ndcg_at_{}_mean_user_tier_{}", k, t), get_col_mean(&filtered_df, "ndcg_global"));
            agg_res.insert(format!("ndcg_at_{}_std_user_tier_{}", k, t), get_col_std(&filtered_df, "ndcg_global"));
            agg_res.insert(format!("mrr_at_{}_mean_user_tier_{}", k, t), get_col_mean(&filtered_df, "rr_global"));
            agg_res.insert(format!("mrr_at_{}_std_user_tier_{}", k, t), get_col_std(&filtered_df, "rr_global"));

            // Movie Tier Extractions (automatically ignores Null rows where gt_pos_tier_{t} == 0)
            let recall_col = format!("recall_tier_{}", t);
            let n_movie_samples = metrics_df.column(&recall_col)?.is_not_null().sum().unwrap_or(0);

            agg_res.insert(format!("n_samples_movie_tier_{}", t), n_movie_samples as f64);
            agg_res.insert(format!("recall_at_{}_mean_movie_tier_{}", k, t), get_col_mean(&metrics_df, &recall_col));
            agg_res.insert(format!("precision_at_{}_mean_movie_tier_{}", k, t), get_col_mean(&metrics_df, &format!("precision_tier_{}", t)));
            agg_res.insert(format!("ndcg_at_{}_mean_movie_tier_{}", k, t), get_col_mean(&metrics_df, &format!("ndcg_tier_{}", t)));
            agg_res.insert(format!("mrr_at_{}_mean_movie_tier_{}", k, t), get_col_mean(&metrics_df, &format!("rr_tier_{}", t)));
        }

        //  Generate Automated Conclusions
        let mut conclusions = Vec::new();

        let global_recall = *agg_res.get(&format!("recall_at_{}_mean", k)).unwrap_or(&0.0);
        let random_recall = *agg_res.get(&format!("recall_at_{}_mean_random", k)).unwrap_or(&0.0);
        let global_precision = *agg_res.get(&format!("precision_at_{}_mean", k)).unwrap_or(&0.0);
        let random_precision = *agg_res.get(&format!("precision_at_{}_mean_random", k)).unwrap_or(&0.0);

        if global_recall > random_recall * 3.0 {
            conclusions.push(format!("STRONG RECALL LIFT: Global Recall@{} ({:.1}%) heavily outperforms the random expected baseline ({:.1}%). The candidate generator is extracting meaningful semantic signal.", k, global_recall * 100.0, random_recall * 100.0));
        } else if global_recall > random_recall {
            conclusions.push(format!("MODERATE RECALL LIFT: Global Recall@{} ({:.1}%) beats the random baseline ({:.1}%), but there is room for improvement.", k, global_recall * 100.0, random_recall * 100.0));
        } else {
            conclusions.push("RECALL FAILURE: The model fails to outperform a random candidate generator on Recall.".to_string());
        }

        if global_precision > random_precision * 3.0 {
            conclusions.push(format!("STRONG PRECISION LIFT: Global Precision@{} ({:.2}%) heavily outperforms the random expected precision ({:.2}%), indicating high density of relevant items in the retrieved slates.", k, global_precision * 100.0, random_precision * 100.0));
        } else if global_precision > random_precision {
            conclusions.push(format!("MODERATE PRECISION LIFT: Global Precision@{} ({:.2}%) is better than random ({:.2}%), suggesting basic relevance filtering is functioning.", k, global_precision * 100.0, random_precision * 100.0));
        } else {
            conclusions.push("PRECISION FAILURE: The model retrieves slates with the same or worse precision than a completely random draw.".to_string());
        }

        let global_mrr = *agg_res.get(&format!("mrr_at_{}_mean", k)).unwrap_or(&0.0);
        if global_mrr > 0.50 {
            conclusions.push(format!("EXCELLENT SURFACING SPEED: Global MRR@{} is {:.2}, meaning the first relevant recommendation appears, on average, within the top 2 slots.", k, global_mrr));
        } else if global_mrr > 0.20 {
            conclusions.push(format!("MODERATE SURFACING SPEED: Global MRR@{} is {:.2}, meaning the first relevant recommendation typically appears within the top 5 slots.", k, global_mrr));
        } else {
            conclusions.push(format!("SLOW SURFACING WARNING: Global MRR@{} is heavily degraded ({:.2}), indicating users must scroll significantly to find the first relevant item.", k, global_mrr));
        }

        // User Tiers: Tier 0 = Power Users (top 20%), Tier 2 = Light Users (bottom 20%)
        let recall_power = *agg_res.get(&format!("recall_at_{}_mean_user_tier_0", k)).unwrap_or(&0.0);
        let recall_light = *agg_res.get(&format!("recall_at_{}_mean_user_tier_2", k)).unwrap_or(&0.0);

        if recall_power > recall_light * 1.5 {
            conclusions.push(format!("EXCELLENT HISTORY UTILIZATION: Power users (Tier 0 Recall: {:.1}%) perform massively better than light users (Tier 2 Recall: {:.1}%). The model successfully translates rich interaction histories into highly relevant slates.", recall_power * 100.0, recall_light * 100.0));
        } else if recall_power > recall_light {
            conclusions.push(format!("MODERATE HISTORY UTILIZATION: Power users (Tier 0: {:.1}%) see better recall than light users (Tier 2: {:.1}%).", recall_power * 100.0, recall_light * 100.0));
        } else {
            conclusions.push(format!("STRONG LIGHT-USER GENERALIZATION: Light/niche users (Tier 2 Recall: {:.1}%) achieve recall comparable to or exceeding power users (Tier 0 Recall: {:.1}%).", recall_light * 100.0, recall_power * 100.0));
        }

        let ndcg_power = *agg_res.get(&format!("ndcg_at_{}_mean_user_tier_0", k)).unwrap_or(&0.0);
        let ndcg_light = *agg_res.get(&format!("ndcg_at_{}_mean_user_tier_2", k)).unwrap_or(&0.0);

        if ndcg_power > ndcg_light {
            conclusions.push(format!("HEALTHY RANKING STRATIFICATION: NDCG is higher for power users (Tier 0: {:.2}% vs Tier 2: {:.2}%). The model not only retrieves the right items for power users but places them higher in the slate.", ndcg_power * 100.0, ndcg_light * 100.0));
        } else {
            conclusions.push(format!("STRONG NICHE USER RANKING: Light/niche users achieve strong top-K ranking quality (Tier 2 NDCG: {:.2}% vs Tier 0: {:.2}%).", ndcg_light * 100.0, ndcg_power * 100.0));
        }

        // Movie Tiers: Tier 0 = Head/Popular (top 20%), Tier 2 = Tail/Niche (bottom 20%)
        let ndcg_head = *agg_res.get(&format!("ndcg_at_{}_mean_movie_tier_0", k)).unwrap_or(&0.0);
        let ndcg_tail = *agg_res.get(&format!("ndcg_at_{}_mean_movie_tier_2", k)).unwrap_or(&0.0);

        if ndcg_head > ndcg_tail * 1.5 {
            conclusions.push(format!("POPULARITY BIAS DETECTED: Ranking quality heavily favors head/popular movies (Tier 0 NDCG: {:.2}%) compared to long-tail/niche items (Tier 2 NDCG: {:.2}%).", ndcg_head * 100.0, ndcg_tail * 100.0));
        } else if ndcg_tail > ndcg_head {
            conclusions.push(format!("STRONG LONG-TAIL PERFORMANCE: Model successfully surfaces and ranks niche/long-tail items (Tier 2 NDCG: {:.2}%) effectively relative to popular head items (Tier 0 NDCG: {:.2}%).", ndcg_tail * 100.0, ndcg_head * 100.0));
        } else {
            conclusions.push(format!("BALANCED ITEM TIER RANKING: NDCG performance remains consistent across movie tiers (Head Tier 0: {:.2}%, Tail Tier 2: {:.2}%), indicating stable retrieval across popular and long-tail catalogs.", ndcg_head * 100.0, ndcg_tail * 100.0));
        }

        assert!(
            metrics_df.height() <= n_users,
            "[Join Cardinality Invariant Failed: _metrics0/{}] metrics_df rows ({}) > n_users ({})",
            tag, metrics_df.height(), n_users
        );
        for metric_key in [
            format!("recall_at_{}_mean", k),
            format!("precision_at_{}_mean", k),
            format!("ndcg_at_{}_mean", k),
            format!("mrr_at_{}_mean", k),
        ] {
            if let Some(&val) = agg_res.get(&metric_key) {
                assert_unit_interval(val, &metric_key, tag);
            }
        }
        assert_all_finite(&agg_res, &format!("_metrics0:{}", tag));

        Ok((agg_res, conclusions))
    }

    /// Helper function to pre-calculate IDCG values up to K.
    /// idcg_cache[n] = sum(1/log2(r+1)) for r=1..=n
    fn build_idcg_cache(top_k: usize) -> Vec<f64> {
        let mut cache = vec![0.0; top_k + 1];
        let mut current_idcg = 0.0;
        for r in 1..=top_k {
            current_idcg += 1.0 / ((r as f64) + 1.0).log2();
            cache[r] = current_idcg;
        }
        cache
    }

    /// Helper to safely extract a scalar mean from a DataFrame column
    fn get_col_mean(df: &DataFrame, col_name: &str) -> f64 {
        df.column(col_name)
            .and_then(|c| c.cast(&DataType::Float64))
            .and_then(|c| c.f64().map(|ca| ca.mean().unwrap_or(0.0)))
            .unwrap_or(0.0)
    }

    /// Helper to safely extract a scalar std deviation from a DataFrame column
    fn get_col_std(df: &DataFrame, col_name: &str) -> f64 {
        df.column(col_name)
            .and_then(|c| c.cast(&DataType::Float64))
            // std(1) calculates sample standard deviation (N-1) natively
            .and_then(|c| c.f64().map(|ca| ca.std(1).unwrap_or(0.0)))
            .unwrap_or(0.0)
    }

    /// Calculates the cosine similarity between two dense vectors.
    /// Returns a value between -1.0 and 1.0 (or 0.0 if either vector is completely empty/zero).
    #[inline]
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        debug_assert_eq!(a.len(), b.len(), "Vectors must be of the same length");

        let mut dot_product = 0.0;
        let mut norm_a_sq = 0.0;
        let mut norm_b_sq = 0.0;

        // Using .iter().zip() allows the Rust compiler (LLVM) to auto-vectorize
        // this loop into SIMD instructions for massive performance gains.
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot_product += x * y;
            norm_a_sq += x * x;
            norm_b_sq += y * y;
        }

        if norm_a_sq == 0.0 || norm_b_sq == 0.0 {
            0.0
        } else {
            dot_product / (norm_a_sq.sqrt() * norm_b_sq.sqrt())
        }
    }


    // =========================================================================
    // CROSS-METRIC ANALYSIS (STAGE-1 / STAGE-2 / STAGE-3 AWARE)
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    async fn cross_metric_analysis(
        analysis_type: AnalysisType,
        base_metrics: &serde_json::Value,
        coverage: &serde_json::Value,
        _pop_bias: &serde_json::Value,
        diversity: &serde_json::Value,
        emb_hubness: &serde_json::Value,
        ctx_hubness: Option<&serde_json::Value>,
        rank_agreement_s1_s2: Option<&serde_json::Value>,
        rank_agreement_s2_s3: Option<&serde_json::Value>,
        reranker_diagnostics: Option<&serde_json::Value>,
        cold_start_movies: &serde_json::Value,
        cold_start_users: &serde_json::Value,
        num_candidates: usize,
        ranker_top_k: usize,
        reranker_top_k_opt: Option<usize>,
        summary_output_dir: &str,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        let tag_ret_100 = format!("retrieval_ann_{}", num_candidates);
        let tag_ret_20 = format!("retrieval_ann_{}", ranker_top_k);
        let tag_rnk_20 = format!("ranker_{}", ranker_top_k);

        let tag_cs_mov_ret_100 = format!("retrieval_ann_{}_cold_start_movies", num_candidates);
        let tag_cs_mov_ret_20 = format!("retrieval_ann_{}_cold_start_movies", ranker_top_k);
        let tag_cs_mov_rnk_20 = format!("ranker_{}_cold_start_movies", ranker_top_k);

        let tag_cs_usr_ret_100 = format!("retrieval_ann_{}_cold_start_users", num_candidates);
        let tag_cs_usr_ret_20 = format!("retrieval_ann_{}_cold_start_users", ranker_top_k);
        let tag_cs_usr_rnk_20 = format!("ranker_{}_cold_start_users", ranker_top_k);

        let extract = |json: &serde_json::Value, tag: &str, metric: &str| -> f64 {
            json.get(tag)
                .and_then(|t| t.get("metrics"))
                .and_then(|m| m.get(metric))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
        };

        let mut conclusions = Vec::new();

        // 1. Stage-1 Funnel Retention (Retriever @100 vs Retriever @20)
        let recall_100 = extract(base_metrics, &tag_ret_100, &format!("recall_at_{}_mean", num_candidates));
        let recall_20 = extract(base_metrics, &tag_ret_20, &format!("recall_at_{}_mean", ranker_top_k));

        if recall_20 > 0.0 && recall_100 > 0.0 {
            let retention = (recall_20 / recall_100) * 100.0;
            conclusions.push(format!(
                "FUNNEL RETENTION: Shrinking the Stage-1 candidate pool from {} to {} retains {:.1}% of the recall (Recall drops from {:.2}% to {:.2}%).",
                num_candidates, ranker_top_k, retention, recall_100 * 100.0, recall_20 * 100.0
            ));
        }

        // 2. Stage-2 Ranker vs. Retriever Lift
        let ndcg_ret_20 = extract(base_metrics, &tag_ret_20, &format!("ndcg_at_{}_mean", ranker_top_k));
        let ndcg_rnk_20 = extract(base_metrics, &tag_rnk_20, &format!("ndcg_at_{}_mean", ranker_top_k));
        let mut ndcg_lift = 0.0;

        if analysis_type.includes_stage2() {
            let mrr_ret_20 = extract(base_metrics, &tag_ret_20, &format!("mrr_at_{}_mean", ranker_top_k));
            let mrr_rnk_20 = extract(base_metrics, &tag_rnk_20, &format!("mrr_at_{}_mean", ranker_top_k));

            if mrr_ret_20 > 0.0 {
                let mrr_lift = ((mrr_rnk_20 - mrr_ret_20) / mrr_ret_20) * 100.0;
                if mrr_lift > 5.0 {
                    conclusions.push(format!(
                        "STAGE-2 SURFACING SPEED LIFT: Ranker improved MRR@{} by {:.1}% ({:.4} -> {:.4}).",
                        ranker_top_k, mrr_lift, mrr_ret_20, mrr_rnk_20
                    ));
                } else if mrr_lift < -2.0 {
                    conclusions.push(format!(
                        "STAGE-2 SURFACING SPEED DEGRADATION: Ranker degraded MRR@{} by {:.1}% ({:.4} -> {:.4}).",
                        ranker_top_k, mrr_lift.abs(), mrr_ret_20, mrr_rnk_20
                    ));
                } else {
                    conclusions.push(format!(
                        "STAGE-2 SURFACING SPEED NEUTRAL: Ranker MRR@{} ({:.4}) matches Retriever ({:.4}).",
                        ranker_top_k, mrr_rnk_20, mrr_ret_20
                    ));
                }
            }

            if ndcg_ret_20 > 0.0 {
                ndcg_lift = ((ndcg_rnk_20 - ndcg_ret_20) / ndcg_ret_20) * 100.0;
                if ndcg_lift > 5.0 {
                    conclusions.push(format!(
                        "STAGE-2 RANKER LIFT: Ranker improved NDCG@{} by {:.1}% over pure retrieval ({:.4} -> {:.4}).",
                        ranker_top_k, ndcg_lift, ndcg_ret_20, ndcg_rnk_20
                    ));
                } else if ndcg_lift < -2.0 {
                    conclusions.push(format!(
                        "STAGE-2 RANKER DEGRADATION: Ranker degraded NDCG@{} by {:.1}% ({:.4} -> {:.4}).",
                        ranker_top_k, ndcg_lift.abs(), ndcg_ret_20, ndcg_rnk_20
                    ));
                } else {
                    conclusions.push(format!(
                        "STAGE-2 RANKER NEUTRAL: Ranker provided negligible NDCG@{} lift ({:+.1}%) over pure retrieval.",
                        ranker_top_k, ndcg_lift
                    ));
                }
            }

            if let Some(ra) = rank_agreement_s1_s2 {
                let overlap = ra
                    .get("metrics")
                    .and_then(|m| m.get(&format!("mean_overlap_at_{}", ranker_top_k)))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                if overlap > 0.0 && ndcg_lift < 0.0 {
                    conclusions.push(format!(
                        "STAGE-2 CHURN VS LIFT DEGRADATION: Ranker retains {:.1}% of Retriever's slate while hurting NDCG ({:+.1}%).",
                        overlap * 100.0, ndcg_lift
                    ));
                } else if overlap < 0.40 && ndcg_lift > 5.0 {
                    conclusions.push(format!(
                        "STAGE-2 SUCCESSFUL FILTERING: Ranker filtered out {:.1}% of Retriever's items, delivering {:+.1}% NDCG lift.",
                        (1.0 - overlap) * 100.0, ndcg_lift
                    ));
                }
            }

            let cov_ret_20 = extract(coverage, &tag_ret_20, &format!("coverage_at_{}_full_{}", ranker_top_k, tag_ret_20));
            let cov_rnk_20 = extract(coverage, &tag_rnk_20, &format!("coverage_at_{}_full_{}", ranker_top_k, tag_rnk_20));
            if cov_ret_20 > 0.0 {
                let cov_cost = ((cov_rnk_20 - cov_ret_20) / cov_ret_20) * 100.0;
                if cov_cost < -15.0 {
                    conclusions.push(format!(
                        "STAGE-2 COVERAGE COLLAPSE: Ranker sacrificed {:.1}% of Retriever's catalog coverage.",
                        cov_cost.abs()
                    ));
                }
            }

            // Root cause correlations (Gini vs Contextual Hubness)
            let gini_rnk_20 = extract(coverage, &tag_rnk_20, &format!("gini_at_{}_full_{}", ranker_top_k, tag_rnk_20));
            let div_rnk_20 = extract(diversity, &tag_rnk_20, &format!("interlist_diversity_mean_k_{}_{}", ranker_top_k, tag_rnk_20));
            let ctx_hub_corr = ctx_hubness
                .and_then(|c| c.get("metrics"))
                .and_then(|m| m.get(format!("ctx_hubness_centroid_corr_ranker_contextual_k_{}", ranker_top_k)))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let emb_hub_corr = extract(emb_hubness, &tag_ret_100, &format!("hubness_centroid_corr_k_{}_{}", num_candidates, tag_ret_100));

            if gini_rnk_20 > 0.80 {
                if ctx_hub_corr > 0.40 {
                    conclusions.push(format!(
                        "RANKER DIAGNOSIS (STRUCTURAL BIAS): Severe popularity bias (Gini: {:.2}) correlates with contextual hubness (r={:.2}).",
                        gini_rnk_20, ctx_hub_corr
                    ));
                } else {
                    conclusions.push(format!(
                        "RANKER DIAGNOSIS (ORGANIC BIAS): High popularity bias (Gini: {:.2}), not driven by geometric hubness (r={:.2}).",
                        gini_rnk_20, ctx_hub_corr
                    ));
                }
            }

            if div_rnk_20 < 0.50 && emb_hub_corr > 0.40 {
                conclusions.push(format!(
                    "RETRIEVER DIAGNOSIS (POISONED POOL): Poor Ranker inter-list diversity ({:.1}%) is likely inherited from Retriever hubness (r={:.2}).",
                    div_rnk_20 * 100.0, emb_hub_corr
                ));
            }
        } else {
            // Stage-1-only root-cause correlation
            let div_ret_20 = extract(diversity, &tag_ret_20, &format!("interlist_diversity_mean_k_{}_{}", ranker_top_k, tag_ret_20));
            let emb_hub_corr = extract(emb_hubness, &tag_ret_100, &format!("hubness_centroid_corr_k_{}_{}", num_candidates, tag_ret_100));
            if div_ret_20 < 0.50 && emb_hub_corr > 0.40 {
                conclusions.push(format!(
                    "STAGE-1 HUBNESS ALERT: Low Retriever@{} inter-list diversity ({:.1}%) coincides with universal geometric hubs (r={:.2}).",
                    ranker_top_k, div_ret_20 * 100.0, emb_hub_corr
                ));
            }
        }

        // 3. Stage-3 Reranker vs. Stage-2 Ranker Lift (only for Stage1Stage2Stage3)
        if analysis_type.includes_stage3() {
            if let Some(rr_k) = reranker_top_k_opt {
                let tag_rnk_rr = format!("ranker_{}", rr_k);
                let tag_rr = format!("reranker_{}", rr_k);
                let ndcg_s2_rr = extract(base_metrics, &tag_rnk_rr, &format!("ndcg_at_{}_mean", rr_k));
                let ndcg_s3_rr = extract(base_metrics, &tag_rr, &format!("ndcg_at_{}_mean", rr_k));
                let mrr_s2_rr = extract(base_metrics, &tag_rnk_rr, &format!("mrr_at_{}_mean", rr_k));
                let mrr_s3_rr = extract(base_metrics, &tag_rr, &format!("mrr_at_{}_mean", rr_k));

                let mut rr_ndcg_lift = 0.0;
                if ndcg_s2_rr > 0.0 {
                    rr_ndcg_lift = ((ndcg_s3_rr - ndcg_s2_rr) / ndcg_s2_rr) * 100.0;
                    let rr_mrr_lift = if mrr_s2_rr > 0.0 {
                        ((mrr_s3_rr - mrr_s2_rr) / mrr_s2_rr) * 100.0
                    } else {
                        0.0
                    };
                    if rr_ndcg_lift > 2.0 {
                        conclusions.push(format!(
                            "STAGE-3 RERANKER LIFT: Qwen2.5 improved NDCG@{} by {:+.1}% ({:.4} -> {:.4}) and MRR@{} by {:+.1}% ({:.4} -> {:.4}) over Stage-2.",
                            rr_k, rr_ndcg_lift, ndcg_s2_rr, ndcg_s3_rr, rr_k, rr_mrr_lift, mrr_s2_rr, mrr_s3_rr
                        ));
                    } else if rr_ndcg_lift < -2.0 {
                        conclusions.push(format!(
                            "STAGE-3 RERANKER DEGRADATION: Qwen2.5 degraded NDCG@{} by {:.1}% ({:.4} -> {:.4}) and MRR@{} by {:+.1}% vs Stage-2.",
                            rr_k, rr_ndcg_lift.abs(), ndcg_s2_rr, ndcg_s3_rr, rr_k, rr_mrr_lift
                        ));
                    } else {
                        conclusions.push(format!(
                            "STAGE-3 RERANKER NEUTRAL: Qwen2.5 NDCG@{} ({:.4}) is within +/-2% of Stage-2 ({:.4}, {:+.1}%).",
                            rr_k, ndcg_s3_rr, ndcg_s2_rr, rr_ndcg_lift
                        ));
                    }
                }

                if let Some(ra_s3) = rank_agreement_s2_s3 {
                    let overlap_s3 = ra_s3
                        .get("metrics")
                        .and_then(|m| m.get(&format!("mean_overlap_at_{}", rr_k)))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    if overlap_s3 > 0.0 && rr_ndcg_lift < -2.0 {
                        conclusions.push(format!(
                            "STAGE-3 CHURN VS LIFT WARNING: Reranker replaced {:.1}% of Stage-2 Top-{} items while degrading NDCG ({:+.1}%).",
                            (1.0 - overlap_s3) * 100.0, rr_k, rr_ndcg_lift
                        ));
                    } else if overlap_s3 < 0.70 && rr_ndcg_lift > 2.0 {
                        conclusions.push(format!(
                            "STAGE-3 EFFECTIVE RE-ORDERING: Reranker replaced {:.1}% of Stage-2 Top-{} items and produced {:+.1}% NDCG lift.",
                            (1.0 - overlap_s3) * 100.0, rr_k, rr_ndcg_lift
                        ));
                    }
                }

                if let Some(rr_diag) = reranker_diagnostics {
                    if let Some(net_win) = rr_diag
                        .get("metrics")
                        .and_then(|m| m.get("reranked_only_net_win_rate_vs_s2"))
                        .and_then(|v| v.as_f64())
                    {
                        conclusions.push(format!(
                            "STAGE-3 QUERY-LEVEL NET WIN RATE (Reranked-Only Cohort): {:+.1}% vs Stage-2@{}.",
                            net_win * 100.0, rr_k
                        ));
                    }
                }

                // Cold-start movie Stage-3 lift
                let cs_mov_s2_rr = extract(
                    cold_start_movies,
                    &format!("ranker_{}_cold_start_movies", rr_k),
                    &format!("ndcg_at_{}_mean", rr_k),
                );
                let cs_mov_s3_rr = extract(
                    cold_start_movies,
                    &format!("reranker_{}_cold_start_movies", rr_k),
                    &format!("ndcg_at_{}_mean", rr_k),
                );
                if cs_mov_s2_rr > 0.0 {
                    let cs_lift = ((cs_mov_s3_rr - cs_mov_s2_rr) / cs_mov_s2_rr) * 100.0;
                    conclusions.push(format!(
                        "STAGE-3 ITEM COLD-START LIFT (@{}): Reranker shifted cold-start movie NDCG@{} by {:+.1}% ({:.4} -> {:.4}) using semantic title/genre context.",
                        rr_k, rr_k, cs_lift, cs_mov_s2_rr, cs_mov_s3_rr
                    ));
                }
            }
        }

        // 4. Item Cold-Start Analysis (Stage-1 + optional Stage-2)
        let cs_mov_recall_100 = extract(cold_start_movies, &tag_cs_mov_ret_100, &format!("recall_at_{}_mean", num_candidates));
        let cs_mov_ndcg_ret_20 = extract(cold_start_movies, &tag_cs_mov_ret_20, &format!("ndcg_at_{}_mean", ranker_top_k));
        let cs_mov_ndcg_rnk_20 = extract(cold_start_movies, &tag_cs_mov_rnk_20, &format!("ndcg_at_{}_mean", ranker_top_k));

        if recall_100 > 0.0 && cs_mov_recall_100 > 0.0 {
            let mov_ret_retention = (cs_mov_recall_100 / recall_100) * 100.0;
            if mov_ret_retention >= 85.0 {
                conclusions.push(format!(
                    "ITEM COLD-START RESILIENCE (RETRIEVER): OOV=0 phantom items retain {:.1}% of warm Recall@{} ({:.2}% vs {:.2}%).",
                    mov_ret_retention, num_candidates, cs_mov_recall_100 * 100.0, recall_100 * 100.0
                ));
            } else if mov_ret_retention >= 60.0 {
                conclusions.push(format!(
                    "MODERATE ITEM COLD-START DROP (RETRIEVER): OOV=0 phantom items retain {:.1}% of warm Recall@{} ({:.2}% vs {:.2}%).",
                    mov_ret_retention, num_candidates, cs_mov_recall_100 * 100.0, recall_100 * 100.0
                ));
            } else {
                conclusions.push(format!(
                    "SEVERE ITEM ID MEMORIZATION (RETRIEVER): Recall@{} drops to {:.1}% of warm baseline ({:.2}% vs {:.2}%) on OOV=0 phantom items.",
                    num_candidates, mov_ret_retention, cs_mov_recall_100 * 100.0, recall_100 * 100.0
                ));
            }
        }

        if analysis_type.includes_stage2() && cs_mov_ndcg_ret_20 > 0.0 {
            let cs_mov_rnk_lift = ((cs_mov_ndcg_rnk_20 - cs_mov_ndcg_ret_20) / cs_mov_ndcg_ret_20) * 100.0;
            if cs_mov_rnk_lift > 5.0 {
                conclusions.push(format!(
                    "ITEM COLD-START RANKER LIFT: Stage-2 Ranker improves cold-start movie NDCG@{} by {:.1}% over pure retrieval.",
                    ranker_top_k, cs_mov_rnk_lift
                ));
            } else if cs_mov_rnk_lift < -2.0 {
                conclusions.push(format!(
                    "ITEM COLD-START RANKER PENALTY: Stage-2 Ranker degrades cold-start movie NDCG@{} by {:.1}% ({:.2}% vs {:.2}%).",
                    ranker_top_k, cs_mov_rnk_lift.abs(), cs_mov_ndcg_rnk_20 * 100.0, cs_mov_ndcg_ret_20 * 100.0
                ));
            }
        }

        // 5. User Cold-Start Analysis (Stage-1 + optional Stage-2)
        let cs_usr_recall_100 = extract(cold_start_users, &tag_cs_usr_ret_100, &format!("recall_at_{}_mean", num_candidates));
        let cs_usr_rand_recall_100 = extract(cold_start_users, &tag_cs_usr_ret_100, &format!("recall_at_{}_mean_random", num_candidates));
        let cs_usr_ndcg_ret_20 = extract(cold_start_users, &tag_cs_usr_ret_20, &format!("ndcg_at_{}_mean", ranker_top_k));
        let cs_usr_ndcg_rnk_20 = extract(cold_start_users, &tag_cs_usr_rnk_20, &format!("ndcg_at_{}_mean", ranker_top_k));

        if recall_100 > 0.0 && cs_usr_recall_100 > 0.0 {
            let usr_ret_retention = (cs_usr_recall_100 / recall_100) * 100.0;
            let rand_mult = if cs_usr_rand_recall_100 > 0.0 {
                cs_usr_recall_100 / cs_usr_rand_recall_100
            } else {
                0.0
            };
            if usr_ret_retention >= 65.0 {
                conclusions.push(format!(
                    "STRONG DEMOGRAPHIC COLD-START (USER RETRIEVER): OOV=0 user demographics retain {:.1}% of warm Recall@{} ({:.2}% vs {:.2}%, {:.1}x random).",
                    usr_ret_retention, num_candidates, cs_usr_recall_100 * 100.0, recall_100 * 100.0, rand_mult
                ));
            } else if cs_usr_recall_100 > cs_usr_rand_recall_100 * 2.0 {
                conclusions.push(format!(
                    "MODERATE DEMOGRAPHIC COLD-START (USER RETRIEVER): Cold-start users retain {:.1}% of warm Recall@{} ({:.1}x random).",
                    usr_ret_retention, num_candidates, rand_mult
                ));
            } else {
                conclusions.push(format!(
                    "WEAK USER COLD-START SIGNAL: Cold-start User Recall@{} is {:.2}% ({:.1}% of warm, {:.1}x random).",
                    num_candidates, cs_usr_recall_100 * 100.0, usr_ret_retention, rand_mult
                ));
            }
        }

        if analysis_type.includes_stage2() && cs_usr_ndcg_ret_20 > 0.0 {
            let cs_usr_rnk_lift = ((cs_usr_ndcg_rnk_20 - cs_usr_ndcg_ret_20) / cs_usr_ndcg_ret_20) * 100.0;
            if cs_usr_rnk_lift > 3.0 {
                conclusions.push(format!(
                    "ZERO-HISTORY GRAPH RANKER LIFT: Stage-2 Ranker improves empty-history cold-start user NDCG@{} by {:.1}% over ANN.",
                    ranker_top_k, cs_usr_rnk_lift
                ));
            } else if cs_usr_rnk_lift < -3.0 {
                conclusions.push(format!(
                    "ZERO-HISTORY GRAPH DEGRADATION: Stage-2 Ranker degrades empty-history cold-start user NDCG@{} by {:.1}%.",
                    ranker_top_k, cs_usr_rnk_lift.abs()
                ));
            } else {
                conclusions.push(format!(
                    "ZERO-HISTORY GRAPH STABILITY: Stage-2 Ranker preserves empty-history user quality (NDCG@{} delta: {:+.1}%).",
                    ranker_top_k, cs_usr_rnk_lift
                ));
            }
        }

        // Systemic Cold-Start Asymmetry (uses Ranker@20 if >= Stage2, else Retriever@20)
        let (warm_ref, cs_mov_ref, cs_usr_ref, ref_name) = if analysis_type.includes_stage2() {
            (ndcg_rnk_20, cs_mov_ndcg_rnk_20, cs_usr_ndcg_rnk_20, "Ranker")
        } else {
            (ndcg_ret_20, cs_mov_ndcg_ret_20, cs_usr_ndcg_ret_20, "Retriever")
        };

        if warm_ref > 0.0 && cs_mov_ref > 0.0 && cs_usr_ref > 0.0 {
            let mov_ret = (cs_mov_ref / warm_ref) * 100.0;
            let usr_ret = (cs_usr_ref / warm_ref) * 100.0;
            if usr_ret + 15.0 < mov_ret {
                conclusions.push(format!(
                    "COLD-START BOTTLENECK (USER SIDE): {} NDCG@{} retention is lower for Cold-Start Users ({:.1}%) than Movies ({:.1}%).",
                    ref_name, ranker_top_k, usr_ret, mov_ret
                ));
            } else if mov_ret + 15.0 < usr_ret {
                conclusions.push(format!(
                    "COLD-START BOTTLENECK (ITEM SIDE): {} NDCG@{} retention is lower for Cold-Start Movies ({:.1}%) than Users ({:.1}%).",
                    ref_name, ranker_top_k, mov_ret, usr_ret
                ));
            } else {
                conclusions.push(format!(
                    "BALANCED COLD-START RESILIENCE: {} NDCG@{} retention is comparable for Users ({:.1}%) and Movies ({:.1}%).",
                    ref_name, ranker_top_k, usr_ret, mov_ret
                ));
            }
        }

        let payload = serde_json::json!({
            "analysis_type": analysis_type.as_str(),
            "cross_metric_conclusions": conclusions
        });
        let out_path = Path::new(summary_output_dir).join("cross_metric_analysis.json");
        serde_json::to_writer_pretty(File::create(&out_path)?, &payload)?;
        println!("Wrote cross-metric analysis to {:?}", out_path);

        Ok(payload)
    }

    // =========================================================================
    // MASTER SUMMARY & CONCLUSIONS WRITER
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    fn write_master_summary_and_conclusions(
        analysis_type: AnalysisType,
        analysis_metadata: &serde_json::Value,
        data_shifts: &serde_json::Value,
        base_metrics: &serde_json::Value,
        coverage: &serde_json::Value,
        pop_bias: &serde_json::Value,
        diversity: &serde_json::Value,
        emb_hubness: &serde_json::Value,
        ctx_hubness: Option<&serde_json::Value>,
        rank_agreement_s1_s2: Option<&serde_json::Value>,
        rank_agreement_s2_s3: Option<&serde_json::Value>,
        reranker_diagnostics: Option<&serde_json::Value>,
        cold_start_movies: &serde_json::Value,
        cold_start_users: &serde_json::Value,
        embedding_diagnostics: &serde_json::Value,
        hypersphere_geometry: &serde_json::Value,
        cross_metrics_concl: &serde_json::Value,
        num_candidates: usize,
        ranker_top_k: usize,
        reranker_top_k_opt: Option<usize>,
        summary_output_dir: &str,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        let tag_ret_100 = format!("retrieval_ann_{}", num_candidates);
        let tag_ret_20 = format!("retrieval_ann_{}", ranker_top_k);
        let tag_rnk_20 = format!("ranker_{}", ranker_top_k);

        let extract_metric = |json: &serde_json::Value, tag: &str, key: &str| -> f64 {
            json.get(tag)
                .and_then(|t| t.get("metrics"))
                .and_then(|m| m.get(key))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
        };

        let extract_all_tag_conclusions = |json: &serde_json::Value| -> serde_json::Value {
            let mut map = serde_json::Map::new();
            if let Some(obj) = json.as_object() {
                for (tag, block) in obj {
                    if let Some(arr) = block.get("automated_conclusions") {
                        map.insert(tag.clone(), arr.clone());
                    }
                }
            }
            serde_json::Value::Object(map)
        };

        let extract_direct_conclusions = |json: Option<&serde_json::Value>, key: &str| -> Vec<String> {
            json.and_then(|j| j.get(key))
                .and_then(|c| c.as_array())
                .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default()
        };

        let mut executive_summary: Vec<String> = Vec::new();

        let rec_100 = extract_metric(base_metrics, &tag_ret_100, &format!("recall_at_{}_mean", num_candidates));
        let rec_ret_20 = extract_metric(base_metrics, &tag_ret_20, &format!("recall_at_{}_mean", ranker_top_k));
        let ndcg_ret_20 = extract_metric(base_metrics, &tag_ret_20, &format!("ndcg_at_{}_mean", ranker_top_k));
        let mrr_ret_20 = extract_metric(base_metrics, &tag_ret_20, &format!("mrr_at_{}_mean", ranker_top_k));

        match analysis_type {
            AnalysisType::Stage1 => {
                let retention = if rec_100 > 0.0 { (rec_ret_20 / rec_100) * 100.0 } else { 0.0 };
                executive_summary.push(format!(
                    "STAGE-1 RETRIEVAL SUMMARY (@{} -> @{}): ANN Recall@{}={:.2}%, ANN Recall@{}={:.2}% ({:.1}% retention), NDCG@{}={:.4}, MRR@{}={:.4}.",
                    num_candidates, ranker_top_k, num_candidates, rec_100 * 100.0,
                    ranker_top_k, rec_ret_20 * 100.0, retention,
                    ranker_top_k, ndcg_ret_20, ranker_top_k, mrr_ret_20
                ));
            }
            AnalysisType::Stage1Stage2 | AnalysisType::Stage1Stage2Stage3 => {
                let rec_rnk_20 = extract_metric(base_metrics, &tag_rnk_20, &format!("recall_at_{}_mean", ranker_top_k));
                let ndcg_rnk_20 = extract_metric(base_metrics, &tag_rnk_20, &format!("ndcg_at_{}_mean", ranker_top_k));
                let mrr_rnk_20 = extract_metric(base_metrics, &tag_rnk_20, &format!("mrr_at_{}_mean", ranker_top_k));

                if rec_100 > 0.0 && rec_ret_20 > 0.0 {
                    let ret_cap = (rec_ret_20 / rec_100) * 100.0;
                    let rnk_cap = (rec_rnk_20 / rec_100) * 100.0;
                    let rec_lift = ((rec_rnk_20 - rec_ret_20) / rec_ret_20) * 100.0;
                    let ndcg_lift = if ndcg_ret_20 > 0.0 { ((ndcg_rnk_20 - ndcg_ret_20) / ndcg_ret_20) * 100.0 } else { 0.0 };
                    let mrr_lift = if mrr_ret_20 > 0.0 { ((mrr_rnk_20 - mrr_ret_20) / mrr_ret_20) * 100.0 } else { 0.0 };

                    executive_summary.push(format!(
                        "STAGE-1 -> STAGE-2 FUNNEL (@{} -> @{}): ANN Recall@{}={:.2}%. ANN@{} retains {:.1}% ({:.2}%), while Stage-2 Ranker@{} captures {:.1}% ({:.2}%), delivering {:+.1}% Recall@{}, {:+.1}% NDCG@{} ({:.4} -> {:.4}), {:+.1}% MRR@{} ({:.4} -> {:.4}).",
                        num_candidates, ranker_top_k, num_candidates, rec_100 * 100.0,
                        ranker_top_k, ret_cap, rec_ret_20 * 100.0,
                        ranker_top_k, rnk_cap, rec_rnk_20 * 100.0,
                        rec_lift, ranker_top_k, ndcg_lift, ranker_top_k, ndcg_ret_20, ndcg_rnk_20,
                        mrr_lift, ranker_top_k, mrr_ret_20, mrr_rnk_20
                    ));
                }

                if let Some(rr_k) = reranker_top_k_opt.filter(|_| analysis_type.includes_stage3()) {
                    let tag_rnk_rr = format!("ranker_{}", rr_k);
                    let tag_rr = format!("reranker_{}", rr_k);
                    let s2_ndcg = extract_metric(base_metrics, &tag_rnk_rr, &format!("ndcg_at_{}_mean", rr_k));
                    let s3_ndcg = extract_metric(base_metrics, &tag_rr, &format!("ndcg_at_{}_mean", rr_k));
                    let s2_mrr = extract_metric(base_metrics, &tag_rnk_rr, &format!("mrr_at_{}_mean", rr_k));
                    let s3_mrr = extract_metric(base_metrics, &tag_rr, &format!("mrr_at_{}_mean", rr_k));
                    let s2_rec = extract_metric(base_metrics, &tag_rnk_rr, &format!("recall_at_{}_mean", rr_k));
                    let s3_rec = extract_metric(base_metrics, &tag_rr, &format!("recall_at_{}_mean", rr_k));
                    let ndcg_lift = if s2_ndcg > 0.0 { ((s3_ndcg - s2_ndcg) / s2_ndcg) * 100.0 } else { 0.0 };
                    let mrr_lift = if s2_mrr > 0.0 { ((s3_mrr - s2_mrr) / s2_mrr) * 100.0 } else { 0.0 };

                    executive_summary.push(format!(
                        "STAGE-2 -> STAGE-3 FUNNEL (@{} -> @{}): Reranker@{} shifted NDCG@{} {:+.1}% ({:.4} -> {:.4}), MRR@{} {:+.1}% ({:.4} -> {:.4}), Recall@{} ({:.2}% -> {:.2}%).",
                        ranker_top_k, rr_k, rr_k, rr_k, ndcg_lift, s2_ndcg, s3_ndcg,
                        rr_k, mrr_lift, s2_mrr, s3_mrr, rr_k, s2_rec * 100.0, s3_rec * 100.0
                    ));
                }
            }
        }

        // GATv2 Spherical Fidelity Conclusions (present for >= Stage1Stage2)
        let mut gatv2_fidelity_conclusions: Vec<String> = Vec::new();
        for (entity_label, json_key) in [
            ("Movie Candidate", "GATv2_spherical_fidelity_movie"),
            ("User Query", "GATv2_spherical_fidelity_user"),
        ] {
            if let Some(fid) = embedding_diagnostics.get(json_key) {
                let r_bar = fid.get("mean_resultant_length_avg").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let r_p10 = fid.get("mean_resultant_length_p10").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let kappa = fid.get("vmf_kappa_median").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let mean_ang = fid.get("mean_angle_deg_avg").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let p90_ang = fid.get("p90_angle_deg_avg").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let mad_ang = fid.get("robust_mad_angle_deg_avg").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let pct_hi = fid.get("pct_high_fidelity_r_ge_090").and_then(|v| v.as_f64()).unwrap_or(1.0) * 100.0;
                let pct_poly = fid.get("pct_context_polysemous_r_lt_070").and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;

                let status = if r_bar >= 0.90 {
                    "HIGH SPHERICAL STABILITY"
                } else if r_bar >= 0.75 {
                    "MODERATE CONTEXTUAL ADAPTATION"
                } else {
                    "HIGH CONTEXTUAL POLYSEMY"
                };

                let msg = format!(
                    "{} ({}): R_bar={:.4} (P10={:.4}, Median vMF kappa={:.1}), Mean Angle={:.1} deg (P90={:.1}, MAD={:.1}). {:.1}% tight (R>=0.90), {:.1}% polysemous (R<0.70).",
                    status, entity_label, r_bar, r_p10, kappa, mean_ang, p90_ang, mad_ang, pct_hi, pct_poly
                );
                gatv2_fidelity_conclusions.push(msg.clone());
                executive_summary.push(msg);
            }
        }

        // Cross-Modality Gap & Top-1 / Top-15 Similarity Summary
        if let Some(cg) = embedding_diagnostics.get("cross_modality_geometry") {
            let gap = cg.get("modality_gap_l2").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let top1 = cg.get("user_top1_movie_sim").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let top15 = cg.get("user_top15_movie_sim").and_then(|v| v.as_f64()).unwrap_or(0.0);
            executive_summary.push(format!(
                "CROSS-MODALITY HYPERSPHERE GEOMETRY: Modality Centroid Gap ||u_bar - m_bar||_2 = {:.4} | Mean User->Top1 Movie Cosine Sim = {:.4} | Mean User->Top15 Movie Cosine Sim = {:.4}.",
                gap, top1, top15
            ));
        }

        // Data Shift Executive Summary
        if let Some(m_emd) = data_shifts.get("movie_tier_emd_train_to_test").and_then(|v| v.as_f64()) {
            let u_emd = data_shifts
                .get("user_tier_emd_train_to_test")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let px_emd = data_shifts
                .get("P_X_emd_train_to_test")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let pyx_emd = data_shifts
                .get("P_Y|X_emd_train_to_test")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            executive_summary.push(format!(
                "DATA SHIFT SUMMARY (Train -> Test EMD): Movie Tier P(X|Y=1)={:.4} | User Tier P(X|Y=1)={:.4} | P(X)={:.4} | P(Y=1|X)={:.4}.",
                m_emd, u_emd, px_emd, pyx_emd
            ));
        }

        let summary_conclusions_payload = serde_json::json!({
            "analysis_metadata": analysis_metadata,
            "executive_summary": executive_summary,
            "data_shifts": extract_direct_conclusions(Some(data_shifts), "automated_conclusions"),
            "cross_metric_analysis": extract_direct_conclusions(Some(cross_metrics_concl), "cross_metric_conclusions"),
            "stratified_metrics": extract_all_tag_conclusions(base_metrics),
            "coverage_and_gini": extract_all_tag_conclusions(coverage),
            "popularity_bias": extract_all_tag_conclusions(pop_bias),
            "diversity_metrics": extract_all_tag_conclusions(diversity),
            "embedding_hubness": extract_all_tag_conclusions(emb_hubness),
            "contextual_hubness": extract_direct_conclusions(ctx_hubness, "automated_conclusions"),
            "rank_agreement_and_churn": extract_direct_conclusions(rank_agreement_s1_s2, "automated_conclusions"),
            "reranker_rank_agreement_and_churn": extract_direct_conclusions(rank_agreement_s2_s3, "automated_conclusions"),
            "reranker_diagnostics": extract_direct_conclusions(reranker_diagnostics, "automated_conclusions"),
            "gatv2_spherical_fidelity": gatv2_fidelity_conclusions,
            "hypersphere_geometry": extract_all_tag_conclusions(hypersphere_geometry),
            "cold_start_movies": extract_all_tag_conclusions(cold_start_movies),
            "cold_start_users": extract_all_tag_conclusions(cold_start_users),
        });

        let conclusions_path = Path::new(summary_output_dir).join("summary_conclusions.json");
        serde_json::to_writer_pretty(File::create(&conclusions_path)?, &summary_conclusions_payload)?;
        println!("Wrote master conclusions to {:?}", conclusions_path);

        let mut data_shifts_metrics = data_shifts.clone();
        if let Some(obj) = data_shifts_metrics.as_object_mut() {
            obj.remove("automated_conclusions");
        }

        let summary_metrics_payload = serde_json::json!({
            "analysis_metadata": analysis_metadata,
            "data_shifts": data_shifts_metrics,
            "stratified_metrics": base_metrics,
            "coverage": coverage,
            "popularity_bias": pop_bias,
            "diversity_metrics": diversity,
            "embedding_hubness": emb_hubness,
            "contextual_hubness": ctx_hubness.and_then(|v| v.get("metrics")),
            "rank_agreement": rank_agreement_s1_s2.and_then(|v| v.get("metrics")),
            "reranker_rank_agreement": rank_agreement_s2_s3.and_then(|v| v.get("metrics")),
            "reranker_diagnostics": reranker_diagnostics.and_then(|v| v.get("metrics")),
            "gatv2_spherical_fidelity": embedding_diagnostics,
            "hypersphere_geometry": hypersphere_geometry,
            "cold_start_movies": cold_start_movies,
            "cold_start_users": cold_start_users,
        });

        let metrics_path = Path::new(summary_output_dir).join("summary_metrics.json");
        serde_json::to_writer_pretty(File::create(&metrics_path)?, &summary_metrics_payload)?;
        println!("Wrote master metrics to {:?}", metrics_path);

        Ok(summary_conclusions_payload)
    }

    // =========================================================================
    // RANK AGREEMENT & CHURN (REUSABLE FOR STAGE-1->2 AND STAGE-2->3)
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    async fn rank_agreement_and_churn(
        top_k: usize,
        user_ids: &[i32],
        baseline_movie_ids: &[i32],  // shape: n_users * top_k
        candidate_movie_ids: &[i32], // shape: n_users * top_k
        file_suffix: &str,           // "" for Stage-1 vs Stage-2; "_reranker" for Stage-2 vs Stage-3
        baseline_label: &str,
        candidate_label: &str,
        parquet_output_dir: &str,
        summary_output_dir: &str,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error + Send + Sync>> {
        let n_users = user_ids.len();
        assert_eq!(baseline_movie_ids.len(), n_users * top_k);
        assert_eq!(candidate_movie_ids.len(), n_users * top_k);

        let mut total_overlap = 0.0;
        let mut total_spearman = 0.0;
        let mut valid_spearman_users = 0.0;

        let mut overlaps = Vec::with_capacity(n_users);
        let mut spearmans = Vec::with_capacity(n_users);

        for u in 0..n_users {
            let start = u * top_k;
            let end = start + top_k;
            let base_slate = &baseline_movie_ids[start..end];
            let cand_slate = &candidate_movie_ids[start..end];

            let mut base_map = FxHashMap::default();
            for (i, &item) in base_slate.iter().enumerate() {
                base_map.insert(item, i);
            }

            let mut intersection = Vec::new();
            for (j, &item) in cand_slate.iter().enumerate() {
                if let Some(&i) = base_map.get(&item) {
                    intersection.push((item, i, j));
                }
            }

            let overlap_ratio = intersection.len() as f64 / (top_k.max(1) as f64);
            total_overlap += overlap_ratio;
            overlaps.push(overlap_ratio);

            let n = intersection.len() as f64;
            let spearman = if n > 1.0 {
                intersection.sort_by_key(|k| k.1);
                let mut base_rel_ranks = FxHashMap::default();
                for (rel_rank, tuple) in intersection.iter().enumerate() {
                    base_rel_ranks.insert(tuple.0, rel_rank as f64 + 1.0);
                }

                intersection.sort_by_key(|k| k.2);
                let mut d_sq_sum = 0.0;
                for (rel_rank, tuple) in intersection.iter().enumerate() {
                    let cand_rel_rank = rel_rank as f64 + 1.0;
                    let base_rel_rank = *base_rel_ranks.get(&tuple.0).unwrap();
                    let d = base_rel_rank - cand_rel_rank;
                    d_sq_sum += d * d;
                }

                let rho = 1.0 - ((6.0 * d_sq_sum) / (n * (n * n - 1.0)));
                valid_spearman_users += 1.0;
                total_spearman += rho;
                rho
            } else {
                0.0
            };
            spearmans.push(spearman);
        }

        let mean_overlap = total_overlap / (n_users.max(1) as f64);
        let mean_spearman = if valid_spearman_users > 0.0 {
            total_spearman / valid_spearman_users
        } else {
            0.0
        };

        let mut df = df!(
            "user_id" => user_ids,
            "overlap_at_k" => overlaps,
            "spearman_rho" => spearmans
        )?;
        let parquet_path = Path::new(parquet_output_dir)
            .join(format!("rank_agreement_k_{}{}.parquet", top_k, file_suffix));
        ParquetWriter::new(&mut File::create(&parquet_path)?).finish(&mut df)?;

        let mut agg_res = HashMap::new();
        agg_res.insert(format!("mean_overlap_at_{}", top_k), mean_overlap);
        agg_res.insert(format!("mean_spearman_rho_at_{}", top_k), mean_spearman);

        let mut conclusions = Vec::new();
        if mean_overlap < 0.20 {
            conclusions.push(format!(
                "MASSIVE CHURN ({} vs {}): Discards {:.0}% of {}'s top-{} items (Overlap: {:.1}%).",
                candidate_label, baseline_label, (1.0 - mean_overlap) * 100.0, baseline_label, top_k, mean_overlap * 100.0
            ));
        } else if mean_overlap > 0.80 {
            conclusions.push(format!(
                "LOW CHURN ({} vs {}): Retains {:.1}% of {}'s top-{} items, primarily fine-tuning order.",
                candidate_label, baseline_label, mean_overlap * 100.0, baseline_label, top_k
            ));
        } else {
            conclusions.push(format!(
                "MODERATE CHURN ({} vs {}): Retains {:.1}% of {}'s top-{} items.",
                candidate_label, baseline_label, mean_overlap * 100.0, baseline_label, top_k
            ));
        }

        if mean_spearman > 0.80 {
            conclusions.push(format!(
                "HIGH RANK AGREEMENT ({} vs {}): Surviving items stay tightly ordered (Spearman rho={:.2}).",
                candidate_label, baseline_label, mean_spearman
            ));
        } else if mean_spearman < 0.30 {
            conclusions.push(format!(
                "AGGRESSIVE RE-RANKING ({} vs {}): Surviving items are heavily re-ordered (Spearman rho={:.2}).",
                candidate_label, baseline_label, mean_spearman
            ));
        } else {
            conclusions.push(format!(
                "MODERATE RE-RANKING ({} vs {}): Relative ordering shifts moderately (Spearman rho={:.2}).",
                candidate_label, baseline_label, mean_spearman
            ));
        }

        let summary_payload = serde_json::json!({
            "metrics": agg_res,
            "automated_conclusions": conclusions
        });
        let summary_path = Path::new(summary_output_dir)
            .join(format!("rank_agreement_k_{}{}.json", top_k, file_suffix));
        serde_json::to_writer_pretty(File::create(&summary_path)?, &summary_payload)?;
        println!("Wrote rank agreement metrics to {:?}", summary_path);

        Ok(summary_payload)
    }

    // =========================================================================
    // EMBEDDING DIAGNOSTICS (STAGE-1 TWO-TOWER vs STAGE-2 GATV2)
    // =========================================================================
    async fn calc_embedding_diagnostics(
        harness: &TestHarness,
        eval_ctx: &EvalDataContext,
        stage1: &Stage1Output,
        ranker_metadata: &Arc<RankerModelMetadata>,
        parquet_output_dir: &str,
        summary_output_dir: &str,
    ) -> Result<(serde_json::Value, serde_json::Value), Box<dyn std::error::Error + Send + Sync>> {
        let movie_df = harness.movie_tiers_df.clone().collect()?;
        let movie_ids_ca = movie_df.column("movie_id")?.cast(&DataType::Int32)?;
        let movie_tiers_ca = movie_df.column("movie_tier")?.cast(&DataType::Int32)?;
        let mut movie_tier_map: FxHashMap<i32, i32> =
            FxHashMap::with_capacity_and_hasher(movie_df.height(), Default::default());
        for (mid_opt, tier_opt) in movie_ids_ca.i32()?.iter().zip(movie_tiers_ca.i32()?.iter()) {
            if let (Some(mid), Some(tier)) = (mid_opt, tier_opt) {
                movie_tier_map.insert(mid, tier);
            }
        }

        let user_df = harness.user_tiers_df.clone().collect()?;
        let user_ids_ca = user_df.column("user_id")?.cast(&DataType::Int32)?;
        let user_tiers_ca = user_df.column("user_tier")?.cast(&DataType::Int32)?;
        let mut user_tier_map: FxHashMap<i32, i32> =
            FxHashMap::with_capacity_and_hasher(user_df.height(), Default::default());
        for (id_opt, tier_opt) in user_ids_ca.i32()?.iter().zip(user_tiers_ca.i32()?.iter()) {
            if let (Some(id), Some(tier)) = (id_opt, tier_opt) {
                user_tier_map.insert(id, tier);
            }
        }

        let output_embed_dir = Path::new(summary_output_dir).join("embedding_plots");
        let mut hypersphere_map = serde_json::Map::new();

        // Always build Stage-1 TwoTower deduplicated DataFrames (0 extra RPCs) and compute
        // Wang & Isola Uniformity, Positive-Pair Alignment, and Intrinsic k-NN Hubness.
        let movie_catalog_embs: &[f32] = &eval_ctx.movie_catalog_embs;
        let min_movie_id = eval_ctx.movie_id_offset_to_0;
        let tower_embed_len = eval_ctx.tower_embed_len;
        let n_catalog_movies = movie_catalog_embs.len() / tower_embed_len;
        let catalog_movie_ids: Vec<i32> = (0..n_catalog_movies)
            .map(|idx| (idx + min_movie_id) as i32)
            .collect();

        let (twotower_user_df, twotower_user_fid) = deduplicate_and_eval_spherical_reprs(
            &stage1.user_ids,
            &stage1.user_embeddings,
            tower_embed_len,
            &user_tier_map,
            "user_id",
            "user_tier",
        )
            .map_err(|e| format!("TwoTower user dedup failed: {e}"))?;

        let (twotower_movie_df, twotower_movie_fid) = deduplicate_and_eval_spherical_reprs(
            &catalog_movie_ids,
            movie_catalog_embs,
            tower_embed_len,
            &movie_tier_map,
            "movie_id",
            "movie_tier",
        )
            .map_err(|e| format!("TwoTower movie dedup failed: {e}"))?;

        let twotower_geo = calc_hypersphere_geometry_and_alignment(
            eval_ctx,
            &twotower_user_df,
            &twotower_movie_df,
            parquet_output_dir,
            "twotower",
        )?;
        hypersphere_map.insert("twotower".to_string(), twotower_geo);

        // In Stage1 mode, plot TwoTower UMAP/t-SNE + Cross-Modality Gap & return
        if !harness.analysis_type.includes_stage2() {
            let (_saved_pngs, cross_geom) = _create_umap_tsne_plots(
                &twotower_user_df,
                &twotower_movie_df,
                &output_embed_dir,
                "twotower_emb",
            )
                .map_err(|e| format!("Error creating TwoTower UMAP/t-SNE plots: {e}"))?;

            let agg_res = serde_json::json!({
                "TwoTower_spherical_summary_movie": twotower_movie_fid,
                "TwoTower_spherical_summary_user": twotower_user_fid,
                "cross_modality_geometry": cross_geom,
            });
            let out_path = Path::new(summary_output_dir).join("twotower_embedding_diagnostics.json");
            serde_json::to_writer_pretty(File::create(&out_path)?, &agg_res)?;
            println!("wrote to {:?}", out_path);

            let hypersphere_val = serde_json::Value::Object(hypersphere_map);
            let geo_path = Path::new(summary_output_dir).join("hypersphere_geometry.json");
            serde_json::to_writer_pretty(File::create(&geo_path)?, &hypersphere_val)?;
            println!("wrote to {:?}", geo_path);

            return Ok((agg_res, hypersphere_val));
        }

        // Stage-2 GATv2 multi-timestamp spherical fidelity, Cross-Modality Gap,
        // UMAP/t-SNE plots, and Hypersphere Uniformity/Alignment/k-NN Hubness
        let pos_test_sessions = harness
            .pos_test_df
            .clone()
            .select([col("user_id"), col("timestamp")])
            .unique(None, UniqueKeepStrategy::First)
            .sort(["user_id", "timestamp"], SortMultipleOptions::default())
            .collect()?;

        let user_ids: Vec<i32> = pos_test_sessions
            .column("user_id")?
            .cast(&DataType::Int32)?
            .i32()?
            .rechunk()
            .cont_slice()
            .expect("user_id column contained nulls")
            .to_vec();

        let timestamps: Vec<i64> = pos_test_sessions
            .column("timestamp")?
            .cast(&DataType::Int64)?
            .i64()?
            .rechunk()
            .cont_slice()
            .expect("timestamp column contained nulls")
            .to_vec();

        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;
        let out_features = ranker_metadata.out_features;

        let tonic_req: Request<UsersRequest> = harness
            .orchestrator
            .get_users_request(
                &user_ids,
                &timestamps,
                Some(harness.query_version_num),
                Some(harness.ranker_version_num),
                None,
                Some(num_candidates as u32),
                Some(ranker_top_k as u32),
                None,
            )
            .await?;

        let response_inner: RankerResponse = harness
            .orchestrator
            .predict_rank(tonic_req)
            .await?
            .into_inner();

        let returned_k = if !response_inner.user_reprs.is_empty() {
            response_inner.cand_reprs.len() / response_inner.user_reprs.len()
        } else {
            0
        };

        assert_eq!(response_inner.user_reprs.len(), out_features * user_ids.len());
        assert_eq!(
            response_inner.cand_reprs.len(),
            out_features * user_ids.len() * returned_k
        );
        assert_eq!(response_inner.movie_ids.len(), user_ids.len() * returned_k);

        let (user_repr_df, user_fidelity) = deduplicate_and_eval_spherical_reprs(
            &user_ids,
            &response_inner.user_reprs,
            out_features,
            &user_tier_map,
            "user_id",
            "user_tier",
        )
            .map_err(|e| format!("Error deduplicating user embeddings: {e}"))?;

        let (movie_repr_df, movie_fidelity) = deduplicate_and_eval_spherical_reprs(
            &response_inner.movie_ids,
            &response_inner.cand_reprs,
            out_features,
            &movie_tier_map,
            "movie_id",
            "movie_tier",
        )
            .map_err(|e| format!("Error deduplicating movie embeddings: {e}"))?;

        println!("GATv2 Movie Spherical Fidelity: {:#?}", movie_fidelity);
        println!("GATv2 User Spherical Fidelity: {:#?}", user_fidelity);

        let (_saved_pngs, cross_geom) = _create_umap_tsne_plots(
            &user_repr_df,
            &movie_repr_df,
            &output_embed_dir,
            "gatv2_emb",
        )
            .map_err(|e| format!("Error creating GATv2 UMAP/t-SNE plots: {e}"))?;

        let gatv2_geo = calc_hypersphere_geometry_and_alignment(
            eval_ctx,
            &user_repr_df,
            &movie_repr_df,
            parquet_output_dir,
            "gatv2",
        )?;
        hypersphere_map.insert("gatv2".to_string(), gatv2_geo);

        let agg_res = serde_json::json!({
            "GATv2_spherical_fidelity_movie": movie_fidelity,
            "GATv2_spherical_fidelity_user": user_fidelity,
            "cross_modality_geometry": cross_geom,
        });

        let output_file_path = Path::new(summary_output_dir).join("gatv2_spherical_fidelity.json");
        serde_json::to_writer_pretty(File::create(&output_file_path)?, &agg_res)?;
        println!("wrote to {:?}", output_file_path);

        let hypersphere_val = serde_json::Value::Object(hypersphere_map);
        let geo_path = Path::new(summary_output_dir).join("hypersphere_geometry.json");
        serde_json::to_writer_pretty(File::create(&geo_path)?, &hypersphere_val)?;
        println!("wrote to {:?}", geo_path);

        Ok((agg_res, hypersphere_val))
    }

    /// Deduplicates multiple unit-normalized GATv2 representations per entity (`movie_id` or `user_id`)
    /// into a single L2-normalized centroid vector, returning:
    ///   1. A Polars `DataFrame` with columns `[id_col, "embedding", tier_col, "n_occurrences",
    ///      "mean_resultant_length", "spherical_variance", "vmf_kappa", "mean_angle_deg",
    ///      "p90_angle_deg", "robust_mad_angle_deg"]` ready for `_create_umap_tsne_plots`.
    ///   2. A `SphericalFidelitySummary` struct with global directional fidelity metrics.
    fn deduplicate_and_eval_spherical_reprs(
        entity_ids: &[i32],
        raw_embeddings_flat: &[f32],
        embed_dim: usize,
        tier_lookup: &FxHashMap<i32, i32>,
        id_col_name: &str,
        tier_col_name: &str,
    ) -> Result<(DataFrame, SphericalFidelitySummary), Box<dyn Error>> {
        assert_eq!(
            entity_ids.len() * embed_dim,
            raw_embeddings_flat.len(),
            "raw_embeddings_flat length must equal entity_ids.len() * embed_dim"
        );

        // Group row indices by entity_id
        let mut groups: FxHashMap<i32, Vec<usize>> = FxHashMap::default();
        for (row_idx, &eid) in entity_ids.iter().enumerate() {
            groups.entry(eid).or_default().push(row_idx);
        }

        let mut sorted_eids: Vec<i32> = groups.keys().copied().collect();
        sorted_eids.sort_unstable();
        let n_unique = sorted_eids.len();

        let mut out_ids: Vec<i32> = Vec::with_capacity(n_unique);
        let mut out_tiers: Vec<i32> = Vec::with_capacity(n_unique);
        let mut out_embs: Vec<Series> = Vec::with_capacity(n_unique);
        let mut out_counts: Vec<u32> = Vec::with_capacity(n_unique);
        let mut out_r_bars: Vec<f64> = Vec::with_capacity(n_unique);
        let mut out_sph_vars: Vec<f64> = Vec::with_capacity(n_unique);
        let mut out_kappas: Vec<f64> = Vec::with_capacity(n_unique);
        let mut out_mean_angles: Vec<f64> = Vec::with_capacity(n_unique);
        let mut out_p90_angles: Vec<f64> = Vec::with_capacity(n_unique);
        let mut out_mad_angles: Vec<f64> = Vec::with_capacity(n_unique);

        // Accumulators for multi-occurrence summary stats
        let mut multi_r_bars: Vec<f64> = Vec::new();
        let mut multi_kappas: Vec<f64> = Vec::new();
        let mut multi_mean_angles: Vec<f64> = Vec::new();
        let mut multi_p90_angles: Vec<f64> = Vec::new();
        let mut multi_mad_angles: Vec<f64> = Vec::new();

        let d_f64 = embed_dim as f64;

        for eid in sorted_eids {
            let row_indices = &groups[&eid];
            let count = row_indices.len();
            let count_f64 = count as f64;

            // 1. Accumulate unit-normalized vectors for this entity
            let mut sum_vec = vec![0.0_f64; embed_dim];
            let mut unit_vecs: Vec<Vec<f64>> = Vec::with_capacity(count);

            for &r_idx in row_indices {
                let start = r_idx * embed_dim;
                let slice = &raw_embeddings_flat[start..start + embed_dim];
                let norm_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let inv_norm = 1.0 / norm_sq.sqrt().max(1e-12);
                let mut u_vec = Vec::with_capacity(embed_dim);
                for (d, &val) in slice.iter().enumerate() {
                    let u_val = (val as f64) * inv_norm;
                    sum_vec[d] += u_val;
                    u_vec.push(u_val);
                }
                unit_vecs.push(u_vec);
            }

            // Mean vector v_bar and Mean Resultant Length R_bar = ||v_bar||_2
            let mean_vec: Vec<f64> = sum_vec.into_iter().map(|s| s / count_f64).collect();
            let r_bar_raw: f64 = mean_vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
            let r_bar = r_bar_raw.clamp(0.0, 1.0);
            let sph_var = 1.0 - r_bar;

            // L2-normalized centroid mu = mean_vec / ||mean_vec||_2
            let inv_r = 1.0 / r_bar_raw.max(1e-12);
            let centroid_f64: Vec<f64> = mean_vec.iter().map(|&x| x * inv_r).collect();
            let centroid_f32: Vec<f32> = centroid_f64.iter().map(|&x| x as f32).collect();

            let (kappa, mean_ang, p90_ang, mad_ang) = if count >= 2 {
                // Banerjee et al. (2005) von Mises-Fisher concentration approximation
                let r_safe = r_bar.min(0.9999);
                let k_val = (r_safe * (d_f64 - r_safe * r_safe)) / (1.0 - r_safe * r_safe).max(1e-9);

                // Geodesic angles theta_k = arccos(<v_k, mu>) in degrees
                let mut angles_deg: Vec<f64> = unit_vecs
                    .iter()
                    .map(|u| {
                        let dot: f64 = u
                            .iter()
                            .zip(centroid_f64.iter())
                            .map(|(&a, &b)| a * b)
                            .sum();
                        dot.clamp(-1.0, 1.0).acos().to_degrees()
                    })
                    .collect();

                angles_deg.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                let m_ang = angles_deg.iter().sum::<f64>() / count_f64;
                let p90_idx = ((0.90 * ((count - 1) as f64)).round() as usize).min(count - 1);
                let p90 = angles_deg[p90_idx];
                let med_ang = percentile_sorted(&angles_deg, 0.50);

                let mut abs_devs: Vec<f64> = angles_deg.iter().map(|&a| (a - med_ang).abs()).collect();
                abs_devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                let mad = 1.4826 * percentile_sorted(&abs_devs, 0.50);

                multi_r_bars.push(r_bar);
                multi_kappas.push(k_val);
                multi_mean_angles.push(m_ang);
                multi_p90_angles.push(p90);
                multi_mad_angles.push(mad);

                (k_val, m_ang, p90, mad)
            } else {
                (f64::NAN, 0.0, 0.0, 0.0)
            };

            out_ids.push(eid);
            out_tiers.push(*tier_lookup.get(&eid).unwrap_or(&2));
            out_embs.push(Series::new(PlSmallStr::EMPTY, centroid_f32));
            out_counts.push(count as u32);
            out_r_bars.push(r_bar);
            out_sph_vars.push(sph_var);
            out_kappas.push(kappa);
            out_mean_angles.push(mean_ang);
            out_p90_angles.push(p90_ang);
            out_mad_angles.push(mad_ang);
        }

        let df = DataFrame::new(
            n_unique,
            vec![
                Column::new(PlSmallStr::from_str(id_col_name), out_ids),
                Column::new(PlSmallStr::from_static("embedding"), out_embs),
                Column::new(PlSmallStr::from_str(tier_col_name), out_tiers),
                Column::new(PlSmallStr::from_static("n_occurrences"), out_counts),
                Column::new(PlSmallStr::from_static("mean_resultant_length"), out_r_bars),
                Column::new(PlSmallStr::from_static("spherical_variance"), out_sph_vars),
                Column::new(PlSmallStr::from_static("vmf_kappa"), out_kappas),
                Column::new(PlSmallStr::from_static("mean_angle_deg"), out_mean_angles),
                Column::new(PlSmallStr::from_static("p90_angle_deg"), out_p90_angles),
                Column::new(PlSmallStr::from_static("robust_mad_angle_deg"), out_mad_angles),
            ],
        )?;

        let n_multi = multi_r_bars.len();
        let mut sorted_r = multi_r_bars.clone();
        sorted_r.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let mut sorted_k = multi_kappas.clone();
        sorted_k.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));

        let r_avg = if n_multi > 0 {
            multi_r_bars.iter().sum::<f64>() / (n_multi as f64)
        } else {
            1.0
        };
        let summary = SphericalFidelitySummary {
            n_unique_entities: n_unique,
            n_multi_occurrence_entities: n_multi,
            mean_resultant_length_avg: r_avg,
            mean_resultant_length_p10: if n_multi > 0 {
                percentile_sorted(&sorted_r, 0.10)
            } else {
                1.0
            },
            spherical_variance_avg: 1.0 - r_avg,
            vmf_kappa_median: if n_multi > 0 {
                percentile_sorted(&sorted_k, 0.50)
            } else {
                0.0
            },
            mean_angle_deg_avg: if n_multi > 0 {
                multi_mean_angles.iter().sum::<f64>() / (n_multi as f64)
            } else {
                0.0
            },
            p90_angle_deg_avg: if n_multi > 0 {
                multi_p90_angles.iter().sum::<f64>() / (n_multi as f64)
            } else {
                0.0
            },
            robust_mad_angle_deg_avg: if n_multi > 0 {
                multi_mad_angles.iter().sum::<f64>() / (n_multi as f64)
            } else {
                0.0
            },
            pct_high_fidelity_r_ge_090: if n_multi > 0 {
                (multi_r_bars.iter().filter(|&&r| r >= 0.90).count() as f64) / (n_multi as f64)
            } else {
                1.0
            },
            pct_context_polysemous_r_lt_070: if n_multi > 0 {
                (multi_r_bars.iter().filter(|&&r| r < 0.70).count() as f64) / (n_multi as f64)
            } else {
                0.0
            },
        };

        Ok((df, summary))
    }

    /// Computes quantitative Cross-Modality Overlap vs. Modality Gap diagnostics on S^(d-1):
    ///   - Modality Centroid Gap: ||u_bar - m_bar||_2
    ///   - Mean User -> Top-1 Movie Cosine Similarity
    ///   - Mean User -> Top-15 Movie Cosine Similarity
    fn compute_cross_modality_geometry(
        x_users: &[Vec<f32>],
        x_movies: &[Vec<f32>],
    ) -> CrossModalityGeometrySummary {
        let n_u = x_users.len();
        let n_m = x_movies.len();
        if n_u == 0 || n_m == 0 {
            return CrossModalityGeometrySummary {
                n_users: n_u,
                n_movies: n_m,
                modality_gap_l2: 0.0,
                user_top1_movie_sim: 0.0,
                user_top15_movie_sim: 0.0,
            };
        }

        let d = x_users[0].len();
        let mut u_centroid = vec![0.0_f64; d];
        for row in x_users {
            for (j, &v) in row.iter().enumerate() {
                u_centroid[j] += v as f64;
            }
        }
        for c in &mut u_centroid {
            *c /= n_u as f64;
        }

        let mut m_centroid = vec![0.0_f64; d];
        for row in x_movies {
            for (j, &v) in row.iter().enumerate() {
                m_centroid[j] += v as f64;
            }
        }
        for c in &mut m_centroid {
            *c /= n_m as f64;
        }

        let modality_gap_l2: f64 = u_centroid
            .iter()
            .zip(m_centroid.iter())
            .map(|(&u, &m)| {
                let diff = u - m;
                diff * diff
            })
            .sum::<f64>()
            .sqrt();

        let k_top = 15usize.min(n_m);
        let (sum_top1, sum_top15): (f64, f64) = x_users
            .par_iter()
            .map(|u_vec| {
                let mut sims: Vec<f32> = Vec::with_capacity(n_m);
                let mut max_sim = f32::NEG_INFINITY;
                for m_vec in x_movies {
                    let dot: f32 = u_vec.iter().zip(m_vec.iter()).map(|(&a, &b)| a * b).sum();
                    if dot > max_sim {
                        max_sim = dot;
                    }
                    sims.push(dot);
                }
                if n_m > k_top {
                    sims.select_nth_unstable_by(k_top - 1, |a, b| b.total_cmp(a));
                }
                let topk_mean =
                    sims[..k_top].iter().map(|&s| s as f64).sum::<f64>() / (k_top as f64);
                (max_sim as f64, topk_mean)
            })
            .reduce(|| (0.0, 0.0), |(a1, a15), (b1, b15)| (a1 + b1, a15 + b15));

        CrossModalityGeometrySummary {
            n_users: n_u,
            n_movies: n_m,
            modality_gap_l2,
            user_top1_movie_sim: sum_top1 / (n_u as f64),
            user_top15_movie_sim: sum_top15 / (n_u as f64),
        }
    }

    /// Generates 8 high-resolution PNG projection plots in pure Rust and returns
    /// `(saved_files, cross_modality_geometry)`:
    ///   1. User embeddings stratified by `user_tier` (t-SNE & UMAP)
    ///   2. Movie embeddings stratified by `movie_tier` (t-SNE & UMAP)
    ///   3a. Catalog-Anchored Bipartite Joint UMAP (Users projected via Top-15 Movie Cross-Edges)
    ///   3b. Raw Stacked Joint UMAP (shows raw uncentered modality cones + intra-modality k-NN)
    ///   3c. Modality-Centered Joint t-SNE (removes constant centroid offset u_bar - m_bar)
    ///   3d. Modality-Centered Joint UMAP
    pub fn _create_umap_tsne_plots(
        user_repr_df: &DataFrame,
        movie_repr_df: &DataFrame,
        output_dir: &Path,
        output_filename_root: &str,
    ) -> Result<(Vec<PathBuf>, CrossModalityGeometrySummary), Box<dyn Error>> {
        ensure_plotters_font_registered();

        std::fs::create_dir_all(output_dir)?;
        let mut saved_files: Vec<PathBuf> = Vec::with_capacity(8);

        let (x_users, y_users) =
            extract_unit_embeddings_and_tiers(user_repr_df, "embedding", "user_tier")?;
        let (x_movies, y_movies) =
            extract_unit_embeddings_and_tiers(movie_repr_df, "embedding", "movie_tier")?;

        let n_u = x_users.len();
        let n_m = x_movies.len();

        // Quantitative Cross-Modality Gap & Top-1 / Top-15 Similarity on S^(d-1)
        let cross_geom = compute_cross_modality_geometry(&x_users, &x_movies);
        println!(
            "[{} Cross-Modality Geometry] Modality Centroid Gap ||u_bar - m_bar||_2 = {:.4} | Mean User->Top1 Movie Cosine Sim = {:.4} | Mean User->Top15 Movie Cosine Sim = {:.4}",
            output_filename_root,
            cross_geom.modality_gap_l2,
            cross_geom.user_top1_movie_sim,
            cross_geom.user_top15_movie_sim
        );

        // 1. User Embeddings (tier-stratified t-SNE & UMAP)
        let user_tsne_coords = run_cosine_tsne(&x_users, 30.0, 500, 42);
        let user_tsne_path =
            output_dir.join(format!("{}_tsne_users_user_tier.png", output_filename_root));
        render_tier_scatter_png(
            &user_tsne_coords,
            &y_users,
            &format!(
                "{}: User Embedding t-SNE by user_tier (N={})",
                output_filename_root, n_u
            ),
            "t-SNE 1",
            "t-SNE 2",
            "user_tier",
            &user_tsne_path,
        )?;
        saved_files.push(user_tsne_path);

        let user_umap_coords = run_cosine_umap(&x_users, 15, 0.1, 200, 42);
        let user_umap_path =
            output_dir.join(format!("{}_umap_users_user_tier.png", output_filename_root));
        render_tier_scatter_png(
            &user_umap_coords,
            &y_users,
            &format!(
                "{}: User Embedding UMAP by user_tier (N={})",
                output_filename_root, n_u
            ),
            "UMAP 1",
            "UMAP 2",
            "user_tier",
            &user_umap_path,
        )?;
        saved_files.push(user_umap_path);

        // 2. Movie Embeddings (tier-stratified t-SNE & UMAP)
        let movie_tsne_coords = run_cosine_tsne(&x_movies, 30.0, 500, 42);
        let movie_tsne_path =
            output_dir.join(format!("{}_tsne_movies_movie_tier.png", output_filename_root));
        render_tier_scatter_png(
            &movie_tsne_coords,
            &y_movies,
            &format!(
                "{}: Movie Embedding t-SNE by movie_tier (N={})",
                output_filename_root, n_m
            ),
            "t-SNE 1",
            "t-SNE 2",
            "movie_tier",
            &movie_tsne_path,
        )?;
        saved_files.push(movie_tsne_path);

        let movie_umap_coords = run_cosine_umap(&x_movies, 15, 0.1, 200, 42);
        let movie_umap_path =
            output_dir.join(format!("{}_umap_movies_movie_tier.png", output_filename_root));
        render_tier_scatter_png(
            &movie_umap_coords,
            &y_movies,
            &format!(
                "{}: Movie Embedding UMAP by movie_tier (N={})",
                output_filename_root, n_m
            ),
            "UMAP 1",
            "UMAP 2",
            "movie_tier",
            &movie_umap_path,
        )?;
        saved_files.push(movie_umap_path);

        let stats_suffix = format!(
            "Users={}, Movies={}, Top1 Sim={:.2}, Gap={:.2}",
            n_u, n_m, cross_geom.user_top1_movie_sim, cross_geom.modality_gap_l2
        );

        // 3a. Bipartite Catalog-Anchored Joint UMAP
        let user_on_movie_umap_coords =
            project_users_onto_movie_manifold(&x_users, &x_movies, &movie_umap_coords, 15);
        let bipartite_umap_path = output_dir.join(format!(
            "{}_umap_catalog_anchored_joint_users_movies.png",
            output_filename_root
        ));
        render_joint_scatter_png(
            &user_on_movie_umap_coords,
            &y_users,
            &movie_umap_coords,
            &y_movies,
            &format!(
                "{}: Joint UMAP [Bipartite Cross-Edges] ({})",
                output_filename_root, stats_suffix
            ),
            "Movie UMAP 1",
            "Movie UMAP 2",
            &bipartite_umap_path,
        )?;
        saved_files.push(bipartite_umap_path);

        // 3b. Raw Stacked Joint UMAP (shows raw uncentered modality gap on S^(d-1))
        let mut x_joint_raw: Vec<Vec<f32>> = Vec::with_capacity(n_u + n_m);
        x_joint_raw.extend_from_slice(&x_users);
        x_joint_raw.extend_from_slice(&x_movies);
        let raw_joint_umap_coords = run_cosine_umap(&x_joint_raw, 15, 0.1, 200, 42);
        let raw_joint_umap_path = output_dir.join(format!(
            "{}_umap_raw_stacked_joint_users_movies.png",
            output_filename_root
        ));
        render_joint_scatter_png(
            &raw_joint_umap_coords[..n_u],
            &y_users,
            &raw_joint_umap_coords[n_u..],
            &y_movies,
            &format!(
                "{}: Joint UMAP [Raw Stacked k-NN] ({})",
                output_filename_root, stats_suffix
            ),
            "UMAP 1",
            "UMAP 2",
            &raw_joint_umap_path,
        )?;
        saved_files.push(raw_joint_umap_path);

        // 3c & 3d. Modality-Centered Joint User + Movie Embeddings in the Shared Hypersphere
        let x_users_centered = center_and_renormalize(&x_users);
        let x_movies_centered = center_and_renormalize(&x_movies);
        let mut x_joint_centered: Vec<Vec<f32>> = Vec::with_capacity(n_u + n_m);
        x_joint_centered.extend_from_slice(&x_users_centered);
        x_joint_centered.extend_from_slice(&x_movies_centered);

        let joint_tsne_coords = run_cosine_tsne(&x_joint_centered, 30.0, 500, 42);
        let joint_tsne_path =
            output_dir.join(format!("{}_tsne_joint_users_movies.png", output_filename_root));
        render_joint_scatter_png(
            &joint_tsne_coords[..n_u],
            &y_users,
            &joint_tsne_coords[n_u..],
            &y_movies,
            &format!(
                "{}: Joint t-SNE [Modality-Centered] ({})",
                output_filename_root, stats_suffix
            ),
            "t-SNE 1",
            "t-SNE 2",
            &joint_tsne_path,
        )?;
        saved_files.push(joint_tsne_path);

        let joint_umap_coords = run_cosine_umap(&x_joint_centered, 15, 0.1, 200, 42);
        let joint_umap_path =
            output_dir.join(format!("{}_umap_joint_users_movies.png", output_filename_root));
        render_joint_scatter_png(
            &joint_umap_coords[..n_u],
            &y_users,
            &joint_umap_coords[n_u..],
            &y_movies,
            &format!(
                "{}: Joint UMAP [Modality-Centered] ({})",
                output_filename_root, stats_suffix
            ),
            "UMAP 1",
            "UMAP 2",
            &joint_umap_path,
        )?;
        saved_files.push(joint_umap_path);

        Ok((saved_files, cross_geom))
    }

    // =========================================================================
    // HYPERSPHERE GEOMETRY: WANG & ISOLA UNIFORMITY, ALIGNMENT & INTRINSIC k-NN HUBNESS
    // =========================================================================

    /// Computes global Wang & Isola log-uniformity and per-entity log radial potential on S^(d-1):
    ///     u_i = log( (1 / (N - 1)) * sum_{j != i} exp(-t * ||x_i - x_j||_2^2) )
    /// Lower (more negative) values indicate better spread across the unit hypersphere.
    fn calc_uniformity_and_potentials(embs: &[Vec<f32>], t_param: f64) -> (f64, Vec<f64>) {
        let n = embs.len();
        if n <= 1 {
            return (0.0, vec![0.0; n]);
        }
        let denom = (n - 1) as f64;

        let row_means: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| {
                let xi = &embs[i];
                let mut sum_k = 0.0_f64;
                for (j, xj) in embs.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let dot: f32 = xi.iter().zip(xj.iter()).map(|(&a, &b)| a * b).sum();
                    let sim = (dot as f64).clamp(-1.0, 1.0);
                    let dist_sq = (2.0 - 2.0 * sim).max(0.0);
                    sum_k += (-t_param * dist_sq).exp();
                }
                (sum_k / denom).max(1e-12)
            })
            .collect();

        let pointwise_log_potential: Vec<f64> = row_means.iter().map(|&m| m.ln()).collect();
        let mean_of_means = row_means.iter().sum::<f64>() / (n as f64);
        let global_uniformity = mean_of_means.max(1e-12).ln();

        (global_uniformity, pointwise_log_potential)
    }

    /// Computes intrinsic k-NN occurrence counts N_k(i) (excluding self) in the embedding space,
    /// returning `(k_occurrences, skewness, antihub_pct, max_hub_count)`.
    /// Skewness matches `scipy.stats.skew` (population 3rd standardized moment, `bias=True`).
    fn calc_knn_hubness(embs: &[Vec<f32>], k: usize) -> (Vec<u32>, f64, f64, u32) {
        let n = embs.len();
        if n <= k + 1 || k == 0 {
            return (vec![0u32; n], 0.0, 0.0, 0);
        }

        let per_row_topk: Vec<Vec<usize>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let xi = &embs[i];
                let mut sims: Vec<(usize, f32)> = Vec::with_capacity(n - 1);
                for (j, xj) in embs.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let dot: f32 = xi.iter().zip(xj.iter()).map(|(&a, &b)| a * b).sum();
                    sims.push((j, dot));
                }
                if sims.len() > k {
                    sims.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
                }
                sims[..k].iter().map(|&(idx, _)| idx).collect()
            })
            .collect();

        let mut k_occurrences = vec![0u32; n];
        for row in per_row_topk {
            for nbr in row {
                k_occurrences[nbr] += 1;
            }
        }

        let n_f = n as f64;
        let mean = k_occurrences.iter().map(|&c| c as f64).sum::<f64>() / n_f;
        let mut m2 = 0.0_f64;
        let mut m3 = 0.0_f64;
        let mut zero_count = 0usize;
        let mut max_hub = 0u32;

        for &c in &k_occurrences {
            if c == 0 {
                zero_count += 1;
            }
            if c > max_hub {
                max_hub = c;
            }
            let d = (c as f64) - mean;
            let d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
        }
        m2 /= n_f;
        m3 /= n_f;

        let hub_skewness = if m2 > 1e-12 {
            m3 / m2.powf(1.5)
        } else {
            0.0
        };
        let antihub_pct = (zero_count as f64) / n_f;

        (k_occurrences, hub_skewness, antihub_pct, max_hub)
    }

    /// Evaluates Wang & Isola Uniformity, Positive-Pair Alignment, and Intrinsic k-NN Hubness
    /// on deduplicated unit-normalized `user_repr_df` & `movie_repr_df`, exporting
    /// `user_embedding_hubness_{tag}.parquet` and `movie_embedding_hubness_{tag}.parquet`.
    fn calc_hypersphere_geometry_and_alignment(
        ctx: &EvalDataContext,
        user_repr_df: &DataFrame,
        movie_repr_df: &DataFrame,
        parquet_output_dir: &str,
        tag: &str,
    ) -> Result<serde_json::Value, Box<dyn Error + Send + Sync>> {
        let t_param = 2.0_f64;
        let knn_k = 20usize;

        let extract_ids = |df: &DataFrame, col_name: &str| -> Result<Vec<i32>, Box<dyn Error + Send + Sync>> {
            let s = df.column(col_name)?.cast(&DataType::Int32)?;
            Ok(s.i32()?.iter().map(|o| o.unwrap_or(0)).collect())
        };

        let user_ids = extract_ids(user_repr_df, "user_id")?;
        let movie_ids = extract_ids(movie_repr_df, "movie_id")?;
        let (x_users, y_users) =
            extract_unit_embeddings_and_tiers(user_repr_df, "embedding", "user_tier")
                .map_err(|e| format!("Failed extracting user embeddings for {tag}: {e}"))?;
        let (x_movies, y_movies) =
            extract_unit_embeddings_and_tiers(movie_repr_df, "embedding", "movie_tier")
                .map_err(|e| format!("Failed extracting movie embeddings for {tag}: {e}"))?;

        let mut metrics: HashMap<String, f64> = HashMap::new();

        // 1. Movie Uniformity & Intrinsic k-NN Hubness
        let (global_item_uniformity, movie_potentials) =
            calc_uniformity_and_potentials(&x_movies, t_param);
        let (movie_k_occ, item_hub_skew, item_antihub_pct, item_max_hub) =
            calc_knn_hubness(&x_movies, knn_k);

        metrics.insert("uniformity_global_item".to_string(), global_item_uniformity);
        metrics.insert(format!("hubness_item_k{}_skewness", knn_k), item_hub_skew);
        metrics.insert(format!("hubness_item_k{}_antihub_pct", knn_k), item_antihub_pct);
        metrics.insert(format!("hubness_item_k{}_max_count", knn_k), item_max_hub as f64);

        for m_tier in 0..=2_i32 {
            let tier_embs: Vec<Vec<f32>> = x_movies
                .iter()
                .zip(y_movies.iter())
                .filter(|&(_, &t)| t == m_tier)
                .map(|(v, _)| v.clone())
                .collect();
            if !tier_embs.is_empty() {
                let (tier_m_uni, _) = calc_uniformity_and_potentials(&tier_embs, t_param);
                let mut pot_sum = 0.0_f64;
                let mut occ_sum = 0.0_f64;
                let mut cnt = 0usize;
                for (idx, &t) in y_movies.iter().enumerate() {
                    if t == m_tier {
                        pot_sum += movie_potentials[idx];
                        occ_sum += movie_k_occ[idx] as f64;
                        cnt += 1;
                    }
                }
                let cnt_f = cnt as f64;
                metrics.insert(format!("uniformity_movie_tier_{}", m_tier), tier_m_uni);
                metrics.insert(format!("movie_potential_mean_tier_{}", m_tier), pot_sum / cnt_f);
                metrics.insert(
                    format!("hubness_item_k{}_mean_movie_tier_{}", knn_k, m_tier),
                    occ_sum / cnt_f,
                );
            } else {
                metrics.insert(format!("uniformity_movie_tier_{}", m_tier), 0.0);
                metrics.insert(format!("movie_potential_mean_tier_{}", m_tier), 0.0);
                metrics.insert(
                    format!("hubness_item_k{}_mean_movie_tier_{}", knn_k, m_tier),
                    0.0,
                );
            }
        }

        // 2. User Uniformity (Global & Per-Tier)
        let (global_user_uniformity, user_potentials) =
            calc_uniformity_and_potentials(&x_users, t_param);
        metrics.insert("uniformity_global_user".to_string(), global_user_uniformity);

        for u_tier in 0..=2_i32 {
            let tier_embs: Vec<Vec<f32>> = x_users
                .iter()
                .zip(y_users.iter())
                .filter(|&(_, &t)| t == u_tier)
                .map(|(v, _)| v.clone())
                .collect();
            let tier_u_uni = if !tier_embs.is_empty() {
                calc_uniformity_and_potentials(&tier_embs, t_param).0
            } else {
                0.0
            };
            metrics.insert(format!("uniformity_user_tier_{}", u_tier), tier_u_uni);
        }

        // 3. Positive-Pair Alignment: E[||u - m||_2^2] = E[2 - 2 <u, m>] over held-out pos_test_df
        let mut user_idx_map: FxHashMap<i32, usize> =
            FxHashMap::with_capacity_and_hasher(user_ids.len(), Default::default());
        for (idx, &uid) in user_ids.iter().enumerate() {
            user_idx_map.insert(uid, idx);
        }
        let mut movie_idx_map: FxHashMap<i32, usize> =
            FxHashMap::with_capacity_and_hasher(movie_ids.len(), Default::default());
        for (idx, &mid) in movie_ids.iter().enumerate() {
            movie_idx_map.insert(mid, idx);
        }

        let pos_df = ctx
            .pos_test_df
            .clone()
            .select([
                col("user_id").cast(DataType::Int32),
                col("movie_id").cast(DataType::Int32),
            ])
            .collect()?;

        let mut total_align_sum = 0.0_f64;
        let mut total_align_cnt = 0usize;
        let mut u_tier_sum = [0.0_f64; 3];
        let mut u_tier_cnt = [0usize; 3];
        let mut m_tier_sum = [0.0_f64; 3];
        let mut m_tier_cnt = [0usize; 3];

        let mut per_user_sum = vec![0.0_f64; user_ids.len()];
        let mut per_user_cnt = vec![0usize; user_ids.len()];
        let mut per_movie_sum = vec![0.0_f64; movie_ids.len()];
        let mut per_movie_cnt = vec![0usize; movie_ids.len()];

        let pos_uids = pos_df.column("user_id")?.i32()?;
        let pos_mids = pos_df.column("movie_id")?.i32()?;
        for (u_opt, m_opt) in pos_uids.iter().zip(pos_mids.iter()) {
            if let (Some(uid), Some(mid)) = (u_opt, m_opt) {
                if let (Some(&u_idx), Some(&m_idx)) =
                    (user_idx_map.get(&uid), movie_idx_map.get(&mid))
                {
                    let dot: f32 = x_users[u_idx]
                        .iter()
                        .zip(x_movies[m_idx].iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let dist_sq = (2.0 - 2.0 * (dot as f64).clamp(-1.0, 1.0)).max(0.0);

                    total_align_sum += dist_sq;
                    total_align_cnt += 1;

                    per_user_sum[u_idx] += dist_sq;
                    per_user_cnt[u_idx] += 1;
                    per_movie_sum[m_idx] += dist_sq;
                    per_movie_cnt[m_idx] += 1;

                    let ut = y_users[u_idx];
                    if (0..=2).contains(&ut) {
                        u_tier_sum[ut as usize] += dist_sq;
                        u_tier_cnt[ut as usize] += 1;
                    }
                    let mt = y_movies[m_idx];
                    if (0..=2).contains(&mt) {
                        m_tier_sum[mt as usize] += dist_sq;
                        m_tier_cnt[mt as usize] += 1;
                    }
                }
            }
        }

        let alignment_global = if total_align_cnt > 0 {
            total_align_sum / (total_align_cnt as f64)
        } else {
            0.0
        };
        metrics.insert("alignment_global".to_string(), alignment_global);
        metrics.insert("alignment_n_pairs".to_string(), total_align_cnt as f64);

        for t in 0..3 {
            metrics.insert(
                format!("alignment_user_tier_{}", t),
                if u_tier_cnt[t] > 0 {
                    u_tier_sum[t] / (u_tier_cnt[t] as f64)
                } else {
                    0.0
                },
            );
            metrics.insert(
                format!("alignment_movie_tier_{}", t),
                if m_tier_cnt[t] > 0 {
                    m_tier_sum[t] / (m_tier_cnt[t] as f64)
                } else {
                    0.0
                },
            );
        }

        // 4. Export Per-User and Per-Movie Geometry Parquets for Paired Testing
        let user_pos_alignment: Vec<Option<f64>> = per_user_sum
            .iter()
            .zip(per_user_cnt.iter())
            .map(|(&s, &c)| if c > 0 { Some(s / (c as f64)) } else { None })
            .collect();
        let mut user_geo_df = df!(
            "user_id" => &user_ids,
            "user_tier" => &y_users,
            "user_uniformity_potential" => &user_potentials,
            "user_pos_alignment" => &user_pos_alignment,
        )?;
        let user_parquet_path = Path::new(parquet_output_dir)
            .join(format!("user_embedding_hubness_{}.parquet", tag));
        ParquetWriter::new(&mut File::create(&user_parquet_path)?).finish(&mut user_geo_df)?;

        let movie_pos_alignment: Vec<Option<f64>> = per_movie_sum
            .iter()
            .zip(per_movie_cnt.iter())
            .map(|(&s, &c)| if c > 0 { Some(s / (c as f64)) } else { None })
            .collect();
        let knn_col_name = format!("movie_knn_hubness_k{}", knn_k);
        let mut movie_geo_df = DataFrame::new(
            movie_ids.len(),
            vec![
                Column::new(PlSmallStr::from_static("movie_id"), movie_ids),
                Column::new(PlSmallStr::from_static("movie_tier"), y_movies),
                Column::new(
                    PlSmallStr::from_static("movie_uniformity_potential"),
                    movie_potentials,
                ),
                Column::new(PlSmallStr::from_str(&knn_col_name), movie_k_occ),
                Column::new(
                    PlSmallStr::from_static("movie_pos_alignment"),
                    movie_pos_alignment,
                ),
            ],
        )?;
        let movie_parquet_path = Path::new(parquet_output_dir)
            .join(format!("movie_embedding_hubness_{}.parquet", tag));
        ParquetWriter::new(&mut File::create(&movie_parquet_path)?).finish(&mut movie_geo_df)?;

        // 5. Rule-Based Automated Conclusions (matching `retrieval_post_training_analysis.py`)
        let mut conclusions: Vec<String> = Vec::new();

        if global_item_uniformity > -1.0 {
            conclusions.push(format!(
                "ITEM COLLAPSE WARNING ({}): Global Item Uniformity is high ({:.2}). The movie catalog is densely clumped together, likely leading to low diversity.",
                tag, global_item_uniformity
            ));
        } else if global_item_uniformity < -2.5 {
            conclusions.push(format!(
                "HEALTHY ITEM DISPERSION ({}): Global Item Uniformity is excellent ({:.2}). Movies are well-distributed across the hypersphere.",
                tag, global_item_uniformity
            ));
        } else {
            conclusions.push(format!(
                "MODERATE ITEM UNIFORMITY ({}): Items are adequately distributed ({:.2}).",
                tag, global_item_uniformity
            ));
        }

        if item_hub_skew > 2.0 {
            conclusions.push(format!(
                "HIGH MOVIE HUBNESS WARNING ({}): Intrinsic k-NN occurrence skewness is {:.2} (Anti-hubs: {:.1}%, Max Hub: {}). A small set of hub movies dominates nearest-neighbor structure.",
                tag, item_hub_skew, item_antihub_pct * 100.0, item_max_hub
            ));
        } else {
            conclusions.push(format!(
                "LOW MOVIE HUBNESS ({}): Intrinsic k-NN occurrence skewness is well-controlled ({:.2}, Anti-hubs: {:.1}%, Max Hub: {}).",
                tag, item_hub_skew, item_antihub_pct * 100.0, item_max_hub
            ));
        }

        let u_uni_power = *metrics.get("uniformity_user_tier_0").unwrap_or(&0.0);
        let u_uni_light = *metrics.get("uniformity_user_tier_2").unwrap_or(&0.0);
        if global_user_uniformity > -2.0 {
            conclusions.push(format!(
                "USER MANIFOLD COLLAPSE WARNING ({}): Global User Uniformity is high ({:.2}). User query vectors are clumping into restricted islands on the hypersphere.",
                tag, global_user_uniformity
            ));
        } else if u_uni_power > u_uni_light + 0.35 {
            conclusions.push(format!(
                "POWER USER COLLAPSE ({}): Power users (Tier 0 uniformity: {:.2}) are significantly more clumped than Light users (Tier 2 uniformity: {:.2}).",
                tag, u_uni_power, u_uni_light
            ));
        } else {
            conclusions.push(format!(
                "USER GEOMETRY HEALTHY ({}): Global User Uniformity ({:.2}), Power users (Tier 0: {:.2}), and Light users (Tier 2: {:.2}) are well-spread across the hypersphere.",
                tag, global_user_uniformity, u_uni_power, u_uni_light
            ));
        }

        let a0 = *metrics.get("alignment_user_tier_0").unwrap_or(&0.0);
        let a1 = *metrics.get("alignment_user_tier_1").unwrap_or(&0.0);
        let a2 = *metrics.get("alignment_user_tier_2").unwrap_or(&0.0);
        let avg_alignment = (a0 + a1 + a2) / 3.0;
        if avg_alignment > 1.65 {
            conclusions.push(format!(
                "WEAK ALIGNMENT WARNING ({}): Average positive pair squared distance is {:.2} (Orthogonal/Random=2.0, Max=4.0). User embeddings struggle to align with held-out positives.",
                tag, avg_alignment
            ));
        } else if avg_alignment < 0.70 {
            conclusions.push(format!(
                "OVERFIT / NARROW CONE WARNING ({}): Average positive pair squared distance is {:.2}. Alignment is unusually tight, suggesting narrow item-clique memorization.",
                tag, avg_alignment
            ));
        } else {
            conclusions.push(format!(
                "HEALTHY MULTI-INTEREST ALIGNMENT ({}): Average positive pair squared distance is {:.2} (Tier 0: {:.2}, Tier 1: {:.2}, Tier 2: {:.2}).",
                tag, avg_alignment, a0, a1, a2
            ));
        }

        assert!(
            alignment_global.is_finite() && (-1e-9..=4.0 + 1e-9).contains(&alignment_global),
            "[Invariant Failed: calc_hypersphere_geometry_and_alignment/{}] alignment_global out of [0, 4]: {}",
            tag, alignment_global
        );
        assert_unit_interval(item_antihub_pct, "item_antihub_pct", tag);
        assert_all_finite(&metrics, &format!("calc_hypersphere_geometry_and_alignment:{}", tag));

        Ok(serde_json::json!({
            "metrics": metrics,
            "automated_conclusions": conclusions,
        }))
    }

    // ============================================================================
    // Internal Helpers: Polars Extraction, Cosine UMAP, Cosine t-SNE, Plotters PNG
    // ============================================================================

    fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        if lo == hi {
            sorted[lo]
        } else {
            let weight = pos - (lo as f64);
            sorted[lo] * (1.0 - weight) + sorted[hi] * weight
        }
    }

    /// Extracts unit-normalized embedding vectors and integer tier labels from a Polars `DataFrame`.
    /// Supports both `DataType::List(Float32/Float64)` and `DataType::Array(Float32/Float64, _)`.
    fn extract_unit_embeddings_and_tiers(
        df: &DataFrame,
        emb_col: &str,
        tier_col: &str,
    ) -> Result<(Vec<Vec<f32>>, Vec<i32>), Box<dyn Error>> {
        let n_rows = df.height();
        let tier_series = df.column(tier_col)?.cast(&DataType::Int32)?;
        let tier_ca = tier_series.i32()?;
        let tiers: Vec<i32> = (0..n_rows).map(|i| tier_ca.get(i).unwrap_or(0)).collect();

        let emb_series = df.column(emb_col)?;
        let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(n_rows);

        if let Ok(list_ca) = emb_series.list() {
            for i in 0..n_rows {
                let sub = list_ca
                    .get_as_series(i)
                    .ok_or("Missing embedding row in List column")?;
                let sub_f32 = sub.cast(&DataType::Float32)?;
                let ca = sub_f32.f32()?;
                let mut vec_i: Vec<f32> = (0..ca.len()).map(|j| ca.get(j).unwrap_or(0.0)).collect();
                l2_normalize_in_place(&mut vec_i);
                embeddings.push(vec_i);
            }
        } else {
            // Fallback if stored as FixedSizeList / Array
            let list_series = emb_series.cast(&DataType::List(Box::new(DataType::Float32)))?;
            let list_ca = list_series.list()?;
            for i in 0..n_rows {
                let sub = list_ca
                    .get_as_series(i)
                    .ok_or("Missing embedding row in Array column")?;
                let ca = sub.f32()?;
                let mut vec_i: Vec<f32> = (0..ca.len()).map(|j| ca.get(j).unwrap_or(0.0)).collect();
                l2_normalize_in_place(&mut vec_i);
                embeddings.push(vec_i);
            }
        }

        Ok((embeddings, tiers))
    }

    #[inline]
    fn l2_normalize_in_place(v: &mut [f32]) {
        let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
        let inv = 1.0 / norm_sq.sqrt().max(1e-12);
        for x in v.iter_mut() {
            *x *= inv;
        }
    }

    #[inline]
    fn cosine_dist(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
        (1.0 - dot).max(0.0)
    }

    /// Computes exact top-k nearest neighbors under cosine distance for each row in `x`.
    fn compute_cosine_knn(x: &[Vec<f32>], k: usize) -> (Vec<Vec<usize>>, Vec<Vec<f32>>) {
        let n = x.len();
        let k_actual = k.min(n.saturating_sub(1));
        let mut knn_indices = vec![Vec::with_capacity(k_actual); n];
        let mut knn_dists = vec![Vec::with_capacity(k_actual); n];

        for i in 0..n {
            let mut row_dists: Vec<(usize, f32)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| (j, cosine_dist(&x[i], &x[j])))
                .collect();

            if k_actual > 0 && row_dists.len() > k_actual {
                row_dists.select_nth_unstable_by(k_actual, |a, b| {
                    a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal)
                });
                row_dists.truncate(k_actual);
            }
            row_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

            knn_indices[i] = row_dists.iter().map(|&(idx, _)| idx).collect();
            knn_dists[i] = row_dists.iter().map(|&(_, d)| d).collect();
        }

        (knn_indices, knn_dists)
    }

    /// Deterministic 2D power-iteration PCA initialization so UMAP and t-SNE start from a
    /// globally aligned coordinate frame.
    fn pca_2d_init(x: &[Vec<f32>], scale: f32) -> Vec<[f32; 2]> {
        let n = x.len();
        if n == 0 {
            return Vec::new();
        }
        let d = x[0].len();
        let mut mean = vec![0.0_f64; d];
        for row in x {
            for (j, &v) in row.iter().enumerate() {
                mean[j] += v as f64;
            }
        }
        for m in mean.iter_mut() {
            *m /= n as f64;
        }

        // Covariance matrix C = X_centered^T X_centered (d x d, where d = 16)
        let mut cov = vec![vec![0.0_f64; d]; d];
        for row in x {
            for r in 0..d {
                let xr = (row[r] as f64) - mean[r];
                for c in r..d {
                    cov[r][c] += xr * ((row[c] as f64) - mean[c]);
                }
            }
        }
        for r in 0..d {
            for c in 0..r {
                cov[r][c] = cov[c][r];
            }
        }

        // Power iteration for top 2 eigenvectors
        let mut v1 = (0..d).map(|j| ((j + 1) as f64).sin()).collect::<Vec<f64>>();
        for _ in 0..40 {
            let mut next = vec![0.0_f64; d];
            for r in 0..d {
                for c in 0..d {
                    next[r] += cov[r][c] * v1[c];
                }
            }
            let norm = next.iter().map(|&z| z * z).sum::<f64>().sqrt().max(1e-12);
            for z in next.iter_mut() {
                *z /= norm;
            }
            v1 = next;
        }

        // Deflate cov by v1
        let mut lambda1 = 0.0_f64;
        for r in 0..d {
            for c in 0..d {
                lambda1 += v1[r] * cov[r][c] * v1[c];
            }
        }
        for r in 0..d {
            for c in 0..d {
                cov[r][c] -= lambda1 * v1[r] * v1[c];
            }
        }

        let mut v2 = (0..d).map(|j| ((j + 2) as f64).cos()).collect::<Vec<f64>>();
        for _ in 0..40 {
            let mut next = vec![0.0_f64; d];
            for r in 0..d {
                for c in 0..d {
                    next[r] += cov[r][c] * v2[c];
                }
            }
            let norm = next.iter().map(|&z| z * z).sum::<f64>().sqrt().max(1e-12);
            for z in next.iter_mut() {
                *z /= norm;
            }
            v2 = next;
        }

        let mut coords = Vec::with_capacity(n);
        let mut max_abs = 1e-6_f32;
        for row in x {
            let mut c0 = 0.0_f64;
            let mut c1 = 0.0_f64;
            for j in 0..d {
                let centered = (row[j] as f64) - mean[j];
                c0 += centered * v1[j];
                c1 += centered * v2[j];
            }
            let p0 = c0 as f32;
            let p1 = c1 as f32;
            max_abs = max_abs.max(p0.abs()).max(p1.abs());
            coords.push([p0, p1]);
        }

        for p in coords.iter_mut() {
            p[0] = (p[0] / max_abs) * scale;
            p[1] = (p[1] / max_abs) * scale;
        }
        coords
    }

    /// Self-contained Cosine UMAP implementation in pure Rust (fuzzy simplicial set + SGD layout).
    pub fn run_cosine_umap(
        x: &[Vec<f32>],
        n_neighbors: usize,
        min_dist: f32,
        n_epochs: usize,
        seed: u64,
    ) -> Vec<[f32; 2]> {
        let n = x.len();
        if n <= 2 {
            return vec![[0.0, 0.0]; n];
        }

        let (knn_idx, knn_dists) = compute_cosine_knn(x, n_neighbors);
        let target_log2 = (n_neighbors as f32).ln() / std::f32::consts::LN_2;

        // 1. Smooth kNN distances: find rho_i (distance to nearest neighbor) and sigma_i via binary search
        let mut directed_edges: FxHashMap<(usize, usize), f32> =
            FxHashMap::with_capacity_and_hasher(n * n_neighbors * 2, Default::default());

        for i in 0..n {
            let dists = &knn_dists[i];
            if dists.is_empty() {
                continue;
            }
            let rho = dists[0].max(0.0);
            let mut lo = 1e-5_f32;
            let mut hi = 10.0_f32;
            let mut sigma = 1.0_f32;

            for _ in 0..32 {
                sigma = 0.5 * (lo + hi);
                let sum_p: f32 = dists
                    .iter()
                    .map(|&d| (-(d - rho).max(0.0) / sigma).exp())
                    .sum();
                if sum_p > target_log2 {
                    hi = sigma;
                } else {
                    lo = sigma;
                }
            }

            for (&j, &d) in knn_idx[i].iter().zip(dists.iter()) {
                let w = (-(d - rho).max(0.0) / sigma).exp();
                directed_edges.insert((i, j), w);
            }
        }

        // 2. Fuzzy set union: w_sym(i, j) = w_ij + w_ji - w_ij * w_ji
        let mut edges: Vec<(usize, usize, f32)> = Vec::with_capacity(directed_edges.len());
        for (&(i, j), &w_ij) in directed_edges.iter() {
            let w_ji = *directed_edges.get(&(j, i)).unwrap_or(&0.0);
            if i < j || w_ji == 0.0 {
                let w_sym = w_ij + w_ji - w_ij * w_ji;
                if w_sym > 1e-3 {
                    edges.push((i, j, w_sym));
                    edges.push((j, i, w_sym));
                }
            }
        }

        // UMAP curve parameters (a, b) for min_dist = 0.1, spread = 1.0
        let (a, b) = if (min_dist - 0.1).abs() < 0.05 {
            (1.576943_f32, 0.8950609_f32)
        } else {
            (1.929_f32, 0.7915_f32)
        };

        let mut coords = pca_2d_init(x, 6.0);
        let mut rng_state = seed ^ 0x9E3779B97F4A7C15;
        let neg_sample_rate = 5usize;

        for epoch in 0..n_epochs {
            let alpha = 1.0_f32 * (1.0 - (epoch as f32) / (n_epochs as f32));
            for &(i, j, w) in &edges {
                // Sample edge with probability w
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let u_rand = ((rng_state >> 40) as f32) / ((1u64 << 24) as f32);
                if u_rand > w {
                    continue;
                }

                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dist_sq = (dx * dx + dy * dy).max(1e-4);
                let dist_pow_b = dist_sq.powf(b);

                // Attractive gradient
                let grad_coeff = (-2.0 * a * b * dist_pow_b / dist_sq) / (1.0 + a * dist_pow_b);
                let gx = (grad_coeff * dx).clamp(-4.0, 4.0) * alpha;
                let gy = (grad_coeff * dy).clamp(-4.0, 4.0) * alpha;
                coords[i][0] += gx;
                coords[i][1] += gy;
                coords[j][0] -= gx;
                coords[j][1] -= gy;

                // Negative sampling repulsive gradient
                for _ in 0..neg_sample_rate {
                    rng_state ^= rng_state << 13;
                    rng_state ^= rng_state >> 7;
                    rng_state ^= rng_state << 17;
                    let k = (rng_state as usize) % n;
                    if k == i {
                        continue;
                    }
                    let ndx = coords[i][0] - coords[k][0];
                    let ndy = coords[i][1] - coords[k][1];
                    let ndist_sq = (ndx * ndx + ndy * ndy).max(1e-3);
                    let ndist_pow_b = ndist_sq.powf(b);
                    let rep_coeff =
                        (2.0 * b) / ((0.001 + ndist_sq) * (1.0 + a * ndist_pow_b));
                    let rgx = (rep_coeff * ndx).clamp(-4.0, 4.0) * alpha;
                    let rgy = (rep_coeff * ndy).clamp(-4.0, 4.0) * alpha;
                    coords[i][0] += rgx;
                    coords[i][1] += rgy;
                }
            }
        }

        coords
    }

    /// Self-contained Cosine t-SNE in pure Rust (sparse k-NN Gaussian affinities + Student-t KL descent).
    pub fn run_cosine_tsne(
        x: &[Vec<f32>],
        perplexity: f32,
        n_iter: usize,
        seed: u64,
    ) -> Vec<[f32; 2]> {
        let n = x.len();
        if n <= 2 {
            return vec![[0.0, 0.0]; n];
        }

        let k_neighbors = ((3.0 * perplexity) as usize).clamp(15, 90).min(n - 1);
        let (knn_idx, knn_dists) = compute_cosine_knn(x, k_neighbors);
        let target_entropy = perplexity.ln();

        // 1. Compute conditional probabilities p_{j|i} via binary search for beta_i = 1 / (2 * sigma_i^2)
        let mut p_directed: FxHashMap<(usize, usize), f32> =
            FxHashMap::with_capacity_and_hasher(n * k_neighbors * 2, Default::default());

        for i in 0..n {
            let dists = &knn_dists[i];
            let mut beta = 1.0_f32;
            let mut beta_min = 0.0_f32;
            let mut beta_max = f32::INFINITY;
            let mut probs = vec![0.0_f32; dists.len()];

            for _ in 0..40 {
                let mut sum_p = 0.0_f32;
                for (m, &d) in dists.iter().enumerate() {
                    let p = (-beta * d * d).exp();
                    probs[m] = p;
                    sum_p += p;
                }
                sum_p = sum_p.max(1e-12);
                let mut h = 0.0_f32;
                for p in probs.iter_mut() {
                    *p /= sum_p;
                    if *p > 1e-12 {
                        h -= *p * p.ln();
                    }
                }
                let diff = h - target_entropy;
                if diff.abs() < 1e-4 {
                    break;
                }
                if diff > 0.0 {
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

            for (&j, &p) in knn_idx[i].iter().zip(probs.iter()) {
                p_directed.insert((i, j), p);
            }
        }

        // Symmetrize P_{ij} = (p_{j|i} + p_{i|j}) / (2N)
        let mut sym_edges: Vec<(usize, usize, f32)> = Vec::with_capacity(p_directed.len());
        let denom = 2.0 * (n as f32);
        for (&(i, j), &p_ij) in p_directed.iter() {
            let p_ji = *p_directed.get(&(j, i)).unwrap_or(&0.0);
            if i < j || p_ji == 0.0 {
                let p_sym = ((p_ij + p_ji) / denom).max(1e-12);
                sym_edges.push((i, j, p_sym));
            }
        }

        let mut y = pca_2d_init(x, 1.0);
        let mut vel = vec![[0.0_f32; 2]; n];
        let mut gains = vec![[1.0_f32; 2]; n];
        let mut grad = vec![[0.0_f32; 2]; n];
        let mut rng_state = seed ^ 0x517CC1B727220A95;
        let rep_samples = 64usize.min(n - 1);
        let lr = 200.0_f32;

        for iter in 0..n_iter {
            let exaggeration = if iter < 125 { 4.0_f32 } else { 1.0_f32 };
            let momentum = if iter < 125 { 0.5_f32 } else { 0.8_f32 };

            for g in grad.iter_mut() {
                g[0] = 0.0;
                g[1] = 0.0;
            }

            // Estimate normalization Z and repulsive forces via Monte Carlo sampling over all N nodes
            let mut z_sum = 0.0_f64;
            let sample_scale = ((n - 1) as f32) / (rep_samples as f32);

            for i in 0..n {
                for _ in 0..rep_samples {
                    rng_state ^= rng_state << 13;
                    rng_state ^= rng_state >> 7;
                    rng_state ^= rng_state << 17;
                    let j = (rng_state as usize) % n;
                    if j == i {
                        continue;
                    }
                    let dx = y[i][0] - y[j][0];
                    let dy = y[i][1] - y[j][1];
                    let q_num = 1.0 / (1.0 + dx * dx + dy * dy);
                    z_sum += (q_num * sample_scale) as f64;
                }
            }
            let z_inv = (1.0 / z_sum.max(1e-9)) as f32;

            // Attractive forces along sparse k-NN edges: 4 * (exaggeration * P_ij) * q_num * (y_i - y_j)
            for &(i, j, p_ij) in &sym_edges {
                let dx = y[i][0] - y[j][0];
                let dy = y[i][1] - y[j][1];
                let q_num = 1.0 / (1.0 + dx * dx + dy * dy);
                let f_attr = 4.0 * (p_ij * exaggeration) * q_num;
                let fx = f_attr * dx;
                let fy = f_attr * dy;
                grad[i][0] += fx;
                grad[i][1] += fy;
                grad[j][0] -= fx;
                grad[j][1] -= fy;
            }

            // Repulsive forces: -4 * (q_num / Z) * q_num * (y_i - y_j)
            for i in 0..n {
                for _ in 0..rep_samples {
                    rng_state ^= rng_state << 13;
                    rng_state ^= rng_state >> 7;
                    rng_state ^= rng_state << 17;
                    let j = (rng_state as usize) % n;
                    if j == i {
                        continue;
                    }
                    let dx = y[i][0] - y[j][0];
                    let dy = y[i][1] - y[j][1];
                    let q_num = 1.0 / (1.0 + dx * dx + dy * dy);
                    let f_rep = 4.0 * (q_num * z_inv) * q_num * sample_scale;
                    grad[i][0] -= f_rep * dx;
                    grad[i][1] -= f_rep * dy;
                }
            }

            // Update with adaptive gains and momentum
            let mut mean_x = 0.0_f32;
            let mut mean_y = 0.0_f32;
            for i in 0..n {
                for d in 0..2 {
                    let same_sign = (grad[i][d] > 0.0) == (vel[i][d] > 0.0);
                    gains[i][d] = if same_sign {
                        (gains[i][d] * 0.8).max(0.01)
                    } else {
                        gains[i][d] + 0.2
                    };
                    vel[i][d] = momentum * vel[i][d] - lr * gains[i][d] * grad[i][d];
                    y[i][d] += vel[i][d];
                }
                mean_x += y[i][0];
                mean_y += y[i][1];
            }
            mean_x /= n as f32;
            mean_y /= n as f32;
            for p in y.iter_mut() {
                p[0] -= mean_x;
                p[1] -= mean_y;
            }
        }

        y
    }

    fn compute_axis_bounds(coords: &[[f32; 2]]) -> (f32, f32, f32, f32) {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for &[x, y] in coords {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let pad_x = ((max_x - min_x) * 0.07).max(0.5);
        let pad_y = ((max_y - min_y) * 0.07).max(0.5);
        (min_x - pad_x, max_x + pad_x, min_y - pad_y, max_y + pad_y)
    }

    /// Renders a single-modality tier-stratified scatter plot to PNG using `plotters`.
    fn render_tier_scatter_png(
        coords: &[[f32; 2]],
        tiers: &[i32],
        title: &str,
        x_label: &str,
        y_label: &str,
        legend_title: &str,
        out_path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        let root = BitMapBackend::new(out_path, (1200, 960)).into_drawing_area();
        root.fill(&WHITE)?;

        let (min_x, max_x, min_y, max_y) = compute_axis_bounds(coords);

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 24).into_font())
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(55)
            .build_cartesian_2d(min_x..max_x, min_y..max_y)?;

        chart
            .configure_mesh()
            .x_desc(x_label)
            .y_desc(y_label)
            .axis_desc_style(("sans-serif", 18))
            .label_style(("sans-serif", 14))
            .light_line_style(RGBColor(235, 235, 235))
            .draw()?;

        // Tab10 palette matching Python seaborn ("tab10": 0=Blue, 1=Orange, 2=Green)
        let tier_colors: [(i32, RGBColor); 3] = [
            (0, RGBColor(31, 119, 180)),
            (1, RGBColor(255, 127, 14)),
            (2, RGBColor(44, 160, 44)),
        ];

        for (tier_val, color) in tier_colors {
            let pts: Vec<(f32, f32)> = coords
                .iter()
                .zip(tiers.iter())
                .filter(|&(_, &t)| t == tier_val)
                .map(|(&[x, y], _)| (x, y))
                .collect();

            let label = format!("{} {}", legend_title, tier_val);
            chart
                .draw_series(
                    pts.into_iter()
                        .map(|(x, y)| Circle::new((x, y), 3, color.mix(0.80).filled())),
                )?
                .label(label)
                .legend(move |(x, y)| Circle::new((x + 8, y), 5, color.filled()));
        }

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .background_style(WHITE.mix(0.9))
            .border_style(BLACK.mix(0.4))
            .label_font(("sans-serif", 15))
            .draw()?;

        root.present()?;
        Ok(())
    }

    /// Renders the Joint User + Movie Shared-Hypersphere scatter plot to PNG using `plotters`.
    fn render_joint_scatter_png(
        user_coords: &[[f32; 2]],
        user_tiers: &[i32],
        movie_coords: &[[f32; 2]],
        movie_tiers: &[i32],
        title: &str,
        x_label: &str,
        y_label: &str,
        out_path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        let root = BitMapBackend::new(out_path, (1300, 980)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut all_coords: Vec<[f32; 2]> = Vec::with_capacity(user_coords.len() + movie_coords.len());
        all_coords.extend_from_slice(user_coords);
        all_coords.extend_from_slice(movie_coords);
        let (min_x, max_x, min_y, max_y) = compute_axis_bounds(&all_coords);

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 19).into_font())
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(55)
            .build_cartesian_2d(min_x..max_x, min_y..max_y)?;

        chart
            .configure_mesh()
            .x_desc(x_label)
            .y_desc(y_label)
            .axis_desc_style(("sans-serif", 18))
            .label_style(("sans-serif", 14))
            .light_line_style(RGBColor(235, 235, 235))
            .draw()?;

        // 1. Draw Users first (Circles in cool blue shades)
        let user_styles: [(i32, &str, RGBColor); 3] = [
            (0, "User Tier 0 (Power)", RGBColor(31, 119, 180)),
            (1, "User Tier 1 (Mid)", RGBColor(107, 174, 214)),
            (2, "User Tier 2 (Light)", RGBColor(158, 202, 225)),
        ];

        for (t_val, label_str, color) in user_styles {
            let pts: Vec<(f32, f32)> = user_coords
                .iter()
                .zip(user_tiers.iter())
                .filter(|&(_, &t)| t == t_val)
                .map(|(&[x, y], _)| (x, y))
                .collect();

            chart
                .draw_series(
                    pts.into_iter()
                        .map(|(x, y)| Circle::new((x, y), 3, color.mix(0.45).filled())),
                )?
                .label(label_str)
                .legend(move |(x, y)| Circle::new((x + 8, y), 5, color.filled()));
        }

        // 2. Draw Movies on top (Triangles in high-contrast Red / Orange / Green)
        let movie_styles: [(i32, &str, RGBColor); 3] = [
            (1, "Movie Tier 1 (Torso)", RGBColor(255, 127, 14)),
            (2, "Movie Tier 2 (Tail)", RGBColor(44, 160, 44)),
            (0, "Movie Tier 0 (Head)", RGBColor(214, 39, 40)),
        ];

        for (t_val, label_str, color) in movie_styles {
            let pts: Vec<(f32, f32)> = movie_coords
                .iter()
                .zip(movie_tiers.iter())
                .filter(|&(_, &t)| t == t_val)
                .map(|(&[x, y], _)| (x, y))
                .collect();

            chart
                .draw_series(
                    pts.into_iter()
                        .map(|(x, y)| TriangleMarker::new((x, y), 5, color.mix(0.85).filled())),
                )?
                .label(label_str)
                .legend(move |(x, y)| TriangleMarker::new((x + 8, y), 6, color.filled()));
        }

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .background_style(WHITE.mix(0.92))
            .border_style(BLACK.mix(0.4))
            .label_font(("sans-serif", 15))
            .draw()?;

        root.present()?;
        Ok(())
    }



    /// Renders a high-resolution Lorenz curve PNG with shaded Gini inequality area
    /// using `plotters::BitMapBackend` (matches `retrieval_post_training_analysis.py::plot_lorenz_curve`).
    fn render_lorenz_curve_png(
        lorenz_curve: &[f64],
        top_k: usize,
        tag: &str,
        gini_score: f64,
        out_path: &Path,
    ) -> Result<(), Box<dyn Error>> {
        if lorenz_curve.is_empty() {
            return Ok(());
        }
        ensure_plotters_font_registered();

        let root = BitMapBackend::new(out_path, (900, 680)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(
                format!("Catalog Recommendation Inequality ({}, k={})", tag, top_k),
                ("sans-serif", 22).into_font(),
            )
            .margin(25)
            .x_label_area_size(48)
            .y_label_area_size(58)
            .build_cartesian_2d(0.0_f64..100.0_f64, 0.0_f64..1.0_f64)?;

        chart
            .configure_mesh()
            .x_desc("Cumulative % of Movie Catalog (Least to Most Popular)")
            .y_desc("Cumulative % of Recommendation Slots")
            .axis_desc_style(("sans-serif", 16))
            .label_style(("sans-serif", 13))
            .light_line_style(RGBColor(235, 235, 235))
            .draw()?;

        let mut model_pts: Vec<(f64, f64)> = Vec::with_capacity(lorenz_curve.len() + 1);
        model_pts.push((0.0, 0.0));
        let n_pts = lorenz_curve.len() as f64;
        for (idx, &y) in lorenz_curve.iter().enumerate() {
            let x = ((idx + 1) as f64) * 100.0 / n_pts;
            model_pts.push((x, y.clamp(0.0, 1.0)));
        }

        // Shade Gini inequality polygon between perfect equality (y = x/100) and Lorenz curve
        let mut poly_pts: Vec<(f64, f64)> = Vec::with_capacity(model_pts.len() + 2);
        poly_pts.extend_from_slice(&model_pts);
        poly_pts.push((100.0, 1.0));
        poly_pts.push((0.0, 0.0));
        chart.draw_series(std::iter::once(Polygon::new(
            poly_pts,
            RGBColor(0, 0, 139).mix(0.12).filled(),
        )))?;

        // Line of Perfect Equality
        let eq_color = RGBColor(128, 128, 128);
        chart
            .draw_series(LineSeries::new(
                vec![(0.0, 0.0), (100.0, 1.0)],
                eq_color.stroke_width(2),
            ))?
            .label("Perfect Equality (Gini=0.0)")
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], eq_color.stroke_width(2)));

        // Model's Lorenz Curve
        let model_color = RGBColor(0, 0, 139);
        chart
            .draw_series(LineSeries::new(model_pts, model_color.stroke_width(3)))?
            .label(format!("Model @ k={} (Gini={:.2})", top_k, gini_score))
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], model_color.stroke_width(3)));

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperLeft)
            .background_style(WHITE.mix(0.92))
            .border_style(BLACK.mix(0.4))
            .label_font(("sans-serif", 15))
            .draw()?;

        root.present()?;
        Ok(())
    }

    /// Centers a modality's unit vectors by subtracting their mean direction and re-normalizing to S^(d-1).
    /// Removes any constant modality-cone translation offset (Liang et al., NeurIPS 2022).
    fn center_and_renormalize(x: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = x.len();
        if n == 0 {
            return Vec::new();
        }
        let d = x[0].len();
        let mut mean = vec![0.0_f32; d];
        for row in x {
            for (j, &v) in row.iter().enumerate() {
                mean[j] += v;
            }
        }
        for m in mean.iter_mut() {
            *m /= n as f32;
        }
        let mut out = Vec::with_capacity(n);
        for row in x {
            let mut v: Vec<f32> = row.iter().zip(mean.iter()).map(|(&a, &m)| a - m).collect();
            l2_normalize_in_place(&mut v);
            out.push(v);
        }
        out
    }

    /// Projects each user directly into the 2D Movie UMAP coordinate frame using strictly
    /// bipartite User -> Movie cosine k-NN edges (matching `reducer_movie.transform(X_users)`).
    fn project_users_onto_movie_manifold(
        x_users: &[Vec<f32>],
        x_movies: &[Vec<f32>],
        movie_coords_2d: &[[f32; 2]],
        k: usize,
    ) -> Vec<[f32; 2]> {
        let n_u = x_users.len();
        let n_m = x_movies.len();
        if n_u == 0 || n_m == 0 {
            return vec![[0.0, 0.0]; n_u];
        }
        let k_actual = k.min(n_m).max(1);
        let mut user_coords = Vec::with_capacity(n_u);

        for u_vec in x_users {
            let mut dists: Vec<(usize, f32)> = (0..n_m)
                .map(|m_idx| (m_idx, cosine_dist(u_vec, &x_movies[m_idx])))
                .collect();

            if dists.len() > k_actual {
                dists.select_nth_unstable_by(k_actual, |a, b| {
                    a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal)
                });
                dists.truncate(k_actual);
            }
            dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

            let rho = dists[0].1.max(0.0);
            let sigma = (dists[k_actual - 1].1 - rho).max(1e-3);
            let mut w_sum = 0.0_f32;
            let mut cx = 0.0_f32;
            let mut cy = 0.0_f32;

            for &(m_idx, d) in &dists {
                let w = (-(d - rho).max(0.0) / sigma).exp();
                cx += w * movie_coords_2d[m_idx][0];
                cy += w * movie_coords_2d[m_idx][1];
                w_sum += w;
            }
            w_sum = w_sum.max(1e-9);
            user_coords.push([cx / w_sum, cy / w_sum]);
        }

        user_coords
    }


    // =========================================================================
    // FAST SYNTHETIC UNIT TESTS (ZERO TFS / TRITON / MOVIELENS DEPENDENCIES)
    // Run with: `cargo test --test post_training_analysis unit_tests`
    // =========================================================================
    mod unit_tests {
        use super::*;

        fn make_temp_dirs(test_name: &str) -> (PathBuf, PathBuf, PathBuf) {
            let root = std::env::temp_dir().join(format!(
                "pta_unit_test_{}_{}",
                test_name,
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            let summary = root.join("summary");
            let parquet = root.join("parquet");
            fs::create_dir_all(&summary).expect("create temp summary dir");
            fs::create_dir_all(&parquet).expect("create temp parquet dir");
            (root, summary, parquet)
        }

        fn build_user_gt_counts(pos_test_df: &LazyFrame, movie_tiers_df: &LazyFrame) -> LazyFrame {
            pos_test_df
                .clone()
                .left_join(movie_tiers_df.clone(), col("movie_id"), col("movie_id"))
                .group_by([col("user_id")])
                .agg([
                    len().alias("total_positives"),
                    col("movie_tier").eq(lit(0i32)).sum().alias("gt_pos_tier_0"),
                    col("movie_tier").eq(lit(1i32)).sum().alias("gt_pos_tier_1"),
                    col("movie_tier").eq(lit(2i32)).sum().alias("gt_pos_tier_2"),
                ])
        }

        fn build_base_synthetic_ctx() -> EvalDataContext {
            // 6 movies with IDs 101..=106 (offset = 101), 2 per tier
            let movie_tiers_df = df!(
                "movie_id" => &[101i32, 102, 103, 104, 105, 106],
                "movie_tier" => &[0i32, 0, 1, 1, 2, 2],
            )
            .unwrap()
            .lazy();

            // 6 users with IDs 1..=6, 2 per tier
            let user_tiers_df = df!(
                "user_id" => &[1i32, 2, 3, 4, 5, 6],
                "user_tier" => &[0i32, 0, 1, 1, 2, 2],
            )
            .unwrap()
            .lazy();

            // Train positives: movie 101 appears 7 times (log2(8)=3.0), 102 appears 3 times (log2(4)=2.0),
            // 103 appears 1 time (log2(2)=1.0), 104..106 appear 0 times (log2(1)=0.0)
            let pos_train_df = df!(
                "user_id" => &[1i32, 2, 3, 4, 5, 6, 1, 1, 2, 3, 4],
                "movie_id" => &[101i32, 101, 101, 101, 101, 101, 101, 102, 102, 102, 103],
                "rating" => &[5i32; 11],
                "timestamp" => &[100i64; 11],
            )
            .unwrap()
            .lazy();

            // Full train adds disliked ratings on 104, 105, 106
            let full_train_df = df!(
                "user_id" => &[1i32, 2, 3, 4, 5, 6, 1, 1, 2, 3, 4, 5, 6, 2],
                "movie_id" => &[101i32, 101, 101, 101, 101, 101, 101, 102, 102, 102, 103, 104, 105, 106],
                "rating" => &[5i32, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 1, 1, 1],
                "timestamp" => &[100i64; 14],
            )
            .unwrap()
            .lazy();

            let pos_test_df = df!(
                "user_id" => &[1i32, 1, 2, 3, 4, 5, 6],
                "movie_id" => &[101i32, 105, 103, 102, 104, 105, 106],
                "rating" => &[5i32; 7],
                "timestamp" => &[200i64; 7],
            )
            .unwrap()
            .lazy();

            // 6 unit vectors in R^4 for movies 101..=106
            let s = std::f32::consts::FRAC_1_SQRT_2;
            let movie_catalog_embs = vec![
                1.0, 0.0, 0.0, 0.0, // 101
                0.0, 1.0, 0.0, 0.0, // 102
                0.0, 0.0, 1.0, 0.0, // 103
                0.0, 0.0, 0.0, 1.0, // 104
                s, s, 0.0, 0.0,     // 105
                0.0, 0.0, s, s,     // 106
            ];

            EvalDataContext {
                train_history_df: full_train_df.clone(),
                pos_train_df: pos_train_df.clone(),
                full_train_df: full_train_df.clone(),
                pos_val_df: pos_train_df.clone(),
                full_val_df: full_train_df.clone(),
                pos_test_df: pos_test_df.clone(),
                full_test_df: pos_test_df,
                has_full_test_split: false,
                movie_tiers_df,
                user_tiers_df,
                movie_catalog_embs,
                movie_id_offset_to_0: 101,
                tower_embed_len: 4,
            }
        }

        #[test]
        fn test_data_shifts_exact_emds_and_taxonomy() {
            // 1. Exact 1D EMD sanity checks
            assert!((calc_earth_mover_distance_3([0.5, 0.3, 0.2], [0.5, 0.3, 0.2]) - 0.0).abs() < 1e-12);
            assert!((calc_earth_mover_distance_3([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]) - 1.0).abs() < 1e-12);
            assert!((calc_earth_mover_distance_3([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]) - 0.5).abs() < 1e-12);

            let (root, summary, _) = make_temp_dirs("data_shifts");

            // 2. Identical train/val/test splits -> 0.0 split EMDs
            let mut ctx = build_base_synthetic_ctx();
            ctx.pos_test_df = ctx.pos_train_df.clone();
            ctx.full_test_df = ctx.full_train_df.clone();
            ctx.has_full_test_split = true;

            let res_zero = calc_data_shifts(&ctx, summary.to_str().unwrap()).unwrap();
            assert!(res_zero["movie_tier_emd_train_to_test"].as_f64().unwrap().abs() < 1e-12);
            assert!(res_zero["user_tier_emd_train_to_test"].as_f64().unwrap().abs() < 1e-12);
            assert!(res_zero["P_X_emd_train_to_test"].as_f64().unwrap().abs() < 1e-12);
            assert!(res_zero["P_Y|X_emd_train_to_test"].as_f64().unwrap().abs() < 1e-12);

            // 3. Pure Covariate Shift: P(Y=1|X) stays identical (50% hit rate in every tier),
            //    while P(X) moves from Tier 0 (train/val) to Tier 2 (test) -> P_X_emd == 1.0
            let train_pos = df!(
                "user_id" => &[1i32, 2, 3, 4],
                "movie_id" => &[101i32, 101, 103, 105],
                "rating" => &[5i32; 4],
                "timestamp" => &[10i64; 4],
            )
            .unwrap()
            .lazy();
            let train_full = df!(
                "user_id" => &[1i32, 2, 3, 4, 1, 2, 3, 4],
                "movie_id" => &[101i32, 101, 103, 105, 101, 101, 103, 105],
                "rating" => &[5i32, 5, 5, 5, 1, 1, 1, 1],
                "timestamp" => &[10i64; 8],
            )
            .unwrap()
            .lazy();
            // Test keeps exact 50% hit rate per tier, but shifts exposure mass heavily to Tier 2
            let test_pos = df!(
                "user_id" => &[1i32, 2, 3, 4],
                "movie_id" => &[101i32, 103, 105, 106],
                "rating" => &[5i32; 4],
                "timestamp" => &[20i64; 4],
            )
            .unwrap()
            .lazy();
            let test_full = df!(
                "user_id" => &[1i32, 2, 3, 4, 1, 2, 3, 4],
                "movie_id" => &[101i32, 103, 105, 106, 101, 103, 105, 106],
                "rating" => &[5i32, 5, 5, 5, 1, 1, 1, 1],
                "timestamp" => &[20i64; 8],
            )
            .unwrap()
            .lazy();

            ctx.pos_train_df = train_pos.clone();
            ctx.full_train_df = train_full.clone();
            ctx.pos_val_df = train_pos;
            ctx.full_val_df = train_full;
            ctx.pos_test_df = test_pos;
            ctx.full_test_df = test_full;

            let res_cov = calc_data_shifts(&ctx, summary.to_str().unwrap()).unwrap();
            assert!(res_cov["P_X_emd_train_to_test"].as_f64().unwrap() > 0.20);
            assert!(res_cov["P_Y|X_emd_train_to_test"].as_f64().unwrap() < 1e-12);
            let concl_joined = res_cov["automated_conclusions"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join(" | ");
            assert!(
                concl_joined.contains("Covariate shift"),
                "Expected Covariate shift diagnosis, got: {}",
                concl_joined
            );

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn test_metrics0_exact_values_and_metamorphic_invariants() {
            let (root, summary, parquet) = make_temp_dirs("metrics0");
            let ctx = build_base_synthetic_ctx();

            // 2 users, k=4:
            //   User 1 has 2 positives: 101 (tier 0) and 105 (tier 2)
            //   User 2 has 1 positive : 103 (tier 1)
            let pos_df = df!(
                "user_id" => &[1i32, 1, 2],
                "movie_id" => &[101i32, 105, 103],
                "rating" => &[5i32, 5, 5],
                "timestamp" => &[200i64, 200, 200],
            )
            .unwrap()
            .lazy();
            let gt_counts = build_user_gt_counts(&pos_df, &ctx.movie_tiers_df);

            let user_ids = [1i32, 2];
            // User 1 slate: [101 (hit@1), 102, 105 (hit@3), 104]
            //   recall = 2/2 = 1.0, prec = 2/4 = 0.5, rr = 1/1 = 1.0
            //   dcg = 1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5
            //   idcg(2) = 1/log2(2) + 1/log2(3) = 1.0 + 1/log2(3)
            // User 2 slate: [102, 103 (hit@2), 104, 106]
            //   recall = 1/1 = 1.0, prec = 1/4 = 0.25, rr = 1/2 = 0.5
            //   dcg = 1/log2(3), idcg(1) = 1.0 -> ndcg = 1/log2(3)
            let neighbors = [101i32, 102, 105, 104, 102, 103, 104, 106];

            let (m1, _) = _metrics0(
                4,
                6,
                &pos_df,
                &ctx.movie_tiers_df,
                &ctx.user_tiers_df,
                &gt_counts,
                &user_ids,
                &[],
                &neighbors,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "exact_check",
            )
            .unwrap();

            let expected_u1_ndcg = (1.0 + 0.5) / (1.0 + 1.0 / 3.0_f64.log2());
            let expected_u2_ndcg = 1.0 / 3.0_f64.log2();
            let expected_ndcg = 0.5 * (expected_u1_ndcg + expected_u2_ndcg);
            let expected_mrr = 0.5 * (1.0 + 0.5);

            assert!((m1["recall_at_4_mean"] - 1.0).abs() < 1e-9);
            assert!((m1["precision_at_4_mean"] - 0.375).abs() < 1e-9);
            assert!((m1["mrr_at_4_mean"] - expected_mrr).abs() < 1e-9);
            assert!((m1["ndcg_at_4_mean"] - expected_ndcg).abs() < 1e-9);

            // Row-order invariance: reverse pos_test_df rows -> identical MRR & NDCG
            let pos_reversed = df!(
                "user_id" => &[2i32, 1, 1],
                "movie_id" => &[103i32, 105, 101],
                "rating" => &[5i32, 5, 5],
                "timestamp" => &[200i64, 200, 200],
            )
            .unwrap()
            .lazy();
            let gt_counts_rev = build_user_gt_counts(&pos_reversed, &ctx.movie_tiers_df);
            let (m_rev, _) = _metrics0(
                4,
                6,
                &pos_reversed,
                &ctx.movie_tiers_df,
                &ctx.user_tiers_df,
                &gt_counts_rev,
                &user_ids,
                &[],
                &neighbors,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "rev_check",
            )
            .unwrap();
            assert!((m1["mrr_at_4_mean"] - m_rev["mrr_at_4_mean"]).abs() < 1e-12);
            assert!((m1["ndcg_at_4_mean"] - m_rev["ndcg_at_4_mean"]).abs() < 1e-12);

            // Metamorphic ranking test: promote User 2's hit from rank 2 -> rank 1
            let neighbors_promoted = [101i32, 102, 105, 104, 103, 102, 104, 106];
            let (m_prom, _) = _metrics0(
                4,
                6,
                &pos_df,
                &ctx.movie_tiers_df,
                &ctx.user_tiers_df,
                &gt_counts,
                &user_ids,
                &[],
                &neighbors_promoted,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "promoted_check",
            )
            .unwrap();
            assert!((m_prom["recall_at_4_mean"] - m1["recall_at_4_mean"]).abs() < 1e-12);
            assert!(m_prom["ndcg_at_4_mean"] > m1["ndcg_at_4_mean"]);
            assert!(m_prom["mrr_at_4_mean"] > m1["mrr_at_4_mean"]);

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn test_coverage_gini_entropy_lorenz_extremes_and_scale_invariance() {
            let (root, summary, parquet) = make_temp_dirs("coverage_gini");
            let ctx = build_base_synthetic_ctx();
            let gt_counts = build_user_gt_counts(&ctx.pos_test_df, &ctx.movie_tiers_df);
            let user_ids = [1i32, 2, 3, 4, 5, 6];

            // Case A: Extreme collapse — movie 101 receives 100% of recommendations
            let collapsed_neighbors = [101i32, 101, 101, 101, 101, 101];
            let (m_col, _) = _coverage_and_gini(
                1,
                6,
                &ctx,
                &gt_counts,
                &user_ids,
                &[],
                &collapsed_neighbors,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "collapsed",
            )
            .unwrap();
            assert!((m_col["gini_at_1_full_collapsed"] - 1.0).abs() < 1e-9);
            assert!(m_col["uniformity_entropy_at_1_full_collapsed"].abs() < 1e-9);
            assert!((m_col["effective_catalog_size_at_1_full_collapsed"] - 1.0).abs() < 1e-9);
            assert!((m_col["coverage_at_1_full_collapsed"] - (1.0 / 6.0)).abs() < 1e-9);
            assert!(summary.join("lorenz_curve_top_1_collapsed.json").is_file());
            assert!(parquet.join("item_frequencies_top_1_collapsed.parquet").is_file());

            // Case B: Perfect uniformity — all 6 movies receive exactly 1 recommendation
            let uniform_neighbors = [101i32, 102, 103, 104, 105, 106];
            let (m_uni, _) = _coverage_and_gini(
                1,
                6,
                &ctx,
                &gt_counts,
                &user_ids,
                &[],
                &uniform_neighbors,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "uniform",
            )
            .unwrap();
            assert!(m_uni["gini_at_1_full_uniform"].abs() < 1e-9);
            assert!((m_uni["uniformity_entropy_at_1_full_uniform"] - 1.0).abs() < 1e-9);
            assert!((m_uni["effective_catalog_size_at_1_full_uniform"] - 6.0).abs() < 1e-9);
            assert!((m_uni["coverage_at_1_full_uniform"] - 1.0).abs() < 1e-9);

            // Case C: Scale invariance — 3x frequency scaling preserves Gini, Entropy & Effective Catalog Size
            let skew_1x = [101i32, 101, 101, 102, 102, 103];
            let (m_1x, _) = _coverage_and_gini(
                1,
                6,
                &ctx,
                &gt_counts,
                &user_ids,
                &[],
                &skew_1x,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "skew1x",
            )
            .unwrap();
            let skew_3x = [
                101i32, 101, 101, 101, 101, 101, 101, 101, 101, 102, 102, 102, 102, 102, 102, 103,
                103, 103,
            ];
            let (m_3x, _) = _coverage_and_gini(
                3,
                6,
                &ctx,
                &gt_counts,
                &user_ids,
                &[],
                &skew_3x,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "skew3x",
            )
            .unwrap();
            assert!((m_1x["gini_at_1_full_skew1x"] - m_3x["gini_at_3_full_skew3x"]).abs() < 1e-9);
            assert!(
                (m_1x["uniformity_entropy_at_1_full_skew1x"]
                    - m_3x["uniformity_entropy_at_3_full_skew3x"])
                .abs()
                    < 1e-9
            );
            assert!(
                (m_1x["effective_catalog_size_at_1_full_skew1x"]
                    - m_3x["effective_catalog_size_at_3_full_skew3x"])
                .abs()
                    < 1e-9
            );

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn test_popularity_bias_log_amplification_and_parquet_contract() {
            let (root, summary, parquet) = make_temp_dirs("pop_bias");
            let ctx = build_base_synthetic_ctx();
            let gt_counts = build_user_gt_counts(&ctx.pos_test_df, &ctx.movie_tiers_df);

            // Recall from build_base_synthetic_ctx:
            //   log2(1 + count): 101 -> 3.0, 102 -> 2.0, 103 -> 1.0, 104/105/106 -> 0.0
            //   User 1 test positives: [101, 105] -> gt_log_pop = (3.0 + 0.0) / 2 = 1.5
            //   User 2 test positives: [103]      -> gt_log_pop = 1.0
            // Recommend [101, 102] (mean log_pop = 2.5) to both users -> amplification > 1.15x
            let user_ids = [1i32, 2];
            let neighbors = [101i32, 102, 101, 102];

            let (m, concl) = _popularity_bias(
                2,
                6,
                &ctx,
                &gt_counts,
                &user_ids,
                &[],
                &neighbors,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "pop_amp",
            )
            .unwrap();

            assert!((m["mean_retrieved_log_pop_k_2_pop_amp"] - 2.5).abs() < 1e-9);
            assert!((m["mean_ground_truth_log_pop_pop_amp"] - 1.25).abs() < 1e-9);
            assert!((m["delta_log_pop_mean_k_2_pop_amp"] - 1.25).abs() < 1e-9);
            assert!((m["log_pop_amplification_ratio_k_2_pop_amp"] - 2.0).abs() < 1e-9);
            assert!(concl.iter().any(|c| c.contains("[HIGH POPULARITY BIAS]")));

            // Verify Parquet contract expected by `compare_post_training_analysis.rs`
            let pq_path = parquet.join("popularity_bias_k_2_pop_amp.parquet");
            let df = ParquetReader::new(File::open(&pq_path).unwrap()).finish().unwrap();
            for required_col in [
                "user_id",
                "user_tier",
                "rec_mean_pop",
                "pop_bias_delta",
                "retrieved_log_pop",
                "ground_truth_log_pop",
                "delta_log_pop",
            ] {
                assert!(
                    df.schema().contains(required_col),
                    "Missing expected column '{}' in popularity_bias parquet",
                    required_col
                );
            }

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn test_diversity_metrics_random_baselines_and_determinism() {
            let (root, summary, parquet) = make_temp_dirs("diversity");
            let ctx = build_base_synthetic_ctx();
            let gt_counts = build_user_gt_counts(&ctx.pos_test_df, &ctx.movie_tiers_df);

            // 2 users with disjoint slates of orthogonal movie vectors:
            //   User 1 -> [101, 102] (cos=0 -> dist=1.0)
            //   User 2 -> [103, 104] (cos=0 -> dist=1.0)
            // Disjoint slates -> Jaccard = 0.0 -> interlist_diversity = 1.0
            let user_ids = [1i32, 2];
            let neighbors = [101i32, 102, 103, 104];
            let catalog_size = 6usize;

            let (m1, _) = _diversity_metrics(
                2,
                catalog_size,
                &ctx,
                &gt_counts,
                &user_ids,
                &[],
                &neighbors,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "div_run1",
            )
            .unwrap();
            let (m2, _) = _diversity_metrics(
                2,
                catalog_size,
                &ctx,
                &gt_counts,
                &user_ids,
                &[],
                &neighbors,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
                "div_run2",
            )
            .unwrap();

            let expected_rand_j = 2.0 / ((2 * catalog_size - 2) as f64); // 2 / 10 = 0.2
            assert!((m1["interlist_diversity_mean_k_2_div_run1"] - 1.0).abs() < 1e-9);
            assert!((m1["intralist_diversity_mean_k_2_div_run1"] - 1.0).abs() < 1e-9);
            assert!((m1["expected_random_jaccard_k_2_div_run1"] - expected_rand_j).abs() < 1e-12);
            assert!(m1["mean_jaccard_similarity_k_2_div_run1"].abs() < 1e-9);
            // Monte Carlo random ILD baseline must be bit-identical across runs
            assert_eq!(
                m1["ild_random_baseline_k_2_div_run1"],
                m2["ild_random_baseline_k_2_div_run2"]
            );

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn test_hypersphere_geometry_cross_modality_and_spherical_fidelity() {
            let (root, _, parquet) = make_temp_dirs("hypersphere");
            let mut ctx = build_base_synthetic_ctx();

            // 3 users with known unit embeddings matching/orthogonal/antipodal to movies 101..103:
            //   u1 = [1,0,0,0], m101 = [1,0,0,0] -> align dist^2 = 0.0
            //   u2 = [1,0,0,0], m102 = [0,1,0,0] -> align dist^2 = 2.0
            //   u3 = [-1,0,0,0], m101 = [1,0,0,0] -> align dist^2 = 4.0
            // Mean positive alignment = (0 + 2 + 4) / 3 = 2.0
            ctx.pos_test_df = df!(
                "user_id" => &[1i32, 2, 3],
                "movie_id" => &[101i32, 102, 101],
                "rating" => &[5i32, 5, 5],
                "timestamp" => &[200i64, 200, 200],
            )
            .unwrap()
            .lazy();

            let mut user_tier_map = FxHashMap::default();
            user_tier_map.insert(1, 0);
            user_tier_map.insert(2, 1);
            user_tier_map.insert(3, 2);

            let mut movie_tier_map = FxHashMap::default();
            for (mid, t) in [(101, 0), (102, 0), (103, 1), (104, 1), (105, 2), (106, 2)] {
                movie_tier_map.insert(mid, t);
            }

            // Include repeated occurrence for user 1 (identical vectors) -> R_bar == 1.0
            let raw_u_ids = [1i32, 1, 2, 3];
            let raw_u_embs = [
                1.0f32, 0.0, 0.0, 0.0, // u1 copy 1
                1.0, 0.0, 0.0, 0.0,    // u1 copy 2
                1.0, 0.0, 0.0, 0.0,    // u2
                -1.0, 0.0, 0.0, 0.0,   // u3
            ];
            let (u_df, u_fid) = deduplicate_and_eval_spherical_reprs(
                &raw_u_ids,
                &raw_u_embs,
                4,
                &user_tier_map,
                "user_id",
                "user_tier",
            )
            .unwrap();
            assert_eq!(u_fid.n_unique_entities, 3);
            assert_eq!(u_fid.n_multi_occurrence_entities, 1);
            assert!((u_fid.mean_resultant_length_avg - 1.0).abs() < 1e-9);

            let raw_m_ids = [101i32, 102, 103, 104, 105, 106];
            let (m_df, _) = deduplicate_and_eval_spherical_reprs(
                &raw_m_ids,
                &ctx.movie_catalog_embs,
                4,
                &movie_tier_map,
                "movie_id",
                "movie_tier",
            )
            .unwrap();

            // Cross-modality geometry check
            let (x_u, _) = extract_unit_embeddings_and_tiers(&u_df, "embedding", "user_tier").unwrap();
            let (x_m, _) = extract_unit_embeddings_and_tiers(&m_df, "embedding", "movie_tier").unwrap();
            let cg = compute_cross_modality_geometry(&x_u, &x_m);
            assert_eq!(cg.n_users, 3);
            assert_eq!(cg.n_movies, 6);
            assert!(cg.modality_gap_l2.is_finite() && cg.modality_gap_l2 >= 0.0);
            // u1 & u2 have top1 sim = 1.0 (with m101); u3=[-1,0,0,0] has top1 sim = 0.0 (with m102/103/104/106)
            assert!((cg.user_top1_movie_sim - (2.0 / 3.0)).abs() < 1e-6);

            let geo = calc_hypersphere_geometry_and_alignment(
                &ctx,
                &u_df,
                &m_df,
                parquet.to_str().unwrap(),
                "unit_geo",
            )
            .unwrap();
            let align_global = geo["metrics"]["alignment_global"].as_f64().unwrap();
            assert!((align_global - 2.0).abs() < 1e-6);

            // Verify exported Parquets match `compare_post_training_analysis.rs` contract
            let u_pq = ParquetReader::new(
                File::open(parquet.join("user_embedding_hubness_unit_geo.parquet")).unwrap(),
            )
            .finish()
            .unwrap();
            assert!(u_pq.schema().contains("user_uniformity_potential"));
            assert!(u_pq.schema().contains("user_pos_alignment"));

            let m_pq = ParquetReader::new(
                File::open(parquet.join("movie_embedding_hubness_unit_geo.parquet")).unwrap(),
            )
            .finish()
            .unwrap();
            assert!(m_pq.schema().contains("movie_uniformity_potential"));
            assert!(m_pq.schema().contains("movie_knn_hubness_k20"));
            assert!(m_pq.schema().contains("movie_pos_alignment"));

            let _ = fs::remove_dir_all(&root);
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn test_reranker_diagnostics_rank_agreement_and_contextual_hubness() {
            let (root, summary, parquet) = make_temp_dirs("s2_s3_diag");
            let mut ctx = build_base_synthetic_ctx();
            ctx.pos_test_df = df!(
                "user_id" => &[1i32, 2, 3],
                "movie_id" => &[101i32, 102, 103],
                "rating" => &[5i32, 5, 5],
                "timestamp" => &[200i64, 200, 200],
            )
            .unwrap()
            .lazy();
            let gt_counts = build_user_gt_counts(&ctx.pos_test_df, &ctx.movie_tiers_df);

            // User 1 (reranked): Stage-2 has hit at rank 2 [104, 101]; Stage-3 promotes hit to rank 1 [101, 104] -> WIN
            // User 2 (reranked): Both have hit at rank 1 [102, 104] -> TIE
            // User 3 (cold-start fallback, indicator=0): Both identical [103, 104]
            let s3 = Stage3Output {
                selected_indices: vec![0, 1, 2],
                user_ids: vec![1, 2, 3],
                timestamps: vec![200, 200, 200],
                user_embeddings: vec![0.0; 12],
                ann_rr_k_ids: vec![104, 101, 102, 104, 103, 104],
                ranker_rr_k_ids: vec![104, 101, 102, 104, 103, 104],
                reranker_movie_ids: vec![101, 104, 102, 104, 103, 104],
                reranker_scores: vec![0.9, 0.1, 0.9, 0.1, 0.9, 0.1],
                reranked_indicators: vec![1, 1, 0],
                reranker_top_k: 2,
                quantize_mode: "fp32".to_string(),
                elapsed_secs: 0.3,
            };

            let rr_diag = calc_reranker_diagnostics(
                &ctx,
                &s3,
                &gt_counts,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
            )
            .await
            .unwrap();
            assert!((rr_diag["metrics"]["n_users_reranked"].as_f64().unwrap() - 2.0).abs() < 1e-9);
            assert!((rr_diag["metrics"]["n_users_cold_start_fallback"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!((rr_diag["metrics"]["reranked_only_win_rate_vs_s2"].as_f64().unwrap() - 0.5).abs() < 1e-9);
            assert!(rr_diag["metrics"]["reranked_only_ndcg_delta_at_2"].as_f64().unwrap() > 0.0);

            // Rank agreement: reversed 3-item slate has overlap == 1.0, Spearman rho == -1.0
            let ra = rank_agreement_and_churn(
                3,
                &[1i32],
                &[101, 102, 103],
                &[103, 102, 101],
                "_unit",
                "StageA",
                "StageB",
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
            )
            .await
            .unwrap();
            assert!((ra["metrics"]["mean_overlap_at_3"].as_f64().unwrap() - 1.0).abs() < 1e-9);
            assert!((ra["metrics"]["mean_spearman_rho_at_3"].as_f64().unwrap() - (-1.0)).abs() < 1e-9);

            // Contextual hubness: identical user & candidate reprs -> mean_sim == 1.0 (SEVERE OVERSMOOTHING)
            let s2 = Stage2Output {
                movie_ids: vec![101, 102, 101, 102],
                scores: vec![0.9, 0.8, 0.9, 0.8],
                user_reprs: vec![1.0, 0.0, 1.0, 0.0],
                cand_reprs: vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                ranker_top_k: 2,
                out_features: 2,
            };
            let ctx_h = contextual_hubness(
                &ctx,
                &[1, 2],
                &s2,
                parquet.to_str().unwrap(),
                summary.to_str().unwrap(),
            )
            .await
            .unwrap();
            assert!(
                (ctx_h["metrics"]["ctx_hubness_mean_sim_ranker_contextual_k_2"]
                    .as_f64()
                    .unwrap()
                    - 1.0)
                    .abs()
                    < 1e-6
            );

            let _ = fs::remove_dir_all(&root);
        }
    }

}
