//! ============================================================================
//! Post-Training Model Comparison & Statistical Significance Suite
//! (`compare_post_training_analysis.rs`)
//! ============================================================================
//!
//! USAGE (run from `inference_src/`):
//!    to compare 2 models 'A' and 'B', for which 'A' is assumed to be the baseline,
//!    and 'B' is the most recent
//!
//!   1. Edit the default paths & tags in `set_script_variables(...)` and run via `cargo test`:
//!        cd inference_src
//!        cargo test -p inference_engine --release --test compare_post_training_analysis \
//!          compare_post_training_analysis::test_compare_two_runs -- --exact --nocapture
//!
//!   2. Override paths and tags at runtime via environment variables (`cargo test` consumes
//!      CLI flags itself, so env vars are the standard way to pass parameters to `cargo test`):
//!        cd inference_src
//!        SUMMARY_PATH_A=path_3/post_training_analysis_q01_r03_rr01 \
//!        PARQUET_PATH_A=path_3/parquet_metrics_q01_r03_rr01 \
//!        SUMMARY_PATH_B=path_4/post_training_analysis_q01_r03_rr01 \
//!        PARQUET_PATH_B=path_4/parquet_metrics_q01_r03_rr01 \
//!        OUTPUT_DIR=bin \
//!        TAG_A=run3 \
//!        TAG_B=run4 \
//!          cargo test -p inference_engine --release --test compare_post_training_analysis \
//!          compare_post_training_analysis::test_compare_two_runs -- --exact --nocapture
//!
//!      Primary env vars (read inside `set_script_variables`, preferred over defaults):
//!        - `SUMMARY_PATH_A`  (Baseline Run A summary JSON dir)
//!        - `PARQUET_PATH_A`  (Baseline Run A per-entity Parquet dir)
//!        - `SUMMARY_PATH_B`  (Candidate Run B summary JSON dir)
//!        - `PARQUET_PATH_B`  (Candidate Run B per-entity Parquet dir)
//!        - `OUTPUT_DIR`      (Parent output dir; results are written into
//!                             `<OUTPUT_DIR>/compose_<TAG_A>_vs_<TAG_B>`, which is
//!                             dropped and recreated on every run)
//!        - `TAG_A`           (Baseline Run A name used in reports, charts, and output folder; default: `"A"`)
//!        - `TAG_B`           (Candidate Run B name used in reports, charts, and output folder; default: `"B"`)
//!
//!      Optional env vars (normally not needed -- funnel depth is auto-detected from
//!      `analysis_metadata.json` in `SUMMARY_PATH_A` / `SUMMARY_PATH_B`):
//!        - `ALPHA`           (Significance threshold, default: `0.05`)
//!        - `ANALYSIS_TYPE`   (`auto`|`Stage1`|`Stage1Stage2`|`Stage1Stage2Stage3`; default: `auto`)
//!
//!   3. Standalone CLI binary (if declared as a `[[bin]]` target -- CLI flags take priority
//!      over env vars, which take priority over defaults in `set_script_variables`):
//!        cd inference_src
//!        cargo run -p inference_engine --release --bin compare_post_training_analysis -- \
//!          --summary-path-a path_3/post_training_analysis_q01_r03_rr01 \
//!          --parquet-path-a path_3/parquet_metrics_q01_r03_rr01 \
//!          --summary-path-b path_4/post_training_analysis_q01_r03_rr01 \
//!          --parquet-path-b path_4/parquet_metrics_q01_r03_rr01 \
//!          --output-dir bin \
//!          --tag-a run3 \
//!          --tag-b run4
//!
//!   4. Fast hermetic unit tests only:
//!        cd inference_src
//!        cargo test -p inference_engine --test compare_post_training_analysis \
//!          unit_tests -- --nocapture
//!
//! ============================================================================
//!
//! Offline A/B evaluation harness that compares two runs produced by
//! `post_training_analysis_by_agent.rs` -- a Baseline (`tag_a`) and a Candidate
//! (`tag_b`) -- across summary JSONs, per-entity Parquet tables, and comparison charts.
//!
//! Funnel-Depth Auto-Detection (`CompareAnalysisType::Auto`, default):
//!   - Reads `analysis_metadata.json` in `summary_path_a` and `summary_path_b`
//!     (falling back to Parquet filenames if absent) and compares up to the shared
//!     funnel depth of both runs:
//!       * `Stage1`:             Primary endpoint = `retrieval_ann_<cut_k>` (e.g. @20)
//!       * `Stage1Stage2`:       Primary endpoint = `ranker_<ranker_k>` (e.g. @20)
//!       * `Stage1Stage2Stage3`: Primary endpoint = `reranker_<reranker_k>` (e.g. @5)
//!
//! Execution Pipeline:
//!   [1/4] Summary JSON Diffs: Compares scalar metrics, Lorenz curve shifts,
//!         data-shift EMDs, and side-by-side per-run conclusions.
//!   [2/4] Paired Significance Tests: Inner-joins per-user (`user_id`) and
//!         per-item (`movie_id`) Parquet tables, running both a parametric
//!         paired Student's t-test and a non-parametric Wilcoxon signed-rank
//!         test globally and stratified by `user_tier` / `movie_tier`.
//!   [3/4] Executive Synthesis & Business Value Scorecard: Verifies dataset split
//!         parity, classifies statistically confirmed improvements/regressions,
//!         scores 6 (or 7 with Stage-3) business pillars, and issues a promotion
//!         verdict.
//!   [4/4] Comparison Graphics: Renders native `plotters` PNGs for the primary
//!         endpoint and hypersphere geometry.
//!
//! ----------------------------------------------------------------------------
//! SUMMARY OF GENERATED OUTPUTS & FIGURES (`<output_dir>/compose_<tag_a>_vs_<tag_b>`)
//! ----------------------------------------------------------------------------
//! JSON Reports:
//!   - `summary_metrics.json`
//!       * `metadata`: Resolved `analysis_type`, `primary_endpoint_tag/k`,
//!         detected `funnel_ks`, run paths/tags, `analysis_metadata`, `alpha`.
//!       * `summary_json_comparisons`: File-by-file scalar diffs (`baseline_a`,
//!         `candidate_b`, `abs_diff`, `rel_diff_pct`, `polarity`, `status`) and
//!         Lorenz shift summaries.
//!       * `paired_parquet_significance_tests`: Per-Parquet matched entity counts
//!         plus global and tier-stratified paired Student's t-test and Wilcoxon
//!         signed-rank statistics (`mean_paired_diff`, 95% CI, Cohen's `d_z`, p-values).
//!   - `summary_conclusions.json`
//!       * `comparison_metadata`, `best_model_by_business_goal`,
//!         `executive_business_decision_matrix`, `business_value_scorecard`,
//!         `executive_highlights`, confirmed improvements/regressions, and per-run
//!         automated conclusions side-by-side.
//!
//! Diagnostic Figures (PNG):
//!   - `lorenz_curve_comparison_<primary_tag>.png`
//!   - `user_tier_stratification_<primary_tag>.png`
//!   - `hypersphere_geometry_comparison_<twotower|gatv2>.png`
//! ============================================================================

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::error::Error;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;

use clap::{Parser, ValueEnum};
use plotters::prelude::{
    BitMapBackend, ChartBuilder, Color, IntoDrawingArea, IntoFont, LineSeries, PathElement,
    RGBColor, Rectangle, BLACK, WHITE,
};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub mod helper {
    // Include helper functions directly
    include!("helper.rs");
    include!("helper_users.rs");
}
use helper::{ensure_plotters_font_registered, get_bin_dir};

/// Funnel depth / model stages to compare.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompareAnalysisType {
    /// Auto-detect from `analysis_metadata.json` (or fallback to parquet filenames).
    Auto,
    /// Compare Stage-1 retrieval only (TwoTowerDNN + ANN).
    Stage1,
    /// Compare Stage-1 retrieval + Stage-2 GATv2 ranker.
    Stage1Stage2,
    /// Compare Stage-1 retrieval + Stage-2 GATv2 ranker + Stage-3 Qwen2.5 reranker.
    Stage1Stage2Stage3,
}

impl CompareAnalysisType {
    pub fn as_str(&self) -> &'static str {
        match self {
            CompareAnalysisType::Auto => "Auto",
            CompareAnalysisType::Stage1 => "Stage1",
            CompareAnalysisType::Stage1Stage2 => "Stage1Stage2",
            CompareAnalysisType::Stage1Stage2Stage3 => "Stage1Stage2Stage3",
        }
    }

    fn from_meta_str(s: &str) -> Option<Self> {
        match s.trim() {
            "Stage1" => Some(CompareAnalysisType::Stage1),
            "Stage1Stage2" => Some(CompareAnalysisType::Stage1Stage2),
            "Stage1Stage2Stage3" => Some(CompareAnalysisType::Stage1Stage2Stage3),
            _ => None,
        }
    }

    fn depth(&self) -> u8 {
        match self {
            CompareAnalysisType::Auto => 0,
            CompareAnalysisType::Stage1 => 1,
            CompareAnalysisType::Stage1Stage2 => 2,
            CompareAnalysisType::Stage1Stage2Stage3 => 3,
        }
    }

    fn from_depth(d: u8) -> Self {
        match d {
            1 => CompareAnalysisType::Stage1,
            2 => CompareAnalysisType::Stage1Stage2,
            _ => CompareAnalysisType::Stage1Stage2Stage3,
        }
    }

    pub fn parse_cli(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(CompareAnalysisType::Auto),
            "stage1" | "s1" | "1" => Ok(CompareAnalysisType::Stage1),
            "stage1stage2" | "stage1_stage2" | "stage1-stage2" | "s12" | "12" | "2" => {
                Ok(CompareAnalysisType::Stage1Stage2)
            }
            "stage1stage2stage3" | "stage1_stage2_stage3" | "stage1-stage2-stage3" | "s123"
            | "123" | "3" => Ok(CompareAnalysisType::Stage1Stage2Stage3),
            other => Err(format!(
                "Invalid ANALYSIS_TYPE='{}'; expected auto, Stage1|s1|1, Stage1Stage2|s12|2, or Stage1Stage2Stage3|s123|3",
                other
            )),
        }
    }

}

/// Optional CLI flags parsed by `clap` when running as a standalone binary.
/// All flags are optional; any omitted flag falls back to environment variables
/// and then to the editable defaults inside `set_script_variables(...)`.
#[derive(Parser, Debug, Clone, Default)]
#[command(name = "compare-post-training-runs")]
#[command(about = "Compares summary JSONs and runs paired t-tests & Wilcoxon signed-rank tests on Parquet outputs")]
pub struct CliArgs {
    /// Path to Baseline (Run A) summary JSON directory
    #[arg(long)]
    pub summary_path_a: Option<PathBuf>,

    /// Path to Baseline (Run A) per-entity Parquet directory
    #[arg(long)]
    pub parquet_path_a: Option<PathBuf>,

    /// Path to Candidate (Run B) summary JSON directory
    #[arg(long)]
    pub summary_path_b: Option<PathBuf>,

    /// Path to Candidate (Run B) per-entity Parquet directory
    #[arg(long)]
    pub parquet_path_b: Option<PathBuf>,

    /// Parent directory inside which `compose_<tag_a>_vs_<tag_b>` will be created
    #[arg(long)]
    pub output_dir: Option<PathBuf>,

    /// Tag / readable name for Baseline Run A (default: "A")
    #[arg(long)]
    pub tag_a: Option<String>,

    /// Tag / readable name for Candidate Run B (default: "B")
    #[arg(long)]
    pub tag_b: Option<String>,

    /// Significance threshold alpha for paired t-test and Wilcoxon test (default: 0.05)
    #[arg(long)]
    pub alpha: Option<f64>,

    /// Optional funnel depth override (default: auto-detected from analysis_metadata.json)
    #[arg(long, value_enum)]
    pub analysis_type: Option<CompareAnalysisType>,
}

/// Resolved configuration consumed by `compare_post_training_runs(...)`.
#[derive(Debug, Clone)]
pub struct CompareArgs {
    pub summary_dir_a: PathBuf,
    pub parquet_dir_a: PathBuf,
    pub summary_dir_b: PathBuf,
    pub parquet_dir_b: PathBuf,
    /// Bottom-most comparison output directory (`<base_output_dir>/compose_<tag_a>_vs_<tag_b>`),
    /// dropped and recreated by `set_script_variables(...)`.
    pub output_dir: PathBuf,
    pub tag_a: String,
    pub tag_b: String,
    pub alpha: f64,
    pub analysis_type: CompareAnalysisType,
}

/// Editable default paths and tags fed into `resolve_script_variables(...)`.
#[derive(Debug, Clone)]
struct ScriptDefaults {
    summary_path_a: PathBuf,
    parquet_path_a: PathBuf,
    summary_path_b: PathBuf,
    parquet_path_b: PathBuf,
    output_dir: PathBuf,
    tag_a: String,
    tag_b: String,
    alpha: f64,
    analysis_type: CompareAnalysisType,
}

/// Validates that a run tag is non-empty and safe to embed in a single directory name
/// (rejecting path separators or `.` / `..` segments before `remove_dir_all`).
fn validate_run_tag(var_name: &str, raw: &str) -> Result<String, Box<dyn Error + Send + Sync>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{} must not be empty", var_name).into());
    }
    if trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
    {
        return Err(format!(
            "Invalid {}='{}': must be a single path-safe tag without '/', '\\', or '..'",
            var_name, raw
        )
        .into());
    }
    Ok(trimmed.to_string())
}

/// Resolves an input directory path by checking (in order):
///   1. As-is (absolute path or relative to current working directory)
///   2. Relative to `project_root` (handles running from `inference_src/` with repo-root paths)
///   3. Relative to `bin_dir` (handles bare directory names inside `bin/`)
/// Canonicalizes the matched path when found on disk; otherwise returns the original path.
fn resolve_input_path(raw: &Path, project_root: &Path, bin_dir: Option<&Path>) -> PathBuf {
    if raw.is_absolute() {
        return fs::canonicalize(raw).unwrap_or_else(|_| raw.to_path_buf());
    }
    if raw.exists() {
        return fs::canonicalize(raw).unwrap_or_else(|_| raw.to_path_buf());
    }
    let from_root = project_root.join(raw);
    if from_root.exists() {
        return fs::canonicalize(&from_root).unwrap_or(from_root);
    }
    if let Some(bdir) = bin_dir {
        let from_bin = bdir.join(raw);
        if from_bin.exists() {
            return fs::canonicalize(&from_bin).unwrap_or(from_bin);
        }
    }
    raw.to_path_buf()
}

/// Resolves the parent `base_output_dir` (creating it if missing), then drops and recreates
/// the bottom-most comparison directory `<base_output_dir>/compose_<tag_a>_vs_<tag_b>` and
/// returns its canonicalized path as `output_dir`.
fn resolve_and_recreate_compose_output_dir(
    raw_base_output_dir: &Path,
    project_root: &Path,
    tag_a: &str,
    tag_b: &str,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let base_candidate = if raw_base_output_dir.is_absolute() {
        raw_base_output_dir.to_path_buf()
    } else {
        let starts_with_bin = raw_base_output_dir
            .components()
            .next()
            .and_then(|c| c.as_os_str().to_str())
            == Some("bin");
        let cwd_parent_exists = raw_base_output_dir
            .parent()
            .map(|p| !p.as_os_str().is_empty() && p.exists())
            .unwrap_or(false);
        if starts_with_bin || (!raw_base_output_dir.exists() && !cwd_parent_exists) {
            project_root.join(raw_base_output_dir)
        } else {
            raw_base_output_dir.to_path_buf()
        }
    };
    fs::create_dir_all(&base_candidate)?;

    let leaf_dir = base_candidate.join(format!("compose_{}_vs_{}", tag_a, tag_b));
    if leaf_dir.exists() {
        fs::remove_dir_all(&leaf_dir)?;
    }
    fs::create_dir_all(&leaf_dir)?;
    Ok(fs::canonicalize(&leaf_dir).unwrap_or(leaf_dir))
}

/// Pure helper that merges CLI flags > environment variables > `defaults`, resolves input paths,
/// drops & recreates `<output_dir>/compose_<tag_a>_vs_<tag_b>`, and returns `CompareArgs`.
fn resolve_script_variables<F>(
    cli: Option<&CliArgs>,
    defaults: &ScriptDefaults,
    project_root: &Path,
    bin_dir: Option<&Path>,
    env_lookup: F,
) -> Result<CompareArgs, Box<dyn Error + Send + Sync>>
where
    F: Fn(&str) -> Option<String>,
{
    let env_var = |key: &str| -> Option<String> {
        env_lookup(key).and_then(|val| {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        })
    };

    let pick_path = |cli_val: Option<&PathBuf>, env_key: &str, default_val: &Path| -> PathBuf {
        if let Some(p) = cli_val {
            return p.clone();
        }
        if let Some(s) = env_var(env_key) {
            return PathBuf::from(s);
        }
        default_val.to_path_buf()
    };

    let pick_string = |cli_val: Option<&String>, env_key: &str, default_val: &str| -> String {
        if let Some(s) = cli_val {
            return s.clone();
        }
        if let Some(s) = env_var(env_key) {
            return s;
        }
        default_val.to_string()
    };

    let raw_summary_a = pick_path(
        cli.and_then(|c| c.summary_path_a.as_ref()),
        "SUMMARY_PATH_A",
        &defaults.summary_path_a,
    );
    let raw_parquet_a = pick_path(
        cli.and_then(|c| c.parquet_path_a.as_ref()),
        "PARQUET_PATH_A",
        &defaults.parquet_path_a,
    );
    let raw_summary_b = pick_path(
        cli.and_then(|c| c.summary_path_b.as_ref()),
        "SUMMARY_PATH_B",
        &defaults.summary_path_b,
    );
    let raw_parquet_b = pick_path(
        cli.and_then(|c| c.parquet_path_b.as_ref()),
        "PARQUET_PATH_B",
        &defaults.parquet_path_b,
    );
    let raw_base_output_dir = pick_path(
        cli.and_then(|c| c.output_dir.as_ref()),
        "OUTPUT_DIR",
        &defaults.output_dir,
    );

    let raw_tag_a = pick_string(cli.and_then(|c| c.tag_a.as_ref()), "TAG_A", &defaults.tag_a);
    let raw_tag_b = pick_string(cli.and_then(|c| c.tag_b.as_ref()), "TAG_B", &defaults.tag_b);
    let tag_a = validate_run_tag("TAG_A", &raw_tag_a)?;
    let tag_b = validate_run_tag("TAG_B", &raw_tag_b)?;
    if tag_a == tag_b {
        return Err(format!(
            "TAG_A and TAG_B must be distinct so A vs B comparisons are unambiguous (both were '{}')",
            tag_a
        )
        .into());
    }

    let alpha = if let Some(a) = cli.and_then(|c| c.alpha) {
        a
    } else if let Some(s) = env_var("ALPHA") {
        s.parse::<f64>()
            .map_err(|e| format!("Invalid ALPHA='{}': {}", s, e))?
    } else {
        defaults.alpha
    };
    if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return Err(format!("Invalid alpha={}: must be finite and in (0, 1)", alpha).into());
    }

    let analysis_type = if let Some(at) = cli.and_then(|c| c.analysis_type) {
        at
    } else if let Some(s) = env_var("ANALYSIS_TYPE") {
        CompareAnalysisType::parse_cli(&s)?
    } else {
        defaults.analysis_type
    };

    let summary_path_a = resolve_input_path(&raw_summary_a, project_root, bin_dir);
    let parquet_path_a = resolve_input_path(&raw_parquet_a, project_root, bin_dir);
    let summary_path_b = resolve_input_path(&raw_summary_b, project_root, bin_dir);
    let parquet_path_b = resolve_input_path(&raw_parquet_b, project_root, bin_dir);
    let output_dir = resolve_and_recreate_compose_output_dir(
        &raw_base_output_dir,
        project_root,
        &tag_a,
        &tag_b,
    )?;

    Ok(CompareArgs {
        summary_dir_a: summary_path_a,
        parquet_dir_a: parquet_path_a,
        summary_dir_b: summary_path_b,
        parquet_dir_b: parquet_path_b,
        output_dir,
        tag_a,
        tag_b,
        alpha,
        analysis_type,
    })
}

/// Single configuration entrypoint for both `cargo test` and standalone CLI execution.
///
/// Precedence for every primary variable (`summary_path_a`, `parquet_path_a`, `summary_path_b`,
/// `parquet_path_b`, `output_dir`, `tag_a`, `tag_b`):
///   1. CLI flags (`--summary-path-a`, `--parquet-path-a`, `--summary-path-b`, `--parquet-path-b`,
///      `--output-dir`, `--tag-a`, `--tag-b`)
///   2. Environment variables (`SUMMARY_PATH_A`, `PARQUET_PATH_A`, `SUMMARY_PATH_B`, `PARQUET_PATH_B`,
///      `OUTPUT_DIR`, `TAG_A`, `TAG_B`)
///   3. Editable default values below
///
/// Funnel depth (`Stage1` / `Stage1Stage2` / `Stage1Stage2Stage3`) is auto-detected from
/// `analysis_metadata.json` in `summary_path_a` and `summary_path_b` (with Parquet fallback),
/// so no build stage setting is required. Resolves input paths and drops & recreates
/// `<output_dir>/compose_<tag_a>_vs_<tag_b>` as the active `output_dir`.
pub fn set_script_variables(
    cli: Option<&CliArgs>,
) -> Result<CompareArgs, Box<dyn Error + Send + Sync>> {
    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../");
    let bin_dir = get_bin_dir().unwrap_or_else(|| project_root.join("bin"));

    // =========================================================================
    // EDIT PRIMARY DEFAULT PATHS & TAGS HERE
    // (Automatically overridden if passed via CLI flags or env vars)
    // =========================================================================
    let summary_path_a = bin_dir.join("post_training_analysis_q01_r02_rr01");
    let parquet_path_a = bin_dir.join("parquet_metrics_q01_r02_rr01");
    let summary_path_b = bin_dir.join("post_training_analysis_q01_r03_rr01");
    let parquet_path_b = bin_dir.join("parquet_metrics_q01_r03_rr01");
    let output_dir = bin_dir.clone(); // Results written to <output_dir>/compose_<tag_a>_vs_<tag_b>
    let tag_a = "A".to_string();
    let tag_b = "B".to_string();
    // =========================================================================

    let defaults = ScriptDefaults {
        summary_path_a,
        parquet_path_a,
        summary_path_b,
        parquet_path_b,
        output_dir,
        tag_a,
        tag_b,
        alpha: 0.05,
        analysis_type: CompareAnalysisType::Auto,
    };

    resolve_script_variables(cli, &defaults, &project_root, Some(&bin_dir), |k| {
        env::var(k).ok()
    })
}

fn format_comparison_output_banner(output_dir: &Path) -> String {
    let resolved = fs::canonicalize(output_dir).unwrap_or_else(|_| output_dir.to_path_buf());
    format!(
        "\n================================================================================\nMODEL COMPARISON COMPLETE — PERSISTED OUTPUT DIRECTORY\n================================================================================\noutput_dir: {}\n================================================================================",
        resolved.display()
    )
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct FunnelKs {
    pub retrieval_full_k: usize,
    pub retrieval_cut_k: usize,
    pub ranker_k: Option<usize>,
    pub reranker_k: Option<usize>,
}

// ==============================================================================
// CONFIGURATION: METRIC POLARITY & PARQUET SCHEMAS
// ==============================================================================

const FLOAT32_DEADBAND: f64 = 1e-6;

struct ParquetTestSpec {
    prefix: &'static str,
    join_key: &'static str,
    columns: &'static [&'static str],
}

const PARQUET_TEST_SPECS: &[ParquetTestSpec] = &[
    ParquetTestSpec {
        prefix: "stratified_metrics_top_",
        join_key: "user_id",
        columns: &[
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
        ],
    },
    ParquetTestSpec {
        prefix: "popularity_bias_k_",
        join_key: "user_id",
        columns: &[
            "rec_mean_pop",
            "pop_bias_delta",
            "abs_pop_bias_delta",
            "retrieved_log_pop",
            "delta_log_pop",
            "abs_delta_log_pop",
        ],
    },
    ParquetTestSpec {
        prefix: "diversity_metrics_k_",
        join_key: "user_id",
        columns: &["interlist_diversity", "intralist_diversity"],
    },
    ParquetTestSpec {
        prefix: "hubness_user_stats_k_",
        join_key: "user_id",
        columns: &["avg_slate_nk", "avg_slate_sim_to_centroid"],
    },
    ParquetTestSpec {
        prefix: "hubness_item_stats_k_",
        join_key: "movie_id",
        columns: &["retrieval_count", "sim_to_user_centroid"],
    },
    ParquetTestSpec {
        prefix: "contextual_hubness_user_stats_k_",
        join_key: "user_id",
        columns: &["avg_slate_nk", "avg_slate_anisotropy"],
    },
    ParquetTestSpec {
        prefix: "contextual_hubness_item_stats_k_",
        join_key: "movie_id",
        columns: &["retrieval_count", "avg_sim_to_user"],
    },
    ParquetTestSpec {
        prefix: "rank_agreement_k_",
        join_key: "user_id",
        columns: &["overlap_at_k", "spearman_rho"],
    },
    ParquetTestSpec {
        prefix: "reranker_lift_k_",
        join_key: "user_id",
        columns: &[
            "s2_ndcg",
            "rr_ndcg",
            "ndcg_delta",
            "s2_mrr",
            "rr_mrr",
            "mrr_delta",
            "win",
            "loss",
            "reranked_indicator",
        ],
    },
    ParquetTestSpec {
        prefix: "item_frequencies_top_",
        join_key: "movie_id",
        columns: &["retrieval_count"],
    },
    ParquetTestSpec {
        prefix: "user_embedding_hubness_",
        join_key: "user_id",
        columns: &["user_uniformity_potential", "user_pos_alignment"],
    },
    ParquetTestSpec {
        prefix: "movie_embedding_hubness_",
        join_key: "movie_id",
        columns: &[
            "movie_uniformity_potential",
            "movie_knn_hubness_k20",
            "movie_pos_alignment",
        ],
    },
];

/// Returns +1 if higher is better, -1 if lower is better, 0 if neutral/diagnostic.
fn infer_polarity(metric_name: &str) -> i32 {
    let lower = metric_name.to_lowercase();
    if lower.contains("expected_random")
        || lower.contains("mean_random")
        || lower.contains("std_random")
        || lower.contains("ild_random_baseline")
        || lower.contains("n_samples")
        || lower.contains("n_users_")
        || lower == "n_users"
        || lower == "n_movies"
        || lower.contains("hist_mean")
        || lower.contains("ground_truth_log_pop")
        || lower.contains("alignment_n_pairs")
        || lower.contains("_emd_")
        || lower.ends_with("_counts")
        || lower.starts_with("p_y_")
        || lower.contains("movie_knn_hubness")
        || lower.contains("hubness_item_k20_mean_movie_tier")
        || lower.contains("n_unique_entities")
        || lower.contains("n_multi_occurrence_entities")
        || lower.contains("reranked_indicator")
    {
        return 0;
    }

    let positive_keys = [
        "recall",
        "precision",
        "ndcg",
        "mrr",
        "rr_global",
        "rr_tier",
        "net_win",
        "win_rate",
        "coverage",
        "uniformity_entropy",
        "effective_catalog_size",
        "bottom_80_share",
        "interlist_diversity",
        "intralist_diversity",
        "ild_diversity_ratio",
        "user_top1_movie_sim",
        "user_top15_movie_sim",
        "mean_resultant_length",
        "vmf_kappa",
        "pct_high_fidelity",
    ];
    if lower == "win" {
        return 1;
    }
    for k in positive_keys {
        if lower.contains(k) {
            return 1;
        }
    }

    let negative_keys = [
        "gini",
        "top_10_share",
        "abs_pop_bias_delta",
        "abs_delta_log_pop",
        "mean_jaccard_similarity",
        "jaccard_multiplier_vs_random",
        "modality_gap_l2",
        "uniformity_global",
        "uniformity_movie_tier",
        "uniformity_user_tier",
        "uniformity_potential",
        "movie_potential_mean",
        "alignment_global",
        "alignment_user_tier",
        "alignment_movie_tier",
        "user_pos_alignment",
        "movie_pos_alignment",
        "antihub_pct",
        "max_count",
        "hubness_item_k20_skewness",
        "loss_rate",
        "cold_start_fallback_rate",
        "ms_per_query",
        "hubness_skewness",
        "hubness_max_nk",
        "hubness_centroid_corr",
        "hub_exposure_mean_nk",
        "hub_exposure_mean_sim",
        "avg_slate_nk",
        "avg_slate_sim_to_centroid",
        "ctx_hubness_skewness",
        "ctx_hubness_max_nk",
        "ctx_hubness_mean_sim",
        "ctx_hubness_centroid_corr",
        "ctx_exposure_mean_nk",
        "ctx_exposure_mean_anisotropy",
        "avg_slate_anisotropy",
        "avg_sim_to_user",
        "sim_to_user_centroid",
        "spherical_variance",
        "mean_angle_deg",
        "p90_angle_deg",
        "robust_mad_angle_deg",
        "pct_context_polysemous",
    ];
    if lower == "loss" {
        return -1;
    }
    for k in negative_keys {
        if lower.contains(k) {
            return -1;
        }
    }

    0
}

// ==============================================================================
// PURE-RUST STATISTICAL DISTRIBUTIONS (Student's t & Normal/Wilcoxon)
// ==============================================================================

fn clean_f64(val: f64) -> Option<f64> {
    if val.is_finite() {
        Some(val)
    } else {
        None
    }
}

/// Complementary error function erfc(x) via Abramowitz & Stegun / Chebyshev approximation
fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let ans = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587
                                        + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 {
        ans
    } else {
        2.0 - ans
    }
}

/// Lanczos approximation for ln(Gamma(z))
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        return (pi / (pi * z).sin()).ln() - ln_gamma(1.0 - z);
    }
    let z_adj = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z_adj + (i as f64));
    }
    let t = z_adj + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z_adj + 0.5) * t.ln() - t + x.ln()
}

/// Lentz's continued fraction algorithm for the Incomplete Beta Function
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3.0e-14;
    const FPMIN: f64 = 1.0e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;
        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function I_x(a, b)
fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Two-tailed p-value for Student's t-distribution with `df` degrees of freedom
fn student_t_two_tailed_pvalue(t_stat: f64, df: f64) -> f64 {
    if df <= 0.0 || !t_stat.is_finite() {
        return 1.0;
    }
    let x = df / (df + t_stat * t_stat);
    regularized_incomplete_beta(x, 0.5 * df, 0.5).clamp(0.0, 1.0)
}

/// Inverse two-tailed Student's t critical value via bisection
fn student_t_critical_two_tailed(alpha: f64, df: f64) -> f64 {
    let mut low = 0.0;
    let mut high = 1000.0;
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        let p = student_t_two_tailed_pvalue(mid, df);
        if p > alpha {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

/// Wilcoxon signed-rank test (with tie-rank averaging and tie variance correction, `wilcox` zero handling)
fn wilcoxon_signed_rank_test(diffs: &[f64]) -> (f64, f64, usize) {
    // Exclude diffs within f32 accumulation noise so identical retrievers never trigger false positives
    let mut nz: Vec<(f64, f64)> = diffs
        .iter()
        .copied()
        .filter(|d| d.is_finite() && d.abs() > FLOAT32_DEADBAND)
        .map(|d| (d.abs(), d.signum()))
        .collect();

    let n_r = nz.len();
    if n_r == 0 {
        return (0.0, 1.0, 0);
    }

    nz.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut w_plus = 0.0;
    let mut w_minus = 0.0;
    let mut tie_correction_sum = 0.0;

    let mut i = 0;
    while i < n_r {
        let mut j = i + 1;
        while j < n_r && (nz[j].0 - nz[i].0).abs() <= 1e-15 {
            j += 1;
        }
        // 1-based average rank for tied elements in [i, j)
        let avg_rank = 0.5 * (((i + 1) + j) as f64);
        let t = (j - i) as f64;
        if t > 1.0 {
            tie_correction_sum += t * t * t - t;
        }
        for k in i..j {
            if nz[k].1 > 0.0 {
                w_plus += avg_rank;
            } else {
                w_minus += avg_rank;
            }
        }
        i = j;
    }

    let w_stat = w_plus.min(w_minus);
    let n_f = n_r as f64;
    let mean_w = n_f * (n_f + 1.0) / 4.0;
    let var_w = (n_f * (n_f + 1.0) * (2.0 * n_f + 1.0)) / 24.0 - (tie_correction_sum / 48.0);

    if var_w <= 0.0 {
        return (w_stat, 1.0, n_r);
    }

    let z = (w_stat - mean_w) / var_w.sqrt();
    let p_val = erfc_approx(z.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0);

    (w_stat, p_val, n_r)
}

// ==============================================================================
// ANALYSIS TYPE & FUNNEL DETECTION
// ==============================================================================

fn read_analysis_metadata(summary_dir: &Path) -> Option<Value> {
    let p = summary_dir.join("analysis_metadata.json");
    if !p.is_file() {
        return None;
    }
    let file = File::open(p).ok()?;
    serde_json::from_reader(BufReader::new(file)).ok()
}

fn infer_analysis_type_from_parquets(parquet_dir: &Path) -> CompareAnalysisType {
    let Ok(files) = list_files_with_ext(parquet_dir, "parquet") else {
        return CompareAnalysisType::Stage1Stage2;
    };
    let has_reranker = files
        .keys()
        .any(|f| f.contains("_reranker_") || f.starts_with("reranker_lift_k_"));
    if has_reranker {
        return CompareAnalysisType::Stage1Stage2Stage3;
    }
    let has_ranker = files
        .keys()
        .any(|f| f.contains("_ranker_") || f.starts_with("contextual_hubness_"));
    if has_ranker {
        CompareAnalysisType::Stage1Stage2
    } else {
        CompareAnalysisType::Stage1
    }
}

fn resolve_analysis_type(
    requested: CompareAnalysisType,
    summary_dir_a: &Path,
    parquet_dir_a: &Path,
    summary_dir_b: &Path,
    parquet_dir_b: &Path,
) -> (CompareAnalysisType, Option<Value>, Option<Value>) {
    let meta_a = read_analysis_metadata(summary_dir_a);
    let meta_b = read_analysis_metadata(summary_dir_b);

    let type_a = meta_a
        .as_ref()
        .and_then(|m| m.get("analysis_type"))
        .and_then(|v| v.as_str())
        .and_then(CompareAnalysisType::from_meta_str)
        .unwrap_or_else(|| infer_analysis_type_from_parquets(parquet_dir_a));

    let type_b = meta_b
        .as_ref()
        .and_then(|m| m.get("analysis_type"))
        .and_then(|v| v.as_str())
        .and_then(CompareAnalysisType::from_meta_str)
        .unwrap_or_else(|| infer_analysis_type_from_parquets(parquet_dir_b));

    let shared_depth = type_a.depth().min(type_b.depth()).max(1);
    let resolved = match requested {
        CompareAnalysisType::Auto => {
            if type_a != type_b {
                eprintln!(
                    "[Compare] WARNING: Run A is {:?} while Run B is {:?}; comparing up to shared depth {:?}.",
                    type_a,
                    type_b,
                    CompareAnalysisType::from_depth(shared_depth)
                );
            }
            CompareAnalysisType::from_depth(shared_depth)
        }
        explicit => {
            if explicit.depth() > shared_depth {
                eprintln!(
                    "[Compare] WARNING: Requested {:?} exceeds available artifacts (A={:?}, B={:?}); clamping to {:?}.",
                    explicit,
                    type_a,
                    type_b,
                    CompareAnalysisType::from_depth(shared_depth)
                );
                CompareAnalysisType::from_depth(shared_depth)
            } else {
                explicit
            }
        }
    };

    (resolved, meta_a, meta_b)
}

/// Returns true if a parquet filename belongs to the active `analysis_type` funnel depth.
fn parquet_allowed_for_analysis_type(fname: &str, analysis_type: CompareAnalysisType) -> bool {
    let is_stage3_file = fname.contains("_reranker_")
        || fname.ends_with("_reranker.parquet")
        || fname.starts_with("reranker_lift_k_");
    let is_stage2_file = fname.contains("_ranker_")
        || fname.contains("_gatv2")
        || fname.starts_with("contextual_hubness_")
        || fname.starts_with("rank_agreement_k_");

    match analysis_type {
        CompareAnalysisType::Stage1 => !is_stage2_file && !is_stage3_file,
        CompareAnalysisType::Stage1Stage2 => !is_stage3_file,
        CompareAnalysisType::Stage1Stage2Stage3 | CompareAnalysisType::Auto => true,
    }
}

/// Returns true if a JSON tag block belongs to the active `analysis_type` funnel depth.
fn tag_allowed_for_analysis_type(tag: &str, analysis_type: CompareAnalysisType) -> bool {
    let is_s3 = tag.starts_with("reranker_") || tag.starts_with("warm_matched_reranker_");
    let is_s2 = tag.starts_with("ranker_")
        || tag.starts_with("warm_matched_ranker_")
        || tag.starts_with("GATv2_")
        || tag == "gatv2";
    match analysis_type {
        CompareAnalysisType::Stage1 => !is_s2 && !is_s3,
        CompareAnalysisType::Stage1Stage2 => !is_s3,
        CompareAnalysisType::Stage1Stage2Stage3 | CompareAnalysisType::Auto => true,
    }
}

fn detect_funnel_ks(
    analysis_type: CompareAnalysisType,
    meta_a: Option<&Value>,
    meta_b: Option<&Value>,
    parquet_stats: &BTreeMap<String, ParquetFileComparison>,
) -> FunnelKs {
    let meta_ref = meta_a.or(meta_b);
    let meta_num_cands = meta_ref
        .and_then(|m| m.get("num_candidates"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let meta_ranker_k = meta_ref
        .and_then(|m| m.get("ranker_top_k"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let meta_reranker_k = meta_ref
        .and_then(|m| m.get("reranker_top_k"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);

    let mut retrieval_ks = Vec::new();
    let mut ranker_ks = Vec::new();
    let mut reranker_ks = Vec::new();

    for fname in parquet_stats.keys() {
        if let Some(rest) = fname.strip_prefix("stratified_metrics_top_") {
            if let Some((k_str, tail)) = rest.split_once('_') {
                if let Ok(k) = k_str.parse::<usize>() {
                    if tail == format!("reranker_{}.parquet", k) {
                        reranker_ks.push(k);
                    } else if tail == format!("ranker_{}.parquet", k) {
                        ranker_ks.push(k);
                    } else if tail == format!("retrieval_ann_{}.parquet", k) {
                        retrieval_ks.push(k);
                    }
                }
            }
        }
    }

    retrieval_ks.sort_unstable();
    retrieval_ks.dedup();
    ranker_ks.sort_unstable();
    ranker_ks.dedup();
    reranker_ks.sort_unstable();
    reranker_ks.dedup();

    let retrieval_full_k = meta_num_cands
        .or_else(|| retrieval_ks.last().copied())
        .unwrap_or(100);

    let reranker_k = if analysis_type == CompareAnalysisType::Stage1Stage2Stage3 {
        meta_reranker_k.or_else(|| reranker_ks.first().copied()).or(Some(5))
    } else {
        None
    };

    // Ranker K is the Stage-2 cutoff (e.g. 20, distinct from reranker_k=5)
    let ranker_k_inferred = meta_ranker_k.or_else(|| {
        if ranker_ks.contains(&20) {
            Some(20)
        } else {
            ranker_ks
                .iter()
                .copied()
                .rev()
                .find(|&k| Some(k) != reranker_k)
                .or_else(|| ranker_ks.last().copied())
        }
    });

    let ranker_k = if analysis_type.depth() >= 2 {
        ranker_k_inferred.or(Some(20))
    } else {
        None
    };

    // For Stage-1-only runs, pick the smaller retrieval cutoff (e.g. 20) as primary slate cutoff
    let retrieval_cut_k = ranker_k_inferred
        .or_else(|| {
            retrieval_ks
                .iter()
                .copied()
                .find(|&k| k < retrieval_full_k)
                .or_else(|| retrieval_ks.first().copied())
        })
        .unwrap_or(20);

    FunnelKs {
        retrieval_full_k,
        retrieval_cut_k,
        ranker_k,
        reranker_k,
    }
}

// ==============================================================================
// PART 1: SUMMARY JSON COMPARISON
// ==============================================================================

#[derive(Serialize, Debug, Clone)]
pub struct ScalarMetricComparison {
    pub baseline_a: f64,
    pub candidate_b: f64,
    pub abs_diff: Option<f64>,
    pub rel_diff_pct: Option<f64>,
    pub polarity: i32,
    pub status: String,
}

fn compare_scalar_maps(
    map_a: &serde_json::Map<String, Value>,
    map_b: &serde_json::Map<String, Value>,
) -> BTreeMap<String, ScalarMetricComparison> {
    let mut out = BTreeMap::new();
    let all_keys: BTreeSet<&String> = map_a.keys().chain(map_b.keys()).collect();

    for key in all_keys {
        let Some(val_a) = map_a.get(key).and_then(|v| v.as_f64()).and_then(clean_f64) else {
            continue;
        };
        let Some(val_b) = map_b.get(key).and_then(|v| v.as_f64()).and_then(clean_f64) else {
            continue;
        };

        let abs_diff = val_b - val_a;
        let rel_diff_pct = if val_a.abs() > 1e-12 {
            clean_f64(((val_b - val_a) / val_a.abs()) * 100.0)
        } else {
            None
        };
        let polarity = infer_polarity(key);

        let status = if abs_diff.abs() <= FLOAT32_DEADBAND {
            "unchanged".to_string()
        } else if polarity == 1 {
            if abs_diff > 0.0 { "improved" } else { "degraded" }.to_string()
        } else if polarity == -1 {
            if abs_diff < 0.0 { "improved" } else { "degraded" }.to_string()
        } else if abs_diff > 0.0 {
            "increased".to_string()
        } else {
            "decreased".to_string()
        };

        out.insert(
            key.clone(),
            ScalarMetricComparison {
                baseline_a: val_a,
                candidate_b: val_b,
                abs_diff: clean_f64(abs_diff),
                rel_diff_pct,
                polarity,
                status,
            },
        );
    }

    out
}

fn list_files_with_ext(
    dir: &Path,
    ext: &str,
) -> Result<BTreeMap<String, PathBuf>, Box<dyn Error + Send + Sync>> {
    let mut map = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some(ext) {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                map.insert(name.to_string(), path);
            }
        }
    }
    Ok(map)
}

pub fn compare_summary_dirs(
    summary_dir_a: &Path,
    summary_dir_b: &Path,
    analysis_type: CompareAnalysisType,
) -> Result<(BTreeMap<String, Value>, BTreeMap<String, Value>), Box<dyn Error + Send + Sync>> {
    let files_a = list_files_with_ext(summary_dir_a, "json")?;
    let files_b = list_files_with_ext(summary_dir_b, "json")?;

    let mut summary_diffs = BTreeMap::new();
    let mut run_conclusions = BTreeMap::new();

    for (fname, path_a) in &files_a {
        if fname == "summary_metrics.json" || fname == "analysis_metadata.json" {
            continue;
        }
        // Skip stage-specific summary files beyond the active analysis depth
        if analysis_type == CompareAnalysisType::Stage1
            && (fname.starts_with("contextual_hubness_")
                || fname.starts_with("rank_agreement_")
                || fname == "gatv2_spherical_fidelity.json"
                || fname == "reranker_diagnostics.json")
        {
            continue;
        }
        if analysis_type == CompareAnalysisType::Stage1Stage2
            && (fname == "reranker_diagnostics.json" || fname.ends_with("_reranker.json"))
        {
            continue;
        }

        let Some(path_b) = files_b.get(fname) else {
            continue;
        };

        let val_a: Value = serde_json::from_reader(BufReader::new(File::open(path_a)?))?;
        let val_b: Value = serde_json::from_reader(BufReader::new(File::open(path_b)?))?;

        // Lorenz curves are top-level JSON arrays of 100 floats
        if fname.starts_with("lorenz_curve_") {
            if let (Some(arr_a), Some(arr_b)) = (val_a.as_array(), val_b.as_array()) {
                if arr_a.len() == arr_b.len() && !arr_a.is_empty() {
                    let diffs: Vec<f64> = arr_a
                        .iter()
                        .zip(arr_b.iter())
                        .filter_map(|(a, b)| Some(b.as_f64()? - a.as_f64()?))
                        .collect();
                    let mean_shift = diffs.iter().sum::<f64>() / (diffs.len() as f64);
                    let max_pos = diffs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let max_neg = diffs.iter().copied().fold(f64::INFINITY, f64::min);

                    summary_diffs.insert(
                        fname.clone(),
                        json!({
                            "lorenz_mean_shift": clean_f64(mean_shift),
                            "lorenz_max_positive_shift": clean_f64(max_pos),
                            "lorenz_max_negative_shift": clean_f64(max_neg),
                        }),
                    );
                }
            }
            continue;
        }

        let (Some(obj_a), Some(obj_b)) = (val_a.as_object(), val_b.as_object()) else {
            continue;
        };

        // Case 1: Top-level "metrics" and "automated_conclusions"
        // (contextual_hubness, rank_agreement, reranker_diagnostics)
        if let (Some(m_a), Some(m_b)) = (
            obj_a.get("metrics").and_then(|v| v.as_object()),
            obj_b.get("metrics").and_then(|v| v.as_object()),
        ) {
            let cmp = compare_scalar_maps(m_a, m_b);
            summary_diffs.insert(fname.clone(), json!({ "default": cmp }));
            run_conclusions.insert(
                fname.clone(),
                json!({
                    "baseline_a": obj_a.get("automated_conclusions").cloned().unwrap_or_else(|| json!([])),
                    "candidate_b": obj_b.get("automated_conclusions").cloned().unwrap_or_else(|| json!([])),
                }),
            );
        }
        // Case 1b: Flat top-level scalar metrics + automated_conclusions (e.g., data_shifts.json)
        else if fname == "data_shifts.json"
            || (obj_a.contains_key("automated_conclusions")
                && !obj_a.contains_key("metrics")
                && obj_a.values().any(|v| v.is_f64() || v.is_i64() || v.is_u64()))
        {
            let cmp = compare_scalar_maps(obj_a, obj_b);
            if !cmp.is_empty() {
                summary_diffs.insert(fname.clone(), json!({ "default": cmp }));
            }
            run_conclusions.insert(
                fname.clone(),
                json!({
                    "baseline_a": obj_a.get("automated_conclusions").cloned().unwrap_or_else(|| json!([])),
                    "candidate_b": obj_b.get("automated_conclusions").cloned().unwrap_or_else(|| json!([])),
                }),
            );
        }
        // Case 2: cross_metric_analysis.json or summary_conclusions.json
        else if obj_a.contains_key("cross_metric_conclusions") {
            run_conclusions.insert(
                fname.clone(),
                json!({
                    "baseline_a": obj_a.get("cross_metric_conclusions").cloned().unwrap_or_else(|| json!([])),
                    "candidate_b": obj_b.get("cross_metric_conclusions").cloned().unwrap_or_else(|| json!([])),
                }),
            );
        } else if fname == "summary_conclusions.json" {
            if obj_a.contains_key("executive_summary") || obj_b.contains_key("executive_summary") {
                run_conclusions.insert(
                    fname.clone(),
                    json!({
                        "baseline_a": obj_a.get("executive_summary").cloned().unwrap_or_else(|| json!([])),
                        "candidate_b": obj_b.get("executive_summary").cloned().unwrap_or_else(|| json!([])),
                    }),
                );
            }
        }
        // Case 3: Tag-keyed blocks (retrieval_ann_*, ranker_*, reranker_*, cold_start_*, spherical_fidelity)
        else {
            let mut file_diff = BTreeMap::new();
            let mut file_concl = BTreeMap::new();

            for (tag, block_a_val) in obj_a {
                if !tag_allowed_for_analysis_type(tag, analysis_type) {
                    continue;
                }
                let Some(block_b_val) = obj_b.get(tag) else {
                    continue;
                };
                if let (Some(block_a), Some(block_b)) =
                    (block_a_val.as_object(), block_b_val.as_object())
                {
                    if let (Some(m_a), Some(m_b)) = (
                        block_a.get("metrics").and_then(|v| v.as_object()),
                        block_b.get("metrics").and_then(|v| v.as_object()),
                    ) {
                        file_diff.insert(tag.clone(), compare_scalar_maps(m_a, m_b));
                    } else {
                        let direct_cmp = compare_scalar_maps(block_a, block_b);
                        if !direct_cmp.is_empty() {
                            file_diff.insert(tag.clone(), direct_cmp);
                        }
                    }
                    if block_a.contains_key("automated_conclusions")
                        || block_b.contains_key("automated_conclusions")
                    {
                        file_concl.insert(
                            tag.clone(),
                            json!({
                                "baseline_a": block_a.get("automated_conclusions").cloned().unwrap_or_else(|| json!([])),
                                "candidate_b": block_b.get("automated_conclusions").cloned().unwrap_or_else(|| json!([])),
                            }),
                        );
                    }
                }
            }
            if !file_diff.is_empty() {
                summary_diffs.insert(fname.clone(), serde_json::to_value(file_diff)?);
            }
            if !file_concl.is_empty() {
                run_conclusions.insert(fname.clone(), serde_json::to_value(file_concl)?);
            }
        }
    }

    Ok((summary_diffs, run_conclusions))
}

// ==============================================================================
// PART 2: PAIRED STATISTICAL TESTS ON PARQUET FILES (Polars 0.54.4)
// ==============================================================================

#[derive(Serialize, Debug, Clone)]
pub struct TestStatisticResult {
    pub statistic: Option<f64>,
    pub p_value: Option<f64>,
    pub significant_at_alpha: bool,
}

#[derive(Serialize, Debug, Clone)]
pub struct PairedMetricStats {
    pub n_pairs: usize,
    pub n_non_zero_diffs: usize,
    pub mean_baseline_a: Option<f64>,
    pub std_baseline_a: Option<f64>,
    pub median_baseline_a: Option<f64>,
    pub mean_candidate_b: Option<f64>,
    pub std_candidate_b: Option<f64>,
    pub median_candidate_b: Option<f64>,
    pub mean_paired_diff: Option<f64>,
    pub median_paired_diff: Option<f64>,
    pub rel_diff_pct: Option<f64>,
    pub ci_95_diff: [Option<f64>; 2],
    pub cohens_dz: Option<f64>,
    pub paired_t_test: TestStatisticResult,
    pub wilcoxon_signed_rank: TestStatisticResult,
    pub significant_both_tests: bool,
    pub polarity: i32,
    pub direction: String,
}

fn compute_median(slice: &[f64]) -> f64 {
    if slice.is_empty() {
        return 0.0;
    }
    let mut sorted = slice.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

fn compute_mean_and_std(slice: &[f64]) -> (f64, f64) {
    let n = slice.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = slice.iter().sum::<f64>() / (n as f64);
    if n < 2 {
        return (mean, 0.0);
    }
    let var = slice.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / ((n - 1) as f64);
    (mean, var.sqrt())
}

pub fn run_paired_stats_on_series(
    s_a: &Series,
    s_b: &Series,
    metric_name: &str,
    alpha: f64,
) -> PolarsResult<Option<PairedMetricStats>> {
    let ca_a = s_a.cast(&DataType::Float64)?;
    let ca_b = s_b.cast(&DataType::Float64)?;
    let f_a = ca_a.f64()?;
    let f_b = ca_b.f64()?;

    let mut valid_a = Vec::with_capacity(f_a.len());
    let mut valid_b = Vec::with_capacity(f_b.len());
    let mut diffs = Vec::with_capacity(f_a.len());

    for (opt_a, opt_b) in f_a.iter().zip(f_b.iter()) {
        if let (Some(va), Some(vb)) = (opt_a, opt_b) {
            if va.is_finite() && vb.is_finite() {
                valid_a.push(va);
                valid_b.push(vb);
                diffs.push(vb - va);
            }
        }
    }

    let n_pairs = valid_a.len();
    if n_pairs < 2 {
        return Ok(None);
    }

    let (mean_a, std_a) = compute_mean_and_std(&valid_a);
    let (mean_b, std_b) = compute_mean_and_std(&valid_b);
    let (mean_diff, std_diff) = compute_mean_and_std(&diffs);

    let median_a = compute_median(&valid_a);
    let median_b = compute_median(&valid_b);
    let median_diff = compute_median(&diffs);

    let rel_diff_pct = if mean_a.abs() > 1e-12 {
        clean_f64(((mean_b - mean_a) / mean_a.abs()) * 100.0)
    } else {
        None
    };

    let (w_stat, w_pval, n_non_zero) = wilcoxon_signed_rank_test(&diffs);
    let is_f32_noise = n_non_zero == 0 || std_diff <= FLOAT32_DEADBAND;

    let (t_stat, t_pval, cohens_dz, ci_low, ci_high, w_pval_final) = if is_f32_noise {
        (0.0, 1.0, 0.0, mean_diff, mean_diff, 1.0)
    } else {
        let n_f = n_pairs as f64;
        let df = n_f - 1.0;
        let se = std_diff / n_f.sqrt();
        let t = mean_diff / se;
        let p = student_t_two_tailed_pvalue(t, df);
        let t_crit = student_t_critical_two_tailed(alpha, df);
        let dz = mean_diff / std_diff;
        (t, p, dz, mean_diff - t_crit * se, mean_diff + t_crit * se, w_pval)
    };

    let polarity = infer_polarity(metric_name);
    let is_sig_t = !is_f32_noise && t_pval < alpha;
    let is_sig_w = !is_f32_noise && w_pval_final < alpha;
    let is_sig_both = is_sig_t && is_sig_w;

    let direction = if is_f32_noise || mean_diff.abs() <= FLOAT32_DEADBAND {
        "identical".to_string()
    } else if polarity == 1 {
        if mean_diff > 0.0 { "improved" } else { "degraded" }.to_string()
    } else if polarity == -1 {
        if mean_diff < 0.0 { "improved" } else { "degraded" }.to_string()
    } else if mean_diff > 0.0 {
        "increased".to_string()
    } else {
        "decreased".to_string()
    };

    Ok(Some(PairedMetricStats {
        n_pairs,
        n_non_zero_diffs: n_non_zero,
        mean_baseline_a: clean_f64(mean_a),
        std_baseline_a: clean_f64(std_a),
        median_baseline_a: clean_f64(median_a),
        mean_candidate_b: clean_f64(mean_b),
        std_candidate_b: clean_f64(std_b),
        median_candidate_b: clean_f64(median_b),
        mean_paired_diff: clean_f64(mean_diff),
        median_paired_diff: clean_f64(median_diff),
        rel_diff_pct,
        ci_95_diff: [clean_f64(ci_low), clean_f64(ci_high)],
        cohens_dz: clean_f64(cohens_dz),
        paired_t_test: TestStatisticResult {
            statistic: clean_f64(t_stat),
            p_value: clean_f64(t_pval),
            significant_at_alpha: is_sig_t,
        },
        wilcoxon_signed_rank: TestStatisticResult {
            statistic: clean_f64(w_stat),
            p_value: clean_f64(w_pval_final),
            significant_at_alpha: is_sig_w,
        },
        significant_both_tests: is_sig_both,
        polarity,
        direction,
    }))
}

#[derive(Serialize, Debug, Clone)]
pub struct ParquetFileComparison {
    pub join_key: String,
    pub n_matched_entities: usize,
    pub global: BTreeMap<String, PairedMetricStats>,
    pub by_tier: BTreeMap<String, BTreeMap<String, PairedMetricStats>>,
}

pub fn compare_parquet_dirs(
    parquet_dir_a: &Path,
    parquet_dir_b: &Path,
    alpha: f64,
    analysis_type: CompareAnalysisType,
) -> Result<BTreeMap<String, ParquetFileComparison>, Box<dyn Error + Send + Sync>> {
    let files_a = list_files_with_ext(parquet_dir_a, "parquet")?;
    let files_b = list_files_with_ext(parquet_dir_b, "parquet")?;

    let mut results = BTreeMap::new();

    for (fname, path_a) in &files_a {
        if !parquet_allowed_for_analysis_type(fname, analysis_type) {
            continue;
        }
        let Some(path_b) = files_b.get(fname) else {
            continue;
        };
        let Some(spec) = PARQUET_TEST_SPECS.iter().find(|s| fname.starts_with(s.prefix)) else {
            continue;
        };

        let df_a = ParquetReader::new(File::open(path_a)?).finish()?;
        let df_b = ParquetReader::new(File::open(path_b)?).finish()?;

        let join_key = spec.join_key;
        let schema_a = df_a.schema();
        let schema_b = df_b.schema();

        if !schema_a.contains(join_key) || !schema_b.contains(join_key) {
            continue;
        }

        let mut b_select_exprs = vec![col(join_key).cast(DataType::Int64)];
        for &c in spec.columns {
            if c == "abs_pop_bias_delta" {
                if schema_b.contains("pop_bias_delta") {
                    b_select_exprs.push(
                        col("pop_bias_delta")
                            .cast(DataType::Float64)
                            .abs()
                            .alias("abs_pop_bias_delta_b"),
                    );
                }
                continue;
            }
            if c == "abs_delta_log_pop" {
                if schema_b.contains("delta_log_pop") {
                    b_select_exprs.push(
                        col("delta_log_pop")
                            .cast(DataType::Float64)
                            .abs()
                            .alias("abs_delta_log_pop_b"),
                    );
                }
                continue;
            }
            if schema_b.contains(c) {
                let expr = if c == "rr_global" {
                    col(c)
                        .cast(DataType::Float64)
                        .fill_null(lit(0.0))
                        .alias(format!("{}_b", c))
                } else {
                    col(c).cast(DataType::Float64).alias(format!("{}_b", c))
                };
                b_select_exprs.push(expr);
            }
        }

        let mut a_with_cols = vec![col(join_key).cast(DataType::Int64)];
        if schema_a.contains("rr_global") {
            a_with_cols.push(col("rr_global").cast(DataType::Float64).fill_null(lit(0.0)));
        }
        if schema_a.contains("pop_bias_delta") {
            a_with_cols.push(
                col("pop_bias_delta")
                    .cast(DataType::Float64)
                    .abs()
                    .alias("abs_pop_bias_delta"),
            );
        }
        if schema_a.contains("delta_log_pop") {
            a_with_cols.push(
                col("delta_log_pop")
                    .cast(DataType::Float64)
                    .abs()
                    .alias("abs_delta_log_pop"),
            );
        }

        let joined_df = df_a
            .lazy()
            .with_columns(a_with_cols)
            .inner_join(
                df_b.lazy().select(b_select_exprs),
                col(join_key),
                col(join_key),
            )
            .collect()?;

        let mut global_map = BTreeMap::new();
        for &c in spec.columns {
            let col_b_name = format!("{}_b", c);
            if let (Ok(col_a), Ok(col_b)) = (joined_df.column(c), joined_df.column(&col_b_name)) {
                let s_a = col_a.as_materialized_series();
                let s_b = col_b.as_materialized_series();
                if let Some(st) = run_paired_stats_on_series(s_a, s_b, c, alpha)? {
                    global_map.insert(c.to_string(), st);
                }
            }
        }

        let mut by_tier_map = BTreeMap::new();
        let tier_col_opt = if joined_df.schema().contains("user_tier") {
            Some("user_tier")
        } else if joined_df.schema().contains("movie_tier") {
            Some("movie_tier")
        } else {
            None
        };

        if let Some(tier_col) = tier_col_opt {
            let tier_series = joined_df
                .column(tier_col)?
                .as_materialized_series()
                .cast(&DataType::Int32)?;
            let tier_ca = tier_series.i32()?;

            for t in 0..=2 {
                let mask = tier_ca.equal(t);
                let tier_df = joined_df.filter(&mask)?;
                if tier_df.height() < 2 {
                    continue;
                }

                let mut tier_metrics = BTreeMap::new();
                for &c in spec.columns {
                    let col_b_name = format!("{}_b", c);
                    if let (Ok(col_a), Ok(col_b)) = (tier_df.column(c), tier_df.column(&col_b_name)) {
                        let s_a = col_a.as_materialized_series();
                        let s_b = col_b.as_materialized_series();
                        if let Some(st) = run_paired_stats_on_series(s_a, s_b, c, alpha)? {
                            tier_metrics.insert(c.to_string(), st);
                        }
                    }
                }
                if !tier_metrics.is_empty() {
                    by_tier_map.insert(format!("{}_{}", tier_col, t), tier_metrics);
                }
            }
        }

        results.insert(
            fname.clone(),
            ParquetFileComparison {
                join_key: join_key.to_string(),
                n_matched_entities: joined_df.height(),
                global: global_map,
                by_tier: by_tier_map,
            },
        );
    }

    Ok(results)
}

// ==============================================================================
// PART 3: AUTOMATED COMPARATIVE CONCLUSIONS & BUSINESS VALUE SCORECARD
// ==============================================================================

#[derive(Serialize, Debug, Clone)]
pub struct BusinessDimensionSummary {
    pub dimension_id: String,
    pub dimension_title: String,
    pub business_kpis_linked: Vec<String>,
    pub winning_model: String,
    pub confidence_level: String,
    pub baseline_a_score: f64,
    pub candidate_b_score: f64,
    pub baseline_a_evidence: Vec<String>,
    pub candidate_b_evidence: Vec<String>,
    pub business_recommendation: String,
}

struct DimensionAccumulator {
    id: &'static str,
    title: &'static str,
    kpis: Vec<&'static str>,
    score_a: f64,
    score_b: f64,
    sig_both_wins_a: usize,
    sig_both_wins_b: usize,
    evidence_a: Vec<String>,
    evidence_b: Vec<String>,
}

impl DimensionAccumulator {
    fn new(id: &'static str, title: &'static str, kpis: Vec<&'static str>) -> Self {
        Self {
            id,
            title,
            kpis,
            score_a: 0.0,
            score_b: 0.0,
            sig_both_wins_a: 0,
            sig_both_wins_b: 0,
            evidence_a: Vec::new(),
            evidence_b: Vec::new(),
        }
    }

    fn eval_parquet_stat(
        &mut self,
        context_label: &str,
        metric_label: &str,
        stat: &PairedMetricStats,
        weight: f64,
        label_a: &str,
        label_b: &str,
    ) {
        if stat.polarity == 0 {
            return;
        }
        let mean_a = stat.mean_baseline_a.unwrap_or(0.0);
        let mean_b = stat.mean_candidate_b.unwrap_or(0.0);
        let rel_pct = stat.rel_diff_pct.unwrap_or(0.0);
        let sig_t = stat.paired_t_test.significant_at_alpha;
        let sig_w = stat.wilcoxon_signed_rank.significant_at_alpha;

        let (pts, tag) = if stat.significant_both_tests {
            (3.0 * weight, "Confirmed (t & Wilcoxon p<alpha)")
        } else if sig_t || sig_w {
            (1.0 * weight, "Marginal (1-test p<alpha)")
        } else {
            return;
        };

        if stat.direction == "improved" {
            self.score_b += pts;
            if stat.significant_both_tests {
                self.sig_both_wins_b += 1;
            }
            self.evidence_b.push(format!(
                "[{}] {} {} beat {} ({:.4} vs {:.4}, {:+.2}%, {})",
                context_label, metric_label, label_b, label_a, mean_b, mean_a, rel_pct, tag
            ));
        } else if stat.direction == "degraded" {
            self.score_a += pts;
            if stat.significant_both_tests {
                self.sig_both_wins_a += 1;
            }
            let a_over_b_pct = if mean_b.abs() > 1e-12 {
                ((mean_a - mean_b) / mean_b.abs()) * 100.0
            } else {
                -rel_pct
            };
            self.evidence_a.push(format!(
                "[{}] {} {} beat {} ({:.4} vs {:.4}, {:+.2}% in favor of {}, {})",
                context_label, metric_label, label_a, label_b, mean_a, mean_b, a_over_b_pct, label_a, tag
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_summary_scalar(
        &mut self,
        context_label: &str,
        metric_label: &str,
        summary_diffs: &BTreeMap<String, Value>,
        file_name: &str,
        block_name: &str,
        metric_key: &str,
        weight: f64,
        min_rel_pct: f64,
        min_abs_diff: f64,
        label_a: &str,
        label_b: &str,
    ) {
        let Some(metric_obj) = summary_diffs
            .get(file_name)
            .and_then(|f| f.get(block_name))
            .and_then(|b| b.get(metric_key))
        else {
            return;
        };

        let val_a = metric_obj.get("baseline_a").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let val_b = metric_obj.get("candidate_b").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let abs_diff = metric_obj.get("abs_diff").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let rel_pct = metric_obj.get("rel_diff_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let status = metric_obj.get("status").and_then(|v| v.as_str()).unwrap_or("unchanged");

        if rel_pct.abs() < min_rel_pct || abs_diff.abs() < min_abs_diff {
            return;
        }

        let pts = 1.5 * weight;
        if status == "improved" {
            self.score_b += pts;
            self.evidence_b.push(format!(
                "[{}] {} {} beat {} ({:.4} vs {:.4}, {:+.2}%, Global Catalog Shift)",
                context_label, metric_label, label_b, label_a, val_b, val_a, rel_pct
            ));
        } else if status == "degraded" {
            self.score_a += pts;
            let a_over_b_pct = if val_b.abs() > 1e-12 {
                ((val_a - val_b) / val_b.abs()) * 100.0
            } else {
                -rel_pct
            };
            self.evidence_a.push(format!(
                "[{}] {} {} beat {} ({:.4} vs {:.4}, {:+.2}% in favor of {}, Global Catalog Shift)",
                context_label, metric_label, label_a, label_b, val_a, val_b, a_over_b_pct, label_a
            ));
        }
    }

    fn finalize(self, label_a: &str, label_b: &str) -> BusinessDimensionSummary {
        let diff = self.score_b - self.score_a;
        let (winning_model, confidence_level) = if diff.abs() < 0.75 {
            (
                "TIE / EQUIVALENT".to_string(),
                "NEUTRAL (No Statistically Meaningful Advantage)".to_string(),
            )
        } else if diff > 0.0 {
            let conf = if self.sig_both_wins_b > 0 && diff >= 3.0 {
                "HIGH (Confirmed by Paired Parametric & Non-Parametric Tests)"
            } else {
                "MODERATE (Supported by Directional / Summary Shifts)"
            };
            (label_b.to_string(), conf.to_string())
        } else {
            let conf = if self.sig_both_wins_a > 0 && diff <= -3.0 {
                "HIGH (Confirmed by Paired Parametric & Non-Parametric Tests)"
            } else {
                "MODERATE (Supported by Directional / Summary Shifts)"
            };
            (label_a.to_string(), conf.to_string())
        };

        let kpis_vec: Vec<String> = self.kpis.iter().map(|&s| s.to_string()).collect();
        let kpi_joined = kpis_vec.join(", ");

        let business_recommendation = if winning_model == "TIE / EQUIVALENT" {
            format!(
                "Both {} and {} perform equivalently for {} ({}). Choose based on other business priorities.",
                label_a, label_b, self.title, kpi_joined
            )
        } else {
            let top_ev = if winning_model == label_b {
                self.evidence_b.first().cloned().unwrap_or_default()
            } else {
                self.evidence_a.first().cloned().unwrap_or_default()
            };
            format!(
                "Select {} when prioritizing {} (impacts: {}). Key driver: {}",
                winning_model, self.title, kpi_joined, top_ev
            )
        };

        BusinessDimensionSummary {
            dimension_id: self.id.to_string(),
            dimension_title: self.title.to_string(),
            business_kpis_linked: kpis_vec,
            winning_model,
            confidence_level,
            baseline_a_score: (self.score_a * 100.0).round() / 100.0,
            candidate_b_score: (self.score_b * 100.0).round() / 100.0,
            baseline_a_evidence: self.evidence_a,
            candidate_b_evidence: self.evidence_b,
            business_recommendation,
        }
    }
}

fn primary_endpoint_for_analysis(
    analysis_type: CompareAnalysisType,
    funnel: FunnelKs,
) -> (usize, String, String) {
    match analysis_type {
        CompareAnalysisType::Stage1 => (
            funnel.retrieval_cut_k,
            format!("retrieval_ann_{}", funnel.retrieval_cut_k),
            format!("Retriever@{}", funnel.retrieval_cut_k),
        ),
        CompareAnalysisType::Stage1Stage2 => {
            let k = funnel.ranker_k.unwrap_or(funnel.retrieval_cut_k);
            (k, format!("ranker_{}", k), format!("Ranker@{}", k))
        }
        CompareAnalysisType::Stage1Stage2Stage3 | CompareAnalysisType::Auto => {
            let k = funnel.reranker_k.unwrap_or(5);
            (k, format!("reranker_{}", k), format!("Reranker@{}", k))
        }
    }
}

fn evaluate_business_value_scorecard(
    analysis_type: CompareAnalysisType,
    funnel: FunnelKs,
    label_a: &str,
    label_b: &str,
    parquet_stats: &BTreeMap<String, ParquetFileComparison>,
    summary_diffs: &BTreeMap<String, Value>,
) -> (Vec<BusinessDimensionSummary>, BTreeMap<String, String>, Vec<String>) {
    let (primary_k, primary_tag, primary_lbl) =
        primary_endpoint_for_analysis(analysis_type, funnel);

    let ret_k = funnel.retrieval_full_k;
    let ret_cut_k = funnel.retrieval_cut_k;
    let rnk_k = funnel.ranker_k.unwrap_or(ret_cut_k);

    let ret_full_lbl = format!("Retriever@{}", ret_k);
    let ret_cut_lbl = format!("Retriever@{}", ret_cut_k);
    let rnk_lbl = format!("Ranker@{}", rnk_k);

    let f_primary_strat = format!("stratified_metrics_top_{}_{}.parquet", primary_k, primary_tag);
    let f_primary_pop = format!("popularity_bias_k_{}_{}.parquet", primary_k, primary_tag);
    let f_primary_div = format!("diversity_metrics_k_{}_{}.parquet", primary_k, primary_tag);
    let f_primary_csm_only = format!(
        "stratified_metrics_top_{}_{}_cold_start_movies_only.parquet",
        primary_k, primary_tag
    );
    let f_primary_csm = format!(
        "stratified_metrics_top_{}_{}_cold_start_movies.parquet",
        primary_k, primary_tag
    );
    let f_primary_csu = format!(
        "stratified_metrics_top_{}_{}_cold_start_users.parquet",
        primary_k, primary_tag
    );

    let f_ret_full = format!("stratified_metrics_top_{}_retrieval_ann_{}.parquet", ret_k, ret_k);
    let f_ret_cut = format!("stratified_metrics_top_{}_retrieval_ann_{}.parquet", ret_cut_k, ret_cut_k);
    let f_rnk_strat = format!("stratified_metrics_top_{}_ranker_{}.parquet", rnk_k, rnk_k);
    let f_div_ret = format!("diversity_metrics_k_{}_retrieval_ann_{}.parquet", ret_k, ret_k);
    let f_csm_ret_only = format!("stratified_metrics_top_{}_retrieval_ann_{}_cold_start_movies_only.parquet", ret_k, ret_k);
    let f_csm_ret = format!("stratified_metrics_top_{}_retrieval_ann_{}_cold_start_movies.parquet", ret_k, ret_k);
    let f_csu_ret = format!("stratified_metrics_top_{}_retrieval_ann_{}_cold_start_users.parquet", ret_k, ret_k);

    // 1. Top-K Slate Conversion & Immediate Engagement (Primary Endpoint)
    let mut dim_conversion = DimensionAccumulator::new(
        "top_k_conversion_and_engagement",
        "Top-K Slate Conversion & Immediate User Engagement",
        vec![
            "Click-Through Rate (CTR)",
            "Immediate Session Conversion",
            "Time-to-First-Click (MRR Surfacing Speed)",
            "Mainstream / Power-User Satisfaction",
        ],
    );

    if let Some(prim) = parquet_stats.get(&f_primary_strat) {
        if let Some(st) = prim.global.get("ndcg_global") {
            dim_conversion.eval_parquet_stat(&primary_lbl, &format!("Global NDCG@{}", primary_k), st, 1.5, label_a, label_b);
        }
        if let Some(st) = prim.global.get("rr_global") {
            dim_conversion.eval_parquet_stat(&primary_lbl, &format!("Global MRR@{}", primary_k), st, 1.5, label_a, label_b);
        }
        if let Some(st) = prim.global.get("precision_global") {
            dim_conversion.eval_parquet_stat(&primary_lbl, &format!("Global Precision@{}", primary_k), st, 1.2, label_a, label_b);
        }
        if let Some(st) = prim.global.get("recall_global") {
            dim_conversion.eval_parquet_stat(&primary_lbl, &format!("Global Recall@{}", primary_k), st, 1.2, label_a, label_b);
        }
        if let Some(st) = prim.global.get("ndcg_tier_0") {
            dim_conversion.eval_parquet_stat(&primary_lbl, &format!("Head Movie (Tier 0) NDCG@{}", primary_k), st, 1.0, label_a, label_b);
        }
        if let Some(st) = prim.global.get("recall_tier_0") {
            dim_conversion.eval_parquet_stat(&primary_lbl, &format!("Head Movie (Tier 0) Recall@{}", primary_k), st, 1.0, label_a, label_b);
        }
        if let Some(u0) = prim.by_tier.get("user_tier_0") {
            if let Some(st) = u0.get("ndcg_global") {
                dim_conversion.eval_parquet_stat(&format!("{} Power Users (Tier 0)", primary_lbl), &format!("NDCG@{}", primary_k), st, 1.0, label_a, label_b);
            }
            if let Some(st) = u0.get("rr_global") {
                dim_conversion.eval_parquet_stat(&format!("{} Power Users (Tier 0)", primary_lbl), &format!("MRR@{}", primary_k), st, 1.0, label_a, label_b);
            }
        }
    }

    // 2. Optional Stage-3 Reranker Lift & Refinement Pillar (only for Stage1Stage2Stage3)
    let mut dim_stage3_lift = if analysis_type == CompareAnalysisType::Stage1Stage2Stage3 {
        let rr_k = funnel.reranker_k.unwrap_or(5);
        let mut acc = DimensionAccumulator::new(
            "stage3_reranker_lift_and_refinement",
            "Stage-3 Reranker Lift Over Stage-2 & Serving Efficiency",
            vec![
                "Incremental NDCG@5 & MRR@5 Lift over Stage-2",
                "Query-Level Win Rate vs. Stage-2",
                "Stage-3 Serving Latency (ms/query)",
            ],
        );
        let f_rr_lift = format!("reranker_lift_k_{}.parquet", rr_k);
        if let Some(lift_pq) = parquet_stats.get(&f_rr_lift) {
            if let Some(st) = lift_pq.global.get("ndcg_delta") {
                acc.eval_parquet_stat(&format!("Reranker@{} Lift", rr_k), &format!("ΔNDCG@{} vs Stage-2", rr_k), st, 1.5, label_a, label_b);
            }
            if let Some(st) = lift_pq.global.get("mrr_delta") {
                acc.eval_parquet_stat(&format!("Reranker@{} Lift", rr_k), &format!("ΔMRR@{} vs Stage-2", rr_k), st, 1.3, label_a, label_b);
            }
            if let Some(st) = lift_pq.global.get("win") {
                acc.eval_parquet_stat(&format!("Reranker@{} Lift", rr_k), "Query Win Rate vs Stage-2", st, 1.2, label_a, label_b);
            }
            if let Some(st) = lift_pq.global.get("loss") {
                acc.eval_parquet_stat(&format!("Reranker@{} Lift", rr_k), "Query Loss Rate vs Stage-2 (Lower=Better)", st, 1.0, label_a, label_b);
            }
        }
        acc.eval_summary_scalar(
            "Stage-3 Diagnostics",
            "Reranked-Only Net Win Rate",
            summary_diffs,
            "reranker_diagnostics.json",
            "default",
            "reranked_only_net_win_rate_vs_s2",
            1.2,
            2.0,
            0.005,
            label_a,
            label_b,
        );
        acc.eval_summary_scalar(
            "Stage-3 Diagnostics",
            "Serving Latency (ms/query, Lower=Faster)",
            summary_diffs,
            "reranker_diagnostics.json",
            "default",
            "ms_per_query",
            0.8,
            10.0,
            2.0,
            label_a,
            label_b,
        );
        Some(acc)
    } else {
        None
    };

    // 3. Upstream Candidate Funnel Breadth & Recall Ceiling
    let mut dim_funnel = DimensionAccumulator::new(
        "stage1_candidate_funnel_recall",
        "Upstream Candidate Funnel Breadth & Recall Ceiling",
        vec![
            "Downstream Re-Ranking Recall Ceiling (@100 / @20)",
            "Candidate Pool Quality",
            "Stage-1 ANN & Upstream Filtering Efficiency",
        ],
    );

    if let Some(ret100) = parquet_stats.get(&f_ret_full) {
        if let Some(st) = ret100.global.get("recall_global") {
            dim_funnel.eval_parquet_stat(&ret_full_lbl, &format!("Global Recall@{}", ret_k), st, 1.5, label_a, label_b);
        }
        if let Some(st) = ret100.global.get("ndcg_global") {
            dim_funnel.eval_parquet_stat(&ret_full_lbl, &format!("Global NDCG@{}", ret_k), st, 1.2, label_a, label_b);
        }
        if let Some(st) = ret100.global.get("rr_global") {
            dim_funnel.eval_parquet_stat(&ret_full_lbl, &format!("Global MRR@{}", ret_k), st, 1.0, label_a, label_b);
        }
        if let Some(st) = ret100.global.get("recall_tier_2") {
            dim_funnel.eval_parquet_stat(&ret_full_lbl, &format!("Long-Tail Movie (Tier 2) Recall@{}", ret_k), st, 1.0, label_a, label_b);
        }
    }
    if ret_cut_k != ret_k {
        if let Some(ret20) = parquet_stats.get(&f_ret_cut) {
            if let Some(st) = ret20.global.get("recall_global") {
                dim_funnel.eval_parquet_stat(&ret_cut_lbl, &format!("Global Recall@{}", ret_cut_k), st, 1.0, label_a, label_b);
            }
            if let Some(st) = ret20.global.get("ndcg_global") {
                dim_funnel.eval_parquet_stat(&ret_cut_lbl, &format!("Global NDCG@{}", ret_cut_k), st, 1.0, label_a, label_b);
            }
        }
    }
    // In Stage1Stage2Stage3, Stage-2 Ranker@20 is also part of the upstream funnel feeding Stage-3
    if analysis_type == CompareAnalysisType::Stage1Stage2Stage3 {
        if let Some(rnk) = parquet_stats.get(&f_rnk_strat) {
            if let Some(st) = rnk.global.get("recall_global") {
                dim_funnel.eval_parquet_stat(&rnk_lbl, &format!("Upstream Recall@{}", rnk_k), st, 1.3, label_a, label_b);
            }
            if let Some(st) = rnk.global.get("ndcg_global") {
                dim_funnel.eval_parquet_stat(&rnk_lbl, &format!("Upstream NDCG@{}", rnk_k), st, 1.1, label_a, label_b);
            }
        }
    }

    // 4. Long-Tail Catalog Discovery, Inventory Utilization & Supplier Fairness
    let mut dim_long_tail = DimensionAccumulator::new(
        "long_tail_discovery_and_catalog_equity",
        "Long-Tail Catalog Discovery, Inventory Utilization & Supplier Fairness",
        vec![
            "Catalog Coverage (% Active Inventory Surfaced)",
            "Long-Tail & Torso Content ROI",
            "Impression Equity (Lower Gini / Higher Bottom-80% Share)",
            "Reduced Popularity Echo-Chamber Bias",
        ],
    );

    if let Some(prim) = parquet_stats.get(&f_primary_strat) {
        if let Some(st) = prim.global.get("ndcg_tier_2") {
            dim_long_tail.eval_parquet_stat(&primary_lbl, &format!("Long-Tail Movie (Tier 2) NDCG@{}", primary_k), st, 1.5, label_a, label_b);
        }
        if let Some(st) = prim.global.get("recall_tier_2") {
            dim_long_tail.eval_parquet_stat(&primary_lbl, &format!("Long-Tail Movie (Tier 2) Recall@{}", primary_k), st, 1.5, label_a, label_b);
        }
        if let Some(st) = prim.global.get("ndcg_tier_1") {
            dim_long_tail.eval_parquet_stat(&primary_lbl, &format!("Torso Movie (Tier 1) NDCG@{}", primary_k), st, 1.2, label_a, label_b);
        }
        if let Some(st) = prim.global.get("recall_tier_1") {
            dim_long_tail.eval_parquet_stat(&primary_lbl, &format!("Torso Movie (Tier 1) Recall@{}", primary_k), st, 1.2, label_a, label_b);
        }
    }
    if let Some(pop) = parquet_stats.get(&f_primary_pop) {
        if let Some(st) = pop.global.get("abs_pop_bias_delta") {
            dim_long_tail.eval_parquet_stat(
                &primary_lbl,
                "Popularity Calibration Error |pop_bias_delta| (Lower=Closer to Organic)",
                st,
                1.0,
                label_a,
                label_b,
            );
        }
        if let Some(st) = pop.global.get("abs_delta_log_pop") {
            dim_long_tail.eval_parquet_stat(
                &primary_lbl,
                "Log-Popularity Calibration Error |delta_log_pop| vs Held-Out Positives (Lower=Better)",
                st,
                1.2,
                label_a,
                label_b,
            );
        }
    }
    dim_long_tail.eval_summary_scalar(
        &primary_lbl,
        &format!("Full Catalog Coverage@{}", primary_k),
        summary_diffs,
        "coverage.json",
        &primary_tag,
        &format!("coverage_at_{}_full_{}", primary_k, primary_tag),
        1.2,
        2.0,
        0.01,
        label_a,
        label_b,
    );
    dim_long_tail.eval_summary_scalar(
        &primary_lbl,
        &format!("Catalog Exposure Gini@{} (Lower=More Equitable)", primary_k),
        summary_diffs,
        "coverage.json",
        &primary_tag,
        &format!("gini_at_{}_full_{}", primary_k, primary_tag),
        1.2,
        1.5,
        0.01,
        label_a,
        label_b,
    );
    dim_long_tail.eval_summary_scalar(
        &primary_lbl,
        &format!("Bottom-80% Catalog Impression Share@{}", primary_k),
        summary_diffs,
        "coverage.json",
        &primary_tag,
        &format!("lorenz_at_{}_bottom_80_share_{}", primary_k, primary_tag),
        1.2,
        2.0,
        0.005,
        label_a,
        label_b,
    );
    dim_long_tail.eval_summary_scalar(
        &primary_lbl,
        &format!("Normalized Exposure Entropy@{}", primary_k),
        summary_diffs,
        "coverage.json",
        &primary_tag,
        &format!("uniformity_entropy_at_{}_full_{}", primary_k, primary_tag),
        1.1,
        1.5,
        0.005,
        label_a,
        label_b,
    );
    dim_long_tail.eval_summary_scalar(
        &primary_lbl,
        &format!("Effective Catalog Size exp(H)@{}", primary_k),
        summary_diffs,
        "coverage.json",
        &primary_tag,
        &format!("effective_catalog_size_at_{}_full_{}", primary_k, primary_tag),
        1.1,
        2.5,
        10.0,
        label_a,
        label_b,
    );

    // 5. Cross-User Personalization, Slate Genre Variety & Light-User Retention
    let mut dim_personalization = DimensionAccumulator::new(
        "personalization_diversity_and_cohort_retention",
        "Cross-User Personalization, Slate Genre Variety & Light-User Retention",
        vec![
            "Long-Term User Retention (Anti-Churn)",
            "Light / Niche User Satisfaction (User Tier 2)",
            "Intra-Slate Genre Breadth (Reduced Slate Fatigue)",
            "Cross-User Slate Uniqueness (Personalization)",
        ],
    );

    if let Some(div_prim) = parquet_stats.get(&f_primary_div) {
        if let Some(st) = div_prim.global.get("interlist_diversity") {
            dim_personalization.eval_parquet_stat(&primary_lbl, "Inter-List Diversity (Personalization)", st, 1.5, label_a, label_b);
        }
        if let Some(st) = div_prim.global.get("intralist_diversity") {
            dim_personalization.eval_parquet_stat(&primary_lbl, "Intra-List Diversity (Genre Breadth)", st, 1.5, label_a, label_b);
        }
    }
    if let Some(div_ret) = parquet_stats.get(&f_div_ret) {
        if let Some(st) = div_ret.global.get("intralist_diversity") {
            dim_personalization.eval_parquet_stat(&ret_full_lbl, &format!("Intra-List Diversity@{}", ret_k), st, 1.0, label_a, label_b);
        }
        if let Some(st) = div_ret.global.get("interlist_diversity") {
            dim_personalization.eval_parquet_stat(&ret_full_lbl, &format!("Inter-List Diversity@{}", ret_k), st, 1.0, label_a, label_b);
        }
    }
    if let Some(prim) = parquet_stats.get(&f_primary_strat) {
        if let Some(u2) = prim.by_tier.get("user_tier_2") {
            if let Some(st) = u2.get("ndcg_global") {
                dim_personalization.eval_parquet_stat(&format!("{} Light Users (Tier 2)", primary_lbl), &format!("NDCG@{}", primary_k), st, 1.3, label_a, label_b);
            }
            if let Some(st) = u2.get("recall_global") {
                dim_personalization.eval_parquet_stat(&format!("{} Light Users (Tier 2)", primary_lbl), &format!("Recall@{}", primary_k), st, 1.2, label_a, label_b);
            }
        }
        if let Some(u1) = prim.by_tier.get("user_tier_1") {
            if let Some(st) = u1.get("ndcg_global") {
                dim_personalization.eval_parquet_stat(&format!("{} Mid-Tail Users (Tier 1)", primary_lbl), &format!("NDCG@{}", primary_k), st, 1.0, label_a, label_b);
            }
        }
    }
    dim_personalization.eval_summary_scalar(
        &format!("{} Power Users (Tier 0)", primary_lbl),
        &format!("Equalized Cohort Gini@{} (Lower=More Personalized)", primary_k),
        summary_diffs,
        "coverage.json",
        &primary_tag,
        &format!("gini_equalized_at_{}_user_tier_0_{}", primary_k, primary_tag),
        1.0,
        1.5,
        0.01,
        label_a,
        label_b,
    );
    dim_personalization.eval_summary_scalar(
        &format!("{} Light Users (Tier 2)", primary_lbl),
        &format!("Equalized Cohort Gini@{} (Lower=More Personalized)", primary_k),
        summary_diffs,
        "coverage.json",
        &primary_tag,
        &format!("gini_equalized_at_{}_user_tier_2_{}", primary_k, primary_tag),
        1.0,
        1.5,
        0.01,
        label_a,
        label_b,
    );

    // 6. Cold-Start Onboarding & New Catalog Launch Resilience
    let mut dim_cold_start = DimensionAccumulator::new(
        "cold_start_onboarding_and_launch_velocity",
        "New User Onboarding & New Catalog Launch Cold-Start Resilience",
        vec![
            "Day-1 New User Conversion (Zero History)",
            "New Release / Unwatched Title Launch Velocity (OOV Items)",
            "Demographic & Content Metadata Generalization",
        ],
    );

    // Prefer unblended pure cold-start-items-only Parquets when present; fall back to blended for legacy runs
    let (csm_prim_opt, csm_prim_ctx) = if let Some(pq) = parquet_stats.get(&f_primary_csm_only) {
        (Some(pq), format!("Cold-Start Movies (Pure-Item) {}", primary_lbl))
    } else {
        (parquet_stats.get(&f_primary_csm), format!("Cold-Start Movies {}", primary_lbl))
    };
    if let Some(csm_prim) = csm_prim_opt {
        if let Some(st) = csm_prim.global.get("ndcg_global") {
            dim_cold_start.eval_parquet_stat(&csm_prim_ctx, &format!("NDCG@{}", primary_k), st, 1.5, label_a, label_b);
        }
        if let Some(st) = csm_prim.global.get("recall_global") {
            dim_cold_start.eval_parquet_stat(&csm_prim_ctx, &format!("Recall@{}", primary_k), st, 1.3, label_a, label_b);
        }
        if let Some(st) = csm_prim.global.get("rr_global") {
            dim_cold_start.eval_parquet_stat(&csm_prim_ctx, &format!("MRR@{}", primary_k), st, 1.0, label_a, label_b);
        }
    }
    let (csm_ret_opt, csm_ret_ctx) = if let Some(pq) = parquet_stats.get(&f_csm_ret_only) {
        (Some(pq), format!("Cold-Start Movies (Pure-Item) {}", ret_full_lbl))
    } else {
        (parquet_stats.get(&f_csm_ret), format!("Cold-Start Movies {}", ret_full_lbl))
    };
    if let Some(csm_ret) = csm_ret_opt {
        if let Some(st) = csm_ret.global.get("recall_global") {
            dim_cold_start.eval_parquet_stat(&csm_ret_ctx, &format!("Recall@{}", ret_k), st, 1.2, label_a, label_b);
        }
    }
    if let Some(csu_prim) = parquet_stats.get(&f_primary_csu) {
        if let Some(st) = csu_prim.global.get("ndcg_global") {
            dim_cold_start.eval_parquet_stat(&format!("Cold-Start Users {}", primary_lbl), &format!("NDCG@{}", primary_k), st, 1.5, label_a, label_b);
        }
        if let Some(st) = csu_prim.global.get("recall_global") {
            dim_cold_start.eval_parquet_stat(&format!("Cold-Start Users {}", primary_lbl), &format!("Recall@{}", primary_k), st, 1.3, label_a, label_b);
        }
        if let Some(st) = csu_prim.global.get("rr_global") {
            dim_cold_start.eval_parquet_stat(&format!("Cold-Start Users {}", primary_lbl), &format!("MRR@{}", primary_k), st, 1.0, label_a, label_b);
        }
    }
    if let Some(csu_ret) = parquet_stats.get(&f_csu_ret) {
        if let Some(st) = csu_ret.global.get("recall_global") {
            dim_cold_start.eval_parquet_stat(&format!("Cold-Start Users {}", ret_full_lbl), &format!("Recall@{}", ret_k), st, 1.2, label_a, label_b);
        }
    }

    // 7. Latent Space Health, Anti-Oversmoothing & Hub Suppression
    let mut dim_geometry = DimensionAccumulator::new(
        "latent_geometry_and_anti_hubness",
        "Latent Space Health, Anti-Oversmoothing & Hub Suppression",
        vec![
            "Algorithmic Stability & Resistance to Degenerate Hub Loops",
            "Representation Expressivity (Low Anisotropy / Anti-Oversmoothing)",
            "Spherical Representation Fidelity Across Contexts",
        ],
    );

    let f_hub_prim = format!("hubness_user_stats_k_{}_{}.parquet", primary_k, primary_tag);
    if let Some(hub_u) = parquet_stats.get(&f_hub_prim) {
        if let Some(st) = hub_u.global.get("avg_slate_sim_to_centroid") {
            dim_geometry.eval_parquet_stat(&format!("{} Hubness", primary_lbl), "Slate Proximity to Global Centroid (Lower=Better)", st, 1.0, label_a, label_b);
        }
        if let Some(st) = hub_u.global.get("avg_slate_nk") {
            dim_geometry.eval_parquet_stat(&format!("{} Hubness", primary_lbl), "Hub Exposure N_k (Lower=Less Hub Dominance)", st, 1.0, label_a, label_b);
        }
    }

    if analysis_type == CompareAnalysisType::Stage1 {
        let f_hub_ret100 = format!("hubness_user_stats_k_{}_retrieval_ann_{}.parquet", ret_k, ret_k);
        if let Some(hub_u) = parquet_stats.get(&f_hub_ret100) {
            if let Some(st) = hub_u.global.get("avg_slate_sim_to_centroid") {
                dim_geometry.eval_parquet_stat(&format!("{} Hubness", ret_full_lbl), "Slate Proximity to Global Centroid (Lower=Better)", st, 1.2, label_a, label_b);
            }
            if let Some(st) = hub_u.global.get("avg_slate_nk") {
                dim_geometry.eval_parquet_stat(&format!("{} Hubness", ret_full_lbl), "Hub Exposure N_k (Lower=Better)", st, 1.0, label_a, label_b);
            }
        }
        dim_geometry.eval_summary_scalar(
            &ret_full_lbl,
            "Stage-1 Embedding Hubness Skewness",
            summary_diffs,
            "embedding_hubness.json",
            &format!("retrieval_ann_{}", ret_k),
            &format!("hubness_skewness_k_{}_retrieval_ann_{}", ret_k, ret_k),
            1.2,
            5.0,
            0.20,
            label_a,
            label_b,
        );
    } else {
        let f_ctx_u = format!(
            "contextual_hubness_user_stats_k_{}_ranker_contextual_k_{}.parquet",
            rnk_k, rnk_k
        );
        let f_ctx_json = format!("contextual_hubness_k_{}.json", rnk_k);
        if let Some(ctx_u) = parquet_stats.get(&f_ctx_u) {
            if let Some(st) = ctx_u.global.get("avg_slate_anisotropy") {
                dim_geometry.eval_parquet_stat(&format!("GATv2 Contextual User Stats@{}", rnk_k), "Slate Anisotropy (Lower=Less Oversmoothing)", st, 1.3, label_a, label_b);
            }
            if let Some(st) = ctx_u.global.get("avg_slate_nk") {
                dim_geometry.eval_parquet_stat(&format!("GATv2 Contextual User Stats@{}", rnk_k), "Hub Exposure N_k (Lower=Less Hub Dominance)", st, 1.0, label_a, label_b);
            }
        }
        dim_geometry.eval_summary_scalar(
            "GATv2 Contextual Hubness",
            "Contextual k-NN Skewness",
            summary_diffs,
            &f_ctx_json,
            "default",
            &format!("ctx_hubness_skewness_ranker_contextual_k_{}", rnk_k),
            1.2,
            5.0,
            0.20,
            label_a,
            label_b,
        );
        dim_geometry.eval_summary_scalar(
            "GATv2 Movie Spherical Fidelity",
            "Mean Resultant Length R_bar (Higher=More Stable)",
            summary_diffs,
            "gatv2_spherical_fidelity.json",
            "GATv2_spherical_fidelity_movie",
            "mean_resultant_length_avg",
            1.2,
            1.5,
            0.01,
            label_a,
            label_b,
        );
        dim_geometry.eval_summary_scalar(
            "GATv2 User Spherical Fidelity",
            "Mean Resultant Length R_bar (Higher=More Stable)",
            summary_diffs,
            "gatv2_spherical_fidelity.json",
            "GATv2_spherical_fidelity_user",
            "mean_resultant_length_avg",
            1.2,
            1.5,
            0.01,
            label_a,
            label_b,
        );
    }

    // Wang & Isola Hypersphere Uniformity, Positive-Pair Alignment, Intrinsic k-NN Hubness,
    // and Cross-Modality Centroid Gap / Top-1 Cosine Similarity
    let (geo_tag, geo_label, cross_diag_file) = if analysis_type == CompareAnalysisType::Stage1 {
        ("twotower", "TwoTower Hypersphere", "twotower_embedding_diagnostics.json")
    } else {
        ("gatv2", "GATv2 Hypersphere", "gatv2_spherical_fidelity.json")
    };

    let f_geo_user = format!("user_embedding_hubness_{}.parquet", geo_tag);
    if let Some(geo_u) = parquet_stats.get(&f_geo_user) {
        if let Some(st) = geo_u.global.get("user_uniformity_potential") {
            dim_geometry.eval_parquet_stat(
                geo_label,
                "User Log-Uniformity Potential (Lower=Better Spread)",
                st,
                1.2,
                label_a,
                label_b,
            );
        }
        if let Some(st) = geo_u.global.get("user_pos_alignment") {
            dim_geometry.eval_parquet_stat(
                geo_label,
                "User Positive-Pair Squared Distance Alignment (Lower=Tighter)",
                st,
                1.4,
                label_a,
                label_b,
            );
        }
    }

    let f_geo_movie = format!("movie_embedding_hubness_{}.parquet", geo_tag);
    if let Some(geo_m) = parquet_stats.get(&f_geo_movie) {
        if let Some(st) = geo_m.global.get("movie_uniformity_potential") {
            dim_geometry.eval_parquet_stat(
                geo_label,
                "Movie Log-Uniformity Potential (Lower=Better Spread)",
                st,
                1.2,
                label_a,
                label_b,
            );
        }
        if let Some(st) = geo_m.global.get("movie_pos_alignment") {
            dim_geometry.eval_parquet_stat(
                geo_label,
                "Movie Positive-Pair Squared Distance Alignment (Lower=Tighter)",
                st,
                1.2,
                label_a,
                label_b,
            );
        }
    }

    dim_geometry.eval_summary_scalar(
        geo_label,
        "Global Item Uniformity (Lower=Better Dispersion)",
        summary_diffs,
        "hypersphere_geometry.json",
        geo_tag,
        "uniformity_global_item",
        1.1,
        2.0,
        0.05,
        label_a,
        label_b,
    );
    dim_geometry.eval_summary_scalar(
        geo_label,
        "Global User Uniformity (Lower=Better Dispersion)",
        summary_diffs,
        "hypersphere_geometry.json",
        geo_tag,
        "uniformity_global_user",
        1.1,
        2.0,
        0.05,
        label_a,
        label_b,
    );
    dim_geometry.eval_summary_scalar(
        geo_label,
        "Intrinsic Movie k=20 Hubness Skewness (Lower=Fewer Hubs)",
        summary_diffs,
        "hypersphere_geometry.json",
        geo_tag,
        "hubness_item_k20_skewness",
        1.1,
        5.0,
        0.10,
        label_a,
        label_b,
    );
    dim_geometry.eval_summary_scalar(
        geo_label,
        "Intrinsic Movie k=20 Anti-Hub Fraction (Lower=Fewer Orphans)",
        summary_diffs,
        "hypersphere_geometry.json",
        geo_tag,
        "hubness_item_k20_antihub_pct",
        1.0,
        5.0,
        0.01,
        label_a,
        label_b,
    );
    dim_geometry.eval_summary_scalar(
        geo_label,
        "Cross-Modality Centroid Gap ||u_bar - m_bar||_2 (Lower=Better Overlap)",
        summary_diffs,
        cross_diag_file,
        "cross_modality_geometry",
        "modality_gap_l2",
        1.2,
        3.0,
        0.02,
        label_a,
        label_b,
    );
    dim_geometry.eval_summary_scalar(
        geo_label,
        "Mean User->Top1 Movie Cosine Sim (Higher=Stronger Alignment)",
        summary_diffs,
        cross_diag_file,
        "cross_modality_geometry",
        "user_top1_movie_sim",
        1.2,
        2.0,
        0.01,
        label_a,
        label_b,
    );

    let mut scorecard = vec![dim_conversion.finalize(label_a, label_b)];
    if let Some(s3_dim) = dim_stage3_lift.take() {
        scorecard.push(s3_dim.finalize(label_a, label_b));
    }
    scorecard.push(dim_funnel.finalize(label_a, label_b));
    scorecard.push(dim_long_tail.finalize(label_a, label_b));
    scorecard.push(dim_personalization.finalize(label_a, label_b));
    scorecard.push(dim_cold_start.finalize(label_a, label_b));
    scorecard.push(dim_geometry.finalize(label_a, label_b));

    let mut best_by_goal = BTreeMap::new();
    let mut decision_matrix = Vec::new();
    for dim in &scorecard {
        best_by_goal.insert(
            dim.dimension_id.clone(),
            format!(
                "{} (Score: {}={:.1} vs {}={:.1})",
                dim.winning_model, label_a, dim.baseline_a_score, label_b, dim.candidate_b_score
            ),
        );
        decision_matrix.push(dim.business_recommendation.clone());
    }

    (scorecard, best_by_goal, decision_matrix)
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_comparative_conclusions(
    analysis_type: CompareAnalysisType,
    funnel: FunnelKs,
    label_a: &str,
    label_b: &str,
    parquet_stats: &BTreeMap<String, ParquetFileComparison>,
    summary_diffs: &BTreeMap<String, Value>,
    run_conclusions: &BTreeMap<String, Value>,
    alpha: f64,
) -> Value {
    let mut significant_improvements = Vec::new();
    let mut significant_regressions = Vec::new();
    let mut neutral_or_noise = Vec::new();
    let mut executive_highlights = Vec::new();

    for (fname, fdata) in parquet_stats {
        for (m_name, m_stat) in &fdata.global {
            let mean_a = m_stat.mean_baseline_a.unwrap_or(0.0);
            let mean_b = m_stat.mean_candidate_b.unwrap_or(0.0);
            let rel_str = m_stat
                .rel_diff_pct
                .map(|p| format!("{:+.2}%", p))
                .unwrap_or_else(|| "N/A".to_string());
            let t_p = m_stat.paired_t_test.p_value.unwrap_or(1.0);
            let w_p = m_stat.wilcoxon_signed_rank.p_value.unwrap_or(1.0);
            let dz = m_stat.cohens_dz.unwrap_or(0.0);
            let sig_t = m_stat.paired_t_test.significant_at_alpha;
            let sig_w = m_stat.wilcoxon_signed_rank.significant_at_alpha;

            let stat_str = format!(
                "[{} -> {}] {}: {:.4} vs {}: {:.4} ({}, n={}, t-test p={:.3e}, Wilcoxon p={:.3e}, Cohen's dz={:+.3})",
                fname, m_name, label_a, mean_a, label_b, mean_b, rel_str, m_stat.n_pairs, t_p, w_p, dz
            );

            if sig_t && sig_w {
                if m_stat.direction == "improved" {
                    significant_improvements.push(format!(
                        "CONFIRMED IMPROVEMENT (Both Tests p<{:.2}): {}",
                        alpha, stat_str
                    ));
                } else if m_stat.direction == "degraded" {
                    significant_regressions.push(format!(
                        "CONFIRMED REGRESSION (Both Tests p<{:.2}): {}",
                        alpha, stat_str
                    ));
                } else {
                    neutral_or_noise.push(format!(
                        "SIGNIFICANT SHIFT (Diagnostic Metric, p<{:.2}): {}",
                        alpha, stat_str
                    ));
                }
            } else if sig_t || sig_w {
                let which_test = if sig_t { "Paired t-test" } else { "Wilcoxon signed-rank" };
                if m_stat.direction == "improved" {
                    significant_improvements.push(format!(
                        "MARGINAL/SKEWED IMPROVEMENT ({} only p<{:.2}): {}",
                        which_test, alpha, stat_str
                    ));
                } else if m_stat.direction == "degraded" {
                    significant_regressions.push(format!(
                        "MARGINAL/SKEWED REGRESSION ({} only p<{:.2}): {}",
                        which_test, alpha, stat_str
                    ));
                } else {
                    neutral_or_noise.push(format!(
                        "MARGINAL SHIFT ({} only p<{:.2}): {}",
                        which_test, alpha, stat_str
                    ));
                }
            } else {
                neutral_or_noise.push(format!(
                    "NO STATISTICALLY SIGNIFICANT DIFFERENCE (p>={:.2}): {}",
                    alpha, stat_str
                ));
            }
        }
    }

    for (p_name, p_data) in parquet_stats {
        if !p_name.starts_with("stratified_metrics_top_") {
            continue;
        }
        let stage_label = if p_name.contains("cold_start_movies_only") {
            if p_name.contains("_reranker_") {
                format!("COLD-START MOVIES (PURE ITEM) RERANKER [{}]", p_name)
            } else if p_name.contains("_ranker_") {
                format!("COLD-START MOVIES (PURE ITEM) RANKER [{}]", p_name)
            } else {
                format!("COLD-START MOVIES (PURE ITEM) RETRIEVER [{}]", p_name)
            }
        } else if p_name.contains("cold_start_movies") {
            if p_name.contains("_reranker_") {
                format!("COLD-START MOVIES (BLENDED) RERANKER [{}]", p_name)
            } else if p_name.contains("_ranker_") {
                format!("COLD-START MOVIES (BLENDED) RANKER [{}]", p_name)
            } else {
                format!("COLD-START MOVIES (BLENDED) RETRIEVER [{}]", p_name)
            }
        } else if p_name.contains("cold_start_users") {
            if p_name.contains("_reranker_") {
                format!("COLD-START USERS RERANKER [{}]", p_name)
            } else if p_name.contains("_ranker_") {
                format!("COLD-START USERS RANKER [{}]", p_name)
            } else {
                format!("COLD-START USERS RETRIEVER [{}]", p_name)
            }
        } else if p_name.contains("_reranker_") {
            format!("WARM RERANKER [{}]", p_name)
        } else if p_name.contains("_ranker_") {
            format!("WARM RANKER [{}]", p_name)
        } else {
            format!("WARM RETRIEVER [{}]", p_name)
        };

        if let (Some(ndcg), Some(recall)) = (
            p_data.global.get("ndcg_global"),
            p_data.global.get("recall_global"),
        ) {
            let ndcg_pct = ndcg.rel_diff_pct.unwrap_or(0.0);
            let rec_pct = recall.rel_diff_pct.unwrap_or(0.0);
            let mrr_pct = p_data
                .global
                .get("rr_global")
                .and_then(|m| m.rel_diff_pct)
                .unwrap_or(0.0);

            let verdict = if ndcg.significant_both_tests || recall.significant_both_tests {
                "STATISTICALLY SIGNIFICANT"
            } else {
                "STATISTICALLY INDISTINGUISHABLE (NOISE)"
            };

            executive_highlights.push(format!(
                "{} ({}): {} vs {} -> NDCG delta: {:+.2}% (t-p={:.2e}, W-p={:.2e}), Recall delta: {:+.2}% (t-p={:.2e}, W-p={:.2e}), MRR delta: {:+.2}%.",
                stage_label,
                verdict,
                label_b,
                label_a,
                ndcg_pct,
                ndcg.paired_t_test.p_value.unwrap_or(1.0),
                ndcg.wilcoxon_signed_rank.p_value.unwrap_or(1.0),
                rec_pct,
                recall.paired_t_test.p_value.unwrap_or(1.0),
                recall.wilcoxon_signed_rank.p_value.unwrap_or(1.0),
                mrr_pct
            ));
        }
    }

    // Verify Train/Val/Test Data Split Parity across Run A and Run B when `data_shifts.json` is present
    if let Some(ds_block) = summary_diffs.get("data_shifts.json").and_then(|v| v.get("default")) {
        let emd_keys = [
            "movie_tier_emd_train_to_test",
            "user_tier_emd_train_to_test",
            "P_X_emd_train_to_test",
            "P_Y|X_emd_train_to_test",
        ];
        let mut mismatched: Vec<String> = Vec::new();
        for key in emd_keys {
            if let Some(diff) = ds_block
                .get(key)
                .and_then(|m| m.get("abs_diff"))
                .and_then(|v| v.as_f64())
            {
                if diff.abs() > 1e-4 {
                    mismatched.push(format!("{} (Δ={:+.4})", key, diff));
                }
            }
        }
        if mismatched.is_empty() {
            executive_highlights.push(
                "DATA SPLIT PARITY VERIFIED: Both runs share identical Train/Val/Test tier distributions (`data_shifts.json` EMDs match)."
                    .to_string(),
            );
        } else {
            executive_highlights.push(format!(
                "DATA SPLIT MISMATCH WARNING: `data_shifts.json` differs between {} and {} on [{}]. Verify both runs used the same dataset splits.",
                label_a,
                label_b,
                mismatched.join(", ")
            ));
        }
    }

    // Highlight Cross-Modality Geometry & Hypersphere Uniformity/Alignment deltas when present
    let (geo_tag, cross_diag_file) = if analysis_type == CompareAnalysisType::Stage1 {
        ("twotower", "twotower_embedding_diagnostics.json")
    } else {
        ("gatv2", "gatv2_spherical_fidelity.json")
    };
    if let Some(cg) = summary_diffs
        .get(cross_diag_file)
        .and_then(|f| f.get("cross_modality_geometry"))
    {
        if let (Some(gap_a), Some(gap_b), Some(t1_a), Some(t1_b)) = (
            cg.get("modality_gap_l2").and_then(|m| m.get("baseline_a")).and_then(|v| v.as_f64()),
            cg.get("modality_gap_l2").and_then(|m| m.get("candidate_b")).and_then(|v| v.as_f64()),
            cg.get("user_top1_movie_sim").and_then(|m| m.get("baseline_a")).and_then(|v| v.as_f64()),
            cg.get("user_top1_movie_sim").and_then(|m| m.get("candidate_b")).and_then(|v| v.as_f64()),
        ) {
            executive_highlights.push(format!(
                "CROSS-MODALITY GEOMETRY ({}): Modality Gap ||u_bar - m_bar||_2: {:.4} ({}) -> {:.4} ({}) | Mean User->Top1 Sim: {:.4} -> {:.4}.",
                geo_tag, gap_a, label_a, gap_b, label_b, t1_a, t1_b
            ));
        }
    }
    if let Some(hg) = summary_diffs
        .get("hypersphere_geometry.json")
        .and_then(|f| f.get(geo_tag))
    {
        if let (Some(ui_a), Some(ui_b), Some(uu_a), Some(uu_b), Some(al_a), Some(al_b)) = (
            hg.get("uniformity_global_item").and_then(|m| m.get("baseline_a")).and_then(|v| v.as_f64()),
            hg.get("uniformity_global_item").and_then(|m| m.get("candidate_b")).and_then(|v| v.as_f64()),
            hg.get("uniformity_global_user").and_then(|m| m.get("baseline_a")).and_then(|v| v.as_f64()),
            hg.get("uniformity_global_user").and_then(|m| m.get("candidate_b")).and_then(|v| v.as_f64()),
            hg.get("alignment_global").and_then(|m| m.get("baseline_a")).and_then(|v| v.as_f64()),
            hg.get("alignment_global").and_then(|m| m.get("candidate_b")).and_then(|v| v.as_f64()),
        ) {
            executive_highlights.push(format!(
                "HYPERSPHERE GEOMETRY ({}): Item Uniformity {:.2}->{:.2} | User Uniformity {:.2}->{:.2} | Pos Alignment Dist^2 {:.2}->{:.2} (lower=better).",
                geo_tag, ui_a, ui_b, uu_a, uu_b, al_a, al_b
            ));
        }
    }

    let (business_value_scorecard, best_model_by_business_goal, executive_business_decision_matrix) =
        evaluate_business_value_scorecard(
            analysis_type,
            funnel,
            label_a,
            label_b,
            parquet_stats,
            summary_diffs,
        );

    let a_dim_wins: Vec<&str> = business_value_scorecard
        .iter()
        .filter(|d| d.winning_model == label_a)
        .map(|d| d.dimension_title.as_str())
        .collect();
    let b_dim_wins: Vec<&str> = business_value_scorecard
        .iter()
        .filter(|d| d.winning_model == label_b)
        .map(|d| d.dimension_title.as_str())
        .collect();

    let n_imp = significant_improvements.len();
    let n_reg = significant_regressions.len();
    let overall_verdict = if n_imp > 0 && n_reg == 0 {
        format!(
            "RECOMMEND PROMOTING {}: Achieved {} statistically significant improvements with zero significant regressions across paired tests (Wins {} business pillars: {}).",
            label_b,
            n_imp,
            b_dim_wins.len(),
            if b_dim_wins.is_empty() { "All Tied".to_string() } else { b_dim_wins.join("; ") }
        )
    } else if n_reg > 0 && n_imp == 0 {
        format!(
            "KEEP BASELINE {}: {} introduced {} statistically significant regressions with zero significant improvements ({} leads across {} business pillars: {}).",
            label_a,
            label_b,
            n_reg,
            label_a,
            a_dim_wins.len(),
            if a_dim_wins.is_empty() { "All Tied".to_string() } else { a_dim_wins.join("; ") }
        )
    } else if n_imp > 0 && n_reg > 0 {
        let a_summary = if a_dim_wins.is_empty() { "None".to_string() } else { a_dim_wins.join("; ") };
        let b_summary = if b_dim_wins.is_empty() { "None".to_string() } else { b_dim_wins.join("; ") };
        format!(
            "TRADEOFF DETECTED BETWEEN {} AND {}: {} yielded {} significant improvements alongside {} significant regressions. {} is best for [{}], whereas {} is best for [{}]. See `business_value_scorecard` to align model selection with target business KPIs.",
            label_a, label_b, label_b, n_imp, n_reg, label_b, b_summary, label_a, a_summary
        )
    } else {
        format!(
            "NEUTRAL / EQUIVALENT MODELS: Neither {} nor {} showed statistically significant differences at alpha={:.2}.",
            label_a, label_b, alpha
        )
    };

    let (primary_k, primary_tag, _) = primary_endpoint_for_analysis(analysis_type, funnel);

    json!({
        "comparison_metadata": {
            "analysis_type": analysis_type.as_str(),
            "primary_endpoint_tag": primary_tag,
            "primary_endpoint_k": primary_k,
            "funnel_ks": funnel,
            "baseline_model_a": label_a,
            "candidate_model_b": label_b,
            "significance_alpha": alpha,
            "overall_verdict": overall_verdict,
        },
        "best_model_by_business_goal": best_model_by_business_goal,
        "executive_business_decision_matrix": executive_business_decision_matrix,
        "business_value_scorecard": business_value_scorecard,
        "executive_highlights": executive_highlights,
        "statistically_significant_improvements_in_b": significant_improvements,
        "statistically_significant_regressions_in_b": significant_regressions,
        "neutral_or_diagnostic_shifts": neutral_or_noise,
        "per_run_automated_conclusions": run_conclusions,
    })
}

/// Native Rust Graphics Rendering using `plotters` (PNG via BitMapBackend)
#[allow(clippy::too_many_arguments)]
pub fn generate_comparison_graphics(
    analysis_type: CompareAnalysisType,
    parquet_dir_a: &Path,
    parquet_dir_b: &Path,
    summary_dir_a: &Path,
    summary_dir_b: &Path,
    output_dir: &Path,
    label_a: &str,
    label_b: &str,
    primary_k: usize,
    primary_tag: &str,
    primary_label: &str,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    ensure_plotters_font_registered();
    fs::create_dir_all(output_dir)?;

    // 1. Render Lorenz Curve Comparison for primary endpoint
    let l_a_path = summary_dir_a.join(format!("lorenz_curve_top_{}_{}.json", primary_k, primary_tag));
    let l_b_path = summary_dir_b.join(format!("lorenz_curve_top_{}_{}.json", primary_k, primary_tag));
    if l_a_path.is_file() && l_b_path.is_file() {
        let curve_a: Vec<f64> = serde_json::from_reader(BufReader::new(File::open(l_a_path)?))?;
        let curve_b: Vec<f64> = serde_json::from_reader(BufReader::new(File::open(l_b_path)?))?;

        let file_path = output_dir.join(format!("lorenz_curve_comparison_{}.png", primary_tag));
        let root = BitMapBackend::new(&file_path, (800, 800)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(
                format!("Catalog Popularity Concentration (Lorenz Curve — {})", primary_label),
                ("sans-serif", 20).into_font(),
            )
            .margin(25)
            .x_label_area_size(45)
            .y_label_area_size(45)
            .build_cartesian_2d(0f64..100f64, 0f64..1f64)?;

        chart
            .configure_mesh()
            .x_desc("Cumulative Catalog Items (%)")
            .y_desc("Cumulative Recommendations Share (%)")
            .draw()?;

        let read_gini = |dir: &Path| -> Option<f64> {
            let cov_path = dir.join("coverage.json");
            let v: Value = serde_json::from_reader(BufReader::new(File::open(cov_path).ok()?)).ok()?;
            v.get(primary_tag)?
                .get("metrics")?
                .get(&format!("gini_at_{}_full_{}", primary_k, primary_tag))?
                .as_f64()
        };
        let lorenz_label_a = match read_gini(summary_dir_a) {
            Some(g) => format!("{} (Gini={:.3})", label_a, g),
            None => label_a.to_string(),
        };
        let lorenz_label_b = match read_gini(summary_dir_b) {
            Some(g) => format!("{} (Gini={:.3})", label_b, g),
            None => label_b.to_string(),
        };

        let n = curve_a.len().max(1) as f64;
        let mut pts_a: Vec<(f64, f64)> = Vec::with_capacity(curve_a.len() + 1);
        pts_a.push((0.0, 0.0));
        pts_a.extend(
            curve_a
                .iter()
                .enumerate()
                .map(|(i, &y)| ((i as f64 + 1.0) * 100.0 / n, y)),
        );
        let mut pts_b: Vec<(f64, f64)> = Vec::with_capacity(curve_b.len() + 1);
        pts_b.push((0.0, 0.0));
        pts_b.extend(
            curve_b
                .iter()
                .enumerate()
                .map(|(i, &y)| ((i as f64 + 1.0) * 100.0 / n, y)),
        );

        chart
            .draw_series(LineSeries::new(pts_a, &RGBColor(46, 139, 87)))?
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(46, 139, 87)))
            .label(lorenz_label_a);

        chart
            .draw_series(LineSeries::new(pts_b, &RGBColor(220, 20, 60)))?
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(220, 20, 60)))
            .label(lorenz_label_b);

        chart
            .draw_series(LineSeries::new(vec![(0.0, 0.0), (100.0, 1.0)], &RGBColor(128, 128, 128)))?
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(128, 128, 128)))
            .label("Line of Perfect Equality");

        chart
            .configure_series_labels()
            .background_style(&WHITE.mix(0.85))
            .border_style(&BLACK)
            .draw()?;

        root.present()?;
    }

    // 2. Render User Tier Stratification Grouped Bar Chart for primary endpoint
    let strat_file = format!("stratified_metrics_top_{}_{}.parquet", primary_k, primary_tag);
    let path_a = parquet_dir_a.join(&strat_file);
    let path_b = parquet_dir_b.join(&strat_file);

    if path_a.is_file() && path_b.is_file() {
        let df_a = ParquetReader::new(File::open(&path_a)?).finish()?;
        let df_b = ParquetReader::new(File::open(&path_b)?).finish()?;

        if df_a.schema().contains("user_id") && df_b.schema().contains("user_id") {
            let joined = df_a
                .lazy()
                .select([
                    col("user_id").cast(DataType::Int64),
                    col("user_tier"),
                    col("ndcg_global"),
                    col("recall_global"),
                ])
                .inner_join(
                    df_b.lazy().select([
                        col("user_id").cast(DataType::Int64),
                        col("ndcg_global").alias("ndcg_global_b"),
                        col("recall_global").alias("recall_global_b"),
                    ]),
                    col("user_id"),
                    col("user_id"),
                )
                .collect()?;

            if joined.height() > 0 && joined.schema().contains("user_tier") {
                let file_path = output_dir.join(format!("user_tier_stratification_{}.png", primary_tag));
                let root = BitMapBackend::new(&file_path, (900, 500)).into_drawing_area();
                root.fill(&WHITE)?;

                let mut mean_ndcg_a = [0.0; 3];
                let mut mean_ndcg_b = [0.0; 3];
                let tier_series = joined
                    .column("user_tier")?
                    .as_materialized_series()
                    .cast(&DataType::Int32)?;
                let tier_ca = tier_series.i32()?;
                let ndcg_a_s = joined
                    .column("ndcg_global")?
                    .as_materialized_series()
                    .cast(&DataType::Float64)?;
                let ndcg_a_ca = ndcg_a_s.f64()?;
                let ndcg_b_s = joined
                    .column("ndcg_global_b")?
                    .as_materialized_series()
                    .cast(&DataType::Float64)?;
                let ndcg_b_ca = ndcg_b_s.f64()?;

                let mut counts = [0; 3];
                for (t_opt, (na_opt, nb_opt)) in
                    tier_ca.iter().zip(ndcg_a_ca.iter().zip(ndcg_b_ca.iter()))
                {
                    if let (Some(t), Some(na), Some(nb)) = (t_opt, na_opt, nb_opt) {
                        if (0..=2).contains(&t) {
                            let idx = t as usize;
                            mean_ndcg_a[idx] += na;
                            mean_ndcg_b[idx] += nb;
                            counts[idx] += 1;
                        }
                    }
                }
                for i in 0..3 {
                    if counts[i] > 0 {
                        mean_ndcg_a[i] /= counts[i] as f64;
                        mean_ndcg_b[i] /= counts[i] as f64;
                    }
                }

                let y_max = mean_ndcg_a
                    .iter()
                    .chain(mean_ndcg_b.iter())
                    .copied()
                    .fold(0.05_f64, f64::max)
                    * 1.25;
                let mut chart = ChartBuilder::on(&root)
                    .caption(
                        format!(
                            "User Tier Stratification ({}): {} vs {}",
                            primary_label, label_b, label_a
                        ),
                        ("sans-serif", 20).into_font(),
                    )
                    .margin(25)
                    .x_label_area_size(40)
                    .y_label_area_size(45)
                    .build_cartesian_2d(0f64..3f64, 0f64..y_max)?;

                chart
                    .configure_mesh()
                    .x_labels(3)
                    .x_label_formatter(&|v| match *v as i32 {
                        0 => "Tier 0 (Power)".to_string(),
                        1 => "Tier 1 (Mid-Tail)".to_string(),
                        _ => "Tier 2 (Light)".to_string(),
                    })
                    .y_desc(format!("Mean NDCG@{}", primary_k))
                    .draw()?;

                let width = 0.35;
                chart
                    .draw_series((0..3).map(|i| {
                        Rectangle::new(
                            [
                                (i as f64 + 0.15, 0.0),
                                (i as f64 + 0.15 + width, mean_ndcg_a[i]),
                            ],
                            RGBColor(46, 139, 87).filled(),
                        )
                    }))?
                    .legend(move |(x, y)| {
                        PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(46, 139, 87))
                    })
                    .label(label_a);

                chart
                    .draw_series((0..3).map(|i| {
                        Rectangle::new(
                            [
                                (i as f64 + 0.15 + width, 0.0),
                                (i as f64 + 0.15 + width * 2.0, mean_ndcg_b[i]),
                            ],
                            RGBColor(220, 20, 60).filled(),
                        )
                    }))?
                    .legend(move |(x, y)| {
                        PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(220, 20, 60))
                    })
                    .label(label_b);

                chart
                    .configure_series_labels()
                    .background_style(&WHITE.mix(0.85))
                    .border_style(&BLACK)
                    .draw()?;
                root.present()?;
            }
        }
    }

    // 3. Render Hypersphere Geometry & Cross-Modality Comparison Chart (when available)
    let (geo_tag, cross_diag_file) = if analysis_type == CompareAnalysisType::Stage1 {
        ("twotower", "twotower_embedding_diagnostics.json")
    } else {
        ("gatv2", "gatv2_spherical_fidelity.json")
    };
    let hg_a_path = summary_dir_a.join("hypersphere_geometry.json");
    let hg_b_path = summary_dir_b.join("hypersphere_geometry.json");
    if hg_a_path.is_file() && hg_b_path.is_file() {
        if let (Ok(hg_a), Ok(hg_b)) = (
            serde_json::from_reader::<_, Value>(BufReader::new(File::open(&hg_a_path)?)),
            serde_json::from_reader::<_, Value>(BufReader::new(File::open(&hg_b_path)?)),
        ) {
            let get_hg = |root: &Value, k: &str| -> Option<f64> {
                root.get(geo_tag)?.get("metrics")?.get(k)?.as_f64()
            };
            let cg_a: Option<Value> = File::open(summary_dir_a.join(cross_diag_file))
                .ok()
                .and_then(|f| serde_json::from_reader(BufReader::new(f)).ok());
            let cg_b: Option<Value> = File::open(summary_dir_b.join(cross_diag_file))
                .ok()
                .and_then(|f| serde_json::from_reader(BufReader::new(f)).ok());
            let get_cg = |root: &Option<Value>, k: &str| -> Option<f64> {
                root.as_ref()?.get("cross_modality_geometry")?.get(k)?.as_f64()
            };

            let mut bars: Vec<(&str, f64, f64)> = Vec::new();
            if let (Some(a), Some(b)) = (get_hg(&hg_a, "alignment_global"), get_hg(&hg_b, "alignment_global")) {
                bars.push(("Pos Align Dist^2", a, b));
            }
            if let (Some(a), Some(b)) = (get_cg(&cg_a, "modality_gap_l2"), get_cg(&cg_b, "modality_gap_l2")) {
                bars.push(("Modality Gap L2", a, b));
            }
            if let (Some(a), Some(b)) = (get_cg(&cg_a, "user_top1_movie_sim"), get_cg(&cg_b, "user_top1_movie_sim")) {
                bars.push(("Top1 Cosine Sim", a, b));
            }
            if let (Some(a), Some(b)) = (get_cg(&cg_a, "user_top15_movie_sim"), get_cg(&cg_b, "user_top15_movie_sim")) {
                bars.push(("Top15 Cosine Sim", a, b));
            }
            if let (Some(a), Some(b)) = (get_hg(&hg_a, "hubness_item_k20_antihub_pct"), get_hg(&hg_b, "hubness_item_k20_antihub_pct")) {
                bars.push(("k20 Anti-Hub %", a, b));
            }

            if !bars.is_empty() {
                let n_bars = bars.len();
                let y_max = bars
                    .iter()
                    .flat_map(|&(_, a, b)| [a, b])
                    .fold(0.2_f64, f64::max)
                    * 1.25;
                let geo_png = output_dir.join(format!("hypersphere_geometry_comparison_{}.png", geo_tag));
                let root = BitMapBackend::new(&geo_png, (1050, 520)).into_drawing_area();
                root.fill(&WHITE)?;

                let mut chart = ChartBuilder::on(&root)
                    .caption(
                        format!(
                            "Hypersphere Alignment & Cross-Modality Geometry ({}): {} vs {}",
                            geo_tag, label_b, label_a
                        ),
                        ("sans-serif", 19).into_font(),
                    )
                    .margin(25)
                    .x_label_area_size(45)
                    .y_label_area_size(50)
                    .build_cartesian_2d(0f64..(n_bars as f64), 0f64..y_max)?;

                let bar_labels: Vec<String> = bars.iter().map(|&(lbl, _, _)| lbl.to_string()).collect();
                chart
                    .configure_mesh()
                    .x_labels(n_bars)
                    .x_label_formatter(&|v| {
                        let idx = (*v).floor() as usize;
                        bar_labels.get(idx).cloned().unwrap_or_default()
                    })
                    .y_desc("Metric Value")
                    .draw()?;

                let width = 0.34;
                chart
                    .draw_series(bars.iter().enumerate().map(|(i, &(_, va, _))| {
                        Rectangle::new(
                            [(i as f64 + 0.16, 0.0), (i as f64 + 0.16 + width, va.max(0.0))],
                            RGBColor(46, 139, 87).filled(),
                        )
                    }))?
                    .legend(move |(x, y)| {
                        PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(46, 139, 87))
                    })
                    .label(label_a);

                chart
                    .draw_series(bars.iter().enumerate().map(|(i, &(_, _, vb))| {
                        Rectangle::new(
                            [
                                (i as f64 + 0.16 + width, 0.0),
                                (i as f64 + 0.16 + width * 2.0, vb.max(0.0)),
                            ],
                            RGBColor(220, 20, 60).filled(),
                        )
                    }))?
                    .legend(move |(x, y)| {
                        PathElement::new(vec![(x, y), (x + 20, y)], RGBColor(220, 20, 60))
                    })
                    .label(label_b);

                chart
                    .configure_series_labels()
                    .background_style(&WHITE.mix(0.85))
                    .border_style(&BLACK)
                    .draw()?;
                root.present()?;
            }
        }
    }

    println!(
        "[Graphics] Native Plotters charts successfully rendered to: {:?}",
        output_dir
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn generate_comparison_graphics_python(
    parquet_dir_a: &Path,
    parquet_dir_b: &Path,
    summary_dir_a: &Path,
    summary_dir_b: &Path,
    output_dir: &Path,
    label_a: &str,
    label_b: &str,
    primary_k: usize,
    primary_tag: &str,
) {
    let script_content = format!(
        r#"
import json
from pathlib import Path
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

parquet_a = Path(r"{0}")
parquet_b = Path(r"{1}")
summary_a = Path(r"{2}")
summary_b = Path(r"{3}")
out_dir = Path(r"{4}")
label_a = r"{5}"
label_b = r"{6}"
primary_k = {7}
primary_tag = r"{8}"

out_dir.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

strat_file = f"stratified_metrics_top_{{primary_k}}_{{primary_tag}}.parquet"
p_a = parquet_a / strat_file
p_b = parquet_b / strat_file

if p_a.is_file() and p_b.is_file():
    df_a = pl.read_parquet(p_a)
    df_b = pl.read_parquet(p_b)
    if "user_id" in df_a.columns and "user_id" in df_b.columns:
        joined = df_a.join(df_b, on="user_id", how="inner", suffix="_b")
        if joined.height > 0:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            metrics = [
                ("ndcg_global", "ndcg_global_b", f"NDCG@{{primary_k}} Paired Delta (Candidate - Baseline)"),
                ("recall_global", "recall_global_b", f"Recall@{{primary_k}} Paired Delta (Candidate - Baseline)"),
            ]
            for idx, (ca, cb, title) in enumerate(metrics):
                if ca in joined.columns and cb in joined.columns:
                    diffs = (joined[cb].cast(pl.Float64) - joined[ca].cast(pl.Float64)).to_numpy()
                    valid = diffs[np.isfinite(diffs)]
                    m_diff = float(np.mean(valid))
                    sns.histplot(valid, ax=axes[idx], kde=True, color="royalblue", bins=30)
                    axes[idx].axvline(0.0, color="red", linestyle="--", linewidth=1.5, label="Zero Delta")
                    axes[idx].axvline(m_diff, color="darkorange", linestyle="-", linewidth=2, label=f"Mean: {{m_diff:+.4f}}")
                    axes[idx].set_title(title, fontsize=12, fontweight="bold")
                    axes[idx].set_xlabel("Delta Value", fontsize=10)
                    axes[idx].set_ylabel("User Count", fontsize=10)
                    axes[idx].legend(frameon=True, fontsize=9)
            plt.suptitle(f"Paired Per-User Delta Distribution ({{primary_tag}}): {{label_b}} vs {{label_a}}", fontsize=14, fontweight="bold", y=1.02)
            plt.tight_layout()
            plt.savefig(out_dir / f"paired_deltas_distribution_{{primary_tag}}.svg", dpi=300, bbox_inches="tight")
            plt.close()

l_a = summary_a / f"lorenz_curve_top_{{primary_k}}_{{primary_tag}}.json"
l_b = summary_b / f"lorenz_curve_top_{{primary_k}}_{{primary_tag}}.json"
if l_a.is_file() and l_b.is_file():
    with open(l_a, "r", encoding="utf-8") as fa, open(l_b, "r", encoding="utf-8") as fb:
        c_a = json.load(fa)
        c_b = json.load(fb)
    if isinstance(c_a, list) and isinstance(c_b, list):
        plt.figure(figsize=(6, 6))
        x_vals = np.linspace(0, 100, len(c_a))
        plt.plot(x_vals, [0] + c_a[:-1] if len(c_a) > 0 else c_a, label=label_a, linewidth=2.5, color="forestgreen")
        plt.plot(x_vals, [0] + c_b[:-1] if len(c_b) > 0 else c_b, label=label_b, linewidth=2.5, color="crimson")
        plt.plot([0, 100], [0, 1], linestyle="--", color="gray", label="Line of Perfect Equality", linewidth=1.5)
        plt.title(f"Catalog Popularity Concentration (Lorenz — {{primary_tag}})", fontsize=13, fontweight="bold")
        plt.xlabel("Cumulative Catalog Items (%)", fontsize=11)
        plt.ylabel("Cumulative Recommendations Share (%)", fontsize=11)
        plt.legend(frameon=True, loc="upper left")
        plt.tight_layout()
        plt.savefig(out_dir / f"lorenz_curve_comparison_{{primary_tag}}.svg", dpi=300, bbox_inches="tight")
        plt.close()

print("[Graphics] Comparison charts rendered successfully.")
"#,
        parquet_dir_a.display(),
        parquet_dir_b.display(),
        summary_dir_a.display(),
        summary_dir_b.display(),
        output_dir.display(),
        label_a,
        label_b,
        primary_k,
        primary_tag,
    );

    let script_path = output_dir.join("generate_plots.py");
    if let Ok(mut file) = File::create(&script_path) {
        use std::io::Write;
        let _ = file.write_all(script_content.as_bytes());
        let _ = Command::new("python3").arg(&script_path).status();
    }
}

// ==============================================================================
// PUBLIC ORCHESTRATOR & CLI / TEST ENTRYPOINTS
// ==============================================================================

pub fn compare_post_training_runs(args: &CompareArgs) -> Result<(), Box<dyn Error + Send + Sync>> {
    for (name, path) in [
        ("summary_dir_a", &args.summary_dir_a),
        ("parquet_dir_a", &args.parquet_dir_a),
        ("summary_dir_b", &args.summary_dir_b),
        ("parquet_dir_b", &args.parquet_dir_b),
    ] {
        if !path.is_dir() {
            return Err(format!(
                "Directory for {} does not exist: {:?} (edit defaults in set_script_variables or set SUMMARY_PATH_A/PARQUET_PATH_A/SUMMARY_PATH_B/PARQUET_PATH_B)",
                name, path
            )
            .into());
        }
    }

    fs::create_dir_all(&args.output_dir)?;

    let (resolved_analysis_type, meta_a, meta_b) = resolve_analysis_type(
        args.analysis_type,
        &args.summary_dir_a,
        &args.parquet_dir_a,
        &args.summary_dir_b,
        &args.parquet_dir_b,
    );

    let label_a = args.tag_a.clone();
    let label_b = args.tag_b.clone();

    println!(
        "[1/4] Comparing JSON summaries ({:?}): {} vs {}...",
        resolved_analysis_type, label_a, label_b
    );
    let (summary_diffs, run_conclusions) = compare_summary_dirs(
        &args.summary_dir_a,
        &args.summary_dir_b,
        resolved_analysis_type,
    )?;

    println!("[2/4] Running paired t-tests and Wilcoxon signed-rank tests on Parquet files...");
    let parquet_stats = compare_parquet_dirs(
        &args.parquet_dir_a,
        &args.parquet_dir_b,
        args.alpha,
        resolved_analysis_type,
    )?;

    let funnel = detect_funnel_ks(
        resolved_analysis_type,
        meta_a.as_ref(),
        meta_b.as_ref(),
        &parquet_stats,
    );
    let (primary_k, primary_tag, primary_label) =
        primary_endpoint_for_analysis(resolved_analysis_type, funnel);

    println!(
        "[3/4] Synthesizing comparative conclusions & business value scorecard (primary endpoint: {})...",
        primary_label
    );
    let conclusions_payload = synthesize_comparative_conclusions(
        resolved_analysis_type,
        funnel,
        &label_a,
        &label_b,
        &parquet_stats,
        &summary_diffs,
        &run_conclusions,
        args.alpha,
    );

    println!("[4/4] Generating comparison graphics for {}...", primary_label);
    if let Err(e) = generate_comparison_graphics(
        resolved_analysis_type,
        &args.parquet_dir_a,
        &args.parquet_dir_b,
        &args.summary_dir_a,
        &args.summary_dir_b,
        &args.output_dir,
        &label_a,
        &label_b,
        primary_k,
        &primary_tag,
        &primary_label,
    ) {
        eprintln!("[Graphics] Warning: Failed to render comparison graphics: {}", e);
    }

    let metrics_payload = json!({
        "metadata": {
            "analysis_type": resolved_analysis_type.as_str(),
            "primary_endpoint_tag": primary_tag,
            "primary_endpoint_k": primary_k,
            "funnel_ks": funnel,
            "baseline_a": {
                "label": label_a,
                "summary_dir": args.summary_dir_a,
                "parquet_dir": args.parquet_dir_a,
                "analysis_metadata": meta_a,
            },
            "candidate_b": {
                "label": label_b,
                "summary_dir": args.summary_dir_b,
                "parquet_dir": args.parquet_dir_b,
                "analysis_metadata": meta_b,
            },
            "alpha": args.alpha,
        },
        "summary_json_comparisons": summary_diffs,
        "paired_parquet_significance_tests": parquet_stats,
    });

    let metrics_out_path = args.output_dir.join("summary_metrics.json");
    let conclusions_out_path = args.output_dir.join("summary_conclusions.json");

    serde_json::to_writer_pretty(File::create(&metrics_out_path)?, &metrics_payload)?;
    serde_json::to_writer_pretty(File::create(&conclusions_out_path)?, &conclusions_payload)?;

    println!("Wrote detailed metrics & statistical tests to: {:?}", metrics_out_path);
    println!("Wrote comparative conclusions to:              {:?}", conclusions_out_path);

    if let Some(verdict) = conclusions_payload
        .get("comparison_metadata")
        .and_then(|m| m.get("overall_verdict"))
        .and_then(|v| v.as_str())
    {
        println!("\n=== OVERALL VERDICT ===\n{}", verdict);
    }

    if let Some(matrix) = conclusions_payload
        .get("executive_business_decision_matrix")
        .and_then(|v| v.as_array())
    {
        println!("\n=== BEST MODEL BY OVERALL & BUSINESS VALUE ===");
        for line in matrix {
            if let Some(s) = line.as_str() {
                println!("  * {}", s);
            }
        }
    }

    println!("{}", format_comparison_output_banner(&args.output_dir));

    Ok(())
}

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let cli = CliArgs::parse();
    let args = set_script_variables(Some(&cli))?;
    compare_post_training_runs(&args)
}

#[cfg(test)]
mod compare_post_training_analysis {
    use super::*;

    #[test]
    fn test_compare_two_runs() -> Result<(), Box<dyn Error + Send + Sync>> {
        let args = set_script_variables(None)?;

        println!("tag_a:          {}", args.tag_a);
        println!("tag_b:          {}", args.tag_b);
        println!("summary_path_a: {:?}", args.summary_dir_a);
        println!("parquet_path_a: {:?}", args.parquet_dir_a);
        println!("summary_path_b: {:?}", args.summary_dir_b);
        println!("parquet_path_b: {:?}", args.parquet_dir_b);
        println!("output_dir:     {:?}", args.output_dir);

        compare_post_training_runs(&args)?;

        let conclusions_path = args.output_dir.join("summary_conclusions.json");
        let metrics_path = args.output_dir.join("summary_metrics.json");
        assert!(conclusions_path.is_file(), "summary_conclusions.json should exist");
        assert!(metrics_path.is_file(), "summary_metrics.json should exist");

        let conclusions_json: Value =
            serde_json::from_reader(BufReader::new(File::open(&conclusions_path)?))?;
        let verdict = conclusions_json["comparison_metadata"]["overall_verdict"]
            .as_str()
            .unwrap_or("");
        println!("Test Verdict: {}", verdict);

        Ok(())
    }

    #[test]
    fn test_test_data() -> Result<(), Box<dyn Error + Send + Sync>> {
        let q_ver_a: usize = 1;
        let r_ver_a: usize = 1;
        let q_ver_b: usize = 2;
        let r_ver_b: usize = 2;

        let tag_a = format!("q{:02}_r{:02}", q_ver_a, r_ver_a);
        let tag_b = format!("q{:02}_r{:02}", q_ver_b, r_ver_b);

        let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../");
        let base_dir = project_root.join("inference_src/test/rust/resources/post_training_comparison_test");
        let target_dir = project_root.join("inference_src/main/rust/target/debug");
        let output_dir = target_dir.join(format!("compose_{}_vs_{}", tag_a, tag_b));
        if output_dir.exists() {
            fs::remove_dir_all(&output_dir)?;
        }

        let args = CompareArgs {
            summary_dir_a: base_dir.join(format!("post_training_analysis_{}", tag_a)),
            parquet_dir_a: base_dir.join(format!("parquet_metrics_{}", tag_a)),
            summary_dir_b: base_dir.join(format!("post_training_analysis_{}", tag_b)),
            parquet_dir_b: base_dir.join(format!("parquet_metrics_{}", tag_b)),
            output_dir: output_dir.clone(),
            tag_a,
            tag_b,
            alpha: 0.05,
            analysis_type: CompareAnalysisType::Auto,
        };

        if args.summary_dir_a.is_dir() && args.summary_dir_b.is_dir() {
            compare_post_training_runs(&args)?;
        } else {
            println!(
                "Skipping test_test_data: {:?} or {:?} not yet generated.",
                args.summary_dir_a, args.summary_dir_b
            );
            return Ok(());
        }

        let conclusions_path = output_dir.join("summary_conclusions.json");
        let metrics_path = output_dir.join("summary_metrics.json");
        assert!(conclusions_path.is_file(), "summary_conclusions.json should exist");
        assert!(metrics_path.is_file(), "summary_metrics.json should exist");

        let conclusions_json: Value =
            serde_json::from_reader(BufReader::new(File::open(&conclusions_path)?))?;
        let verdict = conclusions_json["comparison_metadata"]["overall_verdict"]
            .as_str()
            .unwrap_or("");

        println!("Test Verdict: {}", verdict);
        assert!(
            verdict.contains("KEEP BASELINE q01_r01"),
            "Expected Baseline Model 1 to clearly beat Candidate Model 2, got: {}",
            verdict
        );

        Ok(())
    }

    mod unit_tests {
        use super::*;

        fn make_temp_root(tag: &str) -> PathBuf {
            let dir = env::temp_dir().join(format!(
                "compare_pta_unit_{}_{}",
                tag,
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp test root");
            dir
        }

        #[test]
        fn test_parse_cli_stage_aliases() {
            assert_eq!(CompareAnalysisType::parse_cli("auto"), Ok(CompareAnalysisType::Auto));
            assert_eq!(CompareAnalysisType::parse_cli("s1"), Ok(CompareAnalysisType::Stage1));
            assert_eq!(CompareAnalysisType::parse_cli("stage1-stage2"), Ok(CompareAnalysisType::Stage1Stage2));
            assert_eq!(CompareAnalysisType::parse_cli("S123"), Ok(CompareAnalysisType::Stage1Stage2Stage3));
            assert!(CompareAnalysisType::parse_cli("invalid_stage").is_err());
        }

        #[test]
        fn test_tag_allowed_filters_warm_matched_downstream_tags() {
            assert!(!tag_allowed_for_analysis_type("warm_matched_ranker_20_cold_start_users", CompareAnalysisType::Stage1));
            assert!(!tag_allowed_for_analysis_type("warm_matched_reranker_5_cold_start_movies_only", CompareAnalysisType::Stage1Stage2));
            assert!(tag_allowed_for_analysis_type("warm_matched_retrieval_ann_100_cold_start_users", CompareAnalysisType::Stage1));
            assert!(tag_allowed_for_analysis_type("warm_matched_reranker_5_cold_start_movies_only", CompareAnalysisType::Stage1Stage2Stage3));
        }

        #[test]
        fn test_resolve_script_variables_tags_precedence_and_recreate_compose_dir() {
            let root = make_temp_root("tags_precedence");
            let bin_dir = root.join("bin");
            let p3_sum = root.join("path_3/post_training_analysis_q01_r03_rr01");
            let p3_pq = root.join("path_3/parquet_metrics_q01_r03_rr01");
            let p4_sum = root.join("path_4/post_training_analysis_q01_r03_rr01");
            let p4_pq = root.join("path_4/parquet_metrics_q01_r03_rr01");
            let def_sum = bin_dir.join("default_sum");
            let def_pq = bin_dir.join("default_pq");
            for d in [&p3_sum, &p3_pq, &p4_sum, &p4_pq, &def_sum, &def_pq] {
                fs::create_dir_all(d).unwrap();
            }

            // Plant a stale file inside compose_A_vs_B and a sibling file inside parent bin_dir
            let stale_leaf = bin_dir.join("compose_A_vs_B");
            fs::create_dir_all(&stale_leaf).unwrap();
            let stale_file = stale_leaf.join("stale.txt");
            let sibling_file = bin_dir.join("keep_me.txt");
            fs::write(&stale_file, b"old").unwrap();
            fs::write(&sibling_file, b"keep").unwrap();

            let defaults = ScriptDefaults {
                summary_path_a: def_sum.clone(),
                parquet_path_a: def_pq.clone(),
                summary_path_b: def_sum.clone(),
                parquet_path_b: def_pq.clone(),
                output_dir: bin_dir.clone(),
                tag_a: "A".to_string(),
                tag_b: "B".to_string(),
                alpha: 0.05,
                analysis_type: CompareAnalysisType::Auto,
            };

            // 1. Defaults use tag_a="A", tag_b="B", drop & recreate <output_dir>/compose_A_vs_B,
            //    and leave sibling files in parent output_dir intact
            let res_def = resolve_script_variables(None, &defaults, &root, Some(&bin_dir), |_| None)
                .expect("defaults resolve");
            assert_eq!(res_def.tag_a, "A");
            assert_eq!(res_def.tag_b, "B");
            assert_eq!(res_def.analysis_type, CompareAnalysisType::Auto);
            assert_eq!(res_def.output_dir, fs::canonicalize(bin_dir.join("compose_A_vs_B")).unwrap());
            assert!(res_def.output_dir.is_dir());
            assert!(!stale_file.exists(), "stale file inside compose_A_vs_B must be removed on recreate");
            assert!(sibling_file.exists(), "sibling files in parent output_dir must not be deleted");

            // 2. Env vars override defaults (including TAG_A, TAG_B, OUTPUT_DIR)
            let res_env = resolve_script_variables(
                None,
                &defaults,
                &root,
                Some(&bin_dir),
                |k| match k {
                    "SUMMARY_PATH_A" => Some("path_3/post_training_analysis_q01_r03_rr01".to_string()),
                    "PARQUET_PATH_A" => Some("path_3/parquet_metrics_q01_r03_rr01".to_string()),
                    "SUMMARY_PATH_B" => Some("path_4/post_training_analysis_q01_r03_rr01".to_string()),
                    "PARQUET_PATH_B" => Some("path_4/parquet_metrics_q01_r03_rr01".to_string()),
                    "OUTPUT_DIR" => Some("bin/env_out".to_string()),
                    "TAG_A" => Some("run3".to_string()),
                    "TAG_B" => Some("run4".to_string()),
                    _ => None,
                },
            )
            .expect("env overrides resolve");
            assert_eq!(res_env.summary_dir_a, fs::canonicalize(&p3_sum).unwrap());
            assert_eq!(res_env.parquet_dir_a, fs::canonicalize(&p3_pq).unwrap());
            assert_eq!(res_env.summary_dir_b, fs::canonicalize(&p4_sum).unwrap());
            assert_eq!(res_env.parquet_dir_b, fs::canonicalize(&p4_pq).unwrap());
            assert_eq!(res_env.tag_a, "run3");
            assert_eq!(res_env.tag_b, "run4");
            assert_eq!(
                res_env.output_dir,
                fs::canonicalize(root.join("bin/env_out/compose_run3_vs_run4")).unwrap()
            );

            // 3. CLI flags take priority over env vars
            let cli_out = root.join("cli_out");
            let cli = CliArgs {
                summary_path_a: Some(p4_sum.clone()),
                output_dir: Some(cli_out.clone()),
                tag_a: Some("baseline_v1".to_string()),
                tag_b: Some("cand_v2".to_string()),
                ..CliArgs::default()
            };
            let res_cli = resolve_script_variables(
                Some(&cli),
                &defaults,
                &root,
                Some(&bin_dir),
                |k| match k {
                    "SUMMARY_PATH_A" => Some("path_3/post_training_analysis_q01_r03_rr01".to_string()),
                    "OUTPUT_DIR" => Some("bin/env_out".to_string()),
                    "TAG_A" => Some("run3".to_string()),
                    "TAG_B" => Some("run4".to_string()),
                    _ => None,
                },
            )
            .expect("cli overrides env");
            assert_eq!(res_cli.summary_dir_a, fs::canonicalize(&p4_sum).unwrap());
            assert_eq!(res_cli.tag_a, "baseline_v1");
            assert_eq!(res_cli.tag_b, "cand_v2");
            assert_eq!(
                res_cli.output_dir,
                fs::canonicalize(cli_out.join("compose_baseline_v1_vs_cand_v2")).unwrap()
            );

            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn test_validate_run_tag_rejects_unsafe_or_identical_tags() {
            assert!(validate_run_tag("TAG_A", "").is_err());
            assert!(validate_run_tag("TAG_A", "..").is_err());
            assert!(validate_run_tag("TAG_A", "../escape").is_err());
            assert!(validate_run_tag("TAG_A", "a/b").is_err());
            assert_eq!(validate_run_tag("TAG_A", " run_3 ").unwrap(), "run_3");

            let root = make_temp_root("dup_tags");
            let defaults = ScriptDefaults {
                summary_path_a: root.clone(),
                parquet_path_a: root.clone(),
                summary_path_b: root.clone(),
                parquet_path_b: root.clone(),
                output_dir: root.clone(),
                tag_a: "same".to_string(),
                tag_b: "same".to_string(),
                alpha: 0.05,
                analysis_type: CompareAnalysisType::Auto,
            };
            let err = resolve_script_variables(None, &defaults, &root, None, |_| None)
                .expect_err("identical TAG_A and TAG_B must return an error");
            assert!(err.to_string().contains("must be distinct"));
            let _ = fs::remove_dir_all(&root);
        }

        #[test]
        fn test_output_banner_contains_canonical_output_dir() {
            let root = make_temp_root("banner");
            let banner = format_comparison_output_banner(&root);
            let canonical = fs::canonicalize(&root).unwrap();
            assert!(
                banner.contains(&canonical.display().to_string()),
                "Banner must contain canonical output_dir, got:\n{}",
                banner
            );
            let _ = fs::remove_dir_all(&root);
        }
    }
}
