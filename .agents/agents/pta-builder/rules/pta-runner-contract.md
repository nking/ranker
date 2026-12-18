---
trigger: always_on
description: "PTA-builder-specific contract for the deterministic production entrypoint, PTA_* CLI env-var overrides, persisted output-directory stdout banner, multi-modality plots, and Stage-3 cutoff guard."
---

# `pta-builder` Production Runner & CLI Contract

## 1. Deterministic Production Entrypoint (Required)
- The **sole** real-data integration test entrypoint in `inference_src/test/rust/test/post_training_analysis_by_agent.rs` MUST be `post_training_analysis::test_analysis` inside `mod post_training_analysis`:

  ```rust
  #[tokio::test(flavor = "multi_thread")]
  async fn test_analysis() -> Result<(), Box<dyn std::error::Error>> {
      Ok(())
  }
  ```

- Use `flavor = "multi_thread"` so Polars `.collect()` never panics on Tokio's default `current_thread` runtime.
- Do **NOT** rename `test_analysis`, split it into multiple top-level integration tests, or mark it `#[ignore]`.
- All fast hermetic synthetic tests MUST live inside `mod unit_tests` (`post_training_analysis::unit_tests::*`).
- This contract is mechanically enforced by `verify_eval_suite.sh`.

## 2. CLI Environment-Variable Overrides (`PTA_*`)
- Preserve the runtime environment-variable overrides in `TestHarness::new()` so new checkpoints and funnel depths can be evaluated from the command line without editing or recompiling the Rust file:
  - `PTA_Q_VER` (`i64`, default `1`)
  - `PTA_R_VER` (`i64`, default `3`)
  - `PTA_RR_VER` (`i64`, default `1`)
  - `PTA_STAGE` (`Stage1|s1|1`, `Stage1Stage2|s12|2`, `Stage1Stage2Stage3|s123|3`; default `Stage1Stage2Stage3`)
  - `PTA_RERANKER_MAX_USERS` (`usize` or `"none"`/`"all"`, default `None`)
  - `PTA_RERANKER_COLD_START_MAX_USERS` (`usize` or `"none"`/`"all"`, default `None`)
  - `PTA_RERANKER_BATCH_SIZE` (`usize` or `"none"`/`"all"`, default `None`)
- Fail fast with an actionable panic message on malformed `PTA_*` values rather than silently falling back to defaults.
- Cover `AnalysisType::parse_cli` (valid aliases, case-insensitivity, and invalid input error) with pure unit tests in `mod unit_tests` (do not mutate global process env vars across parallel tests).

## 3. Persisted Output Location Stdout Banner (Required)
- At the end of `post_training_analysis::test_analysis` (immediately after `write_master_summary_rollups(...)` succeeds), print a concise completion banner to `stdout` (`println!`) so the user can immediately locate persisted artifacts on disk.
- The banner MUST display both resolved paths (using `std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.to_path_buf())` so absolute paths appear when directories exist):
  - Summary JSON & diagnostic PNG directory (`summary_dir`, e.g., `bin/post_training_analysis_<suffix>/`)
  - Parquet metrics directory (`parquet_dir`, e.g., `bin/parquet_metrics_<suffix>/`)
- Implement banner formatting via a pure helper (e.g., `format_output_location_banner(summary_dir: &Path, parquet_dir: &Path) -> String`) and cover it with a fast unit test asserting both paths appear in the formatted output.

## 4. Multi-Modality Plotting & Stage-3 Cutoff Invariants
- Render the full 8-PNG embedding diagnostic suite for every active representation space (`tower_embed_*` unconditionally, plus `gatv2_embed_*` whenever Stage 2 is active)—do not skip `tower_embed_*` in multi-stage runs.
- Whenever Stage 3 is active (warm or cold-start cohorts), explicitly assert `ranker_metadata.top_k == reranker_metadata.num_candidates` before invoking Stage 3 micro-batches.

## 5. Stage-3 Quantize-Mode Caps & Proportional Subsampling Guardrails
- Resolve default Stage-3 user caps from `reranker_metadata.quantize_mode` using a conservative fail-safe default for unrecognized modes:
  - `"smoothquant_w8a8"` -> `Some(250)` warm / `Some(150)` cold-start movies
  - `"fp32"` -> `Some(1000)` warm / `Some(400)` cold-start movies
  - `"awq_w4a16"` -> `None` (all warm users) / `Some(1000)` cold-start movies
  - Any other/unrecognized mode string -> conservative `Some(250)` warm / `Some(150)` cold-start movies (never silently fall through to all ~5,000+ users on CPU serving; users can explicitly pass `PTA_RERANKER_MAX_USERS=all` when desired).
- Apply the cold-start cap (`reranker_cold_start_max_users_override` or the mode default above) to the Cold-Start Movies Stage-3 evaluation as well.
- Cover proportional tier-stratified prefix subsampling in `mod unit_tests` with tests asserting:
  1. Selected tier counts match the input population's tier proportions (within largest-remainder rounding of `<= 1` user per tier),
  2. Smaller caps are strict prefixes of larger caps (`sub(10) == sub(25)[..10]`), and
  3. Immediately before chunking into Stage-3 micro-batches of `batch_size`, sort the selected user subset by `user_id` ascending so quantized serving sees deterministic batch-neighbor groupings.
