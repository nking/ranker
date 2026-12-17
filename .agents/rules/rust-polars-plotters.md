---
trigger: model_decision
description: "Apply whenever writing or editing Rust analysis, Polars DataFrame pipelines, Tokio tests, or Plotters charts in inference_src."
---

# Rust, Polars 0.54, Tokio & Plotters Constraints

1. **Tokio + `polars-async` 0.54:**
   - Any `#[tokio::test]` that calls Polars `.collect()` MUST use `#[tokio::test(flavor = "multi_thread")]` (`polars-async` invokes `block_in_place` internally and panics on the default `current_thread` runtime).
2. **Polars Feature-Flag Discipline:**
   - Inspect `@inference_src/main/rust/Cargo.toml` before using optional Polars features.
   - Do NOT assume Polars `"random"` or `"abs"` features are enabled. Implement deterministic sampling via fixed-seed Knuth hashing (`((uid as u64).wrapping_mul(2654435761)) % 1_000_000_007`) and absolute values via `when(e.lt(0.0)).then(lit(0.0) - e).otherwise(e)` if `"abs"` is absent.
   - Use the Polars 0.54 `DataFrame::new(height, columns)` signature.
   - Always cast join keys (`user_id`, `movie_id`) explicitly to `DataType::Int32` on both sides before joining.
   - Never rely on `.first()` after a Polars hash join for rank-sensitive metrics (e.g., Reciprocal Rank); use `.max()` on `1.0 / rank` since `max(1/rank) == 1/min(rank)`.
3. **Plotters Rendering & Multi-Modality Coverage:**
   - Always call `ensure_plotters_font_registered()` before creating charts.
   - Always use `BitMapBackend` (PNG), NEVER `SVGBackend`, so axis labels and legends render reliably with embedded system fonts.
   - Size captions appropriately (e.g., font size 19 for long joint-plot titles containing `Top1 Sim` and `Gap`) to prevent clipping.
   - Render the full 8-PNG embedding diagnostic suite for every active representation space (`tower_embed_*` unconditionally, plus `gatv2_embed_*` whenever Stage 2 is active)—do not skip `tower_embed_*` in multi-stage runs.
4. **Parallelism, Hot-Loop Allocation & Numerics:**
   - Use `rayon::prelude::*` (`par_iter` / `into_par_iter`) for O(N^2) pairwise loops (diversity, Wang & Isola uniformity, intrinsic k-NN hubness, cross-modality top-k cosine).
   - Hoist large reusable O(N^2) scratch buffers (e.g., t-SNE Student-t affinity matrices) outside iteration loops rather than reallocating per iteration.
   - Accumulate vector centroids in `f64` before casting back to `f32` to eliminate summation-order drift across runs.
5. **Stage Cutoff & ASCII Hygiene:**
   - Whenever Stage 3 is active (warm or cold-start cohorts), explicitly assert `ranker_metadata.top_k == reranker_metadata.num_candidates` before invoking Stage 3 micro-batches.
   - Keep code comments in clean ASCII (or verified UTF-8) to avoid mojibake in terminal diffs.
