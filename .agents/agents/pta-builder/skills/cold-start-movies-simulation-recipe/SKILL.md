---
name: cold-start-movies-simulation-recipe
description: "Step-by-step recipe for unbiased, warm-twin-free simulation of cold-start movies (items with no training ratings) using candidate-model OOV movie IDs, warm-twin exclusion, and pure cold-start-items-only matched baselines across Stage 1 (ANN), Stage 2 (GATv2), and Stage 3 (Qwen2.5 Reranker)."
---

# Cold-Start Movies Simulation Recipe (Warm-Twin Excluded, Candidate OOV ID)

## Methodology Invariants (Preventing Warm-Twin Competition & Dilution)
- **No warm-twin competition:** Never leave `original_movie_ids` active inside `new_searcher` alongside their phantom `new_movie_ids` clones. Active warm twins steal top-K slots from phantom IDs, inflate the catalog size, and cause duplicate-ID collisions during Stage-3 title/genre substitution.
- **No zero-vector NaNs in USearch:** When deactivating `original_movie_ids` in the detached catalog, overwrite them with a finite anti-aligned unit vector (`-normalize(mean(warm_user_embeddings))`) AND filter any `original_movie_ids` out of over-fetched ANN results before truncating to `num_candidates`.
- **Unblended cold-start signal:** Always report a **cold-start-items-only** ground-truth slice (`<slate>_cold_start_movies_only`) alongside its **paired warm-matched** baseline (`warm_matched_<slate>_cold_start_movies_only`, warm predictions evaluated strictly on `original_movie_ids`) in addition to the full-catalog blended view (`<slate>_cold_start_movies`).

## Instructions
1. **Resolve catalog bounds and candidate-model OOV ID:**
   ```rust
   let num_per_tier: usize = 167; // ~501 total across 3 tiers
   let (original_movie_catalog, min_movie_id): (Vec<f32>, usize) =
       harness.orchestrator._get_movies_embedding_catalog();
   let original_catalog_size = original_movie_catalog.len() / embed_len;
   let next_movie_id: i32 = (min_movie_id + original_catalog_size) as i32;
   let movie_oov_id: i32 = (min_movie_id - 1) as i32;
   ```
2. **Sample unique tier-stratified test movies deterministically:**
   - Join `pos_test_df` with `movie_tiers_df`, group by `(movie_id, movie_tier)`, and filter to movies with `>= 5` test positives.
   - Sort deterministically via Knuth hash `((movie_id as u64).wrapping_mul(2654435761)) % 1_000_000_007` and take up to `num_per_tier` unique movies per tier -> `original_movie_ids: Vec<i32>`.
3. **Assign sequential phantom IDs:**
   ```rust
   let new_movie_ids: Vec<i32> =
       (next_movie_id..next_movie_id + (original_movie_ids.len() as i32)).collect();
   ```
4. **Encode cold-start movie embeddings with `movie_oov_id`:**
   - Build a `MoviesRequest` using `original_movie_ids` (so real genre metadata is populated from `MovieDb`), then overwrite `movie_ids` with `movie_oov_id`:
   ```rust
   let movie_db = MovieDb::new(harness.movies_path.clone())?;
   let request = movie_db
       .get_request(&original_movie_ids, candidate_model_version.clone())
       .ok_or_else(|| Status::invalid_argument("Error trying to form MoviesRequest"))?;
   let mut movies_request = request.into_inner();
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
   ```
5. **Build a warm-twin-excluded detached `Searcher` and run Stage 1 & Stage 2:**
   - Compute a finite unit vector anti-aligned with warm users (`anti_user_vec`: L2-normalized negation of the `f64`-accumulated mean of warm `user_embeddings`; fallback to `[1.0, 0.0, ...]` if degenerate).
   - Clone `original_movie_catalog` into `new_movies_catalog`, **overwrite** every `old_id in &original_movie_ids` at slot `(old_id as usize - min_movie_id) * embed_len` with `anti_user_vec`, and **append** `new_movie_embeddings` at `next_movie_id..`.
   - Construct `new_searcher = Searcher::new_detached(&new_movies_catalog, embed_len, k_fetch, min_movie_id)?` with `k_fetch = (num_candidates + 32).min(new_movies_catalog.len() / embed_len)`.
   - **Stage 1:** Reuse already-computed warm `user_embeddings` with `harness.orchestrator._get_approx_nearest_neighbors(user_ids, timestamps, user_embeddings, &user_history, &new_searcher, k_fetch)`. For each user, filter out any `id` in `old_movie_id_set` and take the first `num_candidates` items; if any opposite-hemisphere user retains `< num_candidates` items, retry strictly for those deficit users with pigeonhole `k_fetch_retry = (num_candidates + old_movie_id_set.len()).min(total_detached_catalog)`. Assert every user has `num_candidates` items and **zero** `original_movie_ids` appear in any slate.
   - **Stage 2 (if active):** Build a clean Stage-2 detached `Searcher` (`original_movie_catalog` left intact + appended `new_movie_embeddings`) so warm users' `History -> User` GATv2 edges still read authentic historical movie embeddings rather than `anti_user_vec`, while `User -> Candidate` edges read the appended OOV phantom embeddings from the filtered `num_candidates` slates (phantom `new_movie_ids` have zero historical edges in `UserHistory`).
6. **Stage 3 Reranker (if active) — Proportional User Cap, Canonical Batch Order & Collision-Free Phantom Substitution:**
   - Subsample the cold-start Stage-3 evaluation users using the same **proportional** tier-stratified prefix subsampler as warm Stage 3, capped by `reranker_cold_start_max_users_override` or the quantize-mode default (`smoothquant_w8a8` / unknown: `150`, `fp32`: `400`, `awq_w4a16`: `1000`), then sort the selected users by `user_id` ascending immediately before chunking into micro-batches.
   - Substitute `phantom_id -> original_movie_id` inside each sampled user's 20-item slate so `MovieCatalog` renders the real title/genres for Qwen2.5. Because warm twins were excluded in Step 5, assert `!row_set.contains(&real_id)` (zero collisions), invoke Stage 3, and map returned `original_movie_id`s back to their `phantom_id` before scoring.
7. **Remap Ground Truth & Evaluate Both Full-Catalog and Cold-Start-Items-Only Views:**
   - Append `(new_movie_id, inherited movie_tier)` rows to `movie_tiers_df`.
   - Left-join `pos_test_df` with `(original_movie_id -> new_movie_id)` and coalesce `movie_id` to `new_movie_id` -> `new_pos_test_df`.
   - Note that the active searchable catalog size is `effective_catalog_size = original_catalog_size` (since `n_sampled` warm twins were excluded and replaced 1-for-1 by `n_sampled` phantom movies).
   - **Blended full-catalog view:** Evaluate all active stages against `new_pos_test_df` with `effective_catalog_size` and write `<slate>_cold_start_movies` keys (including `retrieval_ann_<eval_top_k>_cold_start_movies`, `ranker_<eval_top_k>_cold_start_movies`, and `reranker_<eval_top_k>_cold_start_movies` when Stage 3 is active).
   - **Pure cold-start-items-only view + paired warm-matched baseline (0 extra RPCs):**
     - Filter `new_pos_test_df` strictly to `movie_id ∈ new_movie_ids` -> `cs_only_pos_test_df` (and subset evaluated users to those with `>= 1` positive in `cs_only_pos_test_df`). Evaluate active cold-start slates -> `<slate>_cold_start_movies_only`.
     - Filter warm `pos_test_df` strictly to `movie_id ∈ original_movie_ids` -> `warm_only_pos_test_df` (exact same users!). Evaluate already-cached warm `Stage1Output` / `Stage2Output` / `Stage3Output` slates -> `warm_matched_<slate>_cold_start_movies_only`.
   - Write all keys into `stratified_metrics_cold_start_movies.json`. In `cross_metric_analysis.json`, report both the pure cold-start-items-only retention (`_cold_start_movies_only / warm_matched_*_cold_start_movies_only`) and the full-catalog blended retention (labeled neutrally when pure-item retention `< 0.85`), using the pure matched-cohort ratios for the item-vs-user cold-start bottleneck, Stage-2 zero-edge starvation, and Stage-3 upstream funnel starvation diagnoses.
