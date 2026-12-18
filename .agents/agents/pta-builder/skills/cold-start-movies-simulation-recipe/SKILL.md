---
name: cold-start-movies-simulation-recipe
description: "Step-by-step recipe for simulating cold-start movies (items with no training ratings) using OOV movie IDs across Stage 1 (ANN), Stage 2 (GATv2), and Stage 3 (Qwen2.5 Reranker)."
---

# Cold-Start Movies Simulation Recipe (OOV Movie ID Handling)

## Instructions
1. **Resolve catalog bounds and OOV ID:**
   ```rust
   let num_per_tier: usize = 167; // ~501 total across 3 tiers
   let (original_movie_catalog, min_movie_id): (Vec<f32>, usize) =
       harness.orchestrator._get_movies_embedding_catalog();
   let num_catalog_movies = original_movie_catalog.len() / embed_len;
   let next_movie_id: i32 = (min_movie_id + num_catalog_movies) as i32;
   let movie_oov_id: i32 = (min_movie_id - 1) as i32;
   ```
2. **Sample unique tier-stratified test movies deterministically:**
   - Join `pos_test_df` with `movie_tiers_df`, group by `(movie_id, movie_tier)`, and filter to movies with `>= 5` test positives.
   - Sort deterministically via Knuth hash `((movie_id as u64).wrapping_mul(2654435761)) % 1_000_000_007` and take up to `num_per_tier` unique movies per tier -> `original_movie_ids: Vec<i32>`.
3. **Assign sequential phantom IDs:**
   ```rust
   let new_movie_ids: Vec<i32> = (next_movie_id..next_movie_id + (original_movie_ids.len() as i32)).collect();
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
5. **Build a detached `Searcher` and run Stage 1 & Stage 2:**
   - Append `new_movie_embeddings` to `original_movie_catalog` and construct a detached searcher:
   ```rust
   let mut new_movies_catalog =
       Vec::with_capacity(original_movie_catalog.len() + new_movie_embeddings.len());
   new_movies_catalog.extend_from_slice(&original_movie_catalog);
   new_movies_catalog.extend_from_slice(&new_movie_embeddings);

   let new_searcher = Searcher::new_detached(
       &new_movies_catalog,
       embed_len,
       num_candidates,
       min_movie_id,
   )?;
   ```
   - **Stage 1:** Reuse already-computed warm `user_embeddings` with `harness.orchestrator._get_approx_nearest_neighbors(user_ids, timestamps, user_embeddings, &user_history, &new_searcher, num_candidates)`.
   - **Stage 2 (if active):** Run the batched GATv2 ranker against `&new_searcher` using the phantom `new_movie_ids` directly.
6. **Stage 3 Reranker (if active) — Proportional User Cap & Phantom ID Substitution:**
   - Subsample the cold-start Stage-3 evaluation users using the same **proportional** tier-stratified prefix subsampler as warm Stage 3, capped by `reranker_cold_start_max_users_override` or the quantize-mode default (`smoothquant_w8a8` / unknown: `150`, `fp32`: `400`, `awq_w4a16`: `1000`), then sort the selected users by `user_id` ascending immediately before chunking into micro-batches.
   - Because `MovieCatalog` has no title/genres for phantom `new_movie_ids`, temporarily substitute `phantom_id -> original_movie_id` inside each sampled user's 20-item slate **only when `original_movie_id` is not already present in that user's slate** (to avoid duplicates), invoke Stage 3, and map returned `original_movie_id`s back to their `phantom_id` before scoring.
7. **Remap Ground Truth & Catalog Tiers for Scoring:**
   - Append `(new_movie_id, inherited movie_tier)` rows to `movie_tiers_df`.
   - Left-join `pos_test_df` with `(original_movie_id -> new_movie_id)` and coalesce `movie_id` to `new_movie_id`.
   - Evaluate all active stages with `new_catalog_size = new_movies_catalog.len() / embed_len` and write `stratified_metrics_cold_start_movies.json` using `<slate>_cold_start_movies` keys (including `retrieval_ann_<eval_top_k>_cold_start_movies`, `ranker_<eval_top_k>_cold_start_movies`, and `reranker_<eval_top_k>_cold_start_movies` when Stage 3 is active).
