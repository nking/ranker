---
name: cold-start-users-simulation-recipe
description: "Step-by-step recipe for unbiased, zero-leakage simulation of cold-start users (users with zero prior watch history) using Stage-1 OOV user_id=0 and paired warm-matched baselines across Stage 1 (ANN), Stage 2 (GATv2), and Stage 3 (Qwen2.5 Reranker)."
---

# Cold-Start Users Simulation Recipe (True Zero-History, OOV `user_id = 0`)

## Methodology Invariants (Preventing Leakage & Selection Bias)
- **Zero Stage-1 history masking:** A true cold-start user has no watch history for the system to exclude. NEVER pass `Some(&original_user_ids)` as the history-lookup slice to `_approx_nearest_neighbors_impl`, because doing so leaks the user's real train+val watch history as an oracle filter.
- **Unbiased tier representation:** Do NOT require `>= 5` test positives (which starves Light users / Tier 2 down to ~14 users and inflates average test positives/user far above the warm population). Sample from all test users with `>= 1` test positive using **proportional** tier-stratified sampling.
- **Paired warm-matched baseline:** Always compute warm baseline metrics on the **exact same `original_user_ids` cohort** (`warm_matched_*_cold_start_users`) so cold-start retention ratios are strictly apples-to-apples (never divide a biased subset by all 5,096 warm users).

## Instructions
1. **Sample unique proportionally tier-stratified test users deterministically:**
   - Join `pos_test_df` with `user_tiers_df`, group by `(user_id, user_tier)`, aggregate `min(timestamp)` as `first_timestamp`, and keep all test users with `>= 1` test positive.
   - Select up to `target_users = 501` users using the same **proportional** tier-stratified Knuth-hash prefix subsampler (largest-remainder quotas matching the test population's `user_tier` distribution) -> `original_user_ids: Vec<i32>` and `first_timestamps: Vec<i64>` (sorted deterministically).
2. **Assign sequential phantom user IDs:**
   - Start at `id0 = (num_catalog_users + 1) as i32` and assign sequential IDs matching `original_user_ids.len()` -> `new_user_ids: Vec<i32>`. Because `new_user_ids` are outside the catalog range, they are guaranteed to have empty history in `UserHistory`.
3. **Run Stage 1 Query + ANN with OOV `user_id = 0` and ZERO history masking:**
   - Call `orchestrator.get_users_request(&original_user_ids, &first_timestamps, ...)` so real demographic features are populated from `UserDb`.
   - Overwrite `users_request.user_ids = vec![0; new_user_ids.len()]` (Stage-1 query model requires `user_id = 0` as OOV), set `k = Some(num_candidates as u32)` and `n_users = original_user_ids.len() as u32`.
   - Inspect `_approx_nearest_neighbors_impl` in `inference_src/main/rust/src/orchestrator.rs`, and pass `Some(&new_user_ids)` (NOT `Some(&original_user_ids)`) as the history-lookup slice so zero train+val watched items are masked for cold-start users -> `new_user_embeddings` and `new_candidate_ids`.
4. **Run Stage 2 and Stage 3 (if active) using `new_user_ids`:**
   - Stage 2 GATv2 ranker runs with `&new_user_ids` (empty history in `UserHistory`).
   - Stage 3 Qwen2.5 reranker runs with `&new_user_ids`; because watch history is empty, the orchestrator takes its instant Stage-2 fallback path. Assert `reranked_indicator == 0` for all cold-start users in Stage 3.
5. **Remap Ground Truth & Compute Both Cold-Start and Paired Warm-Matched Baselines:**
   - Append `(new_user_id, inherited user_tier)` rows to `user_tiers_df`.
   - Left-join `pos_test_df` with `(original_user_id -> new_user_id)` and coalesce `user_id` to `new_user_id`.
   - Evaluate all active cold-start stages and write `<slate>_cold_start_users` keys (including `retrieval_ann_<eval_top_k>_cold_start_users`, `ranker_<eval_top_k>_cold_start_users`, and `reranker_<eval_top_k>_cold_start_users` when Stage 3 is active).
   - **Paired warm-matched baseline (0 extra RPCs):** Slice the already-cached warm `Stage1Output` and `Stage2Output` predictions to the exact `original_user_ids` indices and evaluate them against warm `pos_test_df`, writing `warm_matched_retrieval_ann_<num_candidates>_cold_start_users`, `warm_matched_retrieval_ann_<ranker_top_k>_cold_start_users`, and (when Stage 2 is active) `warm_matched_ranker_<ranker_top_k>_cold_start_users` and `warm_matched_ranker_<eval_top_k>_cold_start_users` into `stratified_metrics_cold_start_users.json`.
   - In `cross_metric_analysis.json`, compute cold-start user retention ratios (`Recall@100`, `NDCG@20`) against these paired `warm_matched_*_cold_start_users` baselines, and flag **empty-history graph attenuation** whenever Stage-2 `NDCG@20` retention drops `> 20` percentage points below Stage-1 `Recall@100` retention (or Stage-2 lift `< 0.005`).
