---
name: cold-start-users-simulation-recipe
description: "Step-by-step recipe for simulating cold-start users (users with zero prior watch history) using OOV=0 user IDs across Stage 1 (ANN), Stage 2 (GATv2), and Stage 3 (Qwen2.5 Reranker)."
---

# Cold-Start Users Simulation Recipe (OOV User ID Handling)

## Instructions
1. **Sample unique tier-stratified test users deterministically:**
   - Set `num_per_tier = 167` (~501 total across the 3 tiers).
   - Join `pos_test_df` with `user_tiers_df`, group by `(user_id, user_tier)`, aggregate `test_interaction_count` and `min(timestamp)` as `first_timestamp`, and filter to users with `>= 5` test positives.
   - Sort deterministically via Knuth hash `((user_id as u64).wrapping_mul(2654435761)) % 1_000_000_007` and take up to `num_per_tier` unique users per tier -> `original_user_ids: Vec<i32>` and `first_timestamps: Vec<i64>`.
2. **Assign sequential phantom user IDs:**
   - Start at `id0 = (num_catalog_users + 1) as i32` and assign sequential IDs matching `original_user_ids.len()` -> `new_user_ids: Vec<i32>`.
3. **Run Stage 1 Query + ANN with OOV `user_id = 0`:**
   - Call `orchestrator.get_users_request(&original_user_ids, &first_timestamps, ...)` so real demographic features are populated from `UserDb`.
   - Overwrite `users_request.user_ids = vec![0; new_user_ids.len()]`, set `k = Some(num_candidates as u32)` and `n_users = original_user_ids.len() as u32`.
   - Call `orchestrator._approx_nearest_neighbors_impl(&users_request, Some(&original_user_ids), &user_history, &searcher)` (passing `Some(&original_user_ids)` so historical-item masking aligns with the real users while query embeddings are generated with `user_id = 0`) to obtain `new_user_embeddings` and `new_candidate_ids`.
4. **Run Stage 2 and Stage 3 (if active) using `new_user_ids`:**
   - Stage 2 GATv2 ranker runs with `&new_user_ids` (which have empty history in `UserHistory`).
   - Stage 3 Qwen2.5 reranker runs with `&new_user_ids`; because watch history is empty, the orchestrator takes its instant Stage-2 fallback path. Assert `reranked_indicator == 0` for all cold-start users in Stage 3.
5. **Remap Ground Truth & User Tiers for Scoring:**
   - Append `(new_user_id, inherited user_tier)` rows to `user_tiers_df`.
   - Left-join `pos_test_df` with `(original_user_id -> new_user_id)` and coalesce `user_id` to `new_user_id`.
   - Evaluate all active stages and write `stratified_metrics_cold_start_users.json` using `<slate>_cold_start_users` keys (including `retrieval_ann_<eval_top_k>_cold_start_users`, `ranker_<eval_top_k>_cold_start_users`, and `reranker_<eval_top_k>_cold_start_users` when Stage 3 is active).
