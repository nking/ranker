use std::collections::HashSet;

use inference_engine::reranker_prompt_formatter::{
    format_batch_with_user_history, write_movielens_genres, write_movielens_title,
    write_query_time, write_relative_delta, MovieCatalog, PassagesYaml, QueryYaml,
    RerankerPromptFormatter,
};
use inference_engine::user_history::UserHistory;
use rustc_hash::FxHashMap;

fn make_test_formatter(top_k: usize) -> RerankerPromptFormatter {
    let mut catalog_map = FxHashMap::default();
    catalog_map.insert(1, ("Matrix, The (1999)".to_string(), "Action|Sci-Fi".to_string()));
    catalog_map.insert(2, ("Toy Story (1995)".to_string(), "Animation|Children".to_string()));
    catalog_map.insert(3, ("Story, A (2001)".to_string(), "Drama".to_string()));
    catalog_map.insert(4, ("Godfather, The (1972)".to_string(), "Crime|Drama".to_string()));

    let mut tiers = FxHashMap::default();
    tiers.insert(1, 0);
    tiers.insert(2, 0);
    tiers.insert(3, 1);
    tiers.insert(4, 2);

    let query_yaml = QueryYaml {
        system_template: "Rank candidates {{ first_label }} to {{ last_label }}.".to_string(),
        template: "{{ system_prompt }}\nTime: {{ query_time }} {{ user_emb }}\nHistory:\n{{ history_block }}\nCandidates:\n{{ candidates_block }}".to_string(),
        completion_template: "{{ ranked_labels | join(\",\") }}".to_string(),
    };
    let passages_yaml = PassagesYaml {
        history_template: "- {{ title }} [{{ genres }}] rating={{ rating }} ({{ recency }})".to_string(),
        candidate_template: "{{ label }}. {{ cand_emb }} {{ title }} [{{ genres }}]".to_string(),
    };

    RerankerPromptFormatter::from_loaded(
        std::sync::Arc::new(MovieCatalog::from_map(catalog_map)),
        tiers,
        query_yaml,
        passages_yaml,
        "<|vision_pad|>",
        4,
        top_k,
    )
    .expect("Failed to construct test formatter")
}

fn expected_formatted_movie(movie_id: i32) -> &'static str {
    match movie_id {
        1 => "The Matrix (1999) [Action, Sci-Fi]",
        2 => "Toy Story (1995) [Animation, Children]",
        3 => "A Story (2001) [Drama]",
        4 => "The Godfather (1972) [Crime, Drama]",
        _ => panic!("Unexpected movie_id {movie_id}"),
    }
}

fn expected_movie_emb(movie_id: i32) -> [f32; 2] {
    match movie_id {
        1 => [10.0, 11.0],
        2 => [20.0, 21.0],
        3 => [30.0, 31.0],
        4 => [40.0, 41.0],
        _ => panic!("Unexpected movie_id {movie_id}"),
    }
}

fn extract_candidate_lines(prompt: &str) -> Vec<&str> {
    let (_, after_cands) = prompt
        .split_once("Candidates:\n")
        .expect("Prompt must contain 'Candidates:\\n' section");
    after_cands
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect()
}

#[test]
fn test_string_and_time_formatters() {
    let mut out = String::new();
    write_movielens_title("Matrix, The (1999)", &mut out);
    assert_eq!(out, "The Matrix (1999)");

    out.clear();
    write_movielens_title("Story, A (2001)", &mut out);
    assert_eq!(out, "A Story (2001)");

    out.clear();
    write_movielens_genres("Action|Sci-Fi|Thriller", &mut out);
    assert_eq!(out, "Action, Sci-Fi, Thriller");

    // 2000-10-14 23:00:00 UTC -> Fall, Sat Night (Oct)
    out.clear();
    write_query_time(971_564_400, &mut out);
    assert_eq!(out, "Fall, Sat Night (Oct)");

    out.clear();
    write_relative_delta(971_564_400, 971_563_200, &mut out);
    assert_eq!(out, "20m ago");

    out.clear();
    write_relative_delta(971_564_400, 971_560_800, &mut out);
    assert_eq!(out, "1h ago");

    out.clear();
    write_relative_delta(971_564_400, 971_564_400 - 3 * 86_400, &mut out);
    assert_eq!(out, "3d ago");

    out.clear();
    write_relative_delta(971_564_400, 971_564_400 - 65 * 86_400, &mut out);
    assert_eq!(out, "2mo ago");
}

#[test]
fn test_format_batch_with_rust_user_history_and_training_mode() {
    let fmt = make_test_formatter(3);

    // Dense UserHistory with 2 catalog users (row 0 = sentinel, row 1 = user 1, row 2 = user 2)
    let pad = -1;
    let ts_pad = 2_524_608_000i64;
    let max_hist = 4usize;
    let uh = UserHistory {
        // user 0: padded; user 1: watched movie 1 at t=971_560_800; user 2: empty history
        movie_ids: vec![
            pad, pad, pad, pad,
            1,   pad, pad, pad,
            pad, pad, pad, pad,
        ],
        ratings: vec![
            pad, pad, pad, pad,
            5,   pad, pad, pad,
            pad, pad, pad, pad,
        ],
        timestamps: vec![
            ts_pad, ts_pad, ts_pad, ts_pad,
            971_560_800, ts_pad, ts_pad, ts_pad,
            ts_pad, ts_pad, ts_pad, ts_pad,
        ],
        n_users: 2,
        max_history: max_hist,
        pad_value: pad,
        ts_pad_value: ts_pad,
    };

    let user_ids = [1, 2];
    let movie_ids = [4, 2];
    let timestamps = [971_564_400, 971_564_400];
    // 4 candidates (> top_k=3), positive movie_id=4 at slot 3
    let candidate_ids = [1, 2, 3, 4, 1, 2, 3, 4];
    let candidate_scores = [0.9, 0.8, 0.7, 0.1, 0.5, 0.4, 0.3, 0.2];
    let user_embs = [1.0, 2.0, 9.0, 9.0];
    let cand_embs = [
        10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];

    // 1. Inference bridge with `UserHistory`
    let inf_out = format_batch_with_user_history(
        &fmt,
        &uh,
        &user_ids,
        &movie_ids,
        &timestamps,
        &candidate_ids,
        &candidate_scores,
        &user_embs,
        &cand_embs,
        false,
    );
    assert_eq!(inf_out.kept_indices, vec![0]); // user 2 skipped (empty history)
    assert_eq!(inf_out.effective_top_k, 3);
    assert_eq!(inf_out.ranker_out_features, 2);
    assert!(inf_out.prompts[0].contains("Rank candidates A to C."));
    assert!(inf_out.prompts[0].contains("The Matrix (1999) [Action, Sci-Fi] rating=5 (1h ago)"));
    assert!(inf_out.prompts[0].contains("Fall, Sat Night (Oct)"));
    assert!(inf_out.prompts[0].ends_with('\n'));
    assert_eq!(inf_out.prompts[0].matches("<|vision_pad|>").count(), 1 + 3);
    assert!(inf_out.completions[0].is_none());
    assert_eq!(inf_out.candidate_ids, vec![1, 2, 3]);
    assert_eq!(inf_out.labels_list, vec![vec!["A", "B", "C"]]);
    assert_eq!(inf_out.pos_tiers, vec![2]);
    assert_eq!(
        inf_out.ranker_embs,
        vec![1.0, 2.0, 10.0, 11.0, 20.0, 21.0, 30.0, 31.0]
    );

    // 2. Training path (same padded slices, training=true -> positive swap + shuffle + completion)
    let (h_mids, h_rats, h_ts) = uh.get_all_history_before_timestamp(&user_ids, &timestamps, 4, true);
    let tr_out = fmt.format_batch_from_padded_i32(
        &user_ids,
        &movie_ids,
        &timestamps,
        &h_mids,
        &h_rats,
        &h_ts,
        4,
        pad,
        &candidate_ids,
        &candidate_scores,
        &user_embs,
        &cand_embs,
        &[0, 1],
        42,
        true,
        true,
    );
    assert_eq!(tr_out.kept_indices, vec![0]);
    assert_eq!(tr_out.effective_top_k, 3);
    assert!(tr_out.candidate_ids.contains(&4));
    assert_eq!(tr_out.label_rels.iter().sum::<i32>(), 1);
    assert_eq!(tr_out.prompts[0].matches("<|vision_pad|>").count(), 1 + 3);
    // Verify swapped positive movie 4 brought its own embedding [40.0, 41.0], not slot 0's [10.0, 11.0]
    let pos_slot = tr_out
        .candidate_ids
        .iter()
        .position(|&id| id == 4)
        .expect("Positive movie 4 must be preserved in top_k");
    assert_eq!(tr_out.label_rels[pos_slot], 1);
    let emb_base = (1 + pos_slot) * 2;
    assert_eq!(&tr_out.ranker_embs[emb_base..emb_base + 2], &[40.0, 41.0]);
    let comp = tr_out.completions[0]
        .as_deref()
        .expect("Training mode must produce completion");
    let first_ranked_label = comp.split(',').next().unwrap();
    assert_eq!(first_ranked_label, tr_out.labels_list[0][pos_slot]);
}

/// Verifies that deterministic candidate shuffling in training mode moves:
///   1. `candidate_ids`
///   2. `label_rels`
///   3. rendered candidate prompt lines & slot labels (`A`..`D`)
///   4. `ranker_embs` candidate slots (`1..=K`, keeping user slot `0` fixed)
///   5. `completions` (winning label first, valid full permutation of slot labels)
/// strictly in lockstep, with zero cross-user leakage across a multi-user batch.
#[test]
fn test_candidate_reordering_aligns_ids_labels_prompt_lines_and_embeddings() {
    let fmt = make_test_formatter(4);
    let pad = -1;
    let hist_width = 2usize;
    let query_ts = 971_564_400i64;

    // 2 kept users with distinct histories, distinct positives, and distinct user/candidate embeddings
    let user_ids = [1, 2];
    let pos_movie_ids = [4, 2]; // user 1 positive = movie 4, user 2 positive = movie 2
    let timestamps = [query_ts, query_ts];
    let hist_movie_ids = [1, pad, 3, pad];
    let hist_ratings = [5, pad, 4, pad];
    let hist_timestamps = [query_ts - 3600, 0, query_ts - 7200, 0];

    let orig_cand_ids_u0 = [1, 2, 3, 4];
    let orig_cand_ids_u1 = [4, 3, 2, 1];
    let candidate_ids = [1, 2, 3, 4, 4, 3, 2, 1];
    let candidate_scores = [0.95, 0.75, 0.55, 0.15, 0.90, 0.70, 0.50, 0.10];
    let user_embs = [1.0, 2.0, 5.0, 6.0];
    // User 0 uses base movie embeddings; User 1 adds +100.0 to prove zero cross-user leakage
    let cand_embs = [
        // User 0: movies 1, 2, 3, 4
        10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0,
        // User 1: movies 4, 3, 2, 1 (+100.0 offset)
        140.0, 141.0, 130.0, 131.0, 120.0, 121.0, 110.0, 111.0,
    ];
    let row_indices = [10u64, 20u64];

    let mut saw_non_identity_u0 = false;
    let mut saw_non_identity_u1 = false;

    for seed in 1u64..=20u64 {
        let out = fmt.format_batch_from_padded_i32(
            &user_ids,
            &pos_movie_ids,
            &timestamps,
            &hist_movie_ids,
            &hist_ratings,
            &hist_timestamps,
            hist_width,
            pad,
            &candidate_ids,
            &candidate_scores,
            &user_embs,
            &cand_embs,
            &row_indices,
            seed,
            true,
            true,
        );

        assert_eq!(out.kept_indices, vec![0, 1]);
        assert_eq!(out.effective_top_k, 4);
        assert_eq!(out.ranker_out_features, 2);
        assert_eq!(out.prompts.len(), 2);
        assert_eq!(out.completions.len(), 2);
        assert_eq!(out.candidate_ids.len(), 8);
        assert_eq!(out.label_rels.len(), 8);
        assert_eq!(out.ranker_embs.len(), 2 * (1 + 4) * 2);
        assert_eq!(out.pos_tiers, vec![2, 0]); // movie 4 -> tier 2, movie 2 -> tier 0

        let k = out.effective_top_k;
        let dim = out.ranker_out_features;
        let emb_row_stride = (1 + k) * dim;

        for u in 0..2 {
            let row_cands = &out.candidate_ids[u * k..(u + 1) * k];
            let row_rels = &out.label_rels[u * k..(u + 1) * k];
            let row_labels = &out.labels_list[u];
            let row_embs = &out.ranker_embs[u * emb_row_stride..(u + 1) * emb_row_stride];
            let prompt = &out.prompts[u];

            // Must be an exact permutation of the user's 4 candidates
            let expected_set: HashSet<i32> = [1, 2, 3, 4].into_iter().collect();
            let actual_set: HashSet<i32> = row_cands.iter().copied().collect();
            assert_eq!(actual_set, expected_set);

            if u == 0 && row_cands != orig_cand_ids_u0 {
                saw_non_identity_u0 = true;
            }
            if u == 1 && row_cands != orig_cand_ids_u1 {
                saw_non_identity_u1 = true;
            }

            // Labels are always canonical A, B, C, D in display order
            assert_eq!(row_labels, &vec!["A", "B", "C", "D"]);

            // Exact `<|vision_pad|>` count: 1 user slot + K candidate slots
            assert_eq!(
                prompt.matches("<|vision_pad|>").count(),
                1 + k,
                "Prompt must contain exactly 1 + K <|vision_pad|> placeholders"
            );

            // Slot 0 of ranker_embs must remain the user's unshuffled embedding
            let expected_user_emb = if u == 0 { [1.0, 2.0] } else { [5.0, 6.0] };
            assert_eq!(&row_embs[0..dim], &expected_user_emb);

            // Check candidate prompt lines, labels, label_rels, and candidate embeddings in lockstep
            let cand_lines = extract_candidate_lines(prompt);
            assert_eq!(cand_lines.len(), k);

            let mut pos_slot_opt = None;
            let emb_offset = if u == 0 { 0.0 } else { 100.0 };
            for slot in 0..k {
                let cid = row_cands[slot];
                let lbl = &row_labels[slot];

                // 1. Prompt line at `slot` has display label `lbl` and exact metadata for `cid`
                let expected_line = format!(
                    "{}. <|vision_pad|> {}",
                    lbl,
                    expected_formatted_movie(cid)
                );
                assert_eq!(
                    cand_lines[slot], expected_line,
                    "Seed {seed}, user {u}, slot {slot}: prompt line misaligned with candidate_ids"
                );

                // 2. Embedding at `1 + slot` matches `cid` (and belongs to user `u`)
                let [e0, e1] = expected_movie_emb(cid);
                let emb_slice = &row_embs[(1 + slot) * dim..(2 + slot) * dim];
                assert_eq!(
                    emb_slice,
                    &[e0 + emb_offset, e1 + emb_offset],
                    "Seed {seed}, user {u}, slot {slot}: ranker_embs misaligned with candidate_id={cid}"
                );

                // 3. `label_rels[slot]` is 1 iff `cid == pos_movie_ids[u]`
                let expected_rel = if cid == pos_movie_ids[u] { 1 } else { 0 };
                assert_eq!(
                    row_rels[slot], expected_rel,
                    "Seed {seed}, user {u}, slot {slot}: label_rels misaligned with positive movie"
                );
                if expected_rel == 1 {
                    pos_slot_opt = Some(slot);
                }
            }

            let pos_slot = pos_slot_opt.expect("Exactly one positive slot must exist");
            assert_eq!(row_rels.iter().sum::<i32>(), 1);

            // 4. Completion starts with the positive candidate's new shuffled slot label
            //    and contains every display label A..D exactly once.
            let comp = out.completions[u]
                .as_deref()
                .expect("Completion must be present in training mode");
            let ranked_labels: Vec<&str> = comp.split(',').collect();
            assert_eq!(ranked_labels.len(), k);
            assert_eq!(
                ranked_labels[0], row_labels[pos_slot],
                "Seed {seed}, user {u}: completion first label must match shuffled positive slot"
            );
            let comp_set: HashSet<&str> = ranked_labels.iter().copied().collect();
            let lbl_set: HashSet<&str> = row_labels.iter().map(String::as_str).collect();
            assert_eq!(comp_set, lbl_set);
        }
    }

    assert!(
        saw_non_identity_u0 && saw_non_identity_u1,
        "Expected deterministic shuffling to produce non-identity permutations for both users"
    );

    // Determinism check: identical (row_indices, seed) yields identical output
    let run_a = fmt.format_batch_from_padded_i32(
        &user_ids, &pos_movie_ids, &timestamps,
        &hist_movie_ids, &hist_ratings, &hist_timestamps,
        hist_width, pad, &candidate_ids, &candidate_scores,
        &user_embs, &cand_embs, &row_indices, 1234, true, true,
    );
    let run_b = fmt.format_batch_from_padded_i32(
        &user_ids, &pos_movie_ids, &timestamps,
        &hist_movie_ids, &hist_ratings, &hist_timestamps,
        hist_width, pad, &candidate_ids, &candidate_scores,
        &user_embs, &cand_embs, &row_indices, 1234, true, true,
    );
    assert_eq!(run_a.candidate_ids, run_b.candidate_ids);
    assert_eq!(run_a.label_rels, run_b.label_rels);
    assert_eq!(run_a.ranker_embs, run_b.ranker_embs);
    assert_eq!(run_a.prompts, run_b.prompts);
    assert_eq!(run_a.completions, run_b.completions);
}

/// Verifies temporal causality (no future or equal-timestamp history leakage),
/// history truncation to `max_history`, empty/all-cold-start batch handling, and
/// `preserve_positive = true` with `training = false` (no shuffling, no completion).
#[test]
fn test_temporal_causality_cold_start_and_preserve_positive_invariants() {
    let fmt = make_test_formatter(3);
    let pad = -1;
    let ts_pad = 2_524_608_000i64;
    let query_ts = 971_564_400i64;

    // User 1 has 1 past movie (id=1), 1 equal-ts movie (id=2), and 1 future movie (id=3)
    let uh = UserHistory {
        movie_ids: vec![
            pad, pad, pad, pad,
            1,   2,   3,   pad,
        ],
        ratings: vec![
            pad, pad, pad, pad,
            5,   4,   3,   pad,
        ],
        timestamps: vec![
            ts_pad,            ts_pad,   ts_pad,            ts_pad,
            query_ts - 3600,   query_ts, query_ts + 3600,   ts_pad,
        ],
        n_users: 1,
        max_history: 4,
        pad_value: pad,
        ts_pad_value: ts_pad,
    };

    let user_ids = [1];
    let pos_movie_ids = [4];
    let timestamps = [query_ts];
    let candidate_ids = [1, 2, 3, 4];
    let candidate_scores = [0.9, 0.8, 0.7, 0.1];
    let user_embs = [1.0, 2.0];
    let cand_embs = [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0];

    let (h_mids, h_rats, h_ts) =
        uh.get_all_history_before_timestamp(&user_ids, &timestamps, 4, true);

    // 1. Strictly prior history only (movie 1 kept; equal-ts movie 2 and future movie 3 excluded)
    let out = fmt.format_batch_from_padded_i32(
        &user_ids,
        &pos_movie_ids,
        &timestamps,
        &h_mids,
        &h_rats,
        &h_ts,
        4,
        pad,
        &candidate_ids,
        &candidate_scores,
        &user_embs,
        &cand_embs,
        &[0],
        42,
        false, // training = false (no shuffle, no completion)
        true,  // preserve_positive = true (swap positive movie 4 from slot 3 into slot 0)
    );
    assert_eq!(out.kept_indices, vec![0]);
    let (before_cands, _) = out.prompts[0].split_once("Candidates:\n").unwrap();
    assert!(before_cands.contains("The Matrix (1999)"));
    assert!(!before_cands.contains("Toy Story (1995)"), "Equal-timestamp movie leaked into history!");
    assert!(!before_cands.contains("A Story (2001)"), "Future movie leaked into history!");

    // 2. With training=false & preserve_positive=true: positive movie 4 swaps into slot 0 cleanly
    assert!(out.completions[0].is_none());
    assert_eq!(out.candidate_ids, vec![4, 2, 3]);
    assert_eq!(
        out.ranker_embs,
        vec![1.0, 2.0, 40.0, 41.0, 20.0, 21.0, 30.0, 31.0]
    );
    let cand_lines = extract_candidate_lines(&out.prompts[0]);
    assert_eq!(cand_lines[0], "A. <|vision_pad|> The Godfather (1972) [Crime, Drama]");
    assert_eq!(cand_lines[1], "B. <|vision_pad|> Toy Story (1995) [Animation, Children]");
    assert_eq!(cand_lines[2], "C. <|vision_pad|> A Story (2001) [Drama]");

    // 3. All-cold-start batch (every user has empty history) returns cleanly with kept_indices empty
    let cold_out = fmt.format_batch_from_padded_i32(
        &user_ids,
        &pos_movie_ids,
        &timestamps,
        &[pad, pad, pad, pad],
        &[pad, pad, pad, pad],
        &[ts_pad, ts_pad, ts_pad, ts_pad],
        4,
        pad,
        &candidate_ids,
        &candidate_scores,
        &user_embs,
        &cand_embs,
        &[0],
        42,
        true,
        true,
    );
    assert!(cold_out.kept_indices.is_empty());
    assert!(cold_out.prompts.is_empty());
    assert!(cold_out.candidate_ids.is_empty());
    assert!(cold_out.ranker_embs.is_empty());
}
