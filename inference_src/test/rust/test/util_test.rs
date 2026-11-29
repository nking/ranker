#[cfg(test)]
mod util_tests {
    use std::collections::HashSet;
    use std::path::{Path, PathBuf};
    //use std::error::Error;
    use inference_engine::util::{calc_number_jax_graph_components, ceiling_search, get_top_k_desc_diagnostic, resolve_unique_file, sort_in_place_by_desc_scores};
    use crate::util_tests::helper::{assert_slices_nearly_equal, get_project_dir};

    //use super::*;
    mod helper {
        // Tell Rust to literally include the code from helper.rs here
        include!("helper.rs");
    }

    #[test]
    pub fn test_sort() {
        let ids = vec![10, 20, 30, 40];
        let scores = vec![0.15, 0.92, 0.45, 0.88];
        let mut sorted_ids = ids.clone();
        let mut sorted_scores = scores.clone();
        sort_in_place_by_desc_scores(&mut sorted_ids, &mut sorted_scores, 4);

        let mut set = HashSet::new();
        let mut last_score: f32 = 2.0;

        for i in 0..ids.len() {
            let id = &sorted_ids[i];
            let score = &sorted_scores[i];

            assert!(*score <= last_score);
            last_score = *score;

            let mut found : i32 = -1;
            for j in 0..ids.len() {
                if &ids[j] == id {
                    found = j as i32;
                    break;
                }
            }
            assert!(scores[found as usize] == *score);
            set.insert(id);
        }
        assert_eq!(set.len(), ids.len());
    }

    #[test]
    pub fn test_sort2() {
        let mut ids = vec![10, 20, 30, 40];
        let mut scores = vec![0.95, 0.92, 0.45, 0.88];

        let expected_ids = vec![10, 20, 40, 30];
        let expected_scores = vec![0.95, 0.92, 0.88, 0.45];
        sort_in_place_by_desc_scores(&mut ids, &mut scores, 2);

        assert_slices_nearly_equal(&scores, &expected_scores, 1E-6);

        for i in 0..ids.len() {
            assert_eq!(ids[i], expected_ids[i]);
        }
        assert_eq!(expected_ids.len(), ids.len());
    }

    #[test]
    pub fn test_calc_number_jax_graph_components() {
        let max_history : usize = 40;
        let num_candidates : usize = 50;
        let batch_size : usize = 1;
        let num_local_devices : usize = 1;
        let (max_nodes,  max_edges, max_graphs) =
            calc_number_jax_graph_components(batch_size, max_history, num_candidates, num_local_devices);
        assert_eq!(max_nodes, 128);
        assert_eq!(max_edges, 128);
        assert_eq!(max_graphs, 3);
    }


    #[test]
    pub fn test_ceiling_search() {
        let ids: Vec<i64> = vec![1, 2, 3, 3, 4];
        let srchs : Vec<i64> = vec![3, 4, 9, 0];
        let expected : Vec<usize> = vec![3, 4, 5, 0];
        for i in 0..srchs.len() {
            let idx = ceiling_search(&ids, srchs[i]);
            assert_eq!(expected[i], idx);
        }
    }

    #[test]
    fn test_resolve_unique_file(){

        let mut emb_dir : PathBuf = PathBuf::from(get_project_dir().expect("Error getting base project directory"));
        emb_dir.push("src/test/resources/data/bi-encoder/");
        emb_dir.push(1.to_string());
        let pattern = "user_emb*parquet";

        let resolved = resolve_unique_file(
            (&emb_dir).as_ref(), pattern);
        assert!(resolved.is_ok());
        let resolved = resolved.unwrap();

        assert!(Path::new(&resolved).exists());
    }

    #[test]
    fn test_get_top_k_desc_diagnostic() {
        let n_users = 2;
        let num_candidates = 3;
        let top_k = 2;
        let out_features = 2;

        // User 0 has candidates: 10, 20, 30
        // User 1 has candidates: 40, 50, 60
        let mut movie_ids = vec![
            10, 20, 30, // User 0
            40, 50, 60, // User 1
        ];

        // User 0 scores: [0.1, 0.9, 0.5] -> Top 2 are: 20 (0.9), 30 (0.5)
        // User 1 scores: [0.8, 0.2, 0.6] -> Top 2 are: 40 (0.8), 60 (0.6)
        let mut scores = vec![
            0.1, 0.9, 0.5, // User 0
            0.8, 0.2, 0.6, // User 1
        ];

        // features per candidate
        let mut cand_reprs = vec![
            1.1, 1.1,   2.2, 2.2,   3.3, 3.3, // User 0 candidates
            4.4, 4.4,   5.5, 5.5,   6.6, 6.6, // User 1 candidates
        ];

        let (top_movie_ids, top_scores, top_cand_repr) = get_top_k_desc_diagnostic(
            n_users,
            &mut movie_ids,
            &mut scores,
            &mut cand_reprs,
            num_candidates,
            top_k,
            out_features,
        );

        // Assert Output Shapes (Matching your provided debug_asserts)
        assert_eq!(top_movie_ids.len(), top_k * n_users);
        assert_eq!(top_scores.len(), top_k * n_users);
        assert_eq!(top_cand_repr.len(), top_k * n_users * out_features);

        // Assert Data Correctness (Descending order per user)
        assert_eq!(top_movie_ids, vec![20, 30, 40, 60]);
        assert_eq!(top_scores, vec![0.9, 0.5, 0.8, 0.6]);

        // Assert Candidate Representations match the sorted movies
        assert_eq!(top_cand_repr, vec![
            2.2, 2.2, // User 0, Rank 1 (Movie 20)
            3.3, 3.3, // User 0, Rank 2 (Movie 30)
            4.4, 4.4, // User 1, Rank 1 (Movie 40)
            6.6, 6.6, // User 1, Rank 2 (Movie 60)
        ]);
    }
}