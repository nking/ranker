use std::path::PathBuf;

// Assuming your UserRequest is accessible here
pub mod helper {
    // Tell Rust to literally include the code from helper.rs here
    include!("helper.rs");
    include!("helper_users.rs");
}
use inference_engine::app_config::AppConfig;
use inference_engine::orchestrator::Orchestrator;
use helper::{get_train_val_test_liked_uris, DataSize, get_most_frequent_users};
use inference_engine::movie_db::MovieDb;
use inference_engine::recommended_movies::{build_recommended_movies, RecommendedMovies};
use inference_engine::tensorflow::serving::model_spec::VersionChoice;
use crate::helper::{get_recommended_movies_uris, get_tiny_config_json_uri};

struct TestHarness {
    orchestrator: Orchestrator,
    test_uris: Vec<String>,
    ratings_uris: Vec<String>,
    ratings_uris_disliked: Vec<String>,
    all_movie_ids: Vec<i32>,
    recommended_movies: RecommendedMovies,
    q_ver: i64,
    r_ver: i64,
    rr_ver: i64,
}

impl TestHarness {
    async fn new() -> Self {
        let q_ver = 1;
        let r_ver = 1;
        let rr_ver = 1;

        println!("\n[SETUP]: Initializing test resource...");
        let config_path = get_tiny_config_json_uri().to_string();
        let config = AppConfig::load_from_file(&config_path)
            .expect("Could not load tiny config json file");

        let query_uri = config.query_uri.clone();
        let ranker_uri = config.ranker_uri.clone();
        let ranker_n_local_devices = config.ranker_n_local_devices;
        let user_db_path: PathBuf = config.user_db_path.clone();
        let persisted_index_path : PathBuf = config.persisted_index_path.clone();
        let _params_json_uri : String = config.params_json_path;

        let movie_embeddings_uri : String = config.movie_embeddings_path;

        // we want to be able to test against this recommender, so don't include the test uris
        let ratings_map = get_train_val_test_liked_uris(DataSize::Tiny3, false);
        let ratings_uris: Vec<&str> = vec![
            ratings_map.get("train_liked").unwrap(),
            ratings_map.get("train_3").unwrap(),
            ratings_map.get("train_disliked").unwrap(),
            ratings_map.get("val_liked").unwrap(),
            ratings_map.get("val_3").unwrap(),
            ratings_map.get("val_disliked").unwrap(),
        ];
        let test_ratings_uris = vec![
            ratings_map.get("test_liked").unwrap().clone(),
        ];

        let movie_db: MovieDb = MovieDb::new(&config.movies_path).unwrap();

        let orchestrator = Orchestrator::new(
            query_uri,
            ranker_uri,
            config.reranker_uri,
            config.query_models_path,
            config.ranker_models_path,
            config.reranker_models_path,
            config.ranker_serving_is_batched,
            &movie_embeddings_uri,
            ratings_uris,
            ranker_n_local_devices,
            persisted_index_path,
            user_db_path,
            config.movies_path,
            config.movie_tiers_path
        ).await.unwrap();

        let ratings_uris: Vec<String> = vec![
            ratings_map.get("train_liked").unwrap().clone(),
            ratings_map.get("train_3").unwrap().clone(),
            ratings_map.get("train_disliked").unwrap().clone(),
            ratings_map.get("val_liked").unwrap().clone(),
            ratings_map.get("val_3").unwrap().clone(),
            ratings_map.get("val_disliked").unwrap().clone(),
        ];

        let ratings_uris_disliked: Vec<String> = vec![
            ratings_map.get("train_disliked").unwrap().clone(),
            ratings_map.get("val_disliked").unwrap().clone(),
        ];

        let (movies_rec_uri, movies_rec_ts_uri) = get_recommended_movies_uris(
            q_ver as i32);
        let query_model_version = Some(VersionChoice::Version(q_ver as i64));

        let query_metadata = orchestrator
            .get_or_fetch_query_metadata(query_model_version)
            .await
            .expect("Error while getting query metadata");

        let num_users: usize = query_metadata.num_catalog_users;
        let recs = build_recommended_movies(num_users, &movies_rec_uri,
            &movies_rec_ts_uri).await;

        Self {
            orchestrator: orchestrator, test_uris: test_ratings_uris, ratings_uris: ratings_uris,
            ratings_uris_disliked: ratings_uris_disliked,
            all_movie_ids : movie_db.get_all_movie_ids(),
            recommended_movies: recs,
            q_ver: q_ver,
            r_ver: r_ver,
            rr_ver: rr_ver
        }
    }
}

// --- TEARDOWN LOGIC ---
impl Drop for TestHarness {
    fn drop(&mut self) {
        println!("[TEARDOWN]");
    }
}

#[cfg(test)]
mod orchestrator_tests {
    use std::sync::Arc;
    use polars::prelude::LazyFrame;
    use rustc_hash::FxHashMap;
    // Bring everything from the outer scope (TestHarness, helper functions, etc.) into the test module
    use super::*;

    //bring the gRPC trait into scope so its methods (.predict) are visible
    use inference_engine::pb::recommender_service_server::RecommenderService;
    use inference_engine::pb::{CandidatesResponse, RankerResponse, RerankerResponse, UsersRequest};
    use tonic::{Request, Response, Status};
    use inference_engine::hard_negative_sampling::{HardNegativeSamplingTransform, SamplingStrategy};
    use inference_engine::tensorflow::serving::model_spec::VersionChoice;
    use inference_engine::user_history::{_testable_build_map_async, UserMapEntry, build_user_history};
    use crate::helper::{get_unique_user_and_first_timestamp, load_and_concat_parquet};

    #[tokio::test(flavor = "multi_thread")]
    async fn test_orchestrator() -> Result<(), Box<dyn std::error::Error>>{
        // Setup runs here
        let harness = TestHarness::new().await;

        let _ = small(&harness).await;
        let _ = larger(&harness).await;

        Ok(())

        // Teardown automatically runs here when `_harness` goes out of scope at the end of the test function
    }

    async fn larger(harness: &TestHarness) -> Result<(), Box<dyn std::error::Error>>{
        //predict
        //approx_nearest_neighbors
        // ranks_only

        let q_ver = harness.q_ver;
        let r_ver = harness.r_ver;
        let rr_ver = harness.rr_ver;

        let query_model_version = Some(VersionChoice::Version(q_ver));
        let ranker_model_version = Some(VersionChoice::Version(r_ver));
        let reranker_model_version = Some(VersionChoice::Version(rr_ver));

        let ranker_metadata =
            harness.orchestrator.get_or_fetch_ranker_metadata(ranker_model_version.clone())
                .await.expect("error fetching ranker metadata");
        let num_candidates = ranker_metadata.num_candidates;

        let borrowed_vec: Vec<&str> = harness.test_uris.iter().map(|s| s.as_str()).collect();
        let pos_test_df: LazyFrame = load_and_concat_parquet(&borrowed_vec).expect("error reading test ratings into df");

        let (user_ids, timestamps) = get_unique_user_and_first_timestamp(
            pos_test_df.clone()
        ).expect("error getting unique user and first timestamp");

        let n_users = user_ids.len();

        let tonic_request: Request<UsersRequest>  =
            harness.orchestrator.get_users_request(&user_ids, &timestamps,
                Some(q_ver), Some(r_ver), Some(rr_ver),
                Some(ranker_metadata.num_candidates as u32), None, None
            ).await?;
        let mut users_request : UsersRequest = tonic_request.into_inner();

        // ===========  predict ====================
        let predict_req = tonic::Request::new(users_request.clone());
        let results: Result<Response<RankerResponse>, tonic::Status> =
            harness.orchestrator.predict_rank(predict_req).await;
        assert!(results.is_ok(), "Prediction failed: {:?}", results.err());
        let ranker_response = results.unwrap().into_inner();

        let _k = ranker_response.cand_reprs.len()/ranker_response.user_reprs.len();
        let _n_users = ranker_response.scores.len()/_k;

        assert_eq!(_k, ranker_metadata.top_k);
        assert_eq!(_n_users, n_users);
        assert_eq!(ranker_response.scores.len(), n_users * ranker_metadata.top_k);
        assert_eq!(ranker_response.movie_ids.len(), n_users * ranker_metadata.top_k);

        let tonic_request: Request<UsersRequest>  =
            harness.orchestrator.get_users_request(&user_ids, &timestamps,
               Some(q_ver), Some(r_ver), Some(rr_ver),
                None, None, None
            ).await?;
        let mut users_request : UsersRequest = tonic_request.into_inner();
        users_request.k = Some(num_candidates as u32); // returns num_candidates to be further scored by the ranker

        let results = harness.orchestrator
            ._approx_nearest_neighbors(&users_request).await;
        assert!(results.is_ok(), "Neighbor neighbors failed: {:?}", results.is_err());
        let ann_res : CandidatesResponse = results.unwrap().into_inner();

        assert_eq!(ann_res.user_ids.len(), n_users);
        assert_eq!(ann_res.candidate_ids.len(), n_users * num_candidates);

        let reranker_metadata =
            harness.orchestrator.get_or_fetch_reranker_metadata(Some(rr_ver))
                .await.expect("error fetching reranker metadata");

        let reranker_response : RerankerResponse = harness.orchestrator._rerank_slices(
            &user_ids, &timestamps,
            &ann_res.user_embeddings,
            &ann_res.candidate_ids,
            None, None,
            Some(r_ver),
            Some(rr_ver),
        ).await?;

        assert_eq!(reranker_response.movie_ids.len(), n_users * reranker_metadata.eval_top_k);
        assert_eq!(reranker_response.scores.len(), n_users * reranker_metadata.eval_top_k);
        assert_eq!(reranker_response.reranked_indicators.len(), n_users);

        let reranker_response : RerankerResponse = harness.orchestrator._make_reranker_request_single_batch(
            &user_ids, &timestamps,
            &ranker_response.movie_ids,
            &ranker_response.scores,
            &ranker_response.user_reprs,
            &ranker_response.cand_reprs,
            ranker_metadata.top_k,
            Some(reranker_metadata.eval_top_k),
            Some(rr_ver)
        ).await?.into_inner();

        assert_eq!(reranker_response.movie_ids.len(), n_users * reranker_metadata.eval_top_k);
        assert_eq!(reranker_response.scores.len(), n_users * reranker_metadata.eval_top_k);
        assert_eq!(reranker_response.reranked_indicators.len(), n_users);

        let uris_disliked : Vec<&str> = harness.ratings_uris_disliked.iter().map(String::as_str).collect();
        // ======= test the methods assoc with hard negative sampling =======
        let user_history_disliked = build_user_history(
            &uris_disliked, 2048).await;

        let hard_negative_sampling = HardNegativeSamplingTransform::new(
            harness.orchestrator._get_user_history(),
            Arc::from(user_history_disliked),
            harness.all_movie_ids.clone(),
            harness.recommended_movies.clone(),
            num_candidates,
            // MixedHard builds the Type 1-4 hard-negative pool before Stage-2 selects the
            // highest-scoring (hardest) negatives; WorstRecommended would pick easy negatives.
            SamplingStrategy::MixedHard,
        )?;

        use rand::RngExt;
        let mut rng = rand::rng();
        let query_movie_ids: Vec<i32> = (0..n_users)
            .map(|_| rng.random_range(6041..=9923))
            .collect();

        let candidates_resp = harness.orchestrator._hard_negative_candidates(
            &users_request,
            &query_movie_ids,
            &hard_negative_sampling,
            0).await?.into_inner();
        assert_eq!(candidates_resp.user_ids.len(), n_users);
        assert_eq!(candidates_resp.candidate_ids.len(), n_users * num_candidates);


        let ranker_response = harness.orchestrator._negatives_diagnostic(
            &users_request,
            &query_movie_ids,
            &hard_negative_sampling,
            0
        ).await?.into_inner();

        let _k = ranker_response.cand_reprs.len()/ranker_response.user_reprs.len();
        let _n_users = ranker_response.scores.len()/_k;

        assert_eq!(_k, ranker_metadata.top_k);
        assert_eq!(_n_users, n_users);
        assert_eq!(ranker_response.scores.len(), n_users * ranker_metadata.top_k);
        assert_eq!(ranker_response.movie_ids.len(), n_users * ranker_metadata.top_k);

        Ok(())
    }

    async fn small(harness: &TestHarness) -> Result<(), Box<dyn std::error::Error>>{

        // ===================================
        //   1 test user
        // ==================================
        let n_users : usize = 2;
        let temp_vec: Vec<&str> = harness.test_uris.iter().map(|s| s.as_str()).collect();
        let slice: &[&str] = &temp_vec;
        let user_ids = get_most_frequent_users(slice, n_users).unwrap();
        let tmp_timestamps : Vec<i64> = vec![2524608000; n_users]; // for year 2050

        let q_ver = harness.q_ver;
        let r_ver = harness.r_ver;
        let rr_ver = harness.rr_ver;

        let query_model_version = Some(VersionChoice::Version(q_ver));
        let ranker_model_version = Some(VersionChoice::Version(r_ver));
        let reranker_model_version = Some(VersionChoice::Version(rr_ver));

        let ranker_metadata =
            harness.orchestrator.get_or_fetch_ranker_metadata(ranker_model_version.clone())
                .await.expect("error fetching ranker metadata");

        let users_req: UsersRequest = harness.orchestrator.get_users_request(
            &user_ids, &tmp_timestamps, Some(q_ver), Some(r_ver), Some(rr_ver),
            None, None, None)
            .await?.into_inner();

        let temp_vec: Vec<&str> = harness.ratings_uris.iter().map(|s| s.as_str()).collect();
        let slice: &[&str] = &temp_vec;
        let user_history_map : (FxHashMap<i32, UserMapEntry>, usize) =_testable_build_map_async(slice).await;
        let mut user_histories = Vec::with_capacity(user_ids.len());
        user_histories.extend(
            user_ids.iter()
                .filter_map(|id| user_history_map.0.get(id))
                .cloned() // Omit .cloned() if you want a Vec<&UserMapEntry> instead
        );

        let mid_points: Vec<usize> = user_histories.iter()
            .map(|mapentry| mapentry.timestamps.len()/2).collect();

        let mock_single_request = UsersRequest {
            user_ids: vec![user_ids[0]],
            genders: vec![users_req.genders[0].to_string()],
            occupations: vec![users_req.occupations[0]],
            ages: vec![users_req.ages[0]],
            timestamps: vec![user_histories[0].timestamps[mid_points[0]]],
            n_users: 1,
            k : None,
            query_model_version: Some(q_ver),
            ranker_model_version: Some(r_ver),
            reranker_model_version: Some(rr_ver),
            ranker_top_k: None, // will use the metadata value
            reranker_top_k: None // will use the metadata value
        };

        let tonic_req = tonic::Request::new(mock_single_request.clone());

        // Call .predict() directly on _harness.orchestrator (DO NOT move it out with `let orchestrator = ...`)
        let results: Result<Response<RankerResponse>, tonic::Status> =
            harness.orchestrator.predict_rank(tonic_req).await;

        assert!(results.is_ok(), "Prediction failed: {:?}", results.err());
        let ranker_resp = results.unwrap().into_inner();

        let n_users = mock_single_request.user_ids.len();

        assert_eq!(n_users, 1);
        assert_eq!(ranker_resp.movie_ids.len(), n_users * ranker_metadata.top_k);
        assert_eq!(ranker_resp.scores.len(), n_users * ranker_metadata.top_k);
        assert_eq!(ranker_resp.user_reprs.len(), n_users * ranker_metadata.out_features);
        assert_eq!(ranker_resp.cand_reprs.len(), n_users * ranker_metadata.top_k * ranker_metadata.out_features);

        // ================================
        let mock_batch_request = UsersRequest {
            user_ids: user_ids.clone(),
            genders: vec![users_req.genders[0].to_string(), users_req.genders[1].to_string()],
            occupations: vec![users_req.occupations[0], users_req.occupations[1]],
            ages: vec![users_req.ages[0], users_req.ages[1]],
            timestamps: vec![user_histories[0].timestamps[mid_points[0]], user_histories[1].timestamps[mid_points[1]]],
            n_users: 2,
            k : Some(ranker_metadata.num_candidates as u32), // ranker model strictly requires num_candidates
            query_model_version: Some(q_ver),
            ranker_model_version: Some(r_ver),
            reranker_model_version: Some(rr_ver),
            ranker_top_k: None, // will use the metadata value
            reranker_top_k: None // will use the metadata value
        };

        let tonic_req = tonic::Request::new(mock_batch_request.clone());

        // Call .predict() directly on _harness.orchestrator (DO NOT move it out with `let orchestrator = ...`)
        let results: Result<Response<RankerResponse>, tonic::Status> =
            harness.orchestrator.predict_rank(tonic_req).await;

        assert!(results.is_ok(), "Prediction failed: {:?}", results.err());
        let ranker_response = results.unwrap().into_inner();

        let n_users = mock_batch_request.user_ids.len();
        let _k = ranker_response.cand_reprs.len()/ranker_response.user_reprs.len();
        let _n_users = ranker_response.scores.len()/_k;

        assert_eq!(_k, ranker_metadata.top_k);
        assert_eq!(_n_users, n_users);
        assert_eq!(ranker_metadata.top_k, _k);
        assert_eq!(mock_batch_request.user_ids.len(), n_users);
        assert_eq!(ranker_response.scores.len(), n_users * ranker_metadata.top_k);
        assert_eq!(ranker_response.movie_ids.len(), n_users * ranker_metadata.top_k);
        assert_eq!(ranker_response.user_reprs.len(), n_users * ranker_metadata.out_features);
        assert_eq!(ranker_response.cand_reprs.len(), n_users * ranker_metadata.top_k * ranker_metadata.out_features);

        println!("Got {} recommendations!", ranker_response.movie_ids.len());
        for i in 0..ranker_response.movie_ids.len() {
            println!("{} {}", ranker_response.movie_ids[i], ranker_response.scores[i]);
        }

        Ok(())

        // Teardown automatically runs here when `_harness` goes out of scope at the end of the test function
    }
}