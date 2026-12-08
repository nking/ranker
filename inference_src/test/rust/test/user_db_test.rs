#[cfg(test)]
mod user_db_tests {

    mod helper {
        // Tell Rust to literally include the code from helper.rs here
        include!("helper.rs");
    }

    use std::sync::Arc;
    use inference_engine::app_config::AppConfig;
    use inference_engine::ranker_model_metadata::RankerModelMetadata;
    use inference_engine::reranker_model_metadata::RerankerModelMetadata;
    use inference_engine::user_db::{UserDb};
    use inference_engine::util;

    #[tokio::test]
    pub async fn test_user_db_load() {

        let config_path = "./config/default.json";
        let config = AppConfig::load_from_file(config_path).unwrap();
        let user_db_path = config.user_db_path;

        let user_db : UserDb = UserDb::new(user_db_path).unwrap();

        let q_ver = 1;
        let r_ver = 1;
        let rr_ver = 1;

        //  "ranker_metadata_uri": "../../../src/test/resources/model_repositories/saved_model_formats/cross-encoder/graph-ranker/1/assets.extra/metadata_batch.json"
        let filename = if config.ranker_serving_is_batched {
            "metadata_batch.json"
        } else {
            "metadata_single.json"
        };
        let ranker_metadata_uri = format!(
            "{}/{}/assets.extra/{}",
            config.ranker_models_path.trim_end_matches('/'), r_ver, filename);

        let ranker_metadata = RankerModelMetadata::load_from_file(&ranker_metadata_uri)
            .expect("Error while loading ranker metadata");

        let (hyperparam_uri, model_config_uri) =
            util::resolve_triton_metadata_uris(&*config.reranker_models_path, rr_ver);
        let reranker_metadata
            = Arc::new(RerankerModelMetadata::load_from_files(&hyperparam_uri, &model_config_uri)
            .expect("Errro while loading reranker model metadata"));


        //UserID::Gender::Age::Occupation::Zip-code
        //1::F::1::10::48067
        let user_ids = vec![1];
        let timestamps = vec![978300719];
        let user_req_opt = user_db.get_request(&user_ids, &timestamps,
            Some(q_ver), Some(r_ver), Some(rr_ver),
            Some(ranker_metadata.num_candidates as u32),
            Some(ranker_metadata.top_k as u32),
            Some(reranker_metadata.eval_top_k as u32));
        assert!(user_req_opt.is_some(), "User ID {} should exist in database", user_ids[0]);
        let tonic_req = user_req_opt.unwrap();

        // Extract the inner UserRequest from tonic::Request using .get_ref()
        let user_req = tonic_req.get_ref();
        assert_eq!(user_req.user_ids[0], user_ids[0]);
        assert_eq!(user_req.genders[0], "F");
        assert_eq!(user_req.ages[0], 1);
        assert_eq!(user_req.occupations[0], 10);

        //6040::M::25::6::11106
        let user_ids = vec![6040];
        let timestamps = vec![956716207];
        let user_req_opt = user_db.get_request(&user_ids, &timestamps,
            Some(q_ver), Some(r_ver), Some(rr_ver),
            Some(ranker_metadata.num_candidates as u32),
            Some(ranker_metadata.top_k as u32),
            Some(reranker_metadata.eval_top_k as u32));
        assert!(user_req_opt.is_some(), "User ID {} should exist in database", user_ids[0]);
        let tonic_req = user_req_opt.unwrap();

        // Extract the inner UserRequest from tonic::Request using .get_ref()
        let user_req = tonic_req.get_ref();
        assert_eq!(user_req.user_ids[0], user_ids[0]);
        assert_eq!(user_req.genders[0], "M");
        assert_eq!(user_req.ages[0], 25);
        assert_eq!(user_req.occupations[0], 6);

        let user_ids = vec![1, 6040];
        let timestamps = vec![978300719, 956716207];
        let batch_user_req_opt = user_db.get_request(&user_ids, &timestamps,
            Some(q_ver), Some(r_ver), Some(rr_ver),
            Some(ranker_metadata.num_candidates as u32),
            Some(ranker_metadata.top_k as u32),
            Some(reranker_metadata.eval_top_k as u32));
        assert!(batch_user_req_opt.is_some(), "User IDs {:?} should exist in database", user_ids.clone());
        let tonic_req = batch_user_req_opt.unwrap();
        let user_req = tonic_req.get_ref();
        assert_eq!(user_req.n_users as usize, user_ids.len());
        assert_eq!(user_req.timestamps.len(), timestamps.len());
        for i in 0..user_ids.len() {
            if i == 0 {
                assert_eq!(user_req.user_ids[i], 1);
                assert_eq!(user_req.genders[i].clone(), "F");
                assert_eq!(user_req.ages[i], 1);
                assert_eq!(user_req.occupations[i], 10);
            } else {
                assert_eq!(user_req.user_ids[i], 6040);
                assert_eq!(user_req.genders[i].clone(), "M");
                assert_eq!(user_req.ages[i], 25);
                assert_eq!(user_req.occupations[i], 6);
            }
        }

    }

}