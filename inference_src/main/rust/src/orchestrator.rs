use std::cmp::min;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arc_swap::{ArcSwap, Guard};
use reranker_prompt::reranker_prompt_formatter::{FormattedBatch, RerankerPromptFormatter};
use tonic::{Request, Response, Status};
use usearch::ffi::Matches;

use crate::embeddings_ann::Searcher;
use crate::hard_negative_sampling::HardNegativeSamplingTransform;
use crate::model_client::{
    QueryModelClient, RankerModelClient, RerankerBundle, RerankerModelClient,
};
use crate::pb::recommender_service_server::RecommenderService;
use crate::pb::{
    CandidatesResponse, RankOnlyRequest, RankedMovies, RankedMoviesAndRepr, RerankRequest,
    RerankResponse, UsersRankOnlyRequest, UsersRequest,
};
use crate::query_model_metadata::QueryModelMetadata;
use crate::ranker_graph_builder::{build_enriched_padded_supergraph, JraphGraph};
use crate::ranker_model_metadata::RankerModelMetadata;
use crate::reranker_model_metadata::RerankerModelMetadata;
use crate::tensorflow::serving::model_spec::VersionChoice;
use crate::user_db::UserDb;
use crate::user_history::{build_user_history, UserHistory};
use crate::util::{
    get_pos_and_top_k_neg_desc_diagnostic, get_top_k_desc_diagnostic, get_top_k_desc_scores,
};

// The number of local_devices attached to the ranker TFS (e.g., 2 for Kaggle T4x2 GPUs).
// `max_history` and `num_candidates` are hyperparameters of the ranker model.
#[derive(Debug)]
pub struct Orchestrator {
    query_model: QueryModelClient,
    ranker_model: RankerModelClient,
    reranker_model: RerankerModelClient,

    searcher: ArcSwap<Searcher>,     // updatable
    user_history: Arc<UserHistory>,  // can be made updatable in future
    user_db: UserDb,
    #[allow(dead_code)]
    ranker_n_local_devices: usize,
    persisted_index_path: PathBuf,
}

impl Orchestrator {
    /// Initializes gRPC clients for the Query, Graph-Ranker, and Qwen-Reranker models,
    /// loads the ANN movie index, user interaction history, and user feature DB.
    #[allow(clippy::too_many_arguments)]
    pub async fn new(
        query_uri: String,
        ranker_uri: String,
        reranker_uri: String,
        query_models_path: String,
        ranker_models_path: String,
        reranker_models_path: String,
        ranker_serving_is_batched: bool,
        movie_embeddings_uri: &str,
        ratings_uris: Vec<&str>,
        ranker_n_local_devices: usize,
        persisted_index_path: impl AsRef<Path>,
        user_db_path: impl AsRef<Path>,
        movie_db_path: impl AsRef<Path>,
        movie_tiers_path: impl AsRef<Path>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let query_client = QueryModelClient::new(query_uri, query_models_path).await;

        let ranker_client =
            RankerModelClient::new(ranker_uri, ranker_models_path, ranker_serving_is_batched).await;

        let reranker_client = RerankerModelClient::new(
            reranker_uri,
            reranker_models_path,
            movie_db_path,
            movie_tiers_path,
        )
        .await;

        // ANN retrieves `ranker_metadata.num_candidates`, which the ranker scores and trims to `top_k`
        let ranker_ver = ranker_client.get_latest_model_version().await?;
        let ranker_metadata = ranker_client
            .get_or_fetch_metadata(Some(VersionChoice::Version(ranker_ver)))
            .await?;

        let initial_searcher = Searcher::new(
            movie_embeddings_uri,
            ranker_metadata.num_candidates,
            &persisted_index_path,
        )?;

        let user_history: UserHistory = build_user_history(&ratings_uris, 2048).await;
        let user_db: UserDb =
            UserDb::new(user_db_path).expect("Failed to initialize UserDb from binary path");

        Ok(Self {
            query_model: query_client,
            ranker_model: ranker_client,
            reranker_model: reranker_client,

            searcher: ArcSwap::from_pointee(initial_searcher),
            user_history: Arc::new(user_history),
            user_db,
            ranker_n_local_devices,
            persisted_index_path: persisted_index_path.as_ref().to_path_buf(),
        })
    }

    pub fn get_query_models_path(&self) -> &str {
        self.query_model.get_models_path()
    }

    /// Queries TensorFlow Serving and Triton for the latest available Query, Ranker, and
    /// Reranker model versions and atomically updates the cached version numbers.
    /// Returns `(latest_query_version, latest_ranker_version, latest_reranker_version)`.
    pub async fn update_latest_model_versions(
        &self,
    ) -> Result<(i64, i64, i64), Box<dyn std::error::Error + Send + Sync>> {
        // TODO: consider invoking these concurrently with failover handling.
        let query_ver = self.query_model.update_latest_model_version().await?;
        let ranker_ver = self.ranker_model.update_latest_model_version().await?;
        let reranker_ver = self.reranker_model.update_latest_model_version().await?;

        Ok((query_ver, ranker_ver, reranker_ver))
    }

    #[inline]
    pub async fn get_query_model_latest_version(&self) -> i64 {
        self.query_model
            .get_latest_model_version()
            .await
            .expect("Error getting latest query model version")
    }

    #[inline]
    pub async fn get_ranker_model_latest_version(&self) -> i64 {
        self.ranker_model
            .get_latest_model_version()
            .await
            .expect("Error getting latest ranker model version")
    }

    #[inline]
    pub async fn get_reranker_model_latest_version(&self) -> i64 {
        self.reranker_model
            .get_latest_model_version()
            .await
            .expect("Error getting latest reranker model version")
    }

    pub async fn get_or_fetch_query_metadata(
        &self,
        query_model_version_choice: Option<VersionChoice>,
    ) -> Result<Arc<QueryModelMetadata>, Box<dyn std::error::Error + Send + Sync>> {
        self.query_model
            .get_or_fetch_metadata(query_model_version_choice)
            .await
    }

    pub async fn get_or_fetch_ranker_metadata(
        &self,
        ranker_model_version_choice: Option<VersionChoice>,
    ) -> Result<Arc<RankerModelMetadata>, Box<dyn std::error::Error + Send + Sync>> {
        self.ranker_model
            .get_or_fetch_metadata(ranker_model_version_choice)
            .await
    }

    pub async fn get_or_fetch_reranker_metadata(
        &self,
        reranker_model_version_choice: Option<i64>,
    ) -> Result<Arc<RerankerModelMetadata>, Box<dyn std::error::Error + Send + Sync>> {
        self.reranker_model
            .get_or_fetch_metadata(reranker_model_version_choice)
            .await
    }

    pub async fn get_or_fetch_reranker_prompt_formatter(
        &self,
        reranker_model_version_choice: Option<i64>,
    ) -> Result<Arc<RerankerPromptFormatter>, Box<dyn std::error::Error + Send + Sync>> {
        self.reranker_model
            .get_or_fetch_prompt_formatter(reranker_model_version_choice)
            .await
    }

    pub async fn get_or_fetch_reranker_bundle(
        &self,
        reranker_model_version_choice: Option<i64>,
    ) -> Result<Arc<RerankerBundle>, Box<dyn std::error::Error + Send + Sync>> {
        self.reranker_model
            .get_or_fetch_bundle(reranker_model_version_choice)
            .await
    }

    pub async fn reload_embeddings(
        &self,
        movie_embeddings_uri: &str,
        num_candidates: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let uri_owned: String = movie_embeddings_uri.to_string();
        let path = self.persisted_index_path.to_owned();
        // CPU-bound: offload usearch index rebuild to tokio's blocking thread pool
        // so async gRPC workers are not starved.
        let new_searcher = tokio::task::spawn_blocking(move || {
            Searcher::new(uri_owned.as_str(), num_candidates, &path).map_err(|e| e.to_string())
        })
        .await??;

        // Atomic swap: requests starting after this line use the new index,
        // while in-flight requests finish safely on the previous Arc.
        self.searcher.store(Arc::new(new_searcher));

        Ok(())
    }

    pub async fn get_users_request(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        query_model_version_choice: Option<VersionChoice>,
        ranker_model_version_choice: Option<VersionChoice>,
        reranker_model_version_choice: Option<VersionChoice>,
    ) -> Result<Request<UsersRequest>, Status> {
        let user_req_opt: Option<Request<UsersRequest>> = self.user_db.get_request(
            user_ids,
            timestamps,
            query_model_version_choice,
            ranker_model_version_choice,
            reranker_model_version_choice,
        );
        user_req_opt
            .ok_or_else(|| Status::not_found("The requested user record could not be found"))
    }

    pub fn get_users_rank_only_request(
        &self,
        users_req: &UsersRequest,
        candidate_ids: &[i32],
        query_model_version_choice: Option<VersionChoice>,
        ranker_model_version_choice: Option<VersionChoice>,
    ) -> UsersRankOnlyRequest {
        let ranker_version_num: Option<i64> = match ranker_model_version_choice {
            Some(VersionChoice::Version(v)) => Some(v),
            _ => None,
        };
        let query_version_num: Option<i64> = match query_model_version_choice {
            Some(VersionChoice::Version(v)) => Some(v),
            _ => None,
        };

        UsersRankOnlyRequest {
            user_ids: users_req.user_ids.clone(),
            timestamps: users_req.timestamps.clone(),
            candidate_ids: candidate_ids.to_vec(),
            query_model_version: query_version_num,
            ranker_model_version: ranker_version_num,
            reranker_model_version: None,
        }
    }

    pub async fn get_ranker_batch_size(
        &self,
        ranker_model_version_choice: Option<VersionChoice>,
    ) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice)
            .await?;
        Ok(ranker_metadata.batch_size)
    }

    pub async fn _make_ranker_request(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        candidate_ids: &[i32],
        ranker_model_version_choice: Option<VersionChoice>,
    ) -> Result<RankedMovies, Status> {
        let searcher = self.searcher.load();

        self._make_ranker_request_impl(
            user_ids,
            timestamps,
            user_embeddings,
            candidate_ids,
            &searcher,
            &self.user_history,
            ranker_model_version_choice,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn _make_ranker_request_impl(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        candidate_ids: &[i32],
        searcher: &Searcher,
        user_history: &UserHistory,
        ranker_model_version_choice: Option<VersionChoice>,
    ) -> Result<RankedMovies, Status> {
        let n_users = user_ids.len();

        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        if n_users > ranker_metadata.batch_size {
            return Err(Status::invalid_argument(format!(
                "n_users {} must be <= batch_size {}",
                n_users, ranker_metadata.batch_size
            )));
        }

        let labels: Vec<i32> = vec![1; candidate_ids.len()];

        let padded_super_graph_arrays: JraphGraph = build_enriched_padded_supergraph(
            ranker_metadata.batch_size,
            user_ids,
            timestamps,
            candidate_ids,
            &labels,
            user_history,
            ranker_metadata.max_history,
            searcher.get_embed_len(),
            searcher.get_movies_embedding_catalog_ref(),
            searcher.get_offset_to_id(),
            user_embeddings,
            self.ranker_n_local_devices,
        );

        let final_response = self
            .ranker_model
            .get_candidate_ranks(
                padded_super_graph_arrays,
                searcher.get_embed_len(),
                ranker_model_version_choice,
            )
            .await;

        match final_response {
            Ok(mut ranks) => {
                ranks.truncate(candidate_ids.len());

                Ok(RankedMovies {
                    user_ids: user_ids.to_vec(),
                    movie_ids: candidate_ids.to_vec(),
                    scores: ranks,
                    k: ranker_metadata.num_candidates as u32,
                })
            }
            Err(e) => Err(Status::internal(format!("ranking request failed: {}", e))),
        }
    }

    /// Runs the Stage-2 GATv2 ranker diagnostic signature for up to `ranker_metadata.batch_size` users.
    ///
    /// Returned shapes (unsorted over all `num_candidates`):
    /// - `scores`: `(n_users * num_candidates)`
    /// - `user_reprs`: `(n_users * out_features)`
    /// - `cand_reprs`: `(n_users * num_candidates * out_features)`
    pub async fn _make_ranker_diagnostic_request(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        candidate_ids: &[i32],
        ranker_model_version_choice: Option<VersionChoice>,
    ) -> Result<RankedMoviesAndRepr, Status> {
        let n_users = user_ids.len();

        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        if n_users > ranker_metadata.batch_size {
            return Err(Status::invalid_argument(format!(
                "n_users {} must be <= batch_size {}",
                n_users, ranker_metadata.batch_size
            )));
        }

        let searcher = self.searcher.load();
        let labels: Vec<i32> = vec![1; candidate_ids.len()];

        let padded_super_graph_arrays: JraphGraph = build_enriched_padded_supergraph(
            ranker_metadata.batch_size,
            user_ids,
            timestamps,
            candidate_ids,
            &labels,
            &self.user_history,
            ranker_metadata.max_history,
            searcher.get_embed_len(),
            searcher.get_movies_embedding_catalog_ref(),
            searcher.get_offset_to_id(),
            user_embeddings,
            self.ranker_n_local_devices,
        );

        let final_response = self
            .ranker_model
            .get_candidate_diagnostics(
                padded_super_graph_arrays,
                searcher.get_embed_len(),
                ranker_model_version_choice,
            )
            .await;

        let num_candidates = ranker_metadata.num_candidates;
        let out_features = ranker_metadata.out_features;

        match final_response {
            Ok((mut scores, mut user_reprs, mut cand_reprs)) => {
                scores.truncate(n_users * num_candidates);
                user_reprs.truncate(n_users * out_features);
                cand_reprs.truncate(n_users * num_candidates * out_features);

                Ok(RankedMoviesAndRepr {
                    user_ids: user_ids.to_vec(),
                    timestamps: timestamps.to_vec(),
                    movie_ids: candidate_ids.to_vec(),
                    scores,
                    user_reprs,
                    cand_reprs,
                    k: num_candidates as u32,
                })
            }
            Err(e) => Err(Status::internal(format!(
                "ranking diagnostic request failed: {}",
                e
            ))),
        }
    }

    pub fn _get_movies_embedding_catalog(&self) -> (Vec<f32>, usize) {
        let searcher = self.searcher.load();
        (
            searcher.get_movies_embedding_catalog_ref().clone(),
            searcher.get_offset_to_id(),
        )
    }

    pub fn _get_user_history(&self) -> Arc<UserHistory> {
        Arc::clone(&self.user_history)
    }

    pub fn _get_searcher(&self) -> Guard<Arc<Searcher>> {
        self.searcher.load()
    }

    pub async fn _predict_for_analysis(
        &self,
        user_reqs: UsersRequest,
        ann_res: CandidatesResponse,
        searcher: &Searcher,
        user_history: &UserHistory,
    ) -> Result<Response<RankedMovies>, Status> {
        let user_ids = ann_res.user_ids;
        let user_embeddings = ann_res.user_embeddings;
        let ann_movie_ids = ann_res.candidate_ids;

        let ranker_model_version_choice: Option<VersionChoice> =
            user_reqs.ranker_model_version.map(VersionChoice::Version);

        let mut ranked_movies = self
            ._make_ranker_request_impl(
                &user_ids,
                &user_reqs.timestamps,
                &user_embeddings,
                &ann_movie_ids,
                searcher,
                user_history,
                ranker_model_version_choice.clone(),
            )
            .await?;

        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice)
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let num_candidates = ranker_metadata.num_candidates;

        let (top_movie_ids, top_scores) = get_top_k_desc_scores(
            &mut ranked_movies.movie_ids,
            &mut ranked_movies.scores,
            num_candidates,
            ranker_metadata.top_k,
        );

        Ok(Response::new(RankedMovies {
            user_ids,
            movie_ids: top_movie_ids,
            scores: top_scores,
            k: ranker_metadata.top_k as u32,
        }))
    }

    async fn _predict(&self, req: Request<UsersRequest>) -> Result<Response<RankedMovies>, Status> {
        let user_reqs = req.into_inner();

        let ann_res: CandidatesResponse = self
            ._approx_nearest_neighbors(Request::new(user_reqs.clone()))
            .await?
            .into_inner();

        let user_ids = ann_res.user_ids;
        let user_embeddings = ann_res.user_embeddings;
        let ann_movie_ids = ann_res.candidate_ids;

        let ranker_model_version_choice: Option<VersionChoice> =
            user_reqs.ranker_model_version.map(VersionChoice::Version);

        let mut ranked_movies = self
            ._make_ranker_request(
                &user_ids,
                &user_reqs.timestamps,
                &user_embeddings,
                &ann_movie_ids,
                ranker_model_version_choice.clone(),
            )
            .await?;

        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice)
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let num_candidates = ranker_metadata.num_candidates;

        let (top_movie_ids, top_scores) = get_top_k_desc_scores(
            &mut ranked_movies.movie_ids,
            &mut ranked_movies.scores,
            num_candidates,
            ranker_metadata.top_k,
        );

        Ok(Response::new(RankedMovies {
            user_ids,
            movie_ids: top_movie_ids,
            scores: top_scores,
            k: ranker_metadata.top_k as u32,
        }))
    }

    /// Returns user/candidate representations and top-`k` movies sorted descending by Stage-2 score.
    async fn _predict_diagnostic(
        &self,
        req: Request<UsersRequest>,
    ) -> Result<Response<RankedMoviesAndRepr>, Status> {
        let user_reqs = req.into_inner();

        let ann_res: CandidatesResponse = self
            ._approx_nearest_neighbors(Request::new(user_reqs.clone()))
            .await?
            .into_inner();

        let user_ids = ann_res.user_ids;
        let user_embeddings = ann_res.user_embeddings;
        let ann_movie_ids = ann_res.candidate_ids;

        let ranker_model_version_choice: Option<VersionChoice> =
            user_reqs.ranker_model_version.map(VersionChoice::Version);

        let mut ranked_movies_and_reprs = self
            ._make_ranker_diagnostic_request(
                &user_ids,
                &user_reqs.timestamps,
                &user_embeddings,
                &ann_movie_ids,
                ranker_model_version_choice.clone(),
            )
            .await?;

        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice)
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let num_candidates = ranker_metadata.num_candidates;
        let out_features = ranker_metadata.out_features;
        let n_users = user_ids.len();

        debug_assert_eq!(ranked_movies_and_reprs.movie_ids.len(), n_users * num_candidates);
        debug_assert_eq!(ranked_movies_and_reprs.scores.len(), n_users * num_candidates);
        debug_assert_eq!(
            ranked_movies_and_reprs.cand_reprs.len(),
            n_users * num_candidates * out_features
        );
        debug_assert_eq!(ranked_movies_and_reprs.user_reprs.len(), n_users * out_features);

        let (top_movie_ids, top_scores, top_cand_repr) = get_top_k_desc_diagnostic(
            n_users,
            &mut ranked_movies_and_reprs.movie_ids,
            &mut ranked_movies_and_reprs.scores,
            &mut ranked_movies_and_reprs.cand_reprs,
            num_candidates,
            ranker_metadata.top_k,
            out_features,
        );

        debug_assert_eq!(user_ids.len(), n_users);
        debug_assert_eq!(top_movie_ids.len(), ranker_metadata.top_k * n_users);
        debug_assert_eq!(top_scores.len(), ranker_metadata.top_k * n_users);
        debug_assert_eq!(
            top_cand_repr.len(),
            ranker_metadata.top_k * n_users * out_features
        );
        debug_assert_eq!(ranked_movies_and_reprs.user_reprs.len(), n_users * out_features);

        Ok(Response::new(RankedMoviesAndRepr {
            user_ids,
            timestamps: user_reqs.timestamps,
            movie_ids: top_movie_ids,
            scores: top_scores,
            user_reprs: ranked_movies_and_reprs.user_reprs,
            cand_reprs: top_cand_repr,
            k: ranker_metadata.top_k as u32,
        }))
    }

    /// Generates hard-negative candidate lists for each user, scores them with the Stage-2 ranker,
    /// and retains the positive (slot 0) plus the top `top_k - 1` hardest negatives for building
    /// reranker training Parquets.
    pub async fn _negatives_diagnostic(
        &self,
        req: Request<UsersRequest>,
        query_movie_ids: &[i32],
        hard_negative_sampling: &HardNegativeSamplingTransform,
        seed: u64,
    ) -> Result<Response<RankedMoviesAndRepr>, Status> {
        let user_reqs = req.into_inner();
        let n_users = user_reqs.user_ids.len();

        if query_movie_ids.len() != n_users {
            return Err(Status::invalid_argument(
                "query_movie_ids.len() must match the number of queries in req",
            ));
        }

        let ranker_model_version_choice: Option<VersionChoice> =
            user_reqs.ranker_model_version.map(VersionChoice::Version);
        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;
        let ranker_batch_size = ranker_metadata.batch_size;
        let num_candidates = ranker_metadata.num_candidates;
        let out_features = ranker_metadata.out_features;
        let ranker_top_k = ranker_metadata.top_k;

        debug_assert_eq!(num_candidates, hard_negative_sampling.num_candidates());

        let mut final_user_ids: Vec<i32> = Vec::with_capacity(n_users);
        let mut final_timestamps: Vec<i64> = Vec::with_capacity(n_users);
        let mut final_candidate_ids: Vec<i32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_user_reprs: Vec<f32> = Vec::with_capacity(n_users * out_features);
        let mut final_cand_reprs: Vec<f32> =
            Vec::with_capacity(n_users * ranker_top_k * out_features);

        for start in (0..n_users).step_by(ranker_batch_size) {
            let end = (start + ranker_batch_size).min(n_users);
            let n_users_i = end - start;

            let req_i = Request::new(UsersRequest {
                user_ids: user_reqs.user_ids[start..end].to_vec(),
                genders: user_reqs.genders[start..end].to_vec(),
                occupations: user_reqs.occupations[start..end].to_vec(),
                ages: user_reqs.ages[start..end].to_vec(),
                timestamps: user_reqs.timestamps[start..end].to_vec(),
                n_users: n_users_i as u32,
                k: None,
                query_model_version: user_reqs.query_model_version,
                ranker_model_version: user_reqs.ranker_model_version,
                reranker_model_version: user_reqs.reranker_model_version,
            });

            let chunk_movies = &query_movie_ids[start..end];

            let candidates_resp = self
                ._hard_negative_candidates(req_i, chunk_movies, hard_negative_sampling, seed)
                .await?
                .into_inner();

            let ranked_movies_and_reprs = self
                ._make_ranker_diagnostic_request(
                    &user_reqs.user_ids[start..end],
                    &user_reqs.timestamps[start..end],
                    &candidates_resp.user_embeddings,
                    &candidates_resp.candidate_ids,
                    ranker_model_version_choice.clone(),
                )
                .await?;

            debug_assert_eq!(
                ranked_movies_and_reprs.movie_ids.len(),
                n_users_i * num_candidates
            );
            debug_assert_eq!(
                ranked_movies_and_reprs.scores.len(),
                n_users_i * num_candidates
            );
            debug_assert_eq!(
                ranked_movies_and_reprs.cand_reprs.len(),
                n_users_i * num_candidates * out_features
            );
            debug_assert_eq!(
                ranked_movies_and_reprs.user_reprs.len(),
                n_users_i * out_features
            );

            // Keep slot 0 (positive) plus the top `ranker_top_k - 1` highest-scoring hard negatives.
            let (top_movie_ids, top_scores, top_cand_repr) = get_pos_and_top_k_neg_desc_diagnostic(
                n_users_i,
                &ranked_movies_and_reprs.movie_ids,
                &ranked_movies_and_reprs.scores,
                &ranked_movies_and_reprs.cand_reprs,
                num_candidates,
                ranker_top_k,
                out_features,
            );

            debug_assert_eq!(top_movie_ids.len(), ranker_top_k * n_users_i);
            debug_assert_eq!(top_scores.len(), ranker_top_k * n_users_i);
            debug_assert_eq!(top_cand_repr.len(), ranker_top_k * n_users_i * out_features);

            final_user_ids.extend_from_slice(&ranked_movies_and_reprs.user_ids);
            final_timestamps.extend_from_slice(&user_reqs.timestamps[start..end]);
            final_candidate_ids.extend_from_slice(&top_movie_ids);
            final_scores.extend_from_slice(&top_scores);
            final_user_reprs.extend_from_slice(&ranked_movies_and_reprs.user_reprs);
            final_cand_reprs.extend_from_slice(&top_cand_repr);
        }

        Ok(Response::new(RankedMoviesAndRepr {
            user_ids: final_user_ids,
            movie_ids: final_candidate_ids,
            timestamps: final_timestamps,
            scores: final_scores,
            user_reprs: final_user_reprs,
            cand_reprs: final_cand_reprs,
            k: ranker_top_k as u32,
        }))
    }

    /// Returns, for each user, the positive movie (slot 0) followed by `num_candidates - 1`
    /// hard-negative candidates along with query embeddings.
    pub async fn _hard_negative_candidates(
        &self,
        req: Request<UsersRequest>,
        query_movie_ids: &[i32],
        hard_negative_sampling: &HardNegativeSamplingTransform,
        seed: u64,
    ) -> Result<Response<CandidatesResponse>, Status> {
        let user_reqs = req.into_inner();
        let n_users = user_reqs.user_ids.len();

        if query_movie_ids.len() != n_users {
            return Err(Status::invalid_argument(
                "query_movie_ids.len() must match the number of queries in req",
            ));
        }

        let ranker_model_version_choice: Option<VersionChoice> =
            user_reqs.ranker_model_version.map(VersionChoice::Version);
        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice)
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;
        let ranker_batch_size = ranker_metadata.batch_size;
        let num_candidates = ranker_metadata.num_candidates;
        let user_embed_len = ranker_metadata.embed_len;

        debug_assert_eq!(num_candidates, hard_negative_sampling.num_candidates());

        let query_model_version_choice: Option<VersionChoice> =
            user_reqs.query_model_version.map(VersionChoice::Version);
        let user_embeddings: Vec<f32> = self
            .query_model
            .get_users_embeddings(user_reqs.clone(), query_model_version_choice)
            .await
            .map_err(|e| Status::internal(format!("user embedding: {}", e)))?;

        let mut final_user_ids: Vec<i32> = Vec::with_capacity(n_users);
        let mut final_candidate_ids: Vec<i32> = Vec::with_capacity(n_users * num_candidates);
        let mut final_user_embeddings: Vec<f32> = Vec::with_capacity(n_users * user_embed_len);

        for start in (0..n_users).step_by(ranker_batch_size) {
            let end = (start + ranker_batch_size).min(n_users);
            let n_users_i = end - start;

            let chunk_users = &user_reqs.user_ids[start..end];
            let chunk_timestamps = &user_reqs.timestamps[start..end];
            let chunk_movies = &query_movie_ids[start..end];
            let chunk_embeddings = &user_embeddings[start * user_embed_len..end * user_embed_len];

            let sampled_candidates = hard_negative_sampling
                .sample_candidates_with_pos(
                    chunk_users,
                    chunk_movies,
                    chunk_timestamps,
                    seed,
                    false,
                )
                .map_err(|e| {
                    Status::internal(format!("Error creating hard negative samples: {e}"))
                })?;

            debug_assert_eq!(sampled_candidates.candidate_ids.len(), n_users_i);
            debug_assert_eq!(
                sampled_candidates.candidate_ids[0].len(),
                hard_negative_sampling.num_candidates()
            );

            // Positive stays at position 0 followed by hard negatives; downstream reranker shuffles.
            let candidate_ids: Vec<i32> = sampled_candidates
                .candidate_ids
                .iter()
                .flatten()
                .copied()
                .collect();

            final_user_ids.extend_from_slice(chunk_users);
            final_candidate_ids.extend_from_slice(&candidate_ids);
            final_user_embeddings.extend_from_slice(chunk_embeddings);
        }

        Ok(Response::new(CandidatesResponse {
            user_ids: final_user_ids,
            candidate_ids: final_candidate_ids,
            user_embeddings: final_user_embeddings,
        }))
    }

    /// Returns candidate movie IDs and user embeddings from Stage-1 ANN retrieval.
    pub async fn _approx_nearest_neighbors(
        &self,
        req: Request<UsersRequest>,
    ) -> Result<Response<CandidatesResponse>, Status> {
        let searcher = self.searcher.load();
        self._approx_nearest_neighbors_impl(req, None, &self.user_history, &searcher)
            .await
    }

    /// Test/analysis helper allowing custom `UserHistory` and `Searcher` injection.
    pub async fn _get_approx_nearest_neighbors(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        user_history: &UserHistory,
        searcher: &Searcher,
        num_candidates: usize,
    ) -> Result<Response<Vec<i32>>, Status> {
        if user_ids.is_empty() {
            return Ok(Response::new(Vec::new()));
        }

        let n_hists: Vec<usize> =
            user_history.get_history_count_before_timestamp(user_ids, timestamps);
        let max_n_hist: usize = n_hists.iter().copied().max().unwrap_or(0);

        let history: Vec<i32> = if max_n_hist > 0 {
            user_history
                .get_history_before_timestamp(user_ids, timestamps, max_n_hist, true)
                .0
        } else {
            Vec::new()
        };

        let mut final_candidates: Vec<i32> = Vec::with_capacity(user_ids.len() * num_candidates);
        let n_srch = min(num_candidates + max_n_hist, searcher.get_num_catalog_movies());

        let nearest: Vec<Matches> = searcher
            .search(user_embeddings, Some(n_srch))
            .map_err(|e| Status::internal(format!("Vector search failed: {}", e)))?;

        let offset_to_id: i32 = searcher.get_offset_to_id() as i32;
        let pad_value = user_history.pad_value;

        for (i, match_row) in nearest.iter().enumerate() {
            let raw_candidate_ids: Vec<i32> = match_row
                .keys
                .iter()
                .map(|x| *x as i32 + offset_to_id)
                .collect();

            let hist_slice: &[i32] = if max_n_hist > 0 {
                let hist_start = i * max_n_hist;
                &history[hist_start..hist_start + max_n_hist]
            } else {
                &[]
            };

            let watched_set: HashSet<i32> = hist_slice
                .iter()
                .copied()
                .filter(|&id| id != pad_value)
                .collect();

            let mut unwatched: Vec<i32> = raw_candidate_ids
                .iter()
                .copied()
                .filter(|id| !watched_set.contains(id))
                .collect();

            // Backfill with raw ANN hits (excluding already-selected items) if filtering left < num_candidates
            if unwatched.len() < num_candidates {
                let mut seen: HashSet<i32> = unwatched.iter().copied().collect();
                for &id in &raw_candidate_ids {
                    if unwatched.len() >= num_candidates {
                        break;
                    }
                    if seen.insert(id) {
                        unwatched.push(id);
                    }
                }
            }

            unwatched.truncate(num_candidates);
            final_candidates.extend_from_slice(&unwatched);
        }

        Ok(Response::new(final_candidates))
    }

    /// Test/analysis helper allowing custom `UserHistory`, `Searcher`, and optional cold-start `_original_user_ids`.
    pub async fn _approx_nearest_neighbors_impl(
        &self,
        req: Request<UsersRequest>,
        _original_user_ids: Option<&[i32]>,
        user_history: &UserHistory,
        searcher: &Searcher,
    ) -> Result<Response<CandidatesResponse>, Status> {
        let users_req = req.into_inner();
        let n_users = users_req.user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(CandidatesResponse {
                user_ids: Vec::new(),
                user_embeddings: Vec::new(),
                candidate_ids: Vec::new(),
            }));
        }

        let query_model_version_choice: Option<VersionChoice> =
            users_req.query_model_version.map(VersionChoice::Version);
        let ranker_model_version_choice: Option<VersionChoice> =
            users_req.ranker_model_version.map(VersionChoice::Version);

        let user_embeddings: Vec<f32> = self
            .query_model
            .get_users_embeddings(users_req.clone(), query_model_version_choice)
            .await
            .map_err(|e| Status::internal(format!("user embedding: {}", e)))?;

        let user_ids0: &[i32] = match _original_user_ids {
            Some(slice) => {
                if slice.len() != n_users {
                    return Err(Status::invalid_argument(format!(
                        "_original_user_ids length ({}) must match users_req.user_ids length ({})",
                        slice.len(),
                        n_users
                    )));
                }
                slice
            }
            None => &users_req.user_ids,
        };

        let n_hists: Vec<usize> =
            user_history.get_history_count_before_timestamp(user_ids0, &users_req.timestamps);

        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice)
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        // `UsersRequest.k` overrides ANN retrieval size; default is `ranker_metadata.num_candidates`.
        let k: usize = users_req
            .k
            .map(|val| val as usize)
            .unwrap_or(ranker_metadata.num_candidates);

        let max_n_hist: usize = n_hists.iter().copied().max().unwrap_or(0);
        let history: Vec<i32> = if max_n_hist > 0 {
            user_history
                .get_history_before_timestamp(user_ids0, &users_req.timestamps, max_n_hist, true)
                .0
        } else {
            Vec::new()
        };

        let mut final_candidates: Vec<i32> = Vec::with_capacity(n_users * k);
        let n_srch = min(k + max_n_hist, searcher.get_num_catalog_movies());

        let nearest: Vec<Matches> = searcher
            .search(&user_embeddings, Some(n_srch))
            .map_err(|e| Status::internal(format!("Vector search failed: {}", e)))?;

        let offset_to_id: i32 = searcher.get_offset_to_id() as i32;
        let pad_value = user_history.pad_value;

        for (i, match_row) in nearest.iter().enumerate() {
            let raw_candidate_ids: Vec<i32> = match_row
                .keys
                .iter()
                .map(|x| *x as i32 + offset_to_id)
                .collect();

            let hist_slice: &[i32] = if max_n_hist > 0 {
                let hist_start = i * max_n_hist;
                &history[hist_start..hist_start + max_n_hist]
            } else {
                &[]
            };

            let watched_set: HashSet<i32> = hist_slice
                .iter()
                .copied()
                .filter(|&id| id != pad_value)
                .collect();

            let mut unwatched: Vec<i32> = raw_candidate_ids
                .iter()
                .copied()
                .filter(|id| !watched_set.contains(id))
                .collect();

            if unwatched.len() < k {
                let mut seen: HashSet<i32> = unwatched.iter().copied().collect();
                for &id in &raw_candidate_ids {
                    if unwatched.len() >= k {
                        break;
                    }
                    if seen.insert(id) {
                        unwatched.push(id);
                    }
                }
            }

            unwatched.truncate(k);
            final_candidates.extend_from_slice(&unwatched);
        }

        Ok(Response::new(CandidatesResponse {
            user_ids: user_ids0.to_vec(),
            user_embeddings,
            candidate_ids: final_candidates,
        }))
    }

    /// Formats Stage-2 ranked slates into LLM prompts (skipping users without watch history),
    /// runs Stage-3 reranking in micro-batches, and merges reranked (`indicator = 1`) and
    /// cold-start Stage-2 fallback (`indicator = 0`) top-`eval_top_k` results in original user order.
    pub async fn _make_reranker_request(
        &self,
        ranked: RankedMoviesAndRepr,
        reranker_model_version_choice: Option<VersionChoice>,
    ) -> Result<Response<RerankResponse>, Status> {
        let n_users = ranked.user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(RerankResponse {
                movie_ids: Vec::new(),
                scores: Vec::new(),
                reranked_indicators: Vec::new(),
            }));
        }

        let reranker_version_num: i64 = match reranker_model_version_choice {
            Some(VersionChoice::Version(v)) => v,
            _ => self.get_reranker_model_latest_version().await,
        };

        let reranker_bundle = self
            .get_or_fetch_reranker_bundle(Some(reranker_version_num))
            .await
            .map_err(|e| Status::internal(format!("Error while getting reranker bundle: {e}")))?;

        let reranker_metadata = &reranker_bundle.metadata;
        let prompt_formatter = &reranker_bundle.prompt_formatter;

        // `ranked.k` is the candidate stride inside `ranked` (normally `reranker_metadata.num_candidates`).
        let input_k = if ranked.k > 0 {
            ranked.k as usize
        } else {
            reranker_metadata.num_candidates
        };
        let ranker_emb_dim = reranker_metadata.ranker_emb_dim;
        let out_k = reranker_metadata.eval_top_k.min(input_k);

        if ranked.timestamps.len() != n_users
            || ranked.movie_ids.len() != n_users * input_k
            || ranked.scores.len() != n_users * input_k
            || ranked.user_reprs.len() != n_users * ranker_emb_dim
            || ranked.cand_reprs.len() != n_users * input_k * ranker_emb_dim
        {
            return Err(Status::invalid_argument(format!(
                "RankedMoviesAndRepr shape mismatch for n_users={n_users}, k={input_k}, emb_dim={ranker_emb_dim}"
            )));
        }

        // TODO: make LLM micro-batch size configurable via metadata/runtime (e.g., 4 on GPU, 1-2 on CPU).
        let reranker_batch_size = 2usize;

        let user_history = self._get_user_history();
        let pad_movie_ids = vec![user_history.pad_value; reranker_batch_size];

        let mut final_movie_ids: Vec<i32> = Vec::with_capacity(n_users * out_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * out_k);
        // 1 indicator per user (length = n_users); swap to `n_users * out_k` if per-item is desired.
        let mut final_indicators: Vec<i32> = Vec::with_capacity(n_users);

        for start in (0..n_users).step_by(reranker_batch_size) {
            let end = (start + reranker_batch_size).min(n_users);
            let n_users_i = end - start;

            let batch_user_ids = &ranked.user_ids[start..end];
            let batch_timestamps = &ranked.timestamps[start..end];
            let batch_movie_ids = &ranked.movie_ids[start * input_k..end * input_k];
            let batch_scores = &ranked.scores[start * input_k..end * input_k];
            let batch_user_reprs = &ranked.user_reprs[start * ranker_emb_dim..end * ranker_emb_dim];
            let batch_cand_reprs =
                &ranked.cand_reprs[start * input_k * ranker_emb_dim..end * input_k * ranker_emb_dim];

            let (hist_movie_ids, hist_ratings, hist_timestamps) =
                user_history.get_all_history_before_timestamp(
                    batch_user_ids,
                    batch_timestamps,
                    reranker_metadata.max_prompt_history,
                    true,
                );

            // `format_batch_from_padded_i32` skips queries that have no real watch history.
            let formatted_batch: FormattedBatch = prompt_formatter.format_batch_from_padded_i32(
                batch_user_ids,
                &pad_movie_ids[..n_users_i],
                batch_timestamps,
                &hist_movie_ids,
                &hist_ratings,
                &hist_timestamps,
                reranker_metadata.max_prompt_history,
                user_history.pad_value,
                batch_movie_ids,
                batch_scores,
                batch_user_reprs,
                batch_cand_reprs,
                &[],
                0,
                false,
                false,
            );

            let kept_len = formatted_batch.kept_indices.len();

            // Fast path: every user in this micro-batch is cold-start; skip Triton reranker call.
            if kept_len == 0 {
                for local_u in 0..n_users_i {
                    let s2_base = local_u * input_k;
                    final_movie_ids
                        .extend_from_slice(&batch_movie_ids[s2_base..s2_base + out_k]);
                    final_scores.extend_from_slice(&batch_scores[s2_base..s2_base + out_k]);
                    final_indicators.push(0);
                }
                continue;
            }

            let eff_k = formatted_batch.effective_top_k;
            let emb_dim = formatted_batch.ranker_out_features;
            debug_assert_eq!(eff_k, input_k.min(prompt_formatter.top_k()));

            // `formatted_batch.ranker_embs` is interleaved per kept user:
            // [user_emb_0, cand_embs_0 (eff_k), user_emb_1, cand_embs_1 (eff_k), ...]
            let row_emb_stride = (1 + eff_k) * emb_dim;
            let mut kept_user_reprs = Vec::with_capacity(kept_len * emb_dim);
            let mut kept_cand_reprs = Vec::with_capacity(kept_len * eff_k * emb_dim);
            for row_chunk in formatted_batch.ranker_embs.chunks_exact(row_emb_stride) {
                kept_user_reprs.extend_from_slice(&row_chunk[..emb_dim]);
                kept_cand_reprs.extend_from_slice(&row_chunk[emb_dim..]);
            }

            let rerank_req = Request::new(RerankRequest {
                n_users: kept_len as u32,
                top_k: out_k as u32,
                prompts: formatted_batch.prompts,
                candidate_ids: formatted_batch.candidate_ids,
                user_reprs: kept_user_reprs,
                cand_reprs: kept_cand_reprs,
                reranker_model_version: Some(reranker_version_num),
            });

            let reranked: RerankResponse = self.rerank(rerank_req).await?.into_inner();
            debug_assert_eq!(reranked.movie_ids.len(), kept_len * out_k);
            debug_assert_eq!(reranked.scores.len(), kept_len * out_k);

            // `kept_indices` is strictly ascending because Rayon `filter_map().collect()` preserves order.
            let mut kept_pos = 0usize;
            for local_u in 0..n_users_i {
                if kept_pos < kept_len && formatted_batch.kept_indices[kept_pos] == local_u {
                    let rr_base = kept_pos * out_k;
                    final_movie_ids
                        .extend_from_slice(&reranked.movie_ids[rr_base..rr_base + out_k]);
                    final_scores.extend_from_slice(&reranked.scores[rr_base..rr_base + out_k]);
                    final_indicators.push(1);
                    kept_pos += 1;
                } else {
                    let s2_base = local_u * input_k;
                    final_movie_ids
                        .extend_from_slice(&batch_movie_ids[s2_base..s2_base + out_k]);
                    final_scores.extend_from_slice(&batch_scores[s2_base..s2_base + out_k]);
                    final_indicators.push(0);
                }
            }
            debug_assert_eq!(kept_pos, kept_len);
        }

        Ok(Response::new(RerankResponse {
            movie_ids: final_movie_ids,
            scores: final_scores,
            reranked_indicators: final_indicators,
        }))
    }
}

#[tonic::async_trait]
impl RecommenderService for Orchestrator {
    async fn approx_nearest_neighbors(
        &self,
        req: Request<UsersRequest>,
    ) -> Result<Response<CandidatesResponse>, Status> {
        self._approx_nearest_neighbors(req).await
    }

    /// Predicts top-`k` unwatched movies per user, sorted descending by Stage-2 ranker score.
    async fn predict(&self, req: Request<UsersRequest>) -> Result<Response<RankedMovies>, Status> {
        let user_reqs = req.into_inner();
        let n_users = user_reqs.user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(RankedMovies {
                user_ids: Vec::new(),
                movie_ids: Vec::new(),
                scores: Vec::new(),
                k: 0,
            }));
        }

        let ranker_model_version_choice: Option<VersionChoice> =
            user_reqs.ranker_model_version.map(VersionChoice::Version);
        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice)
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let batch_size: usize = ranker_metadata.batch_size;
        let top_k: usize = ranker_metadata.top_k;

        if n_users <= batch_size {
            let mut single_req = user_reqs;
            single_req.n_users = n_users as u32;
            single_req.k = None;
            return self._predict(Request::new(single_req)).await;
        }

        let mut final_candidate_ids: Vec<i32> = Vec::with_capacity(n_users * top_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * top_k);

        for i0 in (0..n_users).step_by(batch_size) {
            let i1 = min(i0 + batch_size, n_users);

            let req_i = UsersRequest {
                user_ids: user_reqs.user_ids[i0..i1].to_vec(),
                genders: user_reqs.genders[i0..i1].to_vec(),
                occupations: user_reqs.occupations[i0..i1].to_vec(),
                ages: user_reqs.ages[i0..i1].to_vec(),
                timestamps: user_reqs.timestamps[i0..i1].to_vec(),
                n_users: (i1 - i0) as u32,
                k: None, // let ANN retrieve `ranker_metadata.num_candidates`
                query_model_version: user_reqs.query_model_version,
                ranker_model_version: user_reqs.ranker_model_version,
                reranker_model_version: user_reqs.reranker_model_version,
            };

            let ranked_movies_i = self._predict(Request::new(req_i)).await?.into_inner();
            final_candidate_ids.extend(ranked_movies_i.movie_ids);
            final_scores.extend(ranked_movies_i.scores);
        }

        Ok(Response::new(RankedMovies {
            user_ids: user_reqs.user_ids,
            movie_ids: final_candidate_ids,
            scores: final_scores,
            k: top_k as u32,
        }))
    }

    /// Returns top-`k` movies, scores, and GATv2 user/candidate representations per user:
    /// - `movie_ids`, `scores`: `(n_users * top_k)`
    /// - `user_reprs`: `(n_users * out_features)`
    /// - `cand_reprs`: `(n_users * top_k * out_features)`
    async fn predict_diagnostic(
        &self,
        req: Request<UsersRequest>,
    ) -> Result<Response<RankedMoviesAndRepr>, Status> {
        let user_reqs = req.into_inner();
        let n_users = user_reqs.user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(RankedMoviesAndRepr {
                user_ids: Vec::new(),
                timestamps: Vec::new(),
                movie_ids: Vec::new(),
                scores: Vec::new(),
                user_reprs: Vec::new(),
                cand_reprs: Vec::new(),
                k: 0,
            }));
        }

        let ranker_model_version_choice: Option<VersionChoice> =
            user_reqs.ranker_model_version.map(VersionChoice::Version);
        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice)
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let batch_size: usize = ranker_metadata.batch_size;
        let top_k = ranker_metadata.top_k;

        if n_users <= batch_size {
            let mut single_req = user_reqs;
            single_req.n_users = n_users as u32;
            single_req.k = None;
            return self._predict_diagnostic(Request::new(single_req)).await;
        }

        let mut final_candidate_ids: Vec<i32> = Vec::with_capacity(n_users * top_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * top_k);
        let mut final_user_repr: Vec<f32> =
            Vec::with_capacity(n_users * ranker_metadata.out_features);
        let mut final_cand_repr: Vec<f32> =
            Vec::with_capacity(n_users * top_k * ranker_metadata.out_features);

        let mut n_users_total = 0usize;
        for i0 in (0..n_users).step_by(batch_size) {
            let i1 = min(i0 + batch_size, n_users);
            let n_users_i = i1 - i0;

            let req_i = UsersRequest {
                user_ids: user_reqs.user_ids[i0..i1].to_vec(),
                genders: user_reqs.genders[i0..i1].to_vec(),
                occupations: user_reqs.occupations[i0..i1].to_vec(),
                ages: user_reqs.ages[i0..i1].to_vec(),
                timestamps: user_reqs.timestamps[i0..i1].to_vec(),
                n_users: n_users_i as u32,
                k: None, // let ANN retrieve `ranker_metadata.num_candidates`
                query_model_version: user_reqs.query_model_version,
                ranker_model_version: user_reqs.ranker_model_version,
                reranker_model_version: user_reqs.reranker_model_version,
            };

            let ranked_movies_i = self
                ._predict_diagnostic(Request::new(req_i))
                .await?
                .into_inner();

            debug_assert_eq!(ranked_movies_i.k as usize, top_k);
            debug_assert_eq!(ranked_movies_i.movie_ids.len(), n_users_i * top_k);

            final_candidate_ids.extend(ranked_movies_i.movie_ids);
            final_scores.extend(ranked_movies_i.scores);
            final_user_repr.extend(ranked_movies_i.user_reprs);
            final_cand_repr.extend(ranked_movies_i.cand_reprs);

            n_users_total += n_users_i;
        }

        debug_assert_eq!(n_users, n_users_total);
        debug_assert_eq!(final_candidate_ids.len(), n_users * top_k);
        debug_assert_eq!(final_scores.len(), n_users * top_k);
        debug_assert_eq!(final_user_repr.len(), n_users * ranker_metadata.out_features);
        debug_assert_eq!(
            final_cand_repr.len(),
            n_users * top_k * ranker_metadata.out_features
        );

        Ok(Response::new(RankedMoviesAndRepr {
            user_ids: user_reqs.user_ids,
            timestamps: user_reqs.timestamps,
            movie_ids: final_candidate_ids,
            scores: final_scores,
            user_reprs: final_user_repr,
            cand_reprs: final_cand_repr,
            k: top_k as u32,
        }))
    }

    async fn rank_only_return_all(
        &self,
        request: Request<RankOnlyRequest>,
    ) -> Result<Response<RankedMovies>, Status> {
        let rank_req = request.into_inner();

        let user_ids = vec![rank_req.user_id];
        let timestamps = vec![rank_req.timestamp];

        let ranker_model_version_choice: Option<VersionChoice> =
            rank_req.ranker_model_version.map(VersionChoice::Version);
        let query_model_version_choice: Option<VersionChoice> =
            rank_req.query_model_version.map(VersionChoice::Version);

        let user_req_opt: Option<Request<UsersRequest>> = self.user_db.get_request(
            &user_ids,
            &timestamps,
            query_model_version_choice.clone(),
            ranker_model_version_choice.clone(),
            None,
        );

        let request = user_req_opt.ok_or_else(|| {
            Status::invalid_argument(format!(
                "User ID {} was not found in database",
                rank_req.user_id
            ))
        })?;

        let users_request = request.into_inner();
        let user_embeddings = self
            .query_model
            .get_users_embeddings(users_request, query_model_version_choice)
            .await
            .map_err(|e| Status::internal(format!("user embedding: {}", e)))?;

        let ranked_movies = self
            ._make_ranker_request(
                &user_ids,
                &timestamps,
                &user_embeddings,
                &rank_req.candidate_ids,
                ranker_model_version_choice,
            )
            .await?;

        Ok(Response::new(ranked_movies))
    }

    async fn ranks_only(
        &self,
        request: Request<UsersRankOnlyRequest>,
    ) -> Result<Response<RankedMovies>, Status> {
        let rank_req = request.into_inner();
        let user_ids = rank_req.user_ids;
        let timestamps = rank_req.timestamps;

        let query_model_version_choice: Option<VersionChoice> =
            rank_req.query_model_version.map(VersionChoice::Version);
        let ranker_model_version_choice: Option<VersionChoice> =
            rank_req.ranker_model_version.map(VersionChoice::Version);

        let user_req_opt: Option<Request<UsersRequest>> = self.user_db.get_request(
            &user_ids,
            &timestamps,
            query_model_version_choice.clone(),
            ranker_model_version_choice.clone(),
            None,
        );

        let request = user_req_opt.ok_or_else(|| {
            Status::invalid_argument("None of the requested user IDs were found or valid")
        })?;

        let users_request = request.into_inner();
        let user_embeddings = self
            .query_model
            .get_users_embeddings(users_request, query_model_version_choice)
            .await
            .map_err(|e| Status::internal(format!("user embedding: {}", e)))?;

        let ranked_movies = self
            ._make_ranker_request(
                &user_ids,
                &timestamps,
                &user_embeddings,
                &rank_req.candidate_ids,
                ranker_model_version_choice,
            )
            .await?;

        Ok(Response::new(ranked_movies))
    }

    async fn predict_and_rerank(
        &self,
        req: Request<UsersRequest>,
    ) -> Result<Response<RerankResponse>, Status> {
        let user_reqs: UsersRequest = req.into_inner();
        let n_users = user_reqs.user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(RerankResponse {
                movie_ids: Vec::new(),
                scores: Vec::new(),
                reranked_indicators: Vec::new(),
            }));
        }

        let ranker_version_num: i64 = match user_reqs.ranker_model_version {
            Some(v) => v,
            None => self.get_ranker_model_latest_version().await,
        };

        let reranker_version_num: i64 = match user_reqs.reranker_model_version {
            Some(v) => v,
            None => self.get_reranker_model_latest_version().await,
        };

        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(Some(VersionChoice::Version(ranker_version_num)))
            .await
            .map_err(|e| Status::internal(format!("Error getting ranker metadata: {e}")))?;

        let reranker_metadata = self
            .get_or_fetch_reranker_metadata(Some(reranker_version_num))
            .await
            .map_err(|e| Status::internal(format!("Error getting reranker metadata: {e}")))?;

        // ANN retrieves `ranker_metadata.num_candidates` (e.g., 100) per user in a single call.
        let mut ann_req = user_reqs.clone();
        ann_req.n_users = n_users as u32;
        ann_req.k = None;
        let candidates_resp: CandidatesResponse = self
            ._approx_nearest_neighbors(Request::new(ann_req))
            .await?
            .into_inner();

        let ranker_batch_size = ranker_metadata.batch_size;
        let num_candidates = ranker_metadata.num_candidates;
        let ranker_top_k = ranker_metadata.top_k;
        let out_features = ranker_metadata.out_features;
        let embed_len = ranker_metadata.embed_len;
        let reranker_out_k = reranker_metadata.eval_top_k.min(ranker_top_k);

        let mut final_movie_ids: Vec<i32> = Vec::with_capacity(n_users * reranker_out_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * reranker_out_k);
        let mut final_reranked_indicators: Vec<i32> = Vec::with_capacity(n_users);

        for start in (0..n_users).step_by(ranker_batch_size) {
            let end = (start + ranker_batch_size).min(n_users);
            let n_users_i = end - start;

            let emb_start = start * embed_len;
            let emb_end = end * embed_len;
            let cand_start = start * num_candidates;
            let cand_end = end * num_candidates;

            let mut raw_ranked: RankedMoviesAndRepr = self
                ._make_ranker_diagnostic_request(
                    &user_reqs.user_ids[start..end],
                    &user_reqs.timestamps[start..end],
                    &candidates_resp.user_embeddings[emb_start..emb_end],
                    &candidates_resp.candidate_ids[cand_start..cand_end],
                    Some(VersionChoice::Version(ranker_version_num)),
                )
                .await?;

            // Sort and trim Stage-2 candidates from `num_candidates` (100) -> `ranker_top_k` (20)
            let (top_movie_ids, top_scores, top_cand_repr) = get_top_k_desc_diagnostic(
                n_users_i,
                &mut raw_ranked.movie_ids,
                &mut raw_ranked.scores,
                &mut raw_ranked.cand_reprs,
                num_candidates,
                ranker_top_k,
                out_features,
            );

            let ranked_top_k = RankedMoviesAndRepr {
                user_ids: raw_ranked.user_ids,
                timestamps: raw_ranked.timestamps,
                movie_ids: top_movie_ids,
                scores: top_scores,
                user_reprs: raw_ranked.user_reprs,
                cand_reprs: top_cand_repr,
                k: ranker_top_k as u32,
            };

            let reranked: RerankResponse = self
                ._make_reranker_request(
                    ranked_top_k,
                    Some(VersionChoice::Version(reranker_version_num)),
                )
                .await?
                .into_inner();

            final_movie_ids.extend(reranked.movie_ids);
            final_scores.extend(reranked.scores);
            final_reranked_indicators.extend(reranked.reranked_indicators);
        }

        Ok(Response::new(RerankResponse {
            movie_ids: final_movie_ids,
            scores: final_scores,
            reranked_indicators: final_reranked_indicators,
        }))
    }

    /// Tokenizes rendered prompts, interleaves Stage-2 embeddings into `[n_users, 1 + num_cands, emb_dim]`,
    /// calls Triton `qwen-reranker`, and returns top-`req.top_k` movies per user sorted descending by log-prob.
    async fn rerank(
        &self,
        request: Request<RerankRequest>,
    ) -> Result<Response<RerankResponse>, Status> {
        let req = request.into_inner();
        let n_users = req.prompts.len();
        if n_users == 0 {
            return Ok(Response::new(RerankResponse {
                movie_ids: Vec::new(),
                scores: Vec::new(),
                reranked_indicators: Vec::new(),
            }));
        }

        if req.n_users as usize != n_users {
            return Err(Status::invalid_argument(format!(
                "RerankRequest n_users ({}) != prompts.len() ({})",
                req.n_users, n_users
            )));
        }

        let reranker_version_num: i64 = match req.reranker_model_version {
            Some(v) => v,
            None => self.get_reranker_model_latest_version().await,
        };

        let bundle = self
            .get_or_fetch_reranker_bundle(Some(reranker_version_num))
            .await
            .map_err(|e| Status::internal(format!("Error loading reranker bundle: {e}")))?;

        let metadata = &bundle.metadata;
        let num_cands = metadata.num_candidates;
        let emb_dim = metadata.ranker_emb_dim;
        let out_k = if req.top_k == 0 {
            metadata.eval_top_k.min(num_cands)
        } else {
            (req.top_k as usize).min(num_cands)
        };

        if req.candidate_ids.len() != n_users * num_cands {
            return Err(Status::invalid_argument(format!(
                "RerankRequest candidate_ids.len() ({}) != n_users * num_candidates ({} * {})",
                req.candidate_ids.len(),
                n_users,
                num_cands
            )));
        }

        let ranker_embs_opt: Option<Vec<f32>> = if metadata.include_ranker_embeddings {
            if req.user_reprs.len() != n_users * emb_dim {
                return Err(Status::invalid_argument(format!(
                    "RerankRequest user_reprs.len() ({}) != n_users * emb_dim ({} * {})",
                    req.user_reprs.len(),
                    n_users,
                    emb_dim
                )));
            }
            if req.cand_reprs.len() != n_users * num_cands * emb_dim {
                return Err(Status::invalid_argument(format!(
                    "RerankRequest cand_reprs.len() ({}) != n_users * num_candidates * emb_dim ({} * {} * {})",
                    req.cand_reprs.len(),
                    n_users,
                    num_cands,
                    emb_dim
                )));
            }

            let mut packed = Vec::with_capacity(n_users * (1 + num_cands) * emb_dim);
            let cand_stride = num_cands * emb_dim;
            for u in 0..n_users {
                packed.extend_from_slice(&req.user_reprs[u * emb_dim..(u + 1) * emb_dim]);
                packed.extend_from_slice(&req.cand_reprs[u * cand_stride..(u + 1) * cand_stride]);
            }
            Some(packed)
        } else {
            None
        };

        // Tokenize on Tokio's blocking pool (configured for LEFT padding + RIGHT truncation).
        let tokenizer = Arc::clone(&bundle.tokenizer);
        let prompts = req.prompts;
        let encodings = tokio::task::spawn_blocking(move || tokenizer.encode_batch(prompts, true))
            .await
            .map_err(|e| Status::internal(format!("Tokenizer join error: {e}")))?
            .map_err(|e| Status::internal(format!("Tokenizer encode_batch failed: {e}")))?;

        let seq_len = encodings.first().map(|enc| enc.len()).unwrap_or(0);
        if seq_len == 0 {
            return Err(Status::invalid_argument(
                "Tokenizer produced empty sequences (seq_len == 0)",
            ));
        }

        let mut input_ids = Vec::with_capacity(n_users * seq_len);
        let mut attention_mask = Vec::with_capacity(n_users * seq_len);
        for enc in &encodings {
            debug_assert_eq!(enc.len(), seq_len);
            input_ids.extend(enc.get_ids().iter().map(|&id| id as i64));
            attention_mask.extend(enc.get_attention_mask().iter().map(|&m| m as i64));
        }

        let mut scores = self
            .reranker_model
            .get_reranked_scores(
                &input_ids,
                &attention_mask,
                ranker_embs_opt.as_deref(),
                n_users,
                seq_len,
                Some(reranker_version_num),
            )
            .await
            .map_err(|e| Status::internal(format!("Triton reranker inference failed: {e}")))?;

        let mut candidate_ids = req.candidate_ids;
        let (top_movie_ids, top_scores) =
            get_top_k_desc_scores(&mut candidate_ids, &mut scores, num_cands, out_k);

        Ok(Response::new(RerankResponse {
            movie_ids: top_movie_ids,
            scores: top_scores,
            reranked_indicators: vec![1; n_users],
        }))
    }
}
