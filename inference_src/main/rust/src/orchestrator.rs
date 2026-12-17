use std::cmp::min;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use arc_swap::{ArcSwap, Guard};
use reranker_prompt::reranker_prompt_formatter::{FormattedBatch, RerankerPromptFormatter};
use rustc_hash::FxHashSet;
use tonic::{Request, Response, Status};
use usearch::ffi::Matches;

use crate::embeddings_ann::Searcher;
use crate::hard_negative_sampling::HardNegativeSamplingTransform;
use crate::model_client::{
    QueryModelClient, RankerModelClient, RerankerBundle, RerankerModelClient,
};
use crate::pb::recommender_service_server::RecommenderService;
use crate::pb::{
    CandidatesResponse, RankerRequest, RankerResponse, RerankerResponse, UsersRequest,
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

const DEFAULT_RERANKER_BATCH_SIZE: usize = 2;

// The number of local_devices attached to the ranker TFS (e.g., 2 for Kaggle T4x2 GPUs).
// `max_history` and `num_candidates` are hyperparameters of the ranker model.
#[derive(Debug)]
pub struct Orchestrator {
    query_model: QueryModelClient, // TwoTower Query Model client and metadata.  combined with searcher is Stage 1.
    ranker_model: RankerModelClient,  // Ranker Model client and metadata.  This is Stage 2.
    reranker_model: RerankerModelClient, // Reranker Model client and metadata.  This is Stage 3.

    searcher: ArcSwap<Searcher>,    // ANN search index constructed with movies
    user_history: Arc<UserHistory>, // holds user history information.  can form UsersRequest instances.
    user_db: UserDb,                // holds the movielens user catalog data
    ranker_n_local_devices: usize,  // the number of local devices that the Ranker model is running on
    persisted_index_path: PathBuf,  // path for persisted searcher index to make reloads faster.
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
        let (query_client, ranker_client, reranker_client, user_history) = tokio::join!(
            QueryModelClient::new(query_uri, query_models_path),
            RankerModelClient::new(ranker_uri, ranker_models_path, ranker_serving_is_batched),
            RerankerModelClient::new(
                reranker_uri,
                reranker_models_path,
                movie_db_path,
                movie_tiers_path,
            ),
            build_user_history(&ratings_uris, 2048),
        );

        // `RankerModelClient::new` already populated `model_latest_version` and cached its metadata.
        let ranker_ver = ranker_client.model_latest_version.load(Ordering::Acquire);
        let ranker_metadata = ranker_client
            .get_or_fetch_metadata(Some(VersionChoice::Version(ranker_ver)))
            .await?;

        let initial_searcher = Searcher::new(
            movie_embeddings_uri,
            ranker_metadata.num_candidates,
            &persisted_index_path,
        )?;

        let user_db = UserDb::new(user_db_path)?;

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

    /// Queries TensorFlow Serving and Triton/OVMS concurrently for the latest available Query,
    /// Ranker, and Reranker model versions and atomically updates the cached version numbers.
    /// Returns `(latest_query_version, latest_ranker_version, latest_reranker_version)`.
    pub async fn update_latest_model_versions(
        &self,
    ) -> Result<(i64, i64, i64), Box<dyn std::error::Error + Send + Sync>> {
        tokio::try_join!(
            self.query_model.update_latest_model_version(),
            self.ranker_model.update_latest_model_version(),
            self.reranker_model.update_latest_model_version(),
        )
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

    async fn resolve_ranker_version(&self, requested: Option<i64>) -> Result<i64, Status> {
        match requested {
            Some(v) => Ok(v),
            None => {
                let cached = self.ranker_model.model_latest_version.load(Ordering::Acquire);
                if cached > 0 {
                    Ok(cached)
                } else {
                    self.ranker_model
                        .update_latest_model_version()
                        .await
                        .map_err(|e| Status::internal(format!("Failed to resolve ranker version: {e}")))
                }
            }
        }
    }

    async fn resolve_reranker_version(&self, requested: Option<i64>) -> Result<i64, Status> {
        match requested {
            Some(v) => Ok(v),
            None => {
                let cached = self.reranker_model.model_latest_version.load(Ordering::Acquire);
                if cached > 0 {
                    Ok(cached)
                } else {
                    self.reranker_model
                        .update_latest_model_version()
                        .await
                        .map_err(|e| {
                            Status::internal(format!("Failed to resolve reranker version: {e}"))
                        })
                }
            }
        }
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
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let uri_owned = movie_embeddings_uri.to_string();
        let path = self.persisted_index_path.clone();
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

    #[allow(clippy::too_many_arguments)]
    pub async fn get_users_request(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        query_model_version: Option<i64>,
        ranker_model_version: Option<i64>,
        reranker_model_version: Option<i64>,
        num_candidates: Option<u32>,
        ranker_top_k: Option<u32>,
        reranker_top_k: Option<u32>,
    ) -> Result<Request<UsersRequest>, Status> {
        let user_req_opt: Option<Request<UsersRequest>> = self.user_db.get_request(
            user_ids,
            timestamps,
            query_model_version,
            ranker_model_version,
            reranker_model_version,
            num_candidates,
            ranker_top_k,
            reranker_top_k,
        );
        user_req_opt.ok_or_else(|| Status::not_found("The requested user record could not be found"))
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

    /// Zero-copy single-batch Stage-2 GATv2 ranker diagnostic call for up to
    /// `ranker_metadata.batch_size` users.
    /// NOTE that ranker requires ranker_metadata.num_candidates per user.
    ///
    /// Returns unsorted `(scores, user_reprs, cand_reprs)`:
    /// - `scores`: `(n_users * num_candidates)`
    /// - `user_reprs`: `(n_users * ranker_metadata.out_features)`
    /// - `cand_reprs`: `(n_users * num_candidates * ranker_metadata.out_features)`
    #[allow(clippy::too_many_arguments)]
    pub async fn _make_ranker_request_single_batch(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        candidate_ids: &[i32],
        labels: &[i32],
        ranker_metadata: &RankerModelMetadata,
        ranker_version_num: i64,
        searcher: &Searcher,
        user_history: &UserHistory,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), Status> {
        let n_users = user_ids.len();
        if n_users == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }

        if n_users > ranker_metadata.batch_size {
            return Err(Status::invalid_argument(format!(
                "n_users ({n_users}) must be <= ranker batch_size ({})",
                ranker_metadata.batch_size
            )));
        }

        let num_candidates = ranker_metadata.num_candidates;
        let embed_len = searcher.get_embed_len();

        if timestamps.len() != n_users
            || user_embeddings.len() != n_users * embed_len
            || candidate_ids.len() != n_users * num_candidates
            || labels.len() != n_users * num_candidates
        {
            return Err(Status::invalid_argument(format!(
                "Ranker single-batch shape mismatch for n_users={n_users}, num_candidates={num_candidates}, embed_len={embed_len}"
            )));
        }

        let padded_super_graph_arrays: JraphGraph = build_enriched_padded_supergraph(
            ranker_metadata.batch_size,
            user_ids,
            timestamps,
            candidate_ids,
            labels,
            user_history,
            ranker_metadata.max_history,
            embed_len,
            searcher.get_movies_embedding_catalog_ref(),
            searcher.get_offset_to_id(),
            user_embeddings,
            self.ranker_n_local_devices,
        );

        let (mut scores, mut user_reprs, mut cand_reprs) = self
            .ranker_model
            .get_candidate_diagnostics(
                padded_super_graph_arrays,
                embed_len,
                Some(VersionChoice::Version(ranker_version_num)),
            )
            .await
            .map_err(|e| Status::internal(format!("ranking diagnostic request failed: {e}")))?;

        let out_features = ranker_metadata.out_features;
        scores.truncate(n_users * num_candidates);
        user_reprs.truncate(n_users * out_features);
        cand_reprs.truncate(n_users * num_candidates * out_features);

        Ok((scores, user_reprs, cand_reprs))
    }

    /// Returns Stage-2 GATv2 user/candidate representations and top-`k` movies sorted descending
    /// by Stage-2 score.
    pub async fn _predict_rank(
        &self,
        user_reqs: &UsersRequest,
    ) -> Result<Response<RankerResponse>, Status> {
        let n_users = user_reqs.user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(RankerResponse {
                movie_ids: Vec::new(),
                scores: Vec::new(),
                user_reprs: Vec::new(),
                cand_reprs: Vec::new(),
            }));
        }
        if user_reqs.timestamps.len() != n_users {
            return Err(Status::invalid_argument(
                "user_reqs.timestamps length must match user_reqs.user_ids length",
            ));
        }

        let ranker_version_num = self
            .resolve_ranker_version(user_reqs.ranker_model_version)
            .await?;
        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(Some(VersionChoice::Version(ranker_version_num)))
            .await
            .map_err(|e| Status::internal(format!("Failed to fetch ranker metadata: {e}")))?;

        let num_candidates = user_reqs.k
            .map(|v| v as usize)
            .unwrap_or(ranker_metadata.num_candidates);
        if num_candidates != ranker_metadata.num_candidates {
            return Err(Status::invalid_argument(format!(
                "The ranker model strictly requires k=({}) but users request has k ({}).",
                ranker_metadata.num_candidates, num_candidates
            )));
        }

        let ranker_top_k = user_reqs
            .ranker_top_k
            .map(|v| v as usize)
            .unwrap_or(ranker_metadata.top_k);
        if ranker_top_k == 0 || ranker_top_k > num_candidates {
            return Err(Status::invalid_argument(format!(
                "ranker_top_k ({ranker_top_k}) must be in 1..={num_candidates}"
            )));
        }

        let candidates_resp: CandidatesResponse = self
            ._approx_nearest_neighbors(user_reqs)
            .await?
            .into_inner();

        debug_assert_eq!(candidates_resp.user_ids.len(), n_users);
        debug_assert_eq!(candidates_resp.candidate_ids.len(), n_users * num_candidates);

        let ranker_batch_size = ranker_metadata.batch_size;
        let out_features = ranker_metadata.out_features;
        let embed_len = ranker_metadata.embed_len;
        let searcher = self.searcher.load();
        let labels = vec![1i32; ranker_batch_size.min(n_users) * num_candidates];

        let mut final_movie_ids: Vec<i32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_user_reprs: Vec<f32> = Vec::with_capacity(n_users * out_features);
        let mut final_cand_reprs: Vec<f32> =
            Vec::with_capacity(n_users * ranker_top_k * out_features);

        for start in (0..n_users).step_by(ranker_batch_size) {
            let end = (start + ranker_batch_size).min(n_users);
            let n_users_i = end - start;

            let chunk_user_ids = &candidates_resp.user_ids[start..end];
            let chunk_timestamps = &user_reqs.timestamps[start..end];
            let chunk_user_emb =
                &candidates_resp.user_embeddings[start * embed_len..end * embed_len];
            let chunk_candidate_ids =
                &candidates_resp.candidate_ids[start * num_candidates..end * num_candidates];
            let chunk_labels = &labels[..n_users_i * num_candidates];

            let (raw_scores, batch_user_reprs, raw_cand_reprs) = self
                ._make_ranker_request_single_batch(
                    chunk_user_ids,
                    chunk_timestamps,
                    chunk_user_emb,
                    chunk_candidate_ids,
                    chunk_labels,
                    &ranker_metadata,
                    ranker_version_num,
                    &searcher,
                    &self.user_history,
                )
                .await?;

            // Sort and trim Stage-2 candidates from `num_candidates` (e.g. 100) -> `ranker_top_k` (e.g. 20)
            let (top_movie_ids, top_scores, top_cand_repr) = get_top_k_desc_diagnostic(
                n_users_i,
                chunk_candidate_ids,
                &raw_scores,
                &raw_cand_reprs,
                num_candidates,
                ranker_top_k,
                out_features,
            );

            debug_assert_eq!(top_movie_ids.len(), n_users_i * ranker_top_k);
            debug_assert_eq!(top_scores.len(), n_users_i * ranker_top_k);
            debug_assert_eq!(top_cand_repr.len(), n_users_i * ranker_top_k * out_features);
            debug_assert_eq!(batch_user_reprs.len(), n_users_i * out_features);

            final_movie_ids.extend_from_slice(&top_movie_ids);
            final_scores.extend_from_slice(&top_scores);
            final_user_reprs.extend_from_slice(&batch_user_reprs);
            final_cand_reprs.extend_from_slice(&top_cand_repr);
        }

        Ok(Response::new(RankerResponse {
            movie_ids: final_movie_ids,
            scores: final_scores,
            user_reprs: final_user_reprs,
            cand_reprs: final_cand_reprs,
        }))
    }

    /// Generates hard-negative candidate lists for each user, scores them with the Stage-2 ranker,
    /// and retains the positive (slot 0) plus the top `ranker_top_k - 1` hardest negatives for
    /// building reranker training Parquets.
    pub async fn _negatives_diagnostic(
        &self,
        user_reqs: &UsersRequest,
        query_movie_ids: &[i32],
        hard_negative_sampling: &HardNegativeSamplingTransform,
        seed: u64,
    ) -> Result<Response<RankerResponse>, Status> {
        let n_users = user_reqs.user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(RankerResponse {
                movie_ids: Vec::new(),
                scores: Vec::new(),
                user_reprs: Vec::new(),
                cand_reprs: Vec::new(),
            }));
        }

        if query_movie_ids.len() != n_users || user_reqs.timestamps.len() != n_users {
            return Err(Status::invalid_argument(
                "query_movie_ids and timestamps lengths must match user_reqs.user_ids length",
            ));
        }

        let ranker_version_num = self
            .resolve_ranker_version(user_reqs.ranker_model_version)
            .await?;
        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(Some(VersionChoice::Version(ranker_version_num)))
            .await
            .map_err(|e| Status::internal(format!("Failed to fetch ranker metadata: {e}")))?;

        let num_candidates = user_reqs
            .k
            .map(|v| v as usize)
            .unwrap_or(ranker_metadata.num_candidates);
        if num_candidates != ranker_metadata.num_candidates
            || num_candidates != hard_negative_sampling.num_candidates()
        {
            return Err(Status::invalid_argument(format!(
                "Candidate count mismatch: req={num_candidates}, ranker={}, sampler={}",
                ranker_metadata.num_candidates,
                hard_negative_sampling.num_candidates()
            )));
        }

        let ranker_top_k = user_reqs
            .ranker_top_k
            .map(|v| v as usize)
            .unwrap_or(ranker_metadata.top_k);
        if ranker_top_k == 0 || ranker_top_k > num_candidates {
            return Err(Status::invalid_argument(format!(
                "ranker_top_k ({ranker_top_k}) must be in 1..={num_candidates}"
            )));
        }

        // Single batched QueryModel RPC + hard-negative sampling for all users
        let candidates_resp = self
            ._hard_negative_candidates(user_reqs, query_movie_ids, hard_negative_sampling, seed)
            .await?
            .into_inner();

        let ranker_batch_size = ranker_metadata.batch_size;
        let out_features = ranker_metadata.out_features;
        let embed_len = ranker_metadata.embed_len;
        let searcher = self.searcher.load();
        let labels = vec![1i32; ranker_batch_size.min(n_users) * num_candidates];

        let mut final_movie_ids: Vec<i32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_user_reprs: Vec<f32> = Vec::with_capacity(n_users * out_features);
        let mut final_cand_reprs: Vec<f32> =
            Vec::with_capacity(n_users * ranker_top_k * out_features);

        for start in (0..n_users).step_by(ranker_batch_size) {
            let end = (start + ranker_batch_size).min(n_users);
            let n_users_i = end - start;

            let chunk_user_ids = &candidates_resp.user_ids[start..end];
            let chunk_timestamps = &user_reqs.timestamps[start..end];
            let chunk_user_emb =
                &candidates_resp.user_embeddings[start * embed_len..end * embed_len];
            let chunk_candidate_ids =
                &candidates_resp.candidate_ids[start * num_candidates..end * num_candidates];
            let chunk_labels = &labels[..n_users_i * num_candidates];

            let (raw_scores, batch_user_reprs, raw_cand_reprs) = self
                ._make_ranker_request_single_batch(
                    chunk_user_ids,
                    chunk_timestamps,
                    chunk_user_emb,
                    chunk_candidate_ids,
                    chunk_labels,
                    &ranker_metadata,
                    ranker_version_num,
                    &searcher,
                    &self.user_history,
                )
                .await?;

            // Keep slot 0 (positive) plus the top `ranker_top_k - 1` highest-scoring hard negatives.
            let (top_movie_ids, top_scores, top_cand_repr) = get_pos_and_top_k_neg_desc_diagnostic(
                n_users_i,
                chunk_candidate_ids,
                &raw_scores,
                &raw_cand_reprs,
                num_candidates,
                ranker_top_k,
                out_features,
            );

            debug_assert_eq!(top_movie_ids.len(), ranker_top_k * n_users_i);
            debug_assert_eq!(top_scores.len(), ranker_top_k * n_users_i);
            debug_assert_eq!(top_cand_repr.len(), ranker_top_k * n_users_i * out_features);

            final_movie_ids.extend_from_slice(&top_movie_ids);
            final_scores.extend_from_slice(&top_scores);
            final_user_reprs.extend_from_slice(&batch_user_reprs);
            final_cand_reprs.extend_from_slice(&top_cand_repr);
        }

        Ok(Response::new(RankerResponse {
            movie_ids: final_movie_ids,
            scores: final_scores,
            user_reprs: final_user_reprs,
            cand_reprs: final_cand_reprs,
        }))
    }

    /// Returns, for each user, the positive movie (slot 0) followed by `num_candidates - 1`
    /// hard-negative candidates along with query embeddings.
    pub async fn _hard_negative_candidates(
        &self,
        user_reqs: &UsersRequest,
        query_movie_ids: &[i32],
        hard_negative_sampling: &HardNegativeSamplingTransform,
        seed: u64,
    ) -> Result<Response<CandidatesResponse>, Status> {
        let n_users = user_reqs.user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(CandidatesResponse {
                user_ids: Vec::new(),
                user_embeddings: Vec::new(),
                candidate_ids: Vec::new(),
            }));
        }

        if query_movie_ids.len() != n_users || user_reqs.timestamps.len() != n_users {
            return Err(Status::invalid_argument(
                "query_movie_ids and timestamps lengths must match user_reqs.user_ids length",
            ));
        }

        let ranker_model_version_choice: Option<VersionChoice> =
            user_reqs.ranker_model_version.map(VersionChoice::Version);
        let ranker_metadata = self
            .get_or_fetch_ranker_metadata(ranker_model_version_choice)
            .await
            .map_err(|e| Status::internal(format!("Failed to fetch ranker metadata: {e}")))?;

        let num_candidates = user_reqs
            .k
            .map(|v| v as usize)
            .unwrap_or(ranker_metadata.num_candidates);

        if num_candidates != hard_negative_sampling.num_candidates() {
            return Err(Status::invalid_argument(format!(
                "num_candidates ({num_candidates}) must match hard_negative_sampling.num_candidates() ({})",
                hard_negative_sampling.num_candidates()
            )));
        }

        let query_model_version_choice: Option<VersionChoice> =
            user_reqs.query_model_version.map(VersionChoice::Version);
        let mut query_req = user_reqs.clone();
        query_req.n_users = n_users as u32;

        let user_embeddings: Vec<f32> = self
            .query_model
            .get_users_embeddings(query_req, query_model_version_choice)
            .await
            .map_err(|e| Status::internal(format!("user embedding: {e}")))?;

        let sampled_candidates = hard_negative_sampling
            .sample_candidates_with_pos(
                &user_reqs.user_ids,
                query_movie_ids,
                &user_reqs.timestamps,
                seed,
                false,
            )
            .map_err(|e| Status::internal(format!("Error creating hard negative samples: {e}")))?;

        debug_assert_eq!(sampled_candidates.candidate_ids.len(), n_users);
        debug_assert_eq!(sampled_candidates.candidate_ids[0].len(), num_candidates);

        let mut final_candidate_ids: Vec<i32> = Vec::with_capacity(n_users * num_candidates);
        for row in &sampled_candidates.candidate_ids {
            final_candidate_ids.extend_from_slice(row);
        }

        Ok(Response::new(CandidatesResponse {
            user_ids: user_reqs.user_ids.clone(),
            candidate_ids: final_candidate_ids,
            user_embeddings,
        }))
    }

    /// Returns candidate movie IDs and user embeddings from Stage-1 ANN retrieval.
    pub async fn _approx_nearest_neighbors(
        &self,
        req: &UsersRequest,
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
        let candidates = search_unwatched_candidates(
            user_ids,
            timestamps,
            user_embeddings,
            user_history,
            searcher,
            num_candidates,
        )?;
        Ok(Response::new(candidates))
    }

    /// Test/analysis helper allowing custom `UserHistory`, `Searcher`, and optional cold-start `_original_user_ids`.
    pub async fn _approx_nearest_neighbors_impl(
        &self,
        users_req: &UsersRequest,
        original_user_ids: Option<&[i32]>,
        user_history: &UserHistory,
        searcher: &Searcher,
    ) -> Result<Response<CandidatesResponse>, Status> {
        let n_users = users_req.user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(CandidatesResponse {
                user_ids: Vec::new(),
                user_embeddings: Vec::new(),
                candidate_ids: Vec::new(),
            }));
        }
        if users_req.timestamps.len() != n_users {
            return Err(Status::invalid_argument(
                "users_req.timestamps length must match users_req.user_ids length",
            ));
        }

        let user_ids0: &[i32] = match original_user_ids {
            Some(slice) => {
                if slice.len() != n_users {
                    return Err(Status::invalid_argument(format!(
                        "_original_user_ids length ({}) must match users_req.user_ids length ({n_users})",
                        slice.len()
                    )));
                }
                slice
            }
            None => &users_req.user_ids,
        };

        let query_model_version_choice: Option<VersionChoice> =
            users_req.query_model_version.map(VersionChoice::Version);
        let ranker_model_version_choice: Option<VersionChoice> =
            users_req.ranker_model_version.map(VersionChoice::Version);

        let mut query_req = users_req.clone();
        query_req.n_users = n_users as u32;

        // Fetch user embeddings and (only if `users_req.k` is None) ranker metadata concurrently
        let (user_embeddings, k) = match users_req.k {
            Some(k_val) => {
                let embs = self
                    .query_model
                    .get_users_embeddings(query_req, query_model_version_choice)
                    .await
                    .map_err(|e| Status::internal(format!("user embedding: {e}")))?;
                (embs, k_val as usize)
            }
            None => {
                let (embs, ranker_metadata) = tokio::try_join!(
                    self.query_model.get_users_embeddings(query_req, query_model_version_choice),
                    self.get_or_fetch_ranker_metadata(ranker_model_version_choice),
                )
                    .map_err(|e| Status::internal(format!("Stage-1 ANN setup failed: {e}")))?;
                (embs, ranker_metadata.num_candidates)
            }
        };

        let final_candidates = search_unwatched_candidates(
            user_ids0,
            &users_req.timestamps,
            &user_embeddings,
            user_history,
            searcher,
            k,
        )?;

        Ok(Response::new(CandidatesResponse {
            user_ids: user_ids0.to_vec(),
            user_embeddings,
            candidate_ids: final_candidates,
        }))
    }

    /// Zero-copy single micro-batch Stage-3 Qwen2.5 reranker call, appending results directly
    /// into caller-owned output vectors.
    ///
    /// Expects Stage-2 (ranker) candidates and scores to already be sorted descending per user.
    /// Users with empty watch history bypass Triton/OVMS and fall back to Stage-2 ordering
    /// with `reranked_indicator in out_indicators = 0`.
    #[allow(clippy::too_many_arguments)]
    async fn append_reranker_single_batch(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        candidate_ids: &[i32],
        candidate_scores: &[f32],
        user_reprs: &[f32],
        cand_reprs: &[f32],
        ranker_top_k: usize,
        reranker_top_k: usize,
        reranker_version_num: i64,
        reranker_bundle: &RerankerBundle,
        out_movie_ids: &mut Vec<i32>,
        out_scores: &mut Vec<f32>,
        out_indicators: &mut Vec<i32>,
    ) -> Result<(), Status> {
        let n_users = user_ids.len();
        if n_users == 0 {
            return Ok(());
        }

        let reranker_metadata = &reranker_bundle.metadata;
        let prompt_formatter = &reranker_bundle.prompt_formatter;
        let ranker_emb_dim = reranker_metadata.ranker_emb_dim;

        if ranker_top_k != reranker_metadata.num_candidates {
            return Err(Status::invalid_argument(format!(
                "Reranker expects {} candidates per user, got {ranker_top_k}",
                reranker_metadata.num_candidates
            )));
        }
        if reranker_top_k == 0 || reranker_top_k > ranker_top_k {
            return Err(Status::invalid_argument(format!(
                "reranker top_k ({reranker_top_k}) must be in 1..={ranker_top_k}"
            )));
        }
        if timestamps.len() != n_users
            || candidate_ids.len() != n_users * ranker_top_k
            || candidate_scores.len() != n_users * ranker_top_k
            || user_reprs.len() != n_users * ranker_emb_dim
            || cand_reprs.len() != n_users * ranker_top_k * ranker_emb_dim
        {
            return Err(Status::invalid_argument(format!(
                "Reranker single-batch shape mismatch for n_users={n_users}, num_candidates={ranker_top_k}, emb_dim={ranker_emb_dim}"
            )));
        }

        let (hist_movie_ids, hist_ratings, hist_timestamps) =
            self.user_history.get_all_history_before_timestamp(
                user_ids,
                timestamps,
                reranker_metadata.max_prompt_history,
                true,
            );

        // `format_batch_from_padded_i32` requires `movie_ids.len() == n_users`.
        // Dummy pad values are unused when `training = false, preserve_positive = false`.
        let pad_movie_ids = vec![self.user_history.pad_value; n_users];

        // Skips cold-start queries that have no real watch history prior to `timestamp`.
        let formatted_batch: FormattedBatch = prompt_formatter.format_batch_from_padded_i32(
            user_ids,
            &pad_movie_ids,
            timestamps,
            &hist_movie_ids,
            &hist_ratings,
            &hist_timestamps,
            reranker_metadata.max_prompt_history,
            self.user_history.pad_value,
            candidate_ids,
            candidate_scores,
            user_reprs,
            cand_reprs,
            &[],
            0,
            false,
            false,
        );

        let kept_len = formatted_batch.kept_indices.len();

        // Fast path: every user in this micro-batch is cold-start; skip Triton/OVMS call.
        if kept_len == 0 {
            for local_u in 0..n_users {
                let s2_base = local_u * ranker_top_k;
                out_movie_ids.extend_from_slice(&candidate_ids[s2_base..s2_base + reranker_top_k]);
                out_scores.extend_from_slice(&candidate_scores[s2_base..s2_base + reranker_top_k]);
                out_indicators.push(0);
            }
            return Ok(());
        }

        let eff_k = formatted_batch.effective_top_k;
        debug_assert_eq!(eff_k, reranker_metadata.num_candidates);

        // Tokenize kept prompts (LEFT-padded and RIGHT-truncated by `load_reranker_tokenizer`).
        let prompt_slices: Vec<&str> = formatted_batch.prompts.iter().map(String::as_str).collect();
        let encodings = reranker_bundle
            .tokenizer
            .encode_batch(prompt_slices, false)
            .map_err(|e| Status::internal(format!("Reranker tokenization failed: {e}")))?;

        if encodings.len() != kept_len {
            return Err(Status::internal(format!(
                "Tokenizer returned {} encodings for {} prompts",
                encodings.len(),
                kept_len
            )));
        }

        let seq_len = encodings.first().map(|e| e.len()).unwrap_or(0);
        if seq_len == 0 {
            return Err(Status::internal("Tokenizer produced empty sequence length"));
        }

        let mut input_ids = Vec::with_capacity(kept_len * seq_len);
        let mut attention_mask = Vec::with_capacity(kept_len * seq_len);
        for enc in &encodings {
            if enc.len() != seq_len {
                return Err(Status::internal(format!(
                    "Uneven padded sequence length: expected {seq_len}, got {}",
                    enc.len()
                )));
            }
            input_ids.extend(enc.get_ids().iter().map(|&id| id as i64));
            attention_mask.extend(enc.get_attention_mask().iter().map(|&m| m as i64));
        }

        // `formatted_batch.ranker_embs` is already interleaved in the exact
        // `[kept_len, 1 + eff_k, ranker_emb_dim]` layout expected by Triton/OVMS.
        let ranker_embs_opt = reranker_metadata
            .include_ranker_embeddings
            .then_some(formatted_batch.ranker_embs.as_slice());

        let raw_scores = self
            .reranker_model
            .get_reranked_scores(
                &input_ids,
                &attention_mask,
                ranker_embs_opt,
                kept_len,
                seq_len,
                Some(reranker_version_num),
            )
            .await
            .map_err(|e| Status::internal(format!("Reranker inference failed: {e}")))?;

        let (reranked_movie_ids, reranked_scores) =
            get_top_k_desc_scores(&formatted_batch.candidate_ids, &raw_scores, eff_k, reranker_top_k);

        debug_assert_eq!(reranked_movie_ids.len(), kept_len * reranker_top_k);
        debug_assert_eq!(reranked_scores.len(), kept_len * reranker_top_k);

        // `kept_indices` is strictly ascending because Rayon `filter_map().collect()` preserves order.
        let mut kept_pos = 0usize;
        for local_u in 0..n_users {
            if kept_pos < kept_len && formatted_batch.kept_indices[kept_pos] == local_u {
                let rr_base = kept_pos * reranker_top_k;
                out_movie_ids.extend_from_slice(&reranked_movie_ids[rr_base..rr_base + reranker_top_k]);
                out_scores.extend_from_slice(&reranked_scores[rr_base..rr_base + reranker_top_k]);
                out_indicators.push(1);
                kept_pos += 1;
            } else {
                let s2_base = local_u * ranker_top_k;
                out_movie_ids.extend_from_slice(&candidate_ids[s2_base..s2_base + reranker_top_k]);
                out_scores.extend_from_slice(&candidate_scores[s2_base..s2_base + reranker_top_k]);
                out_indicators.push(0);
            }
        }
        debug_assert_eq!(kept_pos, kept_len);

        Ok(())
    }

    /// Convenience single-batch Stage-3 reranker wrapper operating on Stage-2 inputs and
    /// returning a standalone `RerankerResponse`.
    #[allow(clippy::too_many_arguments)]
    pub async fn _make_reranker_request_single_batch(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        candidate_ids: &[i32],
        candidate_scores: &[f32],
        user_reprs: &[f32],
        cand_reprs: &[f32],
        num_candidates: usize,
        reranker_top_k: Option<usize>,
        reranker_model_version: Option<i64>,
    ) -> Result<Response<RerankerResponse>, Status> {
        let n_users = user_ids.len();
        if n_users == 0 {
            return Ok(Response::new(RerankerResponse {
                movie_ids: Vec::new(),
                scores: Vec::new(),
                reranked_indicators: Vec::new(),
            }));
        }

        let reranker_version_num = self.resolve_reranker_version(reranker_model_version).await?;
        let reranker_bundle = self
            .get_or_fetch_reranker_bundle(Some(reranker_version_num))
            .await
            .map_err(|e| Status::internal(format!("Error while getting reranker bundle: {e}")))?;

        let resolved_top_k = reranker_top_k.unwrap_or(reranker_bundle.metadata.eval_top_k);
        let mut final_movie_ids = Vec::with_capacity(n_users * resolved_top_k);
        let mut final_scores = Vec::with_capacity(n_users * resolved_top_k);
        let mut final_indicators = Vec::with_capacity(n_users);

        self.append_reranker_single_batch(
            user_ids,
            timestamps,
            candidate_ids,
            candidate_scores,
            user_reprs,
            cand_reprs,
            num_candidates,
            resolved_top_k,
            reranker_version_num,
            &reranker_bundle,
            &mut final_movie_ids,
            &mut final_scores,
            &mut final_indicators,
        )
            .await?;

        Ok(Response::new(RerankerResponse {
            movie_ids: final_movie_ids,
            scores: final_scores,
            reranked_indicators: final_indicators,
        }))
    }

    /// Zero-copy Stage-2 (GATv2 ranker) -> Stage-3 (Qwen2.5 reranker) pipeline operating directly
    /// on Stage-1 candidate slices.
    #[allow(clippy::too_many_arguments)]
    pub async fn _rerank_slices(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        candidate_ids: &[i32],
        ranker_top_k: Option<usize>,
        reranker_top_k: Option<usize>,
        ranker_model_version: Option<i64>,
        reranker_model_version: Option<i64>,
    ) -> Result<RerankerResponse, Status> {
        let n_users = user_ids.len();
        if n_users == 0 {
            return Ok(RerankerResponse {
                movie_ids: Vec::new(),
                scores: Vec::new(),
                reranked_indicators: Vec::new(),
            });
        }

        if timestamps.len() != n_users {
            return Err(Status::invalid_argument(format!(
                "timestamps length ({}) must match user_ids length ({n_users})",
                timestamps.len()
            )));
        }
        if candidate_ids.len() % n_users != 0 {
            return Err(Status::invalid_argument(format!(
                "candidate_ids length ({}) must be a multiple of n_users ({n_users})",
                candidate_ids.len()
            )));
        }

        let num_candidates = candidate_ids.len() / n_users;

        let (ranker_version_num, reranker_version_num) = tokio::try_join!(
            self.resolve_ranker_version(ranker_model_version),
            self.resolve_reranker_version(reranker_model_version),
        )?;

        let (ranker_metadata, reranker_bundle) = tokio::try_join!(
            self.get_or_fetch_ranker_metadata(Some(VersionChoice::Version(ranker_version_num))),
            self.get_or_fetch_reranker_bundle(Some(reranker_version_num)),
        )
            .map_err(|e| Status::internal(format!("Error getting ranker/reranker metadata: {e}")))?;

        let reranker_metadata = &reranker_bundle.metadata;

        //TODO: may need logic to set based on device type
        let reranker_batch_size = reranker_metadata.per_device_eval_batch_size;

        if num_candidates != ranker_metadata.num_candidates {
            return Err(Status::invalid_argument(format!(
                "Input candidate count ({num_candidates}) must match ranker num_candidates ({})",
                ranker_metadata.num_candidates
            )));
        }
        if ranker_metadata.out_features != reranker_metadata.ranker_emb_dim {
            return Err(Status::internal(format!(
                "Ranker out_features ({}) does not match reranker ranker_emb_dim ({})",
                ranker_metadata.out_features, reranker_metadata.ranker_emb_dim
            )));
        }

        let resolved_ranker_top_k = ranker_top_k.unwrap_or(reranker_metadata.num_candidates);
        let resolved_reranker_top_k = reranker_top_k.unwrap_or(reranker_metadata.eval_top_k);

        if resolved_ranker_top_k == 0 || resolved_ranker_top_k > num_candidates {
            return Err(Status::invalid_argument(format!(
                "ranker_top_k ({resolved_ranker_top_k}) must be in 1..={num_candidates}"
            )));
        }
        if resolved_ranker_top_k != reranker_metadata.num_candidates {
            return Err(Status::invalid_argument(format!(
                "ranker_top_k ({resolved_ranker_top_k}) must match reranker num_candidates ({})",
                reranker_metadata.num_candidates
            )));
        }
        if resolved_reranker_top_k == 0 || resolved_reranker_top_k > resolved_ranker_top_k {
            return Err(Status::invalid_argument(format!(
                "reranker_top_k ({resolved_reranker_top_k}) must be in 1..={resolved_ranker_top_k}"
            )));
        }

        let ranker_batch_size = ranker_metadata.batch_size;
        let ranker_emb_dim = ranker_metadata.out_features;
        let embed_len = ranker_metadata.embed_len;
        if user_embeddings.len() != n_users * embed_len {
            return Err(Status::invalid_argument(format!(
                "user_embeddings length ({}) must equal n_users * embed_len ({})",
                user_embeddings.len(),
                n_users * embed_len
            )));
        }

        let searcher = self.searcher.load();
        let labels = vec![1i32; ranker_batch_size.min(n_users) * num_candidates];

        let mut final_movie_ids: Vec<i32> = Vec::with_capacity(n_users * resolved_reranker_top_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * resolved_reranker_top_k);
        let mut final_reranked_indicators: Vec<i32> = Vec::with_capacity(n_users);

        for start in (0..n_users).step_by(ranker_batch_size) {
            let end = (start + ranker_batch_size).min(n_users);
            let n_users_i = end - start;

            let chunk_user_ids = &user_ids[start..end];
            let chunk_timestamps = &timestamps[start..end];
            let chunk_user_emb = &user_embeddings[start * embed_len..end * embed_len];
            let chunk_candidate_ids =
                &candidate_ids[start * num_candidates..end * num_candidates];
            let chunk_labels = &labels[..n_users_i * num_candidates];

            // Stage 2: score all `num_candidates` (e.g. 100) and extract GATv2 representations
            let (raw_scores, batch_user_reprs, raw_cand_reprs) = self
                ._make_ranker_request_single_batch(
                    chunk_user_ids,
                    chunk_timestamps,
                    chunk_user_emb,
                    chunk_candidate_ids,
                    chunk_labels,
                    &ranker_metadata,
                    ranker_version_num,
                    &searcher,
                    &self.user_history,
                )
                .await?;

            // Sort and trim Stage-2 candidates from `num_candidates` (100) -> `resolved_ranker_top_k` (20)
            let (top_movie_ids, top_scores, top_cand_reprs) = get_top_k_desc_diagnostic(
                n_users_i,
                chunk_candidate_ids,
                &raw_scores,
                &raw_cand_reprs,
                num_candidates,
                resolved_ranker_top_k,
                ranker_emb_dim,
            );

            // Stage 3: micro-batch through Qwen2.5 reranker
            for start2 in (0..n_users_i).step_by(reranker_batch_size) {
                let end2 = (start2 + reranker_batch_size).min(n_users_i);

                let batch_user_ids = &chunk_user_ids[start2..end2];
                let batch_timestamps = &chunk_timestamps[start2..end2];
                let batch_movie_ids =
                    &top_movie_ids[start2 * resolved_ranker_top_k..end2 * resolved_ranker_top_k];
                let batch_scores =
                    &top_scores[start2 * resolved_ranker_top_k..end2 * resolved_ranker_top_k];
                let batch_user_reprs_slice =
                    &batch_user_reprs[start2 * ranker_emb_dim..end2 * ranker_emb_dim];
                let batch_cand_reprs = &top_cand_reprs[start2
                    * resolved_ranker_top_k
                    * ranker_emb_dim
                    ..end2 * resolved_ranker_top_k * ranker_emb_dim];

                self.append_reranker_single_batch(
                    batch_user_ids,
                    batch_timestamps,
                    batch_movie_ids,
                    batch_scores,
                    batch_user_reprs_slice,
                    batch_cand_reprs,
                    resolved_ranker_top_k,
                    resolved_reranker_top_k,
                    reranker_version_num,
                    &reranker_bundle,
                    &mut final_movie_ids,
                    &mut final_scores,
                    &mut final_reranked_indicators,
                )
                    .await?;
            }
        }

        Ok(RerankerResponse {
            movie_ids: final_movie_ids,
            scores: final_scores,
            reranked_indicators: final_reranked_indicators,
        })
    }

    pub async fn _rerank(
        &self,
        ranker_request: &RankerRequest,
    ) -> Result<Response<RerankerResponse>, Status> {
        let candidates_resp = ranker_request
            .candidates_resp
            .as_ref()
            .ok_or_else(|| Status::invalid_argument("missing candidates_resp"))?;

        let resp = self
            ._rerank_slices(
                &candidates_resp.user_ids,
                &ranker_request.timestamps,
                &candidates_resp.user_embeddings,
                &candidates_resp.candidate_ids,
                ranker_request.k.map(|v| v as usize),
                ranker_request.reranker_top_k.map(|v| v as usize),
                ranker_request.ranker_model_version,
                ranker_request.reranker_model_version,
            )
            .await?;

        Ok(Response::new(resp))
    }
}

/// Shared ANN search + watch-history filtering helper reusing hash buffers across users.
fn search_unwatched_candidates(
    user_ids: &[i32],
    timestamps: &[i64],
    user_embeddings: &[f32],
    user_history: &UserHistory,
    searcher: &Searcher,
    num_candidates: usize,
) -> Result<Vec<i32>, Status> {
    let n_users = user_ids.len();
    if n_users == 0 || num_candidates == 0 {
        return Ok(Vec::new());
    }

    let n_hists: Vec<usize> = user_history.get_history_count_before_timestamp(user_ids, timestamps);
    let max_n_hist: usize = n_hists.iter().copied().max().unwrap_or(0);

    let history_movie_ids: Vec<i32> = if max_n_hist > 0 {
        user_history.get_history_before_timestamp(user_ids, timestamps, max_n_hist, true).0
    } else {
        Vec::new()
    };

    let n_srch = min(num_candidates + max_n_hist, searcher.get_num_catalog_movies(),);
    let nearest: Vec<Matches> = searcher
        .search(user_embeddings, Some(n_srch))
        .map_err(|e| Status::internal(format!("Vector search failed: {e}")))?;

    let offset_to_id: i32 = searcher.get_offset_to_id() as i32;
    let pad_value = user_history.pad_value;

    let mut final_candidates: Vec<i32> = Vec::with_capacity(n_users * num_candidates);
    let mut watched_set: FxHashSet<i32> = FxHashSet::default();
    let mut seen: FxHashSet<i32> = FxHashSet::default();

    for (i, match_row) in nearest.iter().enumerate() {
        watched_set.clear();
        if max_n_hist > 0 {
            let hist_start = i * max_n_hist;
            for &id in &history_movie_ids[hist_start..hist_start + max_n_hist] {
                if id == pad_value {
                    break;
                }
                watched_set.insert(id);
            }
        }

        let row_start = final_candidates.len();

        // First pass: append up to `num_candidates` unwatched items directly
        for &key in &match_row.keys {
            if final_candidates.len() - row_start >= num_candidates {
                break;
            }
            let id = key as i32 + offset_to_id;
            if !watched_set.contains(&id) {
                final_candidates.push(id);
            }
        }

        // Backfill with remaining raw ANN hits if history filtering left < `num_candidates`
        if final_candidates.len() - row_start < num_candidates {
            seen.clear();
            seen.extend(final_candidates[row_start..].iter().copied());
            for &key in &match_row.keys {
                if final_candidates.len() - row_start >= num_candidates {
                    break;
                }
                let id = key as i32 + offset_to_id;
                if seen.insert(id) {
                    final_candidates.push(id);
                }
            }
        }
    }

    Ok(final_candidates)
}

#[tonic::async_trait]
impl RecommenderService for Orchestrator {
    async fn approx_nearest_neighbors(
        &self,
        req: Request<UsersRequest>,
    ) -> Result<Response<CandidatesResponse>, Status> {
        let user_reqs = req.into_inner();
        self._approx_nearest_neighbors(&user_reqs).await
    }

    /// Returns top-`k` movies, scores, and GATv2 user/candidate representations per user:
    /// - `movie_ids`, `scores`: `(n_users * top_k)`
    /// - `user_reprs`: `(n_users * out_features)`
    /// - `cand_reprs`: `(n_users * top_k * out_features)`
    async fn predict_rank(
        &self,
        req: Request<UsersRequest>,
    ) -> Result<Response<RankerResponse>, Status> {
        let user_reqs = req.into_inner();
        self._predict_rank(&user_reqs).await
    }

    /// Runs Stage-1 ANN -> Stage-2 GATv2 Ranker -> Stage-3 Qwen2.5 Reranker end-to-end.
    async fn predict_and_rerank(
        &self,
        req: Request<UsersRequest>,
    ) -> Result<Response<RerankerResponse>, Status> {
        let user_reqs = req.into_inner();
        if user_reqs.user_ids.is_empty() {
            return Ok(Response::new(RerankerResponse {
                movie_ids: Vec::new(),
                scores: Vec::new(),
                reranked_indicators: Vec::new(),
            }));
        }

        let candidates_resp = self
            ._approx_nearest_neighbors(&user_reqs)
            .await?
            .into_inner();

        let resp = self
            ._rerank_slices(
                &candidates_resp.user_ids,
                &user_reqs.timestamps,
                &candidates_resp.user_embeddings,
                &candidates_resp.candidate_ids,
                user_reqs.ranker_top_k.map(|v| v as usize),
                user_reqs.reranker_top_k.map(|v| v as usize),
                user_reqs.ranker_model_version,
                user_reqs.reranker_model_version,
            )
            .await?;

        Ok(Response::new(resp))
    }

    /// Runs Stage-2 GATv2 Ranker -> Stage-3 Qwen2.5 Reranker on pre-fetched Stage-1 candidates.
    async fn rerank(
        &self,
        request: Request<RankerRequest>,
    ) -> Result<Response<RerankerResponse>, Status> {
        let req = request.into_inner();
        self._rerank(&req).await
    }
}