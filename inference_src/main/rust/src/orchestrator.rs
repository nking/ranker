use std::cmp::min;
use std::collections::{HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc};
use arc_swap::{ArcSwap, Guard};
use serde::de::Unexpected::Option;
use crate::model_client::{QueryModelClient, RankerModelClient, RerankerBundle, RerankerModelClient};
use crate::embeddings_ann::Searcher;
use crate::ranker_graph_builder::{build_enriched_padded_supergraph, JraphGraph};
use crate::user_history::{build_user_history, UserHistory};

use crate::pb::{UsersRequest, UsersRankOnlyRequest, RankedMovies, RankOnlyRequest, ApproxNearestNeighborsResponse, RankedMoviesAndRepr, RerankRequest, RerankResponse};
use tonic::{Request, Response, Status};
use usearch::ffi::Matches;
use reranker_prompt::reranker_prompt_formatter::{FormattedBatch, RerankerPromptFormatter};
use crate::hard_negative_sampling::HardNegativeSamplingTransform;
use crate::movie_db::MovieDb;
use crate::tensorflow::serving::model_spec::VersionChoice;
use crate::pb::recommender_service_server::RecommenderService;
use crate::query_model_metadata::QueryModelMetadata;
use crate::ranker_model_metadata::RankerModelMetadata;
use crate::reranker_model_metadata::RerankerModelMetadata;
use crate::user_db::UserDb;
use crate::util::{get_pos_and_top_k_neg_desc_diagnostic, get_top_k_desc_diagnostic, get_top_k_desc_scores};

// the number of local_devices attached to the ranker TFS.  e.g. = 2 for the kaggle T4x2 GPUs
// max_history, num_candidates are hyper-parameters of the ranker_model
#[derive(Debug)]
pub struct Orchestrator {
    query_model: QueryModelClient,
    ranker_model: RankerModelClient,
    reranker_model: RerankerModelClient,

    searcher: ArcSwap<Searcher>, // updatable
    user_history: Arc<UserHistory>,  // can be made updatable in future
    user_db: UserDb,
    #[allow(dead_code)]
    ranker_n_local_devices : usize,
    persisted_index_path: PathBuf,
}

impl Orchestrator {
    ///
    ///
    /// # Arguments
    ///
    /// * `query_uri`: endpoint uri of the deployed twotower query model
    /// * `ranker_uri`: endpoint uri of the deployed graphranker model
    /// * `reranker_uri`: endpoint uri of the deployed qwen-reranker model
    /// * `query_metadata_uri`: uri for the query models metadata and hyperparameters json file s
    /// * `ranker_metadata_uri`: uri for the ranker models metadata json file s
    /// *  reranker_metadata_uri`: uri for the rernker models metadata json files
    /// * `movie_embeddings_uri`: uri to the movie_embeddings parquet file
    /// * `ratings_uris`: Vector of ratings file uris usad to construct user histories
    /// * `ranker_n_local_devices`:
    /// * `top_k`:
    /// * `persisted_index_path`:
    /// * `user_db_path`:
    ///
    /// returns: Result<Orchestrator, Box<dyn Error+Send+Sync, Global>>
    ///
    /// # Examples
    ///
    /// ```
    ///
    /// ```
    // Note: We make this async because connecting to gRPC takes time
    pub async fn new(
        query_uri: String,
        ranker_uri: String,
        reranker_uri: String,
        query_models_path : String,
        ranker_models_path : String,
        reranker_models_path : String,
        ranker_serving_is_batched: bool,
        movie_embeddings_uri: &str,
        ratings_uris: Vec<&str>,
        ranker_n_local_devices : usize,
        persisted_index_path: impl AsRef<Path>,
        user_db_path : impl AsRef<Path>,
        movie_db_path: impl AsRef<Path>,
        movie_tiers_path: impl AsRef<Path>
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {

        let query_client = QueryModelClient::new(
            query_uri.clone(), query_models_path).await;

        let ranker_client = RankerModelClient::new(ranker_uri.clone(),
            ranker_models_path, ranker_serving_is_batched).await;

        let reranker_client = RerankerModelClient::new(reranker_uri,
            reranker_models_path.clone(), movie_db_path, movie_tiers_path).await;

        // we want ANN to return 10x to 100x num_candidates so that scoring will reorder and produce num_candidates top results
        let ranker_ver = ranker_client.get_latest_model_version().await?;
        let ranker_metadata = ranker_client
            .get_or_fetch_metadata(Some(VersionChoice::Version(ranker_ver))).await?;

        let reranker_ver = reranker_client.get_latest_model_version().await?;
        let reranker_metadata = reranker_client
            .get_or_fetch_metadata(Some(reranker_ver)).await?;

        // the ANN searcher finds ranker_num_candidates which are later scored and reduced to ranker_top_k
        let initial_searcher = Searcher::new(movie_embeddings_uri,
            ranker_metadata.num_candidates, &persisted_index_path)?;

        let user_history: UserHistory = build_user_history(&ratings_uris, 2048).await;
        let user_db : UserDb = UserDb::new(user_db_path).expect("Failed to initialize UserDb from binary path");

        Ok(Self {
            query_model: query_client,
            ranker_model: ranker_client,
            reranker_model: reranker_client,

            searcher: ArcSwap::from_pointee(initial_searcher),
            user_history: Arc::new(user_history),
            user_db: user_db,
            ranker_n_local_devices: ranker_n_local_devices,
            persisted_index_path: persisted_index_path.as_ref().to_path_buf(),
        })
    }

    pub fn get_query_models_path(&self) -> &str {
        self.query_model.get_models_path()
    }

    /// Queries TensorFlow Serving for the latest available Query and Ranker model versions
    /// and atomically updates the stored version numbers.
    /// Returns `(latest_query_version, latest_ranker_version)`.
    pub async fn update_latest_model_versions(
        &self,
    ) -> Result<(i64, i64, i64), Box<dyn std::error::Error + Send + Sync>> {

        //TODO: consider invoking these concurrently.  need to design failover for it.
        let query_ver = self.query_model.update_latest_model_version().await?;
        let ranker_ver = self.ranker_model.update_latest_model_version().await?;
        let reranker_ver = self.reranker_model.update_latest_model_version().await?;

        Ok((query_ver, ranker_ver, reranker_ver))
    }

    #[inline]
    pub async fn get_query_model_latest_version(&self) -> i64 {
        //self.query_model.get_latest_model_version()
        self.query_model.get_latest_model_version().await.expect("Error getting latest query model version")
    }

    #[inline]
    pub async fn get_ranker_model_latest_version(&self) -> i64 {
        self.ranker_model.get_latest_model_version().await.expect("Error getting latest ranker model version")
    }

    #[inline]
    pub async fn get_reranker_model_latest_version(&self) -> i64 {
        self.reranker_model.get_latest_model_version().await.expect("Error getting latest reranker model version")
    }

    pub async fn get_or_fetch_query_metadata(&self, query_model_version_choice: Option<VersionChoice>)
        -> Result<Arc<QueryModelMetadata>, Box<dyn std::error::Error + Send + Sync>> {

        self.query_model.get_or_fetch_metadata(query_model_version_choice).await
    }

    pub async fn get_or_fetch_ranker_metadata(&self, ranker_model_version_choice: Option<VersionChoice>)
        -> Result<Arc<RankerModelMetadata>, Box<dyn std::error::Error + Send + Sync>> {

        self.ranker_model.get_or_fetch_metadata(ranker_model_version_choice).await
    }

    pub async fn get_or_fetch_reranker_metadata(&self, reranker_model_version_choice: Option<i64>)
        -> Result<Arc<RerankerModelMetadata>, Box<dyn std::error::Error + Send + Sync>> {

        self.reranker_model.get_or_fetch_metadata(reranker_model_version_choice).await
    }

    pub async fn get_or_fetch_reranker_prompt_formatter(&self, reranker_model_version_choice: Option<i64>)
        -> Result<Arc<RerankerPromptFormatter>, Box<dyn std::error::Error + Send + Sync>> {

        self.reranker_model.get_or_fetch_prompt_formatter(reranker_model_version_choice).await
    }
    pub async fn get_or_fetch_reranker_bundle(&self, reranker_model_version_choice: Option<i64>)
        -> Result<Arc<RerankerBundle>, Box<dyn std::error::Error + Send + Sync>> {

        self.reranker_model.get_or_fetch_bundle(reranker_model_version_choice).await
    }

    pub async fn reload_embeddings(&self, movie_embeddings_uri: &str, num_candidates: usize) -> Result<(), Box<dyn std::error::Error>> {

        let uri_owned: String = movie_embeddings_uri.to_string();
        let path = self.persisted_index_path.to_owned();
        // CPU Bound: Building a usearch index is heavy math.
        // We MUST offload this to tokio's blocking thread pool so we don't
        // starve the async workers handling incoming gRPC requests.
        let new_searcher = tokio::task::spawn_blocking(move || {
            // temporarily, consuming twice as much RAM with current and new indexer
            Searcher::new(&uri_owned.as_str(), num_candidates, &path).map_err(|e| e.to_string())
        }).await??;

        // The Swap: This takes nanoseconds.
        // We drop the new instance into an Arc and swap the pointer.
        // Any request that starts *after* this line uses the new index.
        // Any request currently executing keeps using the old index until it finishes.
        self.searcher.store(Arc::new(new_searcher));

        Ok(())
    }

    pub async fn get_users_request(&self, user_ids: &[i32], timestamps: &[i64],
        query_model_version_choice: Option<VersionChoice>,
        ranker_model_version_choice: Option<VersionChoice>) -> Result<Request<UsersRequest>, Status> {
        let user_req_opt : Option<Request<UsersRequest>> = self.user_db.get_request(&user_ids,
            &timestamps, query_model_version_choice, ranker_model_version_choice);
        user_req_opt.ok_or_else(|| {
            Status::not_found("The requested user record could not be found")
        })
    }

    pub fn get_users_rank_only_request(&self, users_req : &UsersRequest, candidate_ids: &[i32],
        query_model_version_choice: Option<VersionChoice>,
        ranker_model_version_choice: Option<VersionChoice>) -> UsersRankOnlyRequest {

        //TODO: consider mapping Default version fallback to max version key in HashMap
        //   and if so, can get highest key in the metadata hashmap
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
            ranker_model_version: ranker_version_num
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
        ranker_model_version_choice: Option<VersionChoice>
    ) -> Result<RankedMovies, Status> {

        let _ranker_metadata = self.get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                eprintln!("Failed to fetch ranker metadata: {}", e);
                Status::internal(format!("Internal metadata error: {}", e))
            })?;
        //let num_catalog_users = ranker_metadata.num_catalog_users;

        let searcher = self.searcher.load();

        self._make_ranker_request_impl(
            user_ids,
            timestamps,
            user_embeddings,
            candidate_ids,
            &searcher,
            &self.user_history,
            ranker_model_version_choice
        ).await
    }

    pub async fn _make_ranker_request_impl(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        candidate_ids: &[i32],
        searcher: &Searcher,
        user_history: &UserHistory,
        ranker_model_version_choice: Option<VersionChoice>
    ) -> Result<RankedMovies, Status> {

        let n_users = user_ids.len();

        let ranker_metadata
            = self.get_or_fetch_ranker_metadata(ranker_model_version_choice.clone()).await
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

        //println!("about to create input graph arrays for ranker request");

        // Note: We removed the `&` prefixes here because the arguments are ALREADY references (slices)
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
            self.ranker_n_local_devices
        );

        let final_response = self.ranker_model.get_candidate_ranks(
            padded_super_graph_arrays, searcher.get_embed_len(), ranker_model_version_choice).await;

        match final_response {
            Ok(mut ranks) => {
                ranks.truncate(candidate_ids.len());

                Ok(RankedMovies {
                    // Convert slices back to owned Vecs ONLY when we absolutely have to
                    // for the protobuf struct payload
                    user_ids: user_ids.to_vec(),
                    movie_ids: candidate_ids.to_vec(),
                    scores: ranks,
                    k: ranker_metadata.num_candidates as u32
                })
            },
            Err(e) => {
                Err(Status::internal(format!("ranking request failed: {}", e)))
            }
        }
    }

    ///
    ///
    /// # Arguments
    ///
    /// * `user_ids`:
    /// * `timestamps`:
    /// * `user_embeddings`:
    /// * `candidate_ids`:
    /// * `ranker_model_version_choice`:
    ///
    /// returns: Result<<RankedMoviesAndRepr>, Status>
    /// scores shape is (n_users * num_candidates);
    ///  user_reprs shape is (n_users * out_features);
    ///  cand_reprs shape is (n_users * num_candidates * out_features);
    pub async fn _make_ranker_diagnostic_request(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        candidate_ids: &[i32],
        ranker_model_version_choice: Option<VersionChoice>
    ) -> Result<RankedMoviesAndRepr, Status> {

        let n_users = user_ids.len();

        let ranker_metadata = self.get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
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

        //println!("about to create input graph arrays for ranker request");

        // Note: We removed the `&` prefixes here because the arguments are ALREADY references (slices)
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
            self.ranker_n_local_devices
        );

        let final_response :  Result<(Vec<f32>, Vec<f32>, Vec<f32>), Box<dyn std::error::Error + Send + Sync>>
            = self.ranker_model.get_candidate_diagnostics(
            padded_super_graph_arrays, searcher.get_embed_len(), ranker_model_version_choice).await;

        /*
        // scores is shape (max_graphs * num_candidates) with padding piled up at end
        // user_reprs is shape (max_graphs * out_features) with padding piled up at end
        // cand_reprs is shape (max_graphs * num_candidates * out_features) with padding piled up at end
         */
        let num_candidates = ranker_metadata.num_candidates;
        let out_features = ranker_metadata.out_features;

        match final_response {
            Ok((mut scores, mut user_reprs, mut cand_reprs)) => {

                scores.truncate(n_users * num_candidates);
                user_reprs.truncate(n_users * out_features);
                cand_reprs.truncate(n_users * num_candidates * out_features);

                Ok(RankedMoviesAndRepr {
                    // Convert slices back to owned Vecs ONLY when we absolutely have to
                    // for the protobuf struct payload
                    user_ids: user_ids.to_vec(),
                    movie_ids: candidate_ids.to_vec(),
                    scores: scores,
                    user_reprs : user_reprs,
                    cand_reprs: cand_reprs,
                    k: ranker_metadata.num_candidates as u32
                })
            },
            Err(e) => {
                Err(Status::internal(format!("ranking diagnostic request failed: {}", e)))
            }
        }
    }

    pub fn _get_movies_embedding_catalog(&self) -> (Vec<f32>, usize) {
        let searcher = self.searcher.load();
        (searcher.get_movies_embedding_catalog_ref().clone(), searcher.get_offset_to_id())
    }

    pub fn _get_user_history(&self) -> Arc<UserHistory> {
        Arc::clone(&self.user_history)
    }
    pub fn _get_searcher(&self) -> Guard<Arc<Searcher>> {
        self.searcher.load()
    }

    pub async fn _predict_for_analysis(&self,
        user_reqs: UsersRequest,
        ann_res: ApproxNearestNeighborsResponse,
        searcher: &Searcher,
        user_history: &UserHistory,
        ) -> Result<Response<RankedMovies>, Status> {

        let user_ids = ann_res.user_ids;
        // length: n_users * embed_len
        let user_embeddings = ann_res.user_embeddings;
        // length: n_users * num_candidates
        let ann_movie_ids = ann_res.candidate_ids;

        let ranker_model_version_choice: Option<VersionChoice> = match user_reqs.ranker_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            None => None,
        };

        let mut ranked_movies = self._make_ranker_request_impl(
            &user_ids, &user_reqs.timestamps, &user_embeddings, &ann_movie_ids,
            searcher, user_history,
            ranker_model_version_choice.clone()).await?;

        let ranker_metadata = self.get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                // Optional: log it so you can see the error in your server console
                eprintln!("Failed to fetch ranker metadata: {}", e);
                // Convert to a gRPC Status
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let num_candidates = ranker_metadata.num_candidates;

        let (top_movie_ids, top_scores) = get_top_k_desc_scores(
            & mut ranked_movies.movie_ids, &mut ranked_movies.scores, num_candidates,
            ranker_metadata.top_k
        );

        Ok(Response::new( RankedMovies{
            user_ids: user_ids,
            movie_ids: top_movie_ids,
            scores: top_scores,
            k: ranker_metadata.top_k as u32,
        }))
    }

    async fn _predict(&self, req: Request<UsersRequest>) -> Result<Response<RankedMovies>, Status> {

        let user_reqs = req.into_inner();

        let ann_reqs = Request::new(user_reqs.clone());
        let ann_res: ApproxNearestNeighborsResponse = self._approx_nearest_neighbors(ann_reqs).await?.into_inner();

        // Extract the generated fields from the new protobuf response message
        let user_ids = ann_res.user_ids;
        // length: n_users * embed_len
        let user_embeddings = ann_res.user_embeddings;
        // length: n_users * num_candidates
        let ann_movie_ids = ann_res.candidate_ids;

        let ranker_model_version_choice: Option<VersionChoice> = match user_reqs.ranker_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            None => None,
        };

        //println!("_predict: n_users={}, num_ann_movies={}, num_candidates={}, embed_len={}, n_user_embeddings={}",
        //    user_ids.len(), ann_movie_ids.len()/user_ids.len(), self.ranker_model_metadata.num_candidates,
        //    self.ranker_model_metadata.embed_len,
        //    user_embeddings.len()/self.ranker_model_metadata.embed_len);

        let mut ranked_movies = self._make_ranker_request(
            &user_ids, &user_reqs.timestamps, &user_embeddings, &ann_movie_ids, ranker_model_version_choice.clone()).await?;

        let ranker_metadata = self.get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                // Optional: log it so you can see the error in your server console
                eprintln!("Failed to fetch ranker metadata: {}", e);
                // Convert to a gRPC Status
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let num_candidates = ranker_metadata.num_candidates;

        let (top_movie_ids, top_scores) = get_top_k_desc_scores(
            & mut ranked_movies.movie_ids, &mut ranked_movies.scores, num_candidates, ranker_metadata.top_k
        );

        Ok(Response::new( RankedMovies{
            user_ids: user_ids,
            movie_ids: top_movie_ids,
            scores: top_scores,
            k: ranker_metadata.top_k as u32,
        }))
    }

    /// returns user cand repre and cand repre and movies where the later 2 are sorted and trimmed to
    /// keep only self.top_k defined in orchestrator
    ///
    /// # Arguments
    ///
    /// * `req`:
    ///
    /// returns: Result<Response<RankedMoviesAndRepr>, Status>
    ///
    /// # Examples
    ///
    /// ```
    ///
    /// ```
    async fn _predict_diagnostic(&self, req: Request<UsersRequest>) -> Result<Response<RankedMoviesAndRepr>, Status> {

        let user_reqs = req.into_inner();

        let ann_reqs = Request::new(user_reqs.clone());
        let ann_res: ApproxNearestNeighborsResponse = self._approx_nearest_neighbors(ann_reqs).await?.into_inner();

        // Extract the generated fields from the new protobuf response message
        let user_ids = ann_res.user_ids;
        // length: n_users * embed_len
        let user_embeddings = ann_res.user_embeddings;
        // length: n_users * num_candidates
        let ann_movie_ids = ann_res.candidate_ids;

        let ranker_model_version_choice: Option<VersionChoice> = match user_reqs.ranker_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };

        // scores shape is    (n_users * num_candidates);
        // movie_ids is shape (n_users * num_candidates)
        // user_reprs shape is (n_users * out_features);
        // cand_reprs shape is (n_users * num_candidates * out_features);
        let mut ranked_movies_and_reprs = self._make_ranker_diagnostic_request(
            &user_ids, &user_reqs.timestamps, &user_embeddings, &ann_movie_ids, ranker_model_version_choice.clone()).await?;

        let ranker_metadata = self.get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                // Optional: log it so you can see the error in your server console
                eprintln!("Failed to fetch ranker metadata: {}", e);
                // Convert to a gRPC Status
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let num_candidates = ranker_metadata.num_candidates;
        let out_features = ranker_metadata.out_features;

        let n_users = user_ids.len();

        debug_assert_eq!(ranked_movies_and_reprs.movie_ids.len(),  n_users * num_candidates);
        debug_assert_eq!(ranked_movies_and_reprs.scores.len(), n_users * num_candidates);
        debug_assert_eq!(ranked_movies_and_reprs.cand_reprs.len(), n_users * num_candidates * out_features);
        debug_assert_eq!(ranked_movies_and_reprs.user_reprs.len(), n_users  * out_features);

        let (top_movie_ids, top_scores, top_cand_repr) = get_top_k_desc_diagnostic(
            n_users,
            & mut ranked_movies_and_reprs.movie_ids, &mut ranked_movies_and_reprs.scores,
            & mut ranked_movies_and_reprs.cand_reprs,
            num_candidates, ranker_metadata.top_k, out_features
        );

        debug_assert_eq!(user_ids.len(), n_users);
        debug_assert_eq!(top_movie_ids.len(), ranker_metadata.top_k * n_users);
        debug_assert_eq!(top_scores.len(), ranker_metadata.top_k * n_users);
        debug_assert_eq!(top_cand_repr.len(), ranker_metadata.top_k * n_users * out_features);
        debug_assert_eq!(ranked_movies_and_reprs.user_reprs.len(), n_users  * out_features);

        Ok(Response::new( RankedMoviesAndRepr {
            user_ids: user_ids,
            movie_ids: top_movie_ids,
            scores: top_scores,
            user_reprs: ranked_movies_and_reprs.user_reprs,
            cand_reprs: top_cand_repr,
            k: ranker_metadata.top_k as u32,
        }))
    }

    /// given the UsersRequest, this method makes hard negative candidate lists for each user
    /// and scores the results using the ranker model.  The HardNegativeSamplingTransform
    /// should have num_candidates=ranker_num_candidates.  After scoring, the positive
    /// plus the top_k best scoring negatives become the candidate list returned by this method.
    /// The best scoring hard negatives
    /// are selected because they're harder to distinguish from the positive hence the reranker model
    /// will learn more from then.
    ///
    /// The results are for use in making the reranker training parquet file..
    ///
    ///
    /// # Arguments
    ///
    /// * `req`:
    /// * `query_movie_ids`:
    /// * `hard_negative_sampling`:
    /// * `seed`:
    ///
    /// returns: Result<Response<RankedMoviesAndRepr>, Status>
    pub async fn _negatives_diagnostic(&self, req: Request<UsersRequest>,
        query_movie_ids: &[i32],
        hard_negative_sampling: &HardNegativeSamplingTransform,
        seed: u64) -> Result<Response<RankedMoviesAndRepr>, Status> {

        let user_reqs = req.into_inner();
        let n_users = user_reqs.user_ids.len();

        if query_movie_ids.len() != n_users {
            Status::invalid_argument("query_movie_ids.len() must match the numbe of queries in req");
        }

        let ranker_model_version_choice: Option<VersionChoice> = match user_reqs.ranker_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };
        let ranker_metadata = self.get_or_fetch_ranker_metadata(
            ranker_model_version_choice.clone()).await
            .map_err(|e| {
                // Optional: log it so you can see the error in your server console
                eprintln!("Failed to fetch ranker metadata: {}", e);
                // Convert to a gRPC Status
                Status::internal(format!("Internal metadata error: {}", e))
            })?;
        let ranker_batch_size = ranker_metadata.batch_size;
        let num_candidates = ranker_metadata.num_candidates;
        let out_features = ranker_metadata.out_features;
        let ranker_top_k = ranker_metadata.top_k;

        debug_assert_eq!(num_candidates,  hard_negative_sampling.num_candidates());

        let query_model_version_choice: Option<VersionChoice> = match user_reqs.query_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };
        // Get user_embeddings from TFS Query model.  flattenend into a single array
        // length is n_users * embed_len
        let user_embeddings : Vec<f32> = self.query_model.get_users_embeddings(user_reqs.clone(),
            query_model_version_choice).await
            .map_err(|e| Status::internal(format!("user embedding: {}", e)))?;

        let mut final_user_ids: Vec<i32> = Vec::with_capacity(n_users);
        let mut final_candidate_ids: Vec<i32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * ranker_top_k);
        let mut final_user_reprs: Vec<f32> = Vec::with_capacity(n_users * out_features);
        let mut final_cand_reprs: Vec<f32> = Vec::with_capacity(n_users * ranker_top_k * out_features);

        let user_embed_len = ranker_metadata.embed_len;

        for (_i, start) in (0..n_users).step_by(ranker_batch_size).enumerate() {

            let end = (start + ranker_batch_size).min(n_users);

            let chunk_users = &user_reqs.user_ids[start..end];
            let chunk_timestamps = &user_reqs.timestamps[start..end];
            let chunk_movies = &query_movie_ids[start..end];
            let chunk_embeddings = &user_embeddings[start * user_embed_len..end * user_embed_len];

            let n_users_i = end - start;

            // get negatives
            let sampled_candidates  =
                hard_negative_sampling.sample_candidates_with_pos(
                    chunk_users,
                    chunk_movies,
                    chunk_timestamps,
                    seed,
                    false
                ).expect("Error creating hard negative samples");

            debug_assert_eq!(sampled_candidates.candidate_ids.len(),  n_users);
            debug_assert_eq!(sampled_candidates.candidate_ids[0].len(),  hard_negative_sampling.num_candidates());

            let min_valid_movie_id = self.searcher.load().get_offset_to_id() as i32;
            for (u_idx, row) in sampled_candidates.candidate_ids.iter().enumerate() {
                if let Some((c_idx, bad_id)) = row
                    .iter()
                    .copied()
                    .enumerate()
                    .find(|&(_, id)| id < min_valid_movie_id)
                {
                    eprintln!(
                        "[DEBUG _negatives_diagnostic] bad candidate_id={bad_id} at row={u_idx}, col={c_idx} \
             (user_id={}, pos_movie_id={}, ts={}, min_valid_movie_id={min_valid_movie_id}); \
             full_row={row:?}",
                        chunk_users[u_idx], chunk_movies[u_idx], chunk_timestamps[u_idx]
                    );
                    break;
                }
            }

            // the resulting list of candidates has the positives in position 0 followed by the negatives.
            // we do not need shuffling since we are getting inference data to write to the parquet files.
            // we let the downstream reranker shuffle their positions.
            let candidate_ids: Vec<i32> = sampled_candidates.candidate_ids.iter().flatten().copied().collect();

            // scores shape is    (n_users * num_candidates);
            // movie_ids is shape (n_users * num_candidates)
            // user_reprs shape is (n_users * out_features);
            // cand_reprs shape is (n_users * num_candidates * out_features);
            let ranked_movies_and_reprs = self._make_ranker_diagnostic_request(
                chunk_users, chunk_timestamps,
                chunk_embeddings,
                &candidate_ids,
                ranker_model_version_choice.clone()).await?;

            debug_assert_eq!(ranked_movies_and_reprs.movie_ids.len(),  n_users_i * num_candidates);
            debug_assert_eq!(ranked_movies_and_reprs.scores.len(), n_users_i * num_candidates);
            debug_assert_eq!(ranked_movies_and_reprs.cand_reprs.len(), n_users_i * num_candidates * out_features);
            debug_assert_eq!(ranked_movies_and_reprs.user_reprs.len(), n_users_i  * out_features);

            // the negatives we want to keep are the highest scoring negatives as those are harder to distinguish
            // from the positive.

            // for each user we keep the first item because it is "positive".
            // for the remaining num_candidates - 1 for each user, we keep the top_k-1.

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
            debug_assert_eq!(ranked_movies_and_reprs.user_reprs.len(), n_users_i  * out_features);

            final_user_ids.extend_from_slice(&ranked_movies_and_reprs.user_ids);
            final_candidate_ids.extend_from_slice(&top_movie_ids);
            final_scores.extend_from_slice(&top_scores);
            final_user_reprs.extend_from_slice(&ranked_movies_and_reprs.user_reprs);
            final_cand_reprs.extend_from_slice(&top_cand_repr);

        }

        Ok(Response::new( RankedMoviesAndRepr {
            user_ids: final_user_ids,
            movie_ids: final_candidate_ids,
            scores: final_scores,
            user_reprs: final_user_reprs,
            cand_reprs: final_cand_reprs,
            k: ranker_top_k as u32,
        }))
    }



    pub async fn _approx_nearest_neighbors(&self, req: Request<UsersRequest>)
        -> Result<Response<ApproxNearestNeighborsResponse>, Status> {

        let searcher = self.searcher.load();
        self._approx_nearest_neighbors_impl(
            req,
            None,
            &self.user_history,
            &searcher,
        ).await
    }


    /// for convenience of test and analysis methods to plug in other components outside of orchestrator's
    pub async fn _get_approx_nearest_neighbors(&self,
        user_ids: &[i32],
        timestamps: &[i64],
        user_embeddings: &[f32],
        user_history: &UserHistory,
        searcher: &Searcher,
        num_candidates: usize, // for the ANN saarch k
    ) -> Result<Response<Vec<i32>>, Status> {

        //let _embed_len = user_embeddings.len() / users_req.user_ids.len();
        //println!("_ann: n_users={}, user_embed.len={}, _embed_len={}", users_req.user_ids.len(), user_embeddings.len(), _embed_len);

        // length is n_users
        let n_hists : Vec<usize> = user_history.get_history_count_before_timestamp(
            &user_ids, &timestamps
        );

        //TODO: consider limiting this to keep the search quick:
        let max_n_hist : usize = *(n_hists.iter().max().unwrap());

        // history is length n_users * max_n_hist
        let (history, _ratings) : (Vec<i32>, Vec<i32>) = user_history.get_history_before_timestamp(
            &user_ids, &timestamps, max_n_hist, true);

        // Pre-allocate the exact size needed for the final flattened candidates
        let mut final_candidates: Vec<i32> = Vec::with_capacity(user_ids.len() * num_candidates);

        // choose more than num_candidates to choose only unseen from them, then rank for top num_candidates
        let _n_srch : usize = min(num_candidates + max_n_hist, searcher.get_num_catalog_movies());
        let n_srch = Some(_n_srch);

        let nearest : Vec<Matches>
            = searcher.search(&user_embeddings, n_srch)
            .map_err(|e| Status::internal(format!("Vector search failed: {}", e)))?;

        let offset_to_id : i32 = searcher.get_offset_to_id() as i32;

        for i in 0..nearest.len() {
            // final_candidates length is n_users * n_srch
            // candidate_ids are in "reference frame" of 0 to num_catalog_movies  - 1, so translate to
            // reference frame num_catalog_users + 1 to num_catalog_users + 1 + num_catalog_movies
            let raw_candidate_ids: Vec<i32> = nearest[i].keys
                .iter()
                .map(|x| *x as i32 + offset_to_id)
                .collect();

            let _distances = &nearest[i].distances;
            //let user_id = users_req.user_ids[i];

            let hist_start = i * max_n_hist;
            let hist_end = hist_start + max_n_hist;

            let watched_set: HashSet<i32> = history[hist_start..hist_end].iter().copied().collect();

            // Filter out watched movies
            let mut unwatched: Vec<i32> = raw_candidate_ids.iter()
                .copied()
                .filter(|id| !watched_set.contains(id))
                .collect();

            // unwatched will be < k or >= k

            // Backfill if we filtered out too many
            if unwatched.len() < num_candidates {
                let n_backfill = num_candidates - unwatched.len();

                // NOTE: Backfilling with history means injecting watched movies.
                // If you have a padding ID (like 0) or popular fallback catalog IDs, use those instead.
                unwatched.extend(
                    history[hist_start..hist_end].iter().take(n_backfill).copied()
                );
            }

            // Ensure we have exactly k items for this user
            unwatched.truncate(num_candidates);

            // Append this user's fixed-length candidates into the final flat vector
            final_candidates.extend_from_slice(&unwatched);
        }

        Ok(Response::new(final_candidates))
    }

    /// for convenience of test and analysis methods to plug in other componenets outside of orchestrator's
    pub async fn _approx_nearest_neighbors_impl(&self,
        req: Request<UsersRequest>,
        _original_user_ids: Option<&[i32]>, // can be None.  used to allow cold_start user_ids to use watch history of the origial ids....purely an analysis use...
        user_history: &UserHistory,
        searcher: &Searcher,
        ) -> Result<Response<ApproxNearestNeighborsResponse>, Status> {

        let users_req = req.into_inner();

        let n_users = users_req.user_ids.len();

        let query_model_version_choice: Option<VersionChoice> = match users_req.query_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };
        let ranker_model_version_choice: Option<VersionChoice> = match users_req.ranker_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };

        // Get user_embeddings from TFS Query model.  flattenend into a single array
        // length is n_users * embed_len
        let user_embeddings : Vec<f32> = self.query_model.get_users_embeddings(users_req.clone(),
            query_model_version_choice).await
            .map_err(|e| Status::internal(format!("user embedding: {}", e)))?;

        //let _embed_len = user_embeddings.len() / users_req.user_ids.len();
        //println!("_ann: n_users={}, user_embed.len={}, _embed_len={}", users_req.user_ids.len(), user_embeddings.len(), _embed_len);

        let user_ids0: &[i32] = match _original_user_ids {
            Some(slice) => {
                assert_eq!(slice.len(), n_users,
                    "_original_user_ids length ({}) must match users_req.user_ids length ({})",
                        slice.len(), n_users
                );
                slice
            }
            None => &users_req.user_ids,
        };

        // length is n_users
        let n_hists : Vec<usize> = user_history.get_history_count_before_timestamp(
            &user_ids0, &users_req.timestamps
        );

        let ranker_metadata = self.get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                // Optional: log it so you can see the error in your server console
                eprintln!("Failed to fetch ranker metadata: {}", e);
                // Convert to a gRPC Status
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        // get the searcher k if present, else default is num_candidates
        let k: Option<usize> = users_req.k.map(|val| val as usize);
        let k = k.unwrap_or(ranker_metadata.num_candidates);

        //TODO: consider limiting this to keep the search quick:
        let max_n_hist : usize = *(n_hists.iter().max().unwrap());

        let num_catalog_users = ranker_metadata.num_catalog_users as i32;

        // history is length n_users * max_n_hist
        let (history, _ratings) : (Vec<i32>, Vec<i32>) = user_history.get_history_before_timestamp(
            &user_ids0, &users_req.timestamps, max_n_hist, true);

        // Pre-allocate the exact size needed for the final flattened candidates
        let mut final_candidates: Vec<i32> = Vec::with_capacity(n_users * k);

        // choose more than num_candidates to choose only unseen from them, then rank for top num_candidates
        let _n_srch : usize = min(k + max_n_hist, searcher.get_num_catalog_movies());
        let n_srch = Some(_n_srch);

        let nearest : Vec<Matches>
            = searcher.search(&user_embeddings, n_srch)
            .map_err(|e| Status::internal(format!("Vector search failed: {}", e)))?;

        for i in 0..nearest.len() {
            // final_candidates length is n_users * n_srch
            // candidate_ids are in "reference frame" of 0 to num_catalog_movies  - 1, so translate to
            // reference frame num_catalog_users + 1 to num_catalog_users + 1 + num_catalog_movies
            let raw_candidate_ids: Vec<i32> = nearest[i].keys
                .iter()
                .map(|x| *x as i32 + 1 + num_catalog_users)
                .collect();

            let _distances = &nearest[i].distances;
            //let user_id = users_req.user_ids[i];

            let hist_start = i * max_n_hist;
            let hist_end = hist_start + max_n_hist;

            let watched_set: HashSet<i32> = history[hist_start..hist_end].iter().copied().collect();

            // Filter out watched movies
            let mut unwatched: Vec<i32> = raw_candidate_ids.iter()
                .copied()
                .filter(|id| !watched_set.contains(id))
                .collect();

            // unwatched will be < k or >= k

            // Backfill if we filtered out too many
            if unwatched.len() < k {
                let n_backfill = k - unwatched.len();

                // NOTE: Backfilling with history means injecting watched movies.
                // If you have a padding ID (like 0) or popular fallback catalog IDs, use those instead.
                unwatched.extend(
                    history[hist_start..hist_end].iter().take(n_backfill).copied()
                );
            }

            // Ensure we have exactly k items for this user
            unwatched.truncate(k);

            // Append this user's fixed-length candidates into the final flat vector
            final_candidates.extend_from_slice(&unwatched);
        }

        Ok(Response::new(ApproxNearestNeighborsResponse {
            user_ids: Vec::from(user_ids0), // Use the extracted field directly
            user_embeddings,
            candidate_ids: final_candidates,
        }))
    }

}

#[tonic::async_trait]
impl RecommenderService for Orchestrator {

    /// given UserRequest, gets the k approximate nearest neighbors for user,
    /// where
    /// k is min(self.ranker_model_metadata.num_candidates + max_n_hist, searcher.get_num_catalog_movies())
    /// to attempt to get enough unwateched movies for downstream scoring.
    ///
    /// # Arguments
    ///
    /// * `req`:
    ///
    /// returns: Result<Response<AppriximateNearestNeighborResponse>, Status>
    ///
    /// # Examples
    ///
    /// ```
    ///
    /// ```
    async fn approx_nearest_neighbors(&self, req: Request<UsersRequest>) -> Result<Response<ApproxNearestNeighborsResponse>, Status> {
        self._approx_nearest_neighbors(req).await
    }

    /// predicts top_k movies for a user and returns them as a pairs of movie_id and
    /// cosine similarity distance sorted ascending by increasing distances.
    ///
    /// # Arguments
    ///
    /// * `req`: user identity and timestamp with enrichment such as gender, age, and occupation.
    ///
    /// returns: Result<Response<RankedMovies>, Status>
    ///   top_k  pairs of movie_id and cosine similarity distance sorted ascending by increasing distances
    ///
    /// # Examples
    ///
    async fn predict(&self, req: Request<UsersRequest>) -> Result<Response<RankedMovies>, Status> {

        let user_reqs = req.into_inner();

        let n_users = user_reqs.user_ids.len();

        let ranker_model_version_choice: Option<VersionChoice> = match user_reqs.ranker_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };
        let ranker_metadata = self.get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                // Optional: log it so you can see the error in your server console
                eprintln!("Failed to fetch ranker metadata: {}", e);
                // Convert to a gRPC Status
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let batch_size : usize = ranker_metadata.batch_size;

        //println!("batch_size={}, n_users={}", batch_size, n_users);

        if n_users == batch_size {
            return self._predict(Request::new(user_reqs.clone())).await;
        }

        // reserve response arrays:
        let mut final_candidate_ids: Vec<i32> = Vec::with_capacity(n_users * ranker_metadata.num_candidates);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * ranker_metadata.num_candidates);

        for i0 in (0..n_users).step_by(batch_size) {

            let i1 = std::cmp::min(i0 + batch_size, n_users);

            // make a new UsersRequest from the user data from i0 to i1
            let req_i = UsersRequest {
                user_ids : user_reqs.user_ids[i0..i1].to_vec(),
                genders : user_reqs.genders[i0..i1].to_vec(),
                occupations : user_reqs.occupations[i0..i1].to_vec(),
                ages : user_reqs.ages[i0..i1].to_vec(),
                timestamps : user_reqs.timestamps[i0..i1].to_vec(),
                n_users : (i1 - i0) as u32,
                k : Some(ranker_metadata.top_k as u32), // defaults to num_candidates of ranker model.  could set it to query model k_retrieval
                query_model_version: user_reqs.query_model_version,
                ranker_model_version: user_reqs.ranker_model_version
            };

            let resp_i = self._predict(Request::new(req_i)).await?;
            let ranked_movies_i = resp_i.into_inner();

            final_candidate_ids.extend(ranked_movies_i.movie_ids);
            final_scores.extend(ranked_movies_i.scores);
        }

        Ok(Response::new( RankedMovies{
            user_ids: user_reqs.user_ids,
            movie_ids: final_candidate_ids,
            scores: final_scores,
            k: ranker_metadata.top_k as u32
        }))
    }

    ///  returns top_k scores, movies and the GatV2 user and cand representations.
    /// scores shape is    (n_users * top_k);
    //   movie_ids is shape (n_users * top_k)
    //    user_reprs shape is (n_users * top_k);
    //     cand_reprs shape is (n_users * top_k * out_features);
    /// # Arguments
    ///
    /// * `req`:
    ///
    /// returns: Result<Response<RankedMoviesAndRepr>, Status>
    async fn predict_diagnostic(&self, req: Request<UsersRequest>) -> Result<Response<RankedMoviesAndRepr>, Status> {

        let user_reqs = req.into_inner();

        let n_users = user_reqs.user_ids.len();

        let ranker_model_version_choice: Option<VersionChoice> = match user_reqs.ranker_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };
        let ranker_metadata = self.get_or_fetch_ranker_metadata(ranker_model_version_choice.clone())
            .await
            .map_err(|e| {
                // Optional: log it so you can see the error in your server console
                eprintln!("Failed to fetch ranker metadata: {}", e);
                // Convert to a gRPC Status
                Status::internal(format!("Internal metadata error: {}", e))
            })?;

        let batch_size : usize = ranker_metadata.batch_size;

        //println!("batch_size={}, n_users={}", batch_size, n_users);

        if n_users == batch_size {
            return self._predict_diagnostic(Request::new(user_reqs.clone())).await;
        }

        let top_k = ranker_metadata.top_k;

        // reserve response arrays:
        let mut final_candidate_ids: Vec<i32> = Vec::with_capacity(n_users * top_k);
        let mut final_scores: Vec<f32> = Vec::with_capacity(n_users * top_k);
        let mut final_user_repr: Vec<f32> = Vec::with_capacity(n_users * ranker_metadata.out_features);
        let mut final_cand_repr: Vec<f32> = Vec::with_capacity(n_users * top_k * ranker_metadata.out_features);

        let mut _n_users_total = 0;
        for i0 in (0..n_users).step_by(batch_size) {

            let i1 = std::cmp::min(i0 + batch_size, n_users);

            let _n_users = i1 - i0;

            // make a new UsersRequest from the user data from i0 to i1
            let req_i = UsersRequest {
                user_ids : user_reqs.user_ids[i0..i1].to_vec(),
                genders : user_reqs.genders[i0..i1].to_vec(),
                occupations : user_reqs.occupations[i0..i1].to_vec(),
                ages : user_reqs.ages[i0..i1].to_vec(),
                timestamps : user_reqs.timestamps[i0..i1].to_vec(),
                n_users : (i1 - i0) as u32,
                k : None, // defaults to num_candidates of ranker model.  could set it to query model k_retrieval
                query_model_version: user_reqs.query_model_version,
                ranker_model_version: user_reqs.ranker_model_version
            };

            // top_k results + diagnostic reprs
            let resp_i = self._predict_diagnostic(Request::new(req_i)).await?;
            let ranked_movies_i = resp_i.into_inner();

            debug_assert_eq!(ranked_movies_i.k as usize, top_k);
            debug_assert_eq!(ranked_movies_i.movie_ids.len(), _n_users * top_k);

            final_candidate_ids.extend(ranked_movies_i.movie_ids);
            final_scores.extend(ranked_movies_i.scores);
            final_user_repr.extend(ranked_movies_i.user_reprs);
            final_cand_repr.extend(ranked_movies_i.cand_reprs);

            _n_users_total = _n_users_total + _n_users;
        }

        debug_assert_eq!(n_users, _n_users_total);

        debug_assert_eq!(final_candidate_ids.len(), n_users * top_k);
        debug_assert_eq!(final_scores.len(), n_users * top_k);
        debug_assert_eq!(final_user_repr.len(), n_users * ranker_metadata.out_features);
        debug_assert_eq!(final_cand_repr.len(), n_users * top_k * ranker_metadata.out_features);

        Ok(Response::new( RankedMoviesAndRepr {
            user_ids: user_reqs.user_ids,
            movie_ids: final_candidate_ids,
            scores: final_scores,
            user_reprs: final_user_repr,
            cand_reprs: final_cand_repr,
            k: top_k as u32
        }))
    }

    async fn rank_only_return_all(&self, request: Request<RankOnlyRequest>) -> Result<Response<RankedMovies>, Status> {

        /*
        RankOnlyRequest has:
            pub user_id: i32,
            pub timestamp: i64,
            pub candidate_ids: ::prost::alloc::vec::Vec<i32>,
         */
        let rank_req = request.into_inner();

        let user_ids = vec![rank_req.user_id];
        let timestamps = vec![rank_req.timestamp];

        let ranker_model_version_choice: Option<VersionChoice> = match rank_req.ranker_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };
        let query_model_version_choice: Option<VersionChoice> = match rank_req.query_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };

        // populate a UserRequest with age, gender and occupation.  The UserRequest is needed to get a user_embedding
        let user_req_opt : Option<Request<UsersRequest>> = self.user_db.get_request(
            &user_ids, &timestamps, query_model_version_choice.clone(), ranker_model_version_choice.clone());
        assert!(user_req_opt.is_some(), "User ID {} should exist in database", rank_req.user_id);

        let request = user_req_opt.ok_or_else(|| {
            Status::invalid_argument("None of the requested user IDs were found or valid")
        })?;

        // 3. Extract the underlying UsersRequest message from the gRPC wrapper
        let users_request = request.into_inner();

        let user_embeddings = self.query_model.get_users_embeddings(users_request,
            query_model_version_choice).await
            .map_err(|e| Status::internal(format!("user embedding: {}", e)))?;

        let ranked_movies =
            self._make_ranker_request(&user_ids, &timestamps,
            &user_embeddings, &rank_req.candidate_ids, ranker_model_version_choice).await?;

        Ok(Response::new( ranked_movies))
    }

    async fn ranks_only(&self, request: Request<UsersRankOnlyRequest>) -> Result<Response<RankedMovies>, Status> {

        let rank_req = request.into_inner();
        let user_ids = rank_req.user_ids;
        let timestamps = rank_req.timestamps;

        let query_model_version_choice: Option<VersionChoice> = match rank_req.query_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };
        let ranker_model_version_choice: Option<VersionChoice> = match rank_req.ranker_model_version {
            Some(v) => Some(VersionChoice::Version(v)),
            _ => None
        };

        // populate a UserRequest with age, gender and occupation.  The UserRequest is needed to get a user_embedding
        let user_req_opt : Option<Request<UsersRequest>> = self.user_db.get_request(
            &user_ids, &timestamps, query_model_version_choice.clone(), ranker_model_version_choice.clone());

        let request = user_req_opt.ok_or_else(|| {
            Status::invalid_argument("None of the requested user IDs were found or valid")
        })?;

        //DEBUG
        //println!("about to request user embeddings");
        let users_request = request.into_inner();
        let user_embeddings = self.query_model.get_users_embeddings(users_request,
            query_model_version_choice).await
            .map_err(|e| Status::internal(format!("user embedding: {}", e)))?;

        let ranked_movies =
            self._make_ranker_request(&user_ids, &timestamps,
                &user_embeddings, &rank_req.candidate_ids, ranker_model_version_choice).await?;

        Ok(Response::new( ranked_movies))
    }

    async fn predict_and_rerank(&self, req: Request<UsersRequest>) -> Result<Response<RerankResponse>, Status> {

        let user_reqs : UsersRequest = req.into_inner();

        let ranker_version_num: i64 = match user_reqs.ranker_model_version {
            Some(v) => v,
            _ => self.get_ranker_model_latest_version(),
        };

        let ranker_metadata = self.get_or_fetch_ranker_metadata(
            Some(VersionChoice::Version(ranker_version_num))
        ).await.expect("Error while fetching ranker metadata");

        let reranker_bundle = self.get_or_fetch_reranker_bundle(Some(ranker_version_num))
            .await.expect("Error while getting reranker bundle");

        let reranker_metadata = reranker_bundle.metadata;

        let prompt_formatter = reranker_bundle.prompt_formatter;

        let tokenizer = reranker_bundle.tokenizer;

        let n_users = user_reqs.user_ids.len();
        let ranker_batch_size = ranker_metadata.batch_size;

        for (_i, start) in (0..n_users).step_by(ranker_batch_size).enumerate() {
            let end = (start + ranker_batch_size).min(n_users);

            let n_users_i = end - start;

            // make a new UsersRequest from the user data from i0 to i1
            let req_i = UsersRequest {
                user_ids : user_reqs.user_ids[start..end].to_vec(),
                genders : user_reqs.genders[start..end].to_vec(),
                occupations : user_reqs.occupations[start..end].to_vec(),
                ages : user_reqs.ages[start..end].to_vec(),
                timestamps : user_reqs.timestamps[start..end].to_vec(),
                n_users : n_users_i as u32,
                k : Some(ranker_metadata.top_k as u32), // defaults to num_candidates of ranker model.  could set it to query model k_retrieval
                query_model_version: user_reqs.query_model_version,
                ranker_model_version: user_reqs.ranker_model_version
            };

            let resp_i = self.predict_diagnostic(Request::new(req_i)).await?;
            let ranked = resp_i.into_inner();

            debug_assert_eq!(ranked.movie_ids.len(), n_users_i * ranker_metadata.top_k);
            debug_assert_eq!(ranked.scores.len(), n_users_i * ranker_metadata.top_k);
            debug_assert_eq!(ranked.user_reprs.len(), n_users_i * ranker_metadata.top_k);
            debug_assert_eq!(ranked.cand_reprs.len(),
                n_users * ranker_metadata.top_k * ranker_metadata.out_features);

            let formatted_batch : FormattedBatch = prompt_formatter.format_batch_from_padded_f32(
                /*
                user_ids: &[i32],
                movie_ids: &[i32],
                timestamps: &[i64],
                hist_movie_ids: &[i32],
                hist_ratings: &[f32],
                hist_timestamps: &[i64],
                hist_width: usize,
                pad_value: i32,
                candidate_ids_batch: &[i32],
                candidate_scores_batch: &[f32],
                user_embeddings_batch: &[f32],
                candidate_embeddings_batch: &[f32],
                row_indices: &[u64],
                seed: u64,
                training: bool,
                preserve_positive: bool,
                 */
            );

            // TODO: kept_indices get passed along to the reranker.
            //       The skipped are cold starts having no history
            //       and so, decide if the final response should have
            //       the ranker ids and results returned
            //       and in that case, there should be a vector of indicators ls length n_users
            //       which have a 0 when reranker was not used.
            //       the indicators could be in a compressed representation instead.

            let rerank_req = Request::new(
                RerankRequest{
                    n_users: 0,
                    top_k: 0,
                    prompts: vec![],
                    candidate_ids: vec![],
                    user_reprs: vec![],
                    cand_reprs: vec![],
                }
            );

            let reranker = self.rerank(rerank_req).await.expect("Error while reranking");

        }

        todo!()
    }

    async fn rerank(&self, _request: Request<RerankRequest>) -> Result<Response<RerankResponse>, Status> {
        todo!()
    }
}
