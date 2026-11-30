use std::ops::Range;
use std::sync::Arc;

use arrow_array::{FixedSizeListArray, Int32Array, Int64Array};
use arrow_schema::DataType;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::stream::StreamExt;
use futures::FutureExt;
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::async_reader::{
    AsyncFileReader, MetadataSuffixFetch, ParquetRecordBatchStreamBuilder,
};
use parquet::errors::ParquetError;
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};
use rayon::prelude::*;

use crate::util;

fn to_parquet_err(e: object_store::Error) -> ParquetError {
    ParquetError::External(Box::new(e))
}

#[derive(Clone, Debug)]
struct ObjectStoreReader {
    store: Arc<dyn ObjectStore>,
    path: Path,
}

impl ObjectStoreReader {
    fn new(store: Arc<dyn ObjectStore>, path: Path) -> Self {
        Self { store, path }
    }
}

impl AsyncFileReader for ObjectStoreReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        async move {
            self.store
                .get_range(&self.path, range)
                .await
                .map_err(to_parquet_err)
        }
            .boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        async move {
            self.store
                .get_ranges(&self.path, &ranges)
                .await
                .map_err(to_parquet_err)
        }
            .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        async move {
            let metadata = ParquetMetaDataReader::new()
                .with_arrow_reader_options(options)
                .load_via_suffix_and_finish(self)
                .await?;
            Ok(Arc::new(metadata))
        }
            .boxed()
    }
}

impl MetadataSuffixFetch for &mut ObjectStoreReader {
    fn fetch_suffix(&mut self, suffix: usize) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        let options = GetOptions {
            range: Some(GetRange::Suffix(suffix as u64)),
            ..Default::default()
        };
        async move {
            let resp = self
                .store
                .get_opts(&self.path, options)
                .await
                .map_err(to_parquet_err)?;
            resp.bytes().await.map_err(to_parquet_err)
        }
            .boxed()
    }
}

#[derive(Clone, Default)]
pub struct RecommendedMovies {
    pub movie_ids: Vec<i32>,
    pub timestamps: Vec<i64>,
    pub num_users: usize,
    pub pad_value: i32,
    pub ts_pad_value: i64,
}

impl RecommendedMovies {
    /// Number of recommendation slots per user (0 if `num_users == 0`).
    #[inline]
    pub fn row_length(&self) -> usize {
        if self.num_users == 0 {
            0
        } else {
            self.movie_ids.len() / self.num_users
        }
    }

    /// Equivalent to Python `RecommendedMovies.get_all_recommended_movies(user_id=user_ids)`.
    /// Returns each user's valid (non-pad) recommended movie IDs ordered by decreasing score.
    pub fn get_all_recommended_movies(&self, user_ids: &[i32]) -> Vec<Vec<i32>> {
        let num_movies = self.row_length();
        if num_movies == 0 {
            return vec![Vec::new(); user_ids.len()];
        }

        user_ids
            .par_iter()
            .map(|&uid| {
                if uid < 1 || (uid as usize) > self.num_users {
                    return Vec::new();
                }
                let user_idx = (uid - 1) as usize;
                let start = user_idx * num_movies;
                let end = start + num_movies;
                self.movie_ids[start..end]
                    .iter()
                    .copied()
                    .filter(|&m| m != self.pad_value)
                    .collect()
            })
            .collect()
    }

    /// Returns up to `top_k` unseen recommended movies (`timestamp > target_ts`) per user,
    /// ordered by decreasing similarity score, padded at the right with `self.pad_value` (-1).
    pub fn get_unseen_movies(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        top_k: usize,
    ) -> Vec<i32> {
        assert_eq!(
            user_ids.len(),
            timestamps.len(),
            "user_ids.len() ({}) must match timestamps.len() ({})",
            user_ids.len(),
            timestamps.len()
        );
        assert_eq!(
            self.movie_ids.len(),
            self.timestamps.len(),
            "movie_ids.len() ({}) must match timestamps.len() ({})",
            self.movie_ids.len(),
            self.timestamps.len()
        );

        let num_movies = self.row_length();
        if top_k > num_movies {
            panic!(
                "top_k ({}) must be <= the number of recommendations per user ({})",
                top_k, num_movies
            );
        }

        let n_requests = user_ids.len();
        let mut ret_movie_ids = vec![self.pad_value; n_requests * top_k];
        if top_k == 0 || num_movies == 0 {
            return ret_movie_ids;
        }

        for (i, (&target_uid, &target_ts)) in user_ids.iter().zip(timestamps.iter()).enumerate() {
            if target_uid < 1 || (target_uid as usize) > self.num_users {
                continue;
            }
            let user_idx = (target_uid - 1) as usize;

            let start_idx = user_idx * num_movies;
            let end_idx = start_idx + num_movies;

            let user_movies = &self.movie_ids[start_idx..end_idx];
            let user_timestamps = &self.timestamps[start_idx..end_idx];

            let out_offset = i * top_k;
            let mut count = 0;

            for j in 0..num_movies {
                if count >= top_k {
                    break;
                }
                if user_movies[j] != self.pad_value && user_timestamps[j] > target_ts {
                    ret_movie_ids[out_offset + count] = user_movies[j];
                    count += 1;
                }
            }
        }

        ret_movie_ids
    }

    /// Returns up to `worst_unseen_k` unseen recommended movies (`timestamp > target_ts`) per user,
    /// starting from the end of the recommendation list (lowest similarity score first),
    /// padded at the right with `self.pad_value` (-1).
    pub fn get_lowest_scoring_unseen_movies(
        &self,
        user_ids: &[i32],
        timestamps: &[i64],
        worst_unseen_k: usize,
    ) -> Vec<i32> {
        assert_eq!(
            user_ids.len(),
            timestamps.len(),
            "user_ids.len() ({}) must match timestamps.len() ({})",
            user_ids.len(),
            timestamps.len()
        );
        assert_eq!(
            self.movie_ids.len(),
            self.timestamps.len(),
            "movie_ids.len() ({}) must match timestamps.len() ({})",
            self.movie_ids.len(),
            self.timestamps.len()
        );

        let num_movies = self.row_length();
        if worst_unseen_k > num_movies {
            panic!(
                "worst_unseen_k ({}) must be <= recommendations per user ({})",
                worst_unseen_k, num_movies
            );
        }

        let n_requests = user_ids.len();
        let mut ret_movie_ids = vec![self.pad_value; n_requests * worst_unseen_k];
        if worst_unseen_k == 0 || num_movies == 0 {
            return ret_movie_ids;
        }

        for (i, (&target_uid, &target_ts)) in user_ids.iter().zip(timestamps.iter()).enumerate() {
            if target_uid < 1 || (target_uid as usize) > self.num_users {
                continue;
            }
            let user_idx = (target_uid - 1) as usize;

            let start_idx = user_idx * num_movies;
            let end_idx = start_idx + num_movies;

            let user_movies = &self.movie_ids[start_idx..end_idx];
            let user_timestamps = &self.timestamps[start_idx..end_idx];

            let out_offset = i * worst_unseen_k;
            let mut count = 0;

            for j in (0..num_movies).rev() {
                if count >= worst_unseen_k {
                    break;
                }
                if user_movies[j] != self.pad_value && user_timestamps[j] > target_ts {
                    ret_movie_ids[out_offset + count] = user_movies[j];
                    count += 1;
                }
            }
        }

        ret_movie_ids
    }
}

/*
The recommended movies files for each user contain the entire movie catalog scored for the user
and sorted by descending recommendation score. The parallel array of timestamps in the file is
initialized with 2524608000 (year 2050) for unseen movies and replaced with the watch timestamp
when the user has seen the movie. Any user missing from the files stays padded with `pad_value`
(-1) in BOTH `movies_data` and `timestamps_data` (matching Python `RecommendedMovies._read`) so
missing rows are never treated as unseen recommendations.
*/
pub async fn read_recommendation_files(
    movies_uri: &str,
    timestamps_uri: &str,
    num_users: usize,
    num_movies: usize,
    pad_value: i32,
    _ts_pad_value: i64,
) -> (Vec<i32>, Vec<i64>) {
    let movies_uri = movies_uri.to_string();
    let timestamps_uri = timestamps_uri.to_string();

    let movies_task = tokio::spawn(async move {
        let mut movies_data = vec![pad_value; num_users * num_movies];

        let (storage, path) = util::parse_uri(&movies_uri);
        let reader = ObjectStoreReader::new(storage, path);
        let builder = ParquetRecordBatchStreamBuilder::new(reader).await.unwrap();
        let mut stream = builder.build().unwrap();

        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.expect("Failed to read movies RecordBatch");

            let user_ids = batch.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            let movie_lists = batch
                .column(1)
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .unwrap();

            for i in 0..batch.num_rows() {
                let uid = user_ids.value(i);
                assert!(
                    uid >= 1 && (uid as usize) <= num_users,
                    "Recommendation movies parquet has out-of-range user_id={uid} (expected 1..={num_users})"
                );
                let user_idx = (uid - 1) as usize;
                let offset = user_idx * num_movies;

                let list_element = movie_lists.value(i);
                let movie_values = list_element.as_any().downcast_ref::<Int32Array>().unwrap();
                assert_eq!(
                    movie_values.len(),
                    num_movies,
                    "Expected {num_movies} recommended movies for user_id={uid}, got {}",
                    movie_values.len()
                );

                movies_data[offset..offset + num_movies].copy_from_slice(movie_values.values());
            }
        }
        movies_data
    });

    let timestamps_task = tokio::spawn(async move {
        // Initialize unpopulated rows with `pad_value as i64` (-1), matching Python `RecommendedMovies._read`,
        // so missing users fail `user_timestamps[j] > target_ts`. Real unseen items loaded from the
        // parquet file carry `ts_pad_value` (2524608000).
        let mut timestamps_data = vec![pad_value as i64; num_users * num_movies];

        let (storage, path) = util::parse_uri(&timestamps_uri);
        let reader = ObjectStoreReader::new(storage, path);
        let builder = ParquetRecordBatchStreamBuilder::new(reader).await.unwrap();
        let mut stream = builder.build().unwrap();

        while let Some(batch_result) = stream.next().await {
            let batch = batch_result.expect("Failed to read timestamps RecordBatch");

            let user_ids = batch.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            let ts_lists = batch
                .column(1)
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .unwrap();

            for i in 0..batch.num_rows() {
                let uid = user_ids.value(i);
                assert!(
                    uid >= 1 && (uid as usize) <= num_users,
                    "Recommendation timestamps parquet has out-of-range user_id={uid} (expected 1..={num_users})"
                );
                let user_idx = (uid - 1) as usize;
                let offset = user_idx * num_movies;

                let list_element = ts_lists.value(i);
                let ts_values = list_element.as_any().downcast_ref::<Int64Array>().unwrap();
                assert_eq!(
                    ts_values.len(),
                    num_movies,
                    "Expected {num_movies} recommendation timestamps for user_id={uid}, got {}",
                    ts_values.len()
                );

                timestamps_data[offset..offset + num_movies].copy_from_slice(ts_values.values());
            }
        }
        timestamps_data
    });

    let (movies_res, timestamps_res) = tokio::join!(movies_task, timestamps_task);

    (
        movies_res.expect("Movies processing panicked"),
        timestamps_res.expect("Timestamps processing panicked"),
    )
}

async fn read_num_movies(movies_uri: &str) -> usize {
    let (storage, path) = util::parse_uri(movies_uri);
    let reader = ObjectStoreReader::new(storage, path);
    let builder = ParquetRecordBatchStreamBuilder::new(reader).await.unwrap();

    let schema = builder.schema();

    match schema.field_with_name("movie_ids").unwrap().data_type() {
        DataType::FixedSizeList(_inner_field, size) => *size as usize,
        _ => panic!(
            "Expected movie_ids to be a FixedSizeList schema! Check your PyArrow writer."
        ),
    }
}

/// Async constructor — preferred when already inside a Tokio runtime
/// (`#[tokio::test]`, `#[tokio::main]`, etc.).
pub async fn build_recommended_movies(
    num_users: usize,
    movie_rec_file_uri: &str,
    movie_rec_ts_file_uri: &str,
) -> RecommendedMovies {
    let pad_value: i32 = -1;
    let ts_pad_value: i64 = 2524608000; // year 2050

    let num_movies = read_num_movies(movie_rec_file_uri).await;

    let (movie_ids, timestamps) = read_recommendation_files(
        movie_rec_file_uri,
        movie_rec_ts_file_uri,
        num_users,
        num_movies,
        pad_value,
        ts_pad_value,
    )
        .await;

    RecommendedMovies {
        movie_ids,
        timestamps,
        num_users,
        pad_value,
        ts_pad_value,
    }
}