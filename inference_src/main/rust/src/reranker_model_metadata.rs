use clap::Parser;
use serde::Deserialize;
use std::fs::File;
use std::io::BufReader;

const DEFAULT_MODEL_NAME: &str = "qwen-reranker";
const DEFAULT_INPUT_IDS_NAME: &str = "input_ids";
const DEFAULT_ATTENTION_MASK_NAME: &str = "attention_mask";
const DEFAULT_RANKER_EMBS_NAME: &str = "ranker_embs";
const DEFAULT_OUTPUT_NAME: &str = "candidate_log_probs";
const DEFAULT_EMB_PLACEHOLDER_TOKEN: &str = "<|vision_pad|>";

/// Command-line arguments and environment variables
#[derive(Parser, Debug, Deserialize, Clone)]
#[serde(default)]
#[command(name = "recommender-grpc")]
#[command(about = "gRPC Recommender Service Orchestrator", long_about = None)]
pub struct RerankerModelMetadata {
    /*
    #[arg(long, env = "LORA_R")]
    pub lora_r: usize,
    #[arg(long, env = "LORA_DROPOUT")]
    pub lora_dropout: f32,
    #[arg(long, env = "LEARNING_RATE")]
    pub learning_rate: f32,
    #[arg(long, env = "WEIGHT_DECAY")]
    pub weight_decay: f32,
    */
    #[arg(long, env = "MODEL_NAME", default_value = DEFAULT_MODEL_NAME)]
    pub model_name: String,

    #[arg(long, env = "INPUT_IDS_NAME", default_value = DEFAULT_INPUT_IDS_NAME)]
    pub input_ids_name: String,

    #[arg(long, env = "ATTENTION_MASK_NAME", default_value = DEFAULT_ATTENTION_MASK_NAME)]
    pub attention_mask_name: String,

    #[arg(long, env = "RANKER_EMBS_NAME", default_value = DEFAULT_RANKER_EMBS_NAME)]
    pub ranker_embs_name: String,

    #[arg(long, env = "OUTPUT_NAME", default_value = DEFAULT_OUTPUT_NAME)]
    pub output_name: String,

    #[arg(long, env = "EMB_PLACEHOLDER_TOKEN", default_value = DEFAULT_EMB_PLACEHOLDER_TOKEN)]
    pub emb_placeholder_token: String,

    #[arg(long, env = "NUM_CANDIDATES")]
    pub num_candidates: usize,

    #[arg(long, env = "NUM_CATALOG_USERS")]
    pub num_catalog_users: usize,

    #[arg(long, env = "NUM_CATALOG_MOVIES")]
    pub num_catalog_movies: usize,

    #[arg(long, env = "EVAL_TOP_K")]
    pub eval_top_k: usize,

    #[arg(long, env = "DISTILL_TEMPERATURE")]
    pub distill_temperature: f32,

    #[arg(long, env = "PER_DEVICE_TRAIN_BATCH_SIZE")]
    pub per_device_train_batch_size: usize,

    #[arg(long, env = "PER_DEVICE_EVAL_BATCH_SIZE")]
    pub per_device_eval_batch_size: usize,

    #[arg(long, env = "GRADIENT_ACCUMULATION_STEPS")]
    pub gradient_accumulation_steps: usize,

    #[arg(long, env = "NUM_PROCESSES")]
    pub num_processes: usize,

    #[arg(long, env = "EFFECTIVE_BATCH_SIZE")]
    pub effective_batch_size: usize,

    #[arg(long, env = "NUM_TRAIN_SAMPLES")]
    pub num_train_samples: usize,

    #[arg(long, env = "NUM_EVAL_SAMPLES")]
    pub num_eval_samples: usize,

    #[arg(long, env = "INCLUDE_RANKER_EMBEDDINGS")]
    pub include_ranker_embeddings: bool,

    #[arg(long, env = "RANKER_EMB_DIM")] // same as ranker out_features
    pub ranker_emb_dim: usize,

    #[arg(long, env = "MAX_SEQ_TOKEN_LENGTH")]
    pub max_seq_token_length: usize,

    #[arg(long, env = "MAX_PROMPT_HISTORY")]
    pub max_prompt_history: usize,

    /// git commit hash for code used to train the model
    #[arg(long, env = "GIT_COMMIT_HASH")]
    pub git_commit_hash: String,

    #[arg(long, env = "RERANKER_PACKAGE_VERSION")]
    pub reranker_package_version: String,

    #[arg(long, env = "QUANTIZE_MODE")]
    pub quantize_mode: String,

    #[arg(long, env = "EMB_TOKEN_ID")]
    pub emb_token_id : usize,
}

#[derive(Deserialize)]
struct SecondaryMetadata {
    quantize_mode: String,
    emb_token_id : usize,
    ranker_emb_dim : usize,
    include_ranker_embeddings: bool,
}

impl Default for RerankerModelMetadata {
    fn default() -> Self {
        Self {
            model_name: DEFAULT_MODEL_NAME.to_string(),
            input_ids_name: DEFAULT_INPUT_IDS_NAME.to_string(),
            attention_mask_name: DEFAULT_ATTENTION_MASK_NAME.to_string(),
            ranker_embs_name: DEFAULT_RANKER_EMBS_NAME.to_string(),
            output_name: DEFAULT_OUTPUT_NAME.to_string(),
            emb_placeholder_token: DEFAULT_EMB_PLACEHOLDER_TOKEN.to_string(),
            num_candidates: 0,
            num_catalog_users: 0,
            num_catalog_movies: 0,
            eval_top_k: 0,
            distill_temperature: 0.0,
            per_device_train_batch_size: 0,
            per_device_eval_batch_size: 0,
            gradient_accumulation_steps: 0,
            num_processes: 0,
            effective_batch_size: 0,
            num_train_samples: 0,
            num_eval_samples: 0,
            include_ranker_embeddings: false,
            ranker_emb_dim: 0,
            max_seq_token_length: 0,
            max_prompt_history: 0,
            git_commit_hash: String::new(),
            reranker_package_version: String::new(),
            quantize_mode: String::new(),
            emb_token_id: 0
        }
    }
}

impl RerankerModelMetadata {
    /// Loads the configuration from the "training_hyperparameters.json" and "reranker_config.json" paths.
    pub fn load_from_files(hyperparameters_path: &str, config_path: &str) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let file = File::open(hyperparameters_path)?;
        let reader = BufReader::new(file);
        let mut config: RerankerModelMetadata = serde_json::from_reader(reader)?;

        let extra: SecondaryMetadata =
            serde_json::from_reader(BufReader::new(File::open(config_path)?))?;

        config.quantize_mode = extra.quantize_mode;

        config.include_ranker_embeddings = extra.include_ranker_embeddings;

        config.ranker_emb_dim = extra.ranker_emb_dim;

        config.emb_token_id = extra.emb_token_id;
        
        Ok(config)
    }
}