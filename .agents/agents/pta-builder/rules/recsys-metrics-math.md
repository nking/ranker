---
trigger: always_on
description: "Apply when implementing or auditing recommender evaluation metrics, distributional shifts, inequality curves, or hypersphere geometry."
---

# Recommender Metrics & Hypersphere Geometry Definitions

1. **Ranking Metrics (`@K`) & Stage-3 Subsampling:**
   - `IDCG(m)` precomputed as $\sum_{r=1}^{\min(m, K)} \frac{1}{\log_2(r + 1)}$.
   - Movie-tier stratified metrics (`tier 0/1/2`) MUST mask to `Null` for users with `gt_pos_tier_t == 0` so users without positives in a tier do not dilute that tier's mean.
   - Expected random baselines: Recall $= K / M$, Precision $= N_{\text{pos}} / M$, DCG $= (N_{\text{pos}} / M) \cdot \text{IDCG}(K)$.
   - Include automated MRR top-rank surfacing conclusions (`> 0.50` strong / top-2 average, `> 0.20` moderate / top-5 average, `<= 0.20` weak) alongside Recall, Precision, and NDCG conclusions.
   - **Proportional Tier-Stratified Prefix Subsampling & Canonical Batch Order (Stage 3):** When capping the Stage-3 cohort to $N$ users, allocate per-tier quotas **proportionally** to the full cohort's `user_tier` distribution (largest-remainder method around $N \cdot n_t / n_{\text{total}}$, NOT equal $N/3$ per tier, which overweights Power users and biases global `@K` metrics). Order users deterministically within each tier via Knuth hashing and interleave across tiers in proportional quota order so any smaller cap is a strict prefix subset of any larger cap. **After** selecting the capped user subset, sort the selected users by `user_id` ascending immediately before chunking into Stage-3 micro-batches of `batch_size` so quantized serving (e.g., OpenVINO `smoothquant_w8a8`) sees identical micro-batch groupings and sequence padding across runs.
2. **Data Shift EMDs (3 Ordinal Tiers):**
   - Normalized 1D Wasserstein-1 distance over 3-bin distributions: $\text{EMD}(P, Q) = \frac{1}{2} \sum_{i=0}^{2} |\text{CDF}_P(i) - \text{CDF}_Q(i)| \in [0, 1]$.
   - Evaluate $P(X)$, raw & normalized $P(Y=1 \mid X)$, $P(Y=1)$, and $P(X \mid Y=1)$ across `train`, `val`, `test`, plus `catalog -> train`.
   - Classify Covariate, Label, Concept, and Manifestation shifts using threshold `0.015` (moderate `< 0.04`, high `>= 0.04`).
3. **Exposure Inequality (Gini, Entropy, Lorenz):**
   - Include ALL catalog items (with `0` counts) sorted deterministically by `["retrieval_count", "movie_id"]`.
   - Unbiased Gini: $G = \text{clamp}\!\left(\frac{n}{n-1}\left[\frac{2\sum_{i=1}^n i y_i}{n \sum y_i} - \frac{n+1}{n}\right], 0, 1\right)$.
   - Normalized Shannon Entropy $H / \ln(n)$ and Effective Catalog Size $\exp(H)$.
   - Exact 100-point linear interpolation of the Lorenz curve (`0.01..=1.00`) anchored at `(0.0, 0.0)`, plus sample-size-equalized user-tier Gini across tiers 0, 1, 2.
   - Derive `bottom_80_share` (`lorenz_100[79]`) and `top_10_share` (`(1.0 - lorenz_100[89]).clamp(0.0, 1.0)`) directly from the 100-point interpolated Lorenz curve rather than uninterpolated discrete step thresholds so small synthetic catalogs and full catalogs behave consistently.
4. **Popularity Amplification & Diversity Baselines (Global + Per User Tier):**
   - Log-popularity: $\log_2(1 + \text{pos\_train\_count})$, comparing retrieved slates against held-out test positives (`delta_log_pop`, `log_pop_amplification_ratio`), stratified both globally AND across `user_tier` `0`, `1`, `2` (for both raw popularity delta and log-popularity amplification).
   - Inter-list diversity ($1 - \bar{J}$) vs. analytical hypergeometric floor $E[J_{\text{rand}}] = \frac{K}{2M - K}$, stratified both globally AND across `user_tier` `0`, `1`, `2`.
   - Intra-list diversity (mean pairwise cosine distance) vs. 200 deterministic Monte Carlo random slates, stratified both globally AND across `user_tier` `0`, `1`, `2`.
5. **Retrieval & Stage-2 Contextual Hubness:**
   - Use **population skewness (`bias=True` matching `scipy.stats.skew`)** consistently across retrieval hubness (`embedding_hubness.json`), contextual hubness (`contextual_hubness_k_<K>.json`), AND intrinsic $k=20$ k-NN hubness (`hypersphere_geometry.json`):
     $$g_1 = \frac{\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^3}{\left(\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2\right)^{3/2}}$$
     Do **NOT** multiply by the Fisher-Pearson sample-bias adjustment factor $\frac{\sqrt{n(n-1)}}{n-2}$ (`bias=False`). Verify with a closed-form unit test (e.g., `[0.0, 0.0, 0.0, 10.0]` MUST return $2/\sqrt{3} \approx 1.1547005$, NOT `2.0`).
   - Report per-`user_tier` (`0`, `1`, `2`) `mean_nk` in both `embedding_hubness.json` and `contextual_hubness_k_<K>.json`.
   - In `contextual_hubness_k_<K>.json`, distinguish the user-level and item-level contextual similarity metrics cleanly (both use contextual user–candidate cosine similarities $\cos(\hat{u}, \hat{m}_{u,\text{ctx}})$, NOT a global user centroid or pairwise item–item similarity):
     - `ctx_exposure_mean_anisotropy` (global AND per `user_tier_{0,1,2}`): mean per-user contextual cosine similarity between the user's GATv2 vector $\hat{u}$ and its top-$K$ contextual candidate vectors $\hat{m}_{u,1..K}$, averaged across users. Use this metric for the oversmoothing threshold (`> 0.90` severe, `0.70-0.90` moderate, `<= 0.70` healthy expressivity).
     - `ctx_hubness_mean_sim`: mean across unique recommended items $m$ ($N_k(m) > 0$) of each item's average contextual user–item similarity $\bar{s}_m = \frac{1}{N_k(m)} \sum_{u : m \in \text{top-}K(u)} \cos(\hat{u}, \hat{m}_{u,\text{ctx}})$.
     - `ctx_hubness_centroid_corr`: Pearson $r$ across unique recommended items between item exposure count $N_k(m)$ and item mean contextual similarity $\bar{s}_m$ (do NOT correlate $N_k(m)$ against a static/global user centroid in `contextual_hubness_k_<K>.json`—the global user centroid correlation belongs to `embedding_hubness.json`).
6. **Hypersphere Geometry ($S^{d-1}$), Multi-Context Spherical Fidelity & Projections:**
   - Wang & Isola log-uniformity ($t = 2.0$): $\log \frac{1}{N}\sum_i \frac{1}{N-1}\sum_{j \neq i} \exp(-t \|x_i - x_j\|_2^2)$ + pointwise potentials $u_i$.
   - Positive-pair alignment: $\mathbb{E}[\|u - m\|_2^2] = \mathbb{E}[2 - 2\langle u, m\rangle] \in [0, 4]$.
   - Intrinsic $k=20$ movie k-NN hubness: population skewness (`bias=True`), anti-hub fraction ($N_{20} = 0$), max hub count.
   - **GATv2 Multi-Context Representation Collection:** Inspect `RankerResponse` in `@inference_src/main/rust/proto/recommender/recommender.proto` and `@inference_src/main/rust/src/orchestrator.rs` before writing the Stage-2 collector. When computing `gatv2_spherical_fidelity.json` and GATv2 `hypersphere_geometry.json`, accumulate **every** contextual `(entity_id, embedding)` occurrence emitted across all Stage-2 `RankerResponse` batches (including ALL returned user-node IDs & embeddings in each batch subgraph—not only the requested query user—as well as all candidate movie-node embeddings) into a `HashMap<i32, Vec<Vec<f32>>>` (never overwrite in a single-vector `HashMap<i32, Vec<f32>>`, never filter out non-query/neighbor user nodes before fidelity aggregation, and never restrict movies solely to top-$K$ ranked outputs). Only after computing multi-context spherical fidelity should you L2-normalize the per-entity mean resultant vector for single-vector hypersphere geometry and 2D UMAP/t-SNE plots.
   - Spherical fidelity: Mean Resultant Length $\bar{R}$ (`mean_resultant_length_avg`, `mean_resultant_length_p10`), Banerjee et al. (2005) vMF $\kappa$ (`vmf_kappa_median`), mean/P90/MAD geodesic angles, `pct_high_fidelity_r_ge_090`, and `pct_context_polysemous_r_lt_070`. **Single-context edge-case invariant:** If an entity cohort genuinely has `n_multi_occurrence_entities == 0` (every entity appeared only once) and `mean_resultant_length_avg` / `mean_resultant_length_p10` default to `1.0`, set `pct_high_fidelity_r_ge_090 = 1.0` and `pct_context_polysemous_r_lt_070 = 0.0` so threshold fractions remain internally consistent with $\bar{R} = 1.0 \ge 0.90$.
   - Cross-modality geometry: Modality Centroid Gap $\|\bar{u} - \bar{m}\|_2$, mean `User -> Top1` and `User -> Top15` cosine similarity, plus Liang et al. (2022) modality centering for joint projections. Persist `twotower_embedding_diagnostics.json` unconditionally (even in multi-stage runs) alongside `gatv2_spherical_fidelity.json` when Stage 2 is active.
   - Pure-Rust Cosine UMAP SGD: scale negative-sampling repulsive updates proportionally to edge weight $w$ (or sample edges proportionally to $w$) so weak fuzzy edges do not over-disperse clusters.
