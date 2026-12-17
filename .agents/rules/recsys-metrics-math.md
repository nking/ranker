---
trigger: model_decision
description: "Apply when implementing or auditing recommender evaluation metrics, distributional shifts, inequality curves, or hypersphere geometry."
---

# Recommender Metrics & Hypersphere Geometry Definitions

1. **Ranking Metrics (`@K`):**
   - `IDCG(m)` precomputed as $\sum_{r=1}^{\min(m, K)} \frac{1}{\log_2(r + 1)}$.
   - Movie-tier stratified metrics (`tier 0/1/2`) MUST mask to `Null` for users with `gt_pos_tier_t == 0` so users without positives in a tier do not dilute that tier's mean.
   - Expected random baselines: Recall $= K / M$, Precision $= N_{\text{pos}} / M$, DCG $= (N_{\text{pos}} / M) \cdot \text{IDCG}(K)$.
   - Include automated MRR top-rank surfacing conclusions (`> 0.50` strong / top-2 average, `> 0.20` moderate / top-5 average, `<= 0.20` weak) alongside Recall, Precision, and NDCG conclusions.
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
4. **Popularity Amplification & Diversity Baselines:**
   - Log-popularity: $\log_2(1 + \text{pos\_train\_count})$, comparing retrieved slates against held-out test positives (`delta_log_pop`, `log_pop_amplification_ratio`).
   - Inter-list diversity ($1 - \bar{J}$) vs. analytical hypergeometric floor $E[J_{\text{rand}}] = \frac{K}{2M - K}$.
   - Intra-list diversity (mean pairwise cosine distance) vs. 200 deterministic Monte Carlo random slates.
5. **Hypersphere Geometry ($S^{d-1}$) & Projections:**
   - Wang & Isola log-uniformity ($t = 2.0$): $\log \frac{1}{N}\sum_i \frac{1}{N-1}\sum_{j \neq i} \exp(-t \|x_i - x_j\|_2^2)$ + pointwise potentials $u_i$.
   - Positive-pair alignment: $\mathbb{E}[\|u - m\|_2^2] = \mathbb{E}[2 - 2\langle u, m\rangle] \in [0, 4]$.
   - Intrinsic $k=20$ movie k-NN hubness: population skewness (`bias=True` matching `scipy.stats.skew`), anti-hub fraction ($N_{20} = 0$), max hub count.
   - Spherical fidelity: Mean Resultant Length $\bar{R}$, Banerjee et al. (2005) vMF $\kappa$, mean/P90/MAD geodesic angles.
   - Cross-modality geometry: Modality Centroid Gap $\|\bar{u} - \bar{m}\|_2$, mean `User -> Top1` and `User -> Top15` cosine similarity, plus Liang et al. (2022) modality centering for joint projections.
   - Pure-Rust Cosine UMAP SGD: scale negative-sampling repulsive updates proportionally to edge weight $w$ (or sample edges proportionally to $w$) so weak fuzzy edges do not over-disperse clusters.
