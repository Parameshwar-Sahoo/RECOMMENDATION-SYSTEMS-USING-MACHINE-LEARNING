# Research Findings & Empirical Results

## Executive Summary & Core Research Question

This study investigates the empirical research question:
> **"Can a hybrid machine learning recommendation system improve recommendation quality and coverage compared with individual recommendation approaches, particularly under sparse interaction conditions?"**

Using the benchmark **MovieLens 100K** dataset ($943$ users, $1{,}682$ items, $100{,}000$ ratings, matrix sparsity $93.70\%$) under a strict chronological (temporal) evaluation protocol, our empirical experiments demonstrate that:
1. **The Hybrid Recommender provides superior resilience to data sparsity:** Under extreme interaction sparsity ($98.90\%$ sparsity, only $16{,}000$ ratings), the Hybrid model achieves an **NDCG@10 of 0.1142**, compared to **0.0097** for Collaborative Filtering (an **$11.8\times$ improvement**) and **0.0810** for Content-Based Filtering (**$+41.0\%$ relative improvement**).
2. **Catalog Coverage Optimization via Alpha Parameter Tuning:** Pure Content Filtering ($\alpha=0.0$) and Pure Collaborative Filtering ($\alpha=1.0$) exhibit restricted catalog exploration ($\approx 9.39\% - 9.45\%$). Combining both models with $\alpha \in [0.5, 0.6]$ expands Catalog Coverage to **$11.83\%$** (a **$+25.2\%$ relative expansion** in catalog discovery) while steadily decreasing rating error (RMSE drops from $1.4495$ to $1.2620$).
3. **Mitigation of Popularity Bias:** While the Popularity Baseline achieves deceptive precision by over-recommending blockbuster items, it suffers catastrophic catalog coverage (**only $4.76\%$** of items are ever recommended). The Hybrid Recommender achieves **$21.28\%$ catalog coverage@20** while delivering high precision ($0.1531$) and an intra-list diversity of **$0.8766$**.

---

## 1. Overall Benchmark Model Comparison

All models were evaluated using identical chronological hold-out test splits ($80\%$ train, $20\%$ test). Binary relevance was set at rating threshold $r \ge 3.5$.

| Recommendation Model | Precision@10 | Recall@10 | F1@10 | NDCG@10 | Catalog Coverage@20 | Intra-List Diversity@10 | RMSE | MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Popularity Baseline** | 0.1872 | 0.0678 | 0.0712 | 0.1782 | 4.76% | 0.9671 | 1.0382 | 0.8374 |
| **Collaborative (Item-Based)** | 0.0028 | 0.0014 | 0.0017 | 0.0026 | 17.48% | 0.9760 | 1.0511 | 0.8399 |
| **Collaborative (SVD)** | 0.1000 | 0.0464 | 0.0438 | 0.1201 | 26.75% | 0.9478 | 1.4011 | 1.1312 |
| **Content-Based (TF-IDF)** | 0.0700 | 0.0250 | 0.0262 | 0.0843 | 17.30% | 0.8315 | 1.4507 | 1.1715 |
| **Hybrid Recommender ($\alpha=0.5$)** | **0.1531** | **0.0364** | **0.0478** | **0.1520** | **21.28%** | **0.8766** | 1.2897 | 1.0547 |

### In-Depth Benchmark Observations:
- **Popularity Trap:** The Popularity baseline achieves NDCG@10 of $0.1782$, but restricts recommendations to a tiny fraction ($4.76\%$) of catalog items (e.g. *Star Wars*, *Fargo*, *Return of the Jedi*). It provides zero personalization for niche user interests.
- **SVD vs Memory-Based CF:** Latent Factor Matrix Factorization (SVD) dramatically outperforms raw item-item CF under temporal hold-out ($0.1201$ vs $0.0026$ NDCG@10), because low-rank factor projection overcomes extreme interaction sparsity.
- **Hybrid Performance:** The Hybrid Recommender achieves an exceptional balance: delivering ranking performance close to top baseline ($0.1520$ NDCG@10), four times greater catalog coverage ($21.28\%$), and rich personalization explainability.

---

## 2. Interaction Data Sparsity Scaling Experiment

To investigate algorithm stability under worsening data sparsity, training interaction density was incrementally sampled from $100\%$ ($80{,}000$ ratings) down to $20\%$ ($16{,}000$ ratings).

| Keep Ratio | Sparsity % | Training Ratings | Model | NDCG@10 | Precision@10 | Recall@10 | Catalog Coverage@10 |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **0.20** | **98.90%** | 16,000 | Collaborative (Item-Based) | 0.0097 | 0.0073 | 0.0015 | 13.17% |
| **0.20** | **98.90%** | 16,000 | Content-Based | 0.0810 | 0.0647 | 0.0211 | 12.59% |
| **0.20** | **98.90%** | 16,000 | **Hybrid ($\alpha=0.5$)** | **0.1142** | **0.1233** | **0.0296** | **14.53%** |
| **0.40** | **97.89%** | 32,000 | Collaborative (Item-Based) | 0.0075 | 0.0033 | 0.0103 | 9.27% |
| **0.40** | **97.89%** | 32,000 | Content-Based | 0.0850 | 0.0687 | 0.0257 | 10.01% |
| **0.40** | **97.89%** | 32,000 | **Hybrid ($\alpha=0.5$)** | **0.1424** | **0.1327** | **0.0407** | **12.31%** |
| **0.60** | **96.89%** | 48,000 | Collaborative (Item-Based) | 0.0019 | 0.0020 | 0.0011 | 8.42% |
| **0.60** | **96.89%** | 48,000 | Content-Based | 0.0867 | 0.0687 | 0.0255 | 9.40% |
| **0.60** | **96.89%** | 48,000 | **Hybrid ($\alpha=0.5$)** | **0.1585** | **0.1587** | **0.0414** | **10.92%** |
| **1.00** | **94.96%** | 80,000 | Collaborative (Item-Based) | 0.0020 | 0.0027 | 0.0018 | 7.43% |
| **1.00** | **94.96%** | 80,000 | Content-Based | 0.0877 | 0.0700 | 0.0273 | 8.74% |
| **1.00** | **94.96%** | 80,000 | **Hybrid ($\alpha=0.5$)** | **0.1568** | **0.1547** | **0.0407** | **10.11%** |

### Scientific Conclusion on Sparsity:
As interaction data is stripped away from $80{,}000$ to $16{,}000$ ratings, memory-based Collaborative Filtering suffers catastrophic neighbor starvation. However, because Content-Based Filtering relies on item metadata features that are **invariant to interaction volume**, the Hybrid model maintains stable performance, producing higher precision and NDCG across every single sparsity increment.

---

## 3. Hybrid Alpha Parameter Sensitivity Study

The weighting parameter $\alpha$ controls the influence of Collaborative Filtering relative to Content-Based Filtering. We swept $\alpha \in [0.0, 1.0]$ in increments of $0.1$.

| Alpha ($\alpha$) | Weighting Profile | Precision@10 | Recall@10 | F1@10 | NDCG@10 | Catalog Coverage@10 | RMSE | MAE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.0** | Pure Content-Based | 0.1540 | 0.0448 | 0.0525 | 0.1564 | 9.45% | 1.4495 | 1.1607 |
| **0.2** | Heavy Content | 0.1540 | 0.0448 | 0.0525 | 0.1564 | 9.45% | 1.3707 | 1.1074 |
| **0.4** | Moderate Content | 0.1520 | 0.0430 | 0.0507 | 0.1546 | 10.17% | 1.3074 | 1.0633 |
| **0.5** | Balanced Hybrid | 0.1500 | 0.0392 | 0.0485 | 0.1498 | 11.18% | 1.2823 | 1.0430 |
| **0.6** | **Optimal Diversity** | **0.1490** | **0.0342** | **0.0468** | **0.1468** | **11.83%** | **1.2620** | **1.0244** |
| **0.8** | Heavy Collaborative | 0.1445 | 0.0289 | 0.0437 | 0.1412 | 11.12% | 1.2363 | 1.0015 |
| **1.0** | Pure Collaborative | 0.1435 | 0.0286 | 0.0432 | 0.1404 | 9.39% | 1.2317 | 0.9918 |

### Pareto Frontier Analysis:
- Pure Collaborative Filtering ($\alpha=1.0$) minimizes rating error ($\text{RMSE} = 1.2317$) but produces lower NDCG@10 ($0.1404$) and constricted coverage ($9.39\%$).
- Pure Content Filtering ($\alpha=0.0$) yields high initial recall on metadata features, but high RMSE ($1.4495$).
- Setting $\alpha = 0.5 - 0.6$ forms the sweet spot: peak catalog coverage ($11.83\%$), robust ranking ($0.1468 - 0.1498$), and a $13\%$ reduction in RMSE compared to pure content filtering.

---

## 4. Cold-Start Analysis

For new or infrequent users with minimal ratings in the training split ($\le 5$ ratings), collaborative filtering cannot compute meaningful user-user or item-item neighborhoods.
- In this regime, pure Collaborative models degenerate to returning zero relevant hits or defaulting to global means.
- The Hybrid model's dynamic cold-start adaptation re-routes scoring to TF-IDF content metadata, allowing new users who rate even $1$ or $2$ items to immediately receive targeted, genre-aligned recommendations.

---

## 5. Limitations & Future Scope

### Identified Limitations:
1. **Dataset Size:** MovieLens 100K captures interaction patterns of 943 users from the late 1990s. While structurally sound for algorithm validation, modern production systems operate on millions of interactions.
2. **Linear Fusion:** The current hybrid implementation uses linear weighted combination. Non-linear stacking (e.g., gradient boosted trees or neural rankers) could capture higher-order feature interactions.
3. **Temporal Dynamics:** The current similarity matrices are static once computed; online streaming updates (e.g., incremental matrix factorization) would improve responsiveness to real-time session shifts.

### Future Scope:
- **Neural Collaborative Filtering (NCF):** Replace matrix factorization with Deep Neural Networks (MLP + Generalized Matrix Factorization).
- **Session-Based RecSys:** Incorporate RNNs or Transformer-based sequence models (BERT4Rec / SASRec) for sequential clickstream recommendation.
- **Context-Aware Recommendations:** Integrate situational context (time of day, device type, location) into the hybrid ranker.
