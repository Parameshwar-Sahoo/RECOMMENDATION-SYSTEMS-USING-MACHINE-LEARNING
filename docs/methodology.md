# Research Methodology & Evaluation Protocols

## 1. Research Objectives & Experimental Framework

The core scientific inquiry investigated in this project is:
> **"Can a hybrid machine learning recommendation system improve recommendation quality and coverage compared with individual recommendation approaches, particularly under sparse interaction conditions?"**

To address this question empirically, we designed a reproducible experimental protocol utilizing the standard MovieLens 100K benchmark dataset (943 users, 1,682 items, 100,000 interactions).

---

## 2. Mathematical Formulations of Recommendation Models

### 2.1 Popularity Baseline (Bayesian Shrinkage Weighted Rating)
To prevent niche items with a single 5-star rating from dominating recommendations, we implement the Bayesian shrinkage formula (IMDB rating):
$$\text{WR}(i) = \left(\frac{v_i}{v_i + m}\right) \cdot R_i + \left(\frac{m}{v_i + m}\right) \cdot C$$
where:
- $v_i$: total number of ratings for item $i$.
- $m$: damping threshold hyperparameter ($m = 10.0$).
- $R_i$: observed average rating for item $i$.
- $C$: global mean rating across all items in the training partition ($C \approx 3.53$).

### 2.2 Collaborative Filtering Models

#### Memory-Based Item-Item Collaborative Filtering
For uncentered cosine similarity between item rating vectors $\mathbf{r}_i$ and $\mathbf{r}_j$:
$$\text{sim}(i, j) = \frac{\sum_{u \in U_{i,j}} r_{u,i} \cdot r_{u,j}}{\sqrt{\sum_{u \in U_{i,j}} r_{u,i}^2} \cdot \sqrt{\sum_{u \in U_{i,j}} r_{u,j}^2}}$$
Predicted rating for active user $u$ on unconsumed candidate item $i$:
$$\hat{r}_{u,i} = \frac{\sum_{j \in N_u(i)} \text{sim}(i, j) \cdot r_{u,j}}{\sum_{j \in N_u(i)} |\text{sim}(i, j)|}$$
where $N_u(i)$ represents the top-$K$ nearest neighbor items consumed by user $u$ with positive similarity ($\text{sim}(i, j) > 0$).

#### Latent Factor Matrix Factorization (Truncated SVD)
The sparse user-item interaction matrix $\mathbf{R} \in \mathbb{R}^{|U| \times |I|}$ is decomposed into low-rank representations:
$$\mathbf{R} \approx \mathbf{P} \mathbf{\Sigma} \mathbf{Q}^T = \mathbf{U}_k \mathbf{V}_k^T$$
where $\mathbf{P} \in \mathbb{R}^{|U| \times k}$ represents user latent factor embeddings and $\mathbf{Q} \in \mathbb{R}^{|I| \times k}$ represents item latent factor embeddings ($k = 30$). Prediction is given by inner product:
$$\hat{r}_{u,i} = \mathbf{p}_u \cdot \mathbf{q}_i^T$$

### 2.3 Content-Based Filtering (TF-IDF & User Profiles)
Each item is transformed into a $d$-dimensional normalized TF-IDF vector $\mathbf{x}_i \in \mathbb{R}^d$ across metadata tokens (title, genre tokens, release era).
The preference profile for user $u$ is constructed as a rating-weighted centroid:
$$\mathbf{p}_u = \frac{\sum_{i \in I_u^+} (r_{u,i} - \bar{r}_u) \cdot \mathbf{x}_i}{\sum_{i \in I_u^+} (r_{u,i} - \bar{r}_u)}, \quad \hat{\mathbf{p}}_u = \frac{\mathbf{p}_u}{\|\mathbf{p}_u\|_2}$$
where $I_u^+$ denotes items rated $\ge 3.0$ stars by user $u$. The predicted preference score for candidate item $i$ is:
$$\text{Score}_{\text{content}}(u, i) = \hat{\mathbf{p}}_u \cdot \mathbf{x}_i^T$$

### 2.4 Weighted Hybrid Recommendation Architecture
To integrate disparate scoring distributions, candidate scores from Collaborative Filtering and Content-Based models are min-max normalized into $[0.0, 1.0]$:
$$\text{Norm}(S) = \frac{S - \min(S)}{\max(S) - \min(S)}$$
The hybrid ranking score is computed as:
$$\text{Score}_{\text{hybrid}}(u, i) = \alpha \cdot \text{Norm}(\text{Score}_{\text{collab}}(u, i)) + (1 - \alpha) \cdot \text{Norm}(\text{Score}_{\text{content}}(u, i))$$

**Dynamic Cold-Start Adaptation:**
If $|I_u| \le 2$ (the user is in a cold-start state), collaborative signals are noisy and unreliable. The hybrid model dynamically reallocates weights:
$$\alpha_{\text{effective}} = \begin{cases} 0.10 & \text{if } |I_u| \le 2 \\ \alpha & \text{otherwise} \end{cases}$$

---

## 3. Evaluation Metrics

### 3.1 Ranking Metrics (Top-N Quality)
Interactions with ground-truth rating $r_{u,i} \ge 3.5$ are defined as positive relevant items ($\text{Rel}_u$).

- **Precision@K:**
  $$\text{Precision@K} = \frac{|\text{Rec}_u@K \cap \text{Rel}_u|}{K}$$

- **Recall@K:**
  $$\text{Recall@K} = \frac{|\text{Rec}_u@K \cap \text{Rel}_u|}{|\text{Rel}_u|}$$

- **F1@K:**
  $$\text{F1@K} = 2 \cdot \frac{\text{Precision@K} \cdot \text{Recall@K}}{\text{Precision@K} + \text{Recall@K}}$$

- **Discounted Cumulative Gain (DCG@K) & NDCG@K:**
  $$\text{DCG@K} = \sum_{r=1}^K \frac{\mathbb{I}(\text{Rec}_u[r] \in \text{Rel}_u)}{\log_2(r + 1)}$$
  $$\text{IDCG@K} = \sum_{r=1}^{\min(K, |\text{Rel}_u|)} \frac{1}{\log_2(r + 1)}$$
  $$\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

### 3.2 Rating Prediction Error Metrics
- **Root Mean Squared Error (RMSE):**
  $$\text{RMSE} = \sqrt{\frac{1}{|T|} \sum_{(u, i) \in T} (r_{u,i} - \hat{r}_{u,i})^2}$$

- **Mean Absolute Error (MAE):**
  $$\text{MAE} = \frac{1}{|T|} \sum_{(u, i) \in T} |r_{u,i} - \hat{r}_{u,i}|$$

### 3.3 Catalog Coverage & Intra-List Diversity
- **Catalog Coverage@K:**
  $$\text{Coverage@K} = \frac{\left|\bigcup_{u \in U} \text{Rec}_u@K\right|}{|I_{\text{catalog}}|}$$

- **Intra-List Diversity (ILD):**
  $$\text{ILD}(\text{Rec}_u@K) = 1 - \frac{2}{K(K - 1)} \sum_{i \in \text{Rec}_u} \sum_{j \in \text{Rec}_u, j \neq i} \text{sim}_{\text{content}}(i, j)$$

---

## 4. Experimental Protocols

1. **Chronological Splitting:** Interactions are sorted by timestamp. The first $80\%$ of ratings form the training set ($T_{\text{train}}$); the subsequent $20\%$ form the hold-out test set ($T_{\text{test}}$). This guarantees zero temporal lookahead leakage.
2. **Cold-Start Protocol:** Test users with $\le 5$ ratings in the training partition are isolated to measure model resilience under extreme data scarcity.
3. **Sparsity Scaling Protocol:** The training matrix is randomly subsampled at keep-ratios $\rho \in \{0.2, 0.4, 0.6, 0.8, 1.0\}$. Recommenders are retrained and evaluated on the identical test partition.
4. **Alpha Sensitivity Protocol:** $\alpha$ is swept across $\{0.0, 0.1, \dots, 1.0\}$ with fixed random seed ($42$) to map the Pareto frontier between accuracy and coverage.
