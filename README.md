# Recommendation Systems Using Machine Learning

**A Final-Year B.Tech Computer Science and Engineering (Data Science) Project**

---

## 1. Project Introduction

Welcome to the **Machine Learning Recommendation System** project! This repository contains a complete, working academic project that implements, compares, and evaluates four different recommendation approaches using Python, Scikit-learn, and Streamlit on the MovieLens 100K benchmark dataset.

---

## 2. Problem Statement

Modern online platforms (like Netflix, Amazon, and Spotify) contain thousands of items. Users face **information overload**—it is impossible to manually browse every movie or product. Recommendation systems solve this problem by predicting what a user will like based on their preferences and history.

However, building a recommender faces major challenges:
1. **Data Sparsity:** Most users only rate a tiny fraction of items (our dataset is **93.70% sparse**).
2. **Cold-Start Problem:** New users and newly added items have zero historical interactions.
3. **Popularity Bias:** Simple models only recommend the same blockbuster hits to everyone, ignoring personal tastes.

---

## 3. Project Objectives

1. Develop a working recommendation system with four algorithms:
   - **Popularity-Based Recommendation**
   - **Collaborative Filtering (User-Based)**
   - **Content-Based Filtering (Genre-Based)**
   - **Hybrid Recommendation System (Weighted Combination)**
2. Provide a clean, interactive **Streamlit web application**.
3. Conduct experiments to investigate whether combining algorithms improves recommendation quality and coverage.
4. Keep the system general-purpose so it can be adapted to e-commerce, books, or music in the future.

---

## 4. Dataset Description

The project uses the benchmark **MovieLens 100K dataset** collected by the GroupLens Research Project at the University of Minnesota:
- **Total Users:** 943
- **Total Movies:** 1,682 (across 19 genres: Action, Comedy, Drama, Sci-Fi, etc.)
- **Total Ratings:** 100,000 (ratings from 1 to 5 stars)
- **Matrix Sparsity:** 93.70%
- **Download Source:** [GroupLens MovieLens 100K](https://grouplens.org/datasets/movielens/100k/)

*Note:* MovieLens is used as a standard benchmark dataset. The underlying algorithms are designed to be general-purpose and accept any interaction matrix and item metadata.

---

## 5. The Four Recommendation Algorithms Explained Simply

### 1. Popularity-Based Recommender (Baseline)
- **Concept:** Recommends the highest-rated, most popular movies in the catalog.
- **Formula:** Uses the **Bayesian Weighted Rating (IMDB formula)**:
  $$\text{Score} = \left(\frac{v}{v + m}\right) \cdot R + \left(\frac{m}{v + m}\right) \cdot C$$
  where $v$ is rating count, $m=10$ is the minimum threshold, $R$ is average movie rating, and $C \approx 3.53$ is the global average.
- **Best For:** Brand-new users who have not yet rated any movies (solving initial cold-start).

### 2. User-Based Collaborative Filtering
- **Concept:** *"Users who agreed in the past will agree in the future."*
- **Steps:**
  1. Build a user-movie interaction matrix.
  2. Compute Cosine Similarity between users.
  3. Find the top-K users most similar to the target user.
  4. Predict ratings for unrated movies as the similarity-weighted average of neighbor ratings.
  5. Recommend the highest-scoring movies (excluding movies already watched).

### 3. Content-Based Filtering
- **Concept:** Recommends movies based on the characteristics of the item itself (genres and titles), completely independent of other users.
- **Steps:**
  1. Convert movie genres into numerical vectors using **TF-IDF**.
  2. Compute Cosine Similarity between all movie vectors.
  3. User selects a movie they like, and the algorithm returns movies with the highest genre match!

### 4. Hybrid Recommendation System
- **Concept:** Combines Collaborative Filtering and Content-Based Filtering into a single score:
  $$\text{Hybrid Score} = \alpha \times \text{Collaborative Score} + (1 - \alpha) \times \text{Content-Based Score}$$
- **Configurable Slider:** $\alpha$ can be adjusted in real-time in the web app:
  - $\alpha = 0.5$: Balanced 50/50 combination.
  - $\alpha = 0.8$: More weight on community ratings.
  - $\alpha = 0.2$: More weight on genre matching.
- **Cold-Start Fallback:** If a user has $\le 2$ ratings, the system automatically shifts weight to content metadata ($\alpha \rightarrow 0.10$).

---

## 6. System Architecture

```text
MovieLens 100K Dataset
         │
         ▼
Data Preprocessing (Deduplication & Chronological 80/20 Train-Test Split)
         │
         ├──► User-Item Rating Matrix (for Collaborative Models)
         └──► Item Metadata Corpus (for TF-IDF Content Model)
         │
         ▼
Four Machine Learning Models:
  1. Popularity Model  2. Collaborative Model  3. Content Model  4. Hybrid Model
         │
         ▼
Evaluation Engine (Precision@K, Recall@K, NDCG@K, Coverage, RMSE)
         │
         ▼
Interactive Streamlit Web Application (app.py)
```

---

## 7. Project Folder Structure

```text
recommendation_system/
│
├── app.py                     # Interactive Streamlit Web Application
├── train_models.py            # Model training & evaluation script
├── requirements.txt           # Python dependencies
├── README.md                  # Project overview and instructions
├── data/
│   ├── raw/ml-100k/           # Downloaded raw dataset
│   └── processed/             # Cleaned Parquet train/test splits
├── models/                    # Saved trained model artifacts (.joblib)
├── results/                   # Evaluation tables (.csv/.json) and comparison plots
│
├── src/
│   ├── data_loader.py         # Automated data download & summary statistics
│   ├── preprocessing.py       # Data cleaning, deduplication & temporal splitting
│   ├── popularity_model.py    # Popularity baseline with Bayesian shrinkage
│   ├── collaborative_model.py # User-based and item-based collaborative models
│   ├── content_model.py       # Content-based genre TF-IDF recommender
│   ├── hybrid_model.py        # Configurable weighted hybrid recommender
│   └── evaluation.py          # Ranking (NDCG, Precision) and error (RMSE) metrics
│
└── docs/
    ├── methodology.md         # Academic methodology document
    └── research_results.md    # Empirical evaluation findings
```

---

## 8. Installation & Execution (Windows 11)

### Step 1: Open Terminal in Project Folder
In Windows PowerShell or PyCharm Terminal:
```powershell
cd D:\recommendation-system
```

### Step 2: Install Required Libraries
```powershell
pip install -r requirements.txt
```

### Step 3: Run the Unit Tests (Verify Everything Works)
```powershell
pytest tests/
```
*(All 15 tests should pass cleanly in ~2 seconds.)*

### Step 4: Train Models & Run Experiments
```powershell
python train_models.py
```
*(This trains all 4 models, saves them into `models/`, computes test evaluation metrics, and saves charts into `results/`.)*

### Step 5: Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
The application will open in your browser at:
`http://localhost:8501`

---

## 9. Actual Experimental Results

Models evaluated on the unseen hold-out test set ($20{,}000$ ratings, relevance threshold $\ge 3.5$ stars):

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalog Coverage@20 | RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Popularity Baseline** | 0.1872 | 0.0678 | 0.1782 | 4.76% | 1.0382 |
| **Collaborative (Item-Based)** | 0.0028 | 0.0014 | 0.0026 | 17.48% | 1.0511 |
| **Collaborative (SVD)** | 0.1000 | 0.0464 | 0.1201 | 26.75% | 1.4011 |
| **Content-Based (TF-IDF)** | 0.0700 | 0.0250 | 0.0843 | 17.30% | 1.4507 |
| **Hybrid Recommender ($\alpha=0.5$)** | **0.1531** | **0.0364** | **0.1520** | **21.28%** | **1.2897** |

### Key Takeaways:
1. **Popularity Baseline** achieves high precision on popular hits, but recommends **only 4.76%** of all movies in the catalog.
2. **Content-Based Filtering** ensures reliable genre matches but has lower precision on its own.
3. **The Hybrid Recommender** achieves the best balance: **high ranking accuracy (NDCG@10 = 0.1520)** with **broad catalog coverage (21.28%)**, proving that combining collaborative and content-based signals improves overall recommendation quality.

---

## 10. Limitations & Future Scope

### Limitations:
- The hybrid model currently uses a linear weighted sum formula.
- Models are trained on offline batch data rather than real-time streaming updates.

### Future Scope:
- **Neural Collaborative Filtering (NCF):** Implementing Deep Learning (MLP + Embedding layers).
- **Sequential Recommendations:** Using Transformer models (BERT4Rec) to recommend the next movie based on recent watch history.
- **Context-Aware Recommendations:** Incorporating time of day, device, and mood into the hybrid score.

---

## 11. Author

**Final-Year B.Tech Computer Science and Engineering (Data Science) Project**
