# System Architecture & Technical Design

## 1. High-Level Architecture Overview

The system follows an enterprise, multi-tier decoupled architecture separating the machine learning and experimental pipeline from user-facing application layers. The end-to-end workflow transitions through data ingestion, temporal train-test partitioning, feature extraction, algorithmic modeling, normalized hybrid fusion, standardized offline evaluation, and interactive Streamlit deployment.

```mermaid
flowchart TD
    A["Raw Interaction Data<br/>(MovieLens 100K)"] --> B["Data Loader & Cleaning<br/>(clean_and_validate_data)"]
    B --> C["Temporal Train/Test Split<br/>(No Future Leakage)"]
    
    C --> D1["Sparse Interaction Matrix<br/>(CSR Matrix / Mappings)"]
    C --> D2["Item Metadata Corpus<br/>(Titles, Genres, Tokens)"]
    
    D1 --> E1["Popularity Baseline<br/>(Bayesian Shrinkage)"]
    D1 --> E2["Collaborative Filtering<br/>(Item-Based & SVD)"]
    D2 --> E3["Content-Based Filtering<br/>(TF-IDF & User Profiles)"]
    
    E1 --> F["Weighted Hybrid Recommender<br/>(Min-Max Normalized Fusion)"]
    E2 --> F
    E3 --> F
    
    F --> G["Evaluation Engine<br/>(Ranking & Error Metrics)"]
    F --> H["Model Artifacts<br/>(Joblib Serialized)"]
    
    H --> I["Recommendation Engine Facade<br/>(RecommendationEngine)"]
    I --> J["Interactive Streamlit Web App<br/>(app.py)"]
```

---

## 2. Component Specifications

### 2.1 Data Ingestion & Validation (`src/data_loader.py`, `src/preprocessing.py`)
- **Automated Download:** Automatically retrieves GroupLens MovieLens 100K if not present locally.
- **Cleaning & Deduplication:** Removes duplicate user-item pairs (keeping the most recent timestamp) and verifies rating values in $[1.0, 5.0]$.
- **Data Leakage Prevention:** Employs a **chronological (temporal) split** ($80\%$ train, $20\%$ test). Preprocessing encoders, TF-IDF vectorizers, and item means are fitted exclusively on the training partition.
- **Bidirectional Index Mappings:** Maintains `user2idx`, `idx2user`, `item2idx`, and `idx2item` dictionaries, allowing general-purpose deployment to any tabular interaction domain.

### 2.2 Feature Engineering Layer (`src/features.py`)
- **Metadata Vectorization:** Compiles multi-attribute textual representations combining item title, release decade, and pipe-delimited genre tokens.
- **TF-IDF Vectorizer:** Fits sublinear term-frequency TF-IDF representations ($5{,}000$ max features, unigram + bigram n-grams).
- **Item-Item Content Cosine Similarity:** Computes dense symmetric similarity matrix across TF-IDF feature vectors.
- **User Preference Profiles:** Aggregates TF-IDF vectors of items positively rated by the user ($\ge 3.0$ stars), weighted by rating deviations from user mean.

### 2.3 Model Layer (`src/popularity_model.py`, `src/collaborative_model.py`, `src/content_model.py`, `src/hybrid_model.py`)
- **Popularity Recommender:** Bayesian shrinkage weighted rating:
  $$\text{WR} = \frac{v}{v+m} \cdot R + \frac{m}{v+m} \cdot C$$
- **Collaborative Filtering:** Memory-based item-item cosine similarity and truncated SVD latent factor decomposition ($k=30$ factors).
- **Content-Based Filtering:** Vector dot-product between normalized user profile vector $\mathbf{p}_u$ and candidate item vector $\mathbf{x}_i$.
- **Hybrid Model:** Fuses normalized collaborative and content scores:
  $$\text{Score}_{\text{hybrid}} = \alpha \cdot \text{Norm}(\text{Score}_{\text{collab}}) + (1 - \alpha) \cdot \text{Norm}(\text{Score}_{\text{content}})$$
  Includes dynamic cold-start fallback (automatically down-weighting collaborative signals when user interaction count $\le 2$).

### 2.4 Service & Facade Layer (`src/recommendation_engine.py`)
- Provides clean, decoupled APIs:
  - `get_recommendations(user_id, algorithm, top_n, alpha, filter_seen)`
  - `get_similar_items(item_id, top_n)`
  - `add_temporary_user_ratings(ratings, temp_user_id)` (live interactive profiling)
  - `search_items(query, limit)`

### 2.5 Presentation Layer (`app.py`)
- Streamlit multi-page interface featuring:
  - Dataset topology dashboard and rating distribution.
  - Interactive personalized recommendation engine with live rating profile builder.
  - Item-to-item content similarity browser.
  - Empirical research visualization tab (Plotly interactive charts).
  - Grounded model explainability.
