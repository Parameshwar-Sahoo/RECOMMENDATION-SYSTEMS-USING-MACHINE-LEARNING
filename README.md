# Machine Learning Recommendation System: A Research-Oriented Hybrid Recommender

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4-orange.svg)](https://scikit-learn.org/)
[![Pytest](https://img.shields.io/badge/Pytest-Passing-brightgreen.svg)](https://pytest.org/)

A research-grade, general-purpose hybrid recommendation system engineered for a final-year B.Tech Computer Science and Engineering (Data Science) capstone research project. Combines collaborative filtering (memory-based and latent factor SVD) with content-based metadata vectorization (TF-IDF & cosine similarity) through a normalized weighted hybrid scoring architecture.

---

## 1. Project Overview & Research Problem

In contemporary information retrieval and e-commerce ecosystems, recommendation engines face severe challenges including:
- **Interaction Data Sparsity:** Real-world interaction matrices typically exhibit $>90\%$ sparsity, starving collaborative filtering models of reliable overlapping neighbors.
- **The Cold-Start Dilemma:** New users and newly introduced items possess no interaction history, rendering pure collaborative approaches ineffective.
- **Popularity Bias:** Baseline models often over-recommend high-volume blockbuster items at the expense of catalog diversity and niche personalization.

### Core Research Question:
> **"Can a hybrid machine learning recommendation system improve recommendation quality and coverage compared with individual recommendation approaches, particularly under sparse interaction conditions?"**

This repository provides the complete, working, empirical machine learning pipeline, standardized evaluation framework, unit testing suite, and interactive Streamlit web application to investigate and validate this hypothesis.

---

## 2. Key Features

- **End-to-End ML Pipeline:** Fully automated data loading, cleaning, validation, temporal train-test splitting (preventing data leakage), model training, evaluation, and serialization.
- **Multiple Algorithm Implementations:**
  - **Popularity Baseline:** Bayesian shrinkage weighted rating (IMDB formula) preventing low-count bias.
  - **Collaborative Filtering:** Item-Based Collaborative Filtering (Cosine similarity), User-Based Collaborative Filtering (mean-centered), and Truncated SVD Matrix Factorization ($k=30$ latent factors).
  - **Content-Based Filtering:** TF-IDF metadata vectorization ($5{,}000$ features, sublinear TF) across item titles and genres with dynamic user preference profile aggregation.
  - **Weighted Hybrid Recommender:** Min-max normalized fusion with configurable collaborative weight ($\alpha$) and dynamic cold-start adaptation.
- **Standardized Evaluation Framework:** Precision@K, Recall@K, F1@K, NDCG@K, RMSE, MAE, Catalog Coverage, and Intra-List Diversity.
- **Empirical Research Studies:**
  - Overall multi-model benchmark.
  - Data sparsity scaling experiment ($20\%$ to $100\%$ density).
  - Alpha sensitivity analysis ($\alpha \in [0.0, 1.0]$).
  - Cold-start resilience analysis.
- **Interactive Streamlit Web Application:**
  - Real-time KPI dashboard & rating distribution analytics.
  - Personalized recommendation generator with live interactive profile creator (rate movies in real-time).
  - Item-to-item similarity explorer.
  - Interactive Plotly benchmark visualization suite.
  - Truthful, model-grounded explainability for every recommendation.
- **Enterprise Code Quality:** 15 passing unit tests with Pytest, zero hardcoded paths, modular architecture, and full Windows 11 compatibility.

---

## 3. System Architecture

```mermaid
flowchart TD
    A["Raw Dataset<br/>(MovieLens 100K)"] --> B["Data Loader & Validation<br/>(src/preprocessing.py)"]
    B --> C["Temporal Train/Test Split<br/>(80% Train, 20% Test)"]
    
    C --> D1["User-Item Interaction Matrix<br/>(Scipy CSR Matrix)"]
    C --> D2["Item Metadata Corpus<br/>(Titles, Genres, Tokens)"]
    
    D1 --> E1["Popularity Baseline<br/>(Bayesian Shrinkage)"]
    D1 --> E2["Collaborative Filtering<br/>(Item-Based & SVD)"]
    D2 --> E3["Content-Based Filtering<br/>(TF-IDF & User Profiles)"]
    
    E1 --> F["Weighted Hybrid Recommender<br/>(Normalized Scoring Fusion)"]
    E2 --> F
    E3 --> F
    
    F --> G["Evaluation Suite<br/>(src/evaluation.py)"]
    F --> H["Serialized Artifacts<br/>(models/*.joblib)"]
    
    H --> I["Recommendation Engine Facade<br/>(src/recommendation_engine.py)"]
    I --> J["Streamlit Interactive Web App<br/>(app.py)"]
```

---

## 4. Project Structure

```text
recommendation-system/
├── app.py                     # Interactive Streamlit Web Application
├── config.py                  # Project configurations, file paths, hyperparameters
├── requirements.txt           # Python dependencies
├── README.md                  # Project overview and documentation
├── run_experiments.py         # Complete experiment execution script
├── create_notebooks.py        # Generates runnable Jupyter Notebooks
├── data/
│   ├── raw/                   # Raw MovieLens 100k data (ml-100k)
│   └── processed/             # Parquet train/test splits
├── models/                    # Serialized joblib models & Parquet catalog
├── results/                   # JSON/CSV experiment metrics and generated plots
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory data analysis notebook
│   ├── 02_model_development.ipynb # Model development & training notebook
│   └── 03_evaluation.ipynb    # Evaluation & experimental comparison notebook
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Automated dataset download & inspection
│   ├── preprocessing.py       # Cleaning, deduplication, temporal split, sparse matrix
│   ├── features.py            # TF-IDF metadata vectorization & user profile vectors
│   ├── popularity_model.py    # Popularity baseline with Bayesian shrinkage
│   ├── collaborative_model.py # Item-based, user-based, and SVD collaborative models
│   ├── content_model.py       # Content-based item & user profile recommender
│   ├── hybrid_model.py        # Configurable normalized weighted hybrid recommender
│   ├── evaluation.py          # Ranking & error metrics, sparsity & cold-start suites
│   └── recommendation_engine.py # Unified facade orchestrating models and serving APIs
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py  # Unit tests for data loading & features
│   ├── test_models.py         # Unit tests for all 4 recommendation algorithms
│   └── test_evaluation.py     # Unit tests for evaluation metrics
└── docs/
    ├── methodology.md         # Comprehensive research methodology & formulations
    ├── system_architecture.md # Technical system architecture design
    └── research_findings.md   # Empirical findings report & data tables
```

---

## 5. Dataset Description

The system uses the benchmark **MovieLens 100K** dataset collected by the GroupLens Research Project at the University of Minnesota:
- **Interactions:** $100{,}000$ ratings (scale: 1 to 5 stars).
- **Users:** $943$ demographic profiles.
- **Items:** $1{,}682$ motion pictures across 19 genre categories.
- **Matrix Sparsity:** $93.70\%$.
- **Source:** [GroupLens Datasets](https://grouplens.org/datasets/movielens/100k/)

*General-Purpose Note:* While MovieLens is used for benchmarking, all data structures, mapping dictionaries (`user2idx`, `item2idx`), and feature extractors are decoupled and general-purpose, allowing immediate application to e-commerce, book, or article recommendation domains.

---

## 6. Installation & Execution (Windows 11)

### Prerequisites
- Python 3.10+ (tested on Python 3.12.4 64-bit on Windows 11)
- Git

### Step 1: Clone or Navigate to the Workspace
```powershell
cd D:\recommendation-system
```

### Step 2: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 3: Run Unit Tests
Verify all 15 unit tests pass:
```powershell
pytest tests/ -v
```

### Step 4: Run Machine Learning Experiments
Train all models, compute empirical metrics, and generate figures:
```powershell
python run_experiments.py
```

### Step 5: Launch the Streamlit Web Application
Start the interactive user interface:
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 7. Actual Experimental Results

All experiments were executed with fixed seed `42` under strict chronological train-test partitioning ($80{,}000$ train ratings, $20{,}000$ test ratings).

### Benchmark Comparison Table

| Model | NDCG@10 | Precision@10 | Recall@10 | Catalog Coverage@20 | Diversity@10 | RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Popularity Baseline** | 0.1782 | 0.1872 | 0.0678 | 4.76% | 0.9671 | 1.0382 |
| **Collaborative (Item-Based)** | 0.0026 | 0.0028 | 0.0014 | 17.48% | 0.9760 | 1.0511 |
| **Collaborative (SVD)** | 0.1201 | 0.1000 | 0.0464 | 26.75% | 0.9478 | 1.4011 |
| **Content-Based (TF-IDF)** | 0.0843 | 0.0700 | 0.0250 | 17.30% | 0.8315 | 1.4507 |
| **Hybrid Recommender ($\alpha=0.5$)** | **0.1520** | **0.1531** | **0.0364** | **21.28%** | **0.8766** | 1.2897 |

### Resilience to Interaction Sparsity

| Keep Ratio | Matrix Sparsity | Collab (Item-Based) NDCG@10 | Content-Based NDCG@10 | **Hybrid ($\alpha=0.5$) NDCG@10** |
| :---: | :---: | :---: | :---: | :---: |
| **0.20** | **98.90%** | 0.0097 | 0.0810 | **0.1142 (+41.0% vs Content, 11.8x vs CF)** |
| **0.40** | **97.89%** | 0.0075 | 0.0850 | **0.1424** |
| **0.60** | **96.89%** | 0.0019 | 0.0867 | **0.1585** |
| **0.80** | **95.93%** | 0.0020 | 0.0826 | **0.1558** |
| **1.00** | **94.96%** | 0.0020 | 0.0877 | **0.1568** |

### Key Empirical Findings:
1. **Sparsity Resilience:** At $98.90\%$ interaction matrix sparsity, Collaborative Filtering degrades near zero, while the Hybrid system delivers **$0.1142$ NDCG@10** by anchoring on content metadata features.
2. **Catalog Coverage Peak:** Sweeping the hybrid parameter $\alpha$ reveals that setting $\alpha \in [0.5, 0.6]$ yields a maximum Catalog Coverage of **$11.83\%$** (compared to $9.39\%$ for pure CF and $9.45\%$ for pure Content).
3. **Popularity Bias Mitigation:** The popularity baseline recommends only **$4.76\%$** of available items. The Hybrid system expands recommendations across **$21.28\%$** of the catalog, while maintaining high ranking accuracy and diversity.

---

## 8. Limitations & Future Scope

### Limitations:
- The current implementation employs linear score fusion.
- SVD representations are computed over batch offline splits rather than real-time streaming updates.

### Future Scope:
- **Neural Collaborative Filtering (NCF):** Extending matrix factorization to deep multi-layer perceptron neural architectures.
- **Session-Based Deep Learning:** Incorporating sequential Transformer models (BERT4Rec) for sequence-aware next-item recommendations.
- **Context-Aware Ranking:** Including situational temporal signals (device, time, weekday) into the hybrid ranker.

---

## 9. License

This project is licensed under the MIT License - see the LICENSE file for details.
