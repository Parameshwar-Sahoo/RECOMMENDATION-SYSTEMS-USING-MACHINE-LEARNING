"""
Generates valid Jupyter Notebooks (.ipynb) for the recommendation system project:
1. notebooks/01_eda.ipynb
2. notebooks/02_model_development.ipynb
3. notebooks/03_evaluation.ipynb
"""

import json
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent / "notebooks"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.12.4"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }


def md_cell(source):
    lines = [line + "\n" for line in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines
    }


def code_cell(source):
    lines = [line + "\n" for line in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines
    }


def create_01_eda():
    cells = [
        md_cell("""# 01. Exploratory Data Analysis (MovieLens 100K)
This notebook performs comprehensive exploratory data analysis on user-item interaction ratings, user demographics, and item metadata catalog features.
"""),
        code_cell("""import sys
from pathlib import Path
project_root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_complete_dataset, get_dataset_statistics
from src.preprocessing import clean_and_validate_data
from config import USER_COL, ITEM_COL, RATING_COL, TIMESTAMP_COL, TITLE_COL, GENRES_COL

sns.set_theme(style="whitegrid")
print("Libraries imported successfully.")
"""),
        md_cell("## 1. Load Dataset Components"),
        code_cell("""ratings_raw, items_raw, users_raw = load_complete_dataset()
print(f"Raw ratings count: {len(ratings_raw):,}")
print(f"Raw items count: {len(items_raw):,}")
print(f"Raw users count: {len(users_raw):,}")
"""),
        md_cell("## 2. Data Cleaning & Validation"),
        code_cell("""ratings, items = clean_and_validate_data(ratings_raw, items_raw)
stats = get_dataset_statistics(ratings, items, users_raw)

print("Dataset Summary:")
for k, v in stats.items():
    if k != "rating_distribution":
        print(f"  {k}: {v}")
"""),
        md_cell("## 3. Rating Distribution Analysis"),
        code_cell("""fig, ax = plt.subplots(figsize=(8, 4))
rating_counts = ratings[RATING_COL].value_counts().sort_index()
rating_counts.plot(kind="bar", color="#3b82f6", ax=ax)
ax.set_title("User Rating Distribution (1 to 5 Stars)", fontsize=14, fontweight="bold")
ax.set_xlabel("Star Rating", fontsize=12)
ax.set_ylabel("Number of Ratings", fontsize=12)
plt.tight_layout()
plt.show()
"""),
        md_cell("## 4. User Interaction Frequency (Long-Tail Distribution)"),
        code_cell("""user_activity = ratings.groupby(USER_COL).size()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(user_activity, bins=50, kde=True, color="#8b5cf6", ax=ax1)
ax1.set_title("Distribution of Ratings per User", fontsize=12, fontweight="bold")
ax1.set_xlabel("Ratings Count")

sns.boxplot(x=user_activity, color="#c4b5fd", ax=ax2)
ax2.set_title("Boxplot of User Activity", fontsize=12, fontweight="bold")
ax2.set_xlabel("Ratings Count")
plt.tight_layout()
plt.show()
"""),
        md_cell("## 5. Item Popularity Distribution"),
        code_cell("""item_popularity = ratings.groupby(ITEM_COL).size().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(np.arange(len(item_popularity)), item_popularity.values, color="#ec4899", lw=2)
ax.set_yscale("log")
ax.set_title("Item Interaction Long-Tail Curve (Log Scale)", fontsize=13, fontweight="bold")
ax.set_xlabel("Item Rank by Popularity")
ax.set_ylabel("Number of Ratings (log scale)")
plt.tight_layout()
plt.show()
"""),
        md_cell("## 6. Genre Frequency Analysis"),
        code_cell("""from src.data_loader import ML_GENRE_NAMES
genre_counts = {}
for g in ML_GENRE_NAMES:
    if g in items.columns:
        genre_counts[g] = items[g].sum()

df_genres = pd.Series(genre_counts).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
df_genres.plot(kind="barh", color="#10b981", ax=ax)
ax.set_title("Item Catalog Distribution Across Genres", fontsize=13, fontweight="bold")
ax.set_xlabel("Number of Items")
plt.tight_layout()
plt.show()
""")
    ]
    with open(NOTEBOOKS_DIR / "01_eda.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(cells), f, indent=2)


def create_02_model_development():
    cells = [
        md_cell("""# 02. Recommendation Model Development
Demonstrates development, training, and standalone prediction for:
1. Popularity-Based Baseline (Bayesian IMDB Weighted Rating)
2. Collaborative Filtering (Item-Based CF, User-Based CF, and Matrix Factorization SVD)
3. Content-Based Filtering (TF-IDF Metadata Vectorization + Cosine Similarity)
4. Weighted Hybrid Recommendation Model (Normalized Collab + Content Fusion)
"""),
        code_cell("""import sys
from pathlib import Path
project_root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(project_root))

import pandas as pd
from src.data_loader import load_complete_dataset
from src.preprocessing import clean_and_validate_data, train_test_split_temporal, InteractionDataset
from src.popularity_model import PopularityRecommender
from src.collaborative_model import CollaborativeRecommender
from src.content_model import ContentBasedRecommender
from src.hybrid_model import HybridRecommender

print("Initializing data splits...")
ratings_raw, items_raw, _ = load_complete_dataset()
ratings, items = clean_and_validate_data(ratings_raw, items_raw)
train_df, test_df = train_test_split_temporal(ratings)
dataset = InteractionDataset(train_df, test_df)
print(f"Train size: {len(train_df):,}, Test size: {len(test_df):,}")
"""),
        md_cell("## 1. Popularity-Based Baseline"),
        code_cell("""pop_model = PopularityRecommender(damping_factor=10.0)
pop_model.fit(train_df)

user_id = 1
pop_recs = pop_model.recommend(user_id=user_id, top_n=5)
print(f"Top 5 Popularity Recommendations for User {user_id}:")
for it, score, exp in pop_recs:
    print(f"  Item {it}: Score {score:.2f} | {exp}")
"""),
        md_cell("## 2. Collaborative Filtering (Item-Based CF)"),
        code_cell("""cf_model = CollaborativeRecommender(mode="item_based", k_neighbors=40)
cf_model.fit(train_df, dataset)

cf_recs = cf_model.recommend(user_id=user_id, top_n=5)
print(f"Top 5 Item-Based CF Recommendations for User {user_id}:")
for it, score, exp in cf_recs:
    print(f"  Item {it}: Score {score:.2f} | {exp}")
"""),
        md_cell("## 3. Collaborative Filtering (SVD Latent Factors)"),
        code_cell("""svd_model = CollaborativeRecommender(mode="svd", n_factors=30)
svd_model.fit(train_df, dataset)

svd_recs = svd_model.recommend(user_id=user_id, top_n=5)
print(f"Top 5 SVD Recommendations for User {user_id}:")
for it, score, exp in svd_recs:
    print(f"  Item {it}: Score {score:.2f} | {exp}")
"""),
        md_cell("## 4. Content-Based Filtering (TF-IDF & User Profile)"),
        code_cell("""cb_model = ContentBasedRecommender()
cb_model.fit(train_df, items)

cb_recs = cb_model.recommend(user_id=user_id, top_n=5)
print(f"Top 5 Content-Based Recommendations for User {user_id}:")
for it, score, exp in cb_recs:
    print(f"  Item {it}: Score {score:.2f} | {exp}")
"""),
        md_cell("## 5. Weighted Hybrid Recommendation Model"),
        code_cell("""hybrid_model = HybridRecommender(
    collaborative_model=cf_model,
    content_model=cb_model,
    popularity_model=pop_model,
    alpha=0.5
)
hybrid_model.fit(train_df, items, fit_submodels=False)

hybrid_recs = hybrid_model.recommend(user_id=user_id, top_n=5)
print(f"Top 5 Hybrid Recommendations (alpha=0.5) for User {user_id}:")
for it, score, exp in hybrid_recs:
    print(f"  Item {it}: Score {score:.2f} | {exp}")
""")
    ]
    with open(NOTEBOOKS_DIR / "02_model_development.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(cells), f, indent=2)


def create_03_evaluation():
    cells = [
        md_cell("""# 03. Model Evaluation & Research Experiments
Runs empirical evaluation across models:
- Ranking metrics: Precision@K, Recall@K, F1@K, NDCG@K
- Error metrics: RMSE, MAE
- Catalog Coverage & Diversity
- Cold-Start and Sparsity Studies
"""),
        code_cell("""import sys
from pathlib import Path
project_root = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(project_root))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import RESULTS_DIR

sns.set_theme(style="whitegrid")
print("Reading saved empirical results from:", RESULTS_DIR)
"""),
        md_cell("## 1. Comprehensive Model Benchmark Comparison"),
        code_cell("""bench_csv = RESULTS_DIR / "benchmark_results.csv"
if bench_csv.exists():
    df_bench = pd.read_csv(bench_csv)
    display(df_bench)
else:
    print("Benchmark results not found. Run run_experiments.py first.")
"""),
        md_cell("## 2. Ranking Quality (NDCG@10) vs Catalog Coverage"),
        code_cell("""if bench_csv.exists():
    fig, ax = plt.subplots(figsize=(10, 5))
    df_bench.plot(x="Model", y=["NDCG@10", "Catalog_Coverage@20"], kind="bar", ax=ax, colormap="viridis")
    ax.set_title("NDCG@10 vs Catalog Coverage Across Recommendation Algorithms", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.show()
"""),
        md_cell("## 3. Hybrid Alpha Sensitivity Trade-Off"),
        code_cell("""alpha_csv = RESULTS_DIR / "alpha_sensitivity_results.csv"
if alpha_csv.exists():
    df_alpha = pd.read_csv(alpha_csv)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(df_alpha["Alpha"], df_alpha["NDCG@10"], "o-", label="NDCG@10", color="#4361ee", lw=2)
    ax.plot(df_alpha["Alpha"], df_alpha["Catalog_Coverage@10"], "s-", label="Coverage@10", color="#f72585", lw=2)
    ax.set_xlabel("Hybrid Collaborative Weight (alpha) [0=Content, 1=Collab]")
    ax.set_ylabel("Score")
    ax.set_title("Alpha Parameter Sensitivity Curve", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.show()
"""),
        md_cell("## 4. Interaction Sparsity Analysis"),
        code_cell("""sparsity_csv = RESULTS_DIR / "sparsity_results.csv"
if sparsity_csv.exists():
    df_sp = pd.read_csv(sparsity_csv)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for m, grp in df_sp.groupby("Model"):
        ax.plot(grp["Sparsity_Percent"], grp["NDCG@10"], "o-", label=m, lw=2)
    ax.set_xlabel("Matrix Sparsity (%)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Model Resilience Under Sparsity Degradation", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.show()
""")
    ]
    with open(NOTEBOOKS_DIR / "03_evaluation.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(cells), f, indent=2)


if __name__ == "__main__":
    create_01_eda()
    create_02_model_development()
    create_03_evaluation()
    print("All 3 Jupyter Notebooks generated successfully in notebooks/")
