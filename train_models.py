"""
==============================================================================
Project: Recommendation Systems Using Machine Learning
Script: train_models.py
Description: Beginner-friendly training and evaluation pipeline for the 4 models:
             1. Popularity-Based Recommender
             2. Collaborative Filtering (User-Based)
             3. Content-Based Filtering (Genres & TF-IDF)
             4. Hybrid Recommendation System
==============================================================================
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path so modules can be imported smoothly
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure Windows PowerShell displays UTF-8 characters cleanly
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    MODELS_DIR,
    RESULTS_DIR,
    PROCESSED_DATA_DIR,
    COLD_START_THRESHOLD,
    ALPHA_GRID,
    SPARSITY_KEEP_RATIOS,
    USER_COL,
    ITEM_COL,
    RATING_COL,
    TITLE_COL,
    GENRES_COL
)
from src.data_loader import load_complete_dataset, get_dataset_statistics
from src.preprocessing import clean_and_validate_data, train_test_split_temporal, InteractionDataset
from src.popularity_model import PopularityRecommender
from src.collaborative_model import CollaborativeRecommender
from src.content_model import ContentBasedRecommender
from src.hybrid_model import HybridRecommender
from src.evaluation import (
    run_benchmark_comparison,
    run_cold_start_study,
    run_sparsity_study,
    run_alpha_sensitivity_study
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_evaluation_charts(results_dir: Path = RESULTS_DIR) -> None:
    """
    Creates and saves clean comparison charts for your academic presentation and report:
    1. NDCG@10 and Catalog Coverage comparison bar chart
    2. Precision@K and Recall@K comparison
    3. Hybrid Alpha sensitivity curve
    4. Sparsity resilience curve
    """
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({"font.sans-serif": "Arial", "font.family": "sans-serif"})

    bench_csv = results_dir / "benchmark_results.csv"
    if bench_csv.exists():
        df_bench = pd.read_csv(bench_csv)

        # 1. NDCG@10 Ranking Quality vs Catalog Coverage
        fig, ax1 = plt.subplots(figsize=(10, 5))
        x = np.arange(len(df_bench))
        width = 0.35

        ax1.bar(x - width/2, df_bench["NDCG@10"], width, label="NDCG@10 (Ranking Quality)", color="#2563eb")
        cov_col = "Catalog_Coverage@20" if "Catalog_Coverage@20" in df_bench.columns else "Catalog_Coverage@10"
        ax1.bar(x + width/2, df_bench[cov_col], width, label="Catalog Coverage@20 (Item Variety)", color="#06b6d4")

        ax1.set_ylabel("Metric Score (0.0 to 1.0)", fontsize=11)
        ax1.set_title("Recommendation Algorithms: Ranking Quality (NDCG@10) vs Catalog Coverage", fontsize=13, fontweight="bold", pad=12)
        ax1.set_xticks(x)
        ax1.set_xticklabels(df_bench["Model"], rotation=15, ha="right", fontsize=10)
        ax1.legend(loc="upper left")
        ax1.grid(axis="y", linestyle="--", alpha=0.7)

        fig.tight_layout()
        fig.savefig(results_dir / "fig_benchmark_comparison.png", dpi=300)
        plt.close(fig)

        # 2. Precision@10 vs Recall@10 Bar Chart
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.bar(x - width/2, df_bench["Precision@10"], width, label="Precision@10", color="#10b981")
        ax2.bar(x + width/2, df_bench["Recall@10"], width, label="Recall@10", color="#f59e0b")
        ax2.set_ylabel("Metric Score", fontsize=11)
        ax2.set_title("Model Comparison: Precision@10 and Recall@10", fontsize=13, fontweight="bold", pad=12)
        ax2.set_xticks(x)
        ax2.set_xticklabels(df_bench["Model"], rotation=15, ha="right", fontsize=10)
        ax2.legend(loc="upper right")
        ax2.grid(axis="y", linestyle="--", alpha=0.7)

        fig2.tight_layout()
        fig2.savefig(results_dir / "fig_precision_recall.png", dpi=300)
        plt.close(fig2)

    # 3. Alpha Sensitivity Curve
    alpha_csv = results_dir / "alpha_sensitivity_results.csv"
    if alpha_csv.exists():
        df_alpha = pd.read_csv(alpha_csv)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(df_alpha["Alpha"], df_alpha["NDCG@10"], marker="o", linewidth=2.5, color="#6366f1", label="NDCG@10")
        ax.plot(df_alpha["Alpha"], df_alpha["Catalog_Coverage@10"], marker="s", linewidth=2.5, color="#ec4899", label="Coverage@10")
        ax.set_xlabel("Hybrid Weight (alpha) [0 = Pure Content, 1 = Pure Collaborative]", fontsize=11)
        ax.set_ylabel("Score", fontsize=11)
        ax.set_title("Effect of Hybrid Weight (alpha) on Quality & Coverage", fontsize=13, fontweight="bold", pad=12)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.6)
        fig.tight_layout()
        fig.savefig(results_dir / "fig_alpha_sensitivity.png", dpi=300)
        plt.close(fig)


def train_and_evaluate_all():
    """
    Main function executing the complete machine learning workflow:
    1. Loads dataset
    2. Cleans & prepares data
    3. Trains the 4 recommendation algorithms
    4. Evaluates them against test data
    5. Saves trained models & generates summary charts
    """
    print("\n" + "=" * 70)
    print("STEP 1: LOADING AND PREPROCESSING DATASET (MovieLens 100K)")
    print("=" * 70)
    raw_ratings, raw_items, raw_users = load_complete_dataset()
    clean_ratings, clean_items = clean_and_validate_data(raw_ratings, raw_items)

    # Save clean items catalog for the Streamlit app
    clean_items.to_parquet(MODELS_DIR / "items_catalog.parquet")

    # Generate and print dataset statistics
    stats = get_dataset_statistics(clean_ratings, clean_items, raw_users)
    with open(RESULTS_DIR / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Total Users        : {stats['num_users']:,}")
    print(f"Total Movies       : {stats['num_items']:,}")
    print(f"Total Ratings      : {stats['num_ratings']:,}")
    print(f"Matrix Sparsity    : {stats['sparsity_percent']:.2f}%")
    print(f"Average Star Rating: {stats['mean_rating']:.2f} / 5.0")

    # Split dataset into 80% train and 20% test (Chronological split to prevent data leakage)
    train_df, test_df = train_test_split_temporal(clean_ratings)
    train_df.to_parquet(PROCESSED_DATA_DIR / "train_ratings.parquet")
    test_df.to_parquet(PROCESSED_DATA_DIR / "test_ratings.parquet")
    dataset = InteractionDataset(train_df, test_df)

    print(f"\nTraining Split     : {len(train_df):,} ratings (80%)")
    print(f"Testing Split      : {len(test_df):,} ratings (20%)")

    print("\n" + "=" * 70)
    print("STEP 2: TRAINING THE FOUR RECOMMENDATION ALGORITHMS")
    print("=" * 70)

    # Algorithm 1: Popularity Baseline
    print("--> Training Algorithm 1: Popularity-Based Recommender (Bayesian Shrinkage)...")
    pop_model = PopularityRecommender(damping_factor=10.0)
    pop_model.fit(train_df)
    pop_model.save(MODELS_DIR / "popularity_model.joblib")

    # Algorithm 2: Collaborative Filtering (User-Based)
    print("--> Training Algorithm 2: Collaborative Filtering (User-Based with Cosine Similarity)...")
    cf_user_model = CollaborativeRecommender(mode="user_based", k_neighbors=40)
    cf_user_model.fit(train_df, dataset)
    cf_user_model.save(MODELS_DIR / "cf_user_model.joblib")

    # Also save item-based for comparison
    cf_item_model = CollaborativeRecommender(mode="item_based", k_neighbors=40)
    cf_item_model.fit(train_df, dataset)
    cf_item_model.save(MODELS_DIR / "cf_item_model.joblib")

    # Algorithm 3: Content-Based Filtering
    print("--> Training Algorithm 3: Content-Based Filtering (Movie Genres & TF-IDF)...")
    content_model = ContentBasedRecommender()
    content_model.fit(train_df, clean_items)
    content_model.save(MODELS_DIR / "content_model.joblib")

    # Algorithm 4: Hybrid Recommendation System
    print("--> Training Algorithm 4: Hybrid Recommender (Weighted Fusion, alpha=0.5)...")
    hybrid_model = HybridRecommender(
        collaborative_model=cf_item_model,
        content_model=content_model,
        popularity_model=pop_model,
        alpha=0.5
    )
    hybrid_model.fit(train_df, clean_items, fit_submodels=False)
    hybrid_model.save(MODELS_DIR / "hybrid_model.joblib")

    print("\n" + "=" * 70)
    print("STEP 3: EVALUATING ALL MODELS ON UNSEEN TEST DATA")
    print("=" * 70)

    models_to_evaluate = {
        "Popularity Baseline": pop_model,
        "Collaborative Filtering (User-Based)": cf_user_model,
        "Collaborative Filtering (Item-Based)": cf_item_model,
        "Content-Based (TF-IDF Genres)": content_model,
        "Hybrid Model (alpha=0.5)": hybrid_model
    }

    item_sim_matrix = content_model.feature_extractor.item_sim_matrix
    item2idx = content_model.feature_extractor.item2idx

    # Run Benchmark Comparison
    bench_df = run_benchmark_comparison(
        models=models_to_evaluate,
        test_df=test_df,
        dataset=dataset,
        k_list=[5, 10, 20],
        item_sim_matrix=item_sim_matrix,
        item2idx=item2idx
    )
    bench_df.to_csv(RESULTS_DIR / "benchmark_results.csv", index=False)
    bench_df.to_json(RESULTS_DIR / "benchmark_results.json", orient="records", indent=2)

    print("\nMODEL BENCHMARK COMPARISON TABLE:")
    cols_to_show = ["Model", "Precision@10", "Recall@10", "F1@10", "NDCG@10", "Catalog_Coverage@20", "RMSE"]
    available_cols = [c for c in cols_to_show if c in bench_df.columns]
    print(bench_df[available_cols].to_string(index=False))

    # Run Alpha Sensitivity Study
    print("\n--> Running Hybrid Weight (alpha) sensitivity analysis...")
    alpha_df = run_alpha_sensitivity_study(
        hybrid_model=hybrid_model,
        test_df=test_df,
        dataset=dataset,
        alphas=ALPHA_GRID
    )
    alpha_df.to_csv(RESULTS_DIR / "alpha_sensitivity_results.csv", index=False)
    alpha_df.to_json(RESULTS_DIR / "alpha_sensitivity_results.json", orient="records", indent=2)

    # Generate charts
    print("\n--> Generating evaluation charts in results/...")
    generate_evaluation_charts(RESULTS_DIR)

    print("\n" + "=" * 70)
    print("TRAINING & EVALUATION COMPLETE!")
    print("All models saved in: models/")
    print("All results saved in: results/")
    print("Launch Streamlit app with: streamlit run app.py")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    train_and_evaluate_all()
