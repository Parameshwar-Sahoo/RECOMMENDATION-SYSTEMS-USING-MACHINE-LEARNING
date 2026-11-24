"""
Comprehensive Experiment Runner.
Executes the full research pipeline on the MovieLens 100K benchmark:
1. Trains and serializes all recommendation models.
2. Evaluates standard benchmark metrics (Precision@K, Recall@K, F1@K, NDCG@K, Coverage, RMSE, MAE).
3. Evaluates cold-start user resilience (users with <= 5 ratings).
4. Conducts interaction sparsity scaling study (20% to 100% density).
5. Conducts alpha sensitivity grid experiment (alpha 0.0 to 1.0).
6. Persists structured results (JSON & CSV) and generates publication-grade visualizations.
"""

import sys
from pathlib import Path
_project_root = str(Path(__file__).resolve().parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import logging
import json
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
    RANDOM_SEED
)
from src.recommendation_engine import RecommendationEngine
from src.evaluation import (
    run_benchmark_comparison,
    run_cold_start_study,
    run_sparsity_study,
    run_alpha_sensitivity_study
)
from src.popularity_model import PopularityRecommender
from src.collaborative_model import CollaborativeRecommender
from src.content_model import ContentBasedRecommender
from src.hybrid_model import HybridRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_experiment_charts(results_dir: Path = RESULTS_DIR) -> None:
    """Generates visual charts from empirical experiment results and saves them."""
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({"font.sans-serif": "Arial", "font.family": "sans-serif"})

    # 1. Benchmark Comparison Chart (NDCG@10 vs Catalog Coverage)
    bench_csv = results_dir / "benchmark_results.csv"
    if bench_csv.exists():
        df_bench = pd.read_csv(bench_csv)
        fig, ax1 = plt.subplots(figsize=(10, 5))

        x = np.arange(len(df_bench))
        width = 0.35

        rects1 = ax1.bar(x - width/2, df_bench["NDCG@10"], width, label="NDCG@10", color="#4361ee")
        rects2 = ax1.bar(x + width/2, df_bench["Catalog_Coverage@20"], width, label="Catalog Coverage@20", color="#4cc9f0")

        ax1.set_ylabel("Score (0.0 to 1.0)", fontsize=12)
        ax1.set_title("Algorithm Benchmark Comparison: Ranking Quality vs Catalog Coverage", fontsize=14, fontweight="bold", pad=15)
        ax1.set_xticks(x)
        ax1.set_xticklabels(df_bench["Model"], rotation=15, ha="right", fontsize=11)
        ax1.legend(loc="upper left")
        ax1.grid(axis="y", linestyle="--", alpha=0.7)

        fig.tight_layout()
        chart_path = results_dir / "fig_benchmark_comparison.png"
        fig.savefig(chart_path, dpi=300)
        plt.close(fig)
        logger.info(f"Saved benchmark chart to {chart_path}")

    # 2. Alpha Sensitivity Plot
    alpha_csv = results_dir / "alpha_sensitivity_results.csv"
    if alpha_csv.exists():
        df_alpha = pd.read_csv(alpha_csv)
        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(df_alpha["Alpha"], df_alpha["NDCG@10"], marker="o", linewidth=2.5, color="#7209b7", label="NDCG@10 (Ranking Quality)")
        ax.plot(df_alpha["Alpha"], df_alpha["Catalog_Coverage@10"], marker="s", linewidth=2.5, color="#f72585", label="Catalog Coverage@10")
        ax.plot(df_alpha["Alpha"], df_alpha["Recall@10"], marker="^", linewidth=2.0, linestyle="--", color="#3a0ca3", label="Recall@10")

        ax.set_xlabel("Hybrid Collaborative Weight (alpha) [0=Content-Only, 1=Collab-Only]", fontsize=12, labelpad=10)
        ax.set_ylabel("Metric Value", fontsize=12)
        ax.set_title("Impact of Hybrid Weighting Parameter (alpha) on Recommendation Performance", fontsize=14, fontweight="bold", pad=15)
        ax.set_xticks(df_alpha["Alpha"])
        ax.legend(loc="best")
        ax.grid(True, linestyle="--", alpha=0.6)

        fig.tight_layout()
        chart_path = results_dir / "fig_alpha_sensitivity.png"
        fig.savefig(chart_path, dpi=300)
        plt.close(fig)
        logger.info(f"Saved alpha sensitivity chart to {chart_path}")

    # 3. Sparsity Experiment Plot
    sparsity_csv = results_dir / "sparsity_results.csv"
    if sparsity_csv.exists():
        df_sp = pd.read_csv(sparsity_csv)
        fig, ax = plt.subplots(figsize=(9, 5))

        for model_name, grp in df_sp.groupby("Model"):
            ax.plot(grp["Sparsity_Percent"], grp["NDCG@10"], marker="o", linewidth=2.2, label=model_name)

        ax.set_xlabel("Interaction Matrix Sparsity (%)", fontsize=12, labelpad=10)
        ax.set_ylabel("NDCG@10 (Higher is Better)", fontsize=12)
        ax.set_title("Recommender Resilience Under Varying Interaction Sparsity", fontsize=14, fontweight="bold", pad=15)
        ax.legend(loc="best")
        ax.grid(True, linestyle="--", alpha=0.6)

        fig.tight_layout()
        chart_path = results_dir / "fig_sparsity_analysis.png"
        fig.savefig(chart_path, dpi=300)
        plt.close(fig)
        logger.info(f"Saved sparsity chart to {chart_path}")

    # 4. Cold-Start Comparison Plot
    cold_csv = results_dir / "cold_start_results.csv"
    if cold_csv.exists():
        df_cold = pd.read_csv(cold_csv)
        fig, ax = plt.subplots(figsize=(9, 4.5))

        sns.barplot(data=df_cold, x="Model", y="NDCG@10", ax=ax, palette="viridis")
        ax.set_title(f"Recommendation Performance for Cold-Start Users (<= {COLD_START_THRESHOLD} ratings)", fontsize=13, fontweight="bold", pad=12)
        ax.set_ylabel("NDCG@10", fontsize=11)
        ax.set_xlabel("Recommendation Model", fontsize=11)
        ax.set_xticklabels(df_cold["Model"], rotation=15, ha="right")

        for p in ax.patches:
            height = p.get_height()
            ax.annotate(f"{height:.3f}", (p.get_x() + p.get_width() / 2., height),
                        ha="center", va="bottom", fontsize=10, xytext=(0, 3), textcoords="offset points")

        fig.tight_layout()
        chart_path = results_dir / "fig_cold_start.png"
        fig.savefig(chart_path, dpi=300)
        plt.close(fig)
        logger.info(f"Saved cold-start chart to {chart_path}")


def main():
    logger.info("Initializing Recommendation Engine and training models...")
    engine = RecommendationEngine()
    engine.train_and_save()

    # Load preprocessed datasets
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train_ratings.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test_ratings.parquet")
    dataset = engine.dataset
    items_df = engine.items_df

    # Prepare model dictionary for benchmark
    models = {
        "Popularity Baseline": engine.popularity_model,
        "Collaborative (Item-Based)": engine.cf_item_model,
        "Collaborative (SVD)": engine.cf_svd_model,
        "Content-Based (TF-IDF)": engine.content_model,
        "Hybrid Recommender (alpha=0.5)": engine.hybrid_model
    }

    item_sim_matrix = engine.content_model.feature_extractor.item_sim_matrix
    item2idx = engine.content_model.feature_extractor.item2idx

    # ========================================================================
    # 1. Benchmark Evaluation
    # ========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT 1: Comprehensive Model Benchmark Evaluation")
    logger.info("=" * 60)
    bench_df = run_benchmark_comparison(
        models=models,
        test_df=test_df,
        dataset=dataset,
        k_list=[5, 10, 20],
        item_sim_matrix=item_sim_matrix,
        item2idx=item2idx
    )
    bench_df.to_csv(RESULTS_DIR / "benchmark_results.csv", index=False)
    bench_df.to_json(RESULTS_DIR / "benchmark_results.json", orient="records", indent=2)
    print("\nBENCHMARK RESULTS TABLE:")
    print(bench_df.to_string(index=False))

    # ========================================================================
    # 2. Cold-Start User Evaluation
    # ========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT 2: Cold-Start User Resilience Analysis")
    logger.info("=" * 60)
    cold_df = run_cold_start_study(
        models=models,
        test_df=test_df,
        dataset=dataset,
        threshold=COLD_START_THRESHOLD
    )
    if not cold_df.empty:
        cold_df.to_csv(RESULTS_DIR / "cold_start_results.csv", index=False)
        cold_df.to_json(RESULTS_DIR / "cold_start_results.json", orient="records", indent=2)
        print("\nCOLD-START RESULTS TABLE:")
        print(cold_df.to_string(index=False))

    # ========================================================================
    # 3. Hybrid Alpha Sensitivity Experiment
    # ========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT 3: Hybrid Weighting Parameter (α) Sensitivity")
    logger.info("=" * 60)
    alpha_df = run_alpha_sensitivity_study(
        hybrid_model=engine.hybrid_model,
        test_df=test_df,
        dataset=dataset,
        alphas=ALPHA_GRID
    )
    alpha_df.to_csv(RESULTS_DIR / "alpha_sensitivity_results.csv", index=False)
    alpha_df.to_json(RESULTS_DIR / "alpha_sensitivity_results.json", orient="records", indent=2)
    print("\nALPHA SENSITIVITY TABLE:")
    print(alpha_df.to_string(index=False))

    # Reset hybrid alpha to 0.5
    engine.hybrid_model.set_alpha(0.5)

    # ========================================================================
    # 4. Sparsity Scaling Experiment
    # ========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT 4: Data Sparsity Scaling Experiment")
    logger.info("=" * 60)

    def make_pop(tr, it, ds):
        m = PopularityRecommender()
        m.fit(tr)
        return m

    def make_cf(tr, it, ds):
        m = CollaborativeRecommender(mode="item_based")
        m.fit(tr, ds)
        return m

    def make_cb(tr, it, ds):
        m = ContentBasedRecommender()
        m.fit(tr, it)
        return m

    def make_hyb(tr, it, ds):
        pop = make_pop(tr, it, ds)
        cf = make_cf(tr, it, ds)
        cb = make_cb(tr, it, ds)
        hyb = HybridRecommender(collaborative_model=cf, content_model=cb, popularity_model=pop, alpha=0.5)
        hyb.fit(tr, it, fit_submodels=False)
        return hyb

    model_factories = {
        "Collaborative (Item-Based)": make_cf,
        "Content-Based": make_cb,
        "Hybrid (alpha=0.5)": make_hyb
    }

    sparsity_df = run_sparsity_study(
        model_classes=model_factories,
        train_df=train_df,
        test_df=test_df,
        items_df=items_df,
        keep_ratios=SPARSITY_KEEP_RATIOS
    )
    sparsity_df.to_csv(RESULTS_DIR / "sparsity_results.csv", index=False)
    sparsity_df.to_json(RESULTS_DIR / "sparsity_results.json", orient="records", indent=2)
    print("\nSPARSITY RESULTS TABLE:")
    print(sparsity_df.to_string(index=False))

    # ========================================================================
    # 5. Generate Figures
    # ========================================================================
    logger.info("\nGenerating publication and dashboard visual plots...")
    generate_experiment_charts(RESULTS_DIR)
    logger.info("All experiments, artifacts, and figures completed successfully.")


if __name__ == "__main__":
    main()
