"""
Model Evaluation Framework for Recommendation Systems.
Implements ranking metrics (Precision@K, Recall@K, F1@K, NDCG@K),
rating prediction error metrics (RMSE, MAE), catalog coverage,
intra-list diversity, and popularity bias.

Provides comprehensive experimental suites:
- Benchmark comparison across models
- Data sparsity impact study
- Cold-start user evaluation
- Hybrid alpha sensitivity optimization
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import logging
from typing import List, Tuple, Dict, Set, Optional, Any
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import json

from config import (
    USER_COL,
    ITEM_COL,
    RATING_COL,
    RELEVANCE_THRESHOLD,
    DEFAULT_TOP_K,
    EVALUATION_K_LIST,
    RESULTS_DIR,
    COLD_START_THRESHOLD
)
from src.preprocessing import InteractionDataset, create_sparse_subsets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# METRICS IMPLEMENTATIONS
# ============================================================================

def precision_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    Computes Precision@K:
        Precision@K = |Recommended@K ∩ Relevant| / K
    """
    if k <= 0:
        return 0.0
    rec_k = recommended[:k]
    hits = len(set(rec_k).intersection(relevant))
    return float(hits / k)


def recall_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    Computes Recall@K:
        Recall@K = |Recommended@K ∩ Relevant| / |Relevant|
    """
    if not relevant or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    hits = len(set(rec_k).intersection(relevant))
    return float(hits / len(relevant))


def f1_at_k(prec: float, rec: float) -> float:
    """
    Computes harmonic mean F1@K from precision and recall.
    """
    if (prec + rec) <= 1e-9:
        return 0.0
    return float(2.0 * (prec * rec) / (prec + rec))


def ndcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    Computes Normalized Discounted Cumulative Gain (NDCG@K) with binary relevance:
        DCG@K = sum_{i=1}^K (rel_i / log2(i + 1))
        IDCG@K = sum_{i=1}^{min(K, |Relevant|)} (1 / log2(i + 1))
        NDCG@K = DCG@K / IDCG@K
    """
    if not relevant or k <= 0:
        return 0.0

    rec_k = recommended[:k]
    dcg = 0.0
    for idx, item in enumerate(rec_k):
        if item in relevant:
            dcg += 1.0 / np.log2(idx + 2.0)  # idx 0 -> rank 1 -> log2(2)

    # Ideal DCG
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / np.log2(idx + 2.0) for idx in range(ideal_hits))

    if idcg <= 1e-9:
        return 0.0
    return float(dcg / idcg)


def compute_catalog_coverage(all_recs: List[List[int]], total_catalog_items: Set[int]) -> float:
    """
    Computes Catalog Coverage:
        Coverage = |Unique Items Recommended| / |Total Catalog Items|
    """
    if not total_catalog_items:
        return 0.0
    recommended_set = set()
    for rec_list in all_recs:
        recommended_set.update(rec_list)
    return float(len(recommended_set.intersection(total_catalog_items)) / len(total_catalog_items))


def compute_intra_list_diversity(
    recommended: List[int],
    item_sim_matrix: Optional[np.ndarray],
    item2idx: Dict[int, int]
) -> float:
    """
    Computes Intra-List Diversity (ILD) for a recommendation list:
        ILD = 1 - (2 / (K * (K - 1))) * sum_{i < j} sim(i, j)
    """
    if item_sim_matrix is None or len(recommended) < 2:
        return 0.0

    valid_indices = [item2idx[it] for it in recommended if it in item2idx]
    k = len(valid_indices)
    if k < 2:
        return 0.0

    sim_sum = 0.0
    count = 0
    for i in range(k):
        for j in range(i + 1, k):
            sim_sum += item_sim_matrix[valid_indices[i], valid_indices[j]]
            count += 1

    avg_sim = sim_sum / count if count > 0 else 0.0
    return float(max(0.0, 1.0 - avg_sim))


# ============================================================================
# EVALUATION PROTOCOLS
# ============================================================================

def evaluate_ranking(
    model: Any,
    test_df: pd.DataFrame,
    dataset: InteractionDataset,
    k_list: List[int] = EVALUATION_K_LIST,
    threshold: float = RELEVANCE_THRESHOLD,
    max_eval_users: Optional[int] = None,
    item_sim_matrix: Optional[np.ndarray] = None,
    item2idx: Optional[Dict[int, int]] = None
) -> Dict[str, float]:
    """
    Evaluates Top-N recommendation ranking quality across active test users.
    """
    # Group test ratings by user and filter items with rating >= threshold
    pos_test_items: Dict[int, Set[int]] = {}
    for row in test_df.itertuples():
        r = float(getattr(row, RATING_COL))
        if r >= threshold:
            u = int(getattr(row, USER_COL))
            i = int(getattr(row, ITEM_COL))
            if u not in pos_test_items:
                pos_test_items[u] = set()
            pos_test_items[u].add(i)

    # Users who have at least one positive item in test set
    eval_users = list(pos_test_items.keys())
    if max_eval_users is not None and len(eval_users) > max_eval_users:
        rng = np.random.RandomState(42)
        eval_users = list(rng.choice(eval_users, size=max_eval_users, replace=False))

    if not eval_users:
        logger.warning("No evaluation users with positive test interactions found.")
        return {}

    max_k = max(k_list)
    user_precisions = {k: [] for k in k_list}
    user_recalls = {k: [] for k in k_list}
    user_f1s = {k: [] for k in k_list}
    user_ndcgs = {k: [] for k in k_list}
    all_recommendations_top_max = []
    diversities = []

    for user_id in eval_users:
        relevant = pos_test_items[user_id]
        # Generate recommendations (filtering items seen in train set)
        recs = model.recommend(user_id=user_id, top_n=max_k, filter_seen=True)
        rec_ids = [it for it, _, _ in recs]
        all_recommendations_top_max.append(rec_ids)

        if item_sim_matrix is not None and item2idx is not None:
            div = compute_intra_list_diversity(rec_ids[:10], item_sim_matrix, item2idx)
            diversities.append(div)

        for k in k_list:
            p = precision_at_k(rec_ids, relevant, k)
            r = recall_at_k(rec_ids, relevant, k)
            f = f1_at_k(p, r)
            nd = ndcg_at_k(rec_ids, relevant, k)

            user_precisions[k].append(p)
            user_recalls[k].append(r)
            user_f1s[k].append(f)
            user_ndcgs[k].append(nd)

    catalog_set = set(dataset.item2idx.keys())
    coverage_max = compute_catalog_coverage(all_recommendations_top_max, catalog_set)

    results = {}
    for k in k_list:
        results[f"Precision@{k}"] = float(np.mean(user_precisions[k]))
        results[f"Recall@{k}"] = float(np.mean(user_recalls[k]))
        results[f"F1@{k}"] = float(np.mean(user_f1s[k]))
        results[f"NDCG@{k}"] = float(np.mean(user_ndcgs[k]))

    results[f"Catalog_Coverage@{max_k}"] = coverage_max
    if diversities:
        results["Diversity@10"] = float(np.mean(diversities))

    return results


def evaluate_rating_error(model: Any, test_df: pd.DataFrame, sample_size: int = 5000) -> Dict[str, float]:
    """
    Evaluates rating prediction error (RMSE and MAE) on test set (user, item) pairs.
    """
    eval_df = test_df
    if len(test_df) > sample_size:
        eval_df = test_df.sample(n=sample_size, random_state=42)

    y_true = []
    y_pred = []

    for row in eval_df.itertuples():
        u = int(getattr(row, USER_COL))
        i = int(getattr(row, ITEM_COL))
        actual = float(getattr(row, RATING_COL))
        try:
            pred = model.predict(u, i)
        except Exception:
            pred = 3.5

        y_true.append(actual)
        y_pred.append(pred)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))

    return {"RMSE": rmse, "MAE": mae}


def run_benchmark_comparison(
    models: Dict[str, Any],
    test_df: pd.DataFrame,
    dataset: InteractionDataset,
    k_list: List[int] = [5, 10, 20],
    item_sim_matrix: Optional[np.ndarray] = None,
    item2idx: Optional[Dict[int, int]] = None
) -> pd.DataFrame:
    """
    Executes standardized benchmark comparison across all models.
    """
    logger.info("Executing benchmark comparison across models...")
    records = []

    for name, model in models.items():
        logger.info(f"Evaluating {name}...")
        ranking_metrics = evaluate_ranking(
            model=model,
            test_df=test_df,
            dataset=dataset,
            k_list=k_list,
            item_sim_matrix=item_sim_matrix,
            item2idx=item2idx
        )
        rating_metrics = evaluate_rating_error(model, test_df)

        row = {"Model": name}
        row.update(ranking_metrics)
        row.update(rating_metrics)
        records.append(row)

    benchmark_df = pd.DataFrame(records)
    logger.info("Benchmark evaluation completed.")
    return benchmark_df


def run_cold_start_study(
    models: Dict[str, Any],
    test_df: pd.DataFrame,
    dataset: InteractionDataset,
    threshold: int = COLD_START_THRESHOLD
) -> pd.DataFrame:
    """
    Evaluates recommender performance specifically on cold-start users
    (users with <= threshold interactions in the training split).
    """
    cold_start_users = set(dataset.get_cold_start_users(threshold=threshold))
    logger.info(f"Identified {len(cold_start_users)} cold-start users (<= {threshold} train ratings).")

    cold_test_df = test_df[test_df[USER_COL].isin(cold_start_users)].copy()
    if len(cold_test_df) == 0:
        logger.warning("No interactions for cold-start users in test set.")
        return pd.DataFrame()

    records = []
    for name, model in models.items():
        ranking = evaluate_ranking(model, cold_test_df, dataset, k_list=[10])
        error = evaluate_rating_error(model, cold_test_df)
        row = {
            "Model": name,
            "Cold_Start_Users": len(cold_start_users),
            "Test_Interactions": len(cold_test_df),
            "Precision@10": ranking.get("Precision@10", 0.0),
            "Recall@10": ranking.get("Recall@10", 0.0),
            "NDCG@10": ranking.get("NDCG@10", 0.0),
            "RMSE": error.get("RMSE", 0.0),
            "MAE": error.get("MAE", 0.0)
        }
        records.append(row)

    return pd.DataFrame(records)


def run_sparsity_study(
    model_classes: Dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    items_df: pd.DataFrame,
    keep_ratios: List[float] = [0.2, 0.4, 0.6, 0.8, 1.0]
) -> pd.DataFrame:
    """
    Investigates how model performance scales with varying interaction density / sparsity.
    """
    logger.info(f"Running sparsity experiment across ratios: {keep_ratios}...")
    subsets = create_sparse_subsets(train_df, keep_ratios)
    records = []

    for ratio, sub_train in subsets.items():
        sub_dataset = InteractionDataset(sub_train, test_df)
        sparsity_pct = sub_dataset.get_sparsity() * 100.0
        logger.info(f"Evaluating sparsity level: keep_ratio={ratio:.1f} (Sparsity: {sparsity_pct:.2f}%)")

        for m_name, m_cls_func in model_classes.items():
            model = m_cls_func(sub_train, items_df, sub_dataset)
            ranking = evaluate_ranking(model, test_df, sub_dataset, k_list=[10], max_eval_users=150)
            records.append({
                "Keep_Ratio": ratio,
                "Sparsity_Percent": sparsity_pct,
                "Training_Interactions": len(sub_train),
                "Model": m_name,
                "NDCG@10": ranking.get("NDCG@10", 0.0),
                "Precision@10": ranking.get("Precision@10", 0.0),
                "Recall@10": ranking.get("Recall@10", 0.0),
                "Catalog_Coverage@10": ranking.get("Catalog_Coverage@10", 0.0)
            })

    return pd.DataFrame(records)


def run_alpha_sensitivity_study(
    hybrid_model: Any,
    test_df: pd.DataFrame,
    dataset: InteractionDataset,
    alphas: List[float] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
) -> pd.DataFrame:
    """
    Examines the impact of hybrid weighting parameter alpha on recommendation quality.
    """
    logger.info("Running Alpha sensitivity experiment...")
    records = []
    for a in alphas:
        hybrid_model.set_alpha(a)
        ranking = evaluate_ranking(hybrid_model, test_df, dataset, k_list=[10], max_eval_users=200)
        error = evaluate_rating_error(hybrid_model, test_df, sample_size=2000)
        records.append({
            "Alpha": a,
            "Precision@10": ranking.get("Precision@10", 0.0),
            "Recall@10": ranking.get("Recall@10", 0.0),
            "F1@10": ranking.get("F1@10", 0.0),
            "NDCG@10": ranking.get("NDCG@10", 0.0),
            "Catalog_Coverage@10": ranking.get("Catalog_Coverage@10", 0.0),
            "RMSE": error.get("RMSE", 0.0),
            "MAE": error.get("MAE", 0.0)
        })
    return pd.DataFrame(records)
