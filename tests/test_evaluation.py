"""
Unit tests for evaluation metrics and benchmark routines.
"""

import sys
from pathlib import Path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pytest
import numpy as np
import pandas as pd
from src.evaluation import (
    precision_at_k,
    recall_at_k,
    f1_at_k,
    ndcg_at_k,
    compute_catalog_coverage,
    compute_intra_list_diversity,
    evaluate_ranking,
    evaluate_rating_error
)
from src.preprocessing import InteractionDataset
from src.popularity_model import PopularityRecommender
from config import USER_COL, ITEM_COL, RATING_COL, TIMESTAMP_COL


def test_precision_recall_f1():
    recommended = [10, 20, 30, 40, 50]
    relevant = {20, 40, 60}  # Hits in top 5: 20, 40 (2 hits)

    p5 = precision_at_k(recommended, relevant, 5)
    assert p5 == 2.0 / 5.0

    r5 = recall_at_k(recommended, relevant, 5)
    assert r5 == 2.0 / 3.0

    f5 = f1_at_k(p5, r5)
    expected_f = 2 * (0.4 * (2/3)) / (0.4 + (2/3))
    assert abs(f5 - expected_f) < 1e-5

    # Boundary cases
    assert precision_at_k(recommended, set(), 5) == 0.0
    assert recall_at_k(recommended, set(), 5) == 0.0
    assert f1_at_k(0.0, 0.0) == 0.0


def test_ndcg_ranking_discount():
    relevant = {10}
    # Hit at rank 1
    ndcg_rank1 = ndcg_at_k([10, 20, 30], relevant, 3)
    # Hit at rank 3
    ndcg_rank3 = ndcg_at_k([20, 30, 10], relevant, 3)

    assert ndcg_rank1 == 1.0  # Perfect rank
    assert 0.0 < ndcg_rank3 < ndcg_rank1
    assert ndcg_at_k([40, 50, 60], relevant, 3) == 0.0


def test_catalog_coverage():
    all_recs = [[1, 2], [2, 3], [1, 4]]
    total_catalog = {1, 2, 3, 4, 5}  # 4 out of 5 covered
    cov = compute_catalog_coverage(all_recs, total_catalog)
    assert cov == 4.0 / 5.0


def test_intra_list_diversity():
    # 3 items, item 0 and 1 are identical (sim=1.0), item 2 is orthogonal (sim=0.0)
    sim_matrix = np.array([
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])
    item2idx = {100: 0, 101: 1, 102: 2}

    # Highly diverse list (items 100 and 102, sim=0.0)
    div_high = compute_intra_list_diversity([100, 102], sim_matrix, item2idx)
    assert div_high == 1.0

    # Redundant list (items 100 and 101, sim=1.0)
    div_low = compute_intra_list_diversity([100, 101], sim_matrix, item2idx)
    assert div_low == 0.0


def test_evaluation_pipeline():
    train_data = {
        USER_COL: [1, 1, 2, 2, 3],
        ITEM_COL: [1, 2, 1, 3, 2],
        RATING_COL: [5.0, 4.0, 5.0, 3.0, 4.0],
        TIMESTAMP_COL: [1, 2, 3, 4, 5]
    }
    test_data = {
        USER_COL: [1, 2],
        ITEM_COL: [3, 2],
        RATING_COL: [4.5, 4.0],
        TIMESTAMP_COL: [6, 7]
    }
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)
    dataset = InteractionDataset(train_df, test_df)

    pop_model = PopularityRecommender()
    pop_model.fit(train_df)

    ranking_metrics = evaluate_ranking(pop_model, test_df, dataset, k_list=[2], threshold=3.5)
    assert "Precision@2" in ranking_metrics
    assert "Recall@2" in ranking_metrics
    assert "NDCG@2" in ranking_metrics
    assert "Catalog_Coverage@2" in ranking_metrics

    rating_metrics = evaluate_rating_error(pop_model, test_df)
    assert "RMSE" in rating_metrics
    assert "MAE" in rating_metrics
    assert rating_metrics["RMSE"] >= 0.0
