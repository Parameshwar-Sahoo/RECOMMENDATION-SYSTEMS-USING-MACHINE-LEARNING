"""
Unit tests for Recommendation Models:
Popularity, Collaborative Filtering (item-based, user-based, SVD),
Content-Based, and Hybrid models.
"""

import sys
from pathlib import Path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pytest
import numpy as np
import pandas as pd
from src.popularity_model import PopularityRecommender
from src.collaborative_model import CollaborativeRecommender
from src.content_model import ContentBasedRecommender
from src.hybrid_model import HybridRecommender, min_max_normalize
from src.features import ItemFeatureExtractor
from config import USER_COL, ITEM_COL, RATING_COL, TIMESTAMP_COL, TITLE_COL, GENRES_COL


@pytest.fixture
def dummy_data():
    ratings_data = {
        USER_COL: [1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5],
        ITEM_COL: [10, 20, 30, 10, 40, 20, 50, 10, 20, 40, 30, 50],
        RATING_COL: [5.0, 4.0, 3.0, 5.0, 2.0, 4.0, 1.0, 4.0, 5.0, 3.0, 4.0, 2.0],
        TIMESTAMP_COL: list(range(100, 112))
    }
    items_data = {
        ITEM_COL: [10, 20, 30, 40, 50],
        TITLE_COL: [
            "Star Wars (1977)",
            "Empire Strikes Back (1980)",
            "Toy Story (1995)",
            "Return of the Jedi (1983)",
            "Aladdin (1992)"
        ],
        GENRES_COL: [
            "Action|Sci-Fi",
            "Action|Sci-Fi",
            "Animation|Children's",
            "Action|Sci-Fi",
            "Animation|Children's"
        ]
    }
    return pd.DataFrame(ratings_data), pd.DataFrame(items_data)


def test_popularity_recommender(dummy_data):
    ratings_df, _ = dummy_data
    model = PopularityRecommender(damping_factor=2.0)
    model.fit(ratings_df)

    recs = model.recommend(user_id=1, top_n=3, filter_seen=True)
    assert len(recs) <= 3
    # User 1 has seen items 10, 20, 30, so recommendations should only be 40 or 50
    recommended_items = [it for it, _, _ in recs]
    assert 10 not in recommended_items
    assert 20 not in recommended_items

    pred = model.predict(1, 10)
    assert 1.0 <= pred <= 5.0


def test_collaborative_recommenders(dummy_data):
    ratings_df, _ = dummy_data

    # 1. Item-based
    ib_model = CollaborativeRecommender(mode="item_based", k_neighbors=5)
    ib_model.fit(ratings_df)
    ib_recs = ib_model.recommend(user_id=1, top_n=2, filter_seen=True)
    assert len(ib_recs) <= 2
    assert all(1.0 <= sc <= 5.0 for _, sc, _ in ib_recs)

    # 2. User-based
    ub_model = CollaborativeRecommender(mode="user_based", k_neighbors=5)
    ub_model.fit(ratings_df)
    ub_pred = ub_model.predict(1, 40)
    assert 1.0 <= ub_pred <= 5.0

    # 3. SVD
    svd_model = CollaborativeRecommender(mode="svd", n_factors=3)
    svd_model.fit(ratings_df)
    svd_recs = svd_model.recommend(user_id=2, top_n=2)
    assert len(svd_recs) <= 2

    # Unseen cold-start user
    cold_pred = ib_model.predict(9999, 10)
    assert 1.0 <= cold_pred <= 5.0


def test_content_based_recommender(dummy_data):
    ratings_df, items_df = dummy_data
    model = ContentBasedRecommender()
    model.fit(ratings_df, items_df)

    # Item-to-item similarity
    sim_items = model.recommend_for_item(10, top_n=2)  # 10 is Star Wars
    assert len(sim_items) > 0
    # Similar items to Star Wars should be Empire Strikes Back (20) or Return of the Jedi (40)
    top_ids = [it for it, _, _ in sim_items]
    assert 20 in top_ids or 40 in top_ids

    # User profile recommendations
    user_recs = model.recommend(user_id=1, top_n=2, filter_seen=True)
    assert len(user_recs) <= 2
    assert all(1.0 <= sc <= 5.0 for _, sc, _ in user_recs)


def test_hybrid_recommender(dummy_data):
    ratings_df, items_df = dummy_data
    hybrid = HybridRecommender(alpha=0.6)
    hybrid.fit(ratings_df, items_df)

    recs = hybrid.recommend(user_id=1, top_n=3, filter_seen=True)
    assert len(recs) <= 3
    for it, score, exp in recs:
        assert 1.0 <= score <= 5.0
        assert "Hybrid" in exp
        assert it not in [10, 20, 30]  # Filter seen check

    # Predict
    pred = hybrid.predict(1, 40)
    assert 1.0 <= pred <= 5.0

    # Dynamic alpha modification
    hybrid.set_alpha(0.2)
    assert hybrid.alpha == 0.2

    # Test normalization helper
    normed = min_max_normalize({1: 10.0, 2: 20.0})
    assert normed[1] == 0.0
    assert normed[2] == 1.0
