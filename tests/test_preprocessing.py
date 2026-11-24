"""
Unit tests for data preprocessing and feature extraction modules.
"""

import sys
from pathlib import Path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pytest
import numpy as np
import pandas as pd
from src.preprocessing import (
    clean_and_validate_data,
    train_test_split_temporal,
    train_test_split_random,
    InteractionDataset,
    create_sparse_subsets
)
from src.features import ItemFeatureExtractor, build_metadata_text
from config import USER_COL, ITEM_COL, RATING_COL, TIMESTAMP_COL, TITLE_COL, GENRES_COL


@pytest.fixture
def sample_ratings():
    data = {
        USER_COL: [1, 1, 1, 2, 2, 3, 3, 4, 4, 1],  # Contains duplicate (1, 101)
        ITEM_COL: [101, 102, 103, 101, 104, 102, 105, 101, 103, 101],
        RATING_COL: [4.0, 5.0, 3.0, 2.0, 4.0, 5.0, 1.0, 3.0, 4.0, 5.0],  # 10th row is updated rating
        TIMESTAMP_COL: [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_items():
    data = {
        ITEM_COL: [101, 102, 103, 104, 105],
        TITLE_COL: ["Star Wars (1977)", "Toy Story (1995)", "Empire Strikes Back (1980)", "Aladdin (1992)", "Terminator (1984)"],
        GENRES_COL: ["Action|Sci-Fi", "Animation|Children's|Comedy", "Action|Sci-Fi", "Animation|Children's", "Action|Sci-Fi"]
    }
    return pd.DataFrame(data)


def test_clean_and_validate_data(sample_ratings, sample_items):
    # Add a row with null
    dirty_ratings = pd.concat([sample_ratings, pd.DataFrame([{USER_COL: 5, ITEM_COL: 101, RATING_COL: np.nan, TIMESTAMP_COL: 110}])], ignore_index=True)
    clean_r, clean_i = clean_and_validate_data(dirty_ratings, sample_items)

    assert len(clean_r) == 9  # 11 initial - 1 null - 1 duplicate = 9
    assert len(clean_i) == 5
    # The duplicate for user 1, item 101 should retain the latest rating (5.0, timestamp 109)
    u1_i101 = clean_r[(clean_r[USER_COL] == 1) & (clean_r[ITEM_COL] == 101)]
    assert len(u1_i101) == 1
    assert u1_i101.iloc[0][RATING_COL] == 5.0


def test_train_test_split_temporal(sample_ratings):
    clean_r, _ = clean_and_validate_data(sample_ratings)
    train_df, test_df = train_test_split_temporal(clean_r, test_ratio=0.3)

    assert len(train_df) + len(test_df) == len(clean_r)
    # Check chronological ordering: max train timestamp <= min test timestamp
    assert train_df[TIMESTAMP_COL].max() <= test_df[TIMESTAMP_COL].min()


def test_train_test_split_random(sample_ratings):
    clean_r, _ = clean_and_validate_data(sample_ratings)
    train_df, test_df = train_test_split_random(clean_r, test_ratio=0.3, random_seed=42)

    assert len(train_df) + len(test_df) == len(clean_r)
    # User 1 has 3 interactions in clean_r, should be present in train
    assert 1 in train_df[USER_COL].values


def test_interaction_dataset(sample_ratings):
    clean_r, _ = clean_and_validate_data(sample_ratings)
    train_df, test_df = train_test_split_random(clean_r, test_ratio=0.3)
    dataset = InteractionDataset(train_df, test_df)

    assert dataset.num_users == 4
    assert dataset.num_items == 5
    assert dataset.train_matrix.shape == (4, 5)

    seen = dataset.get_user_seen_items(1)
    assert isinstance(seen, set)
    assert len(seen) > 0


def test_sparse_subsets(sample_ratings):
    clean_r, _ = clean_and_validate_data(sample_ratings)
    subsets = create_sparse_subsets(clean_r, keep_ratios=[0.5, 1.0], random_seed=42)

    assert len(subsets) == 2
    assert len(subsets[1.0]) == len(clean_r)
    assert len(subsets[0.5]) == int(len(clean_r) * 0.5)


def test_item_feature_extractor(sample_items):
    extractor = ItemFeatureExtractor(max_features=100)
    tfidf = extractor.fit_transform(sample_items)

    assert tfidf.shape[0] == 5
    assert extractor.item_sim_matrix.shape == (5, 5)

    # Sci-Fi movies 101 (Star Wars) and 103 (Empire Strikes Back) share genres and should have higher similarity than 104 (Aladdin)
    sim_101_103 = extractor.get_item_similarity(101, 103)
    sim_101_104 = extractor.get_item_similarity(101, 104)
    assert sim_101_103 > 0.35
    assert sim_101_103 > sim_101_104

    # Top similar items for 101 should return items without 101 itself
    top_sim = extractor.get_similar_items(101, top_n=2)
    assert len(top_sim) <= 2
    assert all(item_id != 101 for item_id, _ in top_sim)

    # User profile test
    user_ratings = {101: 5.0, 103: 4.5, 102: 1.0}
    profile = extractor.build_user_profile_vector(user_ratings)
    assert profile is not None
    assert profile.shape == (1, tfidf.shape[1])
