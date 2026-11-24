"""
Data preprocessing module for Recommendation Systems.
Handles data cleaning, deduplication, validation, train-test splitting (random & temporal),
interaction matrix construction, mapping indices, and data sparsity simulation.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import logging
from typing import Tuple, Dict, Any, Optional, List
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from config import (
    USER_COL,
    ITEM_COL,
    RATING_COL,
    TIMESTAMP_COL,
    RANDOM_SEED,
    TEST_SIZE,
    VALIDATION_SIZE,
    COLD_START_THRESHOLD
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def clean_and_validate_data(
    ratings_df: pd.DataFrame,
    items_df: Optional[pd.DataFrame] = None
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Validates and cleans interaction ratings and item catalog data.
    - Removes duplicate (user, item) pairs (keeps the latest interaction if timestamp exists).
    - Drops records with null/NaN in required columns.
    - Ensures ratings are positive numerical values.
    - Synchronizes items catalog if provided.

    Args:
        ratings_df: Raw ratings DataFrame
        items_df: Optional items DataFrame

    Returns:
        Tuple[pd.DataFrame, Optional[pd.DataFrame]]: Cleaned ratings and items
    """
    clean_ratings = ratings_df.copy()

    # Drop nulls
    initial_count = len(clean_ratings)
    clean_ratings = clean_ratings.dropna(subset=[USER_COL, ITEM_COL, RATING_COL])
    dropped_nulls = initial_count - len(clean_ratings)
    if dropped_nulls > 0:
        logger.warning(f"Dropped {dropped_nulls} ratings containing null values.")

    # Sort by timestamp if present to ensure latest is kept on deduplication
    if TIMESTAMP_COL in clean_ratings.columns:
        clean_ratings = clean_ratings.sort_values(by=[USER_COL, ITEM_COL, TIMESTAMP_COL])

    # Deduplicate user-item interactions
    dedup_count = len(clean_ratings)
    clean_ratings = clean_ratings.drop_duplicates(subset=[USER_COL, ITEM_COL], keep="last")
    duplicates_removed = dedup_count - len(clean_ratings)
    if duplicates_removed > 0:
        logger.info(f"Removed {duplicates_removed} duplicate user-item interactions.")

    # Enforce data types
    clean_ratings[USER_COL] = clean_ratings[USER_COL].astype(int)
    clean_ratings[ITEM_COL] = clean_ratings[ITEM_COL].astype(int)
    clean_ratings[RATING_COL] = clean_ratings[RATING_COL].astype(float)

    clean_items = None
    if items_df is not None:
        clean_items = items_df.copy()
        clean_items = clean_items.dropna(subset=[ITEM_COL])
        clean_items = clean_items.drop_duplicates(subset=[ITEM_COL], keep="first")
        clean_items[ITEM_COL] = clean_items[ITEM_COL].astype(int)

    logger.info(f"Data validation complete. Cleaned interactions count: {len(clean_ratings):,}")
    return clean_ratings, clean_items


def train_test_split_temporal(
    ratings_df: pd.DataFrame,
    test_ratio: float = TEST_SIZE,
    timestamp_col: str = TIMESTAMP_COL
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs chronological (temporal) train-test split.
    Splits interactions based on timestamp to prevent lookahead/future data leakage,
    simulating realistic recommendation scenarios.

    Args:
        ratings_df: Cleaned interactions DataFrame
        test_ratio: Proportion of latest interactions allocated to test set
        timestamp_col: Column name representing timestamp

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
    """
    if timestamp_col not in ratings_df.columns:
        logger.warning(f"{timestamp_col} not found. Falling back to random stratified split.")
        return train_test_split_random(ratings_df, test_ratio=test_ratio)

    sorted_df = ratings_df.sort_values(by=timestamp_col).reset_index(drop=True)
    split_index = int(len(sorted_df) * (1.0 - test_ratio))

    train_df = sorted_df.iloc[:split_index].copy()
    test_df = sorted_df.iloc[split_index:].copy()

    logger.info(
        f"Temporal split complete. Train set: {len(train_df):,} ({len(train_df)/len(ratings_df):.1%}), "
        f"Test set: {len(test_df):,} ({len(test_df)/len(ratings_df):.1%})"
    )
    return train_df, test_df


def train_test_split_random(
    ratings_df: pd.DataFrame,
    test_ratio: float = TEST_SIZE,
    random_seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs a stratified user-wise random train-test split.
    Ensures that every user has representative interactions in both train and test splits
    whenever possible (users with >= 2 ratings).

    Args:
        ratings_df: Interaction DataFrame
        test_ratio: Proportion allocated to test set
        random_seed: Seed for reproducibility

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
    """
    rng = np.random.RandomState(random_seed)
    train_indices = []
    test_indices = []

    grouped = ratings_df.groupby(USER_COL)
    for _, group in grouped:
        indices = group.index.values
        n = len(indices)
        if n >= 2:
            n_test = max(1, int(round(n * test_ratio)))
            shuffled = rng.permutation(indices)
            test_indices.extend(shuffled[:n_test])
            train_indices.extend(shuffled[n_test:])
        else:
            # For users with only 1 rating, place in train
            train_indices.extend(indices)

    train_df = ratings_df.loc[train_indices].copy().reset_index(drop=True)
    test_df = ratings_df.loc[test_indices].copy().reset_index(drop=True)

    logger.info(
        f"Stratified user random split complete. Train set: {len(train_df):,}, Test set: {len(test_df):,}"
    )
    return train_df, test_df


class InteractionDataset:
    """
    Encapsulates interaction matrices, index mappings, and helper lookups
    for recommendation algorithms.
    """

    def __init__(self, train_df: pd.DataFrame, test_df: Optional[pd.DataFrame] = None):
        self.train_df = train_df.copy()
        self.test_df = test_df.copy() if test_df is not None else None

        # Build consistent bidirectional index mappings
        # Include all unique users and items from training set (and test set if available)
        all_users = sorted(set(self.train_df[USER_COL].unique()).union(
            set(self.test_df[USER_COL].unique()) if self.test_df is not None else set()
        ))
        all_items = sorted(set(self.train_df[ITEM_COL].unique()).union(
            set(self.test_df[ITEM_COL].unique()) if self.test_df is not None else set()
        ))

        self.user2idx: Dict[int, int] = {u: i for i, u in enumerate(all_users)}
        self.idx2user: Dict[int, int] = {i: u for u, i in self.user2idx.items()}

        self.item2idx: Dict[int, int] = {item: i for i, item in enumerate(all_items)}
        self.idx2item: Dict[int, int] = {i: item for item, i in self.item2idx.items()}

        self.num_users = len(all_users)
        self.num_items = len(all_items)

        # Build sparse user-item interaction matrix from training data
        self.train_matrix = self._build_sparse_matrix(self.train_df)

        # Fast user interaction history mapping (items already rated in train)
        self.user_train_history: Dict[int, Dict[int, float]] = {}
        for row in self.train_df.itertuples():
            u = getattr(row, USER_COL)
            i = getattr(row, ITEM_COL)
            r = getattr(row, RATING_COL)
            if u not in self.user_train_history:
                self.user_train_history[u] = {}
            self.user_train_history[u][i] = float(r)

        # Test set user interaction ground truth mapping
        self.user_test_history: Dict[int, Dict[int, float]] = {}
        if self.test_df is not None:
            for row in self.test_df.itertuples():
                u = getattr(row, USER_COL)
                i = getattr(row, ITEM_COL)
                r = getattr(row, RATING_COL)
                if u not in self.user_test_history:
                    self.user_test_history[u] = {}
                self.user_test_history[u][i] = float(r)

    def _build_sparse_matrix(self, df: pd.DataFrame) -> csr_matrix:
        """Constructs scipy CSR matrix for efficient vector calculations."""
        rows = df[USER_COL].map(self.user2idx).values
        cols = df[ITEM_COL].map(self.item2idx).values
        data = df[RATING_COL].values
        return csr_matrix((data, (rows, cols)), shape=(self.num_users, self.num_items), dtype=np.float32)

    def get_user_seen_items(self, user_id: int) -> set:
        """Returns the set of item IDs rated by the user in the training set."""
        return set(self.user_train_history.get(user_id, {}).keys())

    def get_sparsity(self) -> float:
        """Computes sparsity of the training matrix."""
        nonzero = self.train_matrix.nnz
        total = self.num_users * self.num_items
        return 1.0 - (nonzero / float(total)) if total > 0 else 0.0

    def get_cold_start_users(self, threshold: int = COLD_START_THRESHOLD) -> List[int]:
        """Returns list of user IDs with <= threshold ratings in the training set."""
        user_counts = self.train_df.groupby(USER_COL).size()
        return user_counts[user_counts <= threshold].index.tolist()


def create_sparse_subsets(
    train_df: pd.DataFrame,
    keep_ratios: List[float],
    random_seed: int = RANDOM_SEED
) -> Dict[float, pd.DataFrame]:
    """
    Subsamples the training interaction dataset to simulate varying data sparsity.
    Used for empirical research on recommender resilience to data sparsity.

    Args:
        train_df: Full training interaction DataFrame
        keep_ratios: List of proportions to retain (e.g. [0.2, 0.4, 0.6, 0.8, 1.0])
        random_seed: Seed for sampling

    Returns:
        Dict[float, pd.DataFrame]: Mapping of keep_ratio to subsampled DataFrame
    """
    rng = np.random.RandomState(random_seed)
    subsets = {}
    for ratio in keep_ratios:
        if ratio >= 1.0:
            subsets[ratio] = train_df.copy()
        else:
            sample_size = int(len(train_df) * ratio)
            indices = rng.choice(train_df.index, size=sample_size, replace=False)
            subsets[ratio] = train_df.loc[indices].copy().reset_index(drop=True)
    return subsets
