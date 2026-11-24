"""
Popularity-based baseline recommendation model.
Ranks items using global interaction frequency and Bayesian-damped weighted rating (IMDB formula).
Serves as an essential benchmark for evaluating personalized recommendation algorithms.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import logging
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
import pandas as pd
import joblib

from config import (
    USER_COL,
    ITEM_COL,
    RATING_COL,
    POPULARITY_DAMPING_FACTOR
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class PopularityRecommender:
    """
    Popularity Recommender Baseline.
    Ranks items using Bayesian mean rating with damping parameter:
        WR = (v / (v + m)) * R + (m / (v + m)) * C
    where:
        v = number of ratings for the item
        m = damping factor (POPULARITY_DAMPING_FACTOR)
        R = average rating of the item
        C = mean rating across all items in the dataset
    """

    def __init__(self, damping_factor: float = POPULARITY_DAMPING_FACTOR, method: str = "bayesian"):
        """
        Args:
            damping_factor: Shrinkage parameter m preventing items with 1 rating from dominating.
            method: 'bayesian' (weighted rating) or 'count' (raw interaction volume).
        """
        self.damping_factor = damping_factor
        self.method = method
        self.global_mean: float = 3.5
        self.item_stats: Dict[int, Dict[str, float]] = {}
        self.ranked_items: List[Tuple[int, float]] = []
        self.user_seen_items: Dict[int, set] = {}
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "PopularityRecommender":
        """
        Fits the popularity model on the training interaction set.

        Args:
            train_df: Training DataFrame with USER_COL, ITEM_COL, RATING_COL

        Returns:
            self
        """
        logger.info(f"Fitting PopularityRecommender using '{self.method}' method...")
        self.global_mean = float(train_df[RATING_COL].mean())

        # Group by item to compute count (v) and average rating (R)
        grouped = train_df.groupby(ITEM_COL).agg(
            rating_count=(RATING_COL, "count"),
            rating_mean=(RATING_COL, "mean")
        ).reset_index()

        m = self.damping_factor
        C = self.global_mean

        self.item_stats = {}
        scores_list = []

        for row in grouped.itertuples():
            item_id = int(getattr(row, ITEM_COL))
            v = float(getattr(row, "rating_count"))
            R = float(getattr(row, "rating_mean"))

            if self.method == "bayesian":
                # IMDB / Bayesian Shrinkage score
                score = (v / (v + m)) * R + (m / (v + m)) * C
            elif self.method == "count":
                score = v
            else:
                score = R

            self.item_stats[item_id] = {
                "score": score,
                "count": v,
                "mean_rating": R
            }
            scores_list.append((item_id, score))

        # Sort descending by score
        self.ranked_items = sorted(scores_list, key=lambda x: x[1], reverse=True)

        # Store user seen items
        self.user_seen_items = {}
        for row in train_df.itertuples():
            u = int(getattr(row, USER_COL))
            i = int(getattr(row, ITEM_COL))
            if u not in self.user_seen_items:
                self.user_seen_items[u] = set()
            self.user_seen_items[u].add(i)

        self.is_fitted = True
        logger.info(f"PopularityRecommender successfully fitted on {len(self.item_stats):,} items.")
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predicts interaction rating for a given (user, item) pair.
        Returns the item's damped average rating, or dataset global mean if unknown.
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")
        if item_id in self.item_stats:
            return self.item_stats[item_id]["score"]
        return self.global_mean

    def recommend(
        self,
        user_id: Optional[int] = None,
        top_n: int = 10,
        filter_seen: bool = True
    ) -> List[Tuple[int, float, str]]:
        """
        Generates Top-N recommendations.

        Args:
            user_id: User ID (if None or unseen user, returns top global items)
            top_n: Number of recommendations
            filter_seen: If True, excludes items previously consumed by the user in train set

        Returns:
            List[Tuple[int, float, str]]: [(item_id, score, explanation), ...]
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")

        seen = self.user_seen_items.get(user_id, set()) if (filter_seen and user_id is not None) else set()

        recommendations = []
        for item_id, score in self.ranked_items:
            if item_id not in seen:
                count = int(self.item_stats[item_id]["count"])
                explanation = f"Global popularity baseline ({count} ratings, score {score:.2f})"
                recommendations.append((item_id, float(score), explanation))
                if len(recommendations) >= top_n:
                    break

        return recommendations

    def save(self, filepath: Path) -> None:
        """Saves model to disk."""
        joblib.dump(self, filepath)
        logger.info(f"Saved PopularityRecommender to {filepath}")

    @classmethod
    def load(cls, filepath: Path) -> "PopularityRecommender":
        """Loads model from disk."""
        model = joblib.load(filepath)
        logger.info(f"Loaded PopularityRecommender from {filepath}")
        return model
