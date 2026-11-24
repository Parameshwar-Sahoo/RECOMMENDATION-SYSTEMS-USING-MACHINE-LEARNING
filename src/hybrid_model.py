"""
Hybrid Recommendation System.
Combines Collaborative Filtering and Content-Based Filtering using a normalized
weighted scoring architecture:
    Hybrid Score = alpha * Collaborative_Score + (1 - alpha) * Content_Score

Handles cold-start conditions, normalizes component score distributions,
and generates explainable hybrid recommendations.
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
    DEFAULT_HYBRID_ALPHA
)
from src.collaborative_model import CollaborativeRecommender
from src.content_model import ContentBasedRecommender
from src.popularity_model import PopularityRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def min_max_normalize(scores: Dict[int, float], default_val: float = 0.5) -> Dict[int, float]:
    """
    Min-Max normalizes score values into [0.0, 1.0].
    If all scores are identical, maps them to default_val.
    """
    if not scores:
        return {}
    vals = list(scores.values())
    min_v = min(vals)
    max_v = max(vals)
    range_v = max_v - min_v

    if range_v < 1e-7:
        return {k: default_val for k in scores}

    return {k: (v - min_v) / range_v for k, v in scores.items()}


class HybridRecommender:
    """
    Weighted Hybrid Recommendation Model.
    Fuses Collaborative Filtering and Content-Based representations:
        Score_hybrid(u, i) = alpha * norm(Score_collab) + (1 - alpha) * norm(Score_content)

    Features:
    - Configurable alpha hyperparameter (0.0 = pure Content, 1.0 = pure Collaborative)
    - Dynamic cold-start adaptation: automatically shifts weight if user has no CF history
    - Full score normalization to align disparate rating/similarity distributions
    - Transparent, model-grounded explainability
    """

    def __init__(
        self,
        collaborative_model: Optional[CollaborativeRecommender] = None,
        content_model: Optional[ContentBasedRecommender] = None,
        popularity_model: Optional[PopularityRecommender] = None,
        alpha: float = DEFAULT_HYBRID_ALPHA
    ):
        """
        Args:
            collaborative_model: Fitted CollaborativeRecommender instance
            content_model: Fitted ContentBasedRecommender instance
            popularity_model: Fitted PopularityRecommender instance (fallback baseline)
            alpha: Weight for collaborative component (between 0.0 and 1.0)
        """
        self.collaborative_model = collaborative_model or CollaborativeRecommender(mode="item_based")
        self.content_model = content_model or ContentBasedRecommender()
        self.popularity_model = popularity_model or PopularityRecommender()
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.is_fitted = False

    def fit(
        self,
        train_df: pd.DataFrame,
        items_df: pd.DataFrame,
        fit_submodels: bool = True
    ) -> "HybridRecommender":
        """
        Fits all underlying models or links pre-fitted models.

        Args:
            train_df: Training interactions DataFrame
            items_df: Items catalog DataFrame
            fit_submodels: Whether to invoke .fit() on submodels

        Returns:
            self
        """
        logger.info(f"Fitting HybridRecommender with alpha={self.alpha:.2f}...")
        if fit_submodels:
            self.popularity_model.fit(train_df)
            self.collaborative_model.fit(train_df)
            self.content_model.fit(train_df, items_df)

        self.is_fitted = True
        logger.info("HybridRecommender successfully fitted.")
        return self

    def set_alpha(self, new_alpha: float) -> None:
        """Dynamically adjusts the collaborative/content weighting ratio."""
        self.alpha = float(np.clip(new_alpha, 0.0, 1.0))
        logger.info(f"Hybrid alpha updated to: {self.alpha:.2f}")

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predicts interaction rating score in [1.0, 5.0].
        Combines collaborative and content-based rating predictions:
            pred = alpha * pred_collab + (1 - alpha) * pred_content
        """
        if not self.is_fitted:
            raise ValueError("Hybrid model is not fitted yet.")

        # Check if user is cold-start in collaborative model
        is_user_known_cf = user_id in self.collaborative_model.user_seen_items
        effective_alpha = self.alpha if is_user_known_cf else 0.0  # Fallback to content if unknown to CF

        if effective_alpha >= 0.999:
            return self.collaborative_model.predict(user_id, item_id)
        elif effective_alpha <= 0.001:
            return self.content_model.predict(user_id, item_id)

        cf_score = self.collaborative_model.predict(user_id, item_id)
        cb_score = self.content_model.predict(user_id, item_id)

        combined = effective_alpha * cf_score + (1.0 - effective_alpha) * cb_score
        return float(np.clip(combined, 1.0, 5.0))

    def recommend(
        self,
        user_id: int,
        top_n: int = 10,
        filter_seen: bool = True,
        candidate_items: Optional[List[int]] = None
    ) -> List[Tuple[int, float, str]]:
        """
        Generates Top-N hybrid recommendations.

        Workflow:
        1. Query candidates from both CF and Content models.
        2. Min-max normalize scores of both candidate pools to [0, 1].
        3. Combine: hybrid_score = alpha * norm_cf + (1 - alpha) * norm_cb.
        4. Re-rank and format transparent explanations.
        """
        if not self.is_fitted:
            raise ValueError("Hybrid model is not fitted yet.")

        # Candidate pool: pull top (top_n * 5) from both models to ensure overlap and quality
        pull_count = max(top_n * 5, 100)

        cf_recs = self.collaborative_model.recommend(
            user_id=user_id,
            top_n=pull_count,
            filter_seen=filter_seen,
            candidate_items=candidate_items
        )

        cb_recs = self.content_model.recommend(
            user_id=user_id,
            top_n=pull_count,
            filter_seen=filter_seen,
            candidate_items=candidate_items
        )

        # Detect cold start for user
        is_cold_start = (
            user_id not in self.collaborative_model.user_seen_items or
            len(self.collaborative_model.user_seen_items.get(user_id, {})) <= 2
        )

        effective_alpha = 0.1 if is_cold_start else self.alpha

        cf_scores_raw = {item: score for item, score, _ in cf_recs}
        cb_scores_raw = {item: score for item, score, _ in cb_recs}

        norm_cf = min_max_normalize(cf_scores_raw, default_val=0.5)
        norm_cb = min_max_normalize(cb_scores_raw, default_val=0.5)

        all_candidates = set(norm_cf.keys()).union(set(norm_cb.keys()))

        if not all_candidates:
            # Fallback to popularity
            pop_recs = self.popularity_model.recommend(user_id=user_id, top_n=top_n, filter_seen=filter_seen)
            return [(it, sc, f"Popularity fallback: {exp}") for it, sc, exp in pop_recs]

        scored_items = []
        for it in all_candidates:
            c_score = norm_cf.get(it, 0.0)
            t_score = norm_cb.get(it, 0.0)

            # Combined normalized score
            hybrid_norm = effective_alpha * c_score + (1.0 - effective_alpha) * t_score
            # Rescale to 1.0 - 5.0 for user display
            final_score = float(1.0 + 4.0 * hybrid_norm)

            # Build grounded explanation
            cf_pct = int(round(effective_alpha * 100))
            cb_pct = 100 - cf_pct

            reasons = []
            if it in cf_scores_raw:
                reasons.append(f"Collaborative community signal ({cf_scores_raw[it]:.2f}/5)")
            if it in cb_scores_raw:
                reasons.append(f"Content profile match ({cb_scores_raw[it]:.2f}/5)")

            explanation = (
                f"Hybrid [{cf_pct}% Collab + {cb_pct}% Content]: " +
                (" & ".join(reasons) if reasons else "Catalog exploration")
            )

            scored_items.append((it, final_score, explanation))

        scored_items.sort(key=lambda x: x[1], reverse=True)
        return scored_items[:top_n]

    def save(self, filepath: Path) -> None:
        """Saves model to disk."""
        joblib.dump(self, filepath)
        logger.info(f"Saved HybridRecommender to {filepath}")

    @classmethod
    def load(cls, filepath: Path) -> "HybridRecommender":
        """Loads model from disk."""
        model = joblib.load(filepath)
        logger.info(f"Loaded HybridRecommender (alpha={model.alpha:.2f}) from {filepath}")
        return model
