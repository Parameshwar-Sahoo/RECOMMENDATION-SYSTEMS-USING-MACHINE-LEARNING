"""
Content-Based Recommendation model.
Uses TF-IDF metadata representations to generate recommendations based on:
1. Item-to-Item similarity (for a given item).
2. User Preference Profile similarity (aggregated profile of user ratings).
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
from sklearn.metrics.pairwise import cosine_similarity
import joblib

from config import (
    USER_COL,
    ITEM_COL,
    RATING_COL,
    TITLE_COL,
    GENRES_COL,
    RELEVANCE_THRESHOLD
)
from src.features import ItemFeatureExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class ContentBasedRecommender:
    """
    Content-Based Filtering Recommender.
    Matches item metadata (genres, titles, tags) against user preference profiles
    or item-item content similarities.
    """

    def __init__(self, feature_extractor: Optional[ItemFeatureExtractor] = None):
        self.feature_extractor = feature_extractor or ItemFeatureExtractor()
        self.item_catalog: pd.DataFrame = pd.DataFrame()
        self.user_profiles: Dict[int, np.ndarray] = {}
        self.user_seen_items: Dict[int, Dict[int, float]] = {}
        self.item_id_to_title: Dict[int, str] = {}
        self.item_id_to_genres: Dict[int, str] = {}
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame, items_df: pd.DataFrame) -> "ContentBasedRecommender":
        """
        Fits content model by vectorizing items and computing user profile vectors.

        Args:
            train_df: Training interaction ratings
            items_df: Items catalog with metadata

        Returns:
            self
        """
        logger.info("Fitting ContentBasedRecommender...")
        self.item_catalog = items_df.copy()

        # Build metadata titles and genres cache
        for row in items_df.itertuples():
            i = int(getattr(row, ITEM_COL))
            t = str(getattr(row, TITLE_COL, f"Item {i}"))
            g = str(getattr(row, GENRES_COL, "General"))
            self.item_id_to_title[i] = t
            self.item_id_to_genres[i] = g

        # Fit TF-IDF feature extractor
        self.feature_extractor.fit_transform(items_df)

        # Build user interaction histories from training data
        self.user_seen_items = {}
        for row in train_df.itertuples():
            u = int(getattr(row, USER_COL))
            i = int(getattr(row, ITEM_COL))
            r = float(getattr(row, RATING_COL))
            if u not in self.user_seen_items:
                self.user_seen_items[u] = {}
            self.user_seen_items[u][i] = r

        # Precompute user profile vectors
        self.user_profiles = {}
        for u_id, ratings in self.user_seen_items.items():
            profile_vec = self.feature_extractor.build_user_profile_vector(
                ratings,
                rating_threshold=3.0,
                center_ratings=True
            )
            if profile_vec is not None:
                self.user_profiles[u_id] = profile_vec

        self.is_fitted = True
        logger.info(
            f"ContentBasedRecommender fitted on {len(self.item_catalog):,} items "
            f"and {len(self.user_profiles):,} user profiles."
        )
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predicts interaction rating score for a (user, item) pair.
        Maps cosine similarity [-1, 1] to rating scale [1.0, 5.0].
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")

        if item_id not in self.feature_extractor.item2idx:
            return 3.0  # Neutral baseline for completely unseen item

        profile = self.user_profiles.get(user_id)
        if profile is None:
            return 3.0  # Cold start neutral rating

        idx = self.feature_extractor.item2idx[item_id]
        item_vec = self.feature_extractor.tfidf_matrix[idx]
        if hasattr(item_vec, "toarray"):
            item_vec = item_vec.toarray()
        dot_prod = np.dot(profile, item_vec.T)
        sim = float(dot_prod.item() if hasattr(dot_prod, 'item') else dot_prod[0, 0])

        # Cosine similarity for non-negative TF-IDF is in [0, 1]
        # Rescale [0, 1] to [1.0, 5.0]: 1.0 + 4.0 * sim
        predicted_rating = 1.0 + 4.0 * max(0.0, sim)
        return float(np.clip(predicted_rating, 1.0, 5.0))

    def recommend(
        self,
        user_id: int,
        top_n: int = 10,
        filter_seen: bool = True,
        candidate_items: Optional[List[int]] = None
    ) -> List[Tuple[int, float, str]]:
        """
        Recommends top-N items matching the user's content preference profile.

        Args:
            user_id: User identifier
            top_n: Number of recommendations
            filter_seen: Exclude previously rated items
            candidate_items: Optional subset of items to score

        Returns:
            List[Tuple[int, float, str]]: [(item_id, score, explanation), ...]
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")

        profile = self.user_profiles.get(user_id)
        seen = set(self.user_seen_items.get(user_id, {}).keys()) if filter_seen else set()

        if candidate_items is None:
            candidates = [item for item in self.feature_extractor.item_ids if item not in seen]
        else:
            candidates = [item for item in candidate_items if item not in seen and item in self.feature_extractor.item2idx]

        if not candidates:
            return []

        if profile is None:
            # Cold-start user without profile: recommend items with diverse, representative genres
            logger.info(f"User {user_id} has no training profile. Providing generic catalog recommendations.")
            return [(it, 3.0, "Catalog discovery (cold-start user profile)") for it in candidates[:top_n]]

        # Compute cosine similarities for all candidate items in batch
        cand_indices = [self.feature_extractor.item2idx[it] for it in candidates]
        cand_vectors = self.feature_extractor.tfidf_matrix[cand_indices]  # (len(candidates), n_features)

        # Dot product between profile (1, n_features) and cand_vectors (len(candidates), n_features).T
        raw_scores = cand_vectors.dot(profile.T)
        if hasattr(raw_scores, "toarray"):
            raw_scores = raw_scores.toarray()
        scores = np.asarray(raw_scores).flatten()

        # Identify items rated highest by user for explainability
        user_favs = sorted(
            [(it, r) for it, r in self.user_seen_items.get(user_id, {}).items() if r >= RELEVANCE_THRESHOLD],
            key=lambda x: x[1],
            reverse=True
        )[:3]
        fav_titles = [self.item_id_to_title.get(it, f"Item {it}") for it, _ in user_favs]
        fav_summary = ", ".join(fav_titles[:2]) if fav_titles else "your past preferences"

        results = []
        for it, sim in zip(candidates, scores):
            predicted_rating = float(np.clip(1.0 + 4.0 * max(0.0, sim), 1.0, 5.0))
            genre = self.item_id_to_genres.get(it, "General")
            exp = f"Content match ({genre}): matches taste in {fav_summary} (sim: {sim:.2f})"
            results.append((it, predicted_rating, exp))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_n]

    def recommend_for_item(self, item_id: int, top_n: int = 10) -> List[Tuple[int, float, str]]:
        """
        Item-to-item recommendation: finds items most similar in metadata to a target item.

        Args:
            item_id: Source item ID
            top_n: Number of similar items to return

        Returns:
            List[Tuple[int, float, str]]: [(item_id, similarity_score, explanation), ...]
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")

        sims = self.feature_extractor.get_similar_items(item_id, top_n=top_n)
        source_title = self.item_id_to_title.get(item_id, f"Item {item_id}")

        results = []
        for target_id, score in sims:
            target_genre = self.item_id_to_genres.get(target_id, "General")
            exp = f"Similar to '{source_title}' in genre ({target_genre}) and content keywords"
            results.append((target_id, score, exp))
        return results

    def save(self, filepath: Path) -> None:
        """Saves model to disk."""
        joblib.dump(self, filepath)
        logger.info(f"Saved ContentBasedRecommender to {filepath}")

    @classmethod
    def load(cls, filepath: Path) -> "ContentBasedRecommender":
        """Loads model from disk."""
        model = joblib.load(filepath)
        logger.info(f"Loaded ContentBasedRecommender from {filepath}")
        return model
