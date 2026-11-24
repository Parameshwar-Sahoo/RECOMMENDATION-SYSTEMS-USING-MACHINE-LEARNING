"""
Feature engineering module for Recommendation Systems.
Constructs rich item metadata textual features, builds TF-IDF representations,
computes item-to-item cosine similarity matrices, and constructs user profile preference vectors.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import logging
from typing import Dict, Tuple, List, Optional, Any
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib

from config import (
    ITEM_COL,
    TITLE_COL,
    GENRES_COL,
    METADATA_COL,
    TFIDF_MAX_FEATURES,
    TFIDF_STOP_WORDS
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_metadata_text(items_df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs a rich text representation for each item by combining title and genres.
    Replaces delimiter characters (like '|') with whitespace so each genre is treated as a token.
    General-purpose: if other textual metadata exists, it appends it.

    Args:
        items_df: Item catalog DataFrame

    Returns:
        pd.DataFrame: Items DataFrame with newly added METADATA_COL
    """
    df = items_df.copy()

    def create_feature_string(row):
        parts = []
        # Title (clean special symbols if necessary)
        if TITLE_COL in row and pd.notna(row[TITLE_COL]):
            parts.append(str(row[TITLE_COL]))

        # Genres (e.g. "Action|Sci-Fi" -> "Action Sci-Fi")
        if GENRES_COL in row and pd.notna(row[GENRES_COL]):
            genres_clean = str(row[GENRES_COL]).replace("|", " ").replace("-", "")
            # Duplicate genres weight slightly so genre overlap has strong content signal
            parts.append(genres_clean)
            parts.append(genres_clean)

        return " ".join(parts)

    df[METADATA_COL] = df.apply(create_feature_string, axis=1)
    logger.info(f"Built metadata text representations for {len(df):,} items.")
    return df


class ItemFeatureExtractor:
    """
    Fits TF-IDF vectorizer over item metadata and generates item feature representations
    and item-item cosine similarity matrices.
    """

    def __init__(
        self,
        max_features: int = TFIDF_MAX_FEATURES,
        stop_words: str = TFIDF_STOP_WORDS,
        ngram_range: Tuple[int, int] = (1, 2)
    ):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words=stop_words,
            ngram_range=ngram_range,
            sublinear_tf=True
        )
        self.item_ids: List[int] = []
        self.item2idx: Dict[int, int] = {}
        self.idx2item: Dict[int, int] = {}
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.item_sim_matrix: Optional[np.ndarray] = None

    def fit_transform(self, items_df: pd.DataFrame) -> np.ndarray:
        """
        Fits TF-IDF on items catalog metadata and computes item-item cosine similarity.

        Args:
            items_df: Items DataFrame containing ITEM_COL and METADATA_COL or TITLE_COL

        Returns:
            np.ndarray: TF-IDF feature matrix (sparse or dense)
        """
        if METADATA_COL not in items_df.columns:
            items_df = build_metadata_text(items_df)

        self.item_ids = items_df[ITEM_COL].tolist()
        self.item2idx = {item_id: idx for idx, item_id in enumerate(self.item_ids)}
        self.idx2item = {idx: item_id for idx, item_id in enumerate(self.item_ids)}

        corpus = items_df[METADATA_COL].fillna("").tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        logger.info(
            f"TF-IDF matrix built: shape {self.tfidf_matrix.shape}, "
            f"vocabulary size: {len(self.vectorizer.vocabulary_):,}"
        )

        # Compute full item-item cosine similarity matrix
        # For 1682 items, 1682 x 1682 is ~2.8M floats, which takes < 25MB RAM and computes in ~0.1s
        self.item_sim_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        logger.info(f"Item similarity matrix computed: shape {self.item_sim_matrix.shape}")
        return self.tfidf_matrix

    def get_item_similarity(self, item_a: int, item_b: int) -> float:
        """Returns the content cosine similarity between two item IDs."""
        if self.item_sim_matrix is None:
            raise ValueError("Feature extractor has not been fitted.")
        idx_a = self.item2idx.get(item_a)
        idx_b = self.item2idx.get(item_b)
        if idx_a is None or idx_b is None:
            return 0.0
        return float(self.item_sim_matrix[idx_a, idx_b])

    def get_similar_items(self, item_id: int, top_n: int = 10) -> List[Tuple[int, float]]:
        """
        Finds the top-N most similar items to a target item ID using content similarity.

        Args:
            item_id: Target item identifier
            top_n: Number of similar items to return

        Returns:
            List[Tuple[int, float]]: List of (item_id, similarity_score) pairs
        """
        if item_id not in self.item2idx:
            logger.warning(f"Item ID {item_id} not found in catalog.")
            return []

        idx = self.item2idx[item_id]
        scores = self.item_sim_matrix[idx].copy()
        # Exclude self
        scores[idx] = -1.0

        top_indices = np.argsort(scores)[::-1][:top_n]
        results = [(self.idx2item[i], float(scores[i])) for i in top_indices if scores[i] > 0.0]
        return results

    def build_user_profile_vector(
        self,
        user_ratings: Dict[int, float],
        rating_threshold: float = 3.0,
        center_ratings: bool = True
    ) -> Optional[np.ndarray]:
        """
        Constructs a user preference profile vector in TF-IDF feature space
        by computing a rating-weighted average of items positively evaluated by the user.

        Args:
            user_ratings: Mapping of {item_id: rating}
            rating_threshold: Minimum rating considered a positive interest signal
            center_ratings: If True, centers weights around 3.0 (ratings 4 & 5 positive, <3 negative)

        Returns:
            Optional[np.ndarray]: User profile vector (1, num_features) or None
        """
        if not user_ratings or self.tfidf_matrix is None:
            return None

        profile_vec = np.zeros((1, self.tfidf_matrix.shape[1]), dtype=np.float32)
        total_weight = 0.0

        for item_id, rating in user_ratings.items():
            if item_id in self.item2idx and rating >= rating_threshold:
                idx = self.item2idx[item_id]
                weight = (rating - 2.5) if center_ratings else rating
                if weight > 0:
                    item_vec = self.tfidf_matrix[idx].toarray()
                    profile_vec += weight * item_vec
                    total_weight += weight

        if total_weight > 0:
            profile_vec /= total_weight
            norm = np.linalg.norm(profile_vec)
            if norm > 1e-6:
                profile_vec /= norm
            return profile_vec
        return None

    def save(self, filepath: Path) -> None:
        """Serializes extractor to disk."""
        joblib.dump(self, filepath)
        logger.info(f"Saved ItemFeatureExtractor to {filepath}")

    @classmethod
    def load(cls, filepath: Path) -> "ItemFeatureExtractor":
        """Deserializes extractor from disk."""
        extractor = joblib.load(filepath)
        logger.info(f"Loaded ItemFeatureExtractor from {filepath}")
        return extractor
