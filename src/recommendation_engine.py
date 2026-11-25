"""
Unified Recommendation Engine.
Acts as the central orchestrator and facade interface connecting the ML pipeline,
trained models, item catalog, and user-facing presentation layers (Streamlit App / CLI).

Manages model persistence (save/load), dynamic user profiling, item searches,
and provides standardized recommendation APIs.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import logging
from typing import List, Tuple, Dict, Optional, Any, Union
import numpy as np
import pandas as pd
import json
import joblib

from config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    USER_COL,
    ITEM_COL,
    RATING_COL,
    TITLE_COL,
    GENRES_COL,
    DEFAULT_HYBRID_ALPHA,
    DEFAULT_TOP_K
)
from src.data_loader import load_complete_dataset, get_dataset_statistics
from src.preprocessing import clean_and_validate_data, train_test_split_temporal, InteractionDataset
from src.features import ItemFeatureExtractor, build_metadata_text
from src.popularity_model import PopularityRecommender
from src.collaborative_model import CollaborativeRecommender
from src.content_model import ContentBasedRecommender
from src.hybrid_model import HybridRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class RecommendationEngine:
    """
    High-level facade for serving recommendations, searching catalog items,
    and handling interactive user profiles.
    """

    def __init__(self, models_dir: Path = MODELS_DIR, results_dir: Path = RESULTS_DIR):
        self.models_dir = Path(models_dir)
        self.results_dir = Path(results_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.popularity_model: Optional[PopularityRecommender] = None
        self.cf_item_model: Optional[CollaborativeRecommender] = None
        self.cf_user_model: Optional[CollaborativeRecommender] = None
        self.cf_svd_model: Optional[CollaborativeRecommender] = None
        self.content_model: Optional[ContentBasedRecommender] = None
        self.hybrid_model: Optional[HybridRecommender] = None

        self.items_df: pd.DataFrame = pd.DataFrame()
        self.ratings_df: pd.DataFrame = pd.DataFrame()
        self.dataset: Optional[InteractionDataset] = None
        self.stats: Dict[str, Any] = {}

        # Lookups
        self.item_info: Dict[int, Dict[str, Any]] = {}
        self.is_ready = False

    def is_trained(self) -> bool:
        """Checks if all required model artifacts exist on disk."""
        required = [
            self.models_dir / "popularity_model.joblib",
            self.models_dir / "cf_item_model.joblib",
            self.models_dir / "cf_svd_model.joblib",
            self.models_dir / "content_model.joblib",
            self.models_dir / "hybrid_model.joblib",
            self.models_dir / "items_catalog.parquet"
        ]
        return all(p.exists() for p in required)

    def load_artifacts(self) -> bool:
        """
        Loads saved model artifacts and datasets from disk.
        Returns True if successful, False if retraining is required.
        """
        if not self.is_trained():
            logger.info("One or more trained model artifacts are missing.")
            return False

        try:
            logger.info(f"Loading trained models from {self.models_dir}...")
            self.popularity_model = PopularityRecommender.load(self.models_dir / "popularity_model.joblib")
            self.cf_item_model = CollaborativeRecommender.load(self.models_dir / "cf_item_model.joblib")
            
            user_model_path = self.models_dir / "cf_user_model.joblib"
            if user_model_path.exists():
                self.cf_user_model = CollaborativeRecommender.load(user_model_path)
            else:
                self.cf_user_model = self.cf_item_model

            self.cf_svd_model = CollaborativeRecommender.load(self.models_dir / "cf_svd_model.joblib")
            self.content_model = ContentBasedRecommender.load(self.models_dir / "content_model.joblib")
            self.hybrid_model = HybridRecommender.load(self.models_dir / "hybrid_model.joblib")

            # Load catalog
            self.items_df = pd.read_parquet(self.models_dir / "items_catalog.parquet")
            self._build_catalog_lookups()

            # Load stats if available
            stats_path = self.results_dir / "dataset_stats.json"
            if stats_path.exists():
                with open(stats_path, "r", encoding="utf-8") as f:
                    self.stats = json.load(f)

            self.is_ready = True
            logger.info("RecommendationEngine initialized successfully from disk artifacts.")
            return True
        except Exception as e:
            logger.error(f"Error loading artifacts: {e}. Retraining recommended.")
            return False

    def train_and_save(self, force_download: bool = False) -> None:
        """
        Executes full pipeline: data loading, preprocessing, model training,
        and artifact persistence.
        """
        logger.info("Starting complete model training pipeline...")
        raw_ratings, raw_items, raw_users = load_complete_dataset()
        clean_ratings, clean_items = clean_and_validate_data(raw_ratings, raw_items)
        self.items_df = clean_items
        self.ratings_df = clean_ratings
        self._build_catalog_lookups()

        # Compute and persist dataset stats
        self.stats = get_dataset_statistics(clean_ratings, clean_items, raw_users)
        with open(self.results_dir / "dataset_stats.json", "w") as f:
            json.dump(self.stats, f, indent=2)

        # Train/test split (Temporal)
        train_df, test_df = train_test_split_temporal(clean_ratings)
        self.dataset = InteractionDataset(train_df, test_df)

        # Save processed splits
        train_df.to_parquet(PROCESSED_DATA_DIR / "train_ratings.parquet")
        test_df.to_parquet(PROCESSED_DATA_DIR / "test_ratings.parquet")
        clean_items.to_parquet(self.models_dir / "items_catalog.parquet")

        # 1. Popularity Recommender
        logger.info("Training PopularityRecommender...")
        self.popularity_model = PopularityRecommender()
        self.popularity_model.fit(train_df)
        self.popularity_model.save(self.models_dir / "popularity_model.joblib")

        # 2. Collaborative Recommender (Item-Based)
        logger.info("Training Item-Based CollaborativeRecommender...")
        self.cf_item_model = CollaborativeRecommender(mode="item_based")
        self.cf_item_model.fit(train_df, self.dataset)
        self.cf_item_model.save(self.models_dir / "cf_item_model.joblib")

        # 3. Collaborative Recommender (SVD)
        logger.info("Training SVD CollaborativeRecommender...")
        self.cf_svd_model = CollaborativeRecommender(mode="svd", n_factors=30)
        self.cf_svd_model.fit(train_df, self.dataset)
        self.cf_svd_model.save(self.models_dir / "cf_svd_model.joblib")

        # 4. Content-Based Recommender
        logger.info("Training ContentBasedRecommender...")
        self.content_model = ContentBasedRecommender()
        self.content_model.fit(train_df, clean_items)
        self.content_model.save(self.models_dir / "content_model.joblib")

        # 5. Hybrid Recommender
        logger.info("Configuring HybridRecommender...")
        self.hybrid_model = HybridRecommender(
            collaborative_model=self.cf_item_model,
            content_model=self.content_model,
            popularity_model=self.popularity_model,
            alpha=DEFAULT_HYBRID_ALPHA
        )
        self.hybrid_model.fit(train_df, clean_items, fit_submodels=False)
        self.hybrid_model.save(self.models_dir / "hybrid_model.joblib")

        self.is_ready = True
        logger.info("All recommendation models trained and persisted successfully.")

    def _build_catalog_lookups(self) -> None:
        """Builds in-memory hash map of item metadata for instantaneous response."""
        self.item_info = {}
        for row in self.items_df.itertuples():
            item_id = int(getattr(row, ITEM_COL))
            title = str(getattr(row, TITLE_COL, f"Item {item_id}"))
            genres = str(getattr(row, GENRES_COL, "General"))
            release_date = str(getattr(row, "release_date", "N/A"))
            self.item_info[item_id] = {
                "item_id": item_id,
                "title": title,
                "genres": genres,
                "release_date": release_date
            }

    def search_items(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Searches items by title or genre substring.
        """
        if not query or query.strip() == "":
            return list(self.item_info.values())[:limit]

        query_clean = query.strip().lower()
        results = []
        for info in self.item_info.values():
            if query_clean in info["title"].lower() or query_clean in info["genres"].lower():
                results.append(info)
                if len(results) >= limit:
                    break
        return results

    def get_item_details(self, item_id: int) -> Dict[str, Any]:
        """Returns metadata for an item ID."""
        return self.item_info.get(item_id, {
            "item_id": item_id,
            "title": f"Unknown Item ({item_id})",
            "genres": "Unknown",
            "release_date": "N/A"
        })

    def get_recommendations(
        self,
        user_id: int,
        algorithm: str = "hybrid",
        top_n: int = DEFAULT_TOP_K,
        alpha: float = DEFAULT_HYBRID_ALPHA,
        filter_seen: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Unified recommendation endpoint.

        Args:
            user_id: User identifier
            algorithm: 'hybrid', 'collaborative_item', 'collaborative_svd', 'content', 'popularity'
            top_n: Number of recommendations
            alpha: Hybrid weighting parameter (when algorithm='hybrid')
            filter_seen: Filter out items the user has already consumed

        Returns:
            List[Dict[str, Any]]: List of recommendation records with enriched metadata
        """
        if not self.is_ready:
            raise RuntimeError("RecommendationEngine is not ready. Train or load models first.")

        algo = algorithm.lower().strip()
        raw_recs: List[Tuple[int, float, str]] = []

        if algo == "popularity":
            raw_recs = self.popularity_model.recommend(user_id=user_id, top_n=top_n, filter_seen=filter_seen)
        elif algo in ["collaborative_user", "user_based", "user_cf"]:
            model = self.cf_user_model or self.cf_item_model
            raw_recs = model.recommend(user_id=user_id, top_n=top_n, filter_seen=filter_seen)
        elif algo in ["collaborative_item", "collaborative", "cf", "item_based"]:
            raw_recs = self.cf_item_model.recommend(user_id=user_id, top_n=top_n, filter_seen=filter_seen)
        elif algo in ["collaborative_svd", "svd"]:
            raw_recs = self.cf_svd_model.recommend(user_id=user_id, top_n=top_n, filter_seen=filter_seen)
        elif algo in ["content", "content_based", "cb"]:
            raw_recs = self.content_model.recommend(user_id=user_id, top_n=top_n, filter_seen=filter_seen)
        elif algo == "hybrid":
            self.hybrid_model.set_alpha(alpha)
            raw_recs = self.hybrid_model.recommend(user_id=user_id, top_n=top_n, filter_seen=filter_seen)
        else:
            raise ValueError(f"Unknown recommendation algorithm: '{algorithm}'")

        enriched = []
        for rank, (item_id, score, explanation) in enumerate(raw_recs, 1):
            meta = self.get_item_details(item_id)
            enriched.append({
                "rank": rank,
                "item_id": item_id,
                "title": meta["title"],
                "genres": meta["genres"],
                "release_date": meta["release_date"],
                "score": round(score, 3),
                "explanation": explanation
            })
        return enriched

    def get_similar_items(self, item_id: int, top_n: int = DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        """
        Returns items with highest content metadata similarity to item_id.
        """
        if not self.is_ready:
            raise RuntimeError("RecommendationEngine is not ready.")

        raw_sims = self.content_model.recommend_for_item(item_id, top_n=top_n)
        results = []
        for rank, (target_id, score, explanation) in enumerate(raw_sims, 1):
            meta = self.get_item_details(target_id)
            results.append({
                "rank": rank,
                "item_id": target_id,
                "title": meta["title"],
                "genres": meta["genres"],
                "similarity_score": round(score, 3),
                "explanation": explanation
            })
        return results

    def add_temporary_user_ratings(
        self,
        new_ratings: Dict[int, float],
        temp_user_id: int = 999999
    ) -> None:
        """
        Dynamically registers ratings for a temporary new user profile,
        updating in-memory user preference vectors across CF and Content models.
        Enables live interactive recommendations for new visitors in the Streamlit app.
        """
        if not self.is_ready:
            return

        # Update content model profile vector
        profile_vec = self.content_model.feature_extractor.build_user_profile_vector(new_ratings)
        if profile_vec is not None:
            self.content_model.user_profiles[temp_user_id] = profile_vec
        self.content_model.user_seen_items[temp_user_id] = new_ratings.copy()

        # Update CF model history
        self.cf_item_model.user_seen_items[temp_user_id] = new_ratings.copy()
        if self.cf_user_model is not None:
            self.cf_user_model.user_seen_items[temp_user_id] = new_ratings.copy()
        logger.info(f"Updated temporary profile {temp_user_id} with {len(new_ratings)} interaction ratings.")

    def get_popular_movies_table(self, top_n: int = 20) -> List[Dict[str, Any]]:
        """Returns top popular movies formatted for the Popularity Recommendations tab."""
        if not self.is_ready or self.popularity_model is None:
            return []
        
        ranked = self.popularity_model.ranked_items[:top_n]
        table = []
        for rank, (item_id, score) in enumerate(ranked, 1):
            meta = self.get_item_details(item_id)
            stats = self.popularity_model.item_stats.get(item_id, {})
            table.append({
                "Rank": rank,
                "Title": meta["title"],
                "Genres": meta["genres"],
                "Release Date": meta["release_date"],
                "Average Rating": round(stats.get("mean_rating", score), 2),
                "Number of Ratings": int(stats.get("count", 0)),
                "Popularity Score": round(score, 3)
            })
        return table

    def get_user_history(self, user_id: int, limit: int = 10) -> List[Dict[str, Any]]:
        """Returns a user's past ratings for explainability."""
        history = self.popularity_model.user_seen_items.get(user_id, set()) if self.popularity_model else set()
        user_ratings = self.cf_item_model.user_seen_items.get(user_id, {}) if self.cf_item_model else {}
        
        results = []
        for item_id, rating in list(user_ratings.items())[:limit]:
            meta = self.get_item_details(item_id)
            results.append({
                "Title": meta["title"],
                "Genres": meta["genres"],
                "Rating Given": rating
            })
        return results
