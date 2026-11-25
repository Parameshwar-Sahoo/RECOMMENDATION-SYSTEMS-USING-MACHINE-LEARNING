"""
Collaborative Filtering recommendation models.
Implements User-Based Collaborative Filtering (UBCF), Item-Based Collaborative Filtering (IBCF),
and Matrix Factorization (TruncatedSVD).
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
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import joblib

from config import (
    USER_COL,
    ITEM_COL,
    RATING_COL,
    COLLABORATIVE_TOP_K_NEIGHBORS
)
from src.preprocessing import InteractionDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class CollaborativeRecommender:
    """
    Modular Collaborative Filtering Recommender supporting:
    - 'user_based': User-user memory-based CF with rating mean-centering
    - 'item_based': Item-item memory-based CF with cosine similarity
    - 'svd': Latent factor matrix factorization via TruncatedSVD
    """

    def __init__(
        self,
        mode: str = "item_based",
        k_neighbors: int = COLLABORATIVE_TOP_K_NEIGHBORS,
        n_factors: int = 30,
        random_state: int = 42
    ):
        """
        Args:
            mode: 'item_based', 'user_based', or 'svd'
            k_neighbors: Number of nearest neighbors to consider
            n_factors: Number of latent dimensions for SVD
            random_state: Random seed for reproducibility
        """
        if mode not in ["user_based", "item_based", "svd"]:
            raise ValueError(f"Unknown collaborative mode: '{mode}'. Must be 'user_based', 'item_based', or 'svd'.")

        self.mode = mode
        self.k_neighbors = k_neighbors
        self.n_factors = n_factors
        self.random_state = random_state

        self.user2idx: Dict[int, int] = {}
        self.idx2user: Dict[int, int] = {}
        self.item2idx: Dict[int, int] = {}
        self.idx2item: Dict[int, int] = {}

        self.num_users = 0
        self.num_items = 0
        self.global_mean: float = 3.5
        self.user_means: np.ndarray = np.array([])
        self.item_means: Dict[int, float] = {}

        self.user_seen_items: Dict[int, Dict[int, float]] = {}
        self.similarity_matrix: Optional[np.ndarray] = None
        self.svd_model: Optional[TruncatedSVD] = None
        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame, dataset: Optional[InteractionDataset] = None) -> "CollaborativeRecommender":
        """
        Fits collaborative filtering model on training data.

        Args:
            train_df: Training DataFrame
            dataset: Optional prebuilt InteractionDataset

        Returns:
            self
        """
        logger.info(f"Fitting CollaborativeRecommender in mode='{self.mode}'...")
        self.global_mean = float(train_df[RATING_COL].mean())

        # Build index lookups
        if dataset is not None:
            self.user2idx = dataset.user2idx.copy()
            self.idx2user = dataset.idx2user.copy()
            self.item2idx = dataset.item2idx.copy()
            self.idx2item = dataset.idx2item.copy()
            train_matrix = dataset.train_matrix
        else:
            unique_users = sorted(train_df[USER_COL].unique())
            unique_items = sorted(train_df[ITEM_COL].unique())
            self.user2idx = {u: i for i, u in enumerate(unique_users)}
            self.idx2user = {i: u for u, i in self.user2idx.items()}
            self.item2idx = {item: i for i, item in enumerate(unique_items)}
            self.idx2item = {i: item for item, i in self.item2idx.items()}

            rows = train_df[USER_COL].map(self.user2idx).values
            cols = train_df[ITEM_COL].map(self.item2idx).values
            data = train_df[RATING_COL].values
            train_matrix = csr_matrix(
                (data, (rows, cols)),
                shape=(len(unique_users), len(unique_items)),
                dtype=np.float32
            )

        self.num_users = len(self.user2idx)
        self.num_items = len(self.item2idx)

        # Build user rating history lookup
        self.user_seen_items = {}
        for row in train_df.itertuples():
            u = int(getattr(row, USER_COL))
            i = int(getattr(row, ITEM_COL))
            r = float(getattr(row, RATING_COL))
            if u not in self.user_seen_items:
                self.user_seen_items[u] = {}
            self.user_seen_items[u][i] = r

        # Calculate item means
        item_grp = train_df.groupby(ITEM_COL)[RATING_COL].mean()
        self.item_means = {int(k): float(v) for k, v in item_grp.items()}

        # Calculate user means
        user_sums = np.zeros(self.num_users, dtype=np.float32)
        user_counts = np.zeros(self.num_users, dtype=np.float32)
        for u_id, items in self.user_seen_items.items():
            if u_id in self.user2idx:
                u_idx = self.user2idx[u_id]
                ratings = list(items.values())
                user_sums[u_idx] = sum(ratings)
                user_counts[u_idx] = len(ratings)

        with np.errstate(divide='ignore', invalid='ignore'):
            self.user_means = np.where(user_counts > 0, user_sums / user_counts, self.global_mean)

        if self.mode == "item_based":
            # Item-Item similarity matrix (num_items x num_items)
            # Item vectors are columns of train_matrix (shape num_items x num_users)
            item_vectors = train_matrix.T.tocsr()
            logger.info(f"Computing item-item similarity matrix for {self.num_items} items...")
            self.similarity_matrix = cosine_similarity(item_vectors, dense_output=True)
            np.fill_diagonal(self.similarity_matrix, 0.0)

        elif self.mode == "user_based":
            # User-User similarity with mean-centering
            logger.info(f"Computing user-user similarity matrix for {self.num_users} users...")
            # Mean center the sparse matrix for users
            rows, cols = train_matrix.nonzero()
            centered_data = train_matrix.data - self.user_means[rows]
            centered_matrix = csr_matrix((centered_data, (rows, cols)), shape=train_matrix.shape)
            self.similarity_matrix = cosine_similarity(centered_matrix, dense_output=True)
            np.fill_diagonal(self.similarity_matrix, 0.0)

        elif self.mode == "svd":
            # Latent factor matrix factorization
            n_comp = min(self.n_factors, min(self.num_users, self.num_items) - 1)
            logger.info(f"Fitting TruncatedSVD with {n_comp} components...")
            self.svd_model = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            self.user_factors = self.svd_model.fit_transform(train_matrix)
            self.item_factors = self.svd_model.components_.T  # Shape: (num_items, n_components)

        self.is_fitted = True
        logger.info(f"CollaborativeRecommender ({self.mode}) fitted successfully.")
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predicts scalar rating for (user_id, item_id).
        Returns predicted rating clamped between 1.0 and 5.0.
        """
        if not self.is_fitted:
            raise ValueError("Model is not fitted yet.")

        # Cold start handling
        if user_id not in self.user2idx and item_id not in self.item2idx:
            return self.global_mean
        if user_id not in self.user2idx:
            return self.item_means.get(item_id, self.global_mean)
        if item_id not in self.item2idx:
            u_idx = self.user2idx[user_id]
            return float(self.user_means[u_idx])

        u_idx = self.user2idx[user_id]
        i_idx = self.item2idx[item_id]

        if self.mode == "svd":
            pred = float(np.dot(self.user_factors[u_idx], self.item_factors[i_idx]))
            # If model was under-predicted, adjust with mean
            return float(np.clip(pred if pred > 0 else self.global_mean, 1.0, 5.0))

        elif self.mode == "item_based":
            # Items rated by this user
            user_ratings = self.user_seen_items.get(user_id, {})
            if not user_ratings:
                return self.item_means.get(item_id, self.global_mean)

            rated_indices = [self.item2idx[it] for it in user_ratings.keys() if it in self.item2idx]
            if not rated_indices:
                return self.item_means.get(item_id, self.global_mean)

            sims = self.similarity_matrix[i_idx, rated_indices]
            # Take top K positive neighbors
            pos_mask = sims > 0.0
            if not np.any(pos_mask):
                return self.item_means.get(item_id, self.global_mean)

            sims_pos = sims[pos_mask]
            rated_indices_pos = np.array(rated_indices)[pos_mask]

            if len(sims_pos) > self.k_neighbors:
                top_k_indices = np.argsort(sims_pos)[::-1][:self.k_neighbors]
                sims_pos = sims_pos[top_k_indices]
                rated_indices_pos = rated_indices_pos[top_k_indices]

            ratings = np.array([user_ratings[self.idx2item[idx]] for idx in rated_indices_pos])
            pred = np.sum(sims_pos * ratings) / np.sum(np.abs(sims_pos))
            return float(np.clip(pred, 1.0, 5.0))

        elif self.mode == "user_based":
            # Other users who rated this item
            user_sims = self.similarity_matrix[u_idx].copy()
            # Find users who rated item_id
            rating_diffs = []
            sim_weights = []

            for other_u, items in self.user_seen_items.items():
                if other_u == user_id or item_id not in items:
                    continue
                other_idx = self.user2idx[other_u]
                sim = user_sims[other_idx]
                if sim > 0:
                    sim_weights.append(sim)
                    rating_diffs.append(items[item_id] - self.user_means[other_idx])

            if not sim_weights:
                return float(self.user_means[u_idx])

            sim_weights = np.array(sim_weights)
            rating_diffs = np.array(rating_diffs)

            if len(sim_weights) > self.k_neighbors:
                top_k = np.argsort(sim_weights)[::-1][:self.k_neighbors]
                sim_weights = sim_weights[top_k]
                rating_diffs = rating_diffs[top_k]

            pred = self.user_means[u_idx] + (np.sum(sim_weights * rating_diffs) / np.sum(sim_weights))
            return float(np.clip(pred, 1.0, 5.0))

        return self.global_mean

    def recommend(
        self,
        user_id: int,
        top_n: int = 10,
        filter_seen: bool = True,
        candidate_items: Optional[List[int]] = None
    ) -> List[Tuple[int, float, str]]:
        """
        Generates Top-N collaborative recommendations for user_id.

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

        seen = set(self.user_seen_items.get(user_id, {}).keys()) if filter_seen else set()

        if candidate_items is None:
            candidates = [item for item in self.item2idx.keys() if item not in seen]
        else:
            candidates = [item for item in candidate_items if item not in seen and item in self.item2idx]

        if not candidates:
            return []

        # Vectorized prediction where possible
        scored = []
        u_idx = self.user2idx.get(user_id)

        if self.mode == "svd" and u_idx is not None:
            cand_indices = [self.item2idx[it] for it in candidates]
            cand_factors = self.item_factors[cand_indices]  # Shape: (len(candidates), n_factors)
            scores = np.dot(cand_factors, self.user_factors[u_idx])
            for it, score in zip(candidates, scores):
                clamped_score = float(np.clip(score, 1.0, 5.0))
                scored.append((it, clamped_score, f"Latent factor alignment (SVD score: {clamped_score:.2f})"))

        elif self.mode == "item_based" and u_idx is not None and user_id in self.user_seen_items:
            # Batch compute for candidate items
            user_ratings = self.user_seen_items[user_id]
            rated_indices = [self.item2idx[it] for it in user_ratings.keys() if it in self.item2idx]
            if rated_indices:
                user_rating_vals = np.array([user_ratings[self.idx2item[idx]] for idx in rated_indices])
                # Subset similarity matrix: (len(candidates), len(rated_indices))
                cand_indices = [self.item2idx[it] for it in candidates]
                sub_sim = self.similarity_matrix[np.ix_(cand_indices, rated_indices)]
                # Keep positive similarities
                sub_sim = np.where(sub_sim > 0, sub_sim, 0.0)
                sim_sums = np.sum(sub_sim, axis=1)
                weighted_sums = np.dot(sub_sim, user_rating_vals)

                for idx_c, it in enumerate(candidates):
                    if sim_sums[idx_c] > 0:
                        pred = float(np.clip(weighted_sums[idx_c] / sim_sums[idx_c], 1.0, 5.0))
                        exp = f"Collaborative match with {np.count_nonzero(sub_sim[idx_c])} items you rated"
                    else:
                        pred = float(self.item_means.get(it, self.global_mean))
                        exp = "Baseline item rating (insufficient collaborative overlap)"
                    scored.append((it, pred, exp))
            else:
                for it in candidates:
                    scored.append((it, self.item_means.get(it, self.global_mean), "Baseline popularity"))

        elif self.mode == "user_based" and u_idx is not None:
            # -------------------------------------------------------------
            # USER-BASED COLLABORATIVE FILTERING (5-STEP PROCESS)
            # Step 1: User-item rating matrix (already created during fit)
            # Step 2: User similarity vector for current user
            # Step 3: Find top-K most similar neighbors
            # Step 4: Calculate weighted average ratings for candidate items
            # Step 5: Filter out items the user has already seen
            # -------------------------------------------------------------
            user_sims = self.similarity_matrix[u_idx].copy()
            # Sort other users by similarity (descending)
            neighbor_indices = np.argsort(user_sims)[::-1]
            # Exclude self and keep positive similarity neighbors
            pos_neighbors = [idx for idx in neighbor_indices if idx != u_idx and user_sims[idx] > 0][:self.k_neighbors]

            if not pos_neighbors:
                for it in candidates:
                    scored.append((it, self.item_means.get(it, self.global_mean), "Global average (no similar users found)"))
            else:
                neighbor_sims = user_sims[pos_neighbors]  # shape: (n_neighbors,)
                sim_sum = np.sum(neighbor_sims)

                for it in candidates:
                    i_idx = self.item2idx[it]
                    # Gather neighbor ratings for this item
                    neighbor_ratings = []
                    active_sims = []
                    for n_idx, sim in zip(pos_neighbors, neighbor_sims):
                        n_user = self.idx2user[n_idx]
                        user_ratings = self.user_seen_items.get(n_user, {})
                        if it in user_ratings:
                            neighbor_ratings.append(user_ratings[it] - self.user_means[n_idx])
                            active_sims.append(sim)

                    if active_sims:
                        pred = self.user_means[u_idx] + (np.sum(np.array(active_sims) * np.array(neighbor_ratings)) / np.sum(active_sims))
                        pred_clamped = float(np.clip(pred, 1.0, 5.0))
                        exp = f"Liked by {len(active_sims)} users who share your taste"
                    else:
                        pred_clamped = float(self.item_means.get(it, self.user_means[u_idx]))
                        exp = f"Baseline item rating (score: {pred_clamped:.2f})"

                    scored.append((it, pred_clamped, exp))

        else:
            # Default point-wise prediction
            for it in candidates:
                score = self.predict(user_id, it)
                scored.append((it, score, f"Collaborative CF ({self.mode}) score: {score:.2f}"))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]

    def save(self, filepath: Path) -> None:
        """Saves model to disk."""
        joblib.dump(self, filepath)
        logger.info(f"Saved CollaborativeRecommender ({self.mode}) to {filepath}")

    @classmethod
    def load(cls, filepath: Path) -> "CollaborativeRecommender":
        """Loads model from disk."""
        model = joblib.load(filepath)
        logger.info(f"Loaded CollaborativeRecommender ({model.mode}) from {filepath}")
        return model
