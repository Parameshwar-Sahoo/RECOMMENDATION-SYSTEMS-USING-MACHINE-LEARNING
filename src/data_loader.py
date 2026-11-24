"""
Data loader module for the Recommendation System.
Provides functionality to download, extract, inspect, and load
benchmark datasets (MovieLens 100K) or general tabular interaction datasets.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path for direct script execution
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import zipfile
import logging
from typing import Tuple, Optional, Dict, Any
import pandas as pd
import requests

from config import (
    RAW_DATA_DIR,
    RAW_DATASET_ZIP,
    RAW_DATASET_DIR,
    MOVIELENS_100K_URL,
    FALLBACK_MOVIELENS_URL,
    USER_COL,
    ITEM_COL,
    RATING_COL,
    TIMESTAMP_COL,
    TITLE_COL,
    GENRES_COL
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# MovieLens 100k genre column headers
ML_GENRE_NAMES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]


def download_movielens_100k(destination_zip: Path = RAW_DATASET_ZIP, extract_to: Path = RAW_DATA_DIR) -> Path:
    """
    Downloads MovieLens 100K dataset from GroupLens official server or fallback mirror.
    Extracts the contents to raw data directory.

    Args:
        destination_zip: Path where the ZIP archive will be saved.
        extract_to: Directory where the ZIP archive will be extracted.

    Returns:
        Path to the extracted dataset directory.
    """
    extract_path = extract_to / "ml-100k"
    u_data_path = extract_path / "u.data"

    if u_data_path.exists():
        logger.info(f"MovieLens 100k dataset already extracted at: {extract_path}")
        return extract_path

    destination_zip.parent.mkdir(parents=True, exist_ok=True)
    urls = [MOVIELENS_100K_URL, FALLBACK_MOVIELENS_URL]
    downloaded = False

    for url in urls:
        try:
            logger.info(f"Attempting download from: {url}")
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            response = requests.get(url, stream=True, timeout=30, headers=headers)
            response.raise_for_status()

            with open(destination_zip, "wb") as f:
                for chunk in response.iter_content(chunk_size=16384):
                    if chunk:
                        f.write(chunk)
            logger.info(f"Successfully downloaded to: {destination_zip} ({destination_zip.stat().st_size} bytes)")
            downloaded = True
            break
        except Exception as e:
            logger.warning(f"Failed downloading from {url}: {e}")

    if not downloaded:
        raise RuntimeError(
            f"Unable to download MovieLens 100K from available sources. "
            f"Please manually download ml-100k.zip into {destination_zip.parent}"
        )

    logger.info(f"Extracting {destination_zip} to {extract_to}...")
    with zipfile.ZipFile(destination_zip, "r") as zip_ref:
        zip_ref.extractall(extract_to)

    if not u_data_path.exists():
        raise FileNotFoundError(f"Extracted files not found at expected location: {u_data_path}")

    logger.info(f"Dataset successfully extracted to: {extract_path}")
    return extract_path


def load_raw_ratings(data_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads raw user-item interaction ratings (u.data).

    Args:
        data_path: Path to dataset directory or u.data file.

    Returns:
        pd.DataFrame: DataFrame with columns [user_id, item_id, rating, timestamp]
    """
    if data_path is None:
        data_path = RAW_DATASET_DIR / "u.data"
    elif data_path.is_dir():
        data_path = data_path / "u.data"

    if not data_path.exists():
        logger.info(f"{data_path} not found. Triggering automated download...")
        extracted_dir = download_movielens_100k()
        data_path = extracted_dir / "u.data"

    ratings_df = pd.read_csv(
        data_path,
        sep="\t",
        names=[USER_COL, ITEM_COL, RATING_COL, TIMESTAMP_COL],
        engine="python"
    )
    logger.info(f"Loaded {len(ratings_df):,} ratings from {data_path.name}")
    return ratings_df


def load_raw_items(data_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads raw item metadata (u.item).
    Contains item ID, title, release date, and 19 genre binary flags.

    Args:
        data_path: Path to dataset directory or u.item file.

    Returns:
        pd.DataFrame: Formatted items DataFrame with consolidated genres string.
    """
    if data_path is None:
        data_path = RAW_DATASET_DIR / "u.item"
    elif data_path.is_dir():
        data_path = data_path / "u.item"

    if not data_path.exists():
        download_movielens_100k()
        data_path = RAW_DATASET_DIR / "u.item"

    item_cols = [
        ITEM_COL, TITLE_COL, "release_date", "video_release_date", "imdb_url"
    ] + ML_GENRE_NAMES

    items_df = pd.read_csv(
        data_path,
        sep="|",
        names=item_cols,
        encoding="latin-1",
        engine="python"
    )

    # Convert binary genre columns into a consolidated pipe-separated genre string
    def extract_genres(row):
        active_genres = [genre for genre in ML_GENRE_NAMES if row[genre] == 1]
        return "|".join(active_genres) if active_genres else "Unknown"

    items_df[GENRES_COL] = items_df.apply(extract_genres, axis=1)

    # Retain standard metadata columns for general-purpose usage
    selected_cols = [ITEM_COL, TITLE_COL, "release_date", GENRES_COL] + ML_GENRE_NAMES
    items_clean = items_df[selected_cols].copy()
    logger.info(f"Loaded {len(items_clean):,} items from {data_path.name}")
    return items_clean


def load_raw_users(data_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads raw user demographic data (u.user).

    Args:
        data_path: Path to dataset directory or u.user file.

    Returns:
        pd.DataFrame: Users DataFrame with [user_id, age, gender, occupation, zip_code]
    """
    if data_path is None:
        data_path = RAW_DATASET_DIR / "u.user"
    elif data_path.is_dir():
        data_path = data_path / "u.user"

    if not data_path.exists():
        download_movielens_100k()
        data_path = RAW_DATASET_DIR / "u.user"

    users_df = pd.read_csv(
        data_path,
        sep="|",
        names=[USER_COL, "age", "gender", "occupation", "zip_code"],
        engine="python"
    )
    logger.info(f"Loaded {len(users_df):,} users from {data_path.name}")
    return users_df


def load_complete_dataset(raw_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads all components of MovieLens 100K: ratings, items, and users.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (ratings, items, users)
    """
    ratings = load_raw_ratings(raw_dir)
    items = load_raw_items(raw_dir)
    users = load_raw_users(raw_dir)
    return ratings, items, users


def get_dataset_statistics(ratings_df: pd.DataFrame, items_df: pd.DataFrame, users_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Calculates fundamental interaction matrix and descriptive statistics.

    Args:
        ratings_df: Interaction DataFrame
        items_df: Items catalog DataFrame
        users_df: Users DataFrame (optional)

    Returns:
        Dict[str, Any]: Dictionary of statistical metrics.
    """
    num_users = ratings_df[USER_COL].nunique()
    num_items = items_df[ITEM_COL].nunique()
    num_rated_items = ratings_df[ITEM_COL].nunique()
    num_ratings = len(ratings_df)

    possible_interactions = num_users * num_items
    sparsity = 1.0 - (num_ratings / float(possible_interactions)) if possible_interactions > 0 else 0.0

    user_interaction_counts = ratings_df.groupby(USER_COL).size()
    item_interaction_counts = ratings_df.groupby(ITEM_COL).size()

    rating_dist = ratings_df[RATING_COL].value_counts(normalize=True).to_dict()

    stats = {
        "num_users": int(num_users),
        "num_items": int(num_items),
        "num_rated_items": int(num_rated_items),
        "num_ratings": int(num_ratings),
        "sparsity_ratio": float(sparsity),
        "sparsity_percent": float(sparsity * 100.0),
        "mean_rating": float(ratings_df[RATING_COL].mean()),
        "std_rating": float(ratings_df[RATING_COL].std()),
        "min_rating": float(ratings_df[RATING_COL].min()),
        "max_rating": float(ratings_df[RATING_COL].max()),
        "min_user_ratings": int(user_interaction_counts.min()),
        "max_user_ratings": int(user_interaction_counts.max()),
        "mean_user_ratings": float(user_interaction_counts.mean()),
        "median_user_ratings": float(user_interaction_counts.median()),
        "min_item_ratings": int(item_interaction_counts.min()),
        "max_item_ratings": int(item_interaction_counts.max()),
        "mean_item_ratings": float(item_interaction_counts.mean()),
        "median_item_ratings": float(item_interaction_counts.median()),
        "rating_distribution": rating_dist,
    }

    if users_df is not None:
        stats["num_registered_users"] = int(len(users_df))

    return stats


if __name__ == "__main__":
    logger.info("Executing standalone data loader test...")
    r, i, u = load_complete_dataset()
    stats = get_dataset_statistics(r, i, u)
    print("\n" + "=" * 50)
    print("DATASET SUMMARY STATISTICS (MovieLens 100k)")
    print("=" * 50)
    for k, v in stats.items():
        if k != "rating_distribution":
            print(f"{k.replace('_', ' ').title():<30}: {v}")
    print("=" * 50)
