"""
Configuration module for the Recommendation System.
Defines all file paths, model hyperparameters, experimental settings,
and random seeds to ensure full reproducibility across experiments.
"""

from pathlib import Path

# Base Directories
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"

# Ensure runtime directories exist
for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, DOCS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Dataset Configuration
MOVIELENS_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
FALLBACK_MOVIELENS_URL = "https://raw.githubusercontent.com/grouplens/datasets/master/movielens/ml-100k.zip"
DATASET_NAME = "ml-100k"
RAW_DATASET_ZIP = RAW_DATA_DIR / "ml-100k.zip"
RAW_DATASET_DIR = RAW_DATA_DIR / "ml-100k"

# Column Names (Standard Schema for General-Purpose Recommender)
USER_COL = "user_id"
ITEM_COL = "item_id"
RATING_COL = "rating"
TIMESTAMP_COL = "timestamp"
TITLE_COL = "title"
GENRES_COL = "genres"
METADATA_COL = "metadata_features"

# Reproducibility
RANDOM_SEED = 42

# Splitting Configuration
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.10
TEMPORAL_SPLIT_PERCENTILE = 0.80

# Evaluation Configuration
RELEVANCE_THRESHOLD = 3.5  # Ratings >= 3.5 are considered positive/relevant
DEFAULT_TOP_K = 10
EVALUATION_K_LIST = [5, 10, 20]
COLD_START_THRESHOLD = 5  # Users with <= 5 ratings in training set

# Model Specific Configurations
POPULARITY_DAMPING_FACTOR = 10.0  # Bayesian/IMDB damping factor m
COLLABORATIVE_SIMILARITY = "cosine"  # 'cosine' or 'pearson'
COLLABORATIVE_TOP_K_NEIGHBORS = 40
COLLABORATIVE_MIN_COMMON_ITEMS = 2

# Content-Based TF-IDF Configuration
TFIDF_MAX_FEATURES = 5000
TFIDF_STOP_WORDS = "english"

# Hybrid Recommender Configuration
DEFAULT_HYBRID_ALPHA = 0.5  # alpha * Collab + (1 - alpha) * Content
ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# Sparsity Experiment Subsets
SPARSITY_KEEP_RATIOS = [0.2, 0.4, 0.6, 0.8, 1.0]
