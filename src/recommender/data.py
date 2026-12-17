"""Loading MovieLens 100K and splitting it into training and test sets."""
from pathlib import Path

import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "ml-100k"

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def load_ratings(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Return one row per rating: user_id, movie_id, rating (1-5), timestamp."""
    return pd.read_csv(
        Path(data_dir) / "u.data",
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )


def load_movies(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Return one row per film: movie_id, title, and a list of genres."""
    columns = ["movie_id", "title", "release_date", "video_release", "imdb_url", *GENRES]
    movies = pd.read_csv(
        Path(data_dir) / "u.item", sep="|", names=columns, encoding="latin-1"
    )
    movies["genres"] = movies[GENRES].apply(
        lambda row: [genre for genre in GENRES if row[genre] == 1], axis=1
    )
    return movies[["movie_id", "title", "genres"]]


def temporal_split(
    ratings: pd.DataFrame, n_test_per_user: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's most recent ratings as the test set.

    A random split would let a model "see the future" (train on ratings made
    after the ones it is tested on). Holding out each user's latest ratings
    mimics the real task: given what someone has watched so far, predict
    what they watch next.
    """
    ordered = ratings.sort_values(["user_id", "timestamp", "movie_id"])
    position_from_end = ordered.groupby("user_id").cumcount(ascending=False)
    test_mask = position_from_end < n_test_per_user
    return ordered[~test_mask].reset_index(drop=True), ordered[test_mask].reset_index(drop=True)
