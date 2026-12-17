"""Shared pieces used by every recommender."""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Recommender(ABC):
    """Common interface: fit on a ratings table, then score or recommend films.

    Internally every model works with row/column positions (0..n-1) in a
    user-by-film matrix. The id <-> position maps below translate between the
    MovieLens ids and those positions.
    """

    name = "base"

    def fit(self, ratings: pd.DataFrame) -> "Recommender":
        self.user_ids = np.sort(ratings["user_id"].unique())
        self.movie_ids = np.sort(ratings["movie_id"].unique())
        self.user_index = {uid: i for i, uid in enumerate(self.user_ids)}
        self.movie_index = {mid: i for i, mid in enumerate(self.movie_ids)}
        self._users = ratings["user_id"].map(self.user_index).to_numpy()
        self._movies = ratings["movie_id"].map(self.movie_index).to_numpy()
        self._ratings = ratings["rating"].to_numpy(dtype=float)
        # seen[u] holds the positions of films user u has already rated.
        self.seen = [np.array([], dtype=int) for _ in self.user_ids]
        for u, group in pd.Series(self._movies).groupby(self._users):
            self.seen[u] = group.to_numpy()
        self._fit()
        return self

    @abstractmethod
    def _fit(self) -> None:
        """Model-specific training, run after the index maps are built."""

    @abstractmethod
    def score_all(self, u: int) -> np.ndarray:
        """Return a score for every film for user position u (higher = better)."""

    def knows_user(self, user_id: int) -> bool:
        return user_id in self.user_index

    def knows_movie(self, movie_id: int) -> bool:
        return movie_id in self.movie_index

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        """Top-k film ids for a user, excluding films they have already rated."""
        if not self.knows_user(user_id):
            raise KeyError(f"unknown user {user_id}")
        u = self.user_index[user_id]
        scores = self.score_all(u).astype(float).copy()
        scores[self.seen[u]] = -np.inf
        k = min(k, len(scores) - len(self.seen[u]))
        top = np.argpartition(-scores, k - 1)[:k] if k > 0 else np.array([], dtype=int)
        top = top[np.argsort(-scores[top], kind="stable")]
        return [int(self.movie_ids[i]) for i in top]


class BaselinePredictor:
    """Global mean + user bias + film bias.

    Some users rate everything highly, and some films are rated highly by
    everyone. The biases capture that. They are "regularised": a film with
    only two ratings has its bias pulled towards zero, because two ratings
    are not enough evidence that it is truly better or worse than average.
    """

    def __init__(self, reg_user: float = 15.0, reg_item: float = 10.0, n_iters: int = 10):
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.n_iters = n_iters

    def fit(self, users, movies, ratings, n_users, n_movies) -> "BaselinePredictor":
        self.mu = ratings.mean()
        self.b_user = np.zeros(n_users)
        self.b_item = np.zeros(n_movies)
        user_counts = np.bincount(users, minlength=n_users)
        item_counts = np.bincount(movies, minlength=n_movies)
        for _ in range(self.n_iters):
            residual = ratings - self.mu - self.b_user[users]
            self.b_item = np.bincount(movies, residual, n_movies) / (self.reg_item + item_counts)
            residual = ratings - self.mu - self.b_item[movies]
            self.b_user = np.bincount(users, residual, n_users) / (self.reg_user + user_counts)
        return self

    def predict(self, users, movies) -> np.ndarray:
        return self.mu + self.b_user[users] + self.b_item[movies]
