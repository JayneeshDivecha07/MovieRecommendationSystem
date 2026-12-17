"""Base class for models that predict a star rating (item-kNN and ALS)."""
import numpy as np

from .base import BaselinePredictor, Recommender


class RatingModel(Recommender):
    """A model that predicts ratings as: baseline + a personal adjustment.

    Subclasses only learn the personal adjustment (the "residual"), which is
    the part of a rating that the biases cannot explain.
    """

    def _fit(self) -> None:
        n_users, n_movies = len(self.user_ids), len(self.movie_ids)
        self.baseline = BaselinePredictor().fit(
            self._users, self._movies, self._ratings, n_users, n_movies
        )
        self._residuals = self._ratings - self.baseline.predict(self._users, self._movies)
        self._fit_residuals(n_users, n_movies)

    def _fit_residuals(self, n_users: int, n_movies: int) -> None:
        raise NotImplementedError

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        """Predict star ratings (clipped to 1-5) for (user, film) pairs.

        Pairs whose user or film never appeared in training fall back to
        whatever biases are known (the global mean in the worst case).
        """
        predictions = np.empty(len(user_ids))
        user_scores: dict[int, np.ndarray] = {}  # cache: one full score row per user
        for n, (user_id, movie_id) in enumerate(zip(user_ids, movie_ids)):
            u = self.user_index.get(user_id)
            i = self.movie_index.get(movie_id)
            estimate = self.baseline.mu
            if u is not None:
                estimate += self.baseline.b_user[u]
            if i is not None:
                estimate += self.baseline.b_item[i]
            if u is not None and i is not None:
                if u not in user_scores:
                    user_scores[u] = self._residual_scores_for_user(u)
                estimate += user_scores[u][i]
            predictions[n] = estimate
        return np.clip(predictions, 1.0, 5.0)

    def _residual_scores_for_user(self, u: int) -> np.ndarray:
        raise NotImplementedError

    def score_all(self, u: int) -> np.ndarray:
        baseline = self.baseline.mu + self.baseline.b_user[u] + self.baseline.b_item
        return baseline + self._residual_scores_for_user(u)
