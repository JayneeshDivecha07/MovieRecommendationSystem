"""Item-based collaborative filtering ("people who liked X also liked Y").

1. Represent each film as a column of residual ratings (rating minus baseline).
2. Measure how similar two films are with the cosine of the angle between
   their columns, shrunk towards zero when few users rated both.
3. To score film i for a user, look at the k films the user rated that are
   most similar to i, and take a similarity-weighted average of how much the
   user over- or under-rated them relative to the baseline.
"""
import numpy as np

from .rating_model import RatingModel


class ItemKNNRecommender(RatingModel):
    name = "Item-kNN"

    def __init__(self, k: int = 40, shrinkage: float = 50.0):
        self.k = k
        self.shrinkage = shrinkage

    def _fit_residuals(self, n_users: int, n_movies: int) -> None:
        residual_matrix = np.zeros((n_users, n_movies))
        residual_matrix[self._users, self._movies] = self._residuals
        rated = np.zeros((n_users, n_movies))
        rated[self._users, self._movies] = 1.0

        dot = residual_matrix.T @ residual_matrix
        norms = np.sqrt(np.diag(dot))
        with np.errstate(divide="ignore", invalid="ignore"):
            cosine = dot / np.outer(norms, norms)
        cosine = np.nan_to_num(cosine)

        co_rated = rated.T @ rated  # number of users who rated both films
        self.similarity = cosine * co_rated / (co_rated + self.shrinkage)
        np.fill_diagonal(self.similarity, 0.0)
        self.residual_matrix = residual_matrix

    def _residual_scores_for_user(self, u: int) -> np.ndarray:
        rated = self.seen[u]
        sims = self.similarity[:, rated]  # every film vs films this user rated
        user_residuals = self.residual_matrix[u, rated]
        k = min(self.k, len(rated))
        # keep only the k most similar rated films for each target film
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        top_sims = np.take_along_axis(sims, top, axis=1)
        top_sims = np.clip(top_sims, 0.0, None)  # ignore negatively similar films
        weighted = (top_sims * user_residuals[top]).sum(axis=1)
        weight_total = top_sims.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.where(weight_total > 0, weighted / weight_total, 0.0)
        return scores

    def similar_movies(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        """The k films most similar to movie_id, with their similarity."""
        i = self.movie_index[movie_id]
        sims = self.similarity[i]
        top = np.argsort(-sims)[:k]
        return [(int(self.movie_ids[j]), float(sims[j])) for j in top]
