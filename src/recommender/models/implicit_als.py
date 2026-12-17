"""Implicit-feedback matrix factorisation (Hu, Koren & Volinsky, 2008).

The explicit models (item-kNN and ALS) learn to predict *how many stars*
someone gives a film they have watched. But choosing what to recommend is a
different question: *which films will they watch at all?* Which films
someone chose to rate tells you a lot, and the explicit models throw that
away by only training on observed ratings.

This model instead treats every (user, film) cell as a 1 (rated it) or a 0
(did not), and learns vectors so that p_u . q_i is close to that 1 or 0.
Cells with a 1 get a higher "confidence" weight, (1 + alpha), because a
missing rating might just mean the user never came across the film.

Training is still alternating least squares, but every cell in the matrix
counts, not just the observed ones. The trick that keeps this fast:
    F^T C_u F = F^T F + F^T (C_u - I) F
F^T F is the same for every user, so it is computed once per sweep, and the
correction term only involves the films that user actually rated.
"""
import numpy as np

from .base import Recommender


class ImplicitALSRecommender(Recommender):
    name = "Implicit ALS"

    def __init__(self, n_factors: int = 32, reg: float = 10.0, alpha: float = 10.0,
                 n_iters: int = 15, seed: int = 0):
        self.n_factors = n_factors
        self.reg = reg
        self.alpha = alpha
        self.n_iters = n_iters
        self.seed = seed

    def _fit(self) -> None:
        n_users, n_movies = len(self.user_ids), len(self.movie_ids)
        rng = np.random.default_rng(self.seed)
        self.P = rng.normal(0, 0.01, (n_users, self.n_factors))
        self.Q = rng.normal(0, 0.01, (n_movies, self.n_factors))

        movies_of_user = self.seen
        users_of_movie = [np.array([], dtype=int) for _ in range(n_movies)]
        order = np.argsort(self._movies, kind="stable")
        bounds = np.searchsorted(self._movies[order], np.arange(n_movies + 1))
        for i in range(n_movies):
            users_of_movie[i] = self._users[order[bounds[i]:bounds[i + 1]]]

        for _ in range(self.n_iters):
            self._solve(self.P, self.Q, movies_of_user)
            self._solve(self.Q, self.P, users_of_movie)

    def _solve(self, target: np.ndarray, fixed: np.ndarray, positives: list[np.ndarray]) -> None:
        gram = fixed.T @ fixed + self.reg * np.eye(self.n_factors)  # shared by every row
        for x, items in enumerate(positives):
            if len(items) == 0:
                target[x] = 0.0
                continue
            F = fixed[items]
            A = gram + self.alpha * (F.T @ F)  # adds (C_u - I) only on observed cells
            b = (1.0 + self.alpha) * F.sum(axis=0)  # F^T C_u p_u, where p_u is 1 on observed cells
            target[x] = np.linalg.solve(A, b)

    def score_all(self, u: int) -> np.ndarray:
        return self.Q @ self.P[u]

    def similar_movies(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Films whose learned vectors point the same way (cosine similarity)."""
        i = self.movie_index[movie_id]
        norms = np.linalg.norm(self.Q, axis=1)
        norms[norms == 0] = 1.0
        sims = (self.Q @ self.Q[i]) / (norms * norms[i])
        sims[i] = -np.inf
        top = np.argsort(-sims)[:k]
        return [(int(self.movie_ids[j]), float(sims[j])) for j in top]
