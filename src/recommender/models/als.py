"""Matrix factorisation trained with alternating least squares (ALS).

Each user u gets a vector p_u and each film i a vector q_i, both of length
n_factors. The model's guess for a rating is

    baseline(u, i) + p_u . q_i

The vectors are learned so that p_u . q_i matches the residual ratings we
actually observed. Solving for P and Q together is hard, but if Q is fixed,
finding the best P is an ordinary (ridge) least-squares problem with an exact
solution, and vice versa. ALS just alternates: fix Q and solve for every p_u,
then fix P and solve for every q_i, and repeat.

The regularisation term (reg) stops vectors growing large to fit a handful
of ratings exactly, which would overfit.
"""
import numpy as np

from .rating_model import RatingModel


class ALSRecommender(RatingModel):
    name = "ALS"

    def __init__(self, n_factors: int = 20, reg: float = 5.0, n_iters: int = 15, seed: int = 0):
        self.n_factors = n_factors
        self.reg = reg
        self.n_iters = n_iters
        self.seed = seed

    def _fit_residuals(self, n_users: int, n_movies: int) -> None:
        rng = np.random.default_rng(self.seed)
        self.P = rng.normal(0, 0.1, (n_users, self.n_factors))
        self.Q = rng.normal(0, 0.1, (n_movies, self.n_factors))

        by_user = self._group(self._users, n_users)
        by_movie = self._group(self._movies, n_movies)
        self.training_loss = []
        for _ in range(self.n_iters):
            self._solve(self.P, self.Q, by_user, self._movies)
            self._solve(self.Q, self.P, by_movie, self._users)
            self.training_loss.append(self._loss())

    def _group(self, keys: np.ndarray, n: int) -> list[np.ndarray]:
        """For each user (or film), the positions of its ratings in the arrays."""
        order = np.argsort(keys, kind="stable")
        boundaries = np.searchsorted(keys[order], np.arange(n + 1))
        return [order[boundaries[x]:boundaries[x + 1]] for x in range(n)]

    def _solve(self, target, fixed, groups, other_index) -> None:
        """Ridge regression for each row of target, holding `fixed` constant:
        target[x] = (F^T F + reg*I)^-1 F^T r, where F holds the fixed vectors
        of everything x was rated with and r holds those residuals."""
        identity = self.reg * np.eye(self.n_factors)
        for x, rows in enumerate(groups):
            if len(rows) == 0:
                target[x] = 0.0
                continue
            F = fixed[other_index[rows]]
            r = self._residuals[rows]
            target[x] = np.linalg.solve(F.T @ F + identity, F.T @ r)

    def _loss(self) -> float:
        errors = self._residuals - np.sum(self.P[self._users] * self.Q[self._movies], axis=1)
        penalty = self.reg * (np.sum(self.P ** 2) + np.sum(self.Q ** 2))
        return float(np.sum(errors ** 2) + penalty)

    def _residual_scores_for_user(self, u: int) -> np.ndarray:
        return self.Q @ self.P[u]
