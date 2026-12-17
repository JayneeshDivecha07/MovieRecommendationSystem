"""Popularity baseline: recommend the most-rated films the user hasn't seen.

Every other model has to beat this to be worth its complexity.
"""
import numpy as np

from .base import Recommender


class PopularityRecommender(Recommender):
    name = "Popularity"

    def _fit(self) -> None:
        self.popularity = np.bincount(self._movies, minlength=len(self.movie_ids)).astype(float)

    def score_all(self, u: int) -> np.ndarray:
        return self.popularity
