"""Evaluation metrics for rating prediction and top-k recommendation."""
from collections.abc import Iterable, Sequence

import numpy as np


def rmse(predicted: Sequence[float], actual: Sequence[float]) -> float:
    """Root mean squared error: the typical size of a rating-prediction mistake, in stars."""
    predicted = np.asarray(predicted, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if predicted.shape != actual.shape or predicted.size == 0:
        raise ValueError("predicted and actual must be non-empty and the same length")
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def precision_at_k(recommended: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Share of the top-k recommendations that the user actually liked."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant = set(relevant)
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / k


def recall_at_k(recommended: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Share of the films the user liked that appear in the top-k recommendations."""
    relevant = set(relevant)
    if not relevant:
        raise ValueError("recall is undefined when there are no relevant items")
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Normalised discounted cumulative gain: like precision, but a hit near
    the top of the list counts for more than a hit near the bottom."""
    relevant = set(relevant)
    if not relevant:
        raise ValueError("NDCG is undefined when there are no relevant items")
    gains = [1.0 / np.log2(rank + 2) for rank, item in enumerate(recommended[:k]) if item in relevant]
    ideal = sum(1.0 / np.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return float(sum(gains) / ideal)
