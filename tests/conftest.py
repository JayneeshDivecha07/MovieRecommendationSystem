import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def two_taste_groups():
    """A tiny dataset with two clear groups of users.

    Users 1-6 love films 1-5 (rating 5) and dislike films 6-10 (rating 1);
    users 7-12 are the opposite. Each user leaves one film from their own
    group unrated, so a good model should recommend exactly that film.
    """
    rows, t = [], 0
    for user in range(1, 13):
        liked = range(1, 6) if user <= 6 else range(6, 11)
        disliked = range(6, 11) if user <= 6 else range(1, 6)
        held_back = list(liked)[user % 5]
        for film in liked:
            if film != held_back:
                rows.append((user, film, 5, t)); t += 1
        for film in list(disliked)[:2]:
            rows.append((user, film, 1, t)); t += 1
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


@pytest.fixture
def rng():
    return np.random.default_rng(0)
