import pandas as pd

from recommender.data import temporal_split


def make_ratings():
    rows = []
    for user in (1, 2):
        for t in range(5):
            rows.append({"user_id": user, "movie_id": 100 * user + t, "rating": 3, "timestamp": t})
    return pd.DataFrame(rows)


def test_split_holds_out_the_latest_ratings_per_user():
    train, test = temporal_split(make_ratings(), n_test_per_user=2)
    assert len(test) == 4 and len(train) == 6
    for user, group in test.groupby("user_id"):
        assert set(group["timestamp"]) == {3, 4}


def test_no_test_rating_is_older_than_that_users_training_ratings():
    train, test = temporal_split(make_ratings(), n_test_per_user=2)
    latest_train = train.groupby("user_id")["timestamp"].max()
    earliest_test = test.groupby("user_id")["timestamp"].min()
    assert (earliest_test >= latest_train).all()
