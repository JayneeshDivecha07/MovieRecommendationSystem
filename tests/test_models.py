import numpy as np
import pytest

from recommender.models import (
    ALSRecommender,
    ImplicitALSRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
)

ALL_MODELS = [
    PopularityRecommender,
    lambda: ItemKNNRecommender(k=5, shrinkage=1),
    lambda: ALSRecommender(n_factors=2, reg=0.1, n_iters=20),
    lambda: ImplicitALSRecommender(n_factors=2, reg=0.1, alpha=10, n_iters=20),
]


@pytest.mark.parametrize("make_model", ALL_MODELS)
def test_recommendations_exclude_films_already_rated(make_model, two_taste_groups):
    model = make_model().fit(two_taste_groups)
    for user_id, group in two_taste_groups.groupby("user_id"):
        recommended = model.recommend(user_id, k=3)
        assert not set(recommended) & set(group["movie_id"])


@pytest.mark.parametrize("make_model", ALL_MODELS)
def test_recommend_returns_k_distinct_known_films(make_model, two_taste_groups):
    model = make_model().fit(two_taste_groups)
    recommended = model.recommend(1, k=3)
    assert len(recommended) == len(set(recommended)) == 3
    assert set(recommended) <= set(two_taste_groups["movie_id"])


@pytest.mark.parametrize("make_model", ALL_MODELS[1:])
def test_personalised_models_recommend_the_held_back_film_first(make_model, two_taste_groups):
    model = make_model().fit(two_taste_groups)
    for user_id, group in two_taste_groups.groupby("user_id"):
        own_group = set(range(1, 6)) if user_id <= 6 else set(range(6, 11))
        held_back = own_group - set(group["movie_id"])
        assert model.recommend(user_id, k=1) == list(held_back)


def test_popularity_ignores_who_the_user_is(two_taste_groups):
    model = PopularityRecommender().fit(two_taste_groups)
    counts = two_taste_groups["movie_id"].value_counts()
    top = model.recommend(1, k=10)
    unseen = [m for m in counts.index if m not in set(two_taste_groups.query("user_id == 1")["movie_id"])]
    assert counts[top[0]] == counts[unseen].max()


def test_unknown_user_raises(two_taste_groups):
    with pytest.raises(KeyError):
        PopularityRecommender().fit(two_taste_groups).recommend(999)


@pytest.mark.parametrize("model_class", [ItemKNNRecommender, ALSRecommender])
def test_rating_predictions_stay_in_star_range(model_class, two_taste_groups):
    model = model_class().fit(two_taste_groups)
    predictions = model.predict(np.array([1, 7, 999]), np.array([3, 3, 3]))
    assert ((predictions >= 1) & (predictions <= 5)).all()


def test_rating_models_predict_high_for_own_group_and_low_for_other(two_taste_groups):
    model = ALSRecommender(n_factors=2, reg=0.1, n_iters=20).fit(two_taste_groups)
    liked, disliked = model.predict(np.array([1, 1]), np.array([1, 6]))
    assert liked > 4 and disliked < 2


def test_als_training_loss_never_increases(two_taste_groups):
    model = ALSRecommender(n_factors=2, reg=1.0, n_iters=10).fit(two_taste_groups)
    losses = np.array(model.training_loss)
    assert (np.diff(losses) <= 1e-9).all()


def test_unseen_user_falls_back_to_film_bias(two_taste_groups):
    model = ALSRecommender().fit(two_taste_groups)
    (prediction,) = model.predict(np.array([999]), np.array([1]))
    expected = model.baseline.mu + model.baseline.b_item[model.movie_index[1]]
    assert prediction == pytest.approx(expected)


def test_item_knn_similar_movies_finds_same_group(two_taste_groups):
    model = ItemKNNRecommender(shrinkage=1).fit(two_taste_groups)
    similar = [movie for movie, _ in model.similar_movies(1, k=4)]
    assert set(similar) == {2, 3, 4, 5}
