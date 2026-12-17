import pytest
from fastapi.testclient import TestClient

from recommender.api import create_app
from recommender.data import GENRES


@pytest.fixture
def client(tmp_path, two_taste_groups):
    """Write the tiny dataset in MovieLens file format and start the app on it."""
    two_taste_groups.to_csv(tmp_path / "u.data", sep="\t", header=False, index=False)
    lines = []
    for film in range(1, 11):
        genre_flags = ["0"] * len(GENRES)
        genre_flags[GENRES.index("Comedy" if film <= 5 else "Horror")] = "1"
        lines.append("|".join([str(film), f"Film {film} (1995)", "01-Jan-1995", "", "url", *genre_flags]))
    (tmp_path / "u.item").write_text("\n".join(lines) + "\n", encoding="latin-1")
    app = create_app(tmp_path, model_settings={"n_factors": 2, "reg": 0.1, "alpha": 10})
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "users": 12, "movies": 10}


def test_recommendations_have_titles_and_genres(client):
    response = client.get("/users/1/recommendations", params={"k": 1})
    assert response.status_code == 200
    (film,) = response.json()
    assert film["movie_id"] == 2  # user 1 skipped film 2, which the rest of their group loves
    assert film["title"] == "Film 2 (1995)"
    assert film["genres"] == ["Comedy"]


def test_unknown_user_is_404(client):
    assert client.get("/users/999/recommendations").status_code == 404
    assert client.get("/users/999/history").status_code == 404


def test_k_is_validated(client):
    assert client.get("/users/1/recommendations", params={"k": 0}).status_code == 422


def test_history_lists_highest_rated_first(client):
    history = client.get("/users/1/history").json()
    assert history[0]["genres"] == ["Comedy"]
    assert history[-1]["genres"] == ["Horror"]


def test_search_is_case_insensitive(client):
    results = client.get("/movies/search", params={"q": "film 1"}).json()
    assert [r["movie_id"] for r in results] == [1, 10]


def test_similar_movies_ignore_films_only_the_other_group_watched(client):
    # Film 3 is watched only by group 1. Films 8-10 are watched only by group 2.
    # (Films 1, 2, 6 and 7 are watched by everyone, because each group rated two
    # of the other group's films badly, and the implicit model only sees
    # *that* a film was watched, not the star rating.)
    similar = client.get("/movies/3/similar", params={"k": 6}).json()
    assert not {s["movie_id"] for s in similar} & {8, 9, 10}
    assert all(-1 <= s["similarity"] <= 1 for s in similar)


def test_unknown_movie_is_404(client):
    assert client.get("/movies/999/similar").status_code == 404
