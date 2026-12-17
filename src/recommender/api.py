"""HTTP API that serves recommendations from the best model.

    uvicorn recommender.api:create_app --factory
    open http://127.0.0.1:8000/docs   (interactive documentation)

The model is trained once when the server starts (about two seconds on
MovieLens 100K) and kept in memory, so each request is just a lookup and a
matrix-vector product.
"""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .data import DEFAULT_DATA_DIR, load_movies, load_ratings
from .models import ImplicitALSRecommender

# Settings chosen by `python -m recommender.evaluate` on the validation split.
BEST_SETTINGS = {"n_factors": 64, "reg": 10, "alpha": 1}


class Movie(BaseModel):
    movie_id: int
    title: str
    genres: list[str]


class ScoredMovie(Movie):
    similarity: float


def create_app(data_dir: Path | None = None, model_settings: dict | None = None) -> FastAPI:
    """Build the app. The data folder defaults to $MOVIELENS_DIR, then data/ml-100k."""
    data_dir = data_dir or Path(os.environ.get("MOVIELENS_DIR", DEFAULT_DATA_DIR))
    ratings = load_ratings(data_dir)
    movies = load_movies(data_dir).set_index("movie_id")
    model = ImplicitALSRecommender(**(model_settings or BEST_SETTINGS)).fit(ratings)

    app = FastAPI(
        title="Movie recommender",
        description="Recommendations from implicit-feedback matrix factorisation on MovieLens 100K.",
    )

    def describe(movie_id: int) -> dict:
        row = movies.loc[movie_id]
        return {"movie_id": movie_id, "title": row["title"], "genres": row["genres"]}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "users": len(model.user_ids), "movies": len(model.movie_ids)}

    @app.get("/users/{user_id}/recommendations", response_model=list[Movie])
    def recommend(user_id: int, k: int = Query(10, ge=1, le=100)):
        if not model.knows_user(user_id):
            raise HTTPException(status_code=404, detail=f"User {user_id} not found")
        return [describe(m) for m in model.recommend(user_id, k)]

    @app.get("/users/{user_id}/history", response_model=list[Movie])
    def history(user_id: int, limit: int = Query(20, ge=1, le=500)):
        """The user's highest-rated films, to sanity-check their recommendations."""
        rated = ratings[ratings["user_id"] == user_id]
        if rated.empty:
            raise HTTPException(status_code=404, detail=f"User {user_id} not found")
        top = rated.sort_values(["rating", "timestamp"], ascending=False).head(limit)
        return [describe(m) for m in top["movie_id"]]

    @app.get("/movies/search", response_model=list[Movie])
    def search(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=50)):
        matches = movies[movies["title"].str.contains(q, case=False, regex=False)]
        return [describe(m) for m in matches.index[:limit]]

    @app.get("/movies/{movie_id}/similar", response_model=list[ScoredMovie])
    def similar(movie_id: int, k: int = Query(10, ge=1, le=100)):
        if not model.knows_movie(movie_id):
            raise HTTPException(status_code=404, detail=f"Movie {movie_id} not found")
        return [
            {**describe(m), "similarity": round(score, 4)}
            for m, score in model.similar_movies(movie_id, k)
        ]

    return app

