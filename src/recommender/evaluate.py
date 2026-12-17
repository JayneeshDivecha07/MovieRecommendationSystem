"""Train every model, tune it fairly, and report how well it does.

    python -m recommender.evaluate

Tuning on the test set would be cheating (the reported score would be
optimistic), so the data is split three ways, all by time:

    train      everything except each user's last 20 ratings
    validation each user's 10 ratings before the test ones (used for tuning)
    test       each user's last 10 ratings (only touched once, at the end)

Each model's settings are chosen on validation, then it is retrained on
train + validation and scored once on test.
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_DATA_DIR, load_ratings, temporal_split
from .metrics import ndcg_at_k, precision_at_k, recall_at_k, rmse
from .models import (
    ALSRecommender,
    ImplicitALSRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
)
from .models.rating_model import RatingModel

K = 10
LIKED_THRESHOLD = 4  # a held-out film counts as "liked" if rated 4 or 5 stars

SEARCH_SPACES = {
    PopularityRecommender: {},
    ItemKNNRecommender: {"k": [20, 40, 80], "shrinkage": [10, 50, 100]},
    ALSRecommender: {"n_factors": [10, 20, 40], "reg": [5, 15, 30]},
    ImplicitALSRecommender: {"n_factors": [16, 32, 64], "reg": [1, 10, 50], "alpha": [1, 10, 40]},
}


def ranking_scores(model, held_out: pd.DataFrame) -> dict[str, float]:
    liked = held_out[held_out["rating"] >= LIKED_THRESHOLD].groupby("user_id")["movie_id"].apply(set)
    precision, recall, ndcg = [], [], []
    for user_id, relevant in liked.items():
        if not model.knows_user(user_id):
            continue  # a user with no training ratings: nothing to personalise from
        recommended = model.recommend(user_id, K)
        precision.append(precision_at_k(recommended, relevant, K))
        recall.append(recall_at_k(recommended, relevant, K))
        ndcg.append(ndcg_at_k(recommended, relevant, K))
    return {
        f"precision@{K}": float(np.mean(precision)),
        f"recall@{K}": float(np.mean(recall)),
        f"ndcg@{K}": float(np.mean(ndcg)),
    }


def score(model, held_out: pd.DataFrame) -> dict[str, float]:
    results = ranking_scores(model, held_out)
    if isinstance(model, RatingModel):
        predicted = model.predict(held_out["user_id"].to_numpy(), held_out["movie_id"].to_numpy())
        results["rmse"] = rmse(predicted, held_out["rating"].to_numpy())
    else:
        results["rmse"] = None  # popularity / implicit models don't predict stars
    return results


def tune(model_class, train: pd.DataFrame, validation: pd.DataFrame) -> dict:
    """Grid search on the validation set, choosing by NDCG@10."""
    space = SEARCH_SPACES[model_class]
    names = list(space)
    best_params, best_value = {}, -1.0
    for values in itertools.product(*space.values()):
        params = dict(zip(names, values))
        value = ranking_scores(model_class(**params).fit(train), validation)[f"ndcg@{K}"]
        if value > best_value:
            best_params, best_value = params, value
    return best_params


def run(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    ratings = load_ratings(data_dir)
    train_and_validation, test = temporal_split(ratings, n_test_per_user=10)
    train, validation = temporal_split(train_and_validation, n_test_per_user=10)

    rows = []
    for model_class in SEARCH_SPACES:
        start = time.perf_counter()
        params = tune(model_class, train, validation)
        model = model_class(**params).fit(train_and_validation)
        results = score(model, test)
        results["model"] = model_class.name
        results["settings"] = ", ".join(f"{k}={v}" for k, v in params.items()) or "-"
        results["seconds (tuning + training)"] = round(time.perf_counter() - start)
        rows.append(results)
        print(f"{model_class.name}: {results}")
    columns = ["model", f"precision@{K}", f"recall@{K}", f"ndcg@{K}", "rmse", "settings",
               "seconds (tuning + training)"]
    return pd.DataFrame(rows)[columns]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path("results/results.md"))
    args = parser.parse_args()
    table = run(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table["rmse"] = table["rmse"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.4f}")
    markdown = table.to_markdown(index=False, floatfmt=".4f")
    args.output.write_text(markdown + "\n")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
