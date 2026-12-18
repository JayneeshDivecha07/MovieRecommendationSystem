# Movie recommender

A movie recommendation system built from scratch in Python and NumPy on the
[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) dataset
(100,000 ratings from 943 users on 1,682 films). It compares four
recommendation approaches under a fair, time-based evaluation and serves the
best one through a REST API.

**Main result:** a model trained on *which films people chose to watch*
(implicit-feedback matrix factorisation) recommends films users go on to like
**62% more often than a popularity baseline** (precision@10 of 0.090 vs 0.055),
while the models trained to predict *star ratings* do worse than that
baseline at recommending.

## Results

Each user's 10 most recent ratings are held out as the test set. A
recommendation counts as a hit if the user later rated that film 4 or 5 stars.
Settings for each model were chosen on a separate validation split, so the
test set was only used once.

| Model | Precision@10 | Recall@10 | NDCG@10 | RMSE (stars) | Chosen settings |
|:--|--:|--:|--:|--:|:--|
| Popularity (baseline) | 0.0553 | 0.0951 | 0.0811 | n/a | - |
| Item-based collaborative filtering | 0.0204 | 0.0329 | 0.0276 | 1.0206 | k=20, shrinkage=10 |
| Matrix factorisation (explicit ALS) | 0.0320 | 0.0513 | 0.0455 | 1.0081 | 20 factors, reg=15 |
| **Matrix factorisation (implicit ALS)** | **0.0896** | **0.1579** | **0.1355** | n/a | 64 factors, reg=10, alpha=1 |

Reproduce with `python -m recommender.evaluate` (about a minute on a laptop).
The raw output is in [results/results.md](results/results.md).

**What this shows.** Predicting star ratings and choosing what to recommend
are different problems. The explicit models are trained only on films a user
has already rated, so they learn "given that you watched it, how much did you
like it?". When asked to rank *every* unseen film they push up obscure films
that a few people rated highly. The implicit model is trained on the whole
user-by-film grid (watched or not), which is the question a recommender
actually has to answer.

## How it works

| File | What it does |
|:--|:--|
| `src/recommender/data.py` | Loads MovieLens and makes the time-based train/test split |
| `src/recommender/metrics.py` | RMSE, precision@k, recall@k, NDCG@k |
| `src/recommender/models/base.py` | Shared interface (`fit`, `recommend`) and the user/film bias baseline |
| `src/recommender/models/popularity.py` | Most-rated films the user hasn't seen |
| `src/recommender/models/item_knn.py` | Item-based collaborative filtering with shrunk cosine similarity |
| `src/recommender/models/als.py` | Matrix factorisation of ratings, trained with alternating least squares |
| `src/recommender/models/implicit_als.py` | Implicit-feedback matrix factorisation (Hu, Koren & Volinsky, 2008) |
| `src/recommender/evaluate.py` | Grid search on validation, final scores on test |
| `src/recommender/api.py` | FastAPI service |

All four models are written by hand with NumPy rather than taken from a
recommender library. [WALKTHROUGH.md](WALKTHROUGH.md) explains each one step
by step.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e .
python scripts/download_data.py        # MovieLens can't be redistributed, so it isn't in the repo
pytest                                 # 36 tests, no dataset needed
python -m recommender.evaluate         # reproduce the results table
uvicorn recommender.api:create_app --factory
```

Then open http://127.0.0.1:8000/docs for interactive API docs.

| Endpoint | Returns |
|:--|:--|
| `GET /users/{id}/recommendations?k=10` | Top-k films for a user, excluding ones they've rated |
| `GET /users/{id}/history` | The user's highest-rated films, to sanity-check recommendations |
| `GET /movies/{id}/similar?k=10` | Films with the most similar learned vectors |
| `GET /movies/search?q=star wars` | Find a film's id by title |
| `GET /health` | Status and dataset size |

Example: `/movies/50/similar?k=4` (Star Wars) returns Return of the Jedi,
Toy Story, The Godfather and The Empire Strikes Back.

A `Dockerfile` is included (`docker build -t recommender . && docker run -p 8000:8000 recommender`). CI builds the image and queries the running API on every change.

## Testing

`pytest` runs 36 tests on every push through GitHub Actions. They don't need
the real dataset: the model tests use a tiny dataset with two groups of users
with opposite tastes, where each user skipped one film their group loves, so
the correct recommendation is known in advance.

## Limitations and next steps

- MovieLens 100K is small and dates from the 1990s; results on larger data may differ.
- The API trains the model at start-up. A production version would train
  offline and load saved vectors.
- New users with no ratings get an error rather than popular films (the
  "cold start" problem). A fallback to the popularity model would fix this.
- The implicit model sees *that* a film was rated, not *how* it was rated,
  so a film someone hated still counts as a signal of interest.
