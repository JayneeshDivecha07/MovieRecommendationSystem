# Walkthrough: how the movie recommender works

This is a guided tour of the code in the order to read it, with the
reasoning behind each decision and questions an interviewer is likely to ask.

## 1. The data and the split (`data.py`)

MovieLens 100K is a table of `(user_id, movie_id, rating, timestamp)`.
Every user has at least 20 ratings.

**Why split by time instead of randomly?** A random split lets the model
train on a rating made in 1998 and be tested on one made in 1997, which
leaks the future. `temporal_split` sorts each user's ratings by time and
holds out the last 10. That matches the real task: "given what you've
watched so far, what next?"

**Why three splits?** (`evaluate.py`) Each model has settings
(hyper-parameters) to choose. If they were chosen by looking at test scores,
the test score would be optimistic. So the last 10 ratings per user are
test, the 10 before that are validation, and settings are picked on
validation only.

## 2. Metrics (`metrics.py`)

- **RMSE**: the typical size of a star-rating error. 1.0 means "about one
  star off".
- **Precision@10**: of the 10 films recommended, how many did the user
  later rate 4+ stars?
- **Recall@10**: of the films the user later rated 4+, how many were in
  the top 10?
- **NDCG@10**: like precision, but a hit at position 1 counts more than a
  hit at position 10 (each hit is divided by log2(position + 1)).

## 3. The shared model interface (`models/base.py`)

Every model has `fit(ratings)` and `recommend(user_id, k)`. `fit` builds
maps between MovieLens ids and matrix positions (0..n-1), then calls the
model's own `_fit`. `recommend` asks the model for a score for every film,
sets films the user has already rated to minus infinity, and takes the top k.

`np.argpartition` finds the top k in O(n) time without sorting all 1,682
films; only those k are then sorted.

**The baseline predictor.** A rating is partly explained by simple
effects: the average rating (about 3.5), whether this user rates generously
(user bias), and whether this film is liked by everyone (film bias):

    baseline(u, i) = mu + b_u + b_i

The biases are *regularised*: `b_i = sum(residuals) / (reg + count)`.
With few ratings the denominator is dominated by `reg`, so the bias stays
near zero. A film with two 5-star ratings is not confidently "better than
average".

## 4. Popularity (`models/popularity.py`)

Score = number of ratings. Same list for everyone (minus films already
seen). Any personalised model must beat this to justify its complexity.

## 5. Item-based collaborative filtering (`models/item_knn.py`)

1. Build a user-by-film matrix of residuals (rating minus baseline), so
   the model learns "who liked this *more than expected*" rather than
   re-learning popularity.
2. Similarity between two films = cosine of the angle between their
   residual columns.
3. **Shrinkage:** multiply by `n_common / (n_common + shrinkage)`, where
   `n_common` is how many users rated both. Two films rated by the same
   two people can have cosine 1.0 by chance. Shrinkage discounts that.
4. To score film i for user u: take the k films u rated that are most
   similar to i, and average how much u over- or under-rated them,
   weighted by similarity.

## 6. Matrix factorisation with ALS (`models/als.py`)

Give every user a vector `p_u` and every film a vector `q_i` (20 numbers
each). Predict `baseline(u, i) + p_u · q_i`. The vectors are learned so
that predictions match the observed ratings. The dimensions often end up
meaning something (e.g. "action vs. drama"), but nobody tells the model what
they are.

**Why alternate?** Minimising the error over P and Q together is
non-convex. But if Q is fixed, each `p_u` is an ordinary ridge regression
with an exact solution:

    p_u = (F^T F + reg * I)^-1 F^T r

where F holds the vectors of the films u rated and r their residuals. So:
fix Q and solve every user; fix P and solve every film; repeat. Each step
can only lower the loss, which `test_als_training_loss_never_increases`
checks.

## 7. Implicit-feedback ALS (`models/implicit_als.py`)

**The key result of the project.** The explicit models predict stars well
(RMSE ~1.01) but recommend *worse than popularity*. Why? They are only
trained on films a user rated. They never learn that most users will never
watch an obscure 1950s film. So when ranking all unseen films, a film with
a high predicted rating but no chance of being watched can come top.

The implicit model treats the whole grid as 1 (rated) or 0 (not rated)
and learns `p_u · q_i ≈ 1 or 0`. Cells with a 1 are weighted by
`1 + alpha`: a 0 might just mean the user never came across the film, so
it gets less confidence.

**Making it fast.** Every user now has 1,682 "observations", not just
the films they rated. The trick:

    F^T C_u F = F^T F + alpha * F_rated^T F_rated

`F^T F` is the same for every user, so it is computed once per sweep. The
correction only uses that user's rated films. Each solve stays cheap.

**Trade-off:** it ignores the star value, so a film someone hated counts as
interest. `tests/test_api.py` shows this: films that one group rated 1-star
still look "similar" to that group's favourites.

## 8. The API (`api.py`)

`create_app` loads the data, trains the implicit model once with the
settings chosen in evaluation, and defines the endpoints. It is an *app
factory* (a function that builds the app) rather than a global, so tests can
build an app on a tiny dataset in a temporary folder. FastAPI validates query
parameters (e.g. `k` must be 1-100, else HTTP 422) and generates the `/docs`
page from the type hints.

## 9. Tests (`tests/`)

The model tests use a synthetic dataset where the right answer is known:
two groups with opposite tastes, and each user skipped exactly one film that
their group loves. Every personalised model must recommend that film first.
They also check that already-rated films are never recommended, that
predictions stay within 1-5 stars and that ALS loss never goes up.

## Likely interview questions

- *Why did popularity beat two of your models?* See section 7: the explicit
  models are solving rating prediction, not ranking.
- *How would you handle a brand-new user?* Fall back to popularity, or ask
  for a few ratings and fold them in: with Q fixed, solving for the new
  user's `p_u` is one ridge regression, so there is no need to retrain.
- *How would this scale to millions of users?* ALS parallelises well (each
  user's solve is independent; this is how Spark MLlib does it). Serving
  would precompute vectors and use approximate nearest-neighbour search
  instead of scoring every film.
- *What is the time complexity of one ALS sweep?* For each user,
  building `F^T F` costs O(n_u · f²) and the solve O(f³), so a sweep is
  O(N · f² + (U + I) · f³), with N ratings and f factors.
- *How would you evaluate this in production?* Offline metrics like these
  first, then an A/B test on click-through or watch time.
