# Movie Recommender

Name a few movies you like and this suggests ten more, in three different ways. We built it for our
AII501 group project on recommender systems. It uses the MovieLens "latest small" dataset and compares a
popularity baseline, a content-based recommender (genres) and item-based collaborative filtering, scored
with precision@10 and recall@10. It's kept simple on purpose: plain Python and pandas, no GPU, and it
runs on a laptop.

## What it does

- **Three recommenders.** Popularity suggests the movies the most people liked. Content-based suggests
  movies with the same genres as the ones you liked. Item-based collaborative filtering suggests movies
  that the people who liked yours also liked.
- **A fair comparison.** It hides a random 20% of each person's ratings, asks each recommender for 10
  movies based on the rest, and counts how many of the hidden movies they liked show up.
- **A terminal demo.** Type in a few titles and get three top-10 lists back.

## Project structure

```
recommender/
  config.py             every setting in one place
  data.py               loads, filters and splits the ratings
  recommend.py          popularity baseline and the top-10 ranking
  content.py            content-based recommender
  collaborative.py      item-based collaborative filtering
  evaluate.py           precision@10 and recall@10, saves the table and chart
  demo.py               the terminal demo
tests/
  conftest.py           tiny hand-made tables the tests share
  test_smoke.py         checks the install and the settings
  test_data.py          tests for data.py
  test_recommend.py     tests for recommend.py
  test_content.py       tests for content.py
  test_collaborative.py tests for collaborative.py
  test_evaluate.py      tests for evaluate.py
  test_demo.py          tests for demo.py
results/
  metrics.csv           the results table
  precision_recall.png  the results chart
data/                   not in the repo, you add the dataset here (step 3)
pyproject.toml          dependencies and tool settings
```

## Technologies

| Piece | Used for |
| --- | --- |
| Python 3.13 | everything |
| pandas | reading the CSV files and all the tables |
| scikit-learn | cosine similarity, for both content-based and item-based CF |
| matplotlib | the results chart |
| numpy | the arrays underneath pandas and scikit-learn |
| pytest | the tests |
| ruff | linting and formatting |

## Setup

These commands are for Windows. On macOS or Linux, use `python3.13 -m venv .venv` in step 2 and
`.venv/bin/python` wherever you see `.venv\Scripts\python`.

1. Clone the repo.

   ```
   git clone https://github.com/J0shua-afk/Recommender-Systems.git
   cd Recommender-Systems
   ```

2. Make a virtual environment and install the project.

   ```
   py -3.13 -m venv .venv
   .venv\Scripts\python -m pip install -e ".[dev]"
   ```

3. Get the data. It isn't in the repo, so download
   [ml-latest-small.zip](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) from
   GroupLens and unzip it into a folder called `data` at the top of the repo. You should end up with
   `data/ml-latest-small/ratings.csv` and `data/ml-latest-small/movies.csv`. To check:

   ```
   .venv\Scripts\python -m recommender.data
   ```

   The first line should say 100,836 ratings, 610 users and 9,742 movies. If your numbers are
   different, you have an older copy of the dataset, so download it again.

4. Run the evaluation. It prints the results table and saves it, with the chart, in `results/`.

   ```
   .venv\Scripts\python -m recommender.evaluate
   ```

5. Try the demo. Give it a few movies you like, each one in quotes:

   ```
   .venv\Scripts\python -m recommender.demo "toy story" "lion king" "aladdin"
   ```

   Capital letters don't matter, and "the matrix" finds "Matrix, The (1999)". If a title matches more
   than one movie, it picks the one with the most ratings and tells you which one it picked.

## Assumptions and design decisions

- **Liked means a rating of 4.0 or more.** The models only see liked or not liked, so a 5 counts the
  same as a 4. Lower ratings don't teach the models anything; they just stop a movie you've already
  rated from being recommended again.
- **Only movies with at least 10 ratings.** With fewer, the similarities are mostly noise. That leaves
  2,269 of the 9,742 movies. The count happens before the split, so test ratings help decide which
  movies are in. It's a small leak, and it's the same for all three models.
- **A random split for each person.** 20% of each person's ratings go to the test set (seed 42). It's
  random, not by date, which is simpler but less realistic.
- **Nothing was tuned.** Every setting in `config.py` was picked before the first evaluation.
- **No likes means popular movies.** If content-based or item-based CF has nothing to go on, every movie
  scores 0 and the list falls back to popularity order.
- **The demo uses all the ratings.** It isn't measuring anything, so there's no need to hide any.

## Results

Averaged over the 601 users who liked at least one of their hidden movies (`results/metrics.csv`):

| Model | Precision@10 | Recall@10 |
| --- | --- | --- |
| Popularity | 0.1208 | 0.1052 |
| Content-based | 0.0280 | 0.0226 |
| Item-based CF | 0.1789 | 0.1832 |

![Precision@10 and recall@10 for the three recommenders](results/precision_recall.png)

Item-based CF comes out on top. Out of 10 recommendations it gets about 1.8 right, against about 1.2
for popularity. Content-based comes last, because genres alone say what kind of movie something is,
not whether people liked it. The numbers look low because a recommendation only counts as a hit if the
person rated that movie, so they're for comparing the three models with each other, not for judging
any one of them on its own.

## Testing

```
.venv\Scripts\python -m pytest
```

The tests use tiny hand-made tables instead of the real dataset, so they pass on a fresh clone without
the `data` folder. To lint and format:

```
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format .
```

## References

- Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM
  Transactions on Interactive Intelligent Systems, 5*(4), Article 19.
  https://doi.org/10.1145/2827872
- Pazzani, M. J., & Billsus, D. (2007). Content-based recommendation systems. In P. Brusilovsky,
  A. Kobsa, & W. Nejdl (Eds.), *The adaptive web* (pp. 325–341). Springer.
  https://doi.org/10.1007/978-3-540-72079-9_10
- Sarwar, B., Karypis, G., Konstan, J. A., & Riedl, J. (2001). Item-based collaborative filtering
  recommendation algorithms. In *Proceedings of the 10th International Conference on World Wide Web*
  (pp. 285–295). ACM. https://doi.org/10.1145/371920.372071
