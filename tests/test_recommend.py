import pandas as pd

from recommender import config
from recommender.recommend import popularity_scores, top_n


def by_movie(values: list[float]) -> pd.Series:
    ids = pd.RangeIndex(1, len(values) + 1, name="movieId")
    return pd.Series(values, index=ids)


# --- popularity ---


def test_popularity_counts_likes_only(train: pd.DataFrame, movies: pd.DataFrame) -> None:
    scores = popularity_scores(train, movies["movieId"])
    assert scores.to_dict() == {1: 3, 2: 3, 3: 4, 4: 0, 5: 0}


# --- top n ---


def test_excluded_movies_are_never_returned() -> None:
    scores = by_movie([9.0, 8.0, 7.0])
    assert top_n(scores, scores, exclude=[1]) == [2, 3]


def test_only_the_best_n_movies_are_returned() -> None:
    scores = by_movie(list(range(config.TOP_N + 5)))
    best = top_n(scores, scores, exclude=[])
    assert best == list(range(config.TOP_N + 5, 5, -1))


def test_ties_go_to_the_more_popular_movie() -> None:
    scores = by_movie([0.5, 0.5, 0.9])
    popularity = by_movie([10, 20, 1])
    assert top_n(scores, popularity, exclude=[]) == [3, 2, 1]


def test_tiny_decimal_errors_still_count_as_ties() -> None:
    # 0.1 + 0.2 comes out as 0.30000000000000004
    scores = by_movie([0.1 + 0.2, 0.3])
    popularity = by_movie([10, 20])
    assert top_n(scores, popularity, exclude=[]) == [2, 1]


def test_full_ties_go_to_the_lower_movie_id() -> None:
    scores = by_movie([0.5, 0.5, 0.5]).loc[[3, 1, 2]]
    assert top_n(scores, scores, exclude=[]) == [1, 2, 3]
