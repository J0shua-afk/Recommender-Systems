import pandas as pd
import pytest

from recommender.collaborative import collaborative_scores, item_similarity
from recommender.recommend import popularity_scores, top_n


def test_movies_liked_by_the_same_people_rank_first(
    train: pd.DataFrame, movies: pd.DataFrame
) -> None:
    scores = collaborative_scores([1], item_similarity(train, movies["movieId"]))
    popularity = popularity_scores(train, movies["movieId"])
    # movie 3 is more popular, but movie 2 shares all its fans with movie 1
    assert top_n(scores, popularity, exclude=[1])[0] == 2


def test_similarity_matches_a_hand_calculation(train: pd.DataFrame, movies: pd.DataFrame) -> None:
    similarity = item_similarity(train, movies["movieId"])
    assert similarity.loc[1, 2] == pytest.approx(1)
    # 1 shared fan, 3 and 4 likes: 1 / sqrt(3 * 4)
    assert similarity.loc[1, 3] == pytest.approx(0.2887, abs=1e-4)


def test_score_adds_up_over_the_liked_movies(train: pd.DataFrame, movies: pd.DataFrame) -> None:
    scores = collaborative_scores([1, 2], item_similarity(train, movies["movieId"]))
    assert scores[3] == pytest.approx(2 * 0.2887, abs=1e-4)


def test_movie_nobody_liked_has_similarity_zero(train: pd.DataFrame, movies: pd.DataFrame) -> None:
    similarity = item_similarity(train, movies["movieId"])
    assert (similarity[[4, 5]] == 0).all(axis=None)


def test_no_liked_movies_falls_back_to_popularity(
    train: pd.DataFrame, movies: pd.DataFrame
) -> None:
    scores = collaborative_scores([], item_similarity(train, movies["movieId"]))
    popularity = popularity_scores(train, movies["movieId"])
    assert (scores == 0).all()
    assert top_n(scores, popularity, exclude=[]) == [3, 1, 2, 4, 5]
