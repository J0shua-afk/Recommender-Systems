import pandas as pd
import pytest

from recommender.content import content_scores, genre_matrix


def test_no_genres_listed_is_not_a_genre(movies: pd.DataFrame) -> None:
    assert genre_matrix(movies).columns.tolist() == ["Comedy", "Horror", "Romance"]


def test_liking_comedies_ranks_the_other_comedy_above_horror(movies: pd.DataFrame) -> None:
    scores = content_scores([1, 2], genre_matrix(movies))
    assert scores[3] == pytest.approx(0.7071, abs=1e-4)
    assert scores[4] == 0


def test_genres_liked_more_often_count_for_more(movies: pd.DataFrame) -> None:
    scores = content_scores([1, 2, 4], genre_matrix(movies))
    assert scores[1] > scores[4] > 0


def test_movie_without_genres_scores_zero(movies: pd.DataFrame) -> None:
    assert content_scores([1, 4], genre_matrix(movies))[5] == 0


def test_no_liked_movies_gives_all_zeros(movies: pd.DataFrame) -> None:
    scores = content_scores([], genre_matrix(movies))
    assert scores.to_dict() == {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
