from pathlib import Path

import pandas as pd
import pytest

from recommender import config, data

# --- loading ---


def test_missing_data_says_where_to_get_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    with pytest.raises(SystemExit, match="ml-latest-small.zip"):
        data.load_ratings()


def test_movies_outside_the_catalogue_are_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "MIN_RATINGS", 2)
    (tmp_path / "ratings.csv").write_text("userId,movieId,rating\n1,7,4.0\n2,7,3.0\n1,8,5.0\n")
    (tmp_path / "movies.csv").write_text("movieId,title,genres\n7,Kept,Drama\n8,Dropped,Drama\n")
    assert data.load_movies()["title"].tolist() == ["Kept"]


# --- catalogue filter ---


def test_movies_under_the_minimum_are_dropped() -> None:
    enough = [(user, 1, 3.0) for user in range(config.MIN_RATINGS)]
    too_few = [(user, 2, 5.0) for user in range(config.MIN_RATINGS - 1)]
    ratings = pd.DataFrame(enough + too_few, columns=["userId", "movieId", "rating"])
    kept = data.keep_catalogue(ratings)
    assert set(kept["movieId"]) == {1}
    assert len(kept) == config.MIN_RATINGS


# --- liked ---


def test_rating_of_four_counts_as_liked() -> None:
    ratings = pd.DataFrame({"rating": [3.5, 4.0, 5.0]})
    assert data.add_liked(ratings)["liked"].tolist() == [False, True, True]
