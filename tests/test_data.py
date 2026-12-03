from pathlib import Path

import pandas as pd
import pytest

from recommender import config, data


@pytest.fixture
def ratings() -> pd.DataFrame:
    # different sizes on purpose, so a split that ignores users gets caught
    sizes = {1: 5, 2: 10, 3: 40}
    rows = [(user, movie, 4.0) for user, size in sizes.items() for movie in range(size)]
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating"])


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


# --- split ---


def test_no_rating_is_in_both_train_and_test(ratings: pd.DataFrame) -> None:
    train, test = data.split_by_user(ratings)
    assert set(train.index).isdisjoint(test.index)


def test_train_and_test_together_hold_every_rating(ratings: pd.DataFrame) -> None:
    train, test = data.split_by_user(ratings)
    assert pd.concat([train, test]).sort_index().equals(ratings)


def test_every_user_gets_a_fifth_of_their_ratings_in_test(ratings: pd.DataFrame) -> None:
    _, test = data.split_by_user(ratings)
    assert test["userId"].value_counts().to_dict() == {1: 1, 2: 2, 3: 8}


def test_same_seed_gives_the_same_split(ratings: pd.DataFrame) -> None:
    first_train, first_test = data.split_by_user(ratings)
    second_train, second_test = data.split_by_user(ratings)
    assert first_train.equals(second_train)
    assert first_test.equals(second_test)
