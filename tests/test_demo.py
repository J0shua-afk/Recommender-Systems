import sys

import pandas as pd
import pytest

from recommender import demo
from recommender.demo import find_movie


@pytest.fixture
def titles() -> pd.DataFrame:
    rows = [(1, "Matrix Reloaded, The (2003)"), (2, "Matrix, The (1999)"), (3, "Heat (1995)")]
    return pd.DataFrame(rows, columns=["movieId", "title"])


@pytest.fixture
def ratings() -> pd.DataFrame:
    # movie 2 has the most ratings of the two Matrix movies, but isn't listed first
    return pd.DataFrame({"movieId": [1, 2, 2, 2, 3, 3, 3, 3]})


# --- finding a movie ---


def test_case_does_not_matter(titles: pd.DataFrame, ratings: pd.DataFrame) -> None:
    assert find_movie("HeAt", titles, ratings) == 3


def test_leading_the_is_ignored(titles: pd.DataFrame, ratings: pd.DataFrame) -> None:
    assert find_movie("The Matrix", titles, ratings) == 2


def test_most_rated_match_wins(titles: pd.DataFrame, ratings: pd.DataFrame) -> None:
    assert find_movie("matrix", titles, ratings) == 2


def test_year_in_brackets_can_be_typed(titles: pd.DataFrame, ratings: pd.DataFrame) -> None:
    assert find_movie("heat (1995)", titles, ratings) == 3


def test_no_match_gives_none(titles: pd.DataFrame, ratings: pd.DataFrame) -> None:
    assert find_movie("toy story", titles, ratings) is None


# --- the whole demo ---


def test_unknown_titles_are_skipped_and_picks_are_not_recommended(
    train: pd.DataFrame,
    movies: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(demo, "load_ratings", lambda: train)
    monkeypatch.setattr(demo, "load_movies", lambda: movies)
    monkeypatch.setattr(sys, "argv", ["demo", "no such movie", "comedy a"])
    demo.main()
    output = capsys.readouterr().out
    assert "no such movie: no match" in output
    # once where it says what was matched, never in the three lists
    assert output.count("Comedy A") == 1
    assert output.count("Comedy B") == 3


def test_no_matches_at_all_stops_with_a_message(
    train: pd.DataFrame, movies: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(demo, "load_ratings", lambda: train)
    monkeypatch.setattr(demo, "load_movies", lambda: movies)
    monkeypatch.setattr(sys, "argv", ["demo", "no such movie"])
    with pytest.raises(SystemExit, match="at least one movie"):
        demo.main()
