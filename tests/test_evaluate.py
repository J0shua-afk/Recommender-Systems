import pandas as pd
import pytest

from recommender import config
from recommender.evaluate import evaluate_models, precision_at_n, recall_at_n


def make_test(rows: list[tuple[int, int, bool]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["userId", "movieId", "liked"])


# --- metrics ---


def test_precision_and_recall_match_a_hand_calculation() -> None:
    recommended = list(range(1, 11))
    # 2 hits (movies 3 and 7) out of 10 recommended and 5 liked
    liked = {3, 7, 20, 30, 40}
    assert precision_at_n(recommended, liked) == pytest.approx(0.2)
    assert recall_at_n(recommended, liked) == pytest.approx(0.4)


def test_no_hits_scores_zero() -> None:
    assert precision_at_n([1, 2, 3], {4}) == 0
    assert recall_at_n([1, 2, 3], {4}) == 0


# --- evaluation ---


def test_results_are_averaged_over_users(
    train: pd.DataFrame, movies: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "TOP_N", 2)
    # user 1 rated 1, 2 and 4 in train, so they get 3 and 5: 2 hits of 2, precision 1, recall 1
    # user 4 rated 3 and 4 in train, so they get 1 and 2: 1 hit of 2, precision 0.5, recall 1
    test = make_test([(1, 3, True), (1, 5, True), (4, 2, True)])
    popularity = evaluate_models(train, test, movies).loc["Popularity"]
    assert popularity["precision@2"] == pytest.approx(0.75)
    assert popularity["recall@2"] == pytest.approx(1)


def test_every_model_is_evaluated(train: pd.DataFrame, movies: pd.DataFrame) -> None:
    table = evaluate_models(train, make_test([(1, 3, True)]), movies)
    assert table.index.tolist() == ["Popularity", "Content-based", "Item-based CF"]


def test_user_with_no_liked_test_movies_is_skipped(
    train: pd.DataFrame, movies: pd.DataFrame
) -> None:
    only_user_1 = evaluate_models(train, make_test([(1, 3, True)]), movies)
    with_user_4 = evaluate_models(train, make_test([(1, 3, True), (4, 2, False)]), movies)
    assert (with_user_4["users"] == 1).all()
    assert with_user_4.equals(only_user_1)
