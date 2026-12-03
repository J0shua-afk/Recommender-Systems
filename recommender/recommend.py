"""Popularity baseline, and picking the top N from any model's scores."""

import pandas as pd

from recommender import config


def popularity_scores(train: pd.DataFrame, movie_ids: pd.Series) -> pd.Series:
    """Number of likes each movie got in train."""
    likes = train[train["liked"]]["movieId"].value_counts()
    return likes.reindex(movie_ids, fill_value=0)


def top_n(scores: pd.Series, popularity: pd.Series, exclude: list[int]) -> list[int]:
    """The best-scoring movies, leaving out the excluded ones."""
    # rounded, or equal scores can differ in the 16th decimal and never count as ties
    table = pd.DataFrame({"score": scores.round(10), "popularity": popularity}).drop(index=exclude)
    # movieId last, so full ties still come out in the same order every run
    table = table.sort_values(["score", "popularity", "movieId"], ascending=[False, False, True])
    return table.index[: config.TOP_N].tolist()
