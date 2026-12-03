"""Item-based collaborative filtering: movies liked by the same people."""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def item_similarity(train: pd.DataFrame, movie_ids: pd.Series) -> pd.DataFrame:
    """Similarity between every pair of movies, based on who liked them."""
    liked = train[train["liked"]]
    likes = pd.crosstab(liked["userId"], liked["movieId"])
    # movies nobody liked still need a column, so every model scores the same catalogue
    likes = likes.reindex(columns=movie_ids, fill_value=0)
    # flipped, because cosine_similarity compares rows
    return pd.DataFrame(cosine_similarity(likes.T), index=likes.columns, columns=likes.columns)


def collaborative_scores(liked_ids: list[int], similarity: pd.DataFrame) -> pd.Series:
    """Each movie's total similarity to the liked movies."""
    return similarity[liked_ids].sum(axis=1)
