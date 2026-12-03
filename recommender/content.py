"""Content-based recommender: movies with genres like the ones you liked."""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def genre_matrix(movies: pd.DataFrame) -> pd.DataFrame:
    """One row per movie, one column per genre, 1 where the movie has it."""
    genres = movies.set_index("movieId")["genres"].str.get_dummies(sep="|")
    # it's a placeholder, not a genre movies can share
    return genres.drop(columns="(no genres listed)", errors="ignore")


def content_scores(liked_ids: list[int], genres: pd.DataFrame) -> pd.Series:
    """How closely each movie's genres match the genres of the liked movies."""
    profile = genres.loc[liked_ids].sum()
    similarity = cosine_similarity(genres, profile.to_frame().T)
    return pd.Series(similarity[:, 0], index=genres.index)
