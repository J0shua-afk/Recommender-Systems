"""Load, filter and split the MovieLens data."""

import sys

import pandas as pd

from recommender import config


def read_table(name: str) -> pd.DataFrame:
    path = config.DATA_DIR / name
    if not path.is_file():
        sys.exit(
            f"Can't find {path}\n"
            "Download https://files.grouplens.org/datasets/movielens/ml-latest-small.zip\n"
            "and unzip it into the data folder."
        )
    return pd.read_csv(path)


def keep_catalogue(ratings: pd.DataFrame) -> pd.DataFrame:
    counts = ratings["movieId"].value_counts()
    catalogue = counts[counts >= config.MIN_RATINGS].index
    return ratings[ratings["movieId"].isin(catalogue)]


def add_liked(ratings: pd.DataFrame) -> pd.DataFrame:
    return ratings.assign(liked=ratings["rating"] >= config.LIKE_THRESHOLD)


def load_ratings() -> pd.DataFrame:
    """Ratings of catalogue movies, with a liked column."""
    return add_liked(keep_catalogue(read_table("ratings.csv")))


def load_movies() -> pd.DataFrame:
    """Titles and genres of the catalogue movies."""
    movies = read_table("movies.csv")
    return movies[movies["movieId"].isin(load_ratings()["movieId"])]


def split_by_user(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train and test, hiding a random share of each user's ratings."""
    test = ratings.groupby("userId").sample(frac=config.TEST_FRACTION, random_state=config.SEED)
    # sample keeps the row labels, so whatever is left over is train
    return ratings.drop(test.index), test
