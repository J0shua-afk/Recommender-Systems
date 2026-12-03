import pandas as pd
import pytest


@pytest.fixture
def movies() -> pd.DataFrame:
    rows = [
        (1, "Comedy A", "Comedy"),
        (2, "Comedy B", "Comedy"),
        (3, "Comedy C", "Comedy|Romance"),
        (4, "Horror", "Horror"),
        (5, "Unlabelled", "(no genres listed)"),
    ]
    return pd.DataFrame(rows, columns=["movieId", "title", "genres"])


@pytest.fixture
def train() -> pd.DataFrame:
    # users 1-3 like both 1 and 2. movie 3 has the most likes, but mostly from other people.
    # movie 4 is rated but never liked, and movie 5 isn't in train at all
    likes = [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2), (3, 3), (4, 3), (5, 3), (6, 3)]
    dislikes = [(user, 4) for user in range(1, 7)]
    rows = [(*pair, True) for pair in likes] + [(*pair, False) for pair in dislikes]
    return pd.DataFrame(rows, columns=["userId", "movieId", "liked"])
