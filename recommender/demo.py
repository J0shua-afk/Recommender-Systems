"""Terminal demo: name some movies you like, get three top-10 lists."""

import sys

import pandas as pd

from recommender.collaborative import collaborative_scores, item_similarity
from recommender.content import content_scores, genre_matrix
from recommender.data import load_movies, load_ratings
from recommender.recommend import popularity_scores, top_n


def find_movie(query: str, movies: pd.DataFrame, ratings: pd.DataFrame) -> int | None:
    """ID of the most-rated movie with the query in its title."""
    # MovieLens writes "Matrix, The (1999)"
    text = query.lower().removeprefix("the ")
    # regex off, or the brackets in "heat (1995)" wouldn't match
    matches = movies[movies["title"].str.lower().str.contains(text, regex=False)]
    if matches.empty:
        return None
    counts = ratings[ratings["movieId"].isin(matches["movieId"])]["movieId"].value_counts()
    return int(counts.idxmax())


def print_list(heading: str, movie_ids: list[int], movies: pd.DataFrame) -> None:
    print(f"\n{heading}")
    by_id = movies.set_index("movieId")
    for rank, movie_id in enumerate(movie_ids, start=1):
        genres = by_id.loc[movie_id, "genres"].replace("|", ", ")
        print(f"{rank:2}. {by_id.loc[movie_id, 'title']}  [{genres}]")


def main() -> None:
    ratings = load_ratings()
    movies = load_movies()

    picked = []
    for query in sys.argv[1:]:
        movie_id = find_movie(query, movies, ratings)
        if movie_id is None:
            print(f"{query}: no match, skipped")
            continue
        print(f"{query}: {movies.set_index('movieId').loc[movie_id, 'title']}")
        # the same movie twice would count double
        if movie_id not in picked:
            picked.append(movie_id)
    if not picked:
        sys.exit('Name at least one movie, like this: python -m recommender.demo "toy story"')

    # nothing is being measured here, so the models get all the ratings
    popularity = popularity_scores(ratings, movies["movieId"])
    content = content_scores(picked, genre_matrix(movies))
    collaborative = collaborative_scores(picked, item_similarity(ratings, movies["movieId"]))
    print_list("Popular with everyone", top_n(popularity, popularity, picked), movies)
    print_list("Similar genres (content-based)", top_n(content, popularity, picked), movies)
    print_list(
        "Liked by the same people (item-based CF)", top_n(collaborative, popularity, picked), movies
    )


if __name__ == "__main__":
    main()
