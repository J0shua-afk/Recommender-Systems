"""Compare the three recommenders on the hidden test ratings."""

import pandas as pd

from recommender import config
from recommender.collaborative import collaborative_scores, item_similarity
from recommender.content import content_scores, genre_matrix
from recommender.data import load_movies, load_ratings, split_by_user
from recommender.recommend import popularity_scores, top_n


def precision_at_n(recommended: list[int], liked: set[int]) -> float:
    """Share of the recommended movies that the user liked."""
    return len(liked.intersection(recommended)) / config.TOP_N


def recall_at_n(recommended: list[int], liked: set[int]) -> float:
    """Share of the movies the user liked that got recommended."""
    return len(liked.intersection(recommended)) / len(liked)


def evaluate_models(train: pd.DataFrame, test: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Average precision and recall per model, over users with a liked test movie."""
    popularity = popularity_scores(train, movies["movieId"])
    genres = genre_matrix(movies)
    similarity = item_similarity(train, movies["movieId"])

    rows = []
    test_likes = test[test["liked"]]
    # users with no liked test movies never show up here, so recall can't divide by zero
    for user, hidden in test_likes.groupby("userId")["movieId"]:
        rated = train[train["userId"] == user]
        liked_ids = rated[rated["liked"]]["movieId"].tolist()
        scores = {
            "Popularity": popularity,
            "Content-based": content_scores(liked_ids, genres),
            "Item-based CF": collaborative_scores(liked_ids, similarity),
        }
        for model, model_scores in scores.items():
            best = top_n(model_scores, popularity, exclude=rated["movieId"].tolist())
            rows.append((model, precision_at_n(best, set(hidden)), recall_at_n(best, set(hidden))))

    columns = ["model", f"precision@{config.TOP_N}", f"recall@{config.TOP_N}"]
    table = pd.DataFrame(rows, columns=columns).groupby("model", sort=False).mean()
    return table.assign(users=test_likes["userId"].nunique())


def save_chart(table: pd.DataFrame) -> None:
    # flipped, so the bars are grouped by metric with one colour per model
    ax = table.drop(columns="users").T.plot.bar(
        color=["#257de0", "#f47230", "#00b894"], edgecolor="white", rot=0, figsize=(7, 4)
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=2)
    ax.set_title(f"Average over {table['users'].iloc[0]} users (higher is better)")
    # room above the bars for the legend
    ax.margins(y=0.2)
    ax.legend(loc="upper center", ncols=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.savefig(config.RESULTS_DIR / "precision_recall.png", dpi=200, bbox_inches="tight")


def main() -> None:
    train, test = split_by_user(load_ratings())
    table = evaluate_models(train, test, load_movies())
    print(table.round(4).to_string())

    config.RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "metrics.csv", float_format="%.4f")
    save_chart(table)
    print(f"\nSaved the table and chart in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
