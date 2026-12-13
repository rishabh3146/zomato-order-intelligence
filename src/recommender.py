import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity


def calculate_sparsity(interactions):
    """Calculate user-item rating matrix sparsity."""

    n_users = interactions["user_id"].nunique()
    n_items = interactions["restaurant_id"].nunique()

    return 1 - len(interactions) / (n_users * n_items)


def split_ratings(interactions):
    """Create a reproducible 80/20 rating-level split."""

    train, test = train_test_split(
        interactions,
        test_size=0.20,
        random_state=42,
        shuffle=True,
    )

    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def build_rating_matrix(ratings):
    """Construct a user-restaurant rating matrix."""

    matrix = ratings.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating",
    )

    return matrix.sort_index().sort_index(axis=1)


def mean_center_ratings(matrix):
    """Subtract each user's observed mean rating."""

    user_means = matrix.mean(axis=1)

    centered = matrix.sub(
        user_means,
        axis=0,
    ).fillna(0.0)

    return centered, user_means


def calculate_item_similarity(centered):
    """Compute cosine similarity between restaurant columns."""

    similarities = cosine_similarity(
        centered.to_numpy().T
    )

    return pd.DataFrame(
        similarities,
        index=centered.columns,
        columns=centered.columns,
    )

def fit_recommender(ratings):
    """Construct all fitted recommender components."""

    matrix = build_rating_matrix(ratings)

    centered, user_means = mean_center_ratings(matrix)

    similarity = calculate_item_similarity(centered)

    return {
        "matrix": matrix,
        "user_means": user_means,
        "similarity": similarity,
        "global_mean": float(ratings["rating"].mean()),
    }


def select_neighbours(user_id, restaurant_id, model):
    """Select up to 10 positively similar rated restaurants."""

    matrix = model["matrix"]
    similarity = model["similarity"]

    if (
        user_id not in matrix.index
        or restaurant_id not in similarity.index
    ):
        return pd.Series(dtype=float)

    rated = matrix.loc[user_id].dropna()

    # Exclude the target restaurant itself.
    rated = rated.drop(
        restaurant_id,
        errors="ignore",
    )

    scores = similarity.loc[
        restaurant_id,
        rated.index,
    ]

    positive = scores[scores > 0]

    return (
        positive.sort_index()
        .sort_values(
            ascending=False,
            kind="stable",
        )
        .head(10)
    )


def predict_rating(user_id, restaurant_id, model):
    """Predict a rating using item-based collaborative filtering."""

    user_means = model["user_means"]

    if user_id not in user_means.index:
        return model["global_mean"]

    user_mean = float(user_means.loc[user_id])

    neighbours = select_neighbours(
        user_id,
        restaurant_id,
        model,
    )

    if neighbours.empty:
        return user_mean

    ratings = model["matrix"].loc[
        user_id,
        neighbours.index,
    ]

    deviations = ratings - user_mean

    numerator = (neighbours * deviations).sum()
    denominator = neighbours.abs().sum()

    return float(
        user_mean + numerator / denominator
    )

def recommend_restaurants(user_id, model, top_k=5):
    """Rank previously unrated restaurants."""

    matrix = model["matrix"]

    if user_id in matrix.index:
        rated_items = set(
            matrix.loc[user_id].dropna().index
        )
    else:
        rated_items = set()

    candidates = [
        restaurant_id
        for restaurant_id in matrix.columns
        if restaurant_id not in rated_items
    ]

    predictions = [
        {
            "restaurant_id": restaurant_id,
            "predicted_rating": round(
                predict_rating(
                    user_id,
                    restaurant_id,
                    model,
                ),
                6,
            ),
        }
        for restaurant_id in candidates
    ]

    recommendations = pd.DataFrame(
        predictions,
        columns=[
            "restaurant_id",
            "predicted_rating",
        ],
    )

    recommendations = recommendations.sort_values(
        by=["predicted_rating", "restaurant_id"],
        ascending=[False, True],
    )

    return recommendations.head(top_k).reset_index(
        drop=True
    )