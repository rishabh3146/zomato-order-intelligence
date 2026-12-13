import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from src.recommender import (
    calculate_sparsity,
    split_ratings,
    build_rating_matrix,
    mean_center_ratings,
    calculate_item_similarity,
    fit_recommender,
    select_neighbours,
    predict_rating,
    recommend_restaurants,
)
from pathlib import Path

from src.reporting import (
    markdown_table,
    update_report_section,
)

def verify_prediction_logic():
    """Verify prediction, neighbour ordering and fallbacks."""

    matrix = pd.DataFrame(
        [[5.0, 2.0, 4.0, np.nan]],
        index=[1],
        columns=[10, 20, 30, 40],
    )

    similarity = pd.DataFrame(
        np.eye(4),
        index=matrix.columns,
        columns=matrix.columns,
    )

    similarity.loc[40, [10, 20, 30]] = [
        0.8, 0.4, 0.2
    ]

    model = {
        "matrix": matrix,
        "user_means": matrix.mean(axis=1),
        "similarity": similarity,
        "global_mean": 2.5,
    }

    mean = 11 / 3

    expected = mean + (
        0.8 * (5 - mean)
        + 0.4 * (2 - mean)
        + 0.2 * (4 - mean)
    ) / 1.4

    assert np.isclose(
        predict_rating(1, 40, model),
        expected,
    )

    assert select_neighbours(
        1, 40, model
    ).index.tolist() == [10, 20, 30]

    # Equal similarities must favour smaller IDs.
    similarity.loc[40, [10, 20, 30]] = [
        0.5, 0.5, -0.2
    ]

    assert select_neighbours(
        1, 40, model
    ).index.tolist() == [10, 20]

    # No positive neighbours: user-mean fallback.
    similarity.loc[40, [10, 20, 30]] = -0.1

    assert np.isclose(
        predict_rating(1, 40, model),
        mean,
    )

    # Unknown user: global-mean fallback.
    assert predict_rating(999, 40, model) == 2.5

    # Verify the maximum 10-neighbour rule.
    items = list(range(1, 14))

    cap_matrix = pd.DataFrame(
        [[3.0] * 12 + [np.nan]],
        index=[1],
        columns=items,
    )

    cap_similarity = pd.DataFrame(
        np.eye(13),
        index=items,
        columns=items,
    )

    cap_similarity.loc[13, items[:12]] = 0.5

    cap_model = {
        "matrix": cap_matrix,
        "user_means": cap_matrix.mean(axis=1),
        "similarity": cap_similarity,
        "global_mean": 3.0,
    }

    selected = select_neighbours(
        1, 13, cap_model
    )

    assert len(selected) == 10

    assert selected.index.tolist() == list(
        range(1, 11)
    )

    print("Maximum 10-neighbour check: PASSED")

    print("Prediction and fallback unit checks: PASSED")

def generate_recommender_report(
    interactions,
    train,
    test,
    sparsity,
    evaluation,
    improvement,
    final_recommendations,
    global_fallbacks,
    user_mean_fallbacks,
    weighted_predictions,
):
    """Document collaborative filtering results."""

    report_path = Path(
        "reports/partC_customer_intelligence.md"
    )

    n_users = interactions["user_id"].nunique()
    n_items = interactions["restaurant_id"].nunique()

    dataset_summary = pd.DataFrame({
        "metric": [
            "Users",
            "Rated restaurants",
            "Possible ratings",
            "Observed ratings",
            "Missing ratings",
            "Training ratings",
            "Held-out ratings",
        ],
        "value": [
            n_users,
            n_items,
            n_users * n_items,
            len(interactions),
            n_users * n_items - len(interactions),
            len(train),
            len(test),
        ],
    })

    fallback_summary = pd.DataFrame({
        "prediction_method": [
            "Weighted prediction",
            "User mean fallback",
            "Global mean fallback",
        ],
        "count": [
            weighted_predictions,
            user_mean_fallbacks,
            global_fallbacks,
        ],
    })

    fallback_summary["percentage"] = (
        fallback_summary["count"] / len(test) * 100
    )

    sections = [
        "### Interaction Dataset and Sparsity",

        markdown_table(dataset_summary),

        f"Rating matrix sparsity: {sparsity:.6%}.",

        "Sparsity is calculated as one minus the ratio "
        "of observed ratings to all possible user-item "
        "ratings. Only restaurants represented in the "
        "interaction dataset are included.",

        "### Reproduction",

        "```bash\n"
        "python -m scripts.partC_recommender\n"
        "```",

        "### Training and Evaluation Protocol",

        "An 80/20 random rating-level split was created "
        "using random_state=42. Training and test rating "
        "pairs are disjoint. User means, global mean "
        "and restaurant similarities were calculated "
        "exclusively from training ratings.",

        "### Item-Based Collaborative Filtering",

        "Observed ratings were centred by subtracting "
        "each user's mean rating. Missing centred "
        "ratings were represented by zero. Cosine "
        "similarity was calculated between restaurant "
        "columns of the resulting matrix.",

        "For each target restaurant, eligible neighbours "
        "are restaurants already rated by the user with "
        "strictly positive cosine similarity. At most "
        "10 neighbours are selected in descending "
        "similarity order, with smaller restaurant IDs "
        "resolving equal similarities.",

        "The predicted rating is the user's mean plus "
        "the similarity-weighted sum of centred "
        "neighbour ratings divided by the sum of "
        "absolute neighbour similarities.",

        "If no positively similar rated neighbours "
        "exist, the user's training mean is returned. "
        "Users without training ratings receive the "
        "global training mean.",

        "### Held-Out RMSE Evaluation",

        markdown_table(evaluation),

        f"Relative RMSE improvement over the global "
        f"mean baseline: {improvement:.6f}%.",

        "### Prediction Method Breakdown",

        markdown_table(fallback_summary),

        "The item-based recommender outperforms the "
        "global-mean baseline by incorporating "
        "individual rating behaviour and restaurant "
        "similarities. Despite substantial matrix "
        "sparsity, most held-out ratings have eligible "
        "neighbours. The remaining predictions rely "
        "on fallback rules because of limited user "
        "history or unavailable positive similarities.",

        "The comparison establishes improvement over "
        "the global baseline but does not isolate the "
        "individual contribution of mean centring "
        "and item similarity.",

        "### Final Restaurant Recommendations",

        "After held-out evaluation, the recommender "
        "was refitted using all observed ratings. "
        "Previously rated restaurants were excluded. "
        "Predicted ratings were rounded to six decimal "
        "places before ranking in descending order, "
        "with smaller restaurant IDs resolving ties.",

        markdown_table(final_recommendations),

        "All three ordered recommendation lists "
        "match the assignment reference restaurant IDs.",

        "### Validation and Limitations",

        "All rating split, mean-centring, similarity, "
        "prediction, fallback and recommendation "
        "validation checks passed.",

        "The evaluation uses synthetic rating data. "
        "High sparsity and cold-start users limit "
        "personalisation. Restaurants without observed "
        "ratings are outside the collaborative "
        "filtering candidate set. Held-out RMSE measures "
        "rating prediction error rather than direct "
        "top-five ranking quality.",
    ]

    update_report_section(
        report_path,
        "## C5 - Restaurant Recommendation",
        "\n\n".join(sections),
    )

    return report_path

def main():
    interactions = pd.read_csv(
        "data/interactions.csv"
    )

    sparsity = calculate_sparsity(interactions)

    print("Total ratings:", len(interactions))
    print(f"Matrix sparsity: {sparsity:.6%}")

    train, test = split_ratings(interactions)

    print("\nTraining ratings:", len(train))
    print("Testing ratings:", len(test))

    assert len(train) + len(test) == len(interactions)

    train_pairs = set(
        zip(train["user_id"], train["restaurant_id"])
    )

    test_pairs = set(
        zip(test["user_id"], test["restaurant_id"])
    )

    assert train_pairs.isdisjoint(test_pairs)

    print("Rating split leakage check: PASSED")

    matrix = build_rating_matrix(train)

    print("\nTraining rating matrix shape:", matrix.shape)

    observed_ratings = int(matrix.count().sum())

    print("Observed training ratings:", observed_ratings)

    assert observed_ratings == len(train)

    centered, user_means = mean_center_ratings(matrix)

    global_mean = train["rating"].mean()

    print("\nGlobal training mean:", global_mean)

    print("Mean-centred matrix shape:", centered.shape)

    assert centered.isna().sum().sum() == 0

    assert np.allclose(
        centered.sum(axis=1),
        0,
        atol=1e-10,
        rtol=0,
    )

    print("Mean-centring validation: PASSED")

    similarity = calculate_item_similarity(centered)

    print("\nItem similarity matrix shape:", similarity.shape)

    print("\nFirst five rows and columns:")
    print(similarity.iloc[:5, :5].round(6))

    print("\nMinimum similarity:", similarity.to_numpy().min())
    print("Maximum similarity:", similarity.to_numpy().max())

    assert similarity.shape == (
        matrix.shape[1],
        matrix.shape[1],
    )

    assert np.allclose(
        similarity.to_numpy(),
        similarity.to_numpy().T,
        atol=1e-10,
    )

    assert (
        np.abs(similarity.to_numpy()) <= 1 + 1e-10
    ).all()

    assert np.isfinite(similarity.to_numpy()).all()

    unknown_users = (
        set(test["user_id"])
        - set(train["user_id"])
    )

    unknown_items = (
        set(test["restaurant_id"])
        - set(train["restaurant_id"])
    )

    print("\nTest users without training history:", len(unknown_users))
    print("Test restaurants absent from training:", len(unknown_items))

    print("\nAll rating matrix and similarity checks passed.")

    print("\nRating prediction verification:")

    verify_prediction_logic()

    model = fit_recommender(train)

    y_true = test["rating"].to_numpy(dtype=float)

    baseline_predictions = np.full(
        len(test),
        model["global_mean"],
    )

    item_predictions = np.array([
        predict_rating(
            row.user_id,
            row.restaurant_id,
            model,
        )
        for row in test.itertuples(index=False)
    ])

    assert len(item_predictions) == len(test)
    assert np.isfinite(item_predictions).all()

    baseline_rmse = float(np.sqrt(
        mean_squared_error(
            y_true,
            baseline_predictions,
        )
    ))

    item_rmse = float(np.sqrt(
        mean_squared_error(
            y_true,
            item_predictions,
        )
    ))

    improvement = (
        (baseline_rmse - item_rmse)
        / baseline_rmse
        * 100
    )

    evaluation = pd.DataFrame({
        "model": [
            "Global mean baseline",
            "Item-based collaborative filtering",
        ],
        "rmse": [
            baseline_rmse,
            item_rmse,
        ],
    })

    print("\nHeld-out rating evaluation:")

    print(
        evaluation.round(6).to_string(index=False)
    )

    print(
        f"\nRMSE improvement: {improvement:.6f}%"
    )

    print("\nMinimum prediction:", item_predictions.min())
    print("Maximum prediction:", item_predictions.max())

    # Examine how frequently fallback rules are used.
    global_fallbacks = 0
    user_mean_fallbacks = 0
    weighted_predictions = 0

    for row in test.itertuples(index=False):

        if row.user_id not in model["user_means"].index:
            global_fallbacks += 1

        elif select_neighbours(
            row.user_id,
            row.restaurant_id,
            model,
        ).empty:
            user_mean_fallbacks += 1

        else:
            weighted_predictions += 1

    print("\nPrediction method counts:")

    print("Global mean fallbacks:", global_fallbacks)
    print("User mean fallbacks:", user_mean_fallbacks)
    print("Weighted predictions:", weighted_predictions)

    assert (
        global_fallbacks
        + user_mean_fallbacks
        + weighted_predictions
        == len(test)
    )

    assert item_rmse < baseline_rmse, (
        "Item-based RMSE did not improve "
        "on the global baseline."
    )

    print("\nAll held-out evaluation checks passed.")

     # Refit using all observed ratings.
    full_model = fit_recommender(interactions)

    full_matrix = full_model["matrix"]

    print("\nFull-data recommender fitted.")

    print("Full rating matrix shape:", full_matrix.shape)

    print(
        "Observed ratings:",
        int(full_matrix.count().sum()),
    )

    assert full_matrix.shape == (2996, 80)

    assert (
        full_matrix.count().sum()
        == len(interactions)
    )

    recommendation_tables = []

    for user_id in [1, 2, 3]:

        recommendations = recommend_restaurants(
            user_id,
            full_model,
            top_k=5,
        )

        previously_rated = set(
            interactions.loc[
                interactions["user_id"] == user_id,
                "restaurant_id",
            ]
        )

        assert len(recommendations) == 5

        assert recommendations[
            "restaurant_id"
        ].is_unique

        assert previously_rated.isdisjoint(
            recommendations["restaurant_id"]
        )

        assert recommendations[
            "predicted_rating"
        ].between(1, 5).all()

        # Verify deterministic ranking.
        expected_order = recommendations.sort_values(
            ["predicted_rating", "restaurant_id"],
            ascending=[False, True],
        ).reset_index(drop=True)

        assert recommendations.equals(expected_order)

        # Verify repeated predictions are identical.
        repeated = recommend_restaurants(
            user_id,
            full_model,
            top_k=5,
        )

        assert recommendations.equals(repeated)

        recommendations.insert(
            0, "rank", range(1, 6)
        )

        recommendations.insert(
            0, "user_id", user_id
        )

        recommendation_tables.append(
            recommendations
        )

        print(f"\nTop five restaurants for user {user_id}:")

        print(
            recommendations.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

    final_recommendations = pd.concat(
        recommendation_tables,
        ignore_index=True,
    )

    assert len(final_recommendations) == 15

    reference_ids = {
        1: [71, 58, 56, 46, 6],
        2: [42, 68, 10, 8, 59],
        3: [1, 11, 12, 13, 14],
    }

    for user_id, expected_ids in reference_ids.items():

        actual_ids = final_recommendations.loc[
            final_recommendations["user_id"] == user_id,
            "restaurant_id",
        ].tolist()

        assert actual_ids == expected_ids, (
            f"Reference mismatch for user {user_id}"
        )

    print("Reference recommendation check: PASSED")

    print(
        "\nAll final recommendation checks passed."
    )
    report_path = generate_recommender_report(
        interactions,
        train,
        test,
        sparsity,
        evaluation,
        improvement,
        final_recommendations,
        global_fallbacks,
        user_mean_fallbacks,
        weighted_predictions,
    )

    print("\nReport updated:", report_path)


if __name__ == "__main__":
    main()