import numpy as np
import pandas as pd

from sklearn.metrics import root_mean_squared_error

def analyse_eta_residuals(test, predictions):

    residual_data = test.copy()

    predictions = np.asarray(predictions)

    assert len(residual_data) == len(predictions)

    assert np.isfinite(predictions).all()

    residual_data["predicted_eta"] = predictions

    residual_data["residual"] = (
        residual_data["delivery_time_min"]
        - residual_data["predicted_eta"]
    )

    residual_data["absolute_error"] = (
        residual_data["residual"].abs()
    )

    residual_data["squared_error"] = (
        residual_data["residual"] ** 2
    )

    residual_mean = (
        residual_data["residual"].mean()
    )

    residual_std = (
        residual_data["residual"].std(ddof=0)
    )

    overall_rmse = np.sqrt(
        residual_data["squared_error"].mean()
    )

    overall_mae = (
        residual_data["absolute_error"].mean()
    )

    assert np.isclose(
        overall_rmse,
        root_mean_squared_error(
            residual_data["delivery_time_min"],
            predictions
        )
    )

    print("\nOverall residual analysis:")

    print(f"Residual mean: {residual_mean:.6f}")

    print(f"Residual standard deviation: {residual_std:.6f}")

    print(f"Overall RMSE: {overall_rmse:.6f}")

    print(f"Overall MAE: {overall_mae:.6f}")

    city_summary = (
        residual_data.groupby("city")
        .agg(
            order_count=("order_id", "count"),
            residual_mean=("residual", "mean"),
            residual_std=(
                "residual",
                lambda x: x.std(ddof=0)
            ),
            rmse=(
                "squared_error",
                lambda x: np.sqrt(x.mean())
            ),
            mae=("absolute_error", "mean")
        )
        .reset_index()
        .sort_values("rmse", ascending=False)
    )

    assert city_summary["order_count"].sum() == len(
        residual_data
    )

    print("\nResidual analysis by city:")

    print(
        city_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    residual_data["distance_band"] = pd.cut(
        residual_data["distance_km"],
        bins=[0, 3, 6, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True
    )

    distance_summary = (
        residual_data.groupby(
            "distance_band",
            observed=True
        )
        .agg(
            order_count=("order_id", "count"),
            residual_mean=("residual", "mean"),
            residual_std=(
                "residual",
                lambda x: x.std(ddof=0)
            ),
            rmse=(
                "squared_error",
                lambda x: np.sqrt(x.mean())
            ),
            mae=("absolute_error", "mean")
        )
        .reset_index()
    )

    print("\nResidual analysis by distance band:")

    print(
        distance_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    missing_distance = residual_data[
        residual_data["distance_km"].isna()
    ]

    missing_summary = pd.DataFrame([{
        "distance_band": "distance missing",
        "order_count": len(missing_distance),
        "residual_mean": (
            missing_distance["residual"].mean()
        ),
        "residual_std": (
            missing_distance["residual"].std(ddof=0)
        ),
        "rmse": np.sqrt(
            missing_distance["squared_error"].mean()
        ),
        "mae": (
            missing_distance["absolute_error"].mean()
        )
    }])

    assert (
        distance_summary["order_count"].sum()
        + len(missing_distance)
        == len(residual_data)
    )

    print("\nMissing-distance segment:")

    print(
        missing_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    overall_summary = {
        "residual_mean": float(residual_mean),
        "residual_std": float(residual_std),
        "rmse": float(overall_rmse),
        "mae": float(overall_mae)
    }

    print("\nResidual analysis verification passed.")

    return (
        overall_summary,
        city_summary,
        distance_summary,
        missing_summary,
        residual_data
    )