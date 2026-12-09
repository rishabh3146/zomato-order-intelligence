import pandas as pd
import numpy as np

from sklearn.metrics import root_mean_squared_error

from sklearn.linear_model import LinearRegression

from src.preprocessing import build_model_pipeline


def evaluate_baseline(y_train, y_test):

    baseline_prediction = y_train.mean()

    baseline_predictions = np.full(
        shape=len(y_test),
        fill_value=baseline_prediction
    )

    baseline_rmse = root_mean_squared_error(
        y_test,
        baseline_predictions
    )

    required_rmse = 0.70 * baseline_rmse

    print("\nETA regression baseline:")
    print(f"Training mean: {baseline_prediction:.4f} minutes")
    print(f"Baseline test RMSE: {baseline_rmse:.4f} minutes")
    print(f"Required final RMSE: {required_rmse:.4f} minutes")

    return baseline_rmse

def verify_preprocessing(X_train, freq_counts):

    pipeline = build_model_pipeline(
        model=LinearRegression(),
        freq_counts=freq_counts,
        linear_family=True
    )

    transformer = pipeline[:-1]

    X_transformed = transformer.fit_transform(X_train)

    X_design = np.column_stack(
        [
            np.ones(len(X_transformed)),
            X_transformed
        ]
    )

    rank = np.linalg.matrix_rank(X_design)

    assert len(X_transformed) == len(X_train)

    assert np.isfinite(X_transformed).all()

    assert rank == X_design.shape[1], (
        "Design matrix is not full column rank"
    )

    print("\nPreprocessing verification:")
    print("Transformed shape:", X_transformed.shape)
    print("Design matrix shape:", X_design.shape)
    print("Matrix rank:", rank)
    print("Full column rank verified.")

    return rank


def main():

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    X_train = train.drop(
        columns=["delivery_time_min"]
    )

    y_train = train["delivery_time_min"]
    y_test = test["delivery_time_min"]

    assert y_train.notna().all(), "Missing training targets"
    assert y_test.notna().all(), "Missing testing targets"

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    evaluate_baseline(y_train, y_test)

    verify_preprocessing(X_train, freq_counts)


if __name__ == "__main__":
    main()