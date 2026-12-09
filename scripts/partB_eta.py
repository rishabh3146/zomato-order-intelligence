import pandas as pd
import numpy as np

from sklearn.metrics import root_mean_squared_error

from sklearn.linear_model import LinearRegression
from src.eta_data import get_eta_validation_split
from src.eta_tree_models import (
    evaluate_random_forest,
    analyse_rf_importance,
    evaluate_xgboost
)
from src.preprocessing import build_model_pipeline
from src.eta_models import (
    evaluate_linear_regression,
    analyse_linear_coefficients,
    inspect_numeric_scaling,
    evaluate_knn_regression,
    evaluate_regularised_models,
    analyse_lasso_sparsity
)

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

    eta_fit, eta_val = get_eta_validation_split(
        train
    )

    X_eta_fit = eta_fit.drop(
        columns=["delivery_time_min"]
    )

    y_eta_fit = eta_fit["delivery_time_min"]

    X_eta_val = eta_val.drop(
        columns=["delivery_time_min"]
    )

    y_eta_val = eta_val["delivery_time_min"]

    assert len(eta_fit) + len(eta_val) == len(train)

    assert set(eta_fit["order_id"]).isdisjoint(
        set(eta_val["order_id"])
    )

    print("\nFixed ETA validation split:")
    print("Fitting rows:", len(eta_fit))
    print("Validation rows:", len(eta_val))
    print("ETA validation split verified.")

    evaluate_baseline(y_train, y_test)

    verify_preprocessing(X_train, freq_counts)

    linear_pipeline, linear_rmse, linear_std = (
        evaluate_linear_regression(
            X_train,
            y_train,
            freq_counts
        )
    )

    coefficient_table, top_three = (
        analyse_linear_coefficients(linear_pipeline)
    )

    scaling_table = inspect_numeric_scaling(
        linear_pipeline
    )

    knn_search, knn_results = (
        evaluate_knn_regression(
            X_train,
            y_train,
            freq_counts
        )
    )

    regularised_searches, regularised_results = (
        evaluate_regularised_models(
            X_train,
            y_train,
            freq_counts
        )
    )

    zero_features = analyse_lasso_sparsity(
        regularised_searches["Lasso"]
    )

    rf_pipeline, rf_val_rmse, rf_val_r2, rf_oob_r2 = (
        evaluate_random_forest(
            X_eta_fit,
            y_eta_fit,
            X_eta_val,
            y_eta_val,
            freq_counts
        )
    )

    impurity_table, permutation_table = (
        analyse_rf_importance(
            rf_pipeline,
            X_eta_val,
            y_eta_val
        )
    )

    (
        xgb_pipeline,
        xgb_val_rmse,
        xgb_val_r2,
        xgb_best_iteration,
        xgb_history
    ) = evaluate_xgboost(
        X_eta_fit,
        y_eta_fit,
        X_eta_val,
        y_eta_val,
        freq_counts
    )

    print("\nTree ensemble comparison:")

    print(
        f"Random Forest: RMSE={rf_val_rmse:.6f}, "
        f"R2={rf_val_r2:.6f}"
    )

    print(
        f"XGBoost: RMSE={xgb_val_rmse:.6f}, "
        f"R2={xgb_val_r2:.6f}"
    )


if __name__ == "__main__":
    main()