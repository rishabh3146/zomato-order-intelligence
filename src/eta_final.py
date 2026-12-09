from src.experiment_tracking import (
    calculate_sha256,
    TRAIN_DATA_PATH,
    EXPERIMENT_LOG_PATH
)

import json

import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso

from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.preprocessing import build_model_pipeline

from src.experiment_tracking import (
    create_experiment_record
)

def build_final_eta_pipeline(
    selected_record,
    freq_counts
):

    assert selected_record["model"] == "Lasso"

    params = json.loads(
        selected_record["params_json"]
    )

    model = Lasso(**params)

    pipeline = build_model_pipeline(
        model=model,
        freq_counts=freq_counts,
        linear_family=True
    )

    print("\nSelected final configuration:")

    print("Run ID:", selected_record["run_id"])

    print("Model:", selected_record["model"])

    print("Alpha:", params["alpha"])

    return pipeline

def evaluate_final_eta_model(
    pipeline,
    X_train,
    y_train,
    X_test,
    y_test
):

    print("\nTraining final ETA model...")

    print("Training observations:", len(X_train))

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(
        X_test
    )

    assert len(predictions) == len(y_test)

    assert np.isfinite(predictions).all()

    test_rmse = root_mean_squared_error(
        y_test,
        predictions
    )

    test_mae = mean_absolute_error(
        y_test,
        predictions
    )

    test_r2 = r2_score(
        y_test,
        predictions
    )

    baseline_prediction = float(
        y_train.mean()
    )

    baseline_predictions = np.full(
        len(y_test),
        baseline_prediction
    )

    baseline_rmse = root_mean_squared_error(
        y_test,
        baseline_predictions
    )

    improvement = (
        100
        * (baseline_rmse - test_rmse)
        / baseline_rmse
    )

    metrics = {
        "test_rmse": float(test_rmse),
        "test_mae": float(test_mae),
        "test_r2": float(test_r2),
        "baseline_rmse": float(baseline_rmse),
        "improvement_pct": float(improvement)
    }

    print("\nFinal held-out test evaluation:")

    print("Test observations:", len(y_test))

    print(f"Test RMSE: {test_rmse:.6f}")

    print(f"Test MAE: {test_mae:.6f}")

    print(f"Test R2: {test_r2:.6f}")

    print(f"Baseline RMSE: {baseline_rmse:.6f}")

    print(f"RMSE improvement: {improvement:.4f}%")

    if improvement >= 30:

        print("Required 30% improvement achieved.")

    else:

        print("Required 30% improvement NOT achieved.")

    return metrics, predictions

def create_final_record(
    selected_record,
    data_version,
    metrics
):

    params = json.loads(
        selected_record["params_json"]
    )

    return create_experiment_record(
        run_id="FINAL",
        model=selected_record["model"],
        data_version=data_version,
        params=params,
        cv_rmse_mean=float(
            selected_record["cv_rmse_mean"]
        ),
        cv_rmse_std=float(
            selected_record["cv_rmse_std"]
        ),
        val_rmse=float(
            selected_record["val_rmse"]
        ),
        test_rmse=metrics["test_rmse"],
        test_mae=metrics["test_mae"],
        test_r2=metrics["test_r2"],
        notes=(
            f"Selected from {selected_record['run_id']} "
            "using fixed validation RMSE; "
            "refitted on complete training dataset; "
            "evaluated on held-out test dataset; "
            f"baseline improvement="
            f"{metrics['improvement_pct']:.4f}%"
        )
    )

def reproduce_final_eta_model():

    train = pd.read_csv(TRAIN_DATA_PATH)

    experiment_table = pd.read_csv(
        EXPERIMENT_LOG_PATH
    )

    final_rows = experiment_table[
        experiment_table["run_id"] == "FINAL"
    ]

    assert len(final_rows) == 1

    final_record = final_rows.iloc[0]

    data_version = calculate_sha256(
        TRAIN_DATA_PATH
    )

    assert final_record["data_version"] == (
        data_version
    )

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    X_train = train.drop(
        columns=["delivery_time_min"]
    )

    y_train = train["delivery_time_min"]

    pipeline = build_final_eta_pipeline(
        final_record,
        freq_counts
    )

    pipeline.fit(X_train, y_train)

    print("\nFrozen final model reproduced.")

    return pipeline, final_record