import json

import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression

from src.cancel_models import (
    prepare_classification_data,
    build_cancel_pipeline
)

from src.cancel_cv import (
    validate_fold_pipeline
)

from src.experiment_tracking import (
    calculate_sha256
)


def fit_final_cancel_pipeline(train):

    X_train, y_train = (
        prepare_classification_data(train)
    )

    pipeline = build_cancel_pipeline(
        LogisticRegression()
    )

    pipeline.fit(
        X_train,
        y_train
    )

    validate_fold_pipeline(
        pipeline,
        X_train,
        y_train
    )

    assert list(
        pipeline.named_steps
    ) == [
        "features",
        "preprocessor",
        "model"
    ]

    assert (
        pipeline.named_steps["features"]
        .func.__name__
        == "build_features"
    )

    assert isinstance(
        pipeline.named_steps["model"],
        LogisticRegression
    )

    assert list(pipeline.classes_) == [0, 1]

    assert pipeline.named_steps[
        "model"
    ].class_weight is None

    print("\nFinal Pipeline Training")
    print("=" * 50)

    print("Training observations:", len(X_train))

    print(
        "Pipeline steps:",
        list(pipeline.named_steps)
    )

    print(
        "Transformed feature count:",
        pipeline.named_steps[
            "model"
        ].n_features_in_
    )

    print("Feature engineering validation passed.")

    print("Training preprocessing validation passed.")

    return pipeline


def load_threshold_config(
    threshold_path,
    train_path
):

    config = json.loads(
        threshold_path.read_text(
            encoding="utf-8"
        )
    )

    assert config["model"] == (
        "Default Logistic Regression"
    )

    assert config["threshold"] == 0.10

    assert config["decision_rule"] == (
        "probability > threshold"
    )

    assert config["data_version"] == (
        calculate_sha256(train_path)
    )

    print("\nThreshold Configuration")

    print("=" * 50)

    print("Selected threshold:",
          config["threshold"])

    print("Decision rule:",
          config["decision_rule"])

    print("Training fingerprint verified.")

    return config


def save_cancel_pipeline(
    pipeline,
    model_path
):

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        pipeline,
        model_path,
        compress=3
    )

    size_bytes = model_path.stat().st_size

    size_mb = size_bytes / 1_000_000

    assert 0 < size_bytes < 25_000_000

    fingerprint = calculate_sha256(
        model_path
    )

    print("\nSaved Classification Pipeline")
    print("=" * 50)

    print("Path:", model_path)

    print("Size in bytes:", size_bytes)

    print(f"Size in MB: {size_mb:.6f}")

    print("SHA-256:", fingerprint)

    print("Model size requirement passed.")

    return {
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "sha256": fingerprint
    }


def verify_reloaded_pipeline(
    pipeline,
    model_path,
    test,
    threshold
):

    X_test, y_test = (
        prepare_classification_data(test)
    )

    loaded = joblib.load(
        model_path
    )

    original_probabilities = (
        pipeline.predict_proba(X_test)[:, 1]
    )

    loaded_probabilities = (
        loaded.predict_proba(X_test)[:, 1]
    )

    assert np.isfinite(
        loaded_probabilities
    ).all()

    assert np.all(
        (loaded_probabilities >= 0)
        &
        (loaded_probabilities <= 1)
    )

    assert np.allclose(
        original_probabilities,
        loaded_probabilities,
        atol=1e-12,
        rtol=0
    )

    original_predictions = (
        original_probabilities > threshold
    ).astype(int)

    loaded_predictions = (
        loaded_probabilities > threshold
    ).astype(int)

    assert np.array_equal(
        original_predictions,
        loaded_predictions
    )

    maximum_difference = np.max(
        np.abs(
            original_probabilities -
            loaded_probabilities
        )
    )

    print("\nReload Verification")
    print("=" * 50)

    print("Test observations:", len(X_test))

    print(
        "Maximum probability difference:",
        maximum_difference
    )

    print("Probability consistency passed.")

    print("Threshold prediction consistency passed.")

    return (
        loaded,
        y_test.to_numpy(),
        loaded_probabilities,
        loaded_predictions
    )