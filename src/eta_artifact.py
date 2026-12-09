import joblib
import numpy as np

from src.experiment_tracking import (
    PROJECT_ROOT,
    calculate_sha256
)


MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "eta_pipeline.joblib"
)

HASH_PATH = (
    PROJECT_ROOT
    / "models"
    / "eta_pipeline.sha256"
)

MAX_MODEL_BYTES = 25_000_000

def save_eta_pipeline(pipeline):

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        pipeline,
        MODEL_PATH,
        compress=3
    )

    assert MODEL_PATH.is_file()

    file_size = MODEL_PATH.stat().st_size

    assert file_size < MAX_MODEL_BYTES, (
        "ETA model exceeds the 25 MB size limit"
    )

    model_hash = calculate_sha256(
        MODEL_PATH
    )

    HASH_PATH.write_text(
        f"{model_hash}  {MODEL_PATH.name}\n",
        encoding="utf-8"
    )

    print("\nETA model artefact saved:")

    print("Model path:", MODEL_PATH)

    print("File size (bytes):", file_size)

    print(f"File size (MB): {file_size / 1_000_000:.6f}")

    print("SHA-256:", model_hash)

    print("Hash file:", HASH_PATH)

    print("Model size requirement passed.")

    return model_hash

def load_eta_pipeline():

    assert MODEL_PATH.is_file()

    assert HASH_PATH.is_file()

    expected_hash = (
        HASH_PATH.read_text(
            encoding="utf-8"
        )
        .strip()
        .split()[0]
    )

    actual_hash = calculate_sha256(
        MODEL_PATH
    )

    if actual_hash != expected_hash:

        raise ValueError(
            "ETA model SHA-256 verification failed"
        )

    print("\nModel SHA-256 verification passed.")

    pipeline = joblib.load(MODEL_PATH)

    print("ETA pipeline reloaded successfully.")

    return pipeline

def verify_reloaded_predictions(
    original_pipeline,
    loaded_pipeline,
    test
):

    sample = test.sample(
        n=5,
        random_state=42
    )

    X_sample = sample.drop(
        columns=["delivery_time_min"]
    )

    original_predictions = (
        original_pipeline.predict(X_sample)
    )

    loaded_predictions = (
        loaded_pipeline.predict(X_sample)
    )

    assert len(original_predictions) == 5

    assert len(loaded_predictions) == 5

    assert np.isfinite(
        loaded_predictions
    ).all()

    predictions_match = np.allclose(
        original_predictions,
        loaded_predictions,
        rtol=1e-10,
        atol=1e-10
    )

    assert predictions_match, (
        "Reloaded model predictions differ"
    )

    comparison = sample[
        ["order_id", "delivery_time_min"]
    ].copy()

    comparison["original_prediction"] = (
        original_predictions
    )

    comparison["reloaded_prediction"] = (
        loaded_predictions
    )

    comparison["absolute_difference"] = (
        np.abs(
            original_predictions
            - loaded_predictions
        )
    )

    print("\nFive-order reload verification:")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.10f}"
        )
    )

    max_difference = float(
        comparison["absolute_difference"].max()
    )

    print(
        "\nMaximum absolute prediction difference:",
        max_difference
    )

    print("Reload prediction verification passed.")

    return comparison