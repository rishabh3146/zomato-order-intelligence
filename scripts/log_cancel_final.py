import json
import sys

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score
)


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.experiment_tracking import (
    calculate_sha256,
    append_experiment_records
)

from src.cancel_threshold import (
    evaluate_threshold
)


TRAIN_PATH = ROOT / "data" / "train.csv"

MODEL_PATH = (
    ROOT / "models" / "cancel_pipeline.joblib"
)

THRESHOLD_PATH = (
    ROOT / "models" / "cancel_threshold.json"
)

PREDICTIONS_PATH = (
    ROOT / "reports" /
    "partB_cancel_final_predictions.csv"
)


def main():

    pipeline = joblib.load(
        MODEL_PATH
    )

    config = json.loads(
        THRESHOLD_PATH.read_text(
            encoding="utf-8"
        )
    )

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    data_version = calculate_sha256(
        TRAIN_PATH
    )

    assert config["data_version"] == data_version

    threshold = config["threshold"]

    y_true = predictions[
        "actual_cancelled"
    ].to_numpy()

    probabilities = predictions[
        "cancellation_probability"
    ].to_numpy()

    y_pred = predictions[
        "predicted_cancelled"
    ].to_numpy()

    assert len(predictions) == 2392

    assert np.array_equal(
        y_pred,
        (probabilities > threshold).astype(int)
    )

    results = evaluate_threshold(
        y_true,
        probabilities,
        threshold
    )

    assert results["tn"] == 1897
    assert results["fp"] == 338
    assert results["fn"] == 65
    assert results["tp"] == 92

    estimator = pipeline.named_steps[
        "model"
    ]

    model_size = MODEL_PATH.stat().st_size

    model_hash = calculate_sha256(
        MODEL_PATH
    )

    assert 0 < model_size < 25_000_000

    record = {
        "run_id": "CANCEL_FINAL_001",

        "model": "Default Logistic Regression",

        "data_version": data_version,

        "params_json": json.dumps(
            {
                "estimator_params":
                    estimator.get_params(),

                "pipeline_steps":
                    list(pipeline.named_steps),

                "threshold": threshold,

                "decision_rule":
                    config["decision_rule"],

                "model_size_bytes":
                    model_size,

                "model_sha256":
                    model_hash
            },
            sort_keys=True,
            allow_nan=False
        ),

        "stage": "Part B Stage 2",

        "task": 16,

        "decision_threshold": threshold,

        "oof_cost_per_1000":
            config["oof_cost_per_1000"],

        "test_accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred
                )
            ),

        "test_precision":
            results["precision"],

        "test_recall":
            results["recall"],

        "test_f1":
            results["f1"],

        "test_average_precision":
            float(
                average_precision_score(
                    y_true,
                    probabilities
                )
            ),

        "test_roc_auc":
            float(
                roc_auc_score(
                    y_true,
                    probabilities
                )
            ),

        "test_tn": results["tn"],

        "test_fp": results["fp"],

        "test_fn": results["fn"],

        "test_tp": results["tp"],

        "test_cost_per_1000":
            results["cost_per_1000"],

        "notes": (
            "Final fitted cancellation pipeline; "
            "model selected using training CV AP; "
            "threshold selected using training OOF cost; "
            "Task 14 test performance reproduced; "
            "independent process reload verified; "
            f"model size={model_size} bytes; "
            f"test total cost={results['total_cost_inr']} INR"
        )
    }

    append_experiment_records([record])


if __name__ == "__main__":

    main()