import sys

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.cancel_final import (
    fit_final_cancel_pipeline,
    load_threshold_config,
    save_cancel_pipeline,
    verify_reloaded_pipeline
)

from src.cancel_threshold import (
    evaluate_threshold
)


TRAIN_PATH = ROOT / "data" / "train.csv"

TEST_PATH = ROOT / "data" / "test.csv"

MODEL_PATH = (
    ROOT / "models" / "cancel_pipeline.joblib"
)

THRESHOLD_PATH = (
    ROOT / "models" / "cancel_threshold.json"
)

COMPARISON_PATH = (
    ROOT / "reports" /
    "partB_cancel_threshold_test.csv"
)

PREDICTIONS_PATH = (
    ROOT / "reports" /
    "partB_cancel_final_predictions.csv"
)


def main():

    print("Part B - Stage 2")

    print("Task 16: Final Classification Pipeline")

    train = pd.read_csv(TRAIN_PATH)

    config = load_threshold_config(
        THRESHOLD_PATH,
        TRAIN_PATH
    )

    threshold = config["threshold"]

    pipeline = fit_final_cancel_pipeline(
        train
    )

    metadata = save_cancel_pipeline(
        pipeline,
        MODEL_PATH
    )

    test = pd.read_csv(TEST_PATH)

    (
        loaded,
        y_test,
        probabilities,
        predictions
    ) = verify_reloaded_pipeline(
        pipeline,
        MODEL_PATH,
        test,
        threshold
    )

    results = evaluate_threshold(
        y_test,
        probabilities,
        threshold
    )

    ap = average_precision_score(
        y_test,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    previous = pd.read_csv(
        COMPARISON_PATH
    )

    expected = previous.loc[
        np.isclose(
            previous["threshold"],
            threshold
        )
    ].iloc[0]

    for metric in [
        "tn",
        "fp",
        "fn",
        "tp",
        "total_cost_inr"
    ]:

        assert results[metric] == (
            expected[metric]
        )

    for metric in [
        "precision",
        "recall",
        "f1",
        "cost_per_1000"
    ]:

        assert np.isclose(
            results[metric],
            expected[metric],
            atol=1e-10,
            rtol=0
        )

    print("\nFinal Test Performance")
    print("=" * 50)

    print(f"Average precision: {ap:.8f}")

    print(f"ROC-AUC: {roc_auc:.8f}")

    print(f"Decision threshold: {threshold:.2f}")

    for key, value in results.items():

        print(f"{key}: {value}")

    print(
        "\nTask 14 performance reproduction passed."
    )

    output = pd.DataFrame({
        "order_id": test["order_id"].to_numpy(),

        "actual_cancelled": y_test,

        "cancellation_probability":
            probabilities,

        "predicted_cancelled":
            predictions
    })

    assert len(output) == 2392

    assert output["order_id"].is_unique

    output.to_csv(
        PREDICTIONS_PATH,
        index=False,
        lineterminator="\n"
    )

    print("\nFirst Five Predictions")
    print("=" * 60)

    print(
        output.head(5)
        .round(8)
        .to_string(index=False)
    )

    print("\nSaved predictions:")

    print(PREDICTIONS_PATH)

    print("\nFinal Model Metadata")
    print("=" * 50)

    for key, value in metadata.items():

        print(f"{key}: {value}")

    print("\nTask 16 experiment completed.")


if __name__ == "__main__":

    main()