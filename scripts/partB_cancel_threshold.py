import json
import sys

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.cancel_threshold import (
    generate_oof_probabilities,
    sweep_thresholds,
    validate_threshold_sweep,
    select_optimal_threshold,
    evaluate_fixed_thresholds,
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST,
    DEFAULT_THRESHOLD
)

from src.experiment_tracking import (
    calculate_sha256
)


TRAIN_PATH = ROOT / "data" / "train.csv"

TEST_PATH = ROOT / "data" / "test.csv"

THRESHOLD_PATH = (
    ROOT / "models" / "cancel_threshold.json"
)

SWEEP_PATH = (
    ROOT / "reports" /
    "partB_cancel_threshold_sweep.csv"
)

COMPARISON_PATH = (
    ROOT / "reports" /
    "partB_cancel_threshold_test.csv"
)


def save_threshold(best):

    payload = {
        "model": "Default Logistic Regression",

        "threshold": float(
            best["threshold"]
        ),

        "default_threshold":
            DEFAULT_THRESHOLD,

        "decision_rule":
            "probability > threshold",

        "selection_method":
            "Minimum training OOF business cost",

        "false_negative_cost_inr":
            FALSE_NEGATIVE_COST,

        "false_positive_cost_inr":
            FALSE_POSITIVE_COST,

        "cv_folds": 5,

        "random_state": 42,

        "threshold_grid": {
            "start": 0.05,
            "stop": 0.95,
            "step": 0.01
        },

        "oof_cost_per_1000":
            float(best["cost_per_1000"]),

        "data_version":
            calculate_sha256(TRAIN_PATH)
    }

    THRESHOLD_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    THRESHOLD_PATH.write_text(
        json.dumps(
            payload,
            indent=4,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    saved = json.loads(
        THRESHOLD_PATH.read_text(
            encoding="utf-8"
        )
    )

    assert saved == payload

    print("\nThreshold artefact saved:")
    print(THRESHOLD_PATH)

    return saved["threshold"]


def main():

    print("Part B - Stage 2")
    print("Task 14: Business Cost Threshold Tuning")

    train = pd.read_csv(TRAIN_PATH)

    y, probabilities = (
        generate_oof_probabilities(train)
    )

    results = sweep_thresholds(
        y,
        probabilities
    )

    validate_threshold_sweep(results)

    print("\nComplete Threshold Sweep")
    print("=" * 70)

    print(
        results.round(4).to_string(
            index=False
        )
    )

    best = select_optimal_threshold(
        results
    )

    baseline = results.loc[
        results["threshold"] == DEFAULT_THRESHOLD
    ].iloc[0]

    comparison = pd.DataFrame([
        baseline,
        best
    ])

    print("\nOOF Threshold Comparison")
    print("=" * 70)

    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    cost_reduction = (
        baseline["cost_per_1000"]
        -
        best["cost_per_1000"]
    )

    reduction_percentage = (
        cost_reduction /
        baseline["cost_per_1000"]
    ) * 100

    print("\nBusiness Cost Improvement")
    print("=" * 50)

    print(
        f"Cost reduction per 1000 orders: "
        f"INR {cost_reduction:.4f}"
    )

    print(
        f"Relative cost reduction: "
        f"{reduction_percentage:.2f}%"
    )

    assert (
        best["cost_per_1000"]
        <= baseline["cost_per_1000"]
    )

    print("\nTen Lowest-Cost Thresholds")
    print("=" * 70)

    print(
        results
        .sort_values(
            ["total_cost_inr", "threshold"],
            ascending=[True, False]
        )
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\nThreshold selection completed.")
    print("Test dataset has not been accessed.")

    # Save the threshold selected using training OOF

    selected_threshold = save_threshold(best)

    SWEEP_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        SWEEP_PATH,
        index=False,
        lineterminator="\n"
    )

    print("\nThreshold sweep saved:")
    print(SWEEP_PATH)

    # Access test data only after threshold selection

    test = pd.read_csv(TEST_PATH)

    comparison = evaluate_fixed_thresholds(
        train,
        test,
        selected_threshold
    )

    print("\nTest Threshold Comparison")
    print("=" * 70)

    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    for _, row in comparison.iterrows():

        print(
            f"\nConfusion matrix at "
            f"threshold {row['threshold']:.2f}"
        )

        print([
            [int(row["tn"]), int(row["fp"])],
            [int(row["fn"]), int(row["tp"])]
        ])

    baseline_test = comparison.iloc[0]

    optimized_test = comparison.iloc[1]

    cost_reduction = (
        baseline_test["cost_per_1000"]
        -
        optimized_test["cost_per_1000"]
    )

    reduction_percentage = (
        cost_reduction /
        baseline_test["cost_per_1000"]
    ) * 100

    print("\nTest Business Cost Improvement")
    print("=" * 50)

    print(
        f"Cost reduction per 1000 orders: "
        f"INR {cost_reduction:.4f}"
    )

    print(
        f"Relative cost reduction: "
        f"{reduction_percentage:.2f}%"
    )

    comparison.to_csv(
        COMPARISON_PATH,
        index=False,
        lineterminator="\n"
    )

    print("\nTest comparison saved:")
    print(COMPARISON_PATH)

    print("\nTask 14 experiment completed.")


if __name__ == "__main__":

    main()