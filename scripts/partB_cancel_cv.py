from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.cancel_cv import (
    run_cross_validation,
    summarize_cv_results,
    select_cv_model
)


TRAIN_PATH = ROOT / "data" / "train.csv"


def main():

    train = pd.read_csv(TRAIN_PATH)

    print("Part B - Stage 2")
    print("Task 12: Cross-validation and Resampling")

    print("\nTraining observations:", len(train))

    fold_results, oof_predictions = (
        run_cross_validation(train)
    )

    print("\nIndividual Fold Results")
    print("=" * 60)

    print(
        fold_results
        .round(4)
        .to_string(index=False)
    )

    summary = summarize_cv_results(
        fold_results
    )

    print("\nCross-validation Summary")
    print("=" * 60)

    print(
        summary
        .round(4)
        .to_string(index=False)
    )

    selected_model = select_cv_model(
        summary
    )

    print("\nOOF prediction validation")
    print("-" * 45)

    for name, predictions in (
        oof_predictions.items()
    ):

        print(
            f"{name}: "
            f"{len(predictions)} predictions"
        )

    print(
        "\nSelected Task 12 model:",
        selected_model
    )

    print("\nTask 12 experiment completed.")


if __name__ == "__main__":

    main()