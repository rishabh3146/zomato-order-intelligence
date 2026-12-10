import math
import csv
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.cancel_cv import (
    run_cross_validation,
    summarize_cv_results,
    build_cv_models,
    build_cv_folds
)

from src.cancel_models import (
    prepare_classification_data
)


LOG_PATH = ROOT / "experiments" / "experiment_log.csv"

TRAIN_PATH = ROOT / "data" / "train.csv"


RUN_IDS = {
    "Default Logistic Regression":
        "CANCEL_CV_001",

    "Balanced Logistic Regression":
        "CANCEL_CV_002",

    "SMOTE Logistic Regression":
        "CANCEL_CV_003",

    "Balanced Random Forest":
        "CANCEL_CV_004",

    "Weighted XGBoost":
        "CANCEL_CV_005"
}


NEW_COLUMNS = [
    "cv_precision_mean",
    "cv_recall_mean",
    "cv_f1_mean",
    "cv_roc_auc_mean"
]

def collect_model_parameters(X, y):

    folds = build_cv_folds(X, y)

    configurations = {}

    for fold_number, (train_idx, _) in enumerate(
        folds, start=1
    ):

        y_fold_train = y.iloc[train_idx]

        models = build_cv_models(y_fold_train)

        for name, pipeline in models.items():

            estimator = pipeline.named_steps["model"]

            config = configurations.setdefault(
                name,
                {
                    "estimator_params":
                        estimator.get_params(),

                    "cv": {
                        "n_splits": 5,
                        "shuffle": True,
                        "random_state": 42
                    },

                    "threshold": 0.5
                }
            )

            if "smote" in pipeline.named_steps:

                config["smote_params"] = (
                    pipeline.named_steps["smote"]
                    .get_params()
                )

            if name == "Weighted XGBoost":
                missing = config[
                    "estimator_params"
                ].get("missing")

                if isinstance(
                    missing, float
                ) and math.isnan(missing):

                    config[
                        "estimator_params"
                    ]["missing"] = "NaN"

                config["estimator_params"].pop(
                    "scale_pos_weight",
                    None
                )

                config.setdefault(
                    "fold_scale_pos_weights",
                    {}
                )[str(fold_number)] = (
                    estimator.scale_pos_weight
                )

    return configurations

def update_experiment_log(
    summary,
    configurations
):

    with LOG_PATH.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        old_columns = list(reader.fieldnames)

        existing_rows = list(reader)

    original_rows = [
        row.copy()
        for row in existing_rows
    ]

    existing_ids = {
        row["run_id"]
        for row in existing_rows
    }

    assert len(existing_ids) == len(existing_rows)

    versions = {
        row["data_version"]
        for row in existing_rows
    }

    assert len(versions) == 1

    data_version = versions.pop()

    columns = old_columns + [
        column
        for column in NEW_COLUMNS
        if column not in old_columns
    ]

    selected_model = summary.iloc[0]["model"]

    new_rows = []

    for _, result in summary.iterrows():

        name = result["model"]

        run_id = RUN_IDS[name]

        if run_id in existing_ids:

            print(f"Skipping existing run: {run_id}")

            continue

        row = {
            column: ""
            for column in columns
        }

        notes = (
            "Five-fold stratified CV on training data; "
            "fold-specific preprocessing; "
            "AP standard deviation uses ddof=0; "
            "test set not accessed"
        )

        if name == selected_model:

            notes += "; highest mean CV AP"

        row.update({
            "run_id": run_id,

            "model": name,

            "data_version": data_version,

            "params_json": json.dumps(
                configurations[name],
                sort_keys=True,
                allow_nan=False
            ),

            "stage": "Part B Stage 2",

            "task": 12,

            "cv_precision_mean":
                result["precision_mean"],

            "cv_recall_mean":
                result["recall_mean"],

            "cv_f1_mean":
                result["f1_mean"],

            "cv_ap_mean":
                result["ap_mean"],

            "cv_ap_std":
                result["ap_std"],

            "cv_roc_auc_mean":
                result["roc_auc_mean"],

            "notes": notes
        })

        new_rows.append(row)

    all_rows = existing_rows + new_rows

    temp_path = LOG_PATH.with_suffix(".tmp")

    with temp_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns,
            restval="",
            lineterminator="\n"
        )

        writer.writeheader()

        writer.writerows(all_rows)

    with temp_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        saved_columns = reader.fieldnames

        saved_rows = list(reader)

    assert saved_columns == columns

    assert len(saved_rows) == len(all_rows)

    for old, new in zip(
        original_rows,
        saved_rows[:len(original_rows)]
    ):

        for column in old_columns:

            assert old[column] == new[column], (
                f"Existing value changed: "
                f"{old['run_id']} / {column}"
            )

    saved_ids = [
        row["run_id"]
        for row in saved_rows
    ]

    assert len(saved_ids) == len(set(saved_ids))

    assert all(
        run_id in saved_ids
        for run_id in RUN_IDS.values()
    )

    assert b"\r\n" not in temp_path.read_bytes()

    temp_path.replace(LOG_PATH)

    print("\nExperiment log update")

    print("Previous records:", len(original_rows))

    print("New records:", len(new_rows))

    print("Total records:", len(saved_rows))

    print("Total columns:", len(columns))

    print("Existing experiment values preserved.")

    print("All experiment log assertions passed.")

def main():

    train = pd.read_csv(TRAIN_PATH)

    X, y = prepare_classification_data(train)

    configurations = collect_model_parameters(
        X,
        y
    )

    fold_results, _ = run_cross_validation(train)

    summary = summarize_cv_results(fold_results)

    print("\nCross-validation Summary")

    print(
        summary.round(4).to_string(index=False)
    )

    update_experiment_log(
        summary,
        configurations
    )


if __name__ == "__main__":

    main()