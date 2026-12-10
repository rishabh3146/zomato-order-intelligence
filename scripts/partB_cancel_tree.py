import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.cancel_models import (
    prepare_classification_data
)

from src.cancel_tree import (
    build_unrestricted_tree,
    tune_pruned_tree,
    validate_root_gini,
    evaluate_tree,
    print_tree_rules
)
from src.experiment_tracking import (
    calculate_sha256,
    append_experiment_records
)


TRAIN_PATH = ROOT / "data" / "train.csv"

TEST_PATH = ROOT / "data" / "test.csv"

def log_tree_experiments(
    search,
    models,
    results
):

    data_version = calculate_sha256(
        TRAIN_PATH
    )

    records = []

    cv_results = search.cv_results_

    for index, params in enumerate(
        cv_results["params"],
        start=1
    ):

        position = index - 1

        notes = (
            "Decision tree pre-pruning search; "
            "five-fold stratified CV; "
            "training data only"
        )

        if position == search.best_index_:

            notes += "; selected configuration"

        records.append({

            "run_id":
                f"CANCEL_TREE_CV_{index:03d}",

            "model":
                "DecisionTreeClassifier",

            "data_version":
                data_version,

            "params_json":
                json.dumps(
                    {
                        "criterion": "gini",
                        "random_state": 42,
                        **params
                    },
                    sort_keys=True
                ),

            "stage":
                "Part B Stage 2",

            "task":
                13,

            "cv_ap_mean":
                cv_results["mean_test_score"][
                    position
                ],

            "cv_ap_std":
                cv_results["std_test_score"][
                    position
                ],

            "notes":
                notes
        })

    for index, result in enumerate(
        results,
        start=1
    ):

        name = result["model"]

        pipeline = models[name]

        estimator = pipeline.named_steps[
            "model"
        ]

        notes = (
            f"Depth={result['depth']}; "
            f"leaves={result['leaves']}; "
            f"nodes={result['nodes']}; "
            f"train-test AP gap="
            f"{result['ap_gap']:.8f}; "
            "root Gini assertion passed"
        )

        records.append({

            "run_id":
                f"CANCEL_TREE_FINAL_{index:03d}",

            "model":
                name,

            "data_version":
                data_version,

            "params_json":
                json.dumps(
                    estimator.get_params(),
                    sort_keys=True,
                    allow_nan=False
                ),

            "stage":
                "Part B Stage 2",

            "task":
                13,

            "train_average_precision":
                result["train_ap"],

            "test_average_precision":
                result["test_ap"],

            "notes":
                notes
        })

    assert len(records) == 20

    append_experiment_records(records)




def main():

    print("Part B - Stage 2")
    print("Task 13: Decision Tree and Pruning")

    train = pd.read_csv(TRAIN_PATH)

    X_train, y_train = (
        prepare_classification_data(train)
    )

    # Unrestricted tree

    unrestricted = build_unrestricted_tree()

    unrestricted.fit(
        X_train,
        y_train
    )

    # Select pruning parameters using training CV

    search, search_results = (
        tune_pruned_tree(
            X_train,
            y_train
        )
    )

    pruned = search.best_estimator_

    print("\nPruning configuration selected.")
    print("Model selection used training CV only.")

    # Read test dataset after selection

    test = pd.read_csv(TEST_PATH)

    X_test, y_test = (
        prepare_classification_data(test)
    )

    models = {
        "Unrestricted Decision Tree":
            unrestricted,

        "Pruned Decision Tree":
            pruned
    }

    results = []

    for name, pipeline in models.items():

        result = evaluate_tree(
            name,
            pipeline,
            X_train,
            y_train,
            X_test,
            y_test
        )

        validate_root_gini(
            pipeline,
            y_train
        )

        assert (
            pipeline
            .named_steps["features"]
            .freq_counts_
            ==
            X_train["restaurant_id"]
            .value_counts()
            .to_dict()
        )

        print("Training frequency validation passed.")

        results.append(result)

    results_df = pd.DataFrame(results)

    print("\nDecision Tree Comparison")
    print("=" * 60)

    print(
        results_df.round(4).to_string(
            index=False
        )
    )

    unrestricted_result = results[0]

    pruned_result = results[1]

    gap_reduction = (
        unrestricted_result["ap_gap"] -
        pruned_result["ap_gap"]
    )

    test_ap_change = (
        pruned_result["test_ap"] -
        unrestricted_result["test_ap"]
    )

    node_reduction = 100 * (
        1 -
        pruned_result["nodes"] /
        unrestricted_result["nodes"]
    )

    print("\nEffect of Pruning")
    print("=" * 45)

    print(
        f"Train-test AP gap reduction: "
        f"{gap_reduction:+.4f}"
    )

    print(
        f"Test AP change: "
        f"{test_ap_change:+.4f}"
    )

    print(
        f"Node count reduction: "
        f"{node_reduction:.2f}%"
    )

    rules = print_tree_rules(pruned)

    rules_path = (
    ROOT / "reports" /
    "partB_cancel_tree_rules.txt"
    )

    rules_path.write_text(
    rules.rstrip() + "\n",
    encoding="utf-8"
    )

    print("\nTree rules saved to:")
    print(rules_path)

    log_tree_experiments(
        search,
        models,
        results
    )

    print("\nTask 13 experiment completed.")


if __name__ == "__main__":

    main()