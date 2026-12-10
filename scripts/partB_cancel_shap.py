import json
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

from src.cancel_shap import (
    fit_shap_model,
    prepare_shap_inputs,
    compute_shap_values,
    calculate_global_importance,
    select_representative_orders,
    explain_representative_orders
)

from src.experiment_tracking import (
    calculate_sha256,
    append_experiment_records
)


TRAIN_PATH = ROOT / "data" / "train.csv"

TEST_PATH = ROOT / "data" / "test.csv"

GLOBAL_IMPORTANCE_PATH = (
    ROOT / "reports" /
    "partB_cancel_shap_global.csv"
)

LOCAL_SUMMARY_PATH = (
    ROOT / "reports" /
    "partB_cancel_shap_orders.csv"
)

LOCAL_CONTRIBUTIONS_PATH = (
    ROOT / "reports" /
    "partB_cancel_shap_contributions.csv"
)

def log_shap_experiment(
    pipeline,
    y_test,
    probabilities,
    shap_results,
    importance
):

    estimator = pipeline.named_steps["model"]

    params = estimator.get_params().copy()

    # Preserve the meaning of XGBoost's
    # missing-value configuration using valid JSON.

    if isinstance(
        params.get("missing"),
        (float, np.floating)
    ) and np.isnan(params["missing"]):

        params["missing"] = "NaN"

    errors = shap_results["errors"]

    top_feature = importance.iloc[0]["feature"]

    notes = (
        "Weighted XGBoost fitted for Task 15 "
        "explanation only; "
        "not the selected final classifier; "
        f"SHAP version=0.51.0; "
        f"explained observations={len(y_test)}; "
        f"features={len(importance)}; "
        f"mean additivity error={errors.mean():.12e}; "
        f"max additivity error={errors.max():.12e}; "
        f"top SHAP feature={top_feature}; "
        "all additivity assertions passed"
    )

    record = {
        "run_id": "CANCEL_SHAP_001",

        "model": "Weighted XGBoost",

        "data_version":
            calculate_sha256(TRAIN_PATH),

        "params_json":
            json.dumps(
                {
                    "estimator_params": params,
                    "explainer": "TreeExplainer",
                    "model_output": "raw",
                    "feature_perturbation":
                        "tree_path_dependent",
                    "additivity_tolerance": 1e-4
                },
                sort_keys=True,
                allow_nan=False
            ),

        "stage": "Part B Stage 2",

        "task": 15,

        "test_average_precision":
            float(
                average_precision_score(
                    y_test,
                    probabilities
                )
            ),

        "test_roc_auc":
            float(
                roc_auc_score(
                    y_test,
                    probabilities
                )
            ),

        "notes": notes
    }

    append_experiment_records([record])


def main():

    print("Part B - Stage 2")
    print("Task 15: SHAP Explainability")

    train = pd.read_csv(TRAIN_PATH)

    pipeline = fit_shap_model(train)

    test = pd.read_csv(TEST_PATH)

    (
        transformed,
        feature_names,
        y_test,
        probabilities
    ) = prepare_shap_inputs(
        pipeline,
        test
    )

    print("\nXGBoost Test Performance")
    print("=" * 50)

    print(
        f"Average precision: "
        f"{average_precision_score(y_test, probabilities):.6f}"
    )

    print(
        f"ROC-AUC: "
        f"{roc_auc_score(y_test, probabilities):.6f}"
    )

    shap_results = compute_shap_values(
        pipeline,
        transformed,
        feature_names
    )

    importance = calculate_global_importance(
        shap_results["values"],
        feature_names
    )

    print("\nPredicted Risk Statistics")
    print("=" * 50)

    print("Minimum:", probabilities.min())

    print("Median:", np.median(probabilities))

    print("Maximum:", probabilities.max())

    assert len(importance) == len(
        feature_names
    )

    assert len(probabilities) == 2392

    print("\nGlobal SHAP experiment completed.")

    selected = select_representative_orders(
        probabilities
    )

    summary, contributions = (
        explain_representative_orders(
            test,
            transformed,
            feature_names,
            probabilities,
            shap_results,
            selected
        )
    )

    GLOBAL_IMPORTANCE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    importance.to_csv(
        GLOBAL_IMPORTANCE_PATH,
        index=False,
        lineterminator="\n"
    )

    summary.to_csv(
        LOCAL_SUMMARY_PATH,
        index=False,
        lineterminator="\n"
    )

    contributions.to_csv(
        LOCAL_CONTRIBUTIONS_PATH,
        index=False,
        lineterminator="\n"
    )

    print("\nSHAP Artefacts")
    print("=" * 50)

    print(GLOBAL_IMPORTANCE_PATH)
    print(LOCAL_SUMMARY_PATH)
    print(LOCAL_CONTRIBUTIONS_PATH)

    print("\nLocal summary records:",
          len(summary))

    print("Local contribution records:",
          len(contributions))

    log_shap_experiment(
        pipeline,
        y_test,
        probabilities,
        shap_results,
        importance
    )

    print("\nTask 15 SHAP experiment completed.")


if __name__ == "__main__":

    main()