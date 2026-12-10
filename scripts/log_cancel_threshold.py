import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.experiment_tracking import (
    calculate_sha256,
    append_experiment_records,
    TRAIN_DATA_PATH
)


def main():

    config = json.loads(
        (
            ROOT / "models" /
            "cancel_threshold.json"
        ).read_text()
    )

    sweep = pd.read_csv(
        ROOT / "reports" /
        "partB_cancel_threshold_sweep.csv"
    )

    test = pd.read_csv(
        ROOT / "reports" /
        "partB_cancel_threshold_test.csv"
    )

    data_version = calculate_sha256(
        TRAIN_DATA_PATH
    )

    assert config["data_version"] == data_version

    assert len(sweep) == 91

    assert len(test) == 2

    assert np.allclose(
        test["threshold"],
        [0.5, config["threshold"]]
    )

    records = []

    for index, row in enumerate(
        test.itertuples(),
        start=1
    ):

        threshold = float(row.threshold)

        oof = sweep.loc[
            np.isclose(
                sweep["threshold"],
                threshold
            )
        ]

        assert len(oof) == 1

        oof = oof.iloc[0]

        expected_cost = (
            120 * row.fn +
            15 * row.fp
        )

        assert expected_cost == row.total_cost_inr

        assert np.isclose(
            expected_cost / 2392 * 1000,
            row.cost_per_1000
        )

        notes = (
            "Default Logistic Regression; "
            "threshold selection using training OOF; "
            "fixed-threshold test evaluation; "
            f"OOF precision={oof['precision']:.8f}; "
            f"OOF recall={oof['recall']:.8f}; "
            f"test total cost={expected_cost}"
        )

        records.append({
            "run_id":
                f"CANCEL_THRESHOLD_{index:03d}",

            "model":
                "Default Logistic Regression",

            "data_version":
                data_version,

            "params_json":
                json.dumps({
                    "threshold": threshold,
                    "decision_rule":
                        "probability > threshold",
                    "false_negative_cost": 120,
                    "false_positive_cost": 15,
                    "cv_folds": 5,
                    "random_state": 42
                }, sort_keys=True, allow_nan=False),

            "stage": "Part B Stage 2",

            "task": 14,

            "decision_threshold": threshold,

            "oof_cost_per_1000":
                float(oof["cost_per_1000"]),

            "test_cost_per_1000":
                float(row.cost_per_1000),

            "test_precision":
                float(row.precision),

            "test_recall":
                float(row.recall),

            "test_f1":
                float(row.f1),

            "test_tn": int(row.tn),

            "test_fp": int(row.fp),

            "test_fn": int(row.fn),

            "test_tp": int(row.tp),

            "notes": notes
        })

    assert len(records) == 2

    append_experiment_records(records)


if __name__ == "__main__":

    main()