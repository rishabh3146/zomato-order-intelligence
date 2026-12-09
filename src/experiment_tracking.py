import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "train.csv"

EXPERIMENT_LOG_PATH = (
    PROJECT_ROOT / "experiments" / "experiment_log.csv"
)


EXPERIMENT_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes"
]

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()

def create_experiment_record(
    run_id,
    model,
    data_version,
    params,
    cv_rmse_mean=None,
    cv_rmse_std=None,
    val_rmse=None,
    test_rmse=None,
    test_mae=None,
    test_r2=None,
    notes=""
):

    assert len(data_version) == 64

    assert all(
        character in "0123456789abcdef"
        for character in data_version
    )

    if run_id != "FINAL":

        assert test_rmse is None
        assert test_mae is None
        assert test_r2 is None

    return {
        "run_id": run_id,
        "model": model,
        "data_version": data_version,
        "params_json": json.dumps(
            params,
            sort_keys=True,
            allow_nan=False
        ),
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
        "val_rmse": val_rmse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "notes": notes
    }

def save_experiment_log(
    records,
    require_final=False
):

    table = pd.DataFrame(
        records,
        columns=EXPERIMENT_COLUMNS
    )

    assert not table.empty

    assert table["run_id"].is_unique

    assert table["data_version"].nunique() == 1

    assert table["data_version"].str.fullmatch(
        r"[0-9a-f]{64}"
    ).all()

    final_mask = table["run_id"] == "FINAL"

    test_columns = [
        "test_rmse",
        "test_mae",
        "test_r2"
    ]

    assert table.loc[
        ~final_mask,
        test_columns
    ].isna().all().all()

    assert table["val_rmse"].notna().all()

    assert np.isfinite(
        table["val_rmse"].astype(float)
    ).all()

    if require_final:

        assert len(table) >= 12

        assert final_mask.sum() == 1

        assert table.loc[
            final_mask,
            test_columns
        ].notna().all().all()

        assert np.isfinite(
            table.loc[
                final_mask,
                test_columns
            ].to_numpy(dtype=float)
        ).all()

    else:

        assert final_mask.sum() == 0

    EXPERIMENT_LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    table.to_csv(
        EXPERIMENT_LOG_PATH,
        index=False
    )

    print("\nExperiment log saved:")
    print(EXPERIMENT_LOG_PATH)

    print("Total experiment records:", len(table))

    print("FINAL records:", int(final_mask.sum()))

    return table