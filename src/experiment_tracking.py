import csv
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

def merge_eta_experiment_records(table):

    assert not table["run_id"].str.startswith(
        "CANCEL_"
    ).any()

    incoming_rows = list(
        csv.DictReader(
            table.to_csv(
                index=False,
                lineterminator="\n"
            ).splitlines()
        )
    )

    incoming_ids = {
        row["run_id"]
        for row in incoming_rows
    }

    if EXPERIMENT_LOG_PATH.exists():

        with EXPERIMENT_LOG_PATH.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            columns = list(reader.fieldnames)

            existing_rows = list(reader)

    else:

        columns = EXPERIMENT_COLUMNS.copy()

        existing_rows = []

    for column in EXPERIMENT_COLUMNS:

        if column not in columns:

            columns.append(column)

    existing_ids = [
        row["run_id"]
        for row in existing_rows
    ]

    assert len(existing_ids) == len(
        set(existing_ids)
    )

    incoming_by_id = {
        row["run_id"]: row
        for row in incoming_rows
    }

    merged_rows = []

    for old_row in existing_rows:

        run_id = old_row["run_id"]

        if run_id in incoming_by_id:

            updated_row = old_row.copy()

            assert old_row["data_version"] == (
                incoming_by_id[run_id]["data_version"]
            )

            updated_row.update(
                incoming_by_id[run_id]
            )

            merged_rows.append(updated_row)

        else:

            merged_rows.append(
                old_row.copy()
            )

    for row in incoming_rows:

        if row["run_id"] not in existing_ids:

            merged_rows.append(row)

    expected_ids = (
        set(existing_ids) | incoming_ids
    )

    temp_path = EXPERIMENT_LOG_PATH.with_suffix(
        ".tmp"
    )

    EXPERIMENT_LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with temp_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            restval="",
            lineterminator="\n"
        )

        writer.writeheader()

        writer.writerows(merged_rows)

    with temp_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        saved_columns = reader.fieldnames

        saved_rows = list(reader)

    assert saved_columns == columns

    saved_by_id = {
        row["run_id"]: row
        for row in saved_rows
    }

    assert len(saved_by_id) == len(saved_rows)

    assert set(saved_by_id) == expected_ids

    for old_row in existing_rows:

        run_id = old_row["run_id"]

        if run_id not in incoming_ids:

            for column, value in old_row.items():

                assert saved_by_id[run_id][column] == value

    for incoming_row in incoming_rows:

        run_id = incoming_row["run_id"]

        for column, value in incoming_row.items():

            assert saved_by_id[run_id][column] == value

    temp_path.replace(
        EXPERIMENT_LOG_PATH
    )

    print("\nSchema-preserving ETA log update passed.")

    print("Previous records:", len(existing_rows))

    print("Incoming ETA records:", len(incoming_rows))

    print("Total records:", len(saved_rows))

    print("Total columns:", len(columns))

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

    merge_eta_experiment_records(table)

    print("\nExperiment log saved:")
    print(EXPERIMENT_LOG_PATH)

    print("Total experiment records:", len(table))

    print("FINAL records:", int(final_mask.sum()))

    return table

def append_experiment_records(records):

    assert records, "No experiment records provided"

    with EXPERIMENT_LOG_PATH.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        old_columns = list(reader.fieldnames)

        existing_rows = list(reader)

    columns = old_columns.copy()

    for record in records:

        for column in record:

            if column not in columns:

                columns.append(column)

    existing_ids = {
        row["run_id"]
        for row in existing_rows
    }

    incoming_ids = [
        row["run_id"]
        for row in records
    ]

    assert len(existing_ids) == len(existing_rows)

    assert len(incoming_ids) == len(set(incoming_ids))

    new_rows = [
        record
        for record in records
        if record["run_id"] not in existing_ids
    ]

    all_rows = existing_rows + new_rows

    temp_path = EXPERIMENT_LOG_PATH.with_suffix(
        ".tmp"
    )

    with temp_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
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
    ) as file:

        reader = csv.DictReader(file)

        saved_columns = reader.fieldnames

        saved_rows = list(reader)

    assert saved_columns == columns

    assert len(saved_rows) == len(all_rows)

    for old, new in zip(
        existing_rows,
        saved_rows[:len(existing_rows)]
    ):

        for column in old_columns:

            assert old[column] == new[column]

    saved_ids = [
        row["run_id"]
        for row in saved_rows
    ]

    assert len(saved_ids) == len(set(saved_ids))

    assert set(incoming_ids).issubset(saved_ids)

    assert b"\r\n" not in temp_path.read_bytes()

    temp_path.replace(EXPERIMENT_LOG_PATH)

    print("\nExperiment log updated.")

    print("Previous records:", len(existing_rows))

    print("New records:", len(new_rows))

    print("Total records:", len(saved_rows))

    print("Total columns:", len(columns))

    print("Existing experiment values preserved.")

    print("Experiment log validation passed.")