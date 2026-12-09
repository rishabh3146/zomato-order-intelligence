import pandas as pd

from src.eta_data import get_eta_validation_split

from src.eta_selection import (
    evaluate_fixed_models,
    record_xgboost_experiment,
    build_model_leaderboard
)

from src.experiment_tracking import (
    calculate_sha256,
    save_experiment_log,
    TRAIN_DATA_PATH,
    EXPERIMENT_LOG_PATH
)

def main():

    train = pd.read_csv(TRAIN_DATA_PATH)

    data_version = calculate_sha256(
        TRAIN_DATA_PATH
    )

    existing = pd.read_csv(
        EXPERIMENT_LOG_PATH
    )

    assert existing["run_id"].is_unique

    assert existing["data_version"].eq(
        data_version
    ).all()

    assert not existing["run_id"].eq(
        "FINAL"
    ).any()

    search_records = existing[
        existing["run_id"].str.startswith(
            ("LASSO_", "RF_")
        )
    ].copy()

    assert len(search_records) == 33

    assert (
        search_records["model"].eq("Lasso").sum()
        == 13
    )

    assert (
        search_records["model"]
        .eq("Random Forest").sum()
        == 20
    )

    records = search_records.to_dict(
        orient="records"
    )

    print("Existing search records:", len(records))
    print("Dataset fingerprint verified.")

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    eta_fit, eta_val = get_eta_validation_split(
        train
    )

    X_eta_fit = eta_fit.drop(
        columns=["delivery_time_min"]
    )

    y_eta_fit = eta_fit["delivery_time_min"]

    X_eta_val = eta_val.drop(
        columns=["delivery_time_min"]
    )

    y_eta_val = eta_val["delivery_time_min"]

    assert len(eta_fit) == 7654

    assert len(eta_val) == 1914

    print("\nFitting rows:", len(eta_fit))
    print("Validation rows:", len(eta_val))

    fixed_records = evaluate_fixed_models(
        X_eta_fit,
        y_eta_fit,
        X_eta_val,
        y_eta_val,
        freq_counts,
        data_version
    )

    records.extend(fixed_records)

    xgb_record = record_xgboost_experiment(
        X_eta_fit,
        y_eta_fit,
        X_eta_val,
        y_eta_val,
        freq_counts,
        data_version
    )

    records.append(xgb_record)

    assert len(records) == 38

    experiment_table = save_experiment_log(
        records,
        require_final=False
    )

    leaderboard = build_model_leaderboard(
        experiment_table
    )

if __name__ == "__main__":
    main()