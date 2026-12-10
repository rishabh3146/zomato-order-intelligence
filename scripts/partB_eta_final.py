import pandas as pd

from src.eta_selection import (
    build_model_leaderboard
)

from src.eta_final import (
    build_final_eta_pipeline,
    evaluate_final_eta_model,
    create_final_record
)

from src.experiment_tracking import (
    calculate_sha256,
    save_experiment_log,
    PROJECT_ROOT,
    TRAIN_DATA_PATH,
    EXPERIMENT_LOG_PATH
)

def main():

    train = pd.read_csv(
        TRAIN_DATA_PATH
    )

    data_version = calculate_sha256(
        TRAIN_DATA_PATH
    )

    experiment_table = pd.read_csv(
        EXPERIMENT_LOG_PATH
    )

    assert experiment_table["run_id"].is_unique

    assert experiment_table["data_version"].eq(
        data_version
    ).all()

    assert not experiment_table["run_id"].eq(
        "FINAL"
    ).any(), "Final evaluation has already been recorded"

    assert len(experiment_table) == 38

    test_columns = [
        "test_rmse",
        "test_mae",
        "test_r2"
    ]

    assert experiment_table[
        test_columns
    ].isna().all().all()

    print("Development experiment records verified.")

    leaderboard = build_model_leaderboard(
        experiment_table
    )

    selected_record = leaderboard.iloc[0]

    assert selected_record["model"] == "Lasso", (
        "Selected model requires a different "
        "final pipeline implementation."
    )

    print("\nSelected winning run:")
    print(selected_record["run_id"])

    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    X_train = train.drop(
        columns=["delivery_time_min"]
    )

    y_train = train["delivery_time_min"]

    assert len(X_train) == 9568

    assert y_train.notna().all()

    final_pipeline = build_final_eta_pipeline(
        selected_record,
        freq_counts
    )

    test = pd.read_csv(
        PROJECT_ROOT / "data" / "test.csv"
    )

    X_test = test.drop(
        columns=["delivery_time_min"]
    )

    y_test = test["delivery_time_min"]

    assert len(X_test) == 2392

    assert y_test.notna().all()

    assert set(train["order_id"]).isdisjoint(
        set(test["order_id"])
    )

    metrics, predictions = evaluate_final_eta_model(
        final_pipeline,
        X_train,
        y_train,
        X_test,
        y_test
    )

    final_record = create_final_record(
        selected_record,
        data_version,
        metrics
    )

    records = experiment_table.to_dict(
        orient="records"
    )

    records.append(final_record)

    final_table = save_experiment_log(
        records,
        require_final=True
    )

    assert len(final_table) == 39

    print("\nFINAL experiment record:")

    print(
        final_table.loc[
            final_table["run_id"] == "FINAL"
        ].to_string(index=False)
    )

    print("\nFinal experiment log verified.")

    return (
        final_pipeline,
        test,
        predictions,
        metrics
    )

if __name__ == "__main__":
    main()