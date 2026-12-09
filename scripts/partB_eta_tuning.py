import pandas as pd

from src.eta_data import get_eta_validation_split

from src.eta_tuning import (
    tune_lasso,
    tune_random_forest,
    record_search_experiments
)

from src.experiment_tracking import (
    calculate_sha256,
    save_experiment_log,
    TRAIN_DATA_PATH
)

def main():

    train = pd.read_csv(TRAIN_DATA_PATH)

    data_version = calculate_sha256(
        TRAIN_DATA_PATH
    )

    print("Training dataset SHA-256:")
    print(data_version)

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

    assert set(eta_fit["order_id"]).isdisjoint(
        set(eta_val["order_id"])
    )

    print("\nETA fitting rows:", len(eta_fit))

    print("ETA validation rows:", len(eta_val))

    records = []

    lasso_search = tune_lasso(
        X_eta_fit,
        y_eta_fit,
        freq_counts
    )

    lasso_records = record_search_experiments(
        search=lasso_search,
        model_name="Lasso",
        run_prefix="LASSO",
        X_eta_fit=X_eta_fit,
        y_eta_fit=y_eta_fit,
        X_eta_val=X_eta_val,
        y_eta_val=y_eta_val,
        data_version=data_version
    )

    records.extend(lasso_records)

    save_experiment_log(
        records,
        require_final=False
    )

    rf_search = tune_random_forest(
        X_eta_fit,
        y_eta_fit,
        freq_counts
    )

    rf_records = record_search_experiments(
        search=rf_search,
        model_name="Random Forest",
        run_prefix="RF",
        X_eta_fit=X_eta_fit,
        y_eta_fit=y_eta_fit,
        X_eta_val=X_eta_val,
        y_eta_val=y_eta_val,
        data_version=data_version
    )

    records.extend(rf_records)

    experiment_table = save_experiment_log(
        records,
        require_final=False
    )

    assert len(experiment_table) == 33

    print("\nTop ten search configurations by CV RMSE:")

    print(
        experiment_table.sort_values(
            "cv_rmse_mean"
        )[
            [
                "run_id",
                "model",
                "cv_rmse_mean",
                "cv_rmse_std",
                "val_rmse"
            ]
        ].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

if __name__ == "__main__":
    main()