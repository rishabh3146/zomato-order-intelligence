import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.neighbors import KNeighborsRegressor

from sklearn.model_selection import cross_val_score

from sklearn.metrics import root_mean_squared_error

from src.preprocessing import build_model_pipeline

from src.eta_models import build_regression_cv

from src.eta_tree_models import evaluate_xgboost

from src.eta_tuning import normalise_parameters

from src.experiment_tracking import (
    create_experiment_record
)

def evaluate_fixed_models(
    X_eta_fit,
    y_eta_fit,
    X_eta_val,
    y_eta_val,
    freq_counts,
    data_version
):

    configurations = [
        (
            "LINEAR_001",
            "Linear Regression",
            LinearRegression()
        ),
        (
            "KNN_001",
            "KNN",
            KNeighborsRegressor(
                n_neighbors=15,
                n_jobs=1
            )
        ),
        (
            "RIDGE_001",
            "Ridge",
            Ridge(alpha=1.0)
        ),
        (
            "ELASTICNET_001",
            "ElasticNet",
            ElasticNet(
                alpha=0.01,
                l1_ratio=0.9,
                max_iter=20000
            )
        )
    ]

    records = []

    for run_id, model_name, model in configurations:

        pipeline = build_model_pipeline(
            model=model,
            freq_counts=freq_counts,
            linear_family=True
        )

        scores = cross_val_score(
            estimator=pipeline,
            X=X_eta_fit,
            y=y_eta_fit,
            cv=build_regression_cv(),
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            error_score="raise"
        )

        cv_rmse = -scores

        pipeline.fit(
            X_eta_fit,
            y_eta_fit
        )

        predictions = pipeline.predict(
            X_eta_val
        )

        val_rmse = root_mean_squared_error(
            y_eta_val,
            predictions
        )

        params = normalise_parameters(
            model.get_params(deep=False)
        )

        record = create_experiment_record(
            run_id=run_id,
            model=model_name,
            data_version=data_version,
            params=params,
            cv_rmse_mean=float(cv_rmse.mean()),
            cv_rmse_std=float(cv_rmse.std()),
            val_rmse=float(val_rmse),
            notes=(
                "Fixed configuration from earlier "
                "experiments; CV on ETA fitting subset"
            )
        )

        records.append(record)

        print(
            f"{model_name}: "
            f"CV RMSE={cv_rmse.mean():.6f}, "
            f"Validation RMSE={val_rmse:.6f}"
        )

    return records

def record_xgboost_experiment(
    X_eta_fit,
    y_eta_fit,
    X_eta_val,
    y_eta_val,
    freq_counts,
    data_version
):

    (
        pipeline,
        val_rmse,
        val_r2,
        best_iteration,
        learning_history
    ) = evaluate_xgboost(
        X_eta_fit,
        y_eta_fit,
        X_eta_val,
        y_eta_val,
        freq_counts
    )

    model = pipeline.named_steps["model"]

    params = normalise_parameters(
        model.get_params(deep=False)
    )

    params = {
        key: (
            "NaN"
            if isinstance(value, float)
            and np.isnan(value)
            else value
        )
        for key, value in params.items()
    }

    params["best_iteration"] = int(
        best_iteration
    )

    params["optimal_boosting_rounds"] = int(
        best_iteration + 1
    )

    record = create_experiment_record(
        run_id="XGB_001",
        model="XGBoost",
        data_version=data_version,
        params=params,
        val_rmse=float(val_rmse),
        notes=(
            "Fixed ETA validation early stopping; "
            f"validation R2={val_r2:.6f}; "
            f"best iteration={best_iteration}; "
            "CV not performed"
        )
    )

    return record

def build_model_leaderboard(experiment_table):

    candidates = []

    for model_name, group in experiment_table.groupby(
        "model",
        sort=False
    ):

        cv_available = group[
            group["cv_rmse_mean"].notna()
        ]

        if not cv_available.empty:

            best_index = (
                cv_available["cv_rmse_mean"]
                .idxmin()
            )

        else:

            best_index = (
                group["val_rmse"]
                .idxmin()
            )

        candidates.append(
            experiment_table.loc[best_index]
        )

    leaderboard = pd.DataFrame(candidates)

    leaderboard = leaderboard.sort_values(
        "val_rmse"
    ).reset_index(drop=True)

    assert leaderboard["model"].is_unique

    assert len(leaderboard) == 7

    print("\nFinal model-family comparison:")

    print(
        leaderboard[
            [
                "run_id",
                "model",
                "cv_rmse_mean",
                "cv_rmse_std",
                "val_rmse"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    winner = leaderboard.iloc[0]

    print("\nLeading model:", winner["model"])
    print("Leading run:", winner["run_id"])

    print(
        f"Validation RMSE: "
        f"{winner['val_rmse']:.6f}"
    )

    return leaderboard