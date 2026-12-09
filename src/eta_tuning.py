import numpy as np
import pandas as pd

from sklearn.base import clone

from sklearn.linear_model import Lasso

from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.metrics import root_mean_squared_error

from src.preprocessing import build_model_pipeline

from src.eta_models import build_regression_cv

from src.experiment_tracking import create_experiment_record

def tune_lasso(
    X_eta_fit,
    y_eta_fit,
    freq_counts
):

    pipeline = build_model_pipeline(
        model=Lasso(max_iter=20000),
        freq_counts=freq_counts,
        linear_family=True
    )

    param_grid = {
        "model__alpha": np.logspace(-4, 2, 13)
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=build_regression_cv(),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
        error_score="raise"
    )

    print("\nTask 6: Lasso Grid Search...")

    search.fit(X_eta_fit, y_eta_fit)

    print("Configurations evaluated:", len(
        search.cv_results_["params"]
    ))

    print("Best parameters:", search.best_params_)

    print(f"Best CV RMSE: {-search.best_score_:.6f}")

    assert len(search.cv_results_["params"]) == 13

    return search

def tune_random_forest(
    X_eta_fit,
    y_eta_fit,
    freq_counts
):

    model = RandomForestRegressor(
        bootstrap=True,
        random_state=42,
        n_jobs=1
    )

    pipeline = build_model_pipeline(
        model=model,
        freq_counts=freq_counts,
        linear_family=False
    )

    param_distributions = {
        "model__n_estimators": [100, 150, 200],
        "model__max_depth": [8, 12, 16, 20],
        "model__min_samples_leaf": [2, 5, 10, 15],
        "model__max_features": [0.5, 0.8, 1.0],
        "model__min_samples_split": [2, 5, 10]
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=20,
        cv=build_regression_cv(),
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=1,
        refit=True,
        error_score="raise",
        verbose=2
    )

    print("\nTask 6: Random Forest Randomised Search...")

    search.fit(X_eta_fit, y_eta_fit)

    print("Configurations evaluated:", len(
        search.cv_results_["params"]
    ))

    print("Best parameters:", search.best_params_)

    print(f"Best CV RMSE: {-search.best_score_:.6f}")

    assert len(search.cv_results_["params"]) == 20

    return search

def normalise_parameters(params):

    return {
        key: (
            value.item()
            if isinstance(value, np.generic)
            else value
        )
        for key, value in params.items()
    }

def record_search_experiments(
    search,
    model_name,
    run_prefix,
    X_eta_fit,
    y_eta_fit,
    X_eta_val,
    y_eta_val,
    data_version
):

    records = []

    cv_results = search.cv_results_

    for index, params in enumerate(
        cv_results["params"]
    ):

        candidate = clone(search.estimator)

        candidate.set_params(**params)

        candidate.fit(
            X_eta_fit,
            y_eta_fit
        )

        predictions = candidate.predict(
            X_eta_val
        )

        val_rmse = root_mean_squared_error(
            y_eta_val,
            predictions
        )

        cv_mean = -float(
            cv_results["mean_test_score"][index]
        )

        cv_std = float(
            cv_results["std_test_score"][index]
        )

        run_id = (
            f"{run_prefix}_{index + 1:03d}"
        )

        model_params = (
            candidate.named_steps["model"]
            .get_params(deep=False)
        )

        model_params = normalise_parameters(
            model_params
        )

        record = create_experiment_record(
            run_id=run_id,
            model=model_name,
            data_version=data_version,
            params=model_params,
            cv_rmse_mean=cv_mean,
            cv_rmse_std=cv_std,
            val_rmse=float(val_rmse),
            notes=(
                "Search candidate; fitted on ETA fitting "
                "subset and evaluated on fixed ETA validation"
            )
        )

        records.append(record)

        print(
            f"{run_id}: "
            f"CV RMSE={cv_mean:.6f}, "
            f"Validation RMSE={val_rmse:.6f}"
        )

    assert len(records) == len(
        cv_results["params"]
    )

    return records