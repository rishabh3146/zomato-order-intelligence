import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)
from sklearn.model_selection import (
    KFold,
    cross_val_score,
    GridSearchCV
)
from src.preprocessing import build_model_pipeline
from sklearn.neighbors import KNeighborsRegressor

def build_regression_cv():

    return KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

def evaluate_linear_regression(
    X_train,
    y_train,
    freq_counts
):

    pipeline = build_model_pipeline(
        model=LinearRegression(),
        freq_counts=freq_counts,
        linear_family=True
    )

    cv = build_regression_cv()

    scores = cross_val_score(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        error_score="raise"
    )

    rmse_scores = -scores

    mean_rmse = rmse_scores.mean()
    std_rmse = rmse_scores.std()

    print("\nLinear Regression cross-validation:")

    for fold, rmse in enumerate(rmse_scores, start=1):
        print(f"Fold {fold} RMSE: {rmse:.4f}")

    print(f"Mean CV RMSE: {mean_rmse:.4f}")
    print(f"CV RMSE standard deviation: {std_rmse:.4f}")

    pipeline.fit(X_train, y_train)

    return pipeline, mean_rmse, std_rmse

def analyse_linear_coefficients(pipeline):

    preprocessor = pipeline.named_steps["preprocessor"]

    model = pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()

    coefficients = model.coef_

    assert len(feature_names) == len(coefficients)

    coefficient_table = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients
    })

    coefficient_table["absolute_coefficient"] = (
        coefficient_table["coefficient"].abs()
    )

    coefficient_table = coefficient_table.sort_values(
        by="absolute_coefficient",
        ascending=False
    )

    top_three = coefficient_table.head(3).copy()

    print("\nLinear Regression intercept:")
    print(f"{model.intercept_:.4f}")

    print("\nAll Linear Regression coefficients:")
    print(
        coefficient_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nTop three coefficients by absolute magnitude:")
    print(top_three.to_string(index=False))

    return coefficient_table, top_three

def inspect_numeric_scaling(pipeline):

    preprocessor = pipeline.named_steps["preprocessor"]

    numeric_pipeline = (
        preprocessor.named_transformers_["numeric"]
    )

    scaler = numeric_pipeline.named_steps["scaler"]

    numeric_names = scaler.feature_names_in_ if (
        hasattr(scaler, "feature_names_in_")
    ) else preprocessor.transformers_[0][2]

    scaling_table = pd.DataFrame({
        "feature": numeric_names,
        "mean": scaler.mean_,
        "scale": scaler.scale_
    })

    print("\nNumerical feature scaling parameters:")

    print(
        scaling_table.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    return scaling_table

def evaluate_knn_regression(
    X_train,
    y_train,
    freq_counts
):

    pipeline = build_model_pipeline(
        model=KNeighborsRegressor(n_jobs=1),
        freq_counts=freq_counts,
        linear_family=True
    )

    param_grid = {
        "model__n_neighbors": list(range(3, 32, 2))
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

    search.fit(X_train, y_train)

    results = pd.DataFrame({
        "k": search.cv_results_["param_model__n_neighbors"],
        "mean_cv_rmse": -search.cv_results_["mean_test_score"],
        "std_cv_rmse": search.cv_results_["std_test_score"],
        "rank": search.cv_results_["rank_test_score"]
    })

    results = results.sort_values("k")

    best_k = search.best_params_["model__n_neighbors"]
    best_rmse = -search.best_score_

    print("\nKNN Regression cross-validation:")

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(f"\nBest k: {best_k}")
    print(f"Best mean CV RMSE: {best_rmse:.4f}")

    assert len(results) == 15
    assert set(results["k"]) == set(range(3, 32, 2))

    return search, results

def evaluate_regularised_models(
    X_train,
    y_train,
    freq_counts
):

    alpha_values = np.logspace(-4, 2, 13)

    configurations = {
        "Ridge": (
            Ridge(),
            {
                "model__alpha": alpha_values
            }
        ),
        "Lasso": (
            Lasso(max_iter=20000),
            {
                "model__alpha": alpha_values
            }
        ),
        "ElasticNet": (
            ElasticNet(max_iter=20000),
            {
                "model__alpha": alpha_values,
                "model__l1_ratio": [0.1, 0.5, 0.9]
            }
        )
    }

    searches = {}
    summary = []

    for name, (model, param_grid) in configurations.items():

        pipeline = build_model_pipeline(
            model=model,
            freq_counts=freq_counts,
            linear_family=True
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=build_regression_cv(),
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            refit=True,
            error_score="raise"
        )

        print(f"\nTraining {name}...")

        search.fit(X_train, y_train)

        searches[name] = search

        best_index = search.best_index_

        summary.append({
            "model": name,
            "alpha": search.best_params_["model__alpha"],
            "l1_ratio": search.best_params_.get(
                "model__l1_ratio", np.nan
            ),
            "mean_cv_rmse": -search.best_score_,
            "std_cv_rmse": (
                search.cv_results_["std_test_score"][best_index]
            )
        })

        print("Best parameters:", search.best_params_)
        print(f"Best CV RMSE: {-search.best_score_:.4f}")
        results = pd.DataFrame(summary)

    results = results.sort_values(
        "mean_cv_rmse"
    )

    print("\nRegularised regression comparison:")

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    return searches, results

def analyse_lasso_sparsity(search):

    pipeline = search.best_estimator_

    model = pipeline.named_steps["model"]

    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    coefficients = model.coef_

    assert len(feature_names) == len(coefficients)

    zero_mask = coefficients == 0

    zero_features = feature_names[zero_mask]

    zero_count = int(zero_mask.sum())

    total_count = len(coefficients)

    sparsity = 100 * zero_count / total_count

    print("\nLasso coefficient sparsity:")
    print(f"Total coefficients: {total_count}")
    print(f"Exactly zero coefficients: {zero_count}")
    print(f"Nonzero coefficients: {total_count - zero_count}")
    print(f"Sparsity: {sparsity:.2f}%")

    print("\nFeatures with exactly zero coefficients:")

    for feature in zero_features:
        print(feature)

    return zero_features