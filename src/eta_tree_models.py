import pandas as pd
import numpy as np

from sklearn.inspection import permutation_importance

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    root_mean_squared_error,
    r2_score
)

from src.preprocessing import build_model_pipeline
from xgboost import XGBRegressor

from sklearn.pipeline import Pipeline

def evaluate_random_forest(
    X_eta_fit,
    y_eta_fit,
    X_eta_val,
    y_eta_val,
    freq_counts
):

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        max_features=0.8,
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=1
    )

    pipeline = build_model_pipeline(
        model=model,
        freq_counts=None,
        linear_family=False
    )

    print("\nTraining Random Forest...")

    pipeline.fit(X_eta_fit, y_eta_fit)

    expected_counts = (
        X_eta_fit["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    assert (
        pipeline.named_steps["features"].freq_counts_
        == expected_counts
    )

    print(
        "Random Forest frequency isolation: PASSED"
    )

    val_predictions = pipeline.predict(X_eta_val)

    val_rmse = root_mean_squared_error(
        y_eta_val,
        val_predictions
    )

    val_r2 = r2_score(
        y_eta_val,
        val_predictions
    )

    fitted_model = pipeline.named_steps["model"]

    oob_r2 = fitted_model.oob_score_

    print("\nRandom Forest evaluation:")
    print(f"OOB R2: {oob_r2:.6f}")
    print(f"Validation R2: {val_r2:.6f}")
    print(f"Validation RMSE: {val_rmse:.6f}")
    print(f"Absolute R2 difference: {abs(oob_r2 - val_r2):.6f}")

    return pipeline, val_rmse, val_r2, oob_r2

def analyse_rf_importance(
    pipeline,
    X_eta_val,
    y_eta_val
):

    model = pipeline.named_steps["model"]

    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    impurity_values = model.feature_importances_

    assert len(feature_names) == len(impurity_values)

    assert np.isclose(impurity_values.sum(), 1.0)

    impurity_table = pd.DataFrame({
        "feature": feature_names,
        "importance": impurity_values
    })

    impurity_table = impurity_table.sort_values(
        "importance",
        ascending=False
    )

    print("\nRandom Forest impurity-based importance:")

    print(
        impurity_table.head(5).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    X_val_transformed = pipeline[:-1].transform(
        X_eta_val
    )

    assert X_val_transformed.shape[1] == len(
        feature_names
    )

    assert np.isfinite(X_val_transformed).all()

    permutation_result = permutation_importance(
        estimator=model,
        X=X_val_transformed,
        y=y_eta_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=42,
        n_jobs=1
    )

    permutation_table = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": (
            permutation_result.importances_mean
        ),
        "importance_std": (
            permutation_result.importances_std
        )
    })

    permutation_table = permutation_table.sort_values(
        "importance_mean",
        ascending=False
    )

    print("\nRandom Forest permutation importance:")

    print(
        permutation_table.head(5).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    impurity_top = set(
        impurity_table.head(5)["feature"]
    )

    permutation_top = set(
        permutation_table.head(5)["feature"]
    )

    common_features = (
        impurity_top & permutation_top
    )

    print("\nFeature importance comparison:")

    print("Total transformed features:", len(feature_names))

    print(
        "Common features in both top-five lists:",
        len(common_features)
    )

    for feature in sorted(common_features):
        print(feature)

    return impurity_table, permutation_table

def evaluate_xgboost(
    X_eta_fit,
    y_eta_fit,
    X_eta_val,
    y_eta_val,
    freq_counts
):

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=1.0,
        eval_metric="rmse",
        early_stopping_rounds=30,
        tree_method="hist",
        random_state=42,
        n_jobs=1
    )

    pipeline = build_model_pipeline(
        model=model,
        freq_counts=None,
        linear_family=False
    )

    preprocessing_pipeline = pipeline[:-1]

    X_fit_transformed = (
        preprocessing_pipeline.fit_transform(
            X_eta_fit,
            y_eta_fit
        )
    )

    expected_counts = (
        X_eta_fit["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    assert (
        preprocessing_pipeline.named_steps[
            "features"
        ].freq_counts_
        == expected_counts
    )

    print(
        "XGBoost frequency isolation: PASSED"
    )

    X_val_transformed = (
        preprocessing_pipeline.transform(
            X_eta_val
        )
    )

    assert X_fit_transformed.shape[1] == (
        X_val_transformed.shape[1]
    )

    assert np.isfinite(X_fit_transformed).all()
    assert np.isfinite(X_val_transformed).all()

    print("\nXGBoost preprocessing verification:")
    print("Fitting shape:", X_fit_transformed.shape)
    print("Validation shape:", X_val_transformed.shape)

    print("\nTraining XGBoost with early stopping...")

    model.fit(
        X_fit_transformed,
        y_eta_fit,
        eval_set=[
            (X_fit_transformed, y_eta_fit),
            (X_val_transformed, y_eta_val)
        ],
        verbose=50
    )

    fitted_pipeline = Pipeline(
        steps=preprocessing_pipeline.steps + [
            ("model", model)
        ]
    )

    val_predictions = fitted_pipeline.predict(
        X_eta_val
    )

    val_rmse = root_mean_squared_error(
        y_eta_val,
        val_predictions
    )

    val_r2 = r2_score(
        y_eta_val,
        val_predictions
    )

    best_iteration = model.best_iteration

    best_score = model.best_score

    trained_rounds = (
        model.get_booster().num_boosted_rounds()
    )

    assert np.isfinite(val_predictions).all()

    assert np.isclose(
        val_rmse,
        best_score,
        atol=1e-5
    )

    assert np.allclose(
        val_predictions,
        model.predict(X_val_transformed)
    )

    print("\nXGBoost evaluation:")
    print("Best iteration (zero-based):", best_iteration)
    print("Optimal boosting rounds:", best_iteration + 1)
    print("Total trained rounds:", trained_rounds)
    print(f"Best recorded RMSE: {best_score:.6f}")
    print(f"Validation RMSE: {val_rmse:.6f}")
    print(f"Validation R2: {val_r2:.6f}")

    if trained_rounds < model.n_estimators:
        print("Early stopping triggered.")
    else:
        print("Maximum boosting rounds reached.")

    history = model.evals_result()

    learning_history = pd.DataFrame({
        "iteration": np.arange(
            len(history["validation_0"]["rmse"])
        ),
        "train_rmse": (
            history["validation_0"]["rmse"]
        ),
        "val_rmse": (
            history["validation_1"]["rmse"]
        )
    })

    print("\nFinal five boosting iterations:")

    print(
        learning_history.tail(5).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    return (
        fitted_pipeline,
        val_rmse,
        val_r2,
        best_iteration,
        learning_history
    )