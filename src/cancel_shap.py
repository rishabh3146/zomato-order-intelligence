import numpy as np
import pandas as pd
import shap

from scipy.special import expit

from src.cancel_models import (
    prepare_classification_data
)

from src.cancel_cv import (
    build_cv_models,
    calculate_scale_pos_weight,
    validate_fold_pipeline
)

def fit_shap_model(train):

    X_train, y_train = (
        prepare_classification_data(train)
    )

    models = build_cv_models(y_train)

    pipeline = models["Weighted XGBoost"]

    expected_weight = (
        calculate_scale_pos_weight(y_train)
    )

    pipeline.fit(
        X_train,
        y_train
    )

    validate_fold_pipeline(
        pipeline,
        X_train,
        y_train
    )

    model = pipeline.named_steps["model"]

    actual_weight = model.get_params()[
        "scale_pos_weight"
    ]

    assert np.isclose(
        actual_weight,
        expected_weight
    )

    assert list(pipeline.classes_) == [0, 1]

    print("\nSHAP Model Configuration")
    print("=" * 50)

    print("Model: Weighted XGBoost")

    print("Training observations:",
          len(X_train))

    print("Negative observations:",
          int((y_train == 0).sum()))

    print("Positive observations:",
          int((y_train == 1).sum()))

    print(
        f"Scale positive weight: "
        f"{actual_weight:.8f}"
    )

    print("Training preprocessing validation passed.")

    return pipeline

def prepare_shap_inputs(
    pipeline,
    test
):

    X_test, y_test = (
        prepare_classification_data(test)
    )

    engineered = (
        pipeline
        .named_steps["features"]
        .transform(X_test)
    )

    preprocessor = (
        pipeline.named_steps["preprocessor"]
    )

    transformed = preprocessor.transform(
        engineered
    )

    feature_names = (
        preprocessor
        .get_feature_names_out()
        .tolist()
    )

    transformed = np.asarray(
        transformed,
        dtype=np.float64
    )

    model = pipeline.named_steps["model"]

    assert transformed.shape[0] == len(X_test)

    assert transformed.shape[1] == len(
        feature_names
    )

    assert transformed.shape[1] == (
        model.n_features_in_
    )

    assert len(feature_names) == len(
        set(feature_names)
    )

    assert np.isfinite(transformed).all()

    direct_probabilities = (
        model.predict_proba(
            transformed
        )[:, 1]
    )

    pipeline_probabilities = (
        pipeline.predict_proba(
            X_test
        )[:, 1]
    )

    assert np.allclose(
        direct_probabilities,
        pipeline_probabilities,
        atol=1e-7,
        rtol=0
    )

    print("\nSHAP Input Preparation")
    print("=" * 50)

    print("Raw test input shape:",
          X_test.shape)

    print("Transformed test shape:",
          transformed.shape)

    print("Transformed feature count:",
          len(feature_names))

    print("\nTransformed features:")

    for index, name in enumerate(
        feature_names,
        start=1
    ):

        print(f"{index:02d}. {name}")

    print("\nPipeline probability consistency passed.")

    return (
        transformed,
        feature_names,
        y_test.to_numpy(),
        pipeline_probabilities
    )

def compute_shap_values(
    pipeline,
    transformed,
    feature_names
):

    model = pipeline.named_steps["model"]

    explainer = shap.TreeExplainer(
        model,
        model_output="raw",
        feature_perturbation="tree_path_dependent",
        feature_names=feature_names
    )

    explanation = explainer(
        transformed
    )

    values = np.asarray(
        explanation.values,
        dtype=np.float64
    )

    base_values = np.asarray(
        explanation.base_values,
        dtype=np.float64
    )

    raw_margins = np.asarray(
        model.predict(
            transformed,
            output_margin=True
        ),
        dtype=np.float64
    )

    probabilities = model.predict_proba(
        transformed
    )[:, 1]

    assert values.shape == transformed.shape

    assert base_values.shape == (
        transformed.shape[0],
    )

    assert raw_margins.shape == (
        transformed.shape[0],
    )

    assert np.isfinite(values).all()

    assert np.isfinite(base_values).all()

    assert np.isfinite(raw_margins).all()

    reconstructed = (
        base_values +
        values.sum(axis=1)
    )

    errors = np.abs(
        reconstructed - raw_margins
    )

    print("\nSHAP Computation")
    print("=" * 50)

    print("SHAP values shape:",
          values.shape)

    print("Base values shape:",
          base_values.shape)

    print("Raw margins shape:",
          raw_margins.shape)

    print(
        f"Mean additivity error: "
        f"{errors.mean():.12e}"
    )

    print(
        f"Maximum additivity error: "
        f"{errors.max():.12e}"
    )

    assert errors.max() <= 1e-4, (
        "SHAP additivity tolerance exceeded"
    )

    assert np.allclose(
        expit(raw_margins),
        probabilities,
        atol=1e-6,
        rtol=0
    )

    print(
        "SHAP additivity verified for "
        "all test observations."
    )

    print(
        "Raw margin-to-probability "
        "assertion passed."
    )

    return {
        "values": values,
        "base_values": base_values,
        "raw_margins": raw_margins,
        "reconstructed": reconstructed,
        "errors": errors
    }

def calculate_global_importance(
    values,
    feature_names
):

    assert values.ndim == 2

    assert values.shape[1] == len(
        feature_names
    )

    mean_absolute_shap = np.abs(
        values
    ).mean(axis=0)

    importance = pd.DataFrame({
        "feature": feature_names,

        "mean_absolute_shap":
            mean_absolute_shap
    })

    importance = (
        importance
        .sort_values(
            by=[
                "mean_absolute_shap",
                "feature"
            ],
            ascending=[
                False,
                True
            ]
        )
        .reset_index(drop=True)
    )

    importance.insert(
        0,
        "rank",
        np.arange(
            1,
            len(importance) + 1
        )
    )

    assert (
        importance["mean_absolute_shap"] >= 0
    ).all()

    assert importance[
        "mean_absolute_shap"
    ].is_monotonic_decreasing

    print("\nGlobal SHAP Feature Importance")
    print("=" * 60)

    print(
        importance
        .round(6)
        .to_string(index=False)
    )

    print("\nTop Five Features")
    print("=" * 60)

    print(
        importance.head(5)
        .round(6)
        .to_string(index=False)
    )

    return importance

def select_representative_orders(
    probabilities
):

    probabilities = np.asarray(
        probabilities
    )

    assert probabilities.ndim == 1

    assert np.isfinite(probabilities).all()

    assert len(probabilities) >= 3

    median_probability = np.median(
        probabilities
    )

    selected = {
        "Highest Risk": int(
            np.argmax(probabilities)
        ),

        "Near Median Risk": int(
            np.argmin(
                np.abs(
                    probabilities -
                    median_probability
                )
            )
        ),

        "Lowest Risk": int(
            np.argmin(probabilities)
        )
    }

    assert len(set(selected.values())) == 3

    print("\nRepresentative Orders")
    print("=" * 50)

    for label, index in selected.items():

        print(
            f"{label}: "
            f"row={index}, "
            f"probability="
            f"{probabilities[index]:.10f}"
        )

    return selected

def explain_representative_orders(
    test,
    transformed,
    feature_names,
    probabilities,
    shap_results,
    selected
):

    summaries = []

    contributions = []

    for label, index in selected.items():

        order_id = int(
            test.iloc[index]["order_id"]
        )

        actual = int(
            test.iloc[index]["cancelled"]
        )

        probability = float(
            probabilities[index]
        )

        base_value = float(
            shap_results["base_values"][index]
        )

        values = shap_results["values"][index]

        raw_margin = float(
            shap_results["raw_margins"][index]
        )

        shap_sum = float(
            values.sum()
        )

        reconstructed = (
            base_value + shap_sum
        )

        error = abs(
            reconstructed - raw_margin
        )

        assert error <= 1e-4

        feature_table = pd.DataFrame({
            "feature": feature_names,

            "feature_value":
                transformed[index],

            "shap_value":
                values
        })

        feature_table[
            "absolute_shap"
        ] = feature_table[
            "shap_value"
        ].abs()

        feature_table = (
            feature_table
            .sort_values(
                ["absolute_shap", "feature"],
                ascending=[False, True]
            )
            .reset_index(drop=True)
        )

        feature_table.insert(
            0,
            "rank",
            np.arange(
                1,
                len(feature_table) + 1
            )
        )

        feature_table.insert(
            0,
            "order_id",
            order_id
        )

        feature_table.insert(
            0,
            "risk_group",
            label
        )

        summaries.append({
            "risk_group": label,

            "test_row": index,

            "order_id": order_id,

            "actual_cancelled": actual,

            "predicted_probability":
                probability,

            "base_value": base_value,

            "shap_sum": shap_sum,

            "reconstructed_margin":
                reconstructed,

            "actual_raw_margin":
                raw_margin,

            "additivity_error":
                error
        })

        contributions.append(
            feature_table
        )

        print(f"\n{label}")
        print("=" * 60)

        print("Order ID:", order_id)

        print("Actual cancelled:", actual)

        print(
            f"Predicted probability: "
            f"{probability:.10f}"
        )

        print(
            f"Base value: "
            f"{base_value:.10f}"
        )

        print("\nTop three contributions:")

        print(
            feature_table[[
                "rank",
                "feature",
                "feature_value",
                "shap_value"
            ]]
            .head(3)
            .round(8)
            .to_string(index=False)
        )

        print(
            f"\nSum of all SHAP values: "
            f"{shap_sum:.10f}"
        )

        print(
            f"Base + SHAP sum: "
            f"{reconstructed:.10f}"
        )

        print(
            f"Actual raw margin: "
            f"{raw_margin:.10f}"
        )

        print(
            f"Additivity error: "
            f"{error:.12e}"
        )

        print("Local additivity assertion passed.")

    summary_df = pd.DataFrame(
        summaries
    )

    contribution_df = pd.concat(
        contributions,
        ignore_index=True
    )

    assert len(summary_df) == 3

    assert len(contribution_df) == (
        3 * len(feature_names)
    )

    assert summary_df[
        "order_id"
    ].is_unique

    return summary_df, contribution_df