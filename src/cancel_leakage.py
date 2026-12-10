from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_model_pipeline
)


TARGET = "cancelled"

LEAKAGE_FEATURES = [
    "refund_issued",
    "delivery_time_min"
]

RANDOM_STATE = 42

def build_leakage_pipeline(
    include_leakage=False
):

    model = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    )

    pipeline = build_model_pipeline(
        model=model,
        linear_family=True
    )

    if include_leakage:

        preprocessor = pipeline.named_steps[
            "preprocessor"
        ]

        updated_transformers = []

        for name, transformer, columns in (
            preprocessor.transformers
        ):

            if name == "numeric":

                columns = (
                    list(columns)
                    + LEAKAGE_FEATURES
                )

            updated_transformers.append(
                (name, transformer, columns)
            )

        preprocessor.set_params(
            transformers=updated_transformers
        )

    return pipeline

def run_leakage_experiment(train, test):

    y_train = train[TARGET].copy()
    y_test = test[TARGET].copy()

    leaky_pipeline = build_leakage_pipeline(
    include_leakage=True
)
    clean_pipeline = build_leakage_pipeline(
        include_leakage=False
        )

    X_train_leaky = train.drop(
        columns=[TARGET]
    )

    X_test_leaky = test.drop(
        columns=[TARGET]
    )

    X_train_clean = train.drop(
        columns=[TARGET] + LEAKAGE_FEATURES
    )

    X_test_clean = test.drop(
        columns=[TARGET] + LEAKAGE_FEATURES
    )

    leaky_pipeline = build_leakage_pipeline(
        include_leakage=True
    )

    clean_pipeline = build_leakage_pipeline(
        include_leakage=False
    )

    leaky_pipeline.fit(
        X_train_leaky,
        y_train
    )

    clean_pipeline.fit(
        X_train_clean,
        y_train
    )

    leaky_probabilities = (
        leaky_pipeline.predict_proba(
            X_test_leaky
        )[:, 1]
    )

    clean_probabilities = (
        clean_pipeline.predict_proba(
            X_test_clean
        )[:, 1]
    )

    leaky_auc = roc_auc_score(
        y_test,
        leaky_probabilities
    )

    clean_auc = roc_auc_score(
        y_test,
        clean_probabilities
    )

    auc_difference = leaky_auc - clean_auc

    print("\nTask 10: Deliberate leakage experiment")
    print("-" * 45)

    print(f"Leaky Logistic Regression ROC-AUC: "
          f"{leaky_auc:.4f}")

    print(f"Clean Logistic Regression ROC-AUC: "
          f"{clean_auc:.4f}")

    print(f"ROC-AUC difference: "
          f"{auc_difference:+.4f}")

    leaky_feature_names = (
        leaky_pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()
    )

    clean_feature_names = (
        clean_pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()
    )

    for feature in LEAKAGE_FEATURES:

        assert (
            f"numeric__{feature}"
            in leaky_feature_names
        ), f"Missing deliberate leakage: {feature}"

        assert (
            f"numeric__{feature}"
            not in clean_feature_names
        ), f"Leakage detected: {feature}"

        assert feature not in NUMERIC_FEATURES
        assert feature not in CATEGORICAL_FEATURES

        assert feature not in X_train_clean.columns
        assert feature not in X_test_clean.columns

    assert TARGET not in X_train_leaky.columns
    assert TARGET not in X_test_leaky.columns

    assert TARGET not in X_train_clean.columns
    assert TARGET not in X_test_clean.columns

    print("\nLeaky model transformed features:",
          len(leaky_feature_names))

    print("Clean model transformed features:",
          len(clean_feature_names))

    print("\nLeakage experiment validation passed.")