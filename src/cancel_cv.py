import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from xgboost import XGBClassifier

from src.frequency_transformer import (
    RestaurantFrequencyTransformer
)

from src.preprocessing import build_preprocessor

from src.cancel_models import (
    RANDOM_STATE,
    build_cancel_pipeline,
    prepare_classification_data
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

N_SPLITS = 5


def build_cv_folds(X, y):

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    return list(cv.split(X, y))

def build_smote_pipeline():

    return Pipeline(
        steps=[
            (
                "features",
                RestaurantFrequencyTransformer()
            ),
            (
                "preprocessor",
                build_preprocessor(
                    linear_family=True
                )
            ),
            (
                "smote",
                SMOTE(
                    random_state=RANDOM_STATE
                )
            ),
            (
                "model",
                LogisticRegression()
            )
        ]
    )

def calculate_scale_pos_weight(y):

    negative_count = int((y == 0).sum())
    positive_count = int((y == 1).sum())

    assert negative_count > 0
    assert positive_count > 0

    return negative_count / positive_count

def build_cv_models(y_fold_train):

    scale_pos_weight = (
        calculate_scale_pos_weight(
            y_fold_train
        )
    )

    models = {

        "Default Logistic Regression":
            build_cancel_pipeline(
                model=LogisticRegression()
            ),

        "Balanced Logistic Regression":
            build_cancel_pipeline(
                model=LogisticRegression(
                    class_weight="balanced"
                )
            ),

        "SMOTE Logistic Regression":
            build_smote_pipeline(),

        "Balanced Random Forest":
            build_cancel_pipeline(
                model=RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=1
                ),
                linear_family=False
            ),

        "Weighted XGBoost":
            build_cancel_pipeline(
                model=XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    scale_pos_weight=scale_pos_weight,
                    random_state=RANDOM_STATE,
                    tree_method="hist",
                    n_jobs=1
                ),
                linear_family=False
            )
    }

    return models

def evaluate_cv_fold(
    pipeline,
    X_val,
    y_val
):

    predictions = pipeline.predict(X_val)

    assert list(pipeline.classes_) == [0, 1]

    probabilities = pipeline.predict_proba(
        X_val
    )[:, 1]

    assert len(predictions) == len(y_val)
    assert len(probabilities) == len(y_val)

    assert np.isfinite(probabilities).all()

    assert np.all(
        (probabilities >= 0) &
        (probabilities <= 1)
    )

    metrics = {

        "precision": precision_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "average_precision":
            average_precision_score(
                y_val,
                probabilities
            ),

        "roc_auc": roc_auc_score(
            y_val,
            probabilities
        )
    }

    return metrics, probabilities

def validate_fold_pipeline(
    pipeline,
    X_fold_train,
    y_fold_train
):

    feature_transformer = (
        pipeline.named_steps["features"]
    )

    assert isinstance(
        feature_transformer,
        RestaurantFrequencyTransformer
    )

    expected_frequencies = (
        X_fold_train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    assert (
        feature_transformer.freq_counts_
        == expected_frequencies
    ), "Frequency encoding leakage detected"

    if "smote" in pipeline.named_steps:

        sampler = pipeline.named_steps["smote"]

        negative_count = int(
            (y_fold_train == 0).sum()
        )

        positive_count = int(
            (y_fold_train == 1).sum()
        )

        synthetic_count = int(
            sum(sampler.sampling_strategy_.values())
        )

        assert synthetic_count == (
            negative_count - positive_count
        ), "Unexpected SMOTE sample count"

    model = pipeline.named_steps["model"]

    if isinstance(model, XGBClassifier):

        expected_weight = (
            calculate_scale_pos_weight(
                y_fold_train
            )
        )

        assert np.isclose(
            model.scale_pos_weight,
            expected_weight
        ), "Incorrect XGBoost class weight"

def run_cross_validation(train):

    X, y = prepare_classification_data(train)

    folds = build_cv_folds(X, y)

    results = []

    oof_predictions = {}

    validation_counts = np.zeros(
        len(X),
        dtype=int
    )

    for fold_number, (
        train_idx,
        val_idx
    ) in enumerate(folds, start=1):

        print(f"\nFold {fold_number}/{N_SPLITS}")
        print("=" * 60)

        assert len(
            np.intersect1d(train_idx, val_idx)
        ) == 0

        X_fold_train = X.iloc[train_idx]
        y_fold_train = y.iloc[train_idx]

        X_fold_val = X.iloc[val_idx]
        y_fold_val = y.iloc[val_idx]

        validation_counts[val_idx] += 1

        print(
            "Training samples:",
            len(X_fold_train)
        )

        print(
            "Validation samples:",
            len(X_fold_val)
        )

        models = build_cv_models(
            y_fold_train
        )

        for name, pipeline in models.items():

            print(f"\nTraining: {name}")

            pipeline.fit(
                X_fold_train,
                y_fold_train
            )

            validate_fold_pipeline(
                pipeline,
                X_fold_train,
                y_fold_train
            )

            metrics, probabilities = (
                evaluate_cv_fold(
                    pipeline,
                    X_fold_val,
                    y_fold_val
                )
            )

            if name not in oof_predictions:

                oof_predictions[name] = np.full(
                    len(X),
                    np.nan
                )

            assert np.isnan(
                oof_predictions[name][val_idx]
            ).all()

            oof_predictions[name][val_idx] = (
                probabilities
            )

            results.append({
                "model": name,
                "fold": fold_number,
                **metrics
            })

            print(
                f"Precision: "
                f"{metrics['precision']:.4f}"
            )

            print(
                f"Recall: "
                f"{metrics['recall']:.4f}"
            )

            print(
                f"F1: "
                f"{metrics['f1']:.4f}"
            )

            print(
                f"Average precision: "
                f"{metrics['average_precision']:.4f}"
            )

            print(
                f"ROC-AUC: "
                f"{metrics['roc_auc']:.4f}"
            )

            print("Fold validation passed.")

    assert np.all(validation_counts == 1)

    assert len(results) == 25

    assert len(oof_predictions) == 5

    for name, probabilities in (
        oof_predictions.items()
    ):

        assert np.isfinite(
            probabilities
        ).all(), f"Missing OOF predictions: {name}"

        assert len(probabilities) == len(X)

    results_df = pd.DataFrame(results)

    print("\nAll cross-validation assertions passed.")

    return results_df, oof_predictions

def summarize_cv_results(results_df):

    summary = (
        results_df
        .groupby("model", sort=False)
        .agg(
            folds=("fold", "count"),

            precision_mean=(
                "precision", "mean"
            ),

            recall_mean=(
                "recall", "mean"
            ),

            f1_mean=(
                "f1", "mean"
            ),

            ap_mean=(
                "average_precision", "mean"
            ),

            ap_std=(
                "average_precision",
                lambda values: np.std(
                    values.to_numpy(),
                    ddof=0
                )
            ),

            roc_auc_mean=(
                "roc_auc", "mean"
            )
        )
        .reset_index()
    )

    assert len(summary) == 5

    assert (
        summary["folds"] == N_SPLITS
    ).all()

    summary = (
        summary
        .sort_values(
            "ap_mean",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return summary

def select_cv_model(summary):

    best = summary.iloc[0]

    runner_up = summary.iloc[1]

    ap_difference = (
        best["ap_mean"] -
        runner_up["ap_mean"]
    )

    near_tie = (
        ap_difference < best["ap_std"]
    )

    print("\nModel Selection")
    print("=" * 60)

    print(
        "Highest mean AP model:",
        best["model"]
    )

    print(
        f"Mean CV AP: "
        f"{best['ap_mean']:.4f}"
    )

    print(
        f"CV AP standard deviation: "
        f"{best['ap_std']:.4f}"
    )

    print(
        "\nRunner-up:",
        runner_up["model"]
    )

    print(
        f"Runner-up mean AP: "
        f"{runner_up['ap_mean']:.4f}"
    )

    print(
        f"Runner-up AP standard deviation: "
        f"{runner_up['ap_std']:.4f}"
    )

    print(
        f"\nMean AP difference: "
        f"{ap_difference:.4f}"
    )

    if near_tie:

        print(
            "Near-tie detected: mean AP difference "
            "is smaller than the leading model's "
            "fold standard deviation."
        )

        print(
            "The leading model is selected by the "
            "specified mean AP criterion, but a "
            "clear performance advantage has not "
            "been established."
        )

    else:

        print(
            "Mean AP difference is not smaller "
            "than the leading model's fold "
            "standard deviation."
        )

    return best["model"]
