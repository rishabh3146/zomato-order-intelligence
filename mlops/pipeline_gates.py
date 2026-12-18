import argparse

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    root_mean_squared_error,
    average_precision_score,
    precision_recall_curve,
    auc,
)

from src.eta_artifact import load_eta_pipeline
from src.cancel_final import load_threshold_config

EXPECTED_FEATURE_COUNT = 31

DEFAULT_MINORITY_SHARE = 0.05

MIN_ETA_RMSE_IMPROVEMENT = 0.30

MIN_CANCEL_PR_AUC_MULTIPLIER = 2.0

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "train.csv"

TEST_PATH = ROOT / "data" / "test.csv"

CANCEL_MODEL_PATH = (
    ROOT / "models" / "cancel_pipeline.joblib"
)

CANCEL_THRESHOLD_PATH = (
    ROOT / "models" / "cancel_threshold.json"
)


@dataclass
class GateResult:
    """Structured result for an independent release gate."""

    name: str

    checks: list[tuple[str, bool, str]] = field(
        default_factory=list
    )

    def add_check(self, name, passed, reason):

        self.checks.append(
            (
                name,
                bool(passed),
                str(reason),
            )
        )

    @property
    def passed(self):

        return bool(self.checks) and all(
            passed
            for _, passed, _ in self.checks
        )

    @property
    def failures(self):

        return [
            name
            for name, passed, _ in self.checks
            if not passed
        ]


def print_gate_result(result):

    print("\n" + "=" * 70)
    print(result.name)
    print("=" * 70)

    for name, passed, reason in result.checks:

        status = "PASS" if passed else "FAIL"

        print(
            f"[{status}] {name}: {reason}"
        )

    print(
        f"\nGate result: "
        f"{'PASS' if result.passed else 'FAIL'}"
    )

    if result.failures:

        print(
            "Failed checks:",
            ", ".join(result.failures),
        )


def data_quality_gate(
    train,
    pipelines,
    min_minority_share=DEFAULT_MINORITY_SHARE,
):

    """Check training data using the original fitted pipelines."""

    if not 0 <= min_minority_share <= 0.5:

        raise ValueError(
            "Minority-share threshold must be between 0 and 0.5."
        )

    result = GateResult(
        name="Gate 1 — Data Quality"
    )

    # Check training data availability.

    result.add_check(
        "Training observations",
        len(train) > 0,
        f"rows={len(train)}",
    )

    # Check cancellation target.

    if "cancelled" not in train.columns:

        result.add_check(
            "Binary cancellation target",
            False,
            "Required target column is missing.",
        )

        result.add_check(
            "Minority-class share",
            False,
            "Cannot calculate share without target.",
        )

    else:

        target = train["cancelled"]

        binary_target = (
            target.notna().all()
            and set(target.unique()) == {0, 1}
        )

        result.add_check(
            "Binary cancellation target",
            binary_target,
            (
                f"missing={target.isna().sum()}, "
                f"classes={target.nunique()}"
            ),
        )

        if binary_target:

            minority_share = float(
                target.value_counts(normalize=True)
                .min()
            )

            result.add_check(
                "Minority-class share",
                minority_share >= min_minority_share,
                (
                    f"observed={minority_share:.6%}, "
                    f"required={min_minority_share:.2%}"
                ),
            )

        else:

            result.add_check(
                "Minority-class share",
                False,
                "Requires a valid binary target.",
            )

    # Check both fitted predictive pipelines.

    for name in ["ETA", "Cancellation"]:

        if name not in pipelines:

            result.add_check(
                f"{name} pipeline availability",
                False,
                "Required pipeline is missing.",
            )

            continue

        pipeline = pipelines[name]

        try:

            X = train[
                list(pipeline.feature_names_in_)
            ].copy()

            engineered = (
                pipeline.named_steps["features"]
                .transform(X)
            )

            preprocessor = (
                pipeline.named_steps["preprocessor"]
            )

            transformed = preprocessor.transform(
                engineered
            )

            if hasattr(transformed, "toarray"):

                transformed = transformed.toarray()

            transformed = np.asarray(
                transformed
            )

            feature_names = (
                preprocessor.get_feature_names_out()
            )

            actual_feature_count = (
                transformed.shape[1]
            )

            estimator_feature_count = (
                pipeline.named_steps["model"]
                .n_features_in_
            )

            # Missing values after fitted imputation.

            missing_count = int(
                np.isnan(transformed).sum()
            )

            result.add_check(
                f"{name} missing values after imputation",
                missing_count == 0,
                f"missing={missing_count}",
            )

            # Additional non-finite value protection.

            infinite_count = int(
                np.isinf(transformed).sum()
            )

            result.add_check(
                f"{name} infinite feature values",
                infinite_count == 0,
                f"infinite={infinite_count}",
            )

            # Exact expected feature count.

            feature_count_valid = (
                actual_feature_count
                == EXPECTED_FEATURE_COUNT
                == estimator_feature_count
                == len(feature_names)
            )

            result.add_check(
                f"{name} feature count",
                feature_count_valid,
                (
                    f"actual={actual_feature_count}, "
                    f"expected={EXPECTED_FEATURE_COUNT}, "
                    f"estimator={estimator_feature_count}"
                ),
            )

            # Check for constant transformed features.

            if not len(transformed):

                result.add_check(
                    f"{name} constant features",
                    False,
                    "No transformed observations.",
                )

            elif not np.isfinite(transformed).all():

                result.add_check(
                    f"{name} constant features",
                    False,
                    "Cannot reliably check non-finite features.",
                )

            else:

                constant_mask = (
                    np.ptp(transformed, axis=0) == 0
                )

                constant_features = (
                    feature_names[constant_mask].tolist()
                )

                result.add_check(
                    f"{name} constant features",
                    not constant_features,
                    (
                        f"count={len(constant_features)}, "
                        f"features={constant_features}"
                    ),
                )

        except Exception as exc:

            result.add_check(
                f"{name} preprocessing",
                False,
                f"{type(exc).__name__}: {exc}",
            )

    return result


def generate_test_predictions(test, pipelines):
    """Generate predictions using the existing fitted models."""

    eta_pipeline = pipelines["ETA"]

    cancel_pipeline = pipelines["Cancellation"]

    eta_input = test[
        list(eta_pipeline.feature_names_in_)
    ].copy()

    cancel_input = test[
        list(cancel_pipeline.feature_names_in_)
    ].copy()

    eta_predictions = np.asarray(
        eta_pipeline.predict(eta_input),
        dtype=float,
    )

    cancel_probabilities = np.asarray(
        cancel_pipeline.predict_proba(
            cancel_input
        )[:, 1],
        dtype=float,
    )

    return eta_predictions, cancel_probabilities


def model_quality_gate(
    train,
    test,
    eta_predictions,
    cancel_probabilities,
):

    """Evaluate predictive performance against release thresholds."""

    result = GateResult(
        name="Gate 2 — Model Quality"
    )

    eta_predictions = np.asarray(
        eta_predictions,
        dtype=float,
    )

    cancel_probabilities = np.asarray(
        cancel_probabilities,
        dtype=float,
    )

    # ETA prediction validity.

    eta_shape_valid = (
        eta_predictions.shape == (len(test),)
        and len(test) > 0
    )

    result.add_check(
        "ETA prediction count",
        eta_shape_valid,
        (
            f"shape={eta_predictions.shape}, "
            f"expected=({len(test)},)"
        ),
    )

    eta_finite = bool(
        np.isfinite(eta_predictions).all()
    )

    result.add_check(
        "ETA finite predictions",
        eta_finite,
        f"finite={eta_finite}",
    )

    # ETA performance against the training-mean baseline.

    if eta_shape_valid and eta_finite:

        actual_eta = test[
            "delivery_time_min"
        ].to_numpy(dtype=float)

        baseline_predictions = np.full(
            len(test),
            train["delivery_time_min"].mean(),
        )

        baseline_rmse = float(
            root_mean_squared_error(
                actual_eta,
                baseline_predictions,
            )
        )

        model_rmse = float(
            root_mean_squared_error(
                actual_eta,
                eta_predictions,
            )
        )

        if baseline_rmse > 0:

            improvement = (
                1 - model_rmse / baseline_rmse
            )

            result.add_check(
                "ETA RMSE improvement",
                improvement >= MIN_ETA_RMSE_IMPROVEMENT,
                (
                    f"baseline_rmse={baseline_rmse:.9f}, "
                    f"model_rmse={model_rmse:.9f}, "
                    f"improvement={improvement:.6%}, "
                    f"required={MIN_ETA_RMSE_IMPROVEMENT:.2%}"
                ),
            )

        else:

            result.add_check(
                "ETA RMSE improvement",
                False,
                "Baseline RMSE must be positive.",
            )

    else:

        result.add_check(
            "ETA RMSE improvement",
            False,
            "Cannot evaluate invalid ETA predictions.",
        )

    # Cancellation probability validity.

    cancel_shape_valid = (
        cancel_probabilities.shape == (len(test),)
        and len(test) > 0
    )

    result.add_check(
        "Cancellation probability count",
        cancel_shape_valid,
        (
            f"shape={cancel_probabilities.shape}, "
            f"expected=({len(test)},)"
        ),
    )

    nan_count = int(
        np.isnan(cancel_probabilities).sum()
    )

    result.add_check(
        "Cancellation NaN probabilities",
        nan_count == 0,
        f"nan_count={nan_count}",
    )

    probabilities_valid = bool(
        np.isfinite(cancel_probabilities).all()
        and np.all(
            (cancel_probabilities >= 0)
            & (cancel_probabilities <= 1)
        )
    )

    result.add_check(
        "Cancellation probability validity",
        probabilities_valid,
        "Probabilities must be finite and within [0, 1].",
    )

    # Cancellation target validity.

    actual_cancel = test["cancelled"]

    target_valid = (
        actual_cancel.notna().all()
        and set(actual_cancel.unique()) == {0, 1}
    )

    result.add_check(
        "Cancellation test target",
        target_valid,
        (
            f"missing={actual_cancel.isna().sum()}, "
            f"classes={actual_cancel.nunique()}"
        ),
    )

    # Cancellation precision-recall performance.

    if (
        cancel_shape_valid
        and probabilities_valid
        and target_valid
    ):

        positive_rate = float(
            actual_cancel.mean()
        )

        required_pr_auc = (
            MIN_CANCEL_PR_AUC_MULTIPLIER
            * positive_rate
        )

        precision, recall, _ = (
            precision_recall_curve(
                actual_cancel,
                cancel_probabilities,
            )
        )

        pr_auc = float(
            auc(recall, precision)
        )

        average_precision = float(
            average_precision_score(
                actual_cancel,
                cancel_probabilities,
            )
        )

        result.add_check(
            "Cancellation PR-AUC",
            pr_auc >= required_pr_auc,
            (
                f"pr_auc={pr_auc:.9f}, "
                f"average_precision={average_precision:.9f}, "
                f"positive_rate={positive_rate:.9f}, "
                f"required={required_pr_auc:.9f}, "
                f"multiplier={pr_auc / positive_rate:.6f}"
            ),
        )

    else:

        result.add_check(
            "Cancellation PR-AUC",
            False,
            "Cannot evaluate invalid probabilities or targets.",
        )

    return result


def generate_cancel_flags(
    probabilities,
    threshold,
):

    """Apply the saved cancellation decision rule."""

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    threshold = float(threshold)

    if not np.isfinite(threshold):

        raise ValueError(
            "Cancellation threshold must be finite."
        )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Cancellation threshold must be within [0, 1]."
        )

    if (
        probabilities.ndim != 1
        or probabilities.size == 0
    ):

        raise ValueError(
            "Expected a non-empty probability vector."
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Cancellation probabilities must be finite."
        )

    if not np.all(
        (probabilities >= 0)
        & (probabilities <= 1)
    ):

        raise ValueError(
            "Cancellation probabilities must be within [0, 1]."
        )

    return (
        probabilities > threshold
    ).astype(int)


def output_quality_gate(
    eta_predictions,
    cancel_flags,
    expected_count,
):

    """Validate the final predictive outputs."""

    result = GateResult(
        name="Gate 3 — Output Quality"
    )

    eta_predictions = np.asarray(
        eta_predictions,
        dtype=float,
    )

    cancel_flags = np.asarray(
        cancel_flags
    )

    # ETA output count.

    eta_shape_valid = (
        expected_count > 0
        and eta_predictions.shape == (expected_count,)
    )

    result.add_check(
        "ETA output count",
        eta_shape_valid,
        (
            f"shape={eta_predictions.shape}, "
            f"expected=({expected_count},)"
        ),
    )

    # ETA output validity.

    non_finite_count = int(
        (~np.isfinite(eta_predictions)).sum()
    )

    result.add_check(
        "ETA finite outputs",
        non_finite_count == 0,
        f"non_finite={non_finite_count}",
    )

    # ETA predictions must be strictly positive.

    non_positive_count = int(
        (eta_predictions <= 0).sum()
    )

    positive_eta = (
        eta_predictions.size > 0
        and non_finite_count == 0
        and non_positive_count == 0
    )

    minimum_eta = (
        float(eta_predictions.min())
        if eta_predictions.size
        else None
    )

    result.add_check(
        "Positive ETA predictions",
        positive_eta,
        (
            f"non_positive={non_positive_count}, "
            f"minimum_eta={minimum_eta}"
        ),
    )

    # Cancellation output count.

    cancel_shape_valid = (
        expected_count > 0
        and cancel_flags.shape == (expected_count,)
    )

    result.add_check(
        "Cancellation output count",
        cancel_shape_valid,
        (
            f"shape={cancel_flags.shape}, "
            f"expected=({expected_count},)"
        ),
    )

    # Cancellation labels must contain only 0 or 1.

    valid_labels = np.isin(
        cancel_flags,
        [0, 1],
    )

    invalid_count = int(
        (~valid_labels).sum()
    )

    binary_labels = (
        cancel_flags.size > 0
        and invalid_count == 0
    )

    result.add_check(
        "Binary cancellation labels",
        binary_labels,
        (
            f"invalid_labels={invalid_count}, "
            f"unique_labels={np.unique(cancel_flags).tolist()}"
        ),
    )

    return result

def load_release_resources():

    """Load existing datasets, fitted models and threshold."""

    train = pd.read_csv(
        TRAIN_PATH
    )

    test = pd.read_csv(
        TEST_PATH
    )

    pipelines = {
        "ETA": load_eta_pipeline(),

        "Cancellation": joblib.load(
            CANCEL_MODEL_PATH
        ),
    }

    threshold_config = load_threshold_config(
        CANCEL_THRESHOLD_PATH,
        TRAIN_PATH,
    )

    threshold = float(
        threshold_config["threshold"]
    )

    return train, test, pipelines, threshold


def failed_gate(name, check, reason):

    """Create a failed gate result when evaluation cannot proceed."""

    result = GateResult(name=name)

    result.add_check(
        check,
        False,
        reason,
    )

    return result


def run_release_gates(
    train,
    test,
    pipelines,
    threshold,
    min_minority_share=DEFAULT_MINORITY_SHARE,
):

    """Evaluate the three independent release gates."""

    results = []

    # Gate 1 — Data Quality.

    try:

        data_result = data_quality_gate(
            train,
            pipelines,
            min_minority_share=min_minority_share,
        )

    except Exception as exc:

        data_result = failed_gate(
            "Gate 1 — Data Quality",
            "Data-quality evaluation",
            f"{type(exc).__name__}: {exc}",
        )

    results.append(data_result)

    # Generate held-out predictions once for Gates 2 and 3.

    try:

        eta_predictions, cancel_probabilities = (
            generate_test_predictions(
                test,
                pipelines,
            )
        )

    except Exception as exc:

        reason = (
            f"{type(exc).__name__}: {exc}"
        )

        results.append(
            failed_gate(
                "Gate 2 — Model Quality",
                "Prediction generation",
                reason,
            )
        )

        results.append(
            failed_gate(
                "Gate 3 — Output Quality",
                "Prediction availability",
                "Output evaluation requires valid predictions.",
            )
        )

        return results

    # Gate 2 — Model Quality.

    try:

        model_result = model_quality_gate(
            train,
            test,
            eta_predictions,
            cancel_probabilities,
        )

    except Exception as exc:

        model_result = failed_gate(
            "Gate 2 — Model Quality",
            "Model-quality evaluation",
            f"{type(exc).__name__}: {exc}",
        )

    results.append(model_result)

    # Gate 3 — Output Quality.

    try:

        cancel_flags = generate_cancel_flags(
            cancel_probabilities,
            threshold,
        )

        output_result = output_quality_gate(
            eta_predictions,
            cancel_flags,
            expected_count=len(test),
        )

    except Exception as exc:

        output_result = failed_gate(
            "Gate 3 — Output Quality",
            "Output-quality evaluation",
            f"{type(exc).__name__}: {exc}",
        )

    results.append(output_result)

    return results

def main(argv=None):

    parser = argparse.ArgumentParser(
        description=(
            "Zomato Order Intelligence release gates."
        )
    )

    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=DEFAULT_MINORITY_SHARE,
        help=(
            "Minimum minority-class share. "
            "Default: 0.05."
        ),
    )

    parser.add_argument(
        "--simulate-constant-feature",
        action="store_true",
        help=(
            "Set items to a constant in an in-memory "
            "training-data copy to verify release rejection."
        ),
    )

    args = parser.parse_args(argv)

    if not 0 <= args.min_minority_share <= 0.5:

        parser.error(
            "Minority-share threshold must be between 0 and 0.5."
        )

    print("=" * 70)
    print("ZOMATO ORDER INTELLIGENCE — RELEASE GATES")
    print("=" * 70)

    print(
        "Minority-share requirement:",
        f"{args.min_minority_share:.2%}",
    )

    try:

        train, test, pipelines, threshold = (
            load_release_resources()
        )

        print("\nRelease resources loaded successfully.")

        print("Training rows:", len(train))

        print("Test rows:", len(test))

        print("Cancellation threshold:", threshold)

    except Exception as exc:

        print(
            "\nResource loading failed:",
            f"{type(exc).__name__}: {exc}",
        )

        print("\nRELEASE DECISION: BLOCKED")

        return 1

    if args.simulate_constant_feature:

        train = train.copy(deep=True)

        train["items"] = 1

        print(
            "\nDELIBERATE FAILURE: "
            "items set to a constant in a training-data copy."
        )

    results = run_release_gates(
        train,
        test,
        pipelines,
        threshold,
        min_minority_share=args.min_minority_share,
    )

    for result in results:

        print_gate_result(result)

    passed_count = sum(
        result.passed
        for result in results
    )

    approved = (
        len(results) == 3
        and passed_count == 3
    )

    print("\n" + "=" * 70)
    print("RELEASE GATE SUMMARY")
    print("=" * 70)

    for result in results:

        status = (
            "PASS" if result.passed else "FAIL"
        )

        print(
            f"{result.name}: {status}"
        )

    print(
        f"\nGates passed: {passed_count}/{len(results)}"
    )

    if approved:

        print("RELEASE DECISION: APPROVED")

        return 0

    print("RELEASE DECISION: BLOCKED")

    return 1


if __name__ == "__main__":

    raise SystemExit(main())