import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.cancel_models import (
    build_cancel_pipeline,
    prepare_classification_data
)

from src.cancel_cv import (
    build_cv_folds,
    validate_fold_pipeline
)

FALSE_NEGATIVE_COST = 120

FALSE_POSITIVE_COST = 15

DEFAULT_THRESHOLD = 0.5

THRESHOLDS = np.arange(5, 96) / 100

def calculate_business_cost(
    fn,
    fp,
    total_orders
):

    assert fn >= 0
    assert fp >= 0

    assert total_orders > 0

    assert fn + fp <= total_orders

    total_cost = (
        FALSE_NEGATIVE_COST * fn
        +
        FALSE_POSITIVE_COST * fp
    )

    cost_per_1000 = (
        total_cost / total_orders
    ) * 1000

    return {
        "total_cost_inr": total_cost,
        "cost_per_1000": cost_per_1000
    }

def evaluate_threshold(
    y_true,
    probabilities,
    threshold
):

    y_true = np.asarray(y_true)

    probabilities = np.asarray(
        probabilities
    )

    assert y_true.ndim == 1

    assert probabilities.ndim == 1

    assert len(y_true) == len(probabilities)

    assert set(np.unique(y_true)) == {0, 1}

    assert np.isfinite(probabilities).all()

    assert np.all(
        (probabilities >= 0) &
        (probabilities <= 1)
    )

    assert 0 <= threshold <= 1

    predictions = (
        probabilities > threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = (
        int(value)
        for value in cm.ravel()
    )

    costs = calculate_business_cost(
        fn,
        fp,
        len(y_true)
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    assert cm.sum() == len(y_true)

    return {
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        **costs
    }

def generate_oof_probabilities(train):

    X, y = prepare_classification_data(train)

    folds = build_cv_folds(X, y)

    oof_probabilities = np.full(
        len(X),
        np.nan
    )

    validation_counts = np.zeros(
        len(X),
        dtype=int
    )

    for fold_number, (
        train_idx,
        val_idx
    ) in enumerate(folds, start=1):

        print(f"\nOOF Fold {fold_number}")
        print("-" * 40)

        assert len(
            np.intersect1d(
                train_idx,
                val_idx
            )
        ) == 0

        X_fold_train = X.iloc[train_idx]

        y_fold_train = y.iloc[train_idx]

        X_fold_val = X.iloc[val_idx]

        pipeline = build_cancel_pipeline(
            model=LogisticRegression()
        )

        pipeline.fit(
            X_fold_train,
            y_fold_train
        )

        validate_fold_pipeline(
            pipeline,
            X_fold_train,
            y_fold_train
        )

        assert list(pipeline.classes_) == [0, 1]

        probabilities = (
            pipeline.predict_proba(
                X_fold_val
            )[:, 1]
        )

        assert len(probabilities) == len(val_idx)

        assert np.isfinite(probabilities).all()

        assert np.all(
            (probabilities >= 0) &
            (probabilities <= 1)
        )

        assert np.isnan(
            oof_probabilities[val_idx]
        ).all()

        oof_probabilities[val_idx] = (
            probabilities
        )

        validation_counts[val_idx] += 1

        print(
            "Training observations:",
            len(train_idx)
        )

        print(
            "Validation predictions:",
            len(probabilities)
        )

        print(
            "Fold-specific preprocessing "
            "validation passed."
        )

    assert np.all(validation_counts == 1)

    assert np.isfinite(
        oof_probabilities
    ).all()

    print("\nTotal OOF predictions:",
          len(oof_probabilities))

    print("OOF coverage validation passed.")

    return y.to_numpy(), oof_probabilities

def sweep_thresholds(
    y_true,
    probabilities
):

    results = []

    for threshold in THRESHOLDS:

        result = evaluate_threshold(
            y_true,
            probabilities,
            threshold
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    assert len(results_df) == 91

    assert results_df["threshold"].is_unique

    assert np.allclose(
        results_df["threshold"],
        THRESHOLDS
    )

    assert results_df.notna().all().all()

    assert (
        results_df["cost_per_1000"] >= 0
    ).all()

    return results_df

def validate_threshold_sweep(results):

    assert np.all(
        np.diff(results["tp"]) <= 0
    ), "True positives increased"

    assert np.all(
        np.diff(results["fp"]) <= 0
    ), "False positives increased"

    assert np.all(
        np.diff(results["fn"]) >= 0
    ), "False negatives decreased"

    assert np.all(
        np.diff(results["tn"]) >= 0
    ), "True negatives decreased"

    assert np.all(
        np.diff(results["recall"]) <= 1e-12
    ), "Recall increased"

    total_orders = (
        results["tn"] +
        results["fp"] +
        results["fn"] +
        results["tp"]
    )

    assert total_orders.nunique() == 1

    expected_cost = (
        FALSE_NEGATIVE_COST * results["fn"]
        +
        FALSE_POSITIVE_COST * results["fp"]
    )

    assert np.array_equal(
        expected_cost,
        results["total_cost_inr"]
    )

    assert np.allclose(
        expected_cost / total_orders * 1000,
        results["cost_per_1000"]
    )

    print("\nThreshold monotonicity assertions passed.")
    print("Business cost consistency assertions passed.")

def select_optimal_threshold(results):

    ranked = results.sort_values(
        by=[
            "total_cost_inr",
            "threshold"
        ],
        ascending=[
            True,
            False
        ]
    )

    best = ranked.iloc[0].copy()

    minimum_cost = results[
        "total_cost_inr"
    ].min()

    assert best["total_cost_inr"] == minimum_cost

    ties = results[
        results["total_cost_inr"]
        == minimum_cost
    ]

    print("\nThreshold Selection")
    print("=" * 50)

    print(
        f"Selected threshold: "
        f"{best['threshold']:.2f}"
    )

    print(
        f"Minimum cost per 1000 orders: "
        f"{best['cost_per_1000']:.4f}"
    )

    print("Equal-cost candidates:", len(ties))

    if len(ties) > 1:

        print(
            "Tie-breaking rule: select the "
            "highest equal-cost threshold."
        )

    return best

def evaluate_fixed_thresholds(
    train,
    test,
    selected_threshold
):

    X_train, y_train = (
        prepare_classification_data(train)
    )

    X_test, y_test = (
        prepare_classification_data(test)
    )

    pipeline = build_cancel_pipeline(
        model=LogisticRegression()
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

    assert list(pipeline.classes_) == [0, 1]

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    baseline = evaluate_threshold(
        y_test,
        probabilities,
        DEFAULT_THRESHOLD
    )

    optimized = evaluate_threshold(
        y_test,
        probabilities,
        selected_threshold
    )

    assert np.array_equal(
        pipeline.predict(X_test),
        (probabilities > DEFAULT_THRESHOLD)
        .astype(int)
    )

    comparison = pd.DataFrame([
        baseline,
        optimized
    ])

    assert (
        comparison["tn"] +
        comparison["fp"]
    ).nunique() == 1

    assert (
        comparison["fn"] +
        comparison["tp"]
    ).nunique() == 1

    print("\nFixed-threshold test evaluation passed.")

    return comparison