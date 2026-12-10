import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

def calculate_manual_metrics(tn, fp, fn, tp):

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall /
        (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

def evaluate_classifier(
    name,
    pipeline,
    X_test,
    y_test
):

    predictions = pipeline.predict(X_test)

    assert list(pipeline.classes_) == [0, 1]

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy": accuracy_score(
            y_test, predictions
        ),

        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test,
            probabilities
        ),

        "average_precision":
            average_precision_score(
                y_test,
                probabilities
            )
    }

    manual_metrics = calculate_manual_metrics(
        tn, fp, fn, tp
    )

    for metric, value in manual_metrics.items():

        assert np.isclose(
            value,
            metrics[metric]
        ), f"Manual {metric} mismatch"

    assert cm.sum() == len(y_test)

    assert np.all(
        (probabilities >= 0) &
        (probabilities <= 1)
    )

    assert np.array_equal(
        predictions,
        (probabilities > 0.5).astype(int)
    )

    print(f"\n{name}")
    print("-" * 45)

    print("Confusion matrix:")
    print(cm)

    print(f"\nTN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    print("\nClassification metrics:")

    for metric, value in metrics.items():

        print(f"{metric}: {value:.4f}")

    print("\nManual metric calculations:")

    for metric, value in manual_metrics.items():

        print(f"{metric}: {value:.4f}")

    print("\nManual metric assertions passed.")
    print("Default threshold validation passed.")
    print("Confusion matrix validation passed.")

    return {
        "model": name,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        **metrics
    }

def show_prediction_examples(
    pipeline,
    X_test,
    y_test,
    n=5
):

    X_sample = X_test.head(n)

    y_sample = y_test.loc[
        X_sample.index
    ]

    predictions = pipeline.predict(
        X_sample
    )

    probabilities = pipeline.predict_proba(
        X_sample
    )

    examples = pd.DataFrame({
        "order_id":
            X_sample["order_id"].to_numpy(),

        "actual_class":
            y_sample.to_numpy(),

        "prob_not_cancelled":
            probabilities[:, 0],

        "prob_cancelled":
            probabilities[:, 1],

        "predicted_class":
            predictions
    })

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )

    print("\nFive test-order predictions:")
    print(
        examples.round(4).to_string(
            index=False
        )
    )

    return examples