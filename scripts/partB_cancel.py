from pathlib import Path
import sys

import pandas as pd
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cancel_leakage import run_leakage_experiment
from src.cancel_models import (
    prepare_classification_data,
    build_logistic_models
)

from src.cancel_evaluation import (
    evaluate_classifier,
    show_prediction_examples
)

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

TARGET = "cancelled"
POSITIVE_CLASS = 1

def class_distribution(df, split_name):

    y = df[TARGET]

    assert y.notna().all(), "Missing target values"

    assert set(y.unique()) == {0, 1}, \
        "Unexpected target classes"

    counts = y.value_counts().sort_index()

    print(f"\n{split_name} class distribution")
    print("-" * 40)

    print(f"Total orders: {len(y)}")
    print(f"Not cancelled (0): {counts[0]}")
    print(f"Cancelled (1): {counts[1]}")
    print(f"Cancellation rate: {y.mean():.4%}")

def evaluate_dummy_baseline(y_train, y_test):

    X_train_dummy = np.zeros((len(y_train), 1))
    X_test_dummy = np.zeros((len(y_test), 1))

    dummy = DummyClassifier(
        strategy="constant",
        constant=0
    )

    dummy.fit(X_train_dummy, y_train)

    predictions = dummy.predict(X_test_dummy)

    probabilities = dummy.predict_proba(
        X_test_dummy
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    average_precision = average_precision_score(
        y_test,
        probabilities
    )

    no_skill_baseline = y_test.mean()

    print("\nDummy classifier baseline")
    print("-" * 40)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Average precision: {average_precision:.4f}")
    print(f"No-skill PR baseline: {no_skill_baseline:.4f}")

    assert np.all(predictions == 0)

    assert np.isclose(
        accuracy,
        1 - y_test.mean()
    )

    assert np.isclose(
        average_precision,
        no_skill_baseline
    )

    print("\nDummy baseline validation passed.")

def run_logistic_experiment(train, test):

    print("\nTask 11: Logistic Regression")
    print("=" * 45)

    X_train, y_train = (
        prepare_classification_data(train)
    )

    X_test, y_test = (
        prepare_classification_data(test)
    )

    models = build_logistic_models()

    results = []

    for name, pipeline in models.items():

        pipeline.fit(
            X_train,
            y_train
        )

        result = evaluate_classifier(
            name,
            pipeline,
            X_test,
            y_test
        )

        results.append(result)

        show_prediction_examples(
            pipeline,
            X_test,
            y_test
        )

    results_df = pd.DataFrame(results)

    print("\nLogistic Regression Comparison")
    print("=" * 60)

    print(
        results_df.round(4).to_string(
            index=False
        )
    )

    return results_df

def main():

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    print("Part B - Stage 2")
    print("Task 9: Classification baseline")

    class_distribution(train, "Training")
    class_distribution(test, "Testing")

    y_train = train[TARGET]
    y_test = test[TARGET]

    evaluate_dummy_baseline(
        y_train,
        y_test
    )

    run_leakage_experiment(
        train,
        test
    )

    run_logistic_experiment(
    train,
    test
    )

if __name__ == "__main__":
    main()