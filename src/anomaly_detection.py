import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
)


ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


def prepare_anomaly_data(train, test):
    """Combine cleaned orders and median-impute features."""

    orders = pd.concat(
        [train, test],
        ignore_index=True,
    )

    if not orders["order_id"].is_unique:
        raise ValueError("Duplicate order IDs found.")

    features = orders[ANOMALY_FEATURES].copy()

    medians = features.median()
    features = features.fillna(medians)

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Invalid anomaly detection features.")

    return orders, features, medians


def detect_zscore(values):
    """Flag absolute Z-scores greater than three."""

    mean = values.mean()
    std = values.std(ddof=0)

    if std == 0:
        raise ValueError("Standard deviation is zero.")

    scores = (values - mean) / std

    return scores.abs() > 3


def detect_iqr(values):
    """Flag observations outside 1.5 IQR fences."""

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    return (values < lower) | (values > upper)


def detect_isolation_forest(features, contamination=0.01):
    """Flag multivariate anomalies using Isolation Forest."""

    model = IsolationForest(
        contamination=contamination,
        random_state=42,
    )

    predictions = model.fit_predict(features)

    return predictions == -1


def evaluate_anomalies(y_true, flags):
    """Evaluate anomaly predictions against ground truth."""

    y_true = np.asarray(y_true, dtype=bool)
    flags = np.asarray(flags, dtype=bool)

    if y_true.shape != flags.shape:
        raise ValueError("Prediction and target shapes differ.")

    return {
        "flagged_count": int(flags.sum()),
        "true_positives": int((y_true & flags).sum()),
        "precision": precision_score(
            y_true, flags, zero_division=0
        ),
        "recall": recall_score(
            y_true, flags, zero_division=0
        ),
        "f1": f1_score(
            y_true, flags, zero_division=0
        ),
    }

def evaluate_contamination_sensitivity(features, y_true):
    """Evaluate Isolation Forest at three contamination levels."""

    results = []

    for contamination in [0.005, 0.01, 0.02]:

        flags = detect_isolation_forest(
            features,
            contamination=contamination,
        )

        metrics = evaluate_anomalies(
            y_true,
            flags,
        )

        results.append({
            "contamination": contamination,
            **metrics,
        })

    return pd.DataFrame(results)