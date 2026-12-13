import numpy as np
import pandas as pd
from pathlib import Path

from src.anomaly_detection import (
    prepare_anomaly_data,
    detect_zscore,
    detect_iqr,
    detect_isolation_forest,
    evaluate_anomalies,
    evaluate_contamination_sensitivity,
)

from src.reporting import (
    markdown_table,
    update_report_section,
)

def generate_anomaly_report(
    orders,
    y_true,
    medians,
    values,
    results,
    sensitivity,
):
    """Document anomaly detection and sensitivity results."""

    report_path = Path(
        "reports/partC_customer_intelligence.md"
    )

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    mean = values.mean()
    std = values.std(ddof=0)

    median_summary = medians.rename(
        "median"
    ).rename_axis("feature").reset_index()

    thresholds = pd.DataFrame({
        "method": ["Z-score", "IQR"],
        "lower_threshold": [
            mean - 3 * std,
            q1 - 1.5 * iqr,
        ],
        "upper_threshold": [
            mean + 3 * std,
            q3 + 1.5 * iqr,
        ],
    })

    c3_sections = [
        "### Dataset and Preprocessing",

        f"The cleaned training and test datasets were "
        f"combined into {len(orders):,} unique orders. "
        f"All {int(y_true.sum())} injected anomalies "
        "were retained after Part A cleaning.",

        "Missing numerical features were imputed using "
        "medians calculated across the combined dataset.",

        markdown_table(median_summary),

        "### Reproduction",

        "```bash\n"
        "python -m scripts.partC_anomaly\n"
        "```",

        "### Detection Methods",

        "- Z-score: absolute population Z-score greater "
        "than 3, applied to order_value_inr.\n"
        "- IQR: order_value_inr outside the 1.5 IQR fences.\n"
        "- Isolation Forest: items, order_value_inr, "
        "distance_km, prep_time_min and rider_load; "
        "contamination=0.01 and random_state=42.",

        "### Statistical Detection Thresholds",

        f"- Mean order value: {mean:.6f}\n"
        f"- Population standard deviation: {std:.6f}\n"
        f"- Q1: {q1:.6f}\n"
        f"- Q3: {q3:.6f}\n"
        f"- IQR: {iqr:.6f}",

        markdown_table(thresholds),

        "### Detection Performance",

        markdown_table(results),

        "Ground-truth labels from anomaly_truth.csv "
        "were matched using order_id and used exclusively "
        "for evaluation, not detector fitting.",

        "Z-score identifies every injected anomaly "
        "without false positives. IQR identifies every "
        "injected anomaly but produces 36 false positives. "
        "Isolation Forest produces three false positives "
        "and three false negatives.",
    ]

    update_report_section(
        report_path,
        "## C3 - Anomaly Detection",
        "\n\n".join(c3_sections),
    )

    recommendation = (
        "Deploy Z-score for the extreme order-value "
        "anomalies represented in this dataset: it "
        "achieved precision, recall and F1 of 1.000, "
        "outperforming IQR (F1=0.869565) and the best "
        "Isolation Forest configuration (F1=0.975). "
        "Z-score can fail under strong skewness because "
        "extreme values distort the mean and inflate "
        "the standard deviation, potentially masking "
        "less extreme anomalies. Part A reported "
        "order-value skewness of 10.577801, confirming "
        "strong positive skewness. Nevertheless, the "
        "injected anomalies are sufficiently extreme "
        "that masking did not prevent their detection. "
        "These results are specific to synthetic data; "
        "production deployment requires independent "
        "validation and monitoring. Isolation Forest "
        "remains useful for investigating multivariate "
        "anomalies."
    )

    assert len(recommendation.split()) <= 120

    best = sensitivity.loc[
        sensitivity["f1"].idxmax()
    ]

    c4_sections = [
        "### Isolation Forest Contamination Sensitivity",

        markdown_table(sensitivity),

        f"The best tested contamination is "
        f"{best['contamination']:.3f}, achieving "
        f"F1={best['f1']:.6f}.",

        "At contamination 0.005, precision is perfect "
        "but half of the injected anomalies are missed. "
        "At contamination 0.020, recall is perfect "
        "but half of the flagged orders are false positives. "
        "Contamination 0.010 provides the best balance.",

        "### Deployment Recommendation",

        recommendation,

        f"Recommendation word count: "
        f"{len(recommendation.split())}.",

        "### Validation",

        "All anomaly evaluation and contamination "
        "sensitivity checks passed. The contamination "
        "0.010 results exactly reproduce the original "
        "Isolation Forest evaluation.",
    ]

    update_report_section(
        report_path,
        "## C4 - Contamination Sensitivity and Limitations",
        "\n\n".join(c4_sections),
    )

    return report_path

def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    truth = pd.read_csv("data/anomaly_truth.csv")

    orders, features, medians = prepare_anomaly_data(
        train,
        test,
    )

    truth_ids = set(truth["order_id"])

    y_true = orders["order_id"].isin(truth_ids)

    print("Total orders:", len(orders))
    print("Actual anomalies:", y_true.sum())

    print("\nImputation medians:")
    print(medians)

    assert len(orders) == 11960
    assert truth["order_id"].is_unique
    assert y_true.sum() == len(truth)
    assert features.isna().sum().sum() == 0

    values = features["order_value_inr"]

    # Statistical detection thresholds.
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    print("\nZ-score parameters:")
    print("Mean:", values.mean())
    print("Population standard deviation:", values.std(ddof=0))
    print("Lower threshold:", values.mean() - 3 * values.std(ddof=0))
    print("Upper threshold:", values.mean() + 3 * values.std(ddof=0))

    print("\nIQR parameters:")
    print("Q1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower fence:", q1 - 1.5 * iqr)
    print("Upper fence:", q3 + 1.5 * iqr)

    # Verify the evaluation function independently.
    example = evaluate_anomalies(
        [True, True, False, False],
        [True, False, True, False],
    )

    assert example["flagged_count"] == 2
    assert example["true_positives"] == 1
    assert np.isclose(example["precision"], 0.5)
    assert np.isclose(example["recall"], 0.5)
    assert np.isclose(example["f1"], 0.5)

    print("\nEvaluation metrics unit check: PASSED")

    predictions = {
        "Z-score": detect_zscore(values),
        "IQR": detect_iqr(values),
        "Isolation Forest": detect_isolation_forest(
            features,
            contamination=0.01,
        ),
    }

    results = []

    for method, flags in predictions.items():
        metrics = evaluate_anomalies(y_true, flags)

        results.append({
            "method": method,
            **metrics,
        })

    results = pd.DataFrame(results)

    print("\nAnomaly detection comparison:")
    print(results.round(6).to_string(index=False))

    assert len(results) == 3

    assert (
        results["true_positives"]
        <= results["flagged_count"]
    ).all()

    assert (
        results["true_positives"] <= y_true.sum()
    ).all()

    for metric in ["precision", "recall", "f1"]:
        assert results[metric].between(0, 1).all()

    assert np.allclose(
        results["recall"],
        results["true_positives"] / y_true.sum(),
    )

    print("\nAll anomaly detection validation checks passed.")

    sensitivity = evaluate_contamination_sensitivity(
        features,
        y_true,
    )

    print("\nIsolation Forest contamination sensitivity:")

    print(
        sensitivity.round(6).to_string(index=False)
    )

    # Verify all required contamination levels.
    assert sensitivity["contamination"].tolist() == [
        0.005, 0.01, 0.02
    ]

    # Flagged counts should not decrease as
    # contamination increases.
    assert (
        sensitivity["flagged_count"]
        .is_monotonic_increasing
    )

    for metric in ["precision", "recall", "f1"]:
        assert sensitivity[metric].between(0, 1).all()

    assert np.allclose(
        sensitivity["recall"],
        sensitivity["true_positives"] / y_true.sum(),
    )

    # Verify consistency with the original
    # Isolation Forest evaluation.
    original = results.loc[
        results["method"] == "Isolation Forest"
    ].iloc[0]

    repeated = sensitivity.loc[
        sensitivity["contamination"] == 0.01
    ].iloc[0]

    metric_columns = [
        "flagged_count",
        "true_positives",
        "precision",
        "recall",
        "f1",
    ]

    assert np.allclose(
        original[metric_columns].to_numpy(dtype=float),
        repeated[metric_columns].to_numpy(dtype=float),
        atol=1e-12,
        rtol=0,
    )

    best_config = sensitivity.loc[
        sensitivity["f1"].idxmax()
    ]

    print("\nBest Isolation Forest configuration:")

    print(
        "Contamination:",
        best_config["contamination"],
    )

    print("F1 score:", best_config["f1"])

    print(
        "\nAll contamination sensitivity checks passed."
    )

    report_path = generate_anomaly_report(
        orders,
        y_true,
        medians,
        values,
        results,
        sensitivity,
    )

    print("\nReport updated:", report_path)


if __name__ == "__main__":
    main()