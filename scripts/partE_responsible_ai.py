import json

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_CITIES = {
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai",
    "Pune",
}

DISPARATE_IMPACT_THRESHOLD = 0.80


def load_fairness_data():

    test = pd.read_csv(
        ROOT / "data" / "test.csv"
    )

    predictions = pd.read_csv(
        ROOT
        / "reports"
        / "partB_cancel_final_predictions.csv"
    )

    with (
        ROOT / "models" / "cancel_threshold.json"
    ).open(encoding="utf-8") as file:

        config = json.load(file)

    threshold = float(
        config["threshold"]
    )

    assert 0 <= threshold <= 1

    assert config["decision_rule"] == (
        "probability > threshold"
    )

    assert test["order_id"].is_unique

    assert predictions["order_id"].is_unique

    assert set(test["order_id"]) == set(
        predictions["order_id"]
    )

    data = test[
        [
            "order_id",
            "city",
            "cancelled",
        ]
    ].merge(
        predictions,
        on="order_id",
        how="inner",
        validate="one_to_one",
    )

    assert len(data) == len(test)

    assert data["city"].notna().all()

    assert set(data["city"]) == EXPECTED_CITIES

    assert data["cancelled"].notna().all()

    assert data["actual_cancelled"].notna().all()

    assert np.isin(
        data["cancelled"],
        [0, 1],
    ).all()

    np.testing.assert_array_equal(
        data["cancelled"].to_numpy(),
        data["actual_cancelled"].to_numpy(),
    )

    probabilities = data[
        "cancellation_probability"
    ].to_numpy(dtype=float)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    recomputed_flags = (
        probabilities > threshold
    ).astype(int)

    np.testing.assert_array_equal(
        recomputed_flags,
        data["predicted_cancelled"].to_numpy(),
    )

    print("Saved prediction coverage: PASS")

    print("One-to-one order alignment: PASS")

    print("Actual target parity: PASS")

    print("Probability validity: PASS")

    print("Frozen threshold decision parity: PASS")

    return data, config


def safe_divide(numerator, denominator):

    if denominator == 0:

        return np.nan

    return float(
        numerator / denominator
    )


def calculate_group_metrics(group):

    actual = group[
        "actual_cancelled"
    ].to_numpy()

    predicted = group[
        "predicted_cancelled"
    ].to_numpy()

    assert np.isin(
        actual,
        [0, 1],
    ).all()

    assert np.isin(
        predicted,
        [0, 1],
    ).all()

    tp = int(
        np.sum(
            (actual == 1)
            & (predicted == 1)
        )
    )

    tn = int(
        np.sum(
            (actual == 0)
            & (predicted == 0)
        )
    )

    fp = int(
        np.sum(
            (actual == 0)
            & (predicted == 1)
        )
    )

    fn = int(
        np.sum(
            (actual == 1)
            & (predicted == 0)
        )
    )

    total = len(group)

    actual_positives = tp + fn

    actual_negatives = tn + fp

    flagged = tp + fp

    assert tp + tn + fp + fn == total

    return {
        "orders": total,
        "actual_positives": actual_positives,
        "actual_negatives": actual_negatives,
        "flagged_orders": flagged,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "selection_rate": safe_divide(
            flagged,
            total,
        ),
        "tpr": safe_divide(
            tp,
            actual_positives,
        ),
        "fpr": safe_divide(
            fp,
            actual_negatives,
        ),
        "precision": safe_divide(
            tp,
            flagged,
        ),
    }


def evaluate_fairness(data):

    records = []

    for city, group in data.groupby(
        "city",
        sort=True,
    ):

        metrics = calculate_group_metrics(
            group
        )

        records.append(
            {
                "city": city,
                **metrics,
            }
        )

    return pd.DataFrame(records)


def calculate_fairness_gaps(results):

    selection_rates = results[
        "selection_rate"
    ]

    true_positive_rates = results[
        "tpr"
    ]

    if selection_rates.isna().any():

        demographic_parity_difference = np.nan

        disparate_impact_ratio = np.nan

    else:

        demographic_parity_difference = float(
            selection_rates.max()
            - selection_rates.min()
        )

        disparate_impact_ratio = safe_divide(
            selection_rates.min(),
            selection_rates.max(),
        )

    if true_positive_rates.isna().any():

        equal_opportunity_difference = np.nan

    else:

        equal_opportunity_difference = float(
            true_positive_rates.max()
            - true_positive_rates.min()
        )

    disparity_flag = (
        None
        if not np.isfinite(
            disparate_impact_ratio
        )
        else bool(
            disparate_impact_ratio
            < DISPARATE_IMPACT_THRESHOLD
        )
    )

    return {
        "demographic_parity_difference":
            demographic_parity_difference,

        "equal_opportunity_difference":
            equal_opportunity_difference,

        "disparate_impact_ratio":
            disparate_impact_ratio,

        "disparate_impact_threshold":
            DISPARATE_IMPACT_THRESHOLD,

        "disparate_impact_flag":
            disparity_flag,
    }


def verify_fairness_results(
    data,
    results,
    overall,
):

    assert len(results) == len(EXPECTED_CITIES)

    assert set(results["city"]) == EXPECTED_CITIES

    assert results["orders"].sum() == len(data)

    for metric in [
        "actual_positives",
        "actual_negatives",
        "flagged_orders",
        "tp",
        "tn",
        "fp",
        "fn",
    ]:

        assert results[metric].sum() == overall[
            metric
        ]

    for metric in [
        "selection_rate",
        "tpr",
        "fpr",
        "precision",
    ]:

        values = results[metric].dropna()

        assert values.between(
            0,
            1,
        ).all()

    weighted_selection_rate = np.average(
        results["selection_rate"],
        weights=results["orders"],
    )

    weighted_tpr = np.average(
        results["tpr"],
        weights=results["actual_positives"],
    )

    weighted_fpr = np.average(
        results["fpr"],
        weights=results["actual_negatives"],
    )

    weighted_precision = np.average(
        results["precision"],
        weights=results["flagged_orders"],
    )

    np.testing.assert_allclose(
        weighted_selection_rate,
        overall["selection_rate"],
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        weighted_tpr,
        overall["tpr"],
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        weighted_fpr,
        overall["fpr"],
        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        weighted_precision,
        overall["precision"],
        atol=1e-12,
        rtol=0,
    )

    print("\nAll five cities evaluated: PASS")

    print("Group count reconciliation: PASS")

    print("Confusion matrix reconciliation: PASS")

    print("Fairness metric ranges: PASS")

    print("Weighted overall metric parity: PASS")


def run_fairness_analysis():

    print("\nE6.1 — Cancellation model fairness")
    print("=" * 70)

    data, config = load_fairness_data()

    threshold = config["threshold"]

    results = evaluate_fairness(data)

    overall = calculate_group_metrics(data)

    gaps = calculate_fairness_gaps(results)

    print("\nModel:", config["model"])

    print("Decision threshold:", threshold)

    print("Total evaluated orders:", len(data))

    print("\nCity-level fairness metrics")
    print("=" * 100)

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nOverall cancellation metrics")
    print("=" * 70)

    print(
        json.dumps(
            overall,
            indent=2,
        )
    )

    print("\nFairness disparity measures")
    print("=" * 70)

    print(
        json.dumps(
            gaps,
            indent=2,
        )
    )

    print("\nSelection rate comparison:")

    for label, index in [
        (
            "Minimum",
            results["selection_rate"].idxmin(),
        ),
        (
            "Maximum",
            results["selection_rate"].idxmax(),
        ),
    ]:

        city = results.loc[index, "city"]

        value = results.loc[
            index,
            "selection_rate",
        ]

        print(
            f"{label}: {city} — {value:.6%}"
        )

    print("\nTrue positive rate comparison:")

    for label, index in [
        (
            "Minimum",
            results["tpr"].idxmin(),
        ),
        (
            "Maximum",
            results["tpr"].idxmax(),
        ),
    ]:

        city = results.loc[index, "city"]

        value = results.loc[index, "tpr"]

        print(
            f"{label}: {city} — {value:.6%}"
        )

    verify_fairness_results(
        data,
        results,
        overall,
    )

    if gaps["disparate_impact_flag"]:

        print(
            "\nDisparate impact warning: "
            "selection-rate ratio below 0.80."
        )

    else:

        print(
            "\nNo disparate impact warning "
            "under the specified 0.80 heuristic."
        )

    print("\nFairness analysis completed.")

    return data, config

HIGH_RISK_PRECISION_TARGET = 0.50

RISK_ACTIONS = {
    "Low": "No action",
    "Medium": "Confirmation message",
    "High": "Human support call",
}


def select_oversight_thresholds(config):

    sweep = pd.read_csv(
        ROOT
        / "reports"
        / "partB_cancel_threshold_sweep.csv"
    )

    lower = float(
        config["threshold"]
    )

    minimum_cost = sweep.loc[
        sweep["cost_per_1000"].idxmin()
    ]

    np.testing.assert_allclose(
        minimum_cost["threshold"],
        lower,
    )

    np.testing.assert_allclose(
        minimum_cost["cost_per_1000"],
        config["oof_cost_per_1000"],
    )

    candidates = sweep.loc[
        (sweep["threshold"] > lower)
        & (
            sweep["precision"]
            >= HIGH_RISK_PRECISION_TARGET
        )
        & (sweep["tp"] > 0)
    ].sort_values("threshold")

    if candidates.empty:

        raise ValueError(
            "No upper threshold satisfies "
            "the precision target."
        )

    upper_record = candidates.iloc[0]

    upper = float(
        upper_record["threshold"]
    )

    assert 0 <= lower < upper <= 1

    print("Lower threshold:", lower)

    print("Upper threshold:", upper)

    print(
        "Upper threshold OOF precision:",
        upper_record["precision"],
    )

    print(
        "Upper threshold OOF recall:",
        upper_record["recall"],
    )

    print(
        "Training OOF threshold selection: PASS"
    )

    return lower, upper, minimum_cost, upper_record


def assign_risk_bands(
    probabilities,
    lower,
    upper,
):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if not 0 <= lower < upper <= 1:

        raise ValueError(
            "Invalid risk-band thresholds."
        )

    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):

        raise ValueError(
            "Invalid cancellation probabilities."
        )

    return np.select(
        [
            probabilities > upper,
            probabilities > lower,
        ],
        [
            "High",
            "Medium",
        ],
        default="Low",
    )


def summarize_risk_bands(data):

    records = []

    total_orders = len(data)

    for band in [
        "Low",
        "Medium",
        "High",
    ]:

        group = data.loc[
            data["risk_band"] == band
        ]

        orders = len(group)

        actual_cancellations = int(
            group["actual_cancelled"].sum()
        )

        actual_non_cancellations = (
            orders - actual_cancellations
        )

        records.append(
            {
                "risk_band": band,
                "action": RISK_ACTIONS[band],
                "orders": orders,
                "actual_cancellations":
                    actual_cancellations,
                "actual_non_cancellations":
                    actual_non_cancellations,
                "cancellation_rate": safe_divide(
                    actual_cancellations,
                    orders,
                ),
                "orders_per_1000": (
                    safe_divide(
                        orders,
                        total_orders,
                    ) * 1000
                ),
            }
        )

    return pd.DataFrame(records)


def summarize_oof_risk_bands(
    lower_record,
    upper_record,
):

    low_positive = int(
        lower_record["fn"]
    )

    low_negative = int(
        lower_record["tn"]
    )

    medium_positive = int(
        lower_record["tp"]
        - upper_record["tp"]
    )

    medium_negative = int(
        lower_record["fp"]
        - upper_record["fp"]
    )

    high_positive = int(
        upper_record["tp"]
    )

    high_negative = int(
        upper_record["fp"]
    )

    counts = [
        (
            "Low",
            low_positive,
            low_negative,
        ),
        (
            "Medium",
            medium_positive,
            medium_negative,
        ),
        (
            "High",
            high_positive,
            high_negative,
        ),
    ]

    total_orders = sum(
        positive + negative
        for _, positive, negative in counts
    )

    records = []

    for band, positive, negative in counts:

        assert positive >= 0

        assert negative >= 0

        orders = positive + negative

        records.append(
            {
                "risk_band": band,
                "action": RISK_ACTIONS[band],
                "orders": orders,
                "actual_cancellations":
                    positive,
                "actual_non_cancellations":
                    negative,
                "cancellation_rate": safe_divide(
                    positive,
                    orders,
                ),
                "orders_per_1000": (
                    safe_divide(
                        orders,
                        total_orders,
                    ) * 1000
                ),
            }
        )

    return pd.DataFrame(records)


def calculate_binary_cost(
    data,
    threshold,
    config,
):

    actual = data[
        "actual_cancelled"
    ].to_numpy()

    predicted = (
        data["cancellation_probability"]
        .to_numpy() > threshold
    ).astype(int)

    fp = int(
        np.sum(
            (actual == 0)
            & (predicted == 1)
        )
    )

    fn = int(
        np.sum(
            (actual == 1)
            & (predicted == 0)
        )
    )

    total_cost = (
        fn * config["false_negative_cost_inr"]
        + fp * config["false_positive_cost_inr"]
    )

    return {
        "threshold": float(threshold),
        "false_positives": fp,
        "false_negatives": fn,
        "total_cost_inr": total_cost,
        "cost_per_1000": (
            total_cost / len(data) * 1000
        ),
    }


def verify_risk_boundaries(
    lower,
    upper,
):

    probabilities = [
        0.0,
        np.nextafter(lower, 0.0),
        lower,
        np.nextafter(lower, 1.0),
        upper,
        np.nextafter(upper, 1.0),
        1.0,
    ]

    expected = [
        "Low",
        "Low",
        "Low",
        "Medium",
        "Medium",
        "High",
        "High",
    ]

    actual = assign_risk_bands(
        probabilities,
        lower,
        upper,
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )

    print(
        "Strict threshold boundary checks: PASS"
    )


def verify_risk_summary(
    results,
    total_orders,
    total_positives,
):

    assert results["orders"].sum() == total_orders

    assert (
        results["actual_cancellations"].sum()
        == total_positives
    )

    assert (
        results["actual_non_cancellations"].sum()
        == total_orders - total_positives
    )

    np.testing.assert_allclose(
        results["orders_per_1000"].sum(),
        1000,
        atol=1e-9,
        rtol=0,
    )

    print("Risk-band count reconciliation: PASS")

    print("Risk-band target reconciliation: PASS")

    print("Interventions per 1000 parity: PASS")


def run_human_oversight(data, config):

    print("\nE6.2 — Human oversight analysis")

    print("=" * 70)

    (
        lower,
        upper,
        lower_record,
        upper_record,
    ) = select_oversight_thresholds(config)

    verify_risk_boundaries(
        lower,
        upper,
    )

    oversight_data = data.copy(deep=True)

    oversight_data["risk_band"] = assign_risk_bands(
        oversight_data["cancellation_probability"],
        lower,
        upper,
    )

    intervention_flags = (
        oversight_data["risk_band"] != "Low"
    ).astype(int)

    np.testing.assert_array_equal(
        intervention_flags.to_numpy(),
        oversight_data[
            "predicted_cancelled"
        ].to_numpy(),
    )

    print(
        "Existing cancellation decisions "
        "preserved: PASS"
    )

    oof_results = summarize_oof_risk_bands(
        lower_record,
        upper_record,
    )

    print("\nTraining OOF risk-band estimates")

    print("=" * 100)

    print(
        oof_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    oof_orders = int(
        lower_record["tp"]
        + lower_record["tn"]
        + lower_record["fp"]
        + lower_record["fn"]
    )

    oof_positives = int(
        lower_record["tp"]
        + lower_record["fn"]
    )

    verify_risk_summary(
        oof_results,
        oof_orders,
        oof_positives,
    )

    results = summarize_risk_bands(
        oversight_data
    )

    print("\nHeld-out test risk-band estimates")

    print("=" * 100)

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    verify_risk_summary(
        results,
        len(oversight_data),
        int(
            oversight_data[
                "actual_cancelled"
            ].sum()
        ),
    )

    high = results.loc[
        results["risk_band"] == "High"
    ].iloc[0]

    medium = results.loc[
        results["risk_band"] == "Medium"
    ].iloc[0]

    print("\nEstimated intervention workload")

    print("=" * 70)

    print(
        "Confirmation messages:",
        int(medium["orders"]),
    )

    print(
        "Human support calls:",
        int(high["orders"]),
    )

    print(
        "Messages per 1000:",
        float(medium["orders_per_1000"]),
    )

    print(
        "Human calls per 1000:",
        float(high["orders_per_1000"]),
    )

    print(
        "High-risk observed cancellation rate:",
        float(high["cancellation_rate"]),
    )

    lower_cost = calculate_binary_cost(
        data,
        lower,
        config,
    )

    upper_cost = calculate_binary_cost(
        data,
        upper,
        config,
    )

    print("\nBinary classification cost comparison")

    print("=" * 70)

    print(
        json.dumps(
            {
                "deployed_threshold": lower_cost,
                "upper_threshold_only": upper_cost,
            },
            indent=2,
        )
    )

    print(
        "\nThese costs compare binary "
        "classification operating points."
    )

    print(
        "They do not estimate the actual cost "
        "or effectiveness of messages and calls."
    )

    assert "risk_band" not in data.columns

    print("\nOriginal fairness data preserved: PASS")

    print("Human oversight analysis completed.")


if __name__ == "__main__":

    data, config = run_fairness_analysis()

    run_human_oversight(data, config)