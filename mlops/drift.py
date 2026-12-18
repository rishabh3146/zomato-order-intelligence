from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


ROOT = Path(__file__).resolve().parents[1]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing",
]

N_BINS = 10

EPSILON = 1e-4

RANDOM_STATE = 42

DISTANCE_SHIFT_KM = 4.0

TARGET_HEAVY_RAIN_SHARE = 0.25


def classify_psi(psi):

    if psi < 0.10:
        return "No significant drift"

    if psi <= 0.20:
        return "Monitor"

    return "Significant drift"


def clean_numeric(series):

    values = (
        pd.to_numeric(
            series,
            errors="raise",
        )
        .dropna()
        .to_numpy(dtype=float)
    )

    if len(values) == 0:

        raise ValueError(
            "No observed numeric values."
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "Infinite numeric values detected."
        )

    return values


def calculate_psi(
    reference_counts,
    current_counts,
    epsilon=EPSILON,
):

    reference = np.asarray(
        reference_counts,
        dtype=float,
    )

    current = np.asarray(
        current_counts,
        dtype=float,
    )

    if reference.shape != current.shape:

        raise ValueError(
            "PSI distributions must have equal shapes."
        )

    if (
        reference.sum() <= 0
        or current.sum() <= 0
    ):

        raise ValueError(
            "PSI distributions cannot be empty."
        )

    if (
        np.any(reference < 0)
        or np.any(current < 0)
    ):

        raise ValueError(
            "Distribution counts cannot be negative."
        )

    reference = reference / reference.sum()

    current = current / current.sum()

    # Smooth empty bins to avoid division by zero
    # and undefined logarithms.
    reference = np.where(
        reference == 0,
        epsilon,
        reference,
    )

    current = np.where(
        current == 0,
        epsilon,
        current,
    )

    # Renormalize after smoothing.
    reference = reference / reference.sum()

    current = current / current.sum()

    psi = np.sum(
        (current - reference)
        * np.log(current / reference)
    )

    return float(psi)


def build_reference_bins(
    reference,
    n_bins=N_BINS,
):

    edges = np.quantile(
        reference,
        np.linspace(
            0,
            1,
            n_bins + 1,
        ),
    )

    # Discrete or highly repeated features can
    # produce duplicate quantile boundaries.
    edges = np.unique(edges)

    if len(edges) < 2:

        return np.array(
            [-np.inf, np.inf]
        )

    edges = edges.astype(float)

    # Include current observations outside the
    # original training-data range.
    edges[0] = -np.inf

    edges[-1] = np.inf

    return edges


def numeric_drift(
    reference_series,
    current_series,
):

    reference = clean_numeric(
        reference_series
    )

    current = clean_numeric(
        current_series
    )

    ks_result = ks_2samp(
        reference,
        current,
        alternative="two-sided",
        method="auto",
    )

    edges = build_reference_bins(
        reference
    )

    reference_counts, _ = np.histogram(
        reference,
        bins=edges,
    )

    current_counts, _ = np.histogram(
        current,
        bins=edges,
    )

    assert reference_counts.sum() == len(
        reference
    )

    assert current_counts.sum() == len(
        current
    )

    psi = calculate_psi(
        reference_counts,
        current_counts,
    )

    return {
        "ks_statistic": float(
            ks_result.statistic
        ),
        "ks_pvalue": float(
            ks_result.pvalue
        ),
        "psi": psi,
        "bins": len(edges) - 1,
        "reference_count": len(reference),
        "current_count": len(current),
        "reference_missing": int(
            reference_series.isna().sum()
        ),
        "current_missing": int(
            current_series.isna().sum()
        ),
        "status": classify_psi(psi),
    }


def weather_distribution(series):

    values = series.astype("object").where(
        series.notna(),
        "missing",
    )

    unexpected = set(
        values.unique()
    ) - set(WEATHER_CATEGORIES)

    if unexpected:

        raise ValueError(
            f"Unexpected weather categories: "
            f"{unexpected}"
        )

    return (
        values.value_counts()
        .reindex(
            WEATHER_CATEGORIES,
            fill_value=0,
        )
    )


def categorical_weather_drift(
    reference_series,
    current_series,
):

    reference_counts = weather_distribution(
        reference_series
    )

    current_counts = weather_distribution(
        current_series
    )

    psi = calculate_psi(
        reference_counts.to_numpy(),
        current_counts.to_numpy(),
    )

    return {
        "ks_statistic": np.nan,
        "ks_pvalue": np.nan,
        "psi": psi,
        "bins": len(WEATHER_CATEGORIES),
        "reference_count": len(reference_series),
        "current_count": len(current_series),
        "reference_missing": int(
            reference_series.isna().sum()
        ),
        "current_missing": int(
            current_series.isna().sum()
        ),
        "status": classify_psi(psi),
    }


def evaluate_drift(
    reference,
    current,
):

    records = []

    for feature in NUMERIC_FEATURES:

        result = numeric_drift(
            reference[feature],
            current[feature],
        )

        records.append(
            {
                "feature": feature,
                **result,
            }
        )

    weather_result = categorical_weather_drift(
        reference["weather"],
        current["weather"],
    )

    records.append(
        {
            "feature": "weather",
            **weather_result,
        }
    )

    return pd.DataFrame(records)


def create_shifted_dataset(test):

    shifted = test.copy(deep=True)

    shifted["distance_km"] = (
        shifted["distance_km"]
        + DISTANCE_SHIFT_KM
    )

    weather = test["weather"].astype(
        "object"
    )

    heavy_mask = (
        weather.eq("heavy_rain")
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    current_heavy_count = int(
        heavy_mask.sum()
    )

    target_heavy_count = round(
        len(test)
        * TARGET_HEAVY_RAIN_SHARE
    )

    additional_heavy_count = (
        target_heavy_count
        - current_heavy_count
    )

    if additional_heavy_count < 0:

        raise ValueError(
            "Existing heavy-rain count exceeds "
            "the intended simulation target."
        )

    eligible_positions = np.flatnonzero(
        ~heavy_mask
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    selected_positions = rng.choice(
        eligible_positions,
        size=additional_heavy_count,
        replace=False,
    )

    weather_column = shifted.columns.get_loc(
        "weather"
    )

    shifted.iloc[
        selected_positions,
        weather_column,
    ] = "heavy_rain"

    assert int(
        shifted["weather"]
        .eq("heavy_rain")
        .sum()
    ) == target_heavy_count

    return shifted


def print_drift_results(
    results,
    title,
):

    print(f"\n{title}")

    print("=" * 100)

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.8g}",
            na_rep="N/A",
        )
    )

    significant = results.loc[
        results["psi"] > 0.20,
        "feature",
    ].tolist()

    monitoring = results.loc[
        results["psi"].between(
            0.10,
            0.20,
            inclusive="both",
        ),
        "feature",
    ].tolist()

    print(
        "\nSignificant drift features:",
        significant,
    )

    print(
        "Features requiring monitoring:",
        monitoring,
    )


def main():

    train = pd.read_csv(
        ROOT / "data" / "train.csv"
    )

    test = pd.read_csv(
        ROOT / "data" / "test.csv"
    )

    original_test = test.copy(deep=True)

    print("Training observations:", len(train))

    print("Test observations:", len(test))

    natural = evaluate_drift(
        train,
        test,
    )

    print_drift_results(
        natural,
        "Natural drift: training vs original test",
    )

    shifted = create_shifted_dataset(
        test
    )

    print("\nSimulated drift configuration")

    print("=" * 60)

    print("Random seed:", RANDOM_STATE)

    print("Distance increase:", DISTANCE_SHIFT_KM)

    weather_counts = pd.DataFrame(
        {
            "train": weather_distribution(
                train["weather"]
            ),
            "original_test": weather_distribution(
                test["weather"]
            ),
            "shifted_test": weather_distribution(
                shifted["weather"]
            ),
        }
    )

    print("\nWeather category counts:")

    print(weather_counts.to_string())

    print(
        "\nOriginal heavy-rain share:",
        float(
            test["weather"]
            .eq("heavy_rain")
            .fillna(False)
            .mean()
        ),
    )

    print(
        "Shifted heavy-rain share:",
        float(
            shifted["weather"]
            .eq("heavy_rain")
            .fillna(False)
            .mean()
        ),
    )

    simulated = evaluate_drift(
        train,
        shifted,
    )

    print_drift_results(
        simulated,
        "Simulated drift: training vs shifted test",
    )

    pd.testing.assert_frame_equal(
        test,
        original_test,
    )

    print("\nOriginal test dataset preserved: PASS")

    print("\nDrift evaluation completed.")


if __name__ == "__main__":

    main()