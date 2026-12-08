import pandas as pd
import numpy as np
from scipy import stats

ALPHA = 0.05


def weather_normality_test(train):

    clear = train.loc[
        train["weather"] == "clear",
        "delivery_time_min"
    ]

    rain = train.loc[
        train["weather"] == "rain",
        "delivery_time_min"
    ]

    clear_sample = clear.sample(
        n=500,
        random_state=42
    )

    rain_sample = rain.sample(
        n=500,
        random_state=42
    )

    clear_result = stats.shapiro(clear_sample)
    rain_result = stats.shapiro(rain_sample)

    summary = pd.DataFrame({
        "weather": ["clear", "rain"],
        "sample_size": [
            len(clear_sample),
            len(rain_sample)
        ],
        "statistic": [
            clear_result.statistic,
            rain_result.statistic
        ],
        "p_value": [
            clear_result.pvalue,
            rain_result.pvalue
        ]
    })

    summary["reject_normality"] = (
        summary["p_value"] <= ALPHA
    )

    return summary

def weather_comparison_test(train, normality_summary):

    clear = train.loc[
        train["weather"] == "clear",
        "delivery_time_min"
    ]

    rain = train.loc[
        train["weather"] == "rain",
        "delivery_time_min"
    ]

    if normality_summary["reject_normality"].any():

        result = stats.mannwhitneyu(
            clear,
            rain,
            alternative="two-sided"
        )

        test_name = "Mann-Whitney U"

        h0 = "Clear and rain delivery-time distributions are identical"
        h1 = "Clear and rain delivery-time distributions differ"

    else:

        result = stats.ttest_ind(
            clear,
            rain,
            equal_var=False,
            alternative="two-sided"
        )

        test_name = "Welch independent two-sample t-test"

        h0 = "Mean delivery times are equal"
        h1 = "Mean delivery times differ"

    return {
        "test": test_name,
        "h0": h0,
        "h1": h1,
        "clear_count": len(clear),
        "rain_count": len(rain),
        "clear_mean": clear.mean(),
        "rain_mean": rain.mean(),
        "clear_median": clear.median(),
        "rain_median": rain.median(),
        "statistic": result.statistic,
        "p_value": result.pvalue,
        "alpha": ALPHA,
        "reject_h0": bool(result.pvalue <= ALPHA)
    }

def city_comparison_test(train, normality_summary):

    cities = sorted(train["city"].unique())

    groups = [
        train.loc[
            train["city"] == city,
            "delivery_time_min"
        ].to_numpy()
        for city in cities
    ]

    assert len(groups) == 5, "Expected five city groups"

    city_summary = train.groupby("city").agg(
        order_count=("order_id", "count"),
        mean_delivery_time=("delivery_time_min", "mean"),
        median_delivery_time=("delivery_time_min", "median")
    )

    if normality_summary["reject_normality"].any():

        result = stats.kruskal(*groups)

        test_name = "Kruskal-Wallis"

        h0 = "Delivery-time distributions are identical across all cities"
        h1 = "At least one city's delivery-time distribution differs"

    else:

        result = stats.f_oneway(*groups)

        test_name = "One-way ANOVA"

        h0 = "Mean delivery times are equal across all cities"
        h1 = "At least one city's mean delivery time differs"

    test_result = {
        "test": test_name,
        "h0": h0,
        "h1": h1,
        "number_of_groups": len(groups),
        "statistic": result.statistic,
        "p_value": result.pvalue,
        "alpha": ALPHA,
        "reject_h0": bool(result.pvalue <= ALPHA)
    }

    return city_summary, test_result

def payment_cancellation_test(train):

    observed = pd.crosstab(
        train["payment_mode"],
        train["cancelled"]
    )

    result = stats.chi2_contingency(observed)

    expected = pd.DataFrame(
        result.expected_freq,
        index=observed.index,
        columns=observed.columns
    )

    cancellation_rates = (
        observed[1] / observed.sum(axis=1)
    ) * 100

    test_result = {
        "test": "Chi-square test of independence",
        "h0": "Payment mode and cancellation are independent",
        "h1": "Payment mode and cancellation are associated",
        "statistic": result.statistic,
        "p_value": result.pvalue,
        "degrees_of_freedom": result.dof,
        "minimum_expected_frequency": expected.min().min(),
        "alpha": ALPHA,
        "reject_h0": bool(result.pvalue <= ALPHA)
    }

    return observed, expected, cancellation_rates, test_result

def delivery_time_confidence_interval(train):

    delivery_times = train["delivery_time_min"]

    n = len(delivery_times)

    mean = delivery_times.mean()

    std = delivery_times.std(ddof=1)

    standard_error = std / np.sqrt(n)

    margin_of_error = 1.96 * standard_error

    lower = mean - margin_of_error
    upper = mean + margin_of_error

    return {
        "confidence_level": 0.95,
        "sample_size": n,
        "sample_mean": mean,
        "sample_std": std,
        "standard_error": standard_error,
        "margin_of_error": margin_of_error,
        "lower_bound": lower,
        "upper_bound": upper
    }

def main():

    train = pd.read_csv("data/train_imputed.csv")

    normality_summary = weather_normality_test(train)

    print("Shapiro-Wilk normality tests:")
    print(normality_summary.to_string(index=False))

    print("\nSignificance level:", ALPHA)

    if normality_summary["reject_normality"].any():
        print("Selected test: Mann-Whitney U")
    else:
        print("Selected test: Independent two-sample t-test")

    weather_result = weather_comparison_test(
        train,
        normality_summary
    )

    print("\nWeather comparison test:")

    for key, value in weather_result.items():
        print(f"{key}: {value}")

    if weather_result["reject_h0"]:
        print(
            "\nDecision: Delivery-time distributions "
            "differ significantly between clear and rainy weather."
        )
    else:
        print(
            "\nDecision: Insufficient evidence of a "
            "delivery-time distribution difference."
        )

    city_summary, city_result = city_comparison_test(
        train,
        normality_summary
    )

    print("\nCity delivery-time summary:")
    print(city_summary.to_string())

    print("\nCity comparison test:")

    for key, value in city_result.items():
        print(f"{key}: {value}")

    if city_result["reject_h0"]:
        print(
            "\nDecision: Delivery-time distributions "
            "differ significantly across cities."
        )
    else:
        print(
            "\nDecision: Insufficient evidence of "
            "delivery-time distribution differences across cities."
        )

    observed, expected, cancellation_rates, payment_result = (
        payment_cancellation_test(train)
    )

    print("\nObserved frequency table:")
    print(observed.to_string())

    print("\nExpected frequency table:")
    print(expected.to_string())

    print("\nCancellation percentages by payment mode:")
    print(cancellation_rates.to_string())

    print("\nPayment and cancellation independence test:")

    for key, value in payment_result.items():
        print(f"{key}: {value}")

    assert observed.to_numpy().sum() == len(train), \
        "Orders missing from contingency table"

    if payment_result["reject_h0"]:
        print(
            "\nDecision: Payment mode and cancellation "
            "status are significantly associated."
        )
    else:
        print(
            "\nDecision: Insufficient evidence of an "
            "association between payment mode and cancellation."
        )

    print(
        "\nAssociation does not establish causation because "
        "other variables may influence both payment choice "
        "and cancellation risk."
    )

    confidence_result = delivery_time_confidence_interval(
        train
    )

    print("\n95% confidence interval for mean delivery time:")

    for key, value in confidence_result.items():
        print(f"{key}: {value}")

    assert confidence_result["sample_size"] == 9568, \
        "Unexpected sample size"

    assert (
        confidence_result["lower_bound"]
        < confidence_result["sample_mean"]
        < confidence_result["upper_bound"]
    ), "Invalid confidence interval"

    print("\nConfidence interval validation passed.")

    print(
        "\nType I error: Concluding that delivery-time "
        "distributions differ between clear and rainy "
        "weather when they actually do not."
    )

    print(
        "\nType II error: Failing to detect a difference "
        "between clear and rainy delivery-time distributions "
        "when a genuine difference exists."
    )

    print(
        "\nConfidence interval interpretation: If we repeatedly "
        "sampled and constructed intervals using the same method, "
        "approximately 95 percent of those intervals would "
        "contain the true population mean, assuming the "
        "method's conditions hold."
    )

    return {
        "normality_summary": normality_summary,
        "weather_result": weather_result,
        "city_summary": city_summary,
        "city_result": city_result,
        "observed_frequencies": observed,
        "expected_frequencies": expected,
        "cancellation_rates": cancellation_rates,
        "payment_result": payment_result,
        "confidence_result": confidence_result
    }

if __name__ == "__main__":
    main()