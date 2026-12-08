import pandas as pd
import numpy as np


def merge_training_data(train, restaurants, customers):

    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant"
    )

    customers = customers.drop(columns=["city"])

    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer"
    )

    assert not (
        merged["_merge_restaurant"] == "left_only"
    ).any(), "Unmatched restaurant IDs found"

    assert not (
        merged["_merge_customer"] == "left_only"
    ).any(), "Unmatched customer IDs found"

    assert len(merged) == len(train), \
        "Row count changed during merging"

    return merged

def city_weather_summary(merged):

    summary = merged.groupby(
        ["city", "weather"],
        as_index=False
    ).agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    )

    return summary

def city_delay_summary(merged):
    df = merged.copy()

    df["is_delayed"] = df["delivery_time_min"] > 60

    summary = df.groupby(
        "city",
        as_index=False
    ).agg(
        delayed_percentage=("is_delayed", "mean")
    )

    summary["delayed_percentage"] *= 100

    return summary

def numpy_city_delay_summary(merged):
    delivery_times = merged["delivery_time_min"].to_numpy()
    cities = merged["city"].to_numpy()

    unique_cities = np.unique(cities)

    city_mask = cities[:, None] == unique_cities[None, :]

    delayed_mask = delivery_times > 60

    total_orders = city_mask.sum(axis=0)

    delayed_orders = (
        city_mask & delayed_mask[:, None]
    ).sum(axis=0)

    delayed_percentage = (
        delayed_orders / total_orders
    ) * 100

    return pd.DataFrame({
        "city": unique_cities,
        "delayed_percentage": delayed_percentage
    })

def numpy_city_weather_summary(merged):
    delivery_times = merged["delivery_time_min"].to_numpy()
    cities = merged["city"].to_numpy()
    weather = merged["weather"].to_numpy()

    unique_cities = np.unique(cities)

    unique_weather = np.array([
        "clear",
        "rain",
        "heavy_rain"
    ])

    city_mask = cities[:, None] == unique_cities[None, :]

    weather_mask = weather[:, None] == unique_weather[None, :]

    combined_mask = (
        city_mask[:, :, None]
        & weather_mask[:, None, :]
    )

    order_counts = combined_mask.sum(axis=0)

    delivery_sums = (
        combined_mask * delivery_times[:, None, None]
    ).sum(axis=0)

    mean_delivery_times = delivery_sums / order_counts

    return pd.DataFrame(
        mean_delivery_times,
        index=unique_cities,
        columns=unique_weather
    )

def skewness_analysis(train):
    columns = [
        "delivery_time_min",
        "order_value_inr"
    ]

    original_skewness = train[columns].skew()

    log_transformed = np.log1p(train[columns])

    transformed_skewness = log_transformed.skew()

    summary = pd.DataFrame({
        "original_skewness": original_skewness,
        "log_transformed_skewness": transformed_skewness
    })

    return summary

def correlation_analysis(train):
    numeric_data = train.select_dtypes(include="number")

    numeric_data = numeric_data.drop(
        columns=[
            "order_id",
            "customer_id",
            "restaurant_id",
            "refund_issued"
        ]
    )

    correlation_matrix = numeric_data.corr(method="pearson")

    correlations = correlation_matrix["delivery_time_min"]

    correlations = correlations.drop("delivery_time_min")

    top_three = correlations.abs().sort_values(
        ascending=False
    ).head(3)

    summary = pd.DataFrame({
        "correlation": correlations.loc[top_three.index],
        "absolute_correlation": top_three
    })

    return summary

def data_quality_analysis(raw):

    df = raw.drop_duplicates(keep="first").copy()

    # Accuracy
    invalid_items = df["items"] == 0
    invalid_distance = df["distance_km"] < 0

    # Completeness
    missing_cols = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather"
    ]

    missing_rows = df[missing_cols].isna().any(axis=1)
    weather_na = df["weather"].str.strip() == "NA"

    # Consistency
    standardised_city = (
        df["city"].str.strip().str.title()
        .replace("Bangalore", "Bengaluru")
    )

    inconsistent_city = df["city"] != standardised_city

    alternate_dates = df["order_ts"].str.contains(
        "/", regex=False
    )

    formatted_values = df["order_value_inr"].str.contains(
        "INR|,", regex=True
    )

    # Timeliness
    iso_dates = pd.to_datetime(
        df["order_ts"],
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    indian_dates = pd.to_datetime(
        df["order_ts"],
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    timestamps = iso_dates.fillna(indian_dates)

    outside_window = ~timestamps.between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59")
    )

    summary = pd.DataFrame({
        "dimension": [
            "Accuracy",
            "Completeness",
            "Consistency",
            "Timeliness"
        ],
        "affected_rows": [
            (invalid_items | invalid_distance).sum(),
            (missing_rows | weather_na).sum(),
            (
                inconsistent_city
                | alternate_dates
                | formatted_values
            ).sum(),
            outside_window.sum()
        ],
        "cleaning_step": [
            "Step 4",
            "Step 2 and Task A4 imputation",
            "Steps 2 and 3",
            "Step 3 and Task A3 validation"
        ]
    })

    print("\nIndividual defect counts:")
    print("Zero item counts:", invalid_items.sum())
    print("Negative distances:", invalid_distance.sum())
    print("Rows with genuine missing values:", missing_rows.sum())
    print("Literal weather NA:", weather_na.sum())
    print("Inconsistent cities:", inconsistent_city.sum())
    print("Alternative date formats:", alternate_dates.sum())
    print("Formatted order values:", formatted_values.sum())
    print("Unparsed timestamps:", timestamps.isna().sum())
    print("Outside timestamp window:", outside_window.sum())

    return summary

def main():

    train = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    print("Training shape:", train.shape)
    print("Restaurants shape:", restaurants.shape)
    print("Customers shape:", customers.shape)

    merged = merge_training_data(
        train,
        restaurants,
        customers
    )

    print("\nMerged dataset shape:", merged.shape)

    print("\nRestaurant merge results:")
    print(merged["_merge_restaurant"].value_counts())

    print("\nCustomer merge results:")
    print(merged["_merge_customer"].value_counts())

    print("\nMerged columns:")
    print(merged.columns.tolist())

    print("\nMissing cells after merging:")
    print(merged.isna().sum().sum())

    print("\nMerge validation passed.")

    summary = city_weather_summary(merged)

    print("\nCity and weather summary:")
    print(summary.to_string(index=False))

    print("\nSummary shape:", summary.shape)

    print("Total aggregated orders:", summary["order_count"].sum())

    assert summary["order_count"].sum() == len(merged), \
        "Orders lost during aggregation"

    print("\nAggregation validation passed.")

    delay_summary = city_delay_summary(merged)

    print("\nPercentage of orders exceeding 60 minutes:")
    print(delay_summary.to_string(index=False))

    print("\nDelay summary shape:", delay_summary.shape)

    assert len(delay_summary) == 5, \
        "Unexpected number of cities"

    assert delay_summary["delayed_percentage"].between(
        0, 100
    ).all(), "Invalid delay percentages"

    print("\nDelay summary validation passed.")

    numpy_delay = numpy_city_delay_summary(merged)

    print("\nNumPy city delay summary:")
    print(numpy_delay.to_string(index=False))

    pandas_values = delay_summary.sort_values(
        "city"
    )["delayed_percentage"].to_numpy()

    numpy_values = numpy_delay.sort_values(
        "city"
    )["delayed_percentage"].to_numpy()

    max_difference = np.max(
        np.abs(pandas_values - numpy_values)
    )

    print("\nMaximum absolute difference:", max_difference)

    assert max_difference <= 1e-6, \
        "NumPy and Pandas delay results do not match"

    print("\nNumPy delay verification passed.")

    numpy_weather = numpy_city_weather_summary(merged)

    print("\nNumPy city-weather mean delivery times:")
    print(numpy_weather.to_string())

    pandas_weather = summary.pivot(
        index="city",
        columns="weather",
        values="mean_delivery_time"
    )

    pandas_weather = pandas_weather.reindex(
        index=numpy_weather.index,
        columns=numpy_weather.columns
    )

    max_weather_difference = np.max(
        np.abs(
            pandas_weather.to_numpy()
            - numpy_weather.to_numpy()
        )
    )

    print("\nNumPy matrix shape:", numpy_weather.shape)

    print(
        "Maximum absolute difference:",
        max_weather_difference
    )

    assert numpy_weather.shape == (5, 3), \
        "Unexpected matrix shape"

    assert max_weather_difference <= 1e-6, \
        "NumPy and Pandas weather results do not match"

    print("\nNumPy weather verification passed.")

    skewness_summary = skewness_analysis(train)

    print("\nSkewness analysis:")
    print(skewness_summary.to_string())

    assert skewness_summary.shape == (2, 2), \
        "Unexpected skewness summary shape"

    assert np.isfinite(skewness_summary.to_numpy()).all(), \
        "Invalid skewness values"

    print("\nSkewness analysis validation passed.")

    correlation_summary = correlation_analysis(train)

    print("\nTop three correlated features:")
    print(correlation_summary.to_string())

    assert len(correlation_summary) == 3, \
        "Expected three correlated features"

    assert correlation_summary["correlation"].between(
        -1, 1
    ).all(), "Invalid correlation coefficients"

    print("\nCorrelation analysis validation passed.")

    raw = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )

    quality_summary = data_quality_analysis(raw)

    print("\nData-quality assessment:")
    print(quality_summary.to_string(index=False))

    assert len(quality_summary) == 4, \
        "Expected four data-quality dimensions"

    print("\nData-quality assessment validation passed.")
    return {
        "city_weather_summary": summary,
        "city_delay_summary": delay_summary,
        "numpy_delay_summary": numpy_delay,
        "numpy_weather_summary": numpy_weather,
        "max_delay_difference": max_difference,
        "max_weather_difference": max_weather_difference,
        "skewness_summary": skewness_summary,
        "correlation_summary": correlation_summary,
        "quality_summary": quality_summary
    }

if __name__ == "__main__":
    main()