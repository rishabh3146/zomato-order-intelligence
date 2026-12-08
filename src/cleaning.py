import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

MISSING_COLS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather"
]
def audit_stage(df, stage):
    return {
        "stage": stage,
        "rows": len(df),
        "missing_cells": int(df[MISSING_COLS].isna().sum().sum())
    }

def clean_orders(df):
    df = df.copy()

    audit = []

    audit.append(audit_stage(df, "Raw dataset"))

    # Cleaning step 1: Remove exact duplicate rows
    df = df.drop_duplicates(keep="first")

    audit.append(audit_stage(df, "Duplicate removal"))

    # Cleaning step 2: Standardise strings
    df["city"] = df["city"].str.strip().str.title()
    df["city"] = df["city"].replace("Bangalore", "Bengaluru")

    df["weather"] = df["weather"].str.strip()
    df["weather"] = df["weather"].replace("NA", np.nan)

    audit.append(audit_stage(df, "String standardisation"))

    # Cleaning step 3: Correct data types
    df["order_value_inr"] = (
        df["order_value_inr"]
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    timestamps = df["order_ts"].str.strip()

    iso_dates = pd.to_datetime(
        timestamps,
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    indian_dates = pd.to_datetime(
        timestamps,
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    df["order_ts"] = iso_dates.fillna(indian_dates)

    audit.append(audit_stage(df, "Data type conversion"))

    # Cleaning step 4: Remove impossible values
    invalid_items = df["items"] == 0
    invalid_distance = df["distance_km"] < 0

    invalid_rows = invalid_items | invalid_distance

    df = df[~invalid_rows].copy()

    audit.append(audit_stage(df, "Impossible values removal"))

    return df, audit    

def validate_orders(df):

    assert not df.duplicated().any(), \
        "Duplicate rows found"

    expected_cities = {
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune"
    }

    assert set(df["city"].unique()) == expected_cities, \
        "Unexpected city values found"

    assert (df["items"] >= 1).all(), \
        "Invalid item counts found"

    assert (df["distance_km"].dropna() > 0).all(), \
        "Non-positive distances found"

    assert df["order_ts"].notna().all(), \
        "Unparsed timestamps found"

    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59")
    ).all(), "Timestamps outside the expected range"

    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), \
        "Order value column is not numeric"

    print("All validation assertions passed.")

def split_orders(df):
    train, test = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["cancelled"]
    )

    return train, test

def flag_outliers(train, test):
    train = train.copy()
    test = test.copy()

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower)
        | (train["order_value_inr"] > upper)
    ).astype(int)

    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower)
        | (test["order_value_inr"] > upper)
    ).astype(int)

    print("\nIQR outlier detection:")
    print("Q1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower fence:", lower)
    print("Upper fence:", upper)

    return train, test

def impute_train_test(train, test):
    train = train.copy()
    test = test.copy()

    numeric_cols = [
        "distance_km",
        "prep_time_min",
        "rider_load"
    ]

    medians = train[numeric_cols].median()

    weather_mode = train["weather"].mode().iloc[0]

    train[numeric_cols] = train[numeric_cols].fillna(medians)
    test[numeric_cols] = test[numeric_cols].fillna(medians)

    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    assert train.isna().sum().sum() == 0, \
        "Missing values remain in imputed training data"

    assert test.isna().sum().sum() == 0, \
        "Missing values remain in imputed testing data"

    print("\nTraining-derived imputation values:")
    print(medians)
    print("Weather mode:", weather_mode)

    return train, test

def main():
    df = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""]
    )

    cleaned_df, audit = clean_orders(df)

    audit_df = pd.DataFrame(audit)

    print("\nCleaning audit:")
    print(audit_df.to_string(index=False))

    print("\nCleaned orders:", len(cleaned_df))

    validate_orders(cleaned_df)

    train, test = split_orders(cleaned_df)

    print("\nDataset split:")
    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    print("\nCancellation rates:")
    print("Cleaned dataset:", cleaned_df["cancelled"].mean())
    print("Training dataset:", train["cancelled"].mean())
    print("Testing dataset:", test["cancelled"].mean())

    assert len(train) + len(test) == len(cleaned_df), \
        "Rows lost during splitting"

    assert set(train["order_id"]).isdisjoint(set(test["order_id"])), \
        "Overlapping order IDs found"

    print("\nSplit validation passed.")

    train, test = flag_outliers(train, test)

    print("\nOutlier counts:")
    print("Training outliers:", train["is_value_outlier"].sum())
    print("Testing outliers:", test["is_value_outlier"].sum())

    print("\nOutlier percentages:")
    print("Training:", train["is_value_outlier"].mean() * 100)
    print("Testing:", test["is_value_outlier"].mean() * 100)

    assert len(train) == 9568, "Training rows changed"
    assert len(test) == 2392, "Testing rows changed"

    print("\nOutlier flagging validation passed.")

    print("\nMissing cells before imputation:")
    print("Training:", train.isna().sum().sum())
    print("Testing:", test.isna().sum().sum())

    train_imputed, test_imputed = impute_train_test(train, test)

    print("\nMissing cells after imputation:")
    print("Training:", train_imputed.isna().sum().sum())
    print("Testing:", test_imputed.isna().sum().sum())

    print("\nOriginal split missing cells retained:")
    print("Training:", train.isna().sum().sum())
    print("Testing:", test.isna().sum().sum())

    assert len(train_imputed) == len(train)
    assert len(test_imputed) == len(test)

    print("\nImputation validation passed.")

    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

    train_imputed.to_csv("data/train_imputed.csv", index=False)
    test_imputed.to_csv("data/test_imputed.csv", index=False)

    print("\nAll four split datasets saved successfully.")

    return {
        "audit": audit_df,
        "raw_rows": len(df),
        "cleaned_rows": len(cleaned_df),
        "train_rows": len(train),
        "test_rows": len(test),

        "cleaned_cancellation_rate": cleaned_df["cancelled"].mean(),
        "train_cancellation_rate": train["cancelled"].mean(),
        "test_cancellation_rate": test["cancelled"].mean(),

        "train_outliers": int(train["is_value_outlier"].sum()),
        "test_outliers": int(test["is_value_outlier"].sum()),

        "train_outlier_percentage": train["is_value_outlier"].mean() * 100,
        "test_outlier_percentage": test["is_value_outlier"].mean() * 100,

        "train_missing_before": int(train.isna().sum().sum()),
        "test_missing_before": int(test.isna().sum().sum()),

        "train_missing_after": int(train_imputed.isna().sum().sum()),
        "test_missing_after": int(test_imputed.isna().sum().sum()),

        "imputation_medians": train[MISSING_COLS[:3]].median(),
        "imputation_weather_mode": train["weather"].mode().iloc[0],

        "outlier_q1": train["order_value_inr"].quantile(0.25),
        "outlier_q3": train["order_value_inr"].quantile(0.75)
    }

if __name__ == "__main__":
    main()