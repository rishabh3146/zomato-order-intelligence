import pandas as pd
import numpy as np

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

if __name__ == "__main__":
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