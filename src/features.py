from pathlib import Path

import numpy as np
import pandas as pd


RESTAURANTS_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "restaurants.csv"
)

def build_features(df, freq_counts):

    df = df.copy()

    restaurants = pd.read_csv(RESTAURANTS_PATH)

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    timestamps = pd.to_datetime(df["order_ts"])

    df["hour"] = timestamps.dt.hour

    df["is_peak_hour"] = (
        df["hour"].between(19, 21)
    ).astype(int)

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["restaurant_frequency"] = (
        df["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
        .astype(int)
    )

    df["distance_rider_interaction"] = (
        df["distance_km"] * df["rider_load"]
    )

    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[0, 3, 6, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True
    ).astype(object)

    return df