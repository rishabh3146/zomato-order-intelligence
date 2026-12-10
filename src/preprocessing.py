from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler,
    OneHotEncoder
)

from src.features import build_features
from src.frequency_transformer import (
    RestaurantFrequencyTransformer
)

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rider_interaction"
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band"
]

def build_preprocessor(linear_family=True):

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if linear_family:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(
        steps=numeric_steps
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    drop="first" if linear_family else None,
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor

def build_model_pipeline(
    model,
    freq_counts=None,
    linear_family=True
):

    if freq_counts is None:

        feature_transformer = (
            RestaurantFrequencyTransformer()
        )

    else:

        feature_transformer = FunctionTransformer(
            build_features,
            kw_args={
                "freq_counts": freq_counts
            },
            validate=False
        )

    return Pipeline(
        steps=[
            (
                "features",
                feature_transformer
            ),
            (
                "preprocessor",
                build_preprocessor(
                    linear_family=linear_family
                )
            ),
            ("model", model)
        ]
    )