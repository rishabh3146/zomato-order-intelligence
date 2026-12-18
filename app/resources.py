from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features
from src.eta_artifact import load_eta_pipeline
from src.cancel_final import load_threshold_config
from src.experiment_tracking import calculate_sha256


ROOT = Path(__file__).resolve().parents[1]

ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"

CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"

CANCEL_THRESHOLD_PATH = (
    ROOT / "models" / "cancel_threshold.json"
)

TRAIN_PATH = ROOT / "data" / "train.csv"

RESTAURANTS_PATH = ROOT / "data" / "restaurants.csv"

EXPECTED_FEATURE_COUNT = 31


@dataclass(frozen=True)
class ModelResources:

    eta_pipeline: Pipeline

    cancel_pipeline: Pipeline

    cancel_threshold: float

    eta_version: str

    cancel_version: str

    eta_features: tuple[str, ...]

    cancel_features: tuple[str, ...]

    restaurant_ids: frozenset[int]


def validate_pipeline(pipeline, name):

    if not isinstance(pipeline, Pipeline):
        raise TypeError(
            f"{name}: expected a fitted sklearn Pipeline."
        )

    expected_steps = [
        "features",
        "preprocessor",
        "model",
    ]

    if list(pipeline.named_steps) != expected_steps:
        raise ValueError(
            f"{name}: unexpected pipeline structure."
        )

    transformer = pipeline.named_steps["features"]

    if not isinstance(transformer, FunctionTransformer):
        raise TypeError(
            f"{name}: invalid feature transformer."
        )

    if transformer.func is not build_features:
        raise ValueError(
            f"{name}: unexpected feature-building function."
        )

    frequency_counts = (
        transformer.kw_args or {}
    ).get("freq_counts")

    if not isinstance(frequency_counts, dict):
        raise ValueError(
            f"{name}: stored frequency mapping missing."
        )

    if not frequency_counts:
        raise ValueError(
            f"{name}: stored frequency mapping is empty."
        )

    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = tuple(
        str(feature)
        for feature in preprocessor.get_feature_names_out()
    )

    estimator = pipeline.named_steps["model"]

    if (
        len(feature_names) != EXPECTED_FEATURE_COUNT
        or estimator.n_features_in_ != EXPECTED_FEATURE_COUNT
    ):
        raise ValueError(
            f"{name}: unexpected transformed feature count."
        )

    return feature_names


def load_resources():

    print("Loading predictive model resources...")

    eta_pipeline = load_eta_pipeline()

    cancel_pipeline = joblib.load(
        CANCEL_MODEL_PATH
    )

    eta_features = validate_pipeline(
        eta_pipeline,
        "ETA",
    )

    cancel_features = validate_pipeline(
        cancel_pipeline,
        "Cancellation",
    )

    if list(cancel_pipeline.classes_) != [0, 1]:
        raise ValueError(
            "Unexpected cancellation class ordering."
        )

    threshold_config = load_threshold_config(
        CANCEL_THRESHOLD_PATH,
        TRAIN_PATH,
    )

    cancel_threshold = float(
        threshold_config["threshold"]
    )

    if not 0 <= cancel_threshold <= 1:
        raise ValueError(
            "Invalid cancellation threshold."
        )

    restaurants = pd.read_csv(
        RESTAURANTS_PATH
    )

    if restaurants["restaurant_id"].isna().any():
        raise ValueError(
            "Missing restaurant identifiers."
        )

    if not restaurants["restaurant_id"].is_unique:
        raise ValueError(
            "Duplicate restaurant identifiers."
        )

    restaurant_ids = frozenset(
        restaurants["restaurant_id"].astype(int)
    )

    if not restaurant_ids:
        raise ValueError(
            "Restaurant metadata is empty."
        )

    resources = ModelResources(
        eta_pipeline=eta_pipeline,
        cancel_pipeline=cancel_pipeline,
        cancel_threshold=cancel_threshold,
        eta_version=calculate_sha256(ETA_MODEL_PATH),
        cancel_version=calculate_sha256(CANCEL_MODEL_PATH),
        eta_features=eta_features,
        cancel_features=cancel_features,
        restaurant_ids=restaurant_ids,
    )

    print("ETA resources loaded successfully.")
    print("Cancellation resources loaded successfully.")
    print("Restaurant metadata loaded successfully.")
    print("Predictive resources ready.")

    return resources