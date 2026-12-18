from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class OrderPredictionRequest(BaseModel):
    """Shared raw input contract for predictive models."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    restaurant_id: int = Field(gt=0, strict=True)

    order_ts: datetime

    city: Literal[
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai",
        "Pune",
    ]

    items: int = Field(ge=1, strict=True)

    order_value_inr: float = Field(gt=0)

    distance_km: float = Field(ge=0)

    prep_time_min: float = Field(ge=0)

    rider_load: float = Field(ge=0)

    weather: Literal[
        "clear",
        "rain",
        "heavy_rain",
    ]

    payment_mode: Literal[
        "card",
        "cod",
        "upi",
        "wallet",
    ]

    promo_used: int = Field(
        ge=0,
        le=1,
        strict=True,
    )


class ETAPredictionResponse(BaseModel):
    """ETA prediction in minutes."""

    model_config = ConfigDict(allow_inf_nan=False)

    eta_minutes: float = Field(gt=0)

    model_version: str


class CancelRiskResponse(BaseModel):
    """Cancellation probability and threshold-based flag."""

    model_config = ConfigDict(allow_inf_nan=False)

    cancel_probability: float = Field(
        ge=0,
        le=1,
    )

    flag: Literal[0, 1]

    threshold: float = Field(
        ge=0,
        le=1,
    )

    model_version: str


class SupportRequest(BaseModel):
    """Customer support question."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError(
                "Question must not be empty."
            )

        return value


class SupportResponse(BaseModel):
    """Guarded customer support response."""

    answer: str

    refused: bool

    sources: list[str]

    guardrails: dict[str, Any]