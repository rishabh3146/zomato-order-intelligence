import logging

from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter

import pandas as pd

from fastapi import FastAPI, HTTPException, Request

from app.assistant import (
    answer_with_details,
    REFUSAL_MESSAGE,
)

from app.resources import load_resources

from mlops.monitoring import (
    PredictionMonitor,
    PREDICTION_ENDPOINTS,
)

from app.schemas import (
    OrderPredictionRequest,
    ETAPredictionResponse,
    CancelRiskResponse,
    SupportRequest,
    SupportResponse,
)



logger = logging.getLogger(__name__)

support_lock = Lock()

# Historical held-out ETA coverage within ±5 minutes.
# Recalculate whenever the deployed ETA model changes.
ETA_CONFIDENCE = 1842 / 2392


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.resources = load_resources()

    app.state.monitor = PredictionMonitor()

    try:
        yield

    finally:
        del app.state.monitor

        del app.state.resources

        print("Application resources released.")


app = FastAPI(
    title="Zomato Order Intelligence Platform",
    description=(
        "ETA prediction, cancellation-risk prediction "
        "and guarded customer support."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def monitor_prediction_requests(
    request: Request,
    call_next,
):

    endpoint = request.url.path

    if (
        request.method != "POST"
        or endpoint not in PREDICTION_ENDPOINTS
    ):

        return await call_next(request)

    started = perf_counter()

    status_code = 500

    resources = request.app.state.resources

    model_version = (
        resources.eta_version
        if endpoint == "/predict/eta"
        else resources.cancel_version
    )

    try:

        response = await call_next(request)

        status_code = response.status_code

        return response

    finally:

        latency_ms = (
            perf_counter() - started
        ) * 1000

        request.app.state.monitor.record(
            endpoint=endpoint,
            model_version=model_version,
            prediction=getattr(
                request.state,
                "prediction",
                None,
            ),
            confidence=getattr(
                request.state,
                "confidence",
                None,
            ),
            flag=getattr(
                request.state,
                "flag",
                None,
            ),
            latency_ms=latency_ms,
            status_code=status_code,
        )

@app.get("/")
def root():

    return {
        "message": "Welcome to the Zomato Order Intelligence Platform"
    }


@app.get("/health")
def health():

    return {"status": "ok"}


@app.get("/info")
def info(request: Request):

    resources = request.app.state.resources

    return {
        "models": {
            "eta": {
                "name": "Lasso",
                "version": resources.eta_version,
                "features": list(resources.eta_features),
            },
            "cancel_risk": {
                "name": "Logistic Regression",
                "version": resources.cancel_version,
                "features": list(resources.cancel_features),
                "threshold": resources.cancel_threshold,
                "decision_rule": "probability > threshold",
            },
        },
        "prediction_input_fields": list(
            OrderPredictionRequest.model_fields
        ),
    }


def prepare_prediction_input(payload, resources):

    if payload.restaurant_id not in resources.restaurant_ids:

        raise HTTPException(
            status_code=422,
            detail="Unknown restaurant_id.",
        )

    return pd.DataFrame(
        [payload.model_dump()]
    )

@app.post(
    "/predict/eta",
    response_model=ETAPredictionResponse,
)
def predict_eta(
    payload: OrderPredictionRequest,
    request: Request,
):

    resources = request.app.state.resources

    X = prepare_prediction_input(
        payload,
        resources,
    )

    prediction = float(
        resources.eta_pipeline.predict(X)[0]
    )

    response = ETAPredictionResponse(
    eta_minutes=prediction,
    model_version=resources.eta_version,
    )

    request.state.prediction = prediction
    request.state.confidence = ETA_CONFIDENCE
    return response


@app.post(
    "/predict/cancel-risk",
    response_model=CancelRiskResponse,
)
def predict_cancel_risk(
    payload: OrderPredictionRequest,
    request: Request,
):

    resources = request.app.state.resources

    X = prepare_prediction_input(
        payload,
        resources,
    )

    probability = float(
        resources.cancel_pipeline.predict_proba(X)[0, 1]
    )

    threshold = resources.cancel_threshold

    flag = int(probability > threshold)

    response = CancelRiskResponse(
    cancel_probability=probability,
    flag=flag,
    threshold=threshold,
    model_version=resources.cancel_version,

    )

    request.state.prediction = probability
    request.state.confidence = (
    probability
    if flag == 1
    else 1.0 - probability
    )

    request.state.flag = flag

    return response



@app.post(
    "/support/ask",
    response_model=SupportResponse,
)
def ask_support(payload: SupportRequest):

    try:

        with support_lock:

            details = answer_with_details(
                payload.question
            )

        refused = details["refusal_reason"] is not None

        guards = details["guardrails"]

        security = guards["security"]

        public_guardrails = {
            "route": guards["route"],
            "rag_executed": guards["rag_executed"],
            "refusal_reason": details["refusal_reason"],
            "content": guards["content"],
            "security": (
                {
                    key: security[key]
                    for key in [
                        "action",
                        "level1_detected",
                        "level2_detected",
                        "level2_status",
                        "fallback_used",
                    ]
                }
                if security is not None
                else None
            ),
            "threshold": {
                "passed": details["threshold_passed"],
            },
            "output": {
                "applied": True,
                **{
                    key: value
                    for key, value in guards["output"].items()
                    if type(value) in (bool, int)
                },
            },
        }

        return SupportResponse(
            answer=details["answer"],
            refused=refused,
            sources=(
                []
                if refused
                else details["verified_doc_ids"]
            ),
            guardrails=public_guardrails,
        )

    except Exception as exc:

        logger.warning(
            "Support processing failed: %s",
            type(exc).__name__,
        )

        return SupportResponse(
            answer=REFUSAL_MESSAGE,
            refused=True,
            sources=[],
            guardrails={
                "route": "support_unavailable",
                "refusal_reason": "support_processing_failed",
                "rag_executed": None,
                "content": None,
                "security": None,
                "threshold": {
                    "passed": None,
                },
                "output": None,
            },
        )