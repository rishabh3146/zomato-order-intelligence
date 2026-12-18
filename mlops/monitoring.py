import json
import math

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_LOG_PATH = (
    ROOT / "logs" / "predictions.jsonl"
)

PREDICTION_ENDPOINTS = {
    "/predict/eta",
    "/predict/cancel-risk",
}

CANCEL_WINDOW_SIZE = 100


class PredictionMonitor:
    """Thread-safe prediction logging and monitoring."""

    def __init__(
        self,
        log_path=DEFAULT_LOG_PATH,
    ):

        self.log_path = Path(log_path)

        self._lock = Lock()

        self._total_predictions = 0

        self._total_errors = 0

        self._cancel_flags = deque(
            maxlen=CANCEL_WINDOW_SIZE
        )

        self._latencies_ms = []

    def record(
        self,
        *,
        endpoint,
        model_version,
        prediction,
        confidence,
        latency_ms,
        status_code,
        flag=None,
    ):

        """Record one prediction request without raw input data."""

        if endpoint not in PREDICTION_ENDPOINTS:

            raise ValueError(
                f"Unsupported prediction endpoint: {endpoint}"
            )

        latency_ms = float(latency_ms)

        if (
            not math.isfinite(latency_ms)
            or latency_ms < 0
        ):

            raise ValueError(
                "Latency must be finite and non-negative."
            )

        status_code = int(status_code)

        successful = (
            200 <= status_code < 300
        )

        if successful:

            prediction = float(prediction)

            confidence = float(confidence)

            if not math.isfinite(prediction):

                raise ValueError(
                    "Prediction must be finite."
                )

            if (
                not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):

                raise ValueError(
                    "Confidence must be within [0, 1]."
                )

            if endpoint == "/predict/eta":

                if prediction <= 0:

                    raise ValueError(
                        "ETA prediction must be positive."
                    )

                flag = None

            else:

                if not 0 <= prediction <= 1:

                    raise ValueError(
                        "Cancellation probability must be within [0, 1]."
                    )

                if flag not in (0, 1):

                    raise ValueError(
                        "Cancellation flag must be 0 or 1."
                    )

                flag = int(flag)

        else:

            prediction = None

            confidence = None

            flag = None

        entry = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "model_version": str(
                model_version
            ),

            "endpoint": endpoint,

            "prediction": prediction,

            "confidence": confidence,

            "latency_ms": latency_ms,

            "status_code": status_code,

            "flag": flag,
        }

        line = json.dumps(
            entry,
            allow_nan=False,
        )

        with self._lock:

            self.log_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with self.log_path.open(
                "a",
                encoding="utf-8",
            ) as file:

                file.write(line + "\n")

            self._latencies_ms.append(
                latency_ms
            )

            if successful:

                self._total_predictions += 1

                if endpoint == "/predict/cancel-risk":

                    self._cancel_flags.append(flag)

            else:

                self._total_errors += 1

    def snapshot(self):

        """Return the current monitoring metrics."""

        with self._lock:

            total_predictions = (
                self._total_predictions
            )

            total_errors = (
                self._total_errors
            )

            cancel_flags = list(
                self._cancel_flags
            )

            latencies = list(
                self._latencies_ms
            )

        flagged_share = (
            float(np.mean(cancel_flags))
            if cancel_flags
            else None
        )

        if latencies:

            p50, p95, p99 = np.percentile(
                latencies,
                [50, 95, 99],
            )

            latency_distribution = {
                "count": len(latencies),
                "p50_ms": float(p50),
                "p95_ms": float(p95),
                "p99_ms": float(p99),
            }

        else:

            latency_distribution = {
                "count": 0,
                "p50_ms": None,
                "p95_ms": None,
                "p99_ms": None,
            }

        return {
            "total_predictions": total_predictions,

            "total_errors": total_errors,

            "total_requests": (
                total_predictions + total_errors
            ),

            "cancel_window_count": len(
                cancel_flags
            ),

            "flagged_share_last_100": flagged_share,

            "latency": latency_distribution,
        }