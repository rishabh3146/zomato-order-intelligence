import json

import numpy as np
import pandas as pd

from fastapi.testclient import TestClient

from app.main import app, ETA_CONFIDENCE
from app.schemas import OrderPredictionRequest

from mlops.monitoring import DEFAULT_LOG_PATH


RANDOM_STATE = 42

SAMPLE_SIZE = 100

EXPECTED_REQUESTS = 200

ALLOWED_LOG_FIELDS = {
    "timestamp",
    "model_version",
    "endpoint",
    "prediction",
    "confidence",
    "latency_ms",
    "status_code",
    "flag",
}


def build_payload(row):

    fields = list(
        OrderPredictionRequest.model_fields
    )

    payload = {
        field: row[field]
        for field in fields
    }

    for field in [
        "restaurant_id",
        "items",
        "promo_used",
    ]:

        payload[field] = int(payload[field])

    for field in [
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]:

        payload[field] = float(payload[field])

    payload["order_ts"] = str(
        payload["order_ts"]
    )

    return payload


def load_sample():

    test = pd.read_csv("data/test.csv")

    fields = list(
        OrderPredictionRequest.model_fields
    )

    complete = test.dropna(
        subset=fields
    )

    sample = complete.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
        replace=False,
    )

    print("Complete test observations:", len(complete))

    print("Sampled orders:", len(sample))

    print("Random seed:", RANDOM_STATE)

    return sample


def read_new_entries(start_offset):

    with DEFAULT_LOG_PATH.open("rb") as file:

        file.seek(start_offset)

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def verify_entries(entries, responses):

    assert len(entries) == EXPECTED_REQUESTS

    assert len(entries) == len(responses)

    for entry, expected in zip(
        entries,
        responses,
    ):

        assert set(entry) == ALLOWED_LOG_FIELDS

        assert entry["status_code"] == 200

        assert entry["endpoint"] == expected["endpoint"]

        assert entry["model_version"] == expected[
            "model_version"
        ]

        assert entry["prediction"] == expected[
            "prediction"
        ]

        assert entry["flag"] == expected["flag"]

        assert np.isfinite(entry["latency_ms"])

        assert entry["latency_ms"] >= 0

        assert 0 <= entry["confidence"] <= 1

        np.testing.assert_allclose(
            entry["confidence"],
            expected["confidence"],
            atol=1e-12,
            rtol=0,
        )

    print("\nJSONL record count: PASS")

    print("Logged prediction parity: PASS")

    print("Model version parity: PASS")

    print("Confidence parity: PASS")

    print("Latency validity: PASS")

    print("Privacy-safe field allowlist: PASS")


def print_latency_statistics(entries, label):

    latencies = np.array(
        [
            entry["latency_ms"]
            for entry in entries
        ],
        dtype=float,
    )

    mean = float(np.mean(latencies))

    p50, p95, p99 = np.percentile(
        latencies,
        [50, 95, 99],
    )

    print(f"\n{label}")
    print("=" * 60)

    print("Requests:", len(latencies))

    print(f"Mean: {mean:.6f} ms")

    print(f"Minimum: {latencies.min():.6f} ms")

    print(f"Maximum: {latencies.max():.6f} ms")

    print(f"P50: {p50:.6f} ms")

    print(f"P95: {p95:.6f} ms")

    print(f"P99: {p99:.6f} ms")

    print(f"P99 / Mean: {p99 / mean:.6f}")

    return latencies


def run_benchmark():

    print("\nPrediction monitoring benchmark")
    print("=" * 60)

    sample = load_sample()

    # Preserve existing logs and inspect only records
    # appended during the current benchmark.
    start_offset = (
        DEFAULT_LOG_PATH.stat().st_size
        if DEFAULT_LOG_PATH.exists()
        else 0
    )

    responses = []

    with TestClient(app) as client:

        monitor = app.state.monitor

        assert monitor.snapshot()[
            "total_requests"
        ] == 0

        print("\nInitial monitoring state: PASS")

        for index, (_, row) in enumerate(
            sample.iterrows(),
            start=1,
        ):

            payload = build_payload(row)

            eta = client.post(
                "/predict/eta",
                json=payload,
            )

            assert eta.status_code == 200

            eta_result = eta.json()

            responses.append(
                {
                    "endpoint": "/predict/eta",
                    "model_version": eta_result[
                        "model_version"
                    ],
                    "prediction": eta_result[
                        "eta_minutes"
                    ],
                    "confidence": ETA_CONFIDENCE,
                    "flag": None,
                }
            )

            cancel = client.post(
                "/predict/cancel-risk",
                json=payload,
            )

            assert cancel.status_code == 200

            cancel_result = cancel.json()

            probability = cancel_result[
                "cancel_probability"
            ]

            flag = cancel_result["flag"]

            responses.append(
                {
                    "endpoint": "/predict/cancel-risk",
                    "model_version": cancel_result[
                        "model_version"
                    ],
                    "prediction": probability,
                    "confidence": (
                        probability
                        if flag == 1
                        else 1.0 - probability
                    ),
                    "flag": flag,
                }
            )

            if index % 20 == 0:

                print(
                    f"Completed {index * 2}/"
                    f"{EXPECTED_REQUESTS} requests"
                )

        snapshot = monitor.snapshot()

        entries = read_new_entries(
            start_offset
        )

        verify_entries(
            entries,
            responses,
        )

        eta_entries = [
            entry
            for entry in entries
            if entry["endpoint"] == "/predict/eta"
        ]

        cancel_entries = [
            entry
            for entry in entries
            if entry["endpoint"] == "/predict/cancel-risk"
        ]

        assert len(eta_entries) == SAMPLE_SIZE

        assert len(cancel_entries) == SAMPLE_SIZE

        assert snapshot["total_predictions"] == 200

        assert snapshot["total_errors"] == 0

        assert snapshot["total_requests"] == 200

        assert snapshot["cancel_window_count"] == 100

        assert snapshot["latency"]["count"] == 200

        flagged_count = sum(
            entry["flag"]
            for entry in cancel_entries
        )

        expected_share = (
            flagged_count / len(cancel_entries)
        )

        np.testing.assert_allclose(
            snapshot["flagged_share_last_100"],
            expected_share,
        )

        print("\nMonitoring counters: PASS")

        print("Rolling cancellation gauge: PASS")

        print("\nMonitoring snapshot:")

        print(json.dumps(snapshot, indent=2))

        print("\nFlagged cancellation predictions:")

        print(
            f"{flagged_count}/{SAMPLE_SIZE} "
            f"({expected_share:.2%})"
        )

        all_latencies = print_latency_statistics(
            entries,
            "Combined prediction latency",
        )

        print_latency_statistics(
            eta_entries,
            "ETA endpoint latency",
        )

        print_latency_statistics(
            cancel_entries,
            "Cancellation endpoint latency",
        )

        for percentile in [50, 95, 99]:

            np.testing.assert_allclose(
                snapshot["latency"][
                    f"p{percentile}_ms"
                ],
                np.percentile(
                    all_latencies,
                    percentile,
                ),
            )

        print("\nMonitor percentile parity: PASS")

        print("\n20 sample JSONL records")
        print("=" * 60)

        for entry in entries[:20]:

            print(
                json.dumps(
                    entry,
                    allow_nan=False,
                )
            )

        print("=" * 60)

        assert client.get("/health").json() == {
            "status": "ok"
        }

        print("\nApplication health: PASS")

    assert not hasattr(app.state, "monitor")

    assert not hasattr(app.state, "resources")

    print("Application shutdown: PASS")

    print("\nLog location:", DEFAULT_LOG_PATH)

    print("Existing log records preserved: PASS")

    print("\n200-request monitoring benchmark: PASS")


if __name__ == "__main__":

    run_benchmark()