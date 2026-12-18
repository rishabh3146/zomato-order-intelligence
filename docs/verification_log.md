# Verification Log

This document records reproducible execution evidence for the
Zomato Order Intelligence Platform capstone project.

All commands are executed from the repository root unless
otherwise specified.

## Part E — Serving, MLOps, Monitoring and Responsible AI

### E1 — API Acceptance Verification

Date: 18 December 2026

#### Development Environment

- macOS, Apple Silicon ARM64
- MacBook Air M2, 8 GB RAM
- Conda environment: zomato
- Python 3.11.18
- FastAPI 0.168.3
- Starlette 1.10.0
- Pydantic 2.14.4
- Uvicorn 0.56.0
- HTTPX 0.29.0

#### Reproduction Commands

```bash
PYTHONPATH=. python tests/api_checks.py
echo "API checks exit status: $?"
```

#### Actual Execution Output

```text
Loading predictive model resources...

Model SHA-256 verification passed.
ETA pipeline reloaded successfully.

Threshold Configuration
==================================================
Selected threshold: 0.1
Decision rule: probability > threshold
Training fingerprint verified.
ETA resources loaded successfully.
Cancellation resources loaded successfully.
Restaurant metadata loaded successfully.
Predictive resources ready.
Application startup: PASS
GET /: HTTP 200 — PASS
GET /health: HTTP 200 — PASS
GET /info: HTTP 200 — PASS
Model metadata verification: PASS
Both pipelines start with build_features: PASS
Frozen training frequency mappings: PASS
Row 1: ETA offline=89.781549157027, API=89.781549157027; cancel offline=0.214782210546, API=0.214782210546
Row 2: ETA offline=49.833865996949, API=49.833865996949; cancel offline=0.020533660282, API=0.020533660282
Row 3: ETA offline=63.621147614810, API=63.621147614810; cancel offline=0.016355846748, API=0.016355846748
Row 4: ETA offline=53.167426502881, API=53.167426502881; cancel offline=0.052537336327, API=0.052537336327
Row 5: ETA offline=39.884864579933, API=39.884864579933; cancel offline=0.020833187007, API=0.020833187007

Complete test rows: 5
Maximum ETA difference: 1.4210854715202004e-14
Maximum probability difference: 2.0816681711721685e-17
POST /predict/eta: 5/5 HTTP 200 — PASS
POST /predict/cancel-risk: 5/5 HTTP 200 — PASS
ETA API/offline parity: PASS
Cancellation API/offline parity: PASS
Cancellation decision parity: PASS
/predict/eta: Zero items: HTTP 422 — PASS
/predict/eta: Invalid weather: HTTP 422 — PASS
/predict/eta: Missing weather value: HTTP 422 — PASS
/predict/eta: Unknown restaurant: HTTP 422 — PASS
/predict/eta: Negative distance: HTTP 422 — PASS
/predict/eta: Unexpected target: HTTP 422 — PASS
/predict/cancel-risk: Zero items: HTTP 422 — PASS
/predict/cancel-risk: Invalid weather: HTTP 422 — PASS
/predict/cancel-risk: Missing weather value: HTTP 422 — PASS
/predict/cancel-risk: Unknown restaurant: HTTP 422 — PASS
/predict/cancel-risk: Negative distance: HTTP 422 — PASS
/predict/cancel-risk: Unexpected target: HTTP 422 — PASS
Loading weights: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████| 338/338 [00:30<00:00, 11.02it/s]
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 7155.38it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████| 105/105 [00:00<00:00, 1941.96it/s]
POST /support/ask: HTTP 200 — PASS
Expected support evidence: PASS
Prompt injection refusal: PASS
No RAG execution on blocked request: PASS
Invalid support requests: 4/4 HTTP 422 — PASS
Support processing failed: FileNotFoundError
Simulated unavailable-resource fallback: PASS
Predictive resources loaded exactly once: PASS
Application resources released.
Application shutdown: PASS

All six mandatory endpoints verified.
API acceptance checks: PASS
API checks exit status: 0
```

#### Verification Outcome

| Check | Result |
|---|---|
| Mandatory endpoints | 6/6 HTTP 200 |
| Complete held-out test rows | 5 |
| Maximum ETA difference | 1.4210854715202004e-14 |
| Maximum cancellation probability difference | 2.0816681711721685e-17 |
| Required absolute tolerance | 1e-9 |
| Cancellation flag agreement | 5/5 |
| Invalid prediction requests | 12/12 HTTP 422 |
| Invalid support requests | 4/4 HTTP 422 |
| Original build_features transformation | Pass |
| Frozen training restaurant frequencies | Pass |
| Prompt injection refusal | Pass |
| No RAG execution on blocked requests | Pass |
| Simulated unavailable-resource fallback | Pass |
| Predictive resource loader calls | 1 |
| Application shutdown | Pass |
| Process exit status | 0 |

Both predictive endpoints satisfy the required numerical
equivalence with their offline pipelines.

The FileNotFoundError warning was deliberately induced by the
unavailable-resource test and confirms execution of the fallback
path. It does not indicate an unexpected application failure.

The Hugging Face unauthenticated-request warning did not prevent
successful execution. No authentication token was required.

#### Repository Integrity Verification

Commands executed following the acceptance test:

```bash
python -m compileall -q app/ tests/

python -m pip check

git diff --check

git status --short

git diff --exit-code HEAD -- models/ data/ guardrails/ \
    app/assistant.py app/grounding.py app/llm.py \
    app/retrieval.py app/triage.py
```

Actual output:

```text
No broken requirements found.
?? app/main.py
?? app/resources.py
?? app/schemas.py
?? tests/
```

Compilation, dependency integrity and Git diff checks passed.

The existing model artefacts, datasets and Part D implementation
remained unchanged relative to the committed checkpoint.

#### Additional E1 Development Observations

During initial support endpoint verification, the question
concerning compensation for an undelivered order retrieved
ZPOL-RF-03 instead of the expected ZPOL-RF-01.

The subsequent refund-duration question correctly retrieved
ZPOL-RF-02.

The observed request latencies were:

| Observation | Latency |
|---|---:|
| First request, including resource initialisation | 46558.92 ms |
| Subsequent warm request | 2686.96 ms |

These are individual latency observations, not controlled
benchmark statistics.

The permanent positive support integration test uses the
previously verified ZPOL-RF-02 case. It establishes functional
API integration rather than overall support answer accuracy.

Previously documented Part D limitations remain applicable.

#### E1 Acceptance Result

All mandatory API functional acceptance checks passed.

API acceptance script exit status: 0.
### E2 — Environment Packaging and Deployment Verification

Date: 18 December 2026

#### Dependency Verification

Commands:

```bash
python -m pip install --dry-run -r requirements.txt
python -m pip check
```

Actual dependency verification output:

```text
Total pinned dependencies: 112
All dependency versions pinned: PASS
Duplicate dependency check: PASS
Pinned/installed version parity: PASS
Serving dependencies recorded: PASS

Requirements verification: PASS
```

Dependency integrity output:

```text
No broken requirements found.
```

The requirements diff contained only two added dependency pins:

```text
+fastapi==0.168.3
+starlette==1.10.0
```

All existing dependency pins were preserved.

#### Static Docker Configuration Verification

Actual execution output:

```text
Slim Python base image: PASS
Working directory configuration: PASS
Dependency-layer caching order: PASS
CPU inference configuration: PASS
Build-time dependency check: PASS
Uvicorn startup configuration: PASS
Required Docker exclusions: PASS
Application directories retained: PASS
Required application resources: PASS
Required files verified: 13

Static Docker configuration: PASS
Docker build/run verification: NOT EXECUTED — Docker unavailable.
```

Docker CLI inspection returned:

```text
Docker CLI not installed
```

The Docker image was not built or executed. These checks verify
configuration and local resources, not container runtime behaviour.

#### Local Uvicorn Deployment

Reproduction command:

```bash
ZOMATO_LLM_DEVICE=cpu python -m uvicorn \
    app.main:app \
    --host 127.0.0.1 \
    --port 8000
```

Health endpoint verification from a separate terminal:

```bash
curl -fsS http://127.0.0.1:8000/health
```

Actual response:

```json
{"status":"ok"}
```

Selected actual server output:

```text
Model SHA-256 verification passed.
ETA pipeline reloaded successfully.
Selected threshold: 0.1
Decision rule: probability > threshold
Training fingerprint verified.
ETA resources loaded successfully.
Cancellation resources loaded successfully.
Restaurant metadata loaded successfully.
Predictive resources ready.
INFO:     Application startup complete.
```

Actual client verification output, with verbose metadata omitted:

```text
GET /: HTTP 200 — PASS
GET /health: HTTP 200 — PASS
GET /info: HTTP 200 — PASS

POST /predict/eta: HTTP 200 — PASS
{
  "eta_minutes": 49.32630708385287,
  "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200"
}

POST /predict/cancel-risk: HTTP 200 — PASS
{
  "cancel_probability": 0.01942229154621543,
  "flag": 0,
  "threshold": 0.1,
  "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991"
}

Frozen cancellation prediction parity: PASS
/predict/eta invalid request: HTTP 422 — PASS
/predict/cancel-risk invalid request: HTTP 422 — PASS

POST /support/ask: HTTP 200 — PASS
Prompt injection refusal: PASS
Blocked request did not execute RAG: PASS
Service remains healthy: PASS

Live HTTP prediction logging: PASS
Non-prediction endpoints excluded: PASS

All six mandatory endpoints verified over HTTP.
Local Uvicorn deployment verification: PASS
Live HTTP verification exit status: 0
```

The support response reported route=security_block,
refused=true, sources=[], and rag_executed=false.

Actual server shutdown output:

```text
INFO:     Shutting down
INFO:     Waiting for application shutdown.
Application resources released.
INFO:     Application shutdown complete.
```

The assignment-permitted local verification alternative passed.

No successful container build or runtime execution is claimed.

---

### E3 — Pipeline Quality Gate Verification

Date: 18 December 2026

#### Reproduction Commands

Passing configuration:

```bash
PYTHONPATH=. python mlops/pipeline_gates.py
```

Deliberately failing configurations:

```bash
PYTHONPATH=. python mlops/pipeline_gates.py --simulate-constant-feature

PYTHONPATH=. python mlops/pipeline_gates.py --min-minority-share 0.10
```

The passing integrated execution returned exit status 0.
Both deliberately failing integrated executions returned exit
status 1.

#### Gate 1: Actual Passing Verification Output

```text
======================================================================
Gate 1 — Data Quality
======================================================================
[PASS] Training observations: rows=9568
[PASS] Binary cancellation target: missing=0, classes=2
[PASS] Minority-class share: observed=6.542642%, required=5.00%
[PASS] ETA missing values after imputation: missing=0
[PASS] ETA infinite feature values: infinite=0
[PASS] ETA feature count: actual=31, expected=31, estimator=31
[PASS] ETA constant features: count=0, features=[]
[PASS] Cancellation missing values after imputation: missing=0
[PASS] Cancellation infinite feature values: infinite=0
[PASS] Cancellation feature count: actual=31, expected=31, estimator=31
[PASS] Cancellation constant features: count=0, features=[]

Gate result: PASS

Original training data-quality verification: PASS
```

#### Gate 2: Actual Passing Verification Output

```text
======================================================================
Gate 2 — Model Quality
======================================================================
[PASS] ETA prediction count: shape=(2392,), expected=(2392,)
[PASS] ETA finite predictions: finite=True
[PASS] ETA RMSE improvement: baseline_rmse=14.749624085, model_rmse=4.914666066, improvement=66.679381%, required=30.00%
[PASS] Cancellation probability count: shape=(2392,), expected=(2392,)
[PASS] Cancellation NaN probabilities: nan_count=0
[PASS] Cancellation probability validity: Probabilities must be finite and within [0, 1].
[PASS] Cancellation test target: missing=0, classes=2
[PASS] Cancellation PR-AUC: pr_auc=0.331324125, average_precision=0.333625274, positive_rate=0.065635452, required=0.131270903, multiplier=5.047945

Gate result: PASS

Original model-quality verification: PASS
```

#### Gate 3: Actual Passing Verification Output

```text
======================================================================
Gate 3 — Output Quality
======================================================================
[PASS] ETA output count: shape=(2392,), expected=(2392,)
[PASS] ETA finite outputs: non_finite=0
[PASS] Positive ETA predictions: non_positive=0, minimum_eta=19.383451115248455
[PASS] Cancellation output count: shape=(2392,), expected=(2392,)
[PASS] Binary cancellation labels: invalid_labels=0, unique_labels=[0, 1]

Gate result: PASS

Saved threshold: 0.1
Minimum ETA: 19.383451115248455
Unique cancellation labels: [0, 1]
Flagged orders: 430
Saved Part B cancellation flag parity: PASS

Original output-quality verification: PASS
```

#### Deliberately Failing Gate 1 Scenarios

Selected actual failure lines:

```text
Deliberate failure: items set to a constant.

[FAIL] ETA constant features: count=1, features=['numeric__items']
[FAIL] Cancellation constant features: count=1, features=['numeric__items']

Gate result: FAIL
Failed checks: ETA constant features, Cancellation constant features

Constant-feature failure detection: PASS
```

Configurable minority-share threshold:

```text
[FAIL] Minority-class share: observed=6.542642%, required=10.00%

Gate result: FAIL
Failed checks: Minority-class share

Configurable minority threshold verification: PASS
Original training dataset preserved: PASS
```

#### Deliberately Failing Gate 2 Scenarios

Selected actual failure lines:

```text
EXPERIMENT 1: Baseline ETA predictions

[FAIL] ETA RMSE improvement: baseline_rmse=14.749624085, model_rmse=14.749624085, improvement=0.000000%, required=30.00%

Gate result: FAIL
Failed checks: ETA RMSE improvement

Poor ETA performance detection: PASS
```

```text
EXPERIMENT 2: Reversed cancellation probabilities

[FAIL] Cancellation PR-AUC: pr_auc=0.037642398, average_precision=0.038120748, positive_rate=0.065635452, required=0.131270903, multiplier=0.573507

Gate result: FAIL
Failed checks: Cancellation PR-AUC

Poor cancellation performance detection: PASS
```

```text
EXPERIMENT 3: NaN cancellation probability

[FAIL] Cancellation NaN probabilities: nan_count=1
[FAIL] Cancellation probability validity: Probabilities must be finite and within [0, 1].
[FAIL] Cancellation PR-AUC: Cannot evaluate invalid probabilities or targets.

Gate result: FAIL
Failed checks: Cancellation NaN probabilities, Cancellation probability validity, Cancellation PR-AUC

NaN probability detection: PASS
Original predictions preserved: PASS

Model-quality negative verification: PASS
```

#### Deliberately Failing Gate 3 Scenarios

Selected actual failure lines:

```text
EXPERIMENT 1: Negative ETA

[FAIL] Positive ETA predictions: non_positive=1, minimum_eta=-5.0

Gate result: FAIL
Failed checks: Positive ETA predictions
Negative ETA detection: PASS
```

```text
EXPERIMENT 2: Invalid cancellation label

[FAIL] Binary cancellation labels: invalid_labels=1, unique_labels=[0, 1, 2]

Gate result: FAIL
Failed checks: Binary cancellation labels
Invalid cancellation label detection: PASS
```

```text
EXPERIMENT 3: Zero ETA
Zero ETA detection: PASS
NaN ETA detection: PASS
Incorrect output count detection: PASS
Threshold boundary flags: [0, 0, 1]
Strict threshold boundary verification: PASS
Invalid probability rejection: 4/4 — PASS
Original prediction arrays preserved: PASS

Output-quality negative verification: PASS
```

All original gate checks passed. Deliberately introduced defects
were detected without modifying the original datasets or models.

---

### E4 — Logging and Monitoring Verification

Date: 18 December 2026

#### Monitoring Module Verification

Actual execution output:

```text
Initial monitoring state: PASS
Successful prediction counter: PASS
Error counter: PASS
Total request counter: PASS
Rolling window size: PASS
Rolling flagged-share gauge: PASS
Latency distribution: PASS
JSONL entry count: PASS
Privacy-safe field allowlist: PASS
Failed-request log handling: PASS
```

Actual synthetic monitoring snapshot:

```json
{
  "total_predictions": 106,
  "total_errors": 1,
  "total_requests": 107,
  "cancel_window_count": 100,
  "flagged_share_last_100": 0.3,
  "latency": {
    "count": 107,
    "p50_ms": 54.0,
    "p95_ms": 101.69999999999999,
    "p99_ms": 105.94
  }
}
```

The synthetic monitoring verification passed. These are deliberately
assigned test latencies, not actual API performance measurements.

#### Historical ETA Reliability

Actual execution output:

```text
Dataset: data/test.csv
Test observations: 2392
Within ±3 minutes: 1252/2392 (52.341137%)
Within ±5 minutes: 1842/2392 (77.006689%)
Within ±10 minutes: 2302/2392 (96.237458%)
Proposed ETA confidence: 0.770066889632107

ETA reliability calculation: PASS
```

This global reliability indicator is used for ETA confidence
logging. It is not an individual prediction probability.

#### Actual API Monitoring Integration

Actual verification output:

```text
Monitoring startup: PASS
ETA prediction: PASS
Cancellation prediction: PASS
/predict/eta validation error: PASS
/predict/cancel-risk validation error: PASS
Exactly one log per prediction request: PASS
Health request excluded from logs: PASS
Logged prediction parity: PASS
Confidence calculation: PASS
Model version parity: PASS
Failed request logging: PASS
Privacy-safe log fields: PASS
Measured latency validity: PASS
Monitoring counters and gauge: PASS
```

Actual monitoring snapshot:

```json
{
  "total_predictions": 2,
  "total_errors": 2,
  "total_requests": 4,
  "cancel_window_count": 1,
  "flagged_share_last_100": 0.0,
  "latency": {
    "count": 4,
    "p50_ms": 3.2390624983236194,
    "p95_ms": 22.17500631231814,
    "p99_ms": 24.481101282872256
  }
}
```

Application shutdown cleanup and API monitoring integration passed.

#### Unexpected Inference Failures

Actual execution output:

```text
Testing: /predict/eta
Unexpected inference failure: HTTP 500 — PASS
Internal exception details not exposed: PASS
Prediction after recovery: PASS

Testing: /predict/cancel-risk
Unexpected inference failure: HTTP 500 — PASS
Internal exception details not exposed: PASS
Prediction after recovery: PASS

Exactly one log per request: PASS
Failed inference log handling: PASS
Sensitive error details excluded: PASS
Monitoring counters: PASS
Failed requests excluded from cancellation gauge: PASS
Application remains healthy: PASS
```

Actual failure log:

```json
{
  "timestamp": "2026-12-18T14:50:00.424339+00:00",
  "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200",
  "endpoint": "/predict/eta",
  "prediction": null,
  "confidence": null,
  "latency_ms": 6.617792067117989,
  "status_code": 500,
  "flag": null
}
```

The failures were deliberately simulated. Both endpoints recovered
after removing the simulated exceptions.

#### 200-Request Benchmark

Reproduction command:

```bash
PYTHONPATH=. python tests/monitoring_benchmark.py
```

Actual execution output, with resource-loading messages omitted:

```text
Complete test observations: 2114
Sampled orders: 100
Random seed: 42
Initial monitoring state: PASS
Completed 40/200 requests
Completed 80/200 requests
Completed 120/200 requests
Completed 160/200 requests
Completed 200/200 requests

JSONL record count: PASS
Logged prediction parity: PASS
Model version parity: PASS
Confidence parity: PASS
Latency validity: PASS
Privacy-safe field allowlist: PASS

Monitoring counters: PASS
Rolling cancellation gauge: PASS
```

Actual monitoring snapshot:

```json
{
  "total_predictions": 200,
  "total_errors": 0,
  "total_requests": 200,
  "cancel_window_count": 100,
  "flagged_share_last_100": 0.24,
  "latency": {
    "count": 200,
    "p50_ms": 4.098666424397379,
    "p95_ms": 4.749816324329003,
    "p99_ms": 6.046691000228746
  }
}
```

Actual latency output:

```text
Flagged cancellation predictions:
24/100 (24.00%)

Combined prediction latency
============================================================
Requests: 200
Mean: 4.321402 ms
Minimum: 3.948333 ms
Maximum: 28.096833 ms
P50: 4.098666 ms
P95: 4.749816 ms
P99: 6.046691 ms
P99 / Mean: 1.399243

ETA endpoint latency
============================================================
Requests: 100
Mean: 4.420067 ms
Minimum: 3.948333 ms
Maximum: 28.096833 ms
P50: 4.092042 ms
P95: 4.714973 ms
P99: 5.990835 ms
P99 / Mean: 1.355372

Cancellation endpoint latency
============================================================
Requests: 100
Mean: 4.222736 ms
Minimum: 3.989417 ms
Maximum: 6.271917 ms
P50: 4.107750 ms
P95: 4.749816 ms
P99: 6.046691 ms
P99 / Mean: 1.431937

Monitor percentile parity: PASS
```

The combined P99 is approximately 39.92% higher than the mean.
This is an in-process sequential benchmark, not a concurrent
production load test.

#### 20 Actual Sample JSONL Records

The following records are the first 20 entries from the successful
200-request benchmark.

```jsonl
{"timestamp": "2026-12-18T14:52:18.669820+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 89.78154915702652, "confidence": 0.770066889632107, "latency_ms": 28.0968330334872, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.677114+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.214782210545655, "confidence": 0.214782210545655, "latency_ms": 6.044415989890695, "status_code": 200, "flag": 1}
{"timestamp": "2026-12-18T14:52:18.683106+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 49.83386599694932, "confidence": 0.770066889632107, "latency_ms": 4.940500017255545, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.689661+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.020533660281904485, "confidence": 0.9794663397180955, "latency_ms": 5.6269579799845815, "status_code": 200, "flag": 0}
{"timestamp": "2026-12-18T14:52:18.696624+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 63.62114761481049, "confidence": 0.770066889632107, "latency_ms": 5.767541937530041, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.704322+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.016355846748457418, "confidence": 0.9836441532515425, "latency_ms": 6.271917023696005, "status_code": 200, "flag": 0}
{"timestamp": "2026-12-18T14:52:18.710867+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 53.16742650288102, "confidence": 0.770066889632107, "latency_ms": 5.117374937981367, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.716739+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.05253733632672346, "confidence": 0.9474626636732766, "latency_ms": 4.7467079712077975, "status_code": 200, "flag": 0}
{"timestamp": "2026-12-18T14:52:18.722104+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 39.884864579933094, "confidence": 0.770066889632107, "latency_ms": 4.430083907209337, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.727830+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.02083318700714236, "confidence": 0.9791668129928577, "latency_ms": 4.742666031233966, "status_code": 200, "flag": 0}
{"timestamp": "2026-12-18T14:52:18.733261+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 65.97201461792953, "confidence": 0.770066889632107, "latency_ms": 4.429083084687591, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.738566+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.06613430532328722, "confidence": 0.9338656946767128, "latency_ms": 4.446208942681551, "status_code": 200, "flag": 0}
{"timestamp": "2026-12-18T14:52:18.743694+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 68.49138249830065, "confidence": 0.770066889632107, "latency_ms": 4.209792008623481, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.748667+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.10656103268548395, "confidence": 0.10656103268548395, "latency_ms": 4.110166919417679, "status_code": 200, "flag": 1}
{"timestamp": "2026-12-18T14:52:18.753777+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 44.788111079618936, "confidence": 0.770066889632107, "latency_ms": 4.210917046293616, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.759140+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.21751823082636645, "confidence": 0.21751823082636645, "latency_ms": 4.421833902597427, "status_code": 200, "flag": 1}
{"timestamp": "2026-12-18T14:52:18.764322+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 65.51965490706148, "confidence": 0.770066889632107, "latency_ms": 4.256166983395815, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.769239+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.02799561512021948, "confidence": 0.9720043848797805, "latency_ms": 4.082625033333898, "status_code": 200, "flag": 0}
{"timestamp": "2026-12-18T14:52:18.774529+00:00", "model_version": "f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200", "endpoint": "/predict/eta", "prediction": 61.972971666250075, "confidence": 0.770066889632107, "latency_ms": 4.410583060234785, "status_code": 200, "flag": null}
{"timestamp": "2026-12-18T14:52:18.779686+00:00", "model_version": "cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991", "endpoint": "/predict/cancel-risk", "prediction": 0.07503070730232782, "confidence": 0.9249692926976721, "latency_ms": 4.31354099418968, "status_code": 200, "flag": 0}
```

Actual benchmark conclusion:

```text
Application health: PASS
Application resources released.
Application shutdown: PASS

Existing log records preserved: PASS

200-request monitoring benchmark: PASS
Monitoring benchmark exit status: 0
```

---

### E5 — Drift Detection Verification

Date: 18 December 2026

Reproduction command:

```bash
PYTHONPATH=. python mlops/drift.py
```

Actual natural drift results:

```text
Training observations: 9568
Test observations: 2392

Significant drift features: []
Features requiring monitoring: []
```

Actual simulation configuration and weather counts:

```text
Random seed: 42
Distance increase: 4.0

            train  original_test  shifted_test
weather
clear        6566           1670          1353
rain         2053            492           400
heavy_rain    756            184           598
missing       193             46            41

Original heavy-rain share: 0.07692307692307693
Shifted heavy-rain share: 0.25
```

Observed drift statistics:

| Feature | Natural PSI | Simulated PSI |
|---|---:|---:|
| items | 0.00074379191 | 0.00074379191 |
| order_value_inr | 0.0016764768 | 0.0016764768 |
| distance_km | 0.0030851764 | 4.8938913 |
| prep_time_min | 0.0029712682 | 0.0029712682 |
| rider_load | 0.00089900216 | 0.00089900216 |
| promo_used | 0 | 0 |
| weather | 0.00068169786 | 0.2325588 |

Actual evaluation conclusion:

```text
Significant drift features: ['distance_km', 'weather']
Features requiring monitoring: []

Original test dataset preserved: PASS

Drift evaluation completed.
Drift evaluation exit status: 0
```

#### Initial Failed Verification

The initial edge-case verification passed Tests 1–3 but failed
Test 4 because the test incorrectly assumed that quantile
interpolation would produce exactly one effective bin for the
80/20 binary distribution.

Actual failure:

```text
TEST 4: Duplicate quantile boundaries
Traceback (most recent call last):
  File "<stdin>", line 71, in <module>
AssertionError
```

Exit status: 1.

The test fixture was corrected. The drift implementation and
the original dataset evaluation were not modified.

#### Corrected Verification

Selected actual execution output:

```text
TEST 4: Duplicate quantile boundaries
80/20 distribution edges: [-inf  0.2  inf]
Effective bins: 2
85/15 distribution edges: [-inf  inf]
Effective bins: 1
Quantile interpolation handled: PASS
Duplicate boundaries removed: PASS

TEST 5: Binary-feature PSI limitation
Reference positive share: 0.15
Current positive share: 0.95
Effective bins: 1
PSI: 0.0
KS statistic: 0.8
KS p-value: 3.5640292810890176e-32
Single-bin PSI limitation demonstrated: PASS

TEST 6: Missing numeric observations
Missing numeric observations handled: PASS

TEST 7: Missing weather category
clear         2
rain          1
heavy_rain    1
missing       1
Explicit missing weather category: PASS

TEST 8: Invalid distribution rejection
Invalid distributions: 4/4 rejected

TEST 9: Simulated drift reproducibility
Fixed-seed reproducibility: PASS

TEST 10: Simulated drift correctness
Exact +4 km distance shift: PASS
Distance missingness preserved: PASS
Exactly 598 heavy-rain observations: PASS
Heavy-rain prevalence = 25%: PASS

TEST 11: Unmodified feature preservation
Unmodified columns preserved: 15
Original test dataset unchanged: PASS

TEST 12: Assignment drift acceptance
All seven features evaluated: PASS
Natural significant drift absent: PASS
Simulated distance drift detected: PASS
Simulated weather drift detected: PASS
Significant drift features: ['distance_km', 'weather']

All 12 drift verification tests: PASS
E5 functional acceptance: PASS
Drift verification exit status: 0
```

The corrected verification confirms the quantile-binning limitation
without modifying the existing implementation.

---

### E6 — Responsible AI Verification

Date: 18 December 2026

Reproduction command:

```bash
PYTHONPATH=. python scripts/partE_responsible_ai.py
```

#### Fairness Verification

Actual data integrity checks:

```text
Saved prediction coverage: PASS
One-to-one order alignment: PASS
Actual target parity: PASS
Probability validity: PASS
Frozen threshold decision parity: PASS
```

Actual overall metrics:

```json
{
  "orders": 2392,
  "actual_positives": 157,
  "actual_negatives": 2235,
  "flagged_orders": 430,
  "tp": 92,
  "tn": 1897,
  "fp": 338,
  "fn": 65,
  "selection_rate": 0.1797658862876254,
  "tpr": 0.5859872611464968,
  "fpr": 0.1512304250559284,
  "precision": 0.21395348837209302
}
```

Actual fairness disparity output:

```json
{
  "demographic_parity_difference": 0.07015873015873017,
  "equal_opportunity_difference": 0.16965517241379313,
  "disparate_impact_ratio": 0.6797101449275362,
  "disparate_impact_threshold": 0.8,
  "disparate_impact_flag": true
}
```

Actual verification conclusion:

```text
All five cities evaluated: PASS
Group count reconciliation: PASS
Confusion matrix reconciliation: PASS
Fairness metric ranges: PASS
Weighted overall metric parity: PASS

Disparate impact warning: selection-rate ratio below 0.80.

Fairness analysis completed.
```

The warning is a reported fairness concern, not a failed evaluation
implementation.

Full city-level statistics are recorded in the Part E report and
cancellation model card.

#### Human Oversight Verification

Actual threshold selection output:

```text
Lower threshold: 0.1
Upper threshold: 0.41
Upper threshold OOF precision: 0.5
Upper threshold OOF recall: 0.0926517571884984
Training OOF threshold selection: PASS
Strict threshold boundary checks: PASS
Existing cancellation decisions preserved: PASS
```

Actual held-out risk-band results:

| Risk band | Orders | Cancellations | Non-cancellations | Orders per 1,000 |
|---|---:|---:|---:|---:|
| Low | 1,962 | 65 | 1,897 | 820.234114 |
| Medium | 392 | 69 | 323 | 163.879599 |
| High | 38 | 23 | 15 | 15.886288 |

Actual workload output:

```text
Confirmation messages: 392
Human support calls: 38
Messages per 1000: 163.87959866220737
Human calls per 1000: 15.88628762541806
High-risk observed cancellation rate: 0.6052631578947368
```

Actual binary cost comparison:

```json
{
  "deployed_threshold": {
    "threshold": 0.1,
    "false_positives": 338,
    "false_negatives": 65,
    "total_cost_inr": 12870,
    "cost_per_1000": 5380.434782608695
  },
  "upper_threshold_only": {
    "threshold": 0.41,
    "false_positives": 15,
    "false_negatives": 134,
    "total_cost_inr": 16305,
    "cost_per_1000": 6816.471571906354
  }
}
```

Actual execution conclusion:

```text
Original fairness data preserved: PASS
Human oversight analysis completed.
Responsible AI analysis exit status: 0
```

The workload estimates represent proposed interventions, not
executed customer calls or messages.

#### Privacy and Documentation Verification

The schema inspection covered eight original generated datasets
with 38 classified columns or JSON fields.

Both model cards were created and their section structures were
verified.

The architectural decision document contains six accepted
decision records and sixteen risk-register entries.

Responsible AI documentation preserves the observed fairness
warning, scope limitations and outstanding system risks.

### E7 — Versioning and Reproducibility Verification

Date: 18 December 2026

#### Git History Verification

The repository was verified to be on the main branch.

The total commit count before the final Part E commit was 18.

Actual version-control verification output:

```text
Qualifying commit count: 17
Distinct development days: 11

Commits by date:
2026-12-07: 2
2026-12-08: 3
2026-12-09: 1
2026-12-10: 2
2026-12-11: 1
2026-12-12: 2
2026-12-13: 1
2026-12-14: 1
2026-12-15: 1
2026-12-16: 1
2026-12-17: 2

Minimum 12 commits: PASS
Minimum 8 development days: PASS

Version-control history verification: PASS
```

The qualifying commits satisfy the required minimum message
length and development-period constraints.

#### Experiment Log Verification

Actual execution output:

```text
Part E records appended: 12
Original 97 records preserved byte-for-byte: PASS
Original 35-column schema preserved: PASS
Unique experiment identifiers: PASS
CSV row integrity: PASS
JSON parameter integrity: PASS
Historical experiment records: 97
Part E experiment records: 12
Total experiment records: 109

Consolidated experiment log verification: PASS
```

The experiment log diff contained twelve insertions and no deletions.

Actual task distribution:

```text
Columns: 35
Total records: 109

Part E records: 12
Part E task distribution:
E1: 2
E2: 1
E3: 2
E4: 2
E5: 3
E6: 2

Experiment tracking integrity: PASS
```

#### Verification Log Evidence Integrity

Actual execution output:

```text
Duplicated API execution output removed.
Original API acceptance evidence preserved: PASS
Repository integrity output corrected: PASS
```

Actual source-record verification:

```text
Actual benchmark records recovered: 20/20
Unique benchmark timestamps: PASS
Source-record-based documentation: PASS
Duplicate E1 output removal: PASS
Verification log evidence integrity: PASS
```

#### Text-Only Submission Verification

The cancellation threshold cost visualisation was replaced with a
numerical table generated from the original threshold-sweep CSV.

Actual execution output:

```text
Threshold results preserved: 91/91
Embedded visualisation replaced with numerical table: PASS
.gitignore: exclusion present — PASS
.dockerignore: exclusion present — PASS
```

Tracked visual artefact inspection:

```text
No tracked visual or PDF artefacts found.
```

Git comparison confirmed that the threshold-sweep CSV,
fixed-threshold test CSV and saved threshold configuration
remain unchanged.

The optional plotting script was preserved.

#### README Verification

Actual update output:

```text
Part E project status updated: PASS
Outdated D6 status corrected: PASS
```

The README contains the consolidated Part E results, reproducibility
guide, historical experiment sequence, experiment tracking
summary and project-wide limitations.

The documentation contains separate instructions for verifying
the frozen artefacts and reproducing historical experiments.

The complete historical experiment workflow has not been rerun
during the final documentation stage.

Git diff integrity checks passed.

#### E7 Verification Outcome

The existing commit history satisfies the minimum qualifying
commit and development-day requirements.

The consolidated experiment log, README reproducibility guide
and text-only submission configuration have been completed.

Final repository-wide acceptance, commit and remote branch
verification remain separate final submission checks.

## Final Capstone Acceptance Audit

Date: 18 December 2026

Actual repository integrity audit conclusion:

```text
FINAL AUDIT STAGE 1: PASS
```

Frozen D6 payload integrity and deterministic judge scores were
successfully reproduced.

Actual final functional regression summary:

```text
E1 — API acceptance: expected=0, actual=0, PASS
E3 — Passing pipeline quality gates: expected=0, actual=0, PASS
E3 — Constant-feature failure detection: expected=1, actual=1, PASS
E3 — Minority-share failure detection: expected=1, actual=1, PASS
E5 — Natural and simulated drift evaluation: expected=0, actual=0, PASS
E6 — Fairness and human oversight: expected=0, actual=0, PASS

All six final regression checks passed.
FINAL AUDIT STAGE 2: PASS
Final regression suite exit status: 0
```

Post-regression dependency verification:

```text
No broken requirements found.
```

The original models, datasets, feature engineering, guardrails,
prompts and D6 evaluation artefacts remained unchanged.

Docker execution remains unverified. Local Uvicorn deployment
verification passed.
