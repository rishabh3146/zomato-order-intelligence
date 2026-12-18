# Part E — Serving, MLOps, Monitoring and Responsible AI

## E1 — FastAPI Serving

### 1. Objective

Expose the existing predictive models and guarded customer support
assistant through a validated API while preserving the behaviour
of the previously evaluated offline implementations.

No predictive models were retrained, replaced or reserialised
during API development.

### 2. Implementation

The API implementation is organised into three modules.

| Module | Responsibility |
|---|---|
| app/main.py | Application lifespan, endpoint routing and support integration |
| app/resources.py | Predictive resource loading, integrity verification and metadata |
| app/schemas.py | Pydantic request and response contracts |

Permanent acceptance tests are implemented in tests/api_checks.py
using plain Python assertions and the FastAPI TestClient context
manager.

### 3. API Endpoints

| Method | Endpoint | Response |
|---|---|---|
| GET | / | Welcome message |
| GET | /health | Service health |
| GET | /info | Model names, versions, features and cancellation threshold |
| POST | /predict/eta | ETA in minutes and model version |
| POST | /predict/cancel-risk | Cancellation probability, flag, threshold and model version |
| POST | /support/ask | Guarded answer, refusal status, sources and guardrail decisions |

### 4. Predictive Models and Integrity

| Property | ETA | Cancellation risk |
|---|---|---|
| Estimator | Lasso | Default Logistic Regression |
| Model artefact | models/eta_pipeline.joblib | models/cancel_pipeline.joblib |
| Transformed features | 31 | 31 |
| Raw request fields | 11 | 11 |
| Stored restaurant frequencies | 240 | 240 |

The ETA model artefact is SHA-256 verified using its existing
integrity-checking implementation.

Model versions returned by the API are the SHA-256 fingerprints
of the corresponding saved model artefacts.

The predictive pipelines and cancellation threshold configuration
are loaded once per application lifespan.

The cancellation decision rule remains:

    flag = int(cancel_probability > threshold)

The saved threshold is 0.10. A probability exactly equal to the
threshold is not flagged.

### 5. Training-Serving Consistency

Both saved pipelines retain build_features as their first
feature transformation.

The ETA pipeline uses FunctionTransformer directly.

The cancellation pipeline uses RestaurantFrequencyTransformer,
a subclass of FunctionTransformer that learns restaurant
frequencies during fitting and retains them for inference.

Restaurant frequency counts are not recomputed from API requests.

The service passes validated raw inputs directly to the fitted
pipelines. Feature engineering and preprocessing are not
duplicated inside the endpoints.

An initial reduced-input compatibility experiment evaluated
2,114 complete test observations and found zero numerical
difference between predictions using the original input columns
and the reduced 11-field input schema.

### 6. Request Validation

The shared prediction request schema includes:

- restaurant_id
- order_ts
- city
- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- weather
- payment_mode
- promo_used

Pydantic validates required fields, numerical ranges, supported
categorical values and finite numerical inputs.

Unexpected fields are rejected, including outcome-related
variables. Item counts must be positive integers.

Restaurant membership is validated against the 240 known
restaurant identifiers loaded during application startup.

Missing weather is rejected, as required by the assignment.

The request schema does not impose the observed training maxima
as hard upper bounds. Consequently, valid but out-of-distribution
inputs can still reach the predictive models.

Operational use also assumes that preparation time and rider
load are available or appropriately estimated at prediction time.

### 7. API Acceptance Results

The permanent API acceptance script completed with exit status 0.

| Verification | Result |
|---|---|
| Mandatory endpoints | 6/6 |
| Complete held-out test rows | 5 |
| Maximum ETA difference | 1.4210854715202004e-14 |
| Maximum cancellation probability difference | 2.0816681711721685e-17 |
| Cancellation flag agreement | 5/5 |
| Invalid prediction requests rejected | 12/12 |
| Invalid support requests rejected | 4/4 |
| Prompt-injection refusal | Pass |
| No RAG execution for blocked requests | Pass |
| Unavailable-resource fallback | Pass |
| Predictive resource loader calls | 1 |
| Application shutdown | Pass |
| Process exit status | 0 |

Both numerical differences are below the required absolute
tolerance of 1e-9. Relative tolerance is disabled in the
numerical acceptance assertions.

The small floating-point differences do not indicate a
training-serving discrepancy.

Complete execution evidence is recorded in
docs/verification_log.md.

### 8. Guarded Support Integration

The support endpoint reuses the existing Part D
answer_with_details function.

The original content guard, input security guard, retrieval
threshold, evidence verification, answer generation and output
sanitisation behaviour remain unchanged.

The API exposes the answer, refusal status, verified source
identifiers and selected guardrail decisions. Raw questions,
retrieved context and exception messages are not included in
the response metadata.

Support model resources retain their existing lazy loading
and caching behaviour.

Support requests are serialised using a threading lock to
reduce simultaneous model initialisation and inference pressure
on the 8 GB development machine.

If an unexpected support-processing exception occurs, the API
returns the existing refusal message with refused=true and
an empty source list. An explicit support_unavailable route
distinguishes this fallback from an ordinary policy refusal.

The fallback was verified using a simulated missing-resource
exception. Actual container execution has not yet been tested.

### 9. Observed Support Limitations

During initial endpoint verification, the question concerning
compensation for an undelivered order retrieved ZPOL-RF-03
instead of the expected ZPOL-RF-01.

The subsequent refund-duration question correctly retrieved
ZPOL-RF-02.

The permanent positive support integration test uses the
previously verified ZPOL-RF-02 case. This tests functional
integration and does not estimate overall answer accuracy.

Individual observed request latencies were:

| Observation | Latency |
|---|---:|
| First request, including initial resource loading | 46558.92 ms |
| Subsequent warm request | 2686.96 ms |

These are individual observations rather than controlled
benchmark statistics.

The previously documented Part D retrieval misses, false-positive
guardrail decisions and answer-quality limitations remain
applicable to the served assistant.

The health endpoint is a basic service health check. It does not
establish that every lazily loaded support resource is available.

The existence of a functional API does not establish production
readiness or comprehensive safety.

### 10. Reproduction

From the repository root:

```bash
PYTHONPATH=. python tests/api_checks.py
```

Expected final result:

```text
API acceptance checks: PASS
```

Expected process exit status: 0.

### 11. E1 Conclusion

The FastAPI service successfully integrates the existing ETA,
cancellation-risk and guarded support implementations.

All six mandatory endpoints have been implemented and verified.

The predictive endpoints satisfy the assignment's required
numerical parity with the offline pipelines. Request validation,
model metadata, frozen feature transformations, cancellation
threshold behaviour and prompt-injection refusal were verified.

No existing predictive model, training dataset or Part D
implementation was modified.

## E2 — Environment Packaging and Deployment

### 1. Dependency Management

The existing pinned requirements were preserved. Two dependencies
were added for API serving:

| Dependency | Version |
|---|---|
| FastAPI | 0.168.3 |
| Starlette | 1.10.0 |

The final requirements.txt contains 112 pinned dependencies.

All pinned versions were verified against the installed development
environment. Duplicate dependency checks, dependency-resolution dry
runs and pip check completed successfully.

No existing dependency versions were changed.

### 2. Docker Configuration

The following files provide the container deployment configuration:

- Dockerfile
- .dockerignore
- requirements.txt

The Dockerfile uses a Python 3.11 slim base image, /app as its working
directory, dependency-layer caching, a CPU-oriented PyTorch package
index, a CPU-only PyTorch assertion and Uvicorn on port 8000.

The Docker build context excludes local virtual environments, Python
caches, Git metadata, logs, local credentials and Chroma storage.

The application source code, prompts, predictive artefacts, integrity
metadata and required datasets remain included.

Static configuration verification passed, including checks for
13 required application resource files.

### 3. Docker Verification Limitation

Docker is not installed on the development machine.

The Dockerfile was created and statically verified, but the image
was not built or executed.

Linux dependency resolution, native-library compatibility and
container runtime behaviour therefore remain unverified.

The CPU package index and build-time assertion are intended to
prevent an unintended CUDA-enabled installation. Their behaviour
has not been verified through an actual build.

A future container verification can use:

    docker build -t zomato-order-intelligence .
    docker run --rm -p 8000:8000 zomato-order-intelligence

These commands were not executed during the capstone.

A fresh container may require retrieval-index initialisation and
support model downloads. Missing support resources are intended
to trigger the existing safe refusal behaviour.

### 4. Local Uvicorn Verification

The assignment-permitted local deployment alternative was tested
using:

    ZOMATO_LLM_DEVICE=cpu python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Actual HTTP requests were sent through the running server.

| Verification | Result |
|---|---|
| Uvicorn application startup | Pass |
| GET / | HTTP 200 |
| GET /health | HTTP 200 |
| GET /info | HTTP 200 |
| POST /predict/eta | HTTP 200 |
| POST /predict/cancel-risk | HTTP 200 |
| POST /support/ask | HTTP 200 |
| Invalid ETA request | HTTP 422 |
| Invalid cancellation request | HTTP 422 |
| Frozen cancellation prediction parity | Pass |
| Prompt injection refusal | Pass |
| No RAG execution for blocked request | Pass |
| Live prediction logging | Pass |
| Non-prediction endpoint exclusion from logs | Pass |
| Graceful application shutdown | Pass |
| Verification exit status | 0 |

The observed ETA response was 49.32630708385287 minutes.

The cancellation probability was 0.01942229154621543, with flag 0
at the deployed threshold of 0.10.

The live CPU support request was correctly blocked by the security
guardrail, with no RAG execution.

This verification establishes functional local HTTP deployment,
not successful Linux container deployment.

## E3 — Pipeline Quality Gates

### 1. Implementation

The quality-gate implementation is located in:

    mlops/pipeline_gates.py

Three gates evaluate the existing frozen predictive pipelines.

- Gate 1: Data quality.
- Gate 2: Model quality.
- Gate 3: Output quality.

Failed checks produce explicit failure reasons. A failed mandatory
gate causes the execution process to return a non-zero exit status.

The gates evaluate the existing model artefacts without retraining
or modifying the saved pipelines.

### 2. Data Quality Gate

| Check | Observed result |
|---|---|
| Training observations | 9,568 |
| Cancellation target classes | 0 and 1 |
| Missing cancellation targets | 0 |
| Cancellation minority-class observations | 626 |
| Minority-class prevalence | 6.542642% |
| Required minimum minority share | 5% |
| ETA transformed feature count | 31 |
| Cancellation transformed feature count | 31 |
| Missing transformed values | 0 in both pipelines |
| Infinite transformed values | 0 in both pipelines |
| Constant transformed features | 0 in both pipelines |
| Gate result | PASS |

The minority-class threshold is configurable because naturally
rare events may require different operational thresholds.

The default value remains 5%, as required for this assignment.

### 3. Model Quality Gate

| Metric | Observed | Requirement |
|---|---:|---|
| ETA baseline RMSE | 14.749624085 | Reference |
| ETA model RMSE | 4.914666066 | Below baseline |
| ETA RMSE improvement | 66.679381% | At least 30% |
| Cancellation positive prevalence | 0.065635452 | Reference |
| Required minimum PR-AUC | 0.131270903 | Twice prevalence |
| Trapezoidal PR-AUC | 0.331324125 | At least required minimum |
| Average precision | 0.333625274 | Supplementary metric |
| PR-AUC / prevalence | 5.047945 | At least 2 |
| NaN cancellation probabilities | 0 | None |

Both models passed the model-quality gate.

Average precision and trapezoidal PR-AUC are reported separately
because they are distinct evaluation measures.

### 4. Output Quality Gate

| Check | Result |
|---|---|
| ETA prediction count | 2,392 |
| Cancellation flag count | 2,392 |
| Minimum ETA prediction | 19.383451115 minutes |
| Non-positive ETA predictions | 0 |
| Non-finite ETA predictions | 0 |
| Unique cancellation labels | 0 and 1 |
| Flagged cancellation predictions | 430 |
| Saved threshold | 0.10 |
| Saved Part B flag parity | PASS |
| Gate result | PASS |

### 5. Negative Verification

| Deliberate test condition | Expected detection | Result |
|---|---|---|
| Constant items feature | Data quality failure | Pass |
| Minority share requirement increased to 10% | Data quality failure | Pass |
| Baseline ETA predictions | Model quality failure | Pass |
| Reversed cancellation probabilities | Model quality failure | Pass |
| NaN cancellation probability | Model quality failure | Pass |
| Negative ETA | Output quality failure | Pass |
| Zero ETA | Output quality failure | Pass |
| NaN ETA | Output quality failure | Pass |
| Incorrect prediction count | Output quality failure | Pass |
| Invalid cancellation label | Output quality failure | Pass |
| Invalid cancellation probabilities | Rejection | Pass |
| Exact threshold boundary | Strict comparison preserved | Pass |

The original data and model artefacts were preserved.

The integrated quality-gate execution passed all three gates
under the original configuration and returned exit status 0.

Deliberately failing integrated scenarios returned exit status 1.

### 6. Reproduction

Normal execution:

    PYTHONPATH=. python mlops/pipeline_gates.py

Expected result: all three quality gates pass; exit status 0.

Constant-feature failure demonstration:

    PYTHONPATH=. python mlops/pipeline_gates.py --simulate-constant-feature

Expected result: Gate 1 fails; exit status 1.

Minority-share failure demonstration:

    PYTHONPATH=. python mlops/pipeline_gates.py --min-minority-share 0.10

Expected result: Gate 1 fails; exit status 1.

Execution evidence and failure reasons are recorded in
docs/verification_log.md.

## E4 — Prediction Logging and Monitoring

### 1. Implementation

Monitoring is implemented in:

- mlops/monitoring.py
- app/main.py
- tests/monitoring_benchmark.py

The prediction middleware records one JSONL event per request
to either predictive endpoint.

Successful predictions, request-validation failures and unexpected
inference failures are included.

Non-prediction endpoints and support questions are excluded from
prediction logging.

The default log location is:

    logs/predictions.jsonl

The logs directory is excluded from Git and Docker build contexts.

### 2. Log Schema and Privacy

The field allowlist contains:

| Field | Meaning |
|---|---|
| timestamp | UTC event timestamp |
| model_version | SHA-256 model fingerprint |
| endpoint | Predictive API route |
| prediction | ETA or cancellation probability |
| confidence | Endpoint-specific confidence indicator |
| latency_ms | Measured request-processing latency |
| status_code | HTTP response status |
| flag | Binary cancellation flag, or null where inapplicable |

For unsuccessful predictions, prediction, confidence and flag are
recorded as null.

Raw request bodies, customer identifiers, order identifiers, support
questions, authentication tokens and internal exception details
are not included in these records.

### 3. Confidence Interpretation

For ETA, the recorded confidence indicator is based on the historical
held-out proportion of predictions within five minutes of actual
delivery duration:

    1842 / 2392 = 0.770066889632107

This is a global empirical reliability indicator and is not an
individual calibrated prediction probability.

For cancellation risk, the confidence field represents the estimated
probability of the emitted class:

- Flag 1: cancellation probability.
- Flag 0: one minus cancellation probability.

Because the deployed threshold is cost-sensitive, a flagged prediction
can have confidence below 0.50.

Probability calibration has not been established.

### 4. Monitoring Metrics

The monitoring implementation maintains:

- Successful prediction counter.
- Failed prediction request counter.
- Total request count.
- Rolling flagged-share gauge over the last 100 successful
  cancellation predictions.
- Latency distribution and P50, P95 and P99 statistics.

Failed cancellation requests do not enter the rolling flag window.

Monitoring counters and latency samples are process-local and reset
when the application restarts.

### 5. Failure and Recovery Verification

Synthetic monitoring verification passed for counters, rolling-window
behaviour, latency percentiles, JSONL record counts and privacy fields.

Actual FastAPI integration verified:

- Two successful predictions and two validation failures.
- Exactly one log entry per predictive request.
- Prediction, confidence and version parity.
- HTTP 422 error recording.
- Application lifecycle cleanup.

Deliberately simulated inference exceptions returned HTTP 500 for
both endpoints without exposing internal exception details.

Both predictive endpoints returned HTTP 200 after the simulated
failures were removed.

### 6. 200-Request Monitoring Benchmark

The benchmark sampled 100 distinct complete test observations using
random seed 42 and sent one request per predictive endpoint for each
observation.

| Metric | Result |
|---|---:|
| Total prediction requests | 200 |
| ETA requests | 100 |
| Cancellation requests | 100 |
| Successful predictions | 200 |
| Prediction errors | 0 |
| Cancellation window size | 100 |
| Flagged cancellation predictions | 24 |
| Rolling flagged share | 24% |
| New JSONL records | 200 |
| Process exit status | 0 |

All logged predictions and model versions agreed with the API
responses.

### 7. Latency Results

All measurements are expressed in milliseconds.

| Metric | Combined | ETA | Cancellation |
|---|---:|---:|---:|
| Mean | 4.321402 | 4.420067 | 4.222736 |
| Minimum | 3.948333 | 3.948333 | 3.989417 |
| Maximum | 28.096833 | 28.096833 | 6.271917 |
| P50 | 4.098666 | 4.092042 | 4.107750 |
| P95 | 4.749816 | 4.714973 | 4.749816 |
| P99 | 6.046691 | 5.990835 | 6.046691 |
| P99 / Mean | 1.399243 | 1.355372 | 1.431937 |

The combined P99 latency is approximately 39.92% higher than the
mean latency, indicating a modest latency tail in this particular
sequential benchmark.

The highest observed latency occurred during the first ETA request.

The benchmark uses in-process sequential TestClient requests.
Recorded latency excludes the final log write and network transmission.

These measurements do not establish production performance under
concurrent requests.

Runtime monitoring statistics are not shared across workers, and
production deployment would require additional retention, access
control and log rotation policies.

### 8. Reproduction

    PYTHONPATH=. python tests/monitoring_benchmark.py

Expected result:

    200-request monitoring benchmark: PASS

The benchmark also prints the required 20 sample JSONL records.

The 20 actual sample records are retained in docs/verification_log.md.

## E5 — Data Drift Detection

### 1. Methodology

Drift detection is implemented in:

    mlops/drift.py

The training dataset serves as the reference distribution.

The following numerical features are evaluated using KS statistics,
KS p-values and Population Stability Index:

- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- promo_used

Weather is evaluated using categorical PSI, with missing weather
treated as a separate category.

Missing numerical values are excluded from distribution comparisons.
Reference and current missing counts are reported separately.

Numerical PSI uses ten reference quantile bins where possible.
Duplicate quantile boundaries are removed and the actual effective
bin count is reported.

Outer boundaries extend to negative and positive infinity to retain
observations outside the training range.

Empty-bin proportions are smoothed using epsilon = 0.0001 and the
resulting distributions are renormalised.

### 2. PSI Interpretation

| PSI range | Interpretation |
|---|---|
| Below 0.10 | No significant drift |
| 0.10 to 0.20 inclusive | Monitor |
| Above 0.20 | Significant drift |

### 3. Natural and Simulated Drift Results

The natural comparison uses the original training and test datasets.

The simulated comparison uses a copy of the test dataset with:

- A 4 km increase in every observed delivery distance.
- Heavy-rain prevalence increased to exactly 25%.
- Random seed 42 for weather reassignment.
- All remaining columns preserved.

| Feature | Effective bins | Natural KS | Natural p-value | Natural PSI | Simulated KS | Simulated p-value | Simulated PSI |
|---|---:|---:|---:|---:|---:|---:|---:|
| items | 6 | 0.008047659 | 0.9996197 | 0.000743792 | 0.008047659 | 0.9996197 | 0.000743792 |
| order_value_inr | 10 | 0.013273411 | 0.88611359 | 0.001676477 | 0.013273411 | 0.88611359 | 0.001676477 |
| distance_km | 10 | 0.014176843 | 0.84707338 | 0.003085176 | 0.61784461 | 3.409053e-321 | 4.8938913 |
| prep_time_min | 10 | 0.014360506 | 0.8323813 | 0.002971268 | 0.014360506 | 0.8323813 | 0.002971268 |
| rider_load | 5 | 0.004768657 | 1.0 | 0.000899002 | 0.004768657 | 1.0 | 0.000899002 |
| promo_used | 1 | 0.008047659 | 0.9996197 | 0.0 | 0.008047659 | 0.9996197 | 0.0 |
| weather | 4 categories | N/A | N/A | 0.000681698 | N/A | N/A | 0.2325588 |

No natural feature exceeded the significant drift threshold.

The simulated comparison detected significant drift in distance_km
and weather, while the other feature distributions remained
unchanged relative to the natural comparison.

### 4. Weather Distribution

| Category | Training | Original test | Shifted test |
|---|---:|---:|---:|
| clear | 6,566 | 1,670 | 1,353 |
| rain | 2,053 | 492 | 400 |
| heavy_rain | 756 | 184 | 598 |
| missing | 193 | 46 | 41 |
| Total | 9,568 | 2,392 | 2,392 |

Heavy-rain prevalence increases from 7.6923% to exactly 25%.

### 5. Functional Verification and Limitations

All 12 corrected drift verification tests passed.

The first verification attempt failed because a test incorrectly
assumed that quantile interpolation would always produce only one
effective bin for binary features.

The test fixture was corrected without changing the implementation,
and the corrected execution returned exit status 0.

A deliberate synthetic test increased the binary positive share
from 15% to 95%. With one effective quantile bin, PSI remained zero,
while the KS statistic was 0.8.

This demonstrates a limitation of quantile-based PSI for discrete
features. A zero PSI value does not necessarily establish absence
of distribution change.

A production implementation could use categorical PSI for binary
variables. KS p-values for discrete or tied observations should
also be interpreted cautiously.

The original training and test datasets were preserved.

### 6. Retraining Rule

When PSI exceeds 0.20 for an important operational feature,
investigate the distribution change and evaluate prediction
performance using recent labelled observations.

Retrain only if the investigation demonstrates degraded performance
or changed operational conditions, and deploy a replacement only
after it passes the quality gates and renewed fairness evaluation.

### 7. Reproduction

    PYTHONPATH=. python mlops/drift.py

Expected result: no significant natural drift; significant simulated
drift in distance_km and weather.

## E6 — Responsible AI

### 1. Fairness Evaluation

Fairness and human oversight analysis are implemented in:

    scripts/partE_responsible_ai.py

The analysis reuses the frozen Part B cancellation predictions,
aligned one-to-one with all 2,392 held-out test orders.

The original threshold of 0.10 and saved prediction flags were
verified and preserved.

| City | Orders | Actual cancellations | Flagged orders | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 97 | 0.187259 | 0.545455 | 0.162887 | 0.185567 |
| Delhi | 450 | 25 | 67 | 0.148889 | 0.520000 | 0.127059 | 0.194030 |
| Hyderabad | 426 | 29 | 74 | 0.173709 | 0.689655 | 0.136020 | 0.270270 |
| Mumbai | 525 | 29 | 115 | 0.219048 | 0.655172 | 0.193548 | 0.165217 |
| Pune | 473 | 41 | 77 | 0.162791 | 0.536585 | 0.127315 | 0.285714 |
| Overall | 2,392 | 157 | 430 | 0.179766 | 0.585987 | 0.151230 | 0.213953 |

Selection rate measures the proportion of orders flagged.

TPR measures the proportion of actual cancellations correctly
flagged. FPR measures the proportion of non-cancelled orders
incorrectly flagged.

Precision measures the proportion of flagged orders that actually
cancelled.

### 2. Fairness Disparities

| Metric | Result |
|---|---:|
| Demographic parity difference | 0.070158730 |
| Equal opportunity difference | 0.169655172 |
| Disparate impact ratio | 0.679710145 |
| Disparate impact warning threshold | 0.80 |
| Warning triggered | Yes |

The demographic parity difference is the maximum city selection
rate minus the minimum city selection rate.

The equal opportunity difference is the maximum city TPR minus
the minimum city TPR.

The disparate impact ratio is the minimum city selection rate
divided by the maximum city selection rate.

Delhi has the lowest selection rate and Mumbai has the highest.

Delhi also has the lowest TPR, while Hyderabad has the highest.

Mumbai has the highest FPR and lowest precision, suggesting a
potentially greater burden from unnecessary interventions.

The disparate impact ratio is below the specified heuristic.

This is a documented fairness concern, not proof of causal
discrimination or a comprehensive measure of fairness.

Actual positive counts range from only 25 to 41 across cities.
Small sample sizes reduce subgroup metric stability.

Potential mitigation includes gathering more representative data,
investigating subgroup probability calibration and evaluating
alternative operating thresholds using independent validation data.

Such changes could increase business costs, reduce recall or alter
intervention workload and therefore require joint cost and fairness
evaluation.

No fairness-driven post-test model adjustment was performed.

### 3. Privacy Classification

All eight original generated datasets were inspected.

The classification contains 34 CSV columns and four JSON fields,
giving a total of 38 classified fields.

Classification terminology:

- Direct/pseudonymous identifier: identifies or uniquely links
  an individual within a system.
- Quasi-identifier: may assist identification or linkage when
  combined with other information.
- Non-PII: does not ordinarily identify an individual by itself.

The classification is conservative and considers potential
real-world linkage risk. The current capstone data is synthetic.

| File | Direct/pseudonymous identifiers | Quasi-identifiers and linkable record identifiers | Non-PII |
|---|---|---|---|
| orders.csv | customer_id | order_id, restaurant_id, order_ts, city, items, order_value_inr, distance_km, payment_mode, promo_used, delivery_time_min, cancelled, refund_issued | prep_time_min, rider_load, weather |
| customers.csv | customer_id | city, monthly_orders, avg_order_value_inr, promo_share, late_night_share | None |
| restaurants.csv | None | restaurant_id | cuisine, rating, avg_prep_min, price_tier |
| tickets.csv | text (potentially identifying free text) | ticket_id | category |
| interactions.csv | user_id | restaurant_id, rating | None |
| anomaly_truth.csv | None | order_id | None |
| help_center.json | None | None | doc_id, text (generic policy content) |
| golden_set.json | None in the synthetic fixture | None | expected_doc_id, question (evaluation content) |

Technical record identifiers such as order_id and ticket_id do not
directly name a person, but may be linked to personal records.

Restaurant identifiers may contribute to re-identification when
combined with individual order information.

Free-text support questions and ticket contents can contain
personal information in a real application, regardless of their
nominal field classification.

### 4. Anonymisation and Pseudonymisation

Pseudonymisation replaces direct personal identifiers with
alternative identifiers while retaining the possibility of linkage.

Anonymisation aims to remove identifying information and reduce
re-identification risk sufficiently that individuals cannot
reasonably be identified.

Replacing a customer name with an internal numeric identifier
alone does not establish anonymity.

The capstone uses synthetic data, but the same data structures
could contain sensitive information in a production application.

Privacy-related controls include validated prediction request
schemas, exclusion of customer identifiers, privacy-safe
prediction logs, Git exclusions, support output sanitisation
and protection of internal exception details.

These controls do not establish comprehensive privacy compliance.
Production deployment would require additional access control,
retention, consent and security assessment.

### 5. Human Oversight

The lower risk boundary remains the frozen threshold of 0.10.

The upper boundary is 0.41, selected as the lowest threshold above
0.10 achieving at least 50% precision in the existing training
out-of-fold threshold sweep.

The 50% target is a proposed operational design choice rather than
an assignment-mandated threshold.

| Risk band | Probability rule | Proposed intervention |
|---|---|---|
| Low | p <= 0.10 | No action |
| Medium | 0.10 < p <= 0.41 | Confirmation message |
| High | p > 0.41 | Human support call |

The deployed binary cancellation threshold remains unchanged.

### 6. Training OOF Intervention Estimates

| Band | Orders | Cancellations | Non-cancellations | Cancellation rate | Orders per 1,000 |
|---|---:|---:|---:|---:|---:|
| Low | 7,809 | 277 | 7,532 | 0.035472 | 816.158027 |
| Medium | 1,643 | 291 | 1,352 | 0.177115 | 171.718227 |
| High | 116 | 58 | 58 | 0.500000 | 12.123746 |

### 7. Held-Out Test Intervention Estimates

| Band | Orders | Cancellations | Non-cancellations | Cancellation rate | Orders per 1,000 |
|---|---:|---:|---:|---:|---:|
| Low | 1,962 | 65 | 1,897 | 0.033129 | 820.234114 |
| Medium | 392 | 69 | 323 | 0.176020 | 163.879599 |
| High | 38 | 23 | 15 | 0.605263 | 15.886288 |

The proposed policy would allocate approximately 164 confirmation
messages and 16 human support calls per 1,000 held-out orders.

The increasing observed cancellation rate across risk bands supports
their usefulness for prioritisation within this evaluation.

The high-risk test segment contains only 38 observations, so its
observed cancellation rate should be interpreted cautiously.

### 8. Business Cost Implications

| Metric | Deployed threshold 0.10 | Upper threshold alone 0.41 |
|---|---:|---:|
| False positives | 338 | 15 |
| False negatives | 65 | 134 |
| Total classification cost (INR) | 12,870 | 16,305 |
| Classification cost per 1,000 (INR) | 5,380.43 | 6,816.47 |

Using the upper threshold alone would increase estimated binary
classification cost by approximately 26.69%.

The proposed three-band policy therefore preserves the lower
cost-optimal threshold while prioritising higher-risk flagged
orders for human review.

These figures compare binary classification operating points.
Actual confirmation-message costs, support-call costs and
intervention effectiveness have not been measured.

No automated customer messaging or support calling is implemented.

### 9. Model Cards and Architectural Decisions

The required model cards are provided in:

- docs/model_card_eta.md
- docs/model_card_cancel_risk.md

They describe model versions, intended uses, excluded uses, training
data, performance, subgroup metrics, operational limitations,
ethical considerations and monitoring requirements.

The architectural decisions and risk register are provided in:

- docs/decisions.md

Six architectural decision records and sixteen risks are documented.

Residual risks include geographic fairness disparities, synthetic
data limitations, inaccurate support answers, false-positive
guardrail decisions, unverified container compatibility and
distribution drift.

### 10. Reproduction

    PYTHONPATH=. python scripts/partE_responsible_ai.py

Expected results:

    Fairness analysis completed.
    Human oversight analysis completed.

The combined analysis completed with exit status 0.

### 11. E6 Conclusion

The cancellation model's fairness and proposed human oversight
policy were evaluated without changing its frozen configuration.

Privacy classification, both model cards, architectural decisions
and the risk register have been completed.

Responsible AI evaluation identified limitations requiring further
investigation, particularly geographic disparities and the reliability
of individual predictive and support decisions.

The platform remains an academic prototype rather than a certified
production-ready system.

## E7 — Versioning and Reproducibility

### 1. Git Development History

The project was developed incrementally on the main branch.

Meaningful commit checkpoints preserve the progression through
data preparation, predictive modelling, customer intelligence,
support assistant development, security evaluation and Part D6
formal evaluation.

Before the final Part E commit, the repository history was
verified as follows:

| Criterion | Requirement | Observed result |
|---|---:|---:|
| Qualifying commits | At least 12 | 17 |
| Distinct development days | At least 8 | 11 |
| Commit message length | At least 5 words | Satisfied by qualifying commits |
| Branch | main | main |
| Total commits before Part E commit | Not specified | 18 |

The qualifying development period spans 7–17 December 2026.

The minimum commit and development-day requirements were
satisfied before committing Part E.

No historical commits were rewritten or artificially generated
to meet the version-control requirements.

### 2. Consolidated Experiment Tracking

The existing experiment log was extended with twelve Part E
evaluation and operational verification records.

| Task | Added records |
|---|---:|
| E1 | 2 |
| E2 | 1 |
| E3 | 2 |
| E4 | 2 |
| E5 | 3 |
| E6 | 2 |
| Total | 12 |

The final experiment log contains 109 records and 35 columns.

All 97 historical records were preserved byte-for-byte.

CSV integrity, unique experiment identifiers and JSON parameter
integrity checks passed.

No historical model-training metrics were overwritten.

### 3. Reproducibility Documentation

The README provides:

- Development environment and pinned dependency instructions.
- Dataset generation and historical experiment commands.
- Publicly available model and embedding resource information.
- Retrieval-index initialisation instructions.
- CPU and automatic device configuration.
- Frozen-model and API acceptance verification commands.
- Quality-gate passing and failing scenarios.
- Prediction monitoring benchmark instructions.
- Drift and responsible AI evaluation commands.
- Local Uvicorn deployment instructions.
- Optional Docker deployment instructions.
- Model cards, risk register and evaluation report links.

The documentation distinguishes verification of the committed
artefacts from historical experiment reproduction.

Historical experiment regeneration should be performed in a
separate working copy to avoid overwriting frozen results,
human evaluation records or consolidated experiment tracking.

A complete fresh execution of every historical experiment was
not performed during Part E.

### 4. Text-Only Submission Compliance

The previously generated cancellation threshold SVG visualisation
was removed from the final repository tree.

The corresponding report now contains a numerical table generated
from the original committed threshold-sweep CSV.

All 91 threshold candidates, fixed-threshold test results and
the saved threshold configuration remain unchanged.

The optional plotting script is preserved for local use.

Generated copies of the SVG are excluded from Git and the Docker
build context.

The tracked-file inspection identified no remaining visual or
PDF artefacts.

### 5. Verification Evidence

The consolidated verification log preserves actual execution
results for Parts E1–E6 and the E7 integrity checks.

The required twenty prediction JSONL samples were independently
recovered from their original local log records using timestamps.

The original API acceptance execution evidence was preserved,
and a duplicated output block was removed.

The final repository-wide acceptance audit and remote commit
verification are performed separately before submission.

## Part E Conclusion

Part E implements the six mandatory FastAPI endpoints, dependency
and container packaging configuration, three pipeline quality
gates, privacy-aware prediction monitoring, natural and simulated
data drift detection and responsible AI evaluation.

Both predictive model cards, architectural decisions, the risk
register, experiment records and reproducibility documentation
have been completed.

The existing predictive model configurations, frozen datasets
and completed Part D implementation were preserved.

The local Uvicorn deployment alternative was successfully verified.
Docker image building and Linux container runtime verification
were not executed because Docker was unavailable.

Observed model limitations, geographic fairness disparities,
guardrail false positives, retrieval failures and answer-quality
limitations remain explicitly documented.

The system represents a reproducible academic prototype and
does not claim production readiness or comprehensive safety,
privacy or fairness certification.


## Final Acceptance Audit

Date: 18 December 2026

| Verification | Result |
|---|---|
| Original Parts A-D artefact preservation | PASS |
| Predictive model SHA-256 integrity | PASS |
| Training/test dataset integrity | PASS |
| Frozen D6 evaluation reproducibility | PASS |
| Experiment log: 109 records, 35 columns | PASS |
| Required Part E deliverables: 18/18 | PASS |
| E1-E7 documentation completeness | PASS |
| Twenty original JSONL sample records | PASS |
| Final functional regression checks | 6/6 PASS |
| Final regression suite exit status | 0 |
| Compilation and dependency integrity | PASS |

The original models, datasets and completed implementations
were preserved.

Docker build and runtime verification were not performed.
The assignment-permitted local Uvicorn alternative passed.

All documented model, fairness and support assistant limitations
remain applicable.

The local acceptance audit is complete. Final Git commit,
push and remote verification follow.
