# Model Card — Order Cancellation Risk Prediction

## 1. Model Overview

| Attribute | Details |
|---|---|
| Project | Zomato Order Intelligence Platform |
| Model family | Default Logistic Regression |
| Target | cancelled |
| Framework | scikit-learn 1.9.1 |
| Model artefact | models/cancel_pipeline.joblib |
| Threshold configuration | models/cancel_threshold.json |
| Model version (SHA-256) | cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991 |
| Deployed decision threshold | 0.10 |
| Decision rule | probability > threshold |
| Serving endpoint | POST /predict/cancel-risk |
| Model card date | 18 December 2026 |

## 2. Intended Use

The model estimates the probability of order cancellation using operational
order characteristics available before the cancellation outcome.

Intended applications include:

- Prioritising orders for operational monitoring.
- Supporting customer confirmation workflows.
- Identifying orders that may benefit from human review.
- Assisting cost-sensitive cancellation-risk management.

The model is intended for decision support within this synthetic academic
capstone. It is not a production-validated Zomato model.

### Out-of-Scope Uses

The model should not be used to:

- Automatically cancel or reject a customer's order.
- Deny service based on predicted cancellation risk.
- Penalise customers, restaurants or delivery personnel.
- Infer fraudulent intent.
- Establish customer identity or demographic characteristics.
- Make consequential decisions without appropriate human review.

## 3. Training and Evaluation Data

The model was developed using synthetic order and restaurant datasets.

| Dataset characteristic | Value |
|---|---:|
| Cleaned order records | 11,960 |
| Training observations | 9,568 |
| Training cancellations | 626 |
| Training positive-class prevalence | 6.5426% |
| Held-out test observations | 2,392 |
| Test cancellations | 157 |
| Test positive-class prevalence | 6.5635% |
| Transformed features | 31 |

The target is binary:

- 0: Order not cancelled.
- 1: Order cancelled.

Target leakage is explicitly addressed. The cancelled, refund_issued and
delivery_time_min columns are excluded from the cancellation prediction
features.

Feature engineering, imputation, scaling and categorical encoding are
contained within the fitted prediction pipeline.

The dataset fingerprint is:

`00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`

## 4. Overall Evaluation Results

| Metric | Held-out test result |
|---|---:|
| ROC-AUC | 0.805329 |
| Average precision | 0.333625 |
| Trapezoidal PR-AUC | 0.331324 |
| Positive-class prevalence | 0.065635 |
| PR-AUC / positive-class prevalence | 5.047945 |
| Decision threshold | 0.10 |
| Precision | 0.213953 |
| Recall | 0.585987 |
| F1-score | 0.313458 |
| False positive rate | 0.151230 |
| Selection rate | 0.179766 |

Average precision and trapezoidal PR-AUC are distinct numerical measures
and are reported separately.

The trapezoidal PR-AUC exceeds the assignment's required minimum of twice
the test positive-class prevalence.

### Confusion Matrix

| Actual / Predicted | Not flagged | Flagged |
|---|---:|---:|
| Not cancelled | 1,897 | 338 |
| Cancelled | 65 | 92 |

The model flags 430 of the 2,392 held-out test orders.

## 5. Cost-Sensitive Threshold Selection

The threshold of 0.10 was selected by minimising business cost using
training-only, five-fold out-of-fold predictions.

The assignment's classification cost assumptions are:

- False negative: INR 120.
- False positive: INR 15.

| Metric | Default threshold 0.50 | Selected threshold 0.10 |
|---|---:|---:|
| False positives | 7 | 338 |
| False negatives | 144 | 65 |
| Total test classification cost (INR) | 17,385 | 12,870 |
| Test cost per 1,000 orders (INR) | 7,267.98 | 5,380.43 |

The selected threshold reduces estimated test classification cost by
approximately 25.97% compared with the default threshold.

These values represent the assignment's classification cost assumptions,
not measured production costs or realised financial savings.

## 6. Segment-Level Fairness Evaluation

The frozen threshold and saved held-out predictions were evaluated across
all five cities.

| City | Orders | Actual cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.187259 | 0.545455 | 0.162887 | 0.185567 |
| Delhi | 450 | 25 | 0.148889 | 0.520000 | 0.127059 | 0.194030 |
| Hyderabad | 426 | 29 | 0.173709 | 0.689655 | 0.136020 | 0.270270 |
| Mumbai | 525 | 29 | 0.219048 | 0.655172 | 0.193548 | 0.165217 |
| Pune | 473 | 41 | 0.162791 | 0.536585 | 0.127315 | 0.285714 |

### Disparity Measures

| Fairness metric | Result |
|---|---:|
| Demographic parity difference | 0.070159 |
| Equal opportunity difference | 0.169655 |
| Disparate impact ratio | 0.679710 |
| Disparate impact warning threshold | 0.80 |
| Warning triggered | Yes |

The disparate impact ratio falls below the specified 0.80 heuristic.

Mumbai exhibits the highest selection rate and highest false positive rate.
Delhi exhibits the lowest selection rate and lowest true positive rate.

These findings warrant investigation but do not establish causal
discrimination. City-specific cancellation prevalence and operational
characteristics may contribute to the observed differences.

The number of actual cancellations per city ranges from 25 to 41, limiting
the stability of subgroup estimates.

The evaluation does not establish fairness across demographic groups not
represented in the dataset.

No post-test threshold adjustment or model optimisation was undertaken to
improve the reported fairness metrics.

## 7. Human Oversight

The proposed intervention policy preserves the deployed threshold of 0.10
and introduces an upper prioritisation threshold of 0.41.

The upper threshold is the lowest threshold above 0.10 achieving at least
50% precision in the existing training OOF threshold sweep.

| Risk band | Probability rule | Proposed action |
|---|---|---|
| Low | p <= 0.10 | No action |
| Medium | 0.10 < p <= 0.41 | Confirmation message |
| High | p > 0.41 | Human support call |

### Held-Out Test Intervention Estimates

| Band | Orders | Actual cancellations | Orders per 1,000 |
|---|---:|---:|---:|
| Low | 1,962 | 65 | 820.2341 |
| Medium | 392 | 69 | 163.8796 |
| High | 38 | 23 | 15.8863 |

The observed cancellation rate in the high-risk band is 60.5263%.

This is based on only 38 observations and is not a guaranteed future
intervention success rate.

The intervention policy is a proposed decision-support design. Automated
customer messages and calls are not implemented.

Intervention effectiveness and actual contact costs have not been measured.

## 8. Limitations

- The training and evaluation datasets are synthetic.
- Severe class imbalance limits the usefulness of accuracy as a primary
  evaluation metric.
- The deployed threshold intentionally accepts many false positives to reduce
  false negatives under the specified cost assumptions.
- Probability calibration has not been established.
- The model cannot establish the cause of an individual cancellation.
- Geographic fairness concerns remain unresolved.
- Small subgroup positive counts limit the reliability of fairness estimates.
- The model may deteriorate under future operational or distribution changes.
- The existing held-out dataset has been reused for evaluation and audits.
  It is not a fresh independent production test set.

## 9. Ethical Considerations and Mitigation

False positive predictions may result in unnecessary customer contact,
additional workload or customer dissatisfaction.

False negative predictions may result in missed opportunities to identify
orders requiring operational attention.

Recommended mitigations include:

- Monitoring selection rates, TPR, FPR and precision by city.
- Gathering representative independent validation data.
- Investigating subgroup probability calibration.
- Evaluating alternative thresholds against both fairness and business cost.
- Retaining human review for consequential interventions.
- Avoiding service denial or punitive actions based on predictions alone.

These mitigations are recommendations rather than claims of implemented
fairness optimisation.

Prediction request schemas exclude customer identifiers and prohibited target
columns. Monitoring logs do not retain raw prediction request bodies or
customer identifiers.

## 10. Deployment and Monitoring

The fitted cancellation pipeline and frozen threshold configuration are
loaded at application startup.

The monitoring system records prediction confidence, model version, latency,
prediction outputs and request status. The logged cancellation confidence
represents the model-estimated probability of the emitted binary class,
rather than an independently calibrated confidence estimate.

Part E verifies:

- Frozen threshold integrity and training fingerprint.
- API/offline prediction and decision parity.
- Valid probability and binary label outputs.
- Failure and recovery behaviour.
- Prediction counters and error counters.
- Cancellation flagged-share gauge.
- Natural and simulated drift detection.
- City-level fairness and proposed oversight workload.

Significant drift or material performance deterioration should trigger
investigation before any retraining or deployment changes. Updated models
should pass the quality gates and receive renewed fairness evaluation.

## 11. Supporting Evidence

- `reports/partB_cancel_risk.md`
- `reports/partB_cancel_final_predictions.csv`
- `reports/partB_cancel_threshold_sweep.csv`
- `reports/partB_cancel_threshold_test.csv`
- `scripts/partE_responsible_ai.py`
- `reports/partE_serving_and_responsible_ai.md`
- `docs/verification_log.md`
- `experiments/experiment_log.csv`
