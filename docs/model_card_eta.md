# Model Card — Delivery ETA Prediction

## 1. Model Overview

| Attribute | Details |
|---|---|
| Project | Zomato Order Intelligence Platform |
| Model family | Lasso Regression |
| Selected experiment | LASSO_006 |
| Regularisation parameter (alpha) | 0.03162277660168379 |
| Target | delivery_time_min |
| Framework | scikit-learn 1.9.1 |
| Model artefact | models/eta_pipeline.joblib |
| Integrity metadata | models/eta_pipeline.sha256 |
| Model version (SHA-256) | f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200 |
| Serving endpoint | POST /predict/eta |
| Model card date | 18 December 2026 |

## 2. Intended Use

The model estimates food delivery duration in minutes using available operational
order characteristics.

Intended applications include:

- Providing estimated delivery times.
- Supporting operational planning and order monitoring.
- Identifying orders potentially requiring additional attention.
- Assisting customer support with estimated delivery information.

The model is intended for decision support within this synthetic academic
capstone. It is not a production-validated Zomato model.

### Out-of-Scope Uses

The model should not be used to:

- Guarantee exact delivery times.
- Automatically penalise delivery personnel or restaurants.
- Infer customer identity or demographic characteristics.
- Make contractual or financial commitments without additional verification.
- Generate predictions for substantially different operational environments
  without independent validation.

## 3. Training and Evaluation Data

The model was developed using synthetic order and restaurant data generated
within the project.

| Dataset characteristic | Value |
|---|---:|
| Original order records | 12,400 |
| Cleaned order records | 11,960 |
| Training observations | 9,568 |
| Held-out test observations | 2,392 |
| Restaurant metadata records | 240 |
| Geographic coverage | Five Indian cities |
| Transformed features | 31 |

The five cities are Bengaluru, Delhi, Hyderabad, Mumbai and Pune.

The training/test split and data preparation procedures are documented in
Part A.

The model uses a fitted preprocessing pipeline containing feature engineering,
imputation, numerical scaling and categorical encoding.

Restaurant frequency mappings are derived from training observations.
Development frequency encoding was corrected to learn the mapping within the
appropriate fitting folds or subsets.

The final model uses the frozen full-training frequency mapping.

The dataset fingerprint is:

`00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`

## 4. Overall Evaluation Results

| Metric | Held-out test result |
|---|---:|
| Mean-baseline RMSE | 14.749624 minutes |
| Model RMSE | 4.914666 minutes |
| MAE | 3.522529 minutes |
| R² | 0.888965 |
| RMSE improvement over baseline | 66.6794% |
| Mean residual (actual minus predicted) | -0.053232 minutes |
| Residual standard deviation | 4.914378 minutes |
| Minimum predicted ETA | 19.383451 minutes |

The model exceeds the assignment's required minimum RMSE improvement of 30%.

The original test dataset and previously selected hyperparameters were
preserved throughout Part E.

### Historical Prediction Reliability

| Absolute error tolerance | Orders within tolerance | Coverage |
|---|---:|---:|
| 3 minutes | 1,252 / 2,392 | 52.3411% |
| 5 minutes | 1,842 / 2,392 | 77.0067% |
| 10 minutes | 2,302 / 2,392 | 96.2375% |

The monitoring system records the historical five-minute coverage as a global
ETA reliability indicator.

This value is not a calibrated individual prediction probability or a
guarantee of delivery accuracy.

## 5. Segment-Level Performance

### Geographic Segments

| City | Orders | RMSE (minutes) | MAE (minutes) |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.616602 | 3.466288 |
| Delhi | 450 | 4.729526 | 3.353946 |
| Hyderabad | 426 | 4.926335 | 3.400449 |
| Mumbai | 525 | 4.815350 | 3.546354 |
| Pune | 473 | 5.471108 | 3.828011 |

Pune exhibits the highest observed RMSE, while Bengaluru exhibits the lowest.
These descriptive differences do not establish that city membership causes
the differences.

### Delivery Distance Segments

| Distance segment | Orders | RMSE (minutes) | MAE (minutes) |
|---|---:|---:|---:|
| Short: up to 3 km | 950 | 3.593307 | 2.809859 |
| Medium: above 3 km to 6 km | 866 | 4.148329 | 3.280017 |
| Long: above 6 km | 485 | 5.235486 | 4.102104 |
| Distance missing | 91 | 13.793329 | 10.181400 |

Prediction errors increase with delivery distance.

Missing distance represents an important reliability limitation. The
missing-distance segment has approximately 2.81 times the overall test RMSE
and contributes approximately 29.9% of the total squared prediction error.

The offline pipeline supports missing values through imputation. The current
serving API requires its validated prediction input fields to be present.

## 6. Limitations

- The model was trained on synthetic data rather than real production orders.
- The model assumes that its operational input features are available at
  prediction time.
- Prediction uncertainty increases for longer deliveries.
- Missing delivery distance substantially reduces offline prediction accuracy.
- A low overall average residual does not imply accurate individual estimates.
- The model does not provide calibrated prediction intervals.
- Historical evaluation results do not guarantee performance under future
  distribution changes.
- Geographic performance differs across the evaluated cities.
- Repeated development and audit use of the existing datasets does not make
  them fresh independent holdouts.

The original model-selection process and its methodological limitations are
documented in the Part B ETA report.

## 7. Ethical and Responsible Use Considerations

Incorrect delivery estimates can create unrealistic customer expectations,
unnecessary complaints or unfair pressure on delivery personnel.

Operational users should treat the model output as an estimate, retain the
ability to override it and avoid punitive decisions based solely on the
prediction.

City-level error differences should be monitored. Additional representative
production data would be necessary before establishing reliability or fairness
in real deployment conditions.

The API excludes customer identifiers and outcome target columns from the
prediction request contract. Prediction monitoring does not record raw request
bodies or customer identifiers.

## 8. Deployment and Monitoring

The fitted preprocessing and prediction pipeline is loaded once during API
startup and reused for subsequent requests.

Part E verifies:

- Model artefact integrity.
- Successful pipeline loading.
- API/offline prediction parity.
- Positive prediction outputs.
- Input validation.
- Prediction logging.
- Data, model and output quality gates.
- Natural and simulated data drift detection.

A significant drift alert should trigger investigation and evaluation using
recent labelled observations. Retraining should occur only when justified by
degraded performance or changing operational conditions, followed by quality
gate and fairness verification before deployment.

## 9. Supporting Evidence

- `reports/partB_eta_model.md`
- `experiments/experiment_log.csv`
- `reports/partE_serving_and_responsible_ai.md`
- `docs/verification_log.md`
- `tests/api_checks.py`
- `mlops/pipeline_gates.py`
- `mlops/monitoring.py`
- `mlops/drift.py`
