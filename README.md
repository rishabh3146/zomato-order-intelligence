# Zomato Order Intelligence Platform

## Project Overview

An end-to-end AI and machine learning capstone project that simulates the operational challenges of a food delivery platform using synthetic data.

## Project Objectives

- Part A: Data foundation and statistical audit.
- Part B: Delivery-time regression, cancellation-risk classification and a PyTorch neural network challenger.
- Part C: Customer segmentation, anomaly detection and restaurant recommendation.
- Part D: Support ticket triage, retrieval-augmented generation, guardrails and evaluation.
- Part E: API serving, MLOps, monitoring and responsible AI.

## Development Environment

| Component | Version |
|---|---|
| Python | 3.11.18 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| Environment manager | Conda |
| Operating system | macOS (ARM64) |

## Environment Setup

Create and activate the Python environment:

```bash
conda create -n zomato python=3.11 -y
conda activate zomato
```

Install project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset Generation

The project uses the synthetic dataset generator supplied in the capstone assignment, with a fixed random seed of 2026.

Run the following command from the repository root:

```bash
python data/generate_data.py
```

### Generated Datasets

| File | Description |
|---|---|
| data/orders.csv | Raw food delivery orders |
| data/restaurants.csv | Restaurant attributes |
| data/customers.csv | Customer behavioural attributes |
| data/interactions.csv | User-restaurant ratings |
| data/anomaly_truth.csv | Known synthetic anomaly identifiers |
| data/tickets.csv | Customer support tickets |
| data/help_center.json | Synthetic support policy documents |
| data/golden_set.json | Retrieval evaluation questions |


### Data Dictionary — orders.csv

| Column | Description | Intended data type |
|---|---|---|
| order_id | Unique identifier for each order | Integer |
| customer_id | Customer identifier referencing customers.csv | Integer |
| restaurant_id | Restaurant identifier referencing restaurants.csv | Integer |
| order_ts | Date and time when the order was placed | Datetime |
| city | City in which the order was placed | String |
| items | Number of items in the order | Integer |
| order_value_inr | Total order value in Indian rupees | Float |
| distance_km | Distance between the restaurant and customer in kilometres | Float |
| prep_time_min | Restaurant preparation time in minutes | Float |
| rider_load | Number of orders already assigned to the rider | Integer |
| weather | Weather condition: clear, rain or heavy_rain | Categorical |
| payment_mode | Payment method used for the order | Categorical |
| promo_used | Whether a promotion was used (0 = No, 1 = Yes) | Binary |
| delivery_time_min | Delivery time in minutes; regression target for Part B | Float |
| cancelled | Order cancellation status (0 = No, 1 = Yes); classification target for Part B | Binary |
| refund_issued | Whether a refund was issued (0 = No, 1 = Yes); deliberately introduced leakage feature | Binary |

The raw orders dataset intentionally contains duplicate rows, missing values,
inconsistent city names, mixed timestamp formats, numeric values stored as
text, impossible values and anomalous orders. These are addressed in Part A.

### Initial Generation Results

| Metric | Observed value |
|---|---:|
| Raw order rows | 12,400 |
| Unique orders | 12,000 |
| Duplicate rows | 400 |
| Cancellation rate before cleaning | 6.53% |
| Restaurants | 240 |
| Customers | 1,800 |
| Restaurant ratings | 19,694 |
| Rating matrix sparsity | 91.79% |
| Support tickets | 600 |
| Policy documents | 18 |
| Golden evaluation questions | 16 |

## Project Status

| Phase | Status |
|---|---|
| Environment setup | Completed |
| Dataset generation | Completed |
| Part A | Completed |
| Part B | Completed |
| Part C | Completed |
| Part D | Pending |
| Part E | Pending |

This project uses fictional data and policies for educational purposes and is not an official Zomato product.

## Part A - Data Foundation and Statistical Audit

### Reproduce Part A

Run the following commands from the repository root
using Python 3.11:

```bash
pip install -r requirements.txt
python -m scripts.partA_clean_and_audit
```

The pipeline performs:

- Data cleaning and validation.
- Stratified 80/20 train/test splitting.
- Training-derived IQR outlier flagging.
- Training-derived missing value imputation.
- Pandas merging and aggregation.
- NumPy vectorised verification.
- Exploratory data analysis.
- Statistical hypothesis testing.
- Automatic Markdown audit report generation.

### Generated Outputs

| File | Description |
| --- | --- |
| `data/train.csv` | Training split with missing values retained |
| `data/test.csv` | Testing split with missing values retained |
| `data/train_imputed.csv` | Imputed training split |
| `data/test_imputed.csv` | Imputed testing split |
| `reports/partA_data_audit.md` | Complete Part A audit report |

### Implementation Modules

| File | Responsibility |
| --- | --- |
| `src/cleaning.py` | Cleaning, validation, splitting and preprocessing |
| `src/analysis.py` | Pandas, NumPy and exploratory analysis |
| `src/statistical_tests.py` | Hypothesis tests and confidence intervals |
| `src/reporting.py` | Markdown report generation |
| `scripts/partA_clean_and_audit.py` | End-to-end pipeline orchestration |

### Data Leakage Prevention

Outlier thresholds and imputation parameters are calculated
exclusively from training data and applied unchanged to the
test split. Exploratory statistics and hypothesis tests use
only the imputed training dataset.

The original non-imputed splits are retained for subsequent
machine learning pipelines.

### Part A Report

[View the complete statistical audit report](reports/partA_data_audit.md)

### macOS Apple Silicon — XGBoost Native Dependency

XGBoost requires the OpenMP runtime on macOS.

For the Conda-based environment used in this project, install the runtime using:

```bash
conda install -n zomato -c conda-forge llvm-openmp=23.1.7 --freeze-installed
```

Activate the project environment and install the Python dependencies:

```bash
conda activate zomato
python -m pip install -r requirements.txt
```

Verify that XGBoost can load its native library:

```bash
python -c "import xgboost; print(xgboost.__version__)"
```

Check Python dependency consistency:

```bash
python -m pip check
```

The project has been verified on Apple Silicon (ARM64) using Python 3.11.18, XGBoost 3.2.0 and LLVM OpenMP 23.1.7.

The OpenMP runtime is a native system dependency and is therefore not included in the Python requirements file. Homebrew is not required when using the documented Conda installation method.

## Part B — Stage 1: ETA Regression

**Status: Completed**

Seven regression model families are evaluated for delivery-time prediction:

- Linear Regression
- K-Nearest Neighbours
- Ridge Regression
- Lasso Regression
- ElasticNet Regression
- Random Forest
- XGBoost

### Final Results

| Metric | Result |
|---|---:|
| Selected model | Lasso |
| Selected alpha | 0.03162277660168379 |
| Training observations | 9,568 |
| Test observations | 2,392 |
| Baseline RMSE | 14.749624 minutes |
| Final test RMSE | 4.914666 minutes |
| Final test MAE | 3.522529 minutes |
| Final test R² | 0.888965 |
| Baseline RMSE improvement | 66.6794% |
| Serialised model size | 3,388 bytes |

The required minimum RMSE improvement of 30% is achieved.

### Stage 1 Deliverables

| Deliverable | Repository path |
|---|---|
| Detailed statistical and modelling report | `reports/partB_eta_model.md` |
| Experiment log | `experiments/experiment_log.csv` |
| Fitted ETA pipeline | `models/eta_pipeline.joblib` |
| Model integrity fingerprint | `models/eta_pipeline.sha256` |

The experiment log contains 39 records, including exactly one FINAL record.

### Reproduce Stage 1

Execute the following commands from the repository root after completing environment setup:

```bash
python -m scripts.partB_eta
python -m scripts.partB_eta_tuning
python -m scripts.partB_eta_selection
python -m scripts.partB_eta_final
python -m scripts.partB_eta_residuals
python -m scripts.partB_eta_artifact
```

The complete sequence regenerates the experiment log and final model artefact. Running the tuning script overwrites the existing experiment log, so execute the complete sequence only when intentionally reproducing the experiments.

For inference using the existing saved model without retraining:

```python
import pandas as pd

from src.eta_artifact import load_eta_pipeline

pipeline = load_eta_pipeline()

orders = pd.read_csv("data/test.csv").head(5)

features = orders.drop(columns=["delivery_time_min"])

predictions = pipeline.predict(features)

print(predictions)
```

The pipeline requires the project source modules, compatible Python dependencies and `data/restaurants.csv`.

### Known Model Limitations

Prediction uncertainty increases with delivery distance.

Orders with missing delivery distance exhibit substantially higher prediction errors, with a segment RMSE of 13.793329 minutes.

Results are obtained from the project's synthetic dataset and do not establish equivalent predictive performance on real-world delivery orders.

### Model Loading Security

Only load trusted Joblib artefacts. Pickle-based deserialisation may execute arbitrary code.

SHA-256 verification checks file integrity but does not independently establish artefact authenticity or safety.

### Part B — Stage 2: Cancellation-Risk Classification

**Status: Completed**

Cancellation-risk classification evaluates models for a rare-event prediction task using leakage-safe preprocessing, cross-validation, cost-sensitive threshold selection and model explainability.

Logistic regression was selected as the final classical cancellation classifier.

#### Final Results

| Metric | Result |
|---|---:|
| Selected model | Logistic Regression |
| Decision threshold | 0.10 |
| Test average precision | 0.3336 |
| Test precision | 0.2140 |
| Test recall | 0.5860 |
| Test F1-score | 0.3135 |
| Cost per 1,000 orders (INR) | 5,380.43 |

#### Deliverables

- [Cancellation-risk classification report](reports/partB_cancel_risk.md)
- [Threshold evaluation](reports/partB_cancel_threshold_sweep.csv)
- [Final test predictions](reports/partB_cancel_final_predictions.csv)
- [SHAP global feature importance](reports/partB_cancel_shap_global.csv)
- [Decision tree rules](reports/partB_cancel_tree_rules.txt)
- Fitted classifier: `models/cancel_pipeline.joblib`
- Decision threshold: `models/cancel_threshold.json`

### Part B — Stage 3: PyTorch Neural-Network Challenger

A multilayer perceptron was developed to challenge the selected logistic regression cancellation classifier.

- Architecture: 31 → 64 → 32 → 1
- Trainable parameters: 4,353
- Batch normalization, ReLU and He initialization
- Weighted BCEWithLogitsLoss and Adam optimizer
- Stratified training-validation split
- Learning-rate scheduling and early stopping
- Best checkpoint: epoch 23
- Checkpoint reload verification: zero validation logit difference

#### Final Cancellation Model Comparison

| Metric | Logistic Regression | PyTorch MLP |
|---|---:|---:|
| Test PR-AUC (AP) | 0.3336 | 0.2570 |
| Precision | 0.2140 | 0.2251 |
| Recall | 0.5860 | 0.5478 |
| F1-score | 0.3135 | 0.3191 |
| Cost per 1,000 orders (INR) | 5,380.43 | 5,418.06 |
| Decision threshold | 0.10 | 0.62 |

**Selected deployment model:** Logistic regression, owing to its superior average precision, recall, lower observed business cost and greater interpretability.

#### Reproduce Stage 3

From the repository root, with the project dependencies installed and the Stage 2 model artefacts available:

```bash
python scripts/partB_neural_challenger.py
```

#### Outputs

- [Neural challenger report](reports/partB_neural_challenger.md)
- [Training history](reports/partB_neural_training_history.csv)
- [Threshold sweep](reports/partB_neural_threshold_sweep.csv)
- [Final model comparison](reports/partB_neural_comparison.csv)
- [Test predictions](reports/partB_neural_test_predictions.csv)
- [Experiment log](experiments/experiment_log.csv)

Both the trained neural challenger and the selected logistic regression model are retained in the repository.

## Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

**Status: Completed**

Part C implements unsupervised customer segmentation, statistical and multivariate anomaly detection, and item-based collaborative filtering.

### Customer Segmentation and PCA

K-Means clustering was evaluated for K=2 through K=7 using four standardised customer behavioural features. Model selection uses WCSS and the exact Dunn index.

| Metric | Result |
|---|---:|
| Customers | 1,800 |
| Selected number of clusters | 3 |
| Selected WCSS | 900.642647 |
| Maximum Dunn index | 0.334182 |
| Variance retained by two principal components | 93.8679% |
| Components required for 95% variance | 3 |
| Variance retained by three components | 97.2378% |

The three identified customer segments are:

| Segment | Customers |
|---|---:|
| Premium night-time customers | 338 |
| Occasional budget customers | 842 |
| Frequent promotion-oriented customers | 620 |

### Anomaly Detection

The combined cleaned dataset contains 11,960 orders and all 120 injected ground-truth anomalies.

| Method | Flagged orders | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Z-score | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR | 156 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest | 120 | 0.975000 | 0.975000 | 0.975000 |

Isolation Forest contamination sensitivity was evaluated at 0.005, 0.010 and 0.020. The best tested contamination was 0.010.

Z-score is recommended for the extreme order-value anomalies represented in the supplied synthetic dataset. Perfect retrospective detection does not establish equivalent performance on production data.

### Restaurant Recommendation

Mean-centred item-based collaborative filtering uses cosine similarity, a maximum of 10 positively similar rated neighbours, deterministic tie-breaking and user/global mean fallback rules.

| Metric | Result |
|---|---:|
| Users | 2,996 |
| Rated restaurants | 80 |
| Observed ratings | 19,694 |
| Matrix sparsity | 91.783211% |
| Training ratings | 15,755 |
| Held-out ratings | 3,939 |
| Global-mean baseline RMSE | 1.175105 |
| Item-based RMSE | 1.005450 |
| Relative RMSE improvement | 14.437399% |

After held-out evaluation, the recommender was refitted using all observed ratings.

All 15 final recommendations for users 1, 2 and 3 match the assignment reference restaurant IDs in the required order.

### Reproduce Part C

From the repository root, with the project dependencies installed and Part A datasets available:

```bash
python -m scripts.partC_segmentation
python -m scripts.partC_anomaly
python -m scripts.partC_recommender
```

The scripts independently update their respective report sections. Repeated execution within the verified development environment produces identical report content.

### Implementation Modules

| File | Responsibility |
|---|---|
| `src/segmentation.py` | Standardisation, K-Means, Dunn index, segment profiling and PCA |
| `src/anomaly_detection.py` | Anomaly detectors, evaluation and contamination sensitivity |
| `src/recommender.py` | Rating matrix, cosine similarity, prediction and recommendation |
| `src/reporting.py` | Shared Markdown reporting and section updates |
| `scripts/partC_segmentation.py` | Segmentation and PCA execution |
| `scripts/partC_anomaly.py` | Anomaly detection execution |
| `scripts/partC_recommender.py` | Recommendation evaluation and generation |

### Part C Report

[View the complete customer intelligence report](reports/partC_customer_intelligence.md)

### Limitations

- All results are obtained from synthetic data.
- Two-dimensional PCA does not preserve all behavioural information.
- Z-score detection is sensitive to skewness and extreme observations.
- Collaborative filtering is limited by rating sparsity and cold-start users.
- Restaurants without observed ratings are outside the recommendation candidate set.
- Held-out RMSE evaluates rating prediction error rather than direct ranking quality.