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
| Part A | Pending |
| Part B | Pending |
| Part C | Pending |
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