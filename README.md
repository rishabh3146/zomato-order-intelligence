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