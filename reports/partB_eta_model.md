# Part B — Stage 1: Delivery-Time (ETA) Regression

## 1. Problem Framing and Baseline

### 1.1 Business Objective

The objective is to predict the estimated delivery time (ETA) of an order using information available at prediction time. Accurate delivery-time estimates can improve customer expectations and support operational planning.

### 1.2 Machine Learning Problem

- **Learning paradigm:** Supervised learning
- **Problem type:** Regression
- **Target variable:** `delivery_time_min`
- **Target unit:** Minutes
- **Primary evaluation metric:** Root Mean Squared Error (RMSE)
- **Secondary evaluation metrics:** Mean Absolute Error (MAE) and R²

RMSE is selected as the primary evaluation metric because it penalises large prediction errors more heavily, which is desirable when inaccurate delivery estimates can negatively affect customer experience.

### 1.3 Dataset

The cleaned training and testing datasets generated in Part A are reused without modifying the original split.

| Dataset | Rows | Columns |
|---|---:|---:|
| Training | 9,568 | 17 |
| Testing | 2,392 | 17 |

The original split was generated using an 80/20 train-test split, stratified by cancellation status, with `random_state=42`.

There are no overlapping order IDs or missing target values in either dataset.

The original non-imputed datasets are used so that preprocessing can be fitted exclusively on the appropriate training data within the modelling pipelines.

### 1.4 Baseline Model

The baseline is a constant predictor that assigns the mean delivery time of the training dataset to every order.

The baseline does not use any predictor features.

| Metric | Result |
|---|---:|
| Training mean delivery time | 53.9166 minutes |
| Baseline test RMSE | 14.7496 minutes |
| Required RMSE reduction | At least 30% |
| Maximum acceptable final test RMSE | 10.3247 minutes |

### 1.5 Success Criterion

The final model must achieve a test RMSE at least 30% lower than the constant baseline.

Percentage improvement is calculated as:

    Improvement (%) = ((Baseline RMSE - Final RMSE) / Baseline RMSE) × 100

Model selection and hyperparameter tuning will be performed exclusively using training-side cross-validation or validation data. The held-out test dataset will be used for the required baseline reporting and final model evaluation, not for model selection.

### 1.6 Reproducibility

The baseline is implemented in `scripts/partB_eta.py`.

Run from the repository root:

```bash
python -m scripts.partB_eta
```

## 2. Feature Engineering and Leakage Register

### 2.1 Prediction-Time Assumptions

The ETA model is designed to make predictions using information available at order placement.

The following assumptions are made for the synthetic dataset:

- `prep_time_min` represents an estimated preparation duration available at prediction time, rather than an actual duration measured after cooking.
- `rider_load` represents the current rider workload available at prediction time, rather than a retrospectively measured workload.
- Restaurant metadata represents information already available when the order is placed.

The synthetic data generator constructs preparation time from the restaurant's average preparation time with random variation and generates rider load using a Poisson distribution.

These modelling assumptions are necessary because the synthetic dataset does not explicitly record feature availability timestamps. In a production environment, the availability of these features must be validated before deployment.

### 2.2 Feature Engineering

Feature engineering is implemented in `src/features.py` using the reusable function `build_features(df, freq_counts)`.

Restaurant metadata is joined using a left merge on `restaurant_id` with many-to-one validation.

The following metadata features are added:

| Feature | Description |
|---|---|
| `cuisine` | Restaurant cuisine category |
| `rating` | Restaurant rating |
| `avg_prep_min` | Average restaurant preparation time |
| `price_tier` | Ordinal restaurant price category |

The following additional features are engineered:

| Feature | Transformation |
|---|---|
| `hour` | Hour extracted from `order_ts` |
| `is_peak_hour` | Binary indicator for hours 19–21 inclusive |
| `hour_sin` | sin(2π × hour / 24) |
| `hour_cos` | cos(2π × hour / 24) |
| `restaurant_frequency` | Restaurant occurrence count in the training dataset |
| `distance_rider_interaction` | `distance_km × rider_load` |
| `distance_band` | Discretisation of delivery distance |

Restaurant frequencies are calculated once using `data/train.csv`. The same mapping is reused for subsequent transformations. Restaurant IDs absent from the mapping receive a frequency of zero.

No target information is used to calculate the frequency mapping.

The distance bands are defined as follows:

| Band | Definition | Training orders |
|---|---|---:|
| Short | 0–3 km | 3,732 |
| Medium | Greater than 3 and up to 6 km | 3,476 |
| Long | Greater than 6 km | 1,972 |
| Missing | Missing original distance | 388 |

The distance boundaries are fixed modelling choices informed by the training distribution.

The interaction feature contains 660 missing values because it is undefined whenever either distance or rider load is missing. These missing values are handled during preprocessing.

### 2.3 Leakage Register

| Original column | Decision | Justification |
|---|---|---|
| `order_id` | Excluded | Unique identifier with no intended predictive meaning |
| `customer_id` | Excluded | Raw customer identifier; avoids unnecessary identity-based learning |
| `restaurant_id` | Transformed; raw column excluded | Used for metadata joining and training-derived frequency encoding |
| `order_ts` | Transformed; raw column excluded | Used to derive temporal features |
| `city` | Included | Available geographic information |
| `items` | Included | Known basket size |
| `order_value_inr` | Included | Known order value |
| `distance_km` | Included | Estimated delivery distance |
| `prep_time_min` | Conditionally included | Assumed to represent a preparation estimate available at prediction time |
| `rider_load` | Conditionally included | Assumed to represent current workload available at prediction time |
| `weather` | Included | Assumed to represent current weather conditions |
| `payment_mode` | Included | Known payment method |
| `promo_used` | Included | Known promotion status |
| `delivery_time_min` | Target only | Outcome being predicted; prohibited as an input |
| `cancelled` | Excluded | Future order outcome unavailable at order placement |
| `refund_issued` | Excluded | Post-order outcome and deliberately leaky synthetic feature |
| `is_value_outlier` | Excluded | Precomputed training-wide statistic; not required for the ETA model |

The model uses an explicit feature allowlist through `ColumnTransformer` with `remainder="drop"`, ensuring that excluded columns cannot enter the estimator.

### 2.4 Preprocessing Pipeline

Reusable preprocessing is implemented in `src/preprocessing.py`.

The model pipeline consists of three sequential stages:

1. Feature engineering using `FunctionTransformer`.
2. Numerical and categorical preprocessing using `ColumnTransformer`.
3. The machine learning estimator.

Numerical preprocessing:

- Median imputation.
- Standardisation using `StandardScaler` for linear-family and distance-based models.
- No numerical scaling for tree-based models.

Categorical preprocessing:

- Most-frequent-value imputation.
- One-hot encoding.
- `drop="first"` for linear-family models.
- `handle_unknown="ignore"` for unseen categories.
- Dense numerical output.

All learned imputation, scaling and categorical encoding parameters are fitted within the relevant training data or cross-validation fold.

The target-independent restaurant frequency mapping is the explicit training-wide exception permitted by the assignment.

### 2.5 Feature Engineering Verification

| Check | Verified result |
|---|---|
| Original training shape | (9568, 17) |
| Engineered training shape | (9568, 28) |
| New features added | 11 |
| Rows lost during metadata join | 0 |
| Original order sequence preserved | Yes |
| Unmatched training restaurant IDs | 0 |
| Sum of restaurant frequencies | 9,568 |
| Unseen restaurant frequency | 0 |
| Peak-hour encoding | Verified |
| Feature engineering assertions | Passed |

### 2.6 Preprocessing and Full-Rank Verification

The linear-family preprocessor produces 15 numerical features and 16 one-hot encoded features.

| Categorical feature | Original categories | Dropped reference category | Encoded columns |
|---|---:|---|---:|
| City | 5 | Bengaluru | 4 |
| Weather | 3 | clear | 2 |
| Payment mode | 4 | card | 3 |
| Cuisine | 6 | Biryani | 5 |
| Distance band | 3 | long | 2 |

The dropped reference categories prevent exact redundancy among the one-hot encoded columns when an intercept is included.

Actual verification results:

| Check | Result |
|---|---|
| Original predictor matrix shape | (9568, 16) |
| Transformed feature matrix shape | (9568, 31) |
| Missing transformed values | 0 |
| Infinite transformed values | 0 |
| Design matrix including intercept | (9568, 32) |
| Matrix rank | 32 |
| Number of design matrix columns | 32 |
| Full column rank | Confirmed |

Since the matrix rank equals the number of columns, the verified training design matrix has no exact linear dependence among its columns, including the intercept.

Full column rank does not necessarily eliminate strong correlations or near-linear dependence between predictors.

### 2.7 Reproducibility

Preprocessing verification is implemented in the `verify_preprocessing()` function in `scripts/partB_eta.py`.

Execute from the repository root:

```bash
python -m scripts.partB_eta
```

Verified output:

```text
ETA regression baseline:
Training mean: 53.9166 minutes
Baseline test RMSE: 14.7496 minutes
Required final RMSE: 10.3247 minutes

Preprocessing verification:
Transformed shape: (9568, 31)
Design matrix shape: (9568, 32)
Matrix rank: 32
Full column rank verified.
```

All preprocessing verification is performed using the training dataset. The held-out test data has not been used to fit preprocessing parameters or select predictive features.