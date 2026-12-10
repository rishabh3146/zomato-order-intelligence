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

The original split was generated using an 80/20 train-test split, with `random_state=42` (see Part A for the stratification implementation).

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
| `restaurant_frequency` | Restaurant occurrence count in the relevant fitting data |
| `distance_rider_interaction` | `distance_km × rider_load` |
| `distance_band` | Discretisation of delivery distance |

Restaurant frequencies are learned separately from each cross-validation training fold, or from the ETA fitting subset for fixed-validation experiments. The learned mapping is reused unchanged for the corresponding validation transformation. For final training, counts are calculated from all of `data/train.csv`. Restaurant IDs absent from the mapping receive a frequency of zero.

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

1. Feature engineering using `RestaurantFrequencyTransformer` (a subclass of `FunctionTransformer`) during development, or the exact `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)` configuration for final training and serialisation.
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

The assignment permits a target-independent training-wide frequency mapping. This implementation voluntarily adopts stricter fold isolation: `src/frequency_transformer.py` learns counts in `fit()` and passes them to the original `build_features` function. The shared pipeline builder uses this mode when `freq_counts=None`; supplying an explicit dictionary retains the original final-model architecture.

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

## 3. Linear and Distance-Based Regression Models

### 3.1 Cross-Validation Protocol

All models in this section are evaluated using five-fold cross-validation on the original training dataset containing 9,568 orders.

The cross-validation configuration is:

- `KFold(n_splits=5, shuffle=True, random_state=42)`
- Scoring metric: `neg_root_mean_squared_error`
- Negative scoring values are converted to positive RMSE values.
- The complete feature engineering and preprocessing pipeline is fitted within each training fold.
- The same fold configuration is used for both Linear Regression and KNN.
- The held-out test dataset is not used for model comparison or hyperparameter selection.

Each fold learns its own target-independent frequency dictionary. Integration tests using actual `cross_validate` estimators verified fitting totals of 7,654 or 7,655 observations, matching the respective training folds, and identical predictions from both pipeline modes when fitted on the full training dataset.

### 3.2 Linear Regression

An ordinary least squares Linear Regression model is trained using the scaled numerical features and reference-category-dropped one-hot encoded categorical features.

Five-fold cross-validation results:

| Fold | RMSE (minutes) |
|---|---:|
| 1 | 4.7893 |
| 2 | 5.0510 |
| 3 | 4.7108 |
| 4 | 4.6144 |
| 5 | 4.8120 |
| Mean | 4.7955 |
| Standard deviation | 0.1453 |

The relatively low variation across validation folds indicates consistent performance under the selected cross-validation configuration.

After cross-validation, the pipeline is fitted on the complete training dataset for coefficient interpretation.

The learned intercept is 51.7085 minutes.

### 3.3 Interpretation of the Three Largest Coefficients

The three largest coefficients by absolute magnitude are:

| Transformed feature | Coefficient |
|---|---:|
| `categorical__weather_heavy_rain` | 14.049599 |
| `numeric__distance_km` | 11.337755 |
| `categorical__weather_rain` | 5.998063 |

**Heavy rain:** The reference weather category is `clear`. Holding other model features constant, heavy rain is associated with an approximately 14.05-minute increase in predicted delivery time relative to clear weather.

**Delivery distance:** The numerical distance feature is standardised. A one-standard-deviation increase in the transformed distance feature is associated with an approximately 11.34-minute increase in predicted delivery time, holding other transformed predictors constant.

The fitted scaling factor for distance is 2.7114 km. Converting the coefficient into its original units:

    11.337755 / 2.7114 = approximately 4.1815 minutes per kilometre

This represents the direct distance coefficient. The complete change in prediction when the original delivery distance increases may additionally include changes in the distance-band and distance-rider interaction features.

**Rain:** The reference weather category is `clear`. Holding other model features constant, rain is associated with an approximately 6.00-minute increase in predicted delivery time relative to clear weather.

These coefficient interpretations describe fitted model relationships rather than independently established causal effects.

### 3.4 Comparison with the Synthetic Data Generator

The learned coefficients are close to the corresponding parameters used in the synthetic data generator.

| Feature | Generator coefficient | Learned coefficient |
|---|---:|---:|
| Heavy rain | 14.0000 | 14.0496 |
| Distance (per km) | 4.2000 | 4.1815 |
| Rain | 6.0000 | 5.9981 |

This is consistent with Linear Regression recovering important underlying relationships despite missing values, imputation and random noise.

### 3.5 K-Nearest Neighbours Regression

KNN Regression is implemented using the same scaled preprocessing pipeline as Linear Regression.

The search evaluates every odd value of k between 3 and 31 inclusive.

Configuration:

- Estimator: `KNeighborsRegressor`
- Neighbour weighting: Uniform
- Distance metric: Euclidean
- Hyperparameter search: `GridSearchCV`
- Cross-validation: Five shuffled folds with seed 42
- Selection criterion: Lowest mean cross-validated RMSE
- Candidate configurations: 15
- Cross-validation fits: 75

Complete hyperparameter search results:

| k | Mean CV RMSE | CV standard deviation | Rank |
|---:|---:|---:|---:|
| 3 | 8.3228 | 0.2196 | 15 |
| 5 | 7.8966 | 0.2302 | 14 |
| 7 | 7.7520 | 0.2490 | 13 |
| 9 | 7.6626 | 0.2608 | 11 |
| 11 | 7.6219 | 0.2756 | 7 |
| 13 | 7.6110 | 0.2639 | 6 |
| 15 | 7.5998 | 0.2619 | 3 |
| 17 | 7.5947 | 0.2548 | 1 |
| 19 | 7.5956 | 0.2676 | 2 |
| 21 | 7.6092 | 0.2730 | 5 |
| 23 | 7.6088 | 0.2750 | 4 |
| 25 | 7.6232 | 0.2722 | 8 |
| 27 | 7.6393 | 0.2692 | 9 |
| 29 | 7.6524 | 0.2733 | 10 |
| 31 | 7.6691 | 0.2724 | 12 |

The optimal number of neighbours is 17, achieving a mean cross-validated RMSE of 7.5947 minutes.

Validation error generally decreases as k increases from 3 to 17 and generally increases thereafter. This pattern is consistent with the expected bias-variance trade-off.

The difference between k = 17 and k = 19 is small. Therefore, k = 17 is reported as the best observed configuration without claiming that it is substantially superior to neighbouring configurations.

### 3.6 Model Comparison

| Model | Mean CV RMSE | CV standard deviation |
|---|---:|---:|
| Linear Regression | 4.7955 | 0.1453 |
| KNN Regression (k = 17) | 7.5947 | 0.2548 |

Linear Regression achieves approximately 36.86% lower cross-validated RMSE than the best KNN configuration.

The superior performance of Linear Regression is consistent with the predominantly linear and additive relationships used to generate synthetic delivery times.

KNN may be disadvantaged by the 31-dimensional transformed feature space and the presence of features with limited relevance to delivery time, which can affect neighbourhood quality.

Linear Regression is the leading candidate at this stage. Final model selection will be performed after evaluating the remaining required regression model families.

No held-out test scores have been calculated for either predictive model.

### 3.7 Reproducibility

The regression experiments and coefficient analysis are implemented in `src/eta_models.py` and integrated into `scripts/partB_eta.py`.

Execute from the repository root:

```bash
python -m scripts.partB_eta
```

All reported results are obtained from actual execution using the existing training dataset and fixed cross-validation configuration.

## 4. Regularised Regression Models

### 4.1 Objective

Ridge, Lasso and ElasticNet regression are evaluated to investigate whether coefficient regularisation improves generalisation and reduces unnecessary model complexity.

All three models reuse the scaled feature engineering and preprocessing pipeline established in Section 2.

### 4.2 Hyperparameter Search

Regularisation strengths are selected using GridSearchCV with five-fold shuffled cross-validation and random seed 42.

The primary selection metric is mean cross-validated RMSE.

The alpha search grid is generated using:

```python
np.logspace(-4, 2, 13)
```

This produces 13 logarithmically spaced penalty strengths between 0.0001 and 100, exceeding the assignment's minimum requirement of eight values.

ElasticNet additionally evaluates `l1_ratio` values of 0.1, 0.5 and 0.9.

Lasso and ElasticNet use `max_iter=20000`.

| Model | Candidate configurations | Cross-validation fits |
|---|---:|---:|
| Ridge | 13 | 65 |
| Lasso | 13 | 65 |
| ElasticNet | 39 | 195 |
| Total | 65 | 325 |

The complete preprocessing pipeline is fitted independently within each cross-validation fold.

The held-out test dataset is not used for hyperparameter selection.

### 4.3 Selected Hyperparameters and Results

| Model | Selected alpha | Selected L1 ratio | Mean CV RMSE | CV standard deviation |
|---|---:|---:|---:|---:|
| Ridge | 1.0 | Not applicable | 4.795467 | 0.145292 |
| Lasso | 0.01 | Not applicable | 4.792354 | 0.145836 |
| ElasticNet | 0.01 | 0.9 | 4.793416 | 0.145316 |

Lasso achieves the lowest observed mean cross-validation RMSE among the three regularised regression models.

The selected ElasticNet configuration predominantly uses L1 regularisation.

Alpha values should not be directly compared between Ridge and Lasso because their scikit-learn objective functions use different normalisation conventions.

No convergence warnings were observed during the reported execution.

### 4.4 Lasso Coefficient Sparsity

The best Lasso pipeline is refitted on the complete training dataset by GridSearchCV.

The fitted coefficients are inspected using exact equality to zero rather than approximate numerical comparisons.

| Metric | Result |
|---|---:|
| Total coefficients, excluding intercept | 31 |
| Exactly zero coefficients | 10 |
| Nonzero coefficients | 21 |
| Coefficient sparsity | 32.26% |

The following numerical coefficients are exactly zero:

| Feature | Interpretation |
|---|---|
| `numeric__items` | No additional direct fitted contribution from basket size |
| `numeric__price_tier` | No additional direct fitted contribution from restaurant price tier |
| `numeric__hour_sin` | No direct contribution from the sine representation of hour |
| `numeric__hour_cos` | No direct contribution from the cosine representation of hour |
| `numeric__distance_rider_interaction` | No direct contribution from the multiplicative distance-rider interaction |

The following one-hot encoded coefficients are exactly zero:

| Feature | Reference category |
|---|---|
| `categorical__city_Mumbai` | Bengaluru |
| `categorical__payment_mode_cod` | card |
| `categorical__payment_mode_wallet` | card |
| `categorical__cuisine_Pizza` | Biryani |
| `categorical__distance_band_short` | long |

A zero coefficient for a one-hot encoded category means that the fitted contribution of that category is identical to the contribution of its dropped reference category, holding the other transformed predictors constant.

This does not imply that orders belonging to those categories necessarily have identical predictions, since other input features may differ.

Zero coefficients indicate the absence of a direct contribution within the fitted Lasso model, rather than proving universal feature irrelevance.

The preprocessing pipeline continues to produce 31 transformed features. Sparsity applies to the learned regression coefficients.

### 4.5 Why Lasso Produces Sparse Coefficients

Ridge regression applies an L2 penalty proportional to the sum of squared coefficients.

The L2 penalty has a smooth derivative and generally shrinks coefficients towards zero without setting them exactly to zero.

Lasso regression applies an L1 penalty proportional to the sum of absolute coefficient values.

The L1 penalty is non-differentiable at zero and has a subgradient interval at that point. When the prediction-loss gradient can be balanced within this interval, the optimal coefficient is exactly zero.

Geometrically, the L1 constraint has corners along the coordinate axes, allowing optimal solutions with zero-valued coefficients.

ElasticNet combines L1 and L2 regularisation, balancing sparsity and coefficient shrinkage.

### 4.6 Comparison with Unregularised Regression

| Model | Mean CV RMSE |
|---|---:|
| Lasso | 4.792354 |
| ElasticNet | 4.793416 |
| Ridge | 4.795467 |
| Linear Regression | 4.7955 |
| KNN (k = 17) | 7.5947 |

Lasso achieves approximately 0.065% lower mean cross-validation RMSE than the reported unregularised Linear Regression result.

The difference is practically negligible, and statistical significance has not been established.

However, Lasso provides a simpler fitted regression equation by setting 10 of the 31 coefficients to zero while maintaining essentially equivalent predictive performance.

The selected sparse representation is consistent with the predominantly additive structure of the synthetic data generator. In particular, the distance-rider interaction is eliminated, while the original continuous predictors can retain their individual contributions.

Lasso is the current leading candidate based on observed mean cross-validation RMSE. Final model selection remains pending until the required tree-based experiments are completed and compared using a consistent validation protocol.

### 4.7 Reproducibility

Regularised regression experiments are implemented in `evaluate_regularised_models()` within `src/eta_models.py`.

Exact-zero coefficient analysis is implemented in `analyse_lasso_sparsity()`.

Both functions are integrated into `scripts/partB_eta.py`.

Execute from the repository root:

```bash
python -m scripts.partB_eta
```

All results reported in this section are obtained from actual execution on the existing training dataset.

## 5. Tree-Based Ensemble Regression

### 5.1 Fixed ETA Validation Split

The original training dataset containing 9,568 orders is subdivided using:

```python
train_test_split(
    train,
    test_size=0.2,
    random_state=42
)
```

No stratification is applied to this regression validation split.

| Dataset | Number of observations |
|---|---:|
| Original training dataset | 9,568 |
| ETA fitting subset | 7,654 |
| ETA validation subset | 1,914 |
| Held-out test dataset | 2,392 |

The fixed ETA validation split is defined once and reused for both Random Forest and XGBoost experiments.

Assertions verify that the fitting and validation subsets are disjoint with respect to order identifiers and together account for all original training observations.

The held-out test dataset is not used for tree-model training, early stopping or model selection.

### 5.2 Tree-Specific Preprocessing

Both tree-based estimators reuse the existing feature engineering and preprocessing architecture.

Numerical features receive median imputation without standardisation.

Categorical features receive most-frequent imputation and one-hot encoding without dropping reference categories.

The resulting transformed feature space contains 36 predictors.

Learned preprocessing parameters are fitted exclusively on the ETA fitting subset and subsequently applied to the validation subset.

The restaurant frequency mapping is fitted exclusively on the 7,654 ETA fitting observations. Both tree-model implementations assert equality between the learned dictionary and counts from this subset before evaluating the fixed validation data.

### 5.3 Random Forest Regression

Random Forest is configured as follows:

| Hyperparameter | Value |
|---|---|
| `n_estimators` | 200 |
| `max_depth` | 15 |
| `min_samples_leaf` | 5 |
| `max_features` | 0.8 |
| `bootstrap` | True |
| `oob_score` | True |
| `random_state` | 42 |
| `n_jobs` | 1 |

These values constitute an initial experimental configuration rather than the result of systematic hyperparameter optimisation.

Tree complexity is constrained through maximum depth and minimum leaf size.

### 5.4 Random Forest Evaluation

| Metric | Result |
|---|---:|
| Out-of-bag R² | 0.872301 |
| Validation R² | 0.870535 |
| Validation RMSE (minutes) | 5.148187 |
| Absolute OOB-validation R² difference | 0.001766 |

The OOB and validation R² scores differ by approximately 0.1766 percentage points.

Their close agreement suggests that the forest's internal OOB estimate is consistent with performance on the separate validation subset.

However, agreement alone does not establish the absence of overfitting.

Additionally, preprocessing is fitted on the complete ETA fitting subset before the forest performs bootstrap sampling. Consequently, the OOB score is not a fully independent evaluation of the entire preprocessing pipeline: frequency counts, imputation and categorical encoding are fitted before individual tree bootstrap samples are drawn.

The separate validation subset provides an additional generalisation check.

### 5.5 Impurity-Based Feature Importance

Random Forest's fitted `feature_importances_` attribute is used to obtain normalised mean decrease in impurity.

The importance values are verified to sum approximately to one.

The five highest-ranked transformed predictors are:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `numeric__distance_km` | 0.532992 |
| 2 | `numeric__prep_time_min` | 0.134235 |
| 3 | `categorical__distance_band_long` | 0.078100 |
| 4 | `numeric__distance_rider_interaction` | 0.054219 |
| 5 | `categorical__weather_clear` | 0.050825 |

Together, these five predictors account for approximately 85.04% of the forest's normalised impurity importance.

Delivery distance is the dominant predictor under this importance measure.

Impurity importance measures contributions to weighted tree impurity reductions rather than independently explained target variance.

### 5.6 Permutation Feature Importance

Permutation importance is calculated on the transformed ETA validation dataset using the already-fitted Random Forest estimator.

Configuration:

- Scoring: `neg_root_mean_squared_error`
- Number of repetitions per feature: 10
- Random seed: 42
- Parallel jobs: 1
- Number of transformed features: 36

Positive permutation importance represents an increase in validation RMSE after randomly shuffling the corresponding predictor.

| Rank | Feature | Mean RMSE increase | Standard deviation |
|---:|---|---:|---:|
| 1 | `numeric__distance_km` | 7.536574 | 0.103776 |
| 2 | `numeric__prep_time_min` | 2.970158 | 0.098255 |
| 3 | `categorical__weather_clear` | 1.872843 | 0.050890 |
| 4 | `numeric__distance_rider_interaction` | 1.162891 | 0.055543 |
| 5 | `numeric__is_peak_hour` | 0.604135 | 0.036347 |

Shuffling the continuous delivery-distance predictor increases mean validation RMSE from 5.148187 to approximately 12.684761 minutes.

This indicates substantial model reliance on the distance feature.

### 5.7 Comparison of Feature Importance Methods

Four predictors appear in both top-five rankings, representing an overlap of 80%.

| Rank | Impurity-based importance | Permutation importance |
|---:|---|---|
| 1 | Distance | Distance |
| 2 | Preparation time | Preparation time |
| 3 | Long distance band | Clear weather |
| 4 | Distance-rider interaction | Distance-rider interaction |
| 5 | Clear weather | Peak hour |

The long-distance indicator ranks third according to impurity importance but does not appear in the permutation top five.

A plausible explanation is redundancy with the continuous delivery-distance predictor, which remains available when the distance-band indicator is shuffled.

The peak-hour indicator appears in the permutation top five but not in the impurity top five. Despite having relatively few candidate split points, it can contribute meaningfully to validation predictions.

Impurity-based importance may favour predictors offering many possible split points. Permutation importance instead measures predictive deterioration on validation data but can be affected by correlated and redundant predictors.

Both methods operate at the transformed-feature level for comparability. Independently permuting engineered features or individual one-hot encoded columns can create combinations that would not naturally occur in the original data.

This limitation must be considered when interpreting the rankings.

The distance-rider interaction is important to Random Forest but receives an exactly zero coefficient in the selected Lasso model. This illustrates that different model architectures may exploit overlapping predictor information differently.

Neither importance method establishes causal relationships.

### 5.8 XGBoost Regression with Early Stopping

XGBoost version 3.2.0 is used with the following initial configuration:

| Hyperparameter | Value |
|---|---|
| `objective` | `reg:squarederror` |
| `n_estimators` | 1000 |
| `learning_rate` | 0.05 |
| `max_depth` | 4 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `reg_alpha` | 0.0 |
| `reg_lambda` | 1.0 |
| `eval_metric` | `rmse` |
| `early_stopping_rounds` | 30 |
| `tree_method` | `hist` |
| `random_state` | 42 |
| `n_jobs` | 1 |

The preprocessing pipeline is fitted on the ETA fitting subset.

The same fitted transformations are applied to the validation subset without refitting.

| Transformed dataset | Shape |
|---|---|
| ETA fitting subset | (7654, 36) |
| ETA validation subset | (1914, 36) |

Both transformed datasets are passed to XGBoost through `eval_set`, with the validation dataset listed last so that validation RMSE controls early stopping.

The fitted preprocessing components and trained XGBoost estimator are subsequently assembled into a complete prediction pipeline.

Verification assertions confirm that predictions generated through the reconstructed pipeline match predictions obtained directly from the estimator on transformed data.

### 5.9 Early Stopping Results

| Metric | Result |
|---|---:|
| Maximum boosting rounds | 1,000 |
| Early stopping patience | 30 |
| Best iteration (zero-based) | 238 |
| Optimal boosting rounds | 239 |
| Total trained rounds | 269 |
| Best recorded validation RMSE | 4.891154 |
| Independently calculated validation RMSE | 4.891154 |
| Validation R² | 0.883140 |
| Early stopping triggered | Yes |

The model achieves its lowest validation RMSE at iteration 238.

Training terminates after 30 subsequent rounds fail to improve the best recorded validation score.

The optimal 239 boosting rounds are used for prediction through XGBoost's scikit-learn interface.

Selected observations from the learning history:

| Iteration | Training RMSE | Validation RMSE |
|---:|---:|---:|
| 0 | 14.11163 | 13.83065 |
| 50 | 5.50378 | 5.61410 |
| 100 | 4.71756 | 4.99675 |
| 150 | 4.55014 | 4.92342 |
| 200 | 4.44780 | 4.90381 |
| 250 | 4.35506 | 4.89242 |
| 268 | 4.32172 | 4.89365 |

Training RMSE continues to decrease after the optimal validation iteration, while validation performance deteriorates slightly. This demonstrates the usefulness of validation-based early stopping in limiting further overfitting.

The extracted learning history is verified to contain 269 iterations, and its validation score at the best iteration agrees with the estimator's recorded best score.

### 5.10 Tree Ensemble Comparison

Both tree ensembles are evaluated using identical fitting and validation observations.

| Model | Validation RMSE | Validation R² |
|---|---:|---:|
| Random Forest | 5.148187 | 0.870535 |
| XGBoost | 4.891154 | 0.883140 |

XGBoost achieves approximately 4.99% lower validation RMSE than the initial Random Forest configuration.

It is therefore the better-performing tree ensemble among the evaluated configurations.

However, the earlier linear-family models were evaluated using five-fold cross-validation rather than this fixed validation split. Their reported CV RMSE values must not be directly ranked against these fixed-split validation scores.

A consistent comparison protocol will be established during the experiment-tracking stage.

### 5.11 Reproducibility and Dependency Management

Tree ensemble implementations are located in `src/eta_tree_models.py` and integrated into `scripts/partB_eta.py`.

The XGBoost dependency is pinned to version 3.2.0 in `requirements.txt`.

On the Apple Silicon development environment, XGBoost additionally requires the native LLVM OpenMP runtime.

LLVM OpenMP version 23.1.7 is installed through conda-forge, and the installation procedure is documented in README.md.

Successful import, model fitting, finite predictions and Python dependency consistency have been verified.

The complete ETA regression experiment can be reproduced using:

```bash
python -m scripts.partB_eta
```

All reported numerical results are obtained from actual execution on the project dataset.

## 6. Hyperparameter Optimisation, Experiment Tracking and Final Evaluation

### 6.1 Hyperparameter Search Protocol

Two hyperparameter optimisation strategies are implemented:

| Model | Search method | Configurations |
|---|---|---:|
| Lasso | GridSearchCV | 13 |
| Random Forest | RandomizedSearchCV | 20 |

Both searches use five-fold shuffled cross-validation with random seed 42, operating exclusively within the 7,654-observation ETA fitting subset. Frequency encoding and all other learned preprocessing are refitted within each training fold.

The primary search metric is mean cross-validated RMSE.

Each evaluated configuration is subsequently fitted on the complete ETA fitting subset and evaluated on the fixed 1,914-observation validation subset.

### 6.2 Lasso Grid Search

The penalty strength is searched over 13 logarithmically spaced alpha values between 0.0001 and 100.

The winning configuration is:

| Parameter | Result |
|---|---:|
| Experiment identifier | LASSO_006 |
| Alpha | 0.03162277660168379 |
| Mean CV RMSE | 4.803348 |
| CV standard deviation | 0.129982 |
| Fixed validation RMSE | 4.780293 |

The selected penalty strength differs from the earlier regularisation experiment because the current search operates within the smaller ETA fitting subset.

### 6.3 Random Forest Randomised Search

The Random Forest search space contains:

| Hyperparameter | Candidate values |
|---|---|
| `n_estimators` | 100, 150, 200 |
| `max_depth` | 8, 12, 16, 20 |
| `min_samples_leaf` | 2, 5, 10, 15 |
| `max_features` | 0.5, 0.8, 1.0 |
| `min_samples_split` | 2, 5, 10 |

The complete search space contains 432 possible configurations.

RandomizedSearchCV evaluates 20 sampled configurations using random seed 42.

The best cross-validation configuration is RF_010:

| Hyperparameter | Selected value |
|---|---:|
| Number of trees | 150 |
| Maximum depth | 12 |
| Minimum samples per leaf | 2 |
| Minimum samples per split | 5 |
| Maximum features | 0.8 |
| Mean CV RMSE | 5.277883 |
| CV standard deviation | 0.091377 |
| Fixed validation RMSE | 5.137956 |

RF_010 achieves the lowest mean cross-validation RMSE and is retained as the Random Forest family representative. Its fixed validation RMSE is also the lowest among the 20 evaluated Random Forest configurations.

### 6.4 Experiment Tracking

All experiment records are stored in:

`experiments/experiment_log.csv`

The experiment log uses the following column order:

`run_id, model, data_version, params_json, cv_rmse_mean, cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2, notes`

The SHA-256 fingerprint of the training dataset is:

`00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`

The fingerprint is independently verified against the actual bytes of `data/train.csv`.

Model hyperparameters are stored as valid JSON strings.

The final experiment log contains:

| Record category | Count |
|---|---:|
| Lasso search configurations | 13 |
| Random Forest search configurations | 20 |
| Additional fixed model configurations | 4 |
| XGBoost early stopping experiment | 1 |
| FINAL experiment | 1 |
| Total | 39 |

Exactly one row has the identifier FINAL.

Test RMSE, MAE and R² are populated exclusively for that row.

Validation assertions enforce unique experiment identifiers, consistent dataset fingerprints, finite validation scores and the required restrictions on test metrics.

### 6.5 Consistent Model-Family Comparison

All seven regression model families are evaluated on the same fixed ETA validation subset.

Within a searched model family, the representative configuration is selected using the lowest mean cross-validation RMSE.

The family representatives are then compared using fixed validation RMSE.

| Run ID | Model | Mean CV RMSE | CV standard deviation | Validation RMSE |
|---|---|---:|---:|---:|
| LASSO_006 | Lasso | 4.803348 | 0.129982 | 4.780293 |
| ELASTICNET_001 | ElasticNet | 4.805080 | 0.130384 | 4.784735 |
| RIDGE_001 | Ridge | 4.809554 | 0.131436 | 4.789198 |
| LINEAR_001 | Linear Regression | 4.809598 | 0.131296 | 4.789293 |
| XGB_001 | XGBoost | Not available | Not available | 4.891154 |
| RF_010 | Random Forest | 5.277883 | 0.091377 | 5.137956 |
| KNN_001 | KNN | 7.709067 | 0.126283 | 7.469490 |

XGBoost is evaluated using validation-based early stopping. Its CV fields are intentionally empty because this configuration was not evaluated through ordinary cross-validation.

The earlier fixed-model hyperparameters were established using the original training dataset (including the corrected KNN choice of 17 neighbours). Therefore, the fixed validation subset is a development evaluation dataset rather than an entirely independent dataset throughout the complete development process.

The held-out test dataset is not used to select the final model or its hyperparameters.

### 6.6 Final Model Selection

Lasso configuration LASSO_006 is selected because it achieves the lowest observed fixed validation RMSE.

The selected alpha is 0.03162277660168379.

Lasso also provides a straightforward, interpretable regression structure and supports coefficient sparsity.

Performance differences between the leading linear-family models are small, and statistical significance has not been established.

The final estimator is reconstructed directly from the selected experiment's recorded JSON hyperparameters.

Model selection is completed before loading the held-out test dataset for predictive evaluation.

### 6.7 Final Training and Held-Out Test Evaluation

The selected Lasso pipeline, including feature engineering and preprocessing, is refitted using all 9,568 original training observations.

The final model is evaluated on 2,392 held-out test observations.

| Metric | Result |
|---|---:|
| Test RMSE | 4.914666 minutes |
| Test MAE | 3.522529 minutes |
| Test R² | 0.888965 |
| Baseline test RMSE | 14.749624 minutes |
| Required maximum RMSE | 10.324737 minutes |
| RMSE improvement | 66.6794% |

The percentage improvement is calculated as:

    100 × (baseline RMSE - final RMSE) / baseline RMSE

The final model achieves a 66.6794% reduction in RMSE relative to the constant training-mean baseline.

This exceeds the assignment's required minimum improvement of 30%.

The final test MAE indicates an average absolute ETA prediction error of approximately 3.52 minutes.

The test R² indicates that the model reduces squared prediction error by approximately 88.90% relative to the test-set mean predictor.

The corrected model was selected using development metrics only. The designated test set had already been evaluated before the frequency correction, so the repeated evaluation is a reproducibility check, not an assessment on a fresh independent holdout. These results establish strong predictive performance on the supplied synthetic dataset. They do not establish equivalent performance on real-world delivery operations.

### 6.8 Final Experiment Record

The FINAL row records the selected Lasso configuration, dataset fingerprint, development CV and validation metrics, and final held-out test metrics.

The development metrics are inherited from LASSO_006, whereas the test metrics belong to the final pipeline refitted on all training observations.

Exactly one FINAL record is present in the experiment log.

No alternative predictive models are evaluated on the held-out test set for model selection.

### 6.9 Reproducibility

The implementation is organised across the following modules:

- `src/eta_data.py`: shared validation split.
- `src/experiment_tracking.py`: dataset hashing, record construction and CSV validation.
- `src/eta_tuning.py`: exhaustive and randomised hyperparameter search.
- `src/eta_selection.py`: consistent model evaluation and selection.
- `src/eta_final.py`: final model reconstruction and evaluation.

The experiment stages are executed in the following order:

```bash
python -m scripts.partB_eta_tuning
python -m scripts.partB_eta_selection
python -m scripts.partB_eta_final
```

The finalisation script protects the existing FINAL record against accidental repeated finalisation.

All numerical results reported in this section are obtained from actual execution on the project dataset.

## 7. Residual Analysis and Business Interpretation

### 7.1 Residual Definition

Residuals are calculated on the held-out test dataset using the selected final Lasso model:

    residual = actual delivery time - predicted delivery time

Positive residuals indicate underestimated delivery times, while negative residuals indicate overestimated delivery times.

The frozen final model is reconstructed using the hyperparameters recorded in the FINAL experiment row and fitted on the original training dataset.

The reproduced RMSE and MAE are verified against the existing experiment log.

### 7.2 Overall Residual Statistics

| Metric | Result (minutes) |
|---|---:|
| Residual mean | -0.053232 |
| Residual standard deviation | 4.914378 |
| RMSE | 4.914666 |
| MAE | 3.522529 |

Population-style standard deviation (`ddof=0`) is used consistently throughout the residual analysis.

The residual mean is close to zero, indicating negligible overall systematic prediction bias.

On average, the model overestimates delivery times by approximately 3.19 seconds.

However, the residual standard deviation indicates substantial variation in individual prediction errors.

### 7.3 Residual Analysis by City

| City | Orders | Residual mean | Residual std | RMSE | MAE |
|---|---:|---:|---:|---:|---:|
| Pune | 473 | -0.378105 | 5.458027 | 5.471108 | 3.828011 |
| Hyderabad | 426 | 0.029306 | 4.926247 | 4.926335 | 3.400449 |
| Mumbai | 525 | 0.014165 | 4.815329 | 4.815350 | 3.546354 |
| Delhi | 450 | 0.026467 | 4.729452 | 4.729526 | 3.353946 |
| Bengaluru | 518 | 0.037998 | 4.616446 | 4.616602 | 3.466288 |

Pune exhibits the highest RMSE, while Bengaluru exhibits the lowest.

Pune's RMSE is approximately 18.51% higher than Bengaluru's.

These differences establish geographic variation in observed predictive performance, but do not establish that city membership causes the differences.

Other factors, including delivery distances, weather, missing values and random noise, may contribute.

### 7.4 Residual Analysis by Distance Band

Distance bands are constructed from original, unimputed test distance values:

- Short: 0 to 3 km inclusive.
- Medium: greater than 3 km and up to 6 km.
- Long: greater than 6 km.
- Missing distance: evaluated separately.

| Distance band | Orders | Residual mean | Residual std | RMSE | MAE |
|---|---:|---:|---:|---:|---:|
| Short | 950 | -0.166399 | 3.589452 | 3.593307 | 2.809859 |
| Medium | 866 | -0.112500 | 4.146803 | 4.148329 | 3.280017 |
| Long | 485 | 0.075624 | 5.234940 | 5.235486 | 4.102104 |
| Distance missing | 91 | 1.005455 | 13.756634 | 13.793329 | 10.181400 |

The four segments collectively account for all 2,392 held-out test observations.

### 7.5 Heteroscedasticity

Residual standard deviation increases from 3.589452 minutes for short-distance deliveries to 4.146803 minutes for medium-distance deliveries and 5.234940 minutes for long-distance deliveries.

Long-distance deliveries exhibit approximately 45.84% greater residual standard deviation than short-distance deliveries.

The increasing residual spread is consistent with heteroscedasticity and with the distance-dependent noise incorporated into the synthetic data generator.

This suggests that prediction uncertainty increases with delivery distance.

The conclusion is based on descriptive segment statistics rather than a formal statistical hypothesis test.

### 7.6 Missing-Distance Segment

The missing-distance segment contains 91 observations, approximately 3.80% of the test dataset.

| Metric | Result |
|---|---:|
| Order count | 91 |
| Residual mean | 1.005455 minutes |
| Residual standard deviation | 13.756634 minutes |
| RMSE | 13.793329 minutes |
| MAE | 10.181400 minutes |

This segment has the highest RMSE and residual standard deviation among the evaluated distance segments.

Its RMSE is approximately 2.81 times the overall test RMSE.

Despite accounting for only approximately 3.80% of observations, missing-distance orders contribute approximately 29.9% of the total squared prediction error.

The positive mean residual indicates that delivery times are underestimated by approximately one minute on average within this segment.

Median imputation ensures that predictions remain available when distance is missing, but cannot recover the actual distance of an individual delivery.

Given the substantial predictive importance of distance, missing distance measurements represent a major limitation of the current ETA system.

### 7.7 Business Implications

The model achieves strong aggregate performance, but prediction reliability differs across operational segments.

The following improvements are recommended for a future production system:

1. Prioritise accurate delivery-distance availability before generating ETA predictions.
2. Flag predictions based on missing distance as lower-confidence estimates.
3. Consider wider prediction intervals for longer-distance deliveries.
4. Monitor model errors separately across geographic and distance-based segments.
5. Investigate the causes of missing distance measurements.

These recommendations are not implemented as post-test model adjustments.

The final model configuration remains frozen, and the held-out residual analysis is not used for additional hyperparameter selection.

### 7.8 Reproducibility

Residual analysis is implemented in `src/eta_residuals.py`.

The frozen model reconstruction function is located in `src/eta_final.py`.

Execute from the repository root:

```bash
python -m scripts.partB_eta_residuals
```

Assertions verify that the residual metrics agree with the existing FINAL experiment record and that all observations are accounted for in the segment analysis.

The experiment log remains unchanged, containing 39 records including exactly one FINAL record.

## 8. Model Serialisation, Integrity and Reload Verification

### 8.1 Final Model Artefact

The selected final Lasso regression pipeline is serialised using Joblib version 1.6.0.

The complete fitted pipeline is saved rather than only the regression estimator.

The serialised pipeline preserves:

- Feature engineering configuration.
- Restaurant frequency mapping.
- Fitted numerical and categorical imputers.
- Fitted numerical scaling parameters.
- Fitted categorical encoders.
- Final Lasso coefficients and intercept.

The model is reconstructed using the frozen hyperparameters stored in the FINAL experiment record and fitted on the original training dataset.

Before serialisation, its RMSE, MAE and R² are verified against the existing FINAL experiment record.

### 8.2 Artefact Location and Size

| Property | Result |
|---|---|
| Model location | `models/eta_pipeline.joblib` |
| Hash location | `models/eta_pipeline.sha256` |
| Serialisation library | Joblib 1.6.0 |
| Compression level | 3 |
| Model size | 3,388 bytes |
| Model size in decimal MB | 0.003388 MB |
| Maximum permitted size | 25 MB |
| Size requirement | Passed |

The serialised model consumes approximately 0.0136% of the permitted artefact size budget.

### 8.3 SHA-256 Integrity Verification

The SHA-256 fingerprint of the saved model is:

`f65c05aa304aac0c60b349fa60fee1d9f420f7c28796b9ac1291451699e42200`

The fingerprint is stored in `models/eta_pipeline.sha256`.

The loading function independently calculates the model file's SHA-256 fingerprint and compares it against the expected fingerprint before deserialisation.

A hash mismatch causes the loading operation to be rejected.

Independent operating-system-level verification is performed using:

```bash
cd models
shasum -a 256 -c eta_pipeline.sha256
cd ..
```

Verification result:

```text
eta_pipeline.joblib: OK
```

### 8.4 Reload Prediction Verification

Five held-out test observations are selected using random seed 42.

Predictions generated by the original fitted pipeline are compared with predictions generated by the reloaded pipeline.

| Order ID | Actual ETA | Original prediction | Reloaded prediction | Absolute difference |
|---|---:|---:|---:|---:|
| 103241 | 51.6 | 45.4397230166 | 45.4397230166 | 0.0 |
| 111340 | 57.0 | 54.2967276978 | 54.2967276978 | 0.0 |
| 100571 | 42.6 | 50.6869625563 | 50.6869625563 | 0.0 |
| 107631 | 46.2 | 46.7517519947 | 46.7517519947 | 0.0 |
| 109481 | 91.9 | 94.5849046723 | 94.5849046723 | 0.0 |

Numerical equivalence is verified using:

```python
np.allclose(
    original_predictions,
    loaded_predictions,
    rtol=1e-10,
    atol=1e-10
)
```

The maximum observed absolute prediction difference is 0.0 minutes.

All five predictions match exactly. Following the frequency encoding correction, the original saved artefact was independently hash-verified and compared with the reproduced final model on all 2,392 test observations. The maximum absolute prediction difference was 0.000000000000 minutes. Both pipelines used the exact `FunctionTransformer` type, original `build_features` function, identical full-training frequency dictionaries and identical model parameters. The original 3,388-byte artefact and its SHA-256 file were retained without regeneration.

### 8.5 Independent Process Verification

The saved pipeline is subsequently loaded in a separate Python process without retraining.

The following predictions are reproduced:

```text
[45.43972302 54.2967277  50.68696256 46.75175199 94.58490467]
```

Independent loading and inference complete successfully.

This verifies that the model artefact can be reused outside the Python process responsible for training and serialisation.

### 8.6 Deployment Dependencies

The saved pipeline requires compatible Python package versions, the original feature engineering implementation and restaurant metadata.

In particular, the feature engineering function reads `data/restaurants.csv` during transformation.

The model artefact must therefore be distributed alongside the relevant project source modules and restaurant metadata.

The Joblib file is not a completely standalone executable model.

### 8.7 Security Considerations

Joblib uses pickle-based serialisation.

Loading a malicious or untrusted Joblib file may execute arbitrary Python code.

Only model artefacts obtained from trusted and verified sources should be loaded.

SHA-256 verification provides file-integrity checking against an expected fingerprint. It does not independently establish the authenticity or safety of a model file, particularly if both the artefact and its accompanying hash can be modified by an attacker.

### 8.8 Reproducibility

Model serialisation, integrity verification and prediction comparison are implemented in `src/eta_artifact.py`.

The complete artefact generation procedure is executed using:

```bash
python -m scripts.partB_eta_artifact
```

The script reconstructs the frozen final model without performing additional hyperparameter selection.

All recorded final evaluation metrics are reproduced before saving the artefact.

The experiment log remains unchanged, containing 39 records including exactly one FINAL record.

---

## 9. Stage 1 Conclusion

Seven ETA regression model families are evaluated using a consistent development comparison protocol.

Lasso regression is selected as the final model based on its validation performance.

The selected configuration is reconstructed from the recorded experiment parameters and refitted on all 9,568 training observations.

### Final Model Performance

| Metric | Result |
|---|---:|
| Selected model | Lasso |
| Selected experiment | LASSO_006 |
| Alpha | 0.03162277660168379 |
| Training observations | 9,568 |
| Test observations | 2,392 |
| Baseline test RMSE | 14.749624 minutes |
| Final test RMSE | 4.914666 minutes |
| Final test MAE | 3.522529 minutes |
| Final test R² | 0.888965 |
| RMSE improvement | 66.6794% |
| Model artefact size | 3,388 bytes |
| Maximum reload prediction difference | 0.0 |

The final model exceeds the required minimum RMSE improvement of 30%.

Residual analysis identifies increasing prediction uncertainty for longer deliveries and considerably reduced reliability when delivery distance is unavailable.

These limitations are documented without performing additional test-driven model selection.

The complete fitted pipeline is serialised, independently hash-verified and successfully reloaded.

All eight Stage 1 ETA regression tasks have been implemented and their execution outputs verified.

### 9.1 Frequency Encoding Methodology Audit

The original implementation (Git commit `2acc60f`) used the assignment-permitted, target-independent frequency mapping from the entire training dataset. Although it did not use test observations or target information, its development validation observations contributed to the frequency counts. The corrected implementation learns frequencies within the relevant fitting fold or fixed fitting subset. The final model retains the exact prescribed `FunctionTransformer` architecture using full-training counts.

The original and corrected development logs were matched by run ID across all 38 records. Mean absolute CV RMSE change was 0.002644 minutes (37 records with CV scores); mean absolute fixed validation RMSE change was 0.005378 minutes (38 records). These aggregate differences include a KNN configuration change from k=15 to k=17 and are not a controlled estimate of frequency encoding alone.

| Selected Lasso metric | Original | Corrected |
|---|---:|---:|
| CV RMSE | 4.803394 | 4.803348 |
| CV standard deviation | 0.130322 | 0.129982 |
| Fixed validation RMSE | 4.780293 | 4.780293 |
| Test RMSE | 4.914666066 | 4.914666066 |
| Test MAE | 3.522528805 | 3.522528805 |
| Test R² | 0.888965016 | 0.888965016 |

LASSO_006 remained the winning configuration, with alpha 0.03162277660168379. The final test metrics agreed to nine decimal places, and all 2,392 predictions matched the existing saved artefact. Residual statistics were reproduced unchanged. The corrected experiment log contains 39 records with test metrics exclusively in the single FINAL row. The improvement over baseline remains 66.6794%.

The correction improves isolation of learned feature statistics during development; it does not remove the documented OOB preprocessing limitation or make the reused development validation and test datasets fresh independent holdouts.