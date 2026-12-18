# Part B — Stage 2: Cancellation Risk Classification

## Task 9 — Class Imbalance and Baseline Evaluation

### Problem Definition

Cancellation risk prediction is a binary classification problem.

- Target variable: `cancelled`
- Positive class (1): Cancelled order.
- Negative class (0): Non-cancelled order.

The objective is to identify orders at risk of cancellation using information available at prediction time.

### Class Distribution

| Dataset | Total Orders | Negative Class | Positive Class | Cancellation Rate |
|---|---:|---:|---:|---:|
| Training | 9568 | 8942 | 626 | 6.5426% |
| Testing | 2392 | 2235 | 157 | 6.5635% |

The absolute difference in cancellation prevalence between the training and testing datasets is approximately 0.0209 percentage points.

Both datasets exhibit substantial class imbalance, with approximately 93.5% of orders belonging to the negative class.

### Dummy Classifier Baseline

A scikit-learn `DummyClassifier` with `strategy="constant"` and `constant=0` was trained to always predict the negative class.

| Metric | Test Result |
|---|---:|
| Accuracy | 0.9344 |
| Average Precision | 0.0656 |
| No-skill PR baseline | 0.0656 |
| Positive-class recall | 0.0000 |

The dummy classifier achieves approximately 93.44% accuracy despite failing to identify any cancelled orders.

### Metric Selection

Accuracy is misleading for this problem because the majority class dominates the dataset. A classifier can achieve high accuracy without identifying any cancellations.

ROC-AUC measures ranking performance across both classes but may present an overly optimistic impression of operational performance when the negative class substantially outnumbers the positive class.

Precision-recall evaluation is more informative because it focuses on the classifier's ability to identify positive instances while controlling false positive predictions.

Average precision (AP) is used as the numerical summary of precision-recall performance. It is distinguished from trapezoidal integration of the precision-recall curve.

The no-skill precision-recall baseline equals the positive-class prevalence, which is approximately 0.0656 on the test dataset.

### Validation

- Training and testing target values contain no missing values.
- Both datasets contain the expected binary target classes.
- All dummy classifier predictions equal zero.
- Dummy classifier accuracy equals the negative-class prevalence.
- Dummy classifier average precision equals the positive-class prevalence.
- All baseline validation assertions passed.

### Conclusion

The dataset exhibits substantial class imbalance. Accuracy alone is unsuitable for assessing cancellation risk prediction. Subsequent classifiers will be evaluated using precision-recall performance, complementary classification metrics and the specified business misclassification costs.

## Task 10 — Deliberate Data Leakage Experiment

### Objective

Demonstrate how post-outcome information can artificially
inflate cancellation prediction performance.

### Experimental Design

Two Logistic Regression pipelines were trained using the
same training dataset, preprocessing strategy and model
configuration.

- Algorithm: Logistic Regression
- Maximum iterations: 2000
- Random state: 42
- Training samples: 9568
- Testing samples: 2392

The leaky pipeline deliberately included refund_issued
and delivery_time_min as additional numerical features.

The clean experimental pipeline excluded both features
from its input data and preprocessing configuration.

All fitted preprocessing statistics and restaurant
frequency counts were derived from training data only.

### Experimental Results

| Model | Transformed Features | Test ROC-AUC |
|---|---:|---:|
| Leaky Logistic Regression | 33 | 0.9978 |
| Clean Logistic Regression | 31 | 0.8053 |

Absolute ROC-AUC inflation due to leakage: 0.1925
(19.25 percentage points).

### Interpretation

The leaky model achieves almost perfect ranking performance
because it has access to information unavailable at the
intended prediction time.

Removing the two post-outcome features reduces ROC-AUC
from 0.9978 to 0.8053.

The leaky model is unsuitable for deployment regardless
of its superior evaluation score.

The clean experimental result provides a more credible
estimate of ranking performance, subject to verification
of the remaining features' prediction-time availability.

### Cancellation Leakage Register

| Feature | Decision | Justification |
|---|---|---|
| order_id | Excluded | Unique order identifier |
| customer_id | Excluded | Raw customer identifier |
| restaurant_id | Transformed | Used for metadata joining and training-derived frequency encoding |
| order_ts | Transformed | Used to derive temporal features |
| city | Included | Known geographic information |
| items | Included | Known basket size |
| order_value_inr | Included | Known order value |
| distance_km | Included | Estimated delivery distance |
| prep_time_min | Conditionally included | Assumed to represent a preparation estimate available at prediction time |
| rider_load | Conditionally included | Assumed to represent current rider workload |
| weather | Included | Assumed to represent current weather conditions |
| payment_mode | Included | Known payment method |
| promo_used | Included | Known promotion status |
| delivery_time_min | Excluded | Actual delivery outcome unavailable at prediction time |
| cancelled | Target only | Direct target leakage if included as an input |
| refund_issued | Excluded | Post-outcome information and deliberately generated target proxy |
| is_value_outlier | Excluded | Precomputed training-wide statistic not required by the classifier |

### Prediction-Time Assumptions

The cancellation model follows the same prediction-time
feature assumptions documented in the Stage 1 ETA model.

The prep_time_min feature is treated as an available
preparation estimate rather than a future observed
preparation duration.

The synthetic generator does not explicitly establish
the collection timestamp of this feature. Its availability
must therefore be verified before real-world deployment.

Similarly, rider_load and weather are assumed to represent
snapshots available when the prediction is made.

If these assumptions do not hold, the affected features
must be excluded or replaced with prediction-time estimates.

### Synthetic Leakage Evidence

The data generator assigns refund_issued = 1 to every
cancelled order, while non-cancelled orders have a 1%
probability of receiving a refund.

Consequently, refund_issued acts as a strong proxy for
the cancellation target, explaining the substantially
inflated ROC-AUC of the deliberately leaky model.

### Validation

- Both prohibited features were included in the deliberately
  leaky experimental pipeline.
- Both prohibited features were excluded from the clean
  experimental pipeline.
- The target variable was excluded from both input datasets.
- The shared preprocessing feature lists remained unchanged.
- All leakage validation assertions passed.
- Neither experimental model was persisted as a production
  artefact.
- Test results will not be used for hyperparameter selection.

### Conclusion

Data leakage can produce substantially inflated evaluation
metrics without providing genuine predictive capability.

The deliberately leaky model is rejected. Subsequent
cancellation models must exclude post-outcome information
and use leakage-safe preprocessing.

## Task 11 — Logistic Regression and Class Weighting

### Objective

Evaluate default and class-weighted Logistic Regression for cancellation risk classification, compare their performance at the default classification threshold, and independently verify classification metric calculations.

### Experimental Setup

- Training samples: 9568
- Testing samples: 2392
- Positive class: cancelled = 1
- Classification threshold: 0.5
- Default estimator: LogisticRegression()
- Weighted estimator: LogisticRegression(class_weight="balanced")

Both models used the same training and testing datasets, shared feature engineering and preprocessing pipeline.

The target variable, refund_issued and delivery_time_min were excluded from the predictor data.

Restaurant frequency encoding was learned independently during pipeline fitting using the shared RestaurantFrequencyTransformer. Numerical imputation, standardisation and categorical encoding were fitted using training data only.

### Class Weighting

The training dataset contained 8942 negative observations and 626 positive observations.

Balanced class weights were calculated using:

w_j = N / (K × N_j)

where N is the number of training observations, K is the number of classes and N_j is the number of observations belonging to class j.

| Class | Default Weight | Balanced Weight |
|---|---:|---:|
| Not cancelled (0) | 1.0000 | 0.5350 |
| Cancelled (1) | 1.0000 | 7.6422 |

Class weighting increases the contribution of minority-class observations to the training objective without resampling the dataset.

### Confusion Matrices

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Default Logistic Regression | 2228 | 7 | 144 | 13 |
| Balanced Logistic Regression | 1647 | 588 | 42 | 115 |

### Test Classification Metrics

| Metric | Default Logistic Regression | Balanced Logistic Regression |
|---|---:|---:|
| Accuracy | 0.9369 | 0.7366 |
| Precision | 0.6500 | 0.1636 |
| Recall | 0.0828 | 0.7325 |
| F1-score | 0.1469 | 0.2674 |
| ROC-AUC | 0.8053 | 0.8071 |
| Average Precision | 0.3336 | 0.3304 |

### Manual Metric Verification

Precision, recall and F1-score were independently calculated from the confusion matrix.

Precision = TP / (TP + FP)

Recall = TP / (TP + FN)

F1 = 2 × Precision × Recall / (Precision + Recall)

Default Logistic Regression:

- Precision = 13 / (13 + 7) = 0.6500
- Recall = 13 / (13 + 144) = 0.0828
- F1 = 26 / (26 + 7 + 144) = 0.1469

Balanced Logistic Regression:

- Precision = 115 / (115 + 588) = 0.1636
- Recall = 115 / (115 + 42) = 0.7325
- F1 = 230 / (230 + 588 + 42) = 0.2674

All manually calculated metrics matched their corresponding scikit-learn metrics within floating-point tolerance.

Manual metric assertions passed for both classifiers.

### Predicted Classes Versus Probabilities

The same five test orders were evaluated using both classifiers.

| Order ID | Actual Class | Default P(1) | Default Prediction | Balanced P(1) | Balanced Prediction |
|---|---:|---:|---:|---:|---:|
| 100376 | 0 | 0.0194 | 0 | 0.1914 | 0 |
| 105045 | 0 | 0.2124 | 0 | 0.7695 | 1 |
| 105272 | 0 | 0.0114 | 0 | 0.1355 | 0 |
| 104708 | 0 | 0.0067 | 0 | 0.0904 | 0 |
| 101619 | 1 | 0.5374 | 1 | 0.9347 | 1 |

Predicted probabilities represent continuous model scores, whereas predicted classes represent discrete decisions produced using the classification threshold.

For order 105045, class weighting increased the predicted positive-class probability from 0.2124 to 0.7695, changing a correct negative prediction into a false positive.

The probabilities produced by the class-weighted model should not automatically be interpreted as calibrated cancellation probabilities because class weighting modifies the training objective.

### Interpretation

The default classifier achieved high accuracy and precision but detected only 13 of the 157 cancelled test orders.

Class weighting increased recall from 0.0828 to 0.7325, reducing false negatives from 144 to 42.

However, false positives increased from 7 to 588, substantially reducing precision.

F1-score increased from 0.1469 to 0.2674, reflecting the change in the precision-recall trade-off.

The two classifiers achieved similar ROC-AUC and average precision values. Class weighting substantially changed classification behaviour at the default threshold without a corresponding large improvement in ranking performance.

Both classifiers achieved average precision substantially above the no-skill baseline of 0.0656.

### Validation

- Both classifiers used the same train/test split.
- Prohibited post-outcome features were excluded.
- Shared restaurant frequency encoding was fitted using training data only.
- Both classifiers trained successfully without reported convergence warnings.
- Manual precision, recall and F1 assertions passed.
- Confusion matrix totals matched the test dataset size.
- Predicted probabilities were within the valid probability range.
- Predicted classes matched the default threshold decision rule.
- Five-order probability and class comparisons were produced.
- No hyperparameter or threshold selection was performed using test results.

### Conclusion

Default Logistic Regression provides a useful classification baseline but has insufficient cancellation recall at the default threshold.

Balanced Logistic Regression substantially improves cancellation detection at the expense of additional false positives.

Neither classifier is selected as the final production model at this stage. Subsequent experiments will evaluate resampling, tree-based classifiers and business-cost-based threshold selection using training-set validation procedures.

## Task 12 — Cross-validation and Imbalance Handling

### Objective

Compare five classification approaches for cancellation risk prediction using identical stratified cross-validation folds and leakage-safe preprocessing.

### Experimental Configuration

- Dataset: data/train.csv
- Training observations: 9568
- Positive observations: 626
- Negative observations: 8942
- Cross-validation: StratifiedKFold
- Number of folds: 5
- Shuffle: True
- Random state: 42
- Classification threshold: 0.5
- Model selection criterion: highest mean cross-validated average precision
- Number of model fits: 25

Average precision (AP) is used as the precision-recall performance summary throughout this experiment. It is distinguished from trapezoidal integration of the precision-recall curve.

The held-out test dataset was not accessed during this experiment.

### Compared Approaches

| Model | Imbalance Handling |
|---|---|
| Default Logistic Regression | No explicit imbalance handling |
| Balanced Logistic Regression | Inverse-frequency class weighting |
| SMOTE Logistic Regression | Synthetic minority oversampling |
| Balanced Random Forest | Inverse-frequency class weighting |
| Weighted XGBoost | Fold-specific scale_pos_weight |

All classifiers used the shared RestaurantFrequencyTransformer and preprocessing architecture.

### Leakage Prevention

Each classifier independently fitted its feature engineering and preprocessing steps using only the training partition of the current fold.

The SMOTE classifier used an imbalanced-learn Pipeline with the following sequence:

1. Restaurant frequency feature engineering.
2. Numerical and categorical preprocessing.
3. SMOTE.
4. Logistic Regression.

Resampling was performed exclusively within the training partition of each fold. Validation observations were neither resampled nor used to fit preprocessing statistics.

For the first fold:

| Class | Before SMOTE | After SMOTE |
|---|---:|---:|
| Negative class | 7153 | 7153 |
| Positive class | 501 | 7153 |
| Total | 7654 | 14306 |

A total of 6652 synthetic training observations were generated. The validation partition remained unchanged at 1914 observations.

XGBoost's scale_pos_weight was calculated independently within each training fold as the ratio of negative to positive observations.

The first-fold scale_pos_weight was 14.27744510978044.

### Fold-Level Average Precision

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.3105 | 0.2863 | 0.2394 | 0.2670 | 0.2127 |
| Balanced Logistic Regression | 0.2742 | 0.2871 | 0.2235 | 0.2649 | 0.2128 |
| SMOTE Logistic Regression | 0.2799 | 0.2788 | 0.2250 | 0.2630 | 0.2096 |
| Balanced Random Forest | 0.2678 | 0.2394 | 0.1908 | 0.2205 | 0.2266 |
| Weighted XGBoost | 0.1802 | 0.1946 | 0.1456 | 0.1740 | 0.1606 |

### Cross-validation Results

| Model | Mean Precision | Mean Recall | Mean F1 | Mean AP | AP Std | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.4798 | 0.0463 | 0.0840 | 0.2632 | 0.0344 | 0.7793 |
| Balanced Logistic Regression | 0.1530 | 0.6806 | 0.2498 | 0.2525 | 0.0291 | 0.7769 |
| SMOTE Logistic Regression | 0.1557 | 0.6902 | 0.2539 | 0.2513 | 0.0288 | 0.7753 |
| Balanced Random Forest | 0.4247 | 0.1150 | 0.1803 | 0.2290 | 0.0251 | 0.7551 |
| Weighted XGBoost | 0.2533 | 0.1821 | 0.2116 | 0.1710 | 0.0168 | 0.7060 |

The reported AP standard deviations use ddof=0.

### Model Selection and Near-Tie Analysis

Default Logistic Regression achieved the highest mean cross-validated average precision of 0.2632.

The runner-up was Balanced Logistic Regression, with mean AP of 0.2525.

The absolute difference between the two leading approaches was 0.0107, which is smaller than the leading model's fold standard deviation of 0.0344.

Consequently, the two leading approaches constitute a near-tie under the specified comparison criterion.

Default Logistic Regression is selected for subsequent analysis because it achieves the highest mean cross-validated AP. However, the observed difference does not establish a decisive performance advantage.

The near-tie assessment is descriptive and is not a formal statistical significance test.

### Interpretation

Default Logistic Regression achieved the highest mean AP and ROC-AUC despite having low recall at the default classification threshold.

Balanced Logistic Regression and SMOTE Logistic Regression substantially improved recall and F1-score, but neither improved mean AP over the default classifier.

This indicates that imbalance handling primarily improved classification behaviour at the default threshold rather than improving the overall ranking of cancellation risk.

SMOTE Logistic Regression achieved the highest mean recall of 0.6902 and mean F1-score of 0.2539.

The evaluated Random Forest and XGBoost configurations achieved lower mean AP than the logistic regression approaches. These findings apply to the tested configurations and do not establish that tree-based models are inherently inferior for cancellation prediction.

The selected classifier's low default-threshold recall motivates subsequent business-cost-based threshold optimisation.

### Out-of-Fold Predictions

Out-of-fold positive-class probabilities were generated for all five classifiers.

Each classifier produced exactly 9568 out-of-fold predictions, corresponding to the complete training dataset.

Every observation received a prediction from a model that was not fitted on that observation.

These predictions can be regenerated using the reproducible cross-validation procedure for subsequent threshold selection.

### Limitations

SMOTE was applied after numerical and categorical preprocessing. Consequently, synthetic observations may contain fractional values in one-hot encoded categorical features and may not correspond to physically realistic orders.

The five-fold performance estimates are based on one stratified random partitioning configuration.

The comparison used fixed model configurations rather than exhaustive hyperparameter optimisation.

Class-weighted and oversampled classifier probabilities are not assumed to be calibrated cancellation probabilities.

### Validation

- All five classifiers used identical stratified folds.
- Training and validation indices did not overlap.
- Both target classes were represented in every fold.
- All 25 model fits completed successfully.
- Fold-specific restaurant frequency assertions passed.
- SMOTE sampling assertions passed.
- XGBoost fold-specific class weight assertions passed.
- Every training observation received exactly one out-of-fold prediction per classifier.
- All out-of-fold predictions were finite and complete.
- All cross-validation assertions passed.
- No test-set results were used for model selection.

### Conclusion

Default Logistic Regression achieved the highest mean cross-validated average precision and is selected as the Task 12 classifier.

The three logistic regression approaches achieved relatively similar ranking performance, while class weighting and SMOTE substantially improved recall at the default threshold.

Subsequent experiments will investigate interpretable decision trees and business-cost-based threshold optimisation before finalising the cancellation-risk pipeline.

## Task 13 — Interpretable Decision Trees and Pruning

### Objective

Investigate decision tree overfitting, evaluate the effect of pruning on generalisation, independently verify root-node Gini impurity and extract interpretable decision rules.

### Experimental Configuration

Both decision trees used the Gini impurity criterion, random_state=42, no class weighting and the shared leakage-safe feature engineering and preprocessing pipeline.

The unrestricted tree used the default maximum depth and minimum leaf size.

The pruned tree used pre-pruning through max_depth and min_samples_leaf.

Pruning parameters were selected using five-fold stratified cross-validation on the training dataset. The held-out test dataset was accessed only after parameter selection.

### Hyperparameter Search

The search evaluated:

- max_depth: [2, 3, 4, 5, 6, 8]
- min_samples_leaf: [10, 25, 50]
- Total configurations: 18
- Cross-validation folds: 5
- Total cross-validation fits: 90
- Selection metric: average precision

| Maximum Depth | Minimum Samples per Leaf | Mean Training AP | Mean Validation AP | Validation AP Std |
|---:|---:|---:|---:|---:|
| 5 | 25 | 0.2801 | 0.1931 | 0.0261 |
| 4 | 25 | 0.2426 | 0.1905 | 0.0260 |
| 6 | 25 | 0.3095 | 0.1877 | 0.0207 |
| 6 | 50 | 0.2693 | 0.1873 | 0.0276 |
| 4 | 50 | 0.2324 | 0.1871 | 0.0255 |
| 5 | 50 | 0.2559 | 0.1863 | 0.0237 |
| 4 | 10 | 0.2469 | 0.1852 | 0.0262 |
| 5 | 10 | 0.3011 | 0.1845 | 0.0236 |
| 8 | 50 | 0.2831 | 0.1843 | 0.0324 |
| 8 | 25 | 0.3416 | 0.1820 | 0.0218 |
| 3 | 25 | 0.1995 | 0.1812 | 0.0216 |
| 3 | 50 | 0.1973 | 0.1773 | 0.0195 |
| 6 | 10 | 0.3556 | 0.1749 | 0.0162 |
| 3 | 10 | 0.1992 | 0.1747 | 0.0233 |
| 8 | 10 | 0.4349 | 0.1729 | 0.0190 |
| 2 | 50 | 0.1541 | 0.1508 | 0.0176 |
| 2 | 25 | 0.1541 | 0.1508 | 0.0176 |
| 2 | 10 | 0.1541 | 0.1508 | 0.0176 |

The selected configuration was max_depth=5 and min_samples_leaf=25, achieving mean cross-validated AP of 0.1931.

The selected configuration was refitted on the complete training dataset.

### Tree Performance Comparison

| Metric | Unrestricted Tree | Pruned Tree |
|---|---:|---:|
| Depth | 28 | 5 |
| Number of leaves | 754 | 27 |
| Number of nodes | 1507 | 53 |
| Training AP | 1.0000 | 0.2718 |
| Test AP | 0.0988 | 0.2067 |
| Train-test AP gap | 0.9012 | 0.0651 |

The measured changes after pruning were:

- Train-test AP gap reduction: 0.8362
- Test AP improvement: 0.1080
- Node count reduction: 96.48%

Changes were calculated using unrounded metric values before presentation.

### Overfitting Analysis

The unrestricted decision tree achieved perfect training average precision but poor test average precision, indicating substantial overfitting.

Pre-pruning reduced model complexity and improved test average precision despite reducing training performance.

The pruned model achieved more than twice the unrestricted model's test AP while reducing the number of tree nodes from 1507 to 53.

This demonstrates the practical bias-variance trade-off associated with controlling decision tree complexity.

### Manual Root Gini Impurity Verification

The root node contained 9568 training observations:

- Negative class: 8942
- Positive class: 626

The manually calculated Gini impurity was:

Gini = 1 - [(8942 / 9568)^2 + (626 / 9568)^2]

Manual Gini impurity: 0.122291609574

Library root Gini impurity: 0.122291609574

Absolute difference: 1.110223024625e-16

Required numerical tolerance: 1e-9

The manual root Gini impurity assertion passed for both decision trees.

Both trees have the same root impurity because they use the same unweighted training observations.

### Pruned Decision Tree Rules

The decision rules were extracted using sklearn.tree.export_text with the transformed feature names, max_depth=3, decimals=3 and show_weights=True.

The exported text displays at most four levels of splitting. Deeper branches are explicitly truncated.

The complete exported rule text is included in the accompanying rule artefact.

```text
|--- numeric__distance_rider_interaction <= 17.650
|   |--- categorical__payment_mode_cod <= 0.500
|   |   |--- numeric__order_value_inr <= 1095.500
|   |   |   |--- categorical__weather_heavy_rain <= 0.500
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- categorical__weather_heavy_rain >  0.500
|   |   |   |   |--- truncated branch of depth 2
|   |   |--- numeric__order_value_inr >  1095.500
|   |   |   |--- categorical__weather_heavy_rain <= 0.500
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- categorical__weather_heavy_rain >  0.500
|   |   |   |   |--- truncated branch of depth 2
|   |--- categorical__payment_mode_cod >  0.500
|   |   |--- numeric__order_value_inr <= 844.500
|   |   |   |--- numeric__rider_load <= 4.500
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__rider_load >  4.500
|   |   |   |   |--- weights: [21.000, 7.000] class: 0
|   |   |--- numeric__order_value_inr >  844.500
|   |   |   |--- numeric__rider_load <= 3.500
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__rider_load >  3.500
|   |   |   |   |--- truncated branch of depth 2
|--- numeric__distance_rider_interaction >  17.650
|   |--- categorical__payment_mode_cod <= 0.500
|   |   |--- numeric__distance_rider_interaction <= 26.890
|   |   |   |--- numeric__order_value_inr <= 1368.000
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__order_value_inr >  1368.000
|   |   |   |   |--- truncated branch of depth 2
|   |   |--- numeric__distance_rider_interaction >  26.890
|   |   |   |--- numeric__order_value_inr <= 873.000
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__order_value_inr >  873.000
|   |   |   |   |--- truncated branch of depth 2
|   |--- categorical__payment_mode_cod >  0.500
|   |   |--- categorical__city_Mumbai <= 0.500
|   |   |   |--- numeric__prep_time_min <= 22.900
|   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- numeric__prep_time_min >  22.900
|   |   |   |   |--- weights: [34.000, 3.000] class: 0
|   |   |--- categorical__city_Mumbai >  0.500
|   |   |   |--- weights: [18.000, 27.000] class: 1
```

### Rule Interpretation

The root split uses distance_rider_interaction with a threshold of 17.650.

Subsequent splits include cash-on-delivery payment mode, order value, heavy rain, rider load, preparation time and city.

One observed terminal rule identifies orders satisfying:

- distance_rider_interaction > 17.650
- payment_mode_cod > 0.500
- city_Mumbai > 0.500

This leaf contains 18 negative observations and 27 positive observations.

Its estimated positive-class probability is 27 / 45 = 0.60.

This represents a learned association in the synthetic dataset and should not be interpreted as a causal conclusion about real-world cancellation behaviour.

### Model Selection

The pruned decision tree's best mean cross-validated AP was 0.1931.

Default Logistic Regression, selected in Task 12, achieved mean cross-validated AP of 0.2632.

Consequently, Default Logistic Regression remains the selected cancellation classifier for subsequent threshold optimisation.

Test performance was not used to select between these classifiers.

### Validation

- Both decision trees fitted successfully.
- Pruning parameters were selected using training cross-validation.
- Shared preprocessing was retained.
- Training-only restaurant frequency assertions passed.
- Training and test average precision were reported.
- Root Gini impurity assertions passed for both trees.
- Transformed feature names matched the fitted tree input dimensions.
- Pruned decision rules were successfully extracted.
- The tree rule display was restricted to four split levels.

### Conclusion

Pre-pruning substantially reduced decision tree complexity and overfitting while improving test average precision.

The pruned tree provides interpretable decision rules but does not outperform the selected logistic regression classifier under the training cross-validation AP criterion.

Default Logistic Regression will therefore be retained for business-cost-based threshold optimisation in Task 14.

## Task 14 — Business-Cost-Based Threshold Optimisation

### Objective

Determine a classification threshold that minimises the expected business cost of cancellation-risk prediction rather than relying on the default probability threshold of 0.5.

### Business Cost Assumptions

| Classification Outcome | Cost per Order (INR) |
|---|---:|
| False negative | 120 |
| False positive | 15 |
| True positive | 0 |
| True negative | 0 |

The total business cost is calculated as:

Total cost = 120 × FN + 15 × FP

The normalised cost is calculated as:

Cost per 1000 orders = Total cost / Number of orders × 1000

A missed cancellation incurs eight times the cost of an unnecessary confirmation call.

### Threshold Selection Methodology

Default Logistic Regression was retained as the selected classifier from Task 12.

Out-of-fold positive-class probabilities were generated using five-fold stratified cross-validation with shuffle=True and random_state=42.

Feature engineering and preprocessing were fitted independently within each training fold.

Every training observation received exactly one out-of-fold prediction.

A total of 9568 out-of-fold probabilities were generated.

The threshold search evaluated 91 candidates from 0.05 to 0.95, inclusive, in increments of 0.01.

An order was classified as a potential cancellation when its predicted positive-class probability exceeded the classification threshold.

The threshold minimising total training OOF business cost was selected. A deterministic highest-threshold tie-breaking rule was implemented but was not required because the minimum-cost candidate was unique.

The held-out test dataset was not accessed during threshold selection.

### Training OOF Results

| Metric | Default Threshold | Optimised Threshold |
|---|---:|---:|
| Threshold | 0.50 | 0.10 |
| True negatives | 8908 | 7532 |
| False positives | 34 | 1410 |
| False negatives | 597 | 277 |
| True positives | 29 | 349 |
| Precision | 0.4603 | 0.1984 |
| Recall | 0.0463 | 0.5575 |
| F1-score | 0.0842 | 0.2927 |
| Total cost (INR) | 72150 | 54390 |
| Cost per 1000 orders (INR) | 7540.7609 | 5684.5736 |

The unique minimum-cost threshold was 0.10.

The selected threshold reduced training OOF business cost by 24.62%, equivalent to INR 1856.19 per 1000 orders.

### Threshold Cost Curve

| Threshold | Precision | Recall | Cost per 1000 orders (INR) |
|---|---:|---:|---:|
| 0.05 | 0.1295 | 0.7668 | 6888.5870 |
| 0.10 | 0.1984 | 0.5575 | 5684.5736 |
| 0.15 | 0.2497 | 0.3978 | 5900.9197 |
| 0.20 | 0.3061 | 0.2987 | 6170.5686 |
| 0.25 | 0.3756 | 0.2316 | 6410.4306 |
| 0.30 | 0.4341 | 0.1789 | 6675.3763 |
| 0.40 | 0.4919 | 0.0974 | 7184.8871 |
| 0.41 | 0.5000 | 0.0927 | 7214.6739 |
| 0.50 | 0.4603 | 0.0463 | 7540.7609 |
| 0.60 | 0.5000 | 0.0192 | 7719.4816 |
| 0.75 | 0.5714 | 0.0064 | 7805.7065 |
| 0.95 | 0.0000 | 0.0000 | 7851.1706 |

The complete numerical threshold sweep is available in `partB_cancel_threshold_sweep.csv`.

### Fixed-Threshold Test Evaluation

After selecting and persisting the optimal threshold, the classifier was fitted on the complete training dataset.

The same test-set predicted probabilities were evaluated using the default threshold of 0.50 and the fixed selected threshold of 0.10.

No further threshold optimisation was performed using test results.

| Metric | Default Threshold | Optimised Threshold |
|---|---:|---:|
| Threshold | 0.50 | 0.10 |
| True negatives | 2228 | 1897 |
| False positives | 7 | 338 |
| False negatives | 144 | 65 |
| True positives | 13 | 92 |
| Precision | 0.6500 | 0.2140 |
| Recall | 0.0828 | 0.5860 |
| F1-score | 0.1469 | 0.3135 |
| Total cost (INR) | 17385 | 12870 |
| Cost per 1000 orders (INR) | 7267.9766 | 5380.4348 |

### Test Confusion Matrices

Rows represent actual classes and columns represent predicted classes, ordered as [0, 1].

Default threshold of 0.50:

    [[2228,   7],
     [ 144,  13]]

Optimised threshold of 0.10:

    [[1897, 338],
     [  65,  92]]

### Business Impact

The optimised threshold identified 79 additional actual cancellations while generating 331 additional false positives.

Avoided false-negative cost: 79 × 120 = INR 9480.

Additional false-positive cost: 331 × 15 = INR 4965.

Net test-set savings: INR 4515.

The resulting cost reduction was INR 1887.54 per 1000 test orders, equivalent to a relative reduction of 25.97%.

Recall improved from 8.28% to 58.60%, while precision decreased from 65.00% to 21.40%.

The reduction in precision is consistent with accepting more false alarms to reduce the higher cost associated with missed cancellations.

### Persisted Artefacts

- `models/cancel_threshold.json`: selected threshold, decision rule, business costs, cross-validation configuration and training data fingerprint.
- `reports/partB_cancel_threshold_sweep.csv`: complete 91-candidate OOF threshold sweep.
- `reports/partB_cancel_threshold_test.csv`: fixed-threshold test comparison.
- `scripts/plot_cancel_threshold.py`: optional local visualisation generator. The numerical threshold sweep is retained as the submitted text-based evidence.

### Limitations

The optimised threshold still misses 65 of the 157 actual test cancellations.

The optimised classifier flags 430 of the 2392 test orders, representing approximately 17.98% of all test orders.

Operational deployment would require sufficient confirmation-call capacity to process this volume.

The business cost improvement depends on the specified false-negative and false-positive cost assumptions. Different business costs may require a different operating threshold.

The model's predicted probabilities have not been independently established as perfectly calibrated cancellation probabilities.

The dataset is synthetic; the reported savings are experimental estimates under the assignment assumptions rather than observed real-world financial savings.

### Conclusion

The training-only threshold optimisation selected a probability threshold of 0.10.

Applying this fixed threshold to the held-out test dataset reduced business cost by 25.97% while substantially improving cancellation recall.

Default Logistic Regression with the selected threshold of 0.10 will be retained for the subsequent explanation and final pipeline tasks.

## Task 15 — SHAP Explainability

### Objective

Explain the cancellation-risk predictions produced by a fitted tree-based classifier using SHAP, identify globally important features and provide individual explanations for three representative test orders.

### Model Configuration

Weighted XGBoost was used for the required SHAP explanation experiment.

The final selected cancellation classifier remains Default Logistic Regression, with the operating threshold of 0.10 established in Task 14.

The XGBoost configuration was reused from Task 12 and fitted on the complete training dataset.

| Parameter | Value |
|---|---|
| Objective | binary:logistic |
| Evaluation metric | logloss |
| Tree method | hist |
| Random state | 42 |
| Number of parallel jobs | 1 |
| Training observations | 9568 |
| Negative observations | 8942 |
| Positive observations | 626 |
| Scale positive weight | 14.28434505 |

The positive-class weight was calculated using the complete training dataset:

scale_pos_weight = 8942 / 626

The shared leakage-safe feature engineering and preprocessing pipeline was retained.

### SHAP Methodology

SHAP version 0.51.0 was used with XGBoost version 3.2.0.

TreeExplainer was configured with:

- model_output="raw"
- feature_perturbation="tree_path_dependent"

The fitted feature engineering and preprocessing steps transformed the held-out test dataset into a numerical matrix containing 2392 observations and 36 features.

The transformed matrix was verified to produce the same predicted probabilities as the complete fitted pipeline.

SHAP values were computed for all 2392 test observations, resulting in 86112 individual feature contributions.

SHAP contributions explain the raw XGBoost log-odds margin, not direct changes in predicted probability.

### Explanatory Model Performance

| Metric | Weighted XGBoost |
|---|---:|
| Test average precision | 0.213934 |
| Test ROC-AUC | 0.723282 |

XGBoost was fitted specifically for the required explanation exercise and does not replace the logistic regression classifier selected through training cross-validation.

### Global SHAP Feature Importance

Global importance was calculated as the mean absolute SHAP contribution of each transformed feature across all test observations.

| Rank | Transformed Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | numeric__distance_rider_interaction | 0.752014 |
| 2 | numeric__order_value_inr | 0.726754 |
| 3 | numeric__distance_km | 0.583106 |
| 4 | categorical__payment_mode_cod | 0.491536 |
| 5 | numeric__prep_time_min | 0.432667 |

The distance-rider-load interaction was the most influential transformed feature according to mean absolute SHAP magnitude.

This is consistent with the pruned decision tree in Task 13, which selected the same interaction feature for its root split.

The complete ranking of all 36 transformed features is stored in `partB_cancel_shap_global.csv`.

Mean absolute SHAP importance measures contribution magnitude rather than direction or causality.

### Representative Order Selection

Three distinct test observations were selected using the fitted XGBoost model's predicted cancellation probabilities:

- Highest predicted risk: maximum observed probability.
- Near-median predicted risk: observed probability closest to the mathematical median.
- Lowest predicted risk: minimum observed probability.

Actual cancellation labels were not used to select the representative orders.

### Order 1 — Highest Predicted Risk

Order ID: 106784

Test row position: 2138

Actual cancelled: 1

Predicted cancellation probability: 0.9789382219

SHAP base value: -0.0299464930

| Rank | Feature | Transformed Feature Value | Signed SHAP Contribution |
|---:|---|---:|---:|
| 1 | numeric__distance_rider_interaction | 43.08 | +1.570857 |
| 2 | categorical__payment_mode_cod | 1.00 | +1.242594 |
| 3 | numeric__distance_km | 10.77 | +1.100343 |

Sum of all 36 SHAP contributions: 3.8689546592

Reconstructed raw margin: 3.8390081662

Actual model raw margin: 3.8390088081

Absolute additivity error: 6.419140845537e-07

Numerical additivity assertion: Passed.

**Operations manager explanation:**

This order has a very high predicted cancellation risk. The combination of delivery distance and rider workload is its largest risk contributor, followed by cash-on-delivery payment and delivery distance itself. The order could be prioritised for proactive confirmation and delivery monitoring. The observed order was cancelled.

### Order 2 — Near-Median Predicted Risk

Order ID: 101809

Test row position: 766

Actual cancelled: 1

Predicted cancellation probability: 0.0256511550

SHAP base value: -0.0299464930

| Rank | Feature | Transformed Feature Value | Signed SHAP Contribution |
|---:|---|---:|---:|
| 1 | numeric__distance_rider_interaction | 9.14 | -0.916340 |
| 2 | numeric__avg_prep_min | 24.40 | -0.790575 |
| 3 | categorical__payment_mode_cod | 0.00 | -0.622221 |

Sum of all 36 SHAP contributions: -3.6072347723

Reconstructed raw margin: -3.6371812653

Actual model raw margin: -3.6371808052

Absolute additivity error: 4.600733518600e-07

Numerical additivity assertion: Passed.

**Operations manager explanation:**

The model assigned this order a relatively low cancellation risk because the distance-workload interaction, the restaurant's average preparation time and the absence of cash-on-delivery payment lowered its risk score. Nevertheless, the order was cancelled. This demonstrates that apparently favourable operational conditions do not guarantee successful delivery and that the model can miss cancellations.

### Order 3 — Lowest Predicted Risk

Order ID: 103010

Test row position: 2051

Actual cancelled: 0

Predicted cancellation probability: 0.0000304740

SHAP base value: -0.0299464930

| Rank | Feature | Transformed Feature Value | Signed SHAP Contribution |
|---:|---|---:|---:|
| 1 | numeric__distance_rider_interaction | 0.00 | -2.881233 |
| 2 | numeric__order_value_inr | 184.00 | -2.438398 |
| 3 | numeric__prep_time_min | 14.30 | -1.149170 |

Sum of all 36 SHAP contributions: -10.3686632379

Reconstructed raw margin: -10.3986097309

Actual model raw margin: -10.3986063004

Absolute additivity error: 3.430526703596e-06

Numerical additivity assertion: Passed.

**Operations manager explanation:**

The model assigned this order an extremely low cancellation-risk score. Its zero distance-workload interaction value, relatively small order value of INR 184 and preparation time of 14.3 minutes were the strongest factors reducing its risk score. The order could receive lower monitoring priority under this explanatory model while still remaining subject to normal operational checks. The observed order was not cancelled.

### Full Test Dataset Additivity Verification

The SHAP base value and all signed feature contributions were summed independently and compared with the XGBoost raw margin for every test observation.

| Metric | Result |
|---|---:|
| Observations verified | 2392 |
| Features per observation | 36 |
| Required absolute error tolerance | 1e-4 |
| Mean absolute additivity error | 7.005094274696e-07 |
| Maximum absolute additivity error | 5.421694368124e-06 |

All test observations satisfied the required numerical tolerance.

The sigmoid transformation of the raw model margins was also verified against the corresponding predicted cancellation probabilities.

The saved individual contribution artefact was independently loaded and used to reconstruct all three representative raw margins.

### Persisted Artefacts

- `reports/partB_cancel_shap_global.csv`: global importance ranking of all 36 transformed features.
- `reports/partB_cancel_shap_orders.csv`: three representative order summaries, base values, predicted probabilities, raw margins and additivity errors.
- `reports/partB_cancel_shap_contributions.csv`: all 108 signed feature contributions for the three representative orders.

### Limitations

SHAP explains the fitted XGBoost model's predictions rather than establishing causal relationships between operational features and cancellations.

Correlated features and engineered interaction variables may share or redistribute explanatory contributions.

The weighted XGBoost probability scores have not been independently established as calibrated cancellation probabilities.

The near-median-risk order was cancelled despite receiving a low predicted cancellation score, demonstrating a limitation of the fitted explanatory model.

These SHAP explanations are specific to XGBoost and must not be interpreted as explanations of the final logistic regression classifier.

The business-cost-optimal threshold of 0.10 was selected for logistic regression and is not automatically applicable to XGBoost.

### Conclusion

TreeExplainer successfully generated global and individual explanations for the fitted weighted XGBoost model.

The distance-rider-load interaction was the most influential transformed feature according to mean absolute SHAP importance.

All three representative order explanations and all 2392 test observations satisfied the required numerical additivity tolerance.

The final cancellation classifier remains Default Logistic Regression with the fixed operating threshold of 0.10.

## Task 16 — Final Fitted Classification Pipeline

### Objective

Persist the selected cancellation-risk classifier together with its fitted feature engineering and preprocessing pipeline for reproducible inference.

### Final Model Selection

Default Logistic Regression was selected in Task 12 based on the highest mean training cross-validation average precision.

The operating threshold of 0.10 was selected independently in Task 14 by minimising business cost using training out-of-fold predictions.

Neither decision was changed based on held-out test performance.

| Configuration | Selected Value |
|---|---|
| Classifier | Default Logistic Regression |
| Class weighting | None |
| Oversampling | None |
| Training observations | 9568 |
| Transformed features | 31 |
| Decision threshold | 0.10 |
| Decision rule | Probability > threshold |

### Pipeline Architecture

The final fitted scikit-learn pipeline contains three sequential steps:

1. Feature engineering: `RestaurantFrequencyTransformer`, which applies `build_features` using training-fitted restaurant frequency statistics.
2. Preprocessing: fitted numerical imputation, scaling, categorical imputation and one-hot encoding.
3. Classification: fitted Default Logistic Regression.

The target column and prohibited post-outcome features are excluded from the classifier inputs.

The final pipeline was fitted on the complete training dataset.

### Model Serialisation

The fitted pipeline was saved using Joblib with compression level 3.

| Property | Value |
|---|---|
| Model path | `models/cancel_pipeline.joblib` |
| Threshold configuration | `models/cancel_threshold.json` |
| Model size | 3578 bytes |
| Model size in MB | 0.003578 |
| Maximum permitted size | 25 MB |
| Size requirement | Passed |

Model SHA-256 fingerprint:

`cedf7ca40494a880c2658573137ef86a20d205ef6be87dbf5ad3e069f1849991`

The threshold configuration remains separate from the fitted classifier, allowing the selected operating threshold to be loaded explicitly during inference.

### Reload Verification

The original fitted model and its reloaded Joblib artefact were evaluated on all 2392 held-out test observations.

The maximum absolute difference between their predicted cancellation probabilities was 0.0.

All threshold-based classifications were identical.

An independent Python process subsequently loaded the persisted pipeline and threshold configuration without accessing the original in-memory fitted model.

All 2392 saved probabilities and classifications were reproduced successfully.

### Final Test Performance

| Metric | Result |
|---|---:|
| Test observations | 2392 |
| Actual cancellations | 157 |
| Decision threshold | 0.10 |
| Average precision | 0.33362527 |
| ROC-AUC | 0.80532923 |
| Precision | 0.21395349 |
| Recall | 0.58598726 |
| F1-score | 0.31345826 |
| True negatives | 1897 |
| False positives | 338 |
| False negatives | 65 |
| True positives | 92 |
| Flagged orders | 430 |
| Total business cost (INR) | 12870 |
| Business cost per 1000 orders (INR) | 5380.4348 |
| Business cost reduction | 25.97% |

The final persisted classifier reproduced the fixed-threshold confusion matrix, classification metrics and business cost established in Task 14.

### Example Predictions

| Order ID | Actual Cancelled | Cancellation Probability | Predicted Cancelled |
|---|---:|---:|---:|
| 100376 | 0 | 0.019422 | 0 |
| 105045 | 0 | 0.212422 | 1 |
| 105272 | 0 | 0.011432 | 0 |
| 104708 | 0 | 0.006650 | 0 |
| 101619 | 1 | 0.537412 | 1 |

All test predictions are stored in `reports/partB_cancel_final_predictions.csv`.

### Inference Requirements

The saved model requires the compatible pinned Python dependencies and the project's custom feature-engineering implementation.

Inference inputs must conform to the expected leakage-safe order schema.

The repository's required feature-engineering resources must remain available.

The cancellation probability is obtained from the positive-class output of `predict_proba`.

The final cancellation-risk flag is determined using the separately persisted threshold configuration.
The feature-engineering function reads `data/restaurants.csv` at inference time to retrieve restaurant-level metadata.

Consequently, the serialised pipeline is not a standalone binary artefact. Inference requires the repository's custom source modules, the restaurant metadata CSV and the compatible pinned dependencies.

Restaurant frequency statistics, imputation statistics, scaling parameters, categorical encodings and logistic regression parameters are retained within the fitted pipeline.

Changes to the restaurant metadata may affect predictions. The original repository version of `data/restaurants.csv` should therefore be retained for reproducibility.

### Limitations

The final classifier still misses 65 of the 157 actual test cancellations.

The selected threshold generates 338 false-positive flags on the held-out test dataset.

The model was developed and evaluated using synthetic data.

The reported financial improvements are experimental estimates under the specified business cost assumptions, not observed production savings.

The Joblib artefact is intended to be loaded in the compatible project environment. Only trusted model artefacts should be deserialised.

### Conclusion

The selected logistic regression classifier and its fitted preprocessing pipeline were successfully persisted in `models/cancel_pipeline.joblib`.

The artefact satisfies the required model size limit and reproduces all held-out test predictions after serialisation and independent reloading.

The selected threshold of 0.10 remains stored in `models/cancel_threshold.json`.

All Task 16 modelling and serialisation requirements have been satisfied.
