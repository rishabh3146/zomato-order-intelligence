# Part C - Customer Intelligence

## C1 - Customer Segmentation

Customer segmentation uses all 1,800 customers and four standardised behavioural features: monthly_orders, avg_order_value_inr, promo_share and late_night_share.

K-Means was evaluated for K=2 through K=7 using n_init=10 and random_state=42.

### Reproduction

```bash
python -m scripts.partC_segmentation
```

### WCSS and Dunn Index

| k | wcss | dunn_index |
| --- | --- | --- |
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

The Dunn index was calculated directly from Euclidean pairwise distances as the minimum inter-cluster separation divided by the maximum intra-cluster diameter.

### Selected K = 3

WCSS decreases by 74.89% from K=2 to K=3, with substantially smaller improvements for larger K. The Dunn index also reaches its maximum at K=3 (0.334182). Both metrics therefore support selecting three customer segments.

## C2 - Segment Profiles and PCA

### Customer Segment Profiles

| cluster | customer_count | monthly_orders | avg_order_value_inr | promo_share | late_night_share | segment_name | business_action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 338 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Premium night-time customers | Increase late-night availability of premium restaurants. |
| 1 | 842 | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Occasional budget customers | Test affordable meal bundles to increase repeat ordering. |
| 2 | 620 | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Frequent promotion-oriented customers | Introduce targeted loyalty rewards based on repeat-order milestones. |

All feature means are reported in their original units. Promotional and late-night shares are expressed as proportions.

Business names describe observed purchasing behaviour rather than inferred demographic or income characteristics.

### PCA Explained Variance

| component | explained_variance_ratio | cumulative_variance |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

Explained variance ratio sum: 1.000000000000

Components required to retain at least 95% variance: 3.

### Projected Cluster Centroids

| cluster | PC1 | PC2 |
| --- | --- | --- |
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

PCA was fitted on all four standardised customer features. The fitted transformation was subsequently applied to the K-Means centroids, retaining their first two coordinates.

### PCA Limitation

PCA preserves directions of maximum variance rather than explicitly maximising cluster separation, so behaviourally important information may be lost during dimensionality reduction. For this dataset, the first two components retain only 93.87% of the total variance, below the 95% threshold, so the two-dimensional projection does not fully represent customer behaviour.

### Validation

All segmentation and PCA validation checks passed, including the exact Dunn index unit test, customer membership counts, and the explained variance sum within 1e-6.

## C3 - Anomaly Detection

### Dataset and Preprocessing

The cleaned training and test datasets were combined into 11,960 unique orders. All 120 injected anomalies were retained after Part A cleaning.

Missing numerical features were imputed using medians calculated across the combined dataset.

| feature | median |
| --- | --- |
| items | 4.000000 |
| order_value_inr | 710.000000 |
| distance_km | 3.550000 |
| prep_time_min | 18.200000 |
| rider_load | 2.000000 |

### Reproduction

```bash
python -m scripts.partC_anomaly
```

### Detection Methods

- Z-score: absolute population Z-score greater than 3, applied to order_value_inr.
- IQR: order_value_inr outside the 1.5 IQR fences.
- Isolation Forest: items, order_value_inr, distance_km, prep_time_min and rider_load; contamination=0.01 and random_state=42.

### Statistical Detection Thresholds

- Mean order value: 1019.227759
- Population standard deviation: 2721.371324
- Q1: 405.000000
- Q3: 1064.000000
- IQR: 659.000000

| method | lower_threshold | upper_threshold |
| --- | --- | --- |
| Z-score | -7144.886212 | 9183.341730 |
| IQR | -583.500000 | 2052.500000 |

### Detection Performance

| method | flagged_count | true_positives | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| Z-score | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

Ground-truth labels from anomaly_truth.csv were matched using order_id and used exclusively for evaluation, not detector fitting.

Z-score identifies every injected anomaly without false positives. IQR identifies every injected anomaly but produces 36 false positives. Isolation Forest produces three false positives and three false negatives.

## C4 - Contamination Sensitivity and Limitations

### Isolation Forest Contamination Sensitivity

| contamination | flagged_count | true_positives | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| 0.005000 | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.010000 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
| 0.020000 | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

The best tested contamination is 0.010, achieving F1=0.975000.

At contamination 0.005, precision is perfect but half of the injected anomalies are missed. At contamination 0.020, recall is perfect but half of the flagged orders are false positives. Contamination 0.010 provides the best balance.

### Deployment Recommendation

Deploy Z-score for the extreme order-value anomalies represented in this dataset: it achieved precision, recall and F1 of 1.000, outperforming IQR (F1=0.869565) and the best Isolation Forest configuration (F1=0.975). Z-score can fail under strong skewness because extreme values distort the mean and inflate the standard deviation, potentially masking less extreme anomalies. Part A reported order-value skewness of 10.577801, confirming strong positive skewness. Nevertheless, the injected anomalies are sufficiently extreme that masking did not prevent their detection. These results are specific to synthetic data; production deployment requires independent validation and monitoring. Isolation Forest remains useful for investigating multivariate anomalies.

Recommendation word count: 98.

### Validation

All anomaly evaluation and contamination sensitivity checks passed. The contamination 0.010 results exactly reproduce the original Isolation Forest evaluation.

## C5 - Restaurant Recommendation

### Interaction Dataset and Sparsity

| metric | value |
| --- | --- |
| Users | 2996 |
| Rated restaurants | 80 |
| Possible ratings | 239680 |
| Observed ratings | 19694 |
| Missing ratings | 219986 |
| Training ratings | 15755 |
| Held-out ratings | 3939 |

Rating matrix sparsity: 91.783211%.

Sparsity is calculated as one minus the ratio of observed ratings to all possible user-item ratings. Only restaurants represented in the interaction dataset are included.

### Reproduction

```bash
python -m scripts.partC_recommender
```

### Training and Evaluation Protocol

An 80/20 random rating-level split was created using random_state=42. Training and test rating pairs are disjoint. User means, global mean and restaurant similarities were calculated exclusively from training ratings.

### Item-Based Collaborative Filtering

Observed ratings were centred by subtracting each user's mean rating. Missing centred ratings were represented by zero. Cosine similarity was calculated between restaurant columns of the resulting matrix.

For each target restaurant, eligible neighbours are restaurants already rated by the user with strictly positive cosine similarity. At most 10 neighbours are selected in descending similarity order, with smaller restaurant IDs resolving equal similarities.

The predicted rating is the user's mean plus the similarity-weighted sum of centred neighbour ratings divided by the sum of absolute neighbour similarities.

If no positively similar rated neighbours exist, the user's training mean is returned. Users without training ratings receive the global training mean.

### Held-Out RMSE Evaluation

| model | rmse |
| --- | --- |
| Global mean baseline | 1.175105 |
| Item-based collaborative filtering | 1.005450 |

Relative RMSE improvement over the global mean baseline: 14.437399%.

### Prediction Method Breakdown

| prediction_method | count | percentage |
| --- | --- | --- |
| Weighted prediction | 3356 | 85.199289 |
| User mean fallback | 573 | 14.546839 |
| Global mean fallback | 10 | 0.253872 |

The item-based recommender outperforms the global-mean baseline by incorporating individual rating behaviour and restaurant similarities. Despite substantial matrix sparsity, most held-out ratings have eligible neighbours. The remaining predictions rely on fallback rules because of limited user history or unavailable positive similarities.

The comparison establishes improvement over the global baseline but does not isolate the individual contribution of mean centring and item similarity.

### Final Restaurant Recommendations

After held-out evaluation, the recommender was refitted using all observed ratings. Previously rated restaurants were excluded. Predicted ratings were rounded to six decimal places before ranking in descending order, with smaller restaurant IDs resolving ties.

| user_id | rank | restaurant_id | predicted_rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

All three ordered recommendation lists match the assignment reference restaurant IDs.

### Validation and Limitations

All rating split, mean-centring, similarity, prediction, fallback and recommendation validation checks passed.

The evaluation uses synthetic rating data. High sparsity and cold-start users limit personalisation. Restaurants without observed ratings are outside the collaborative filtering candidate set. Held-out RMSE measures rating prediction error rather than direct top-five ranking quality.
