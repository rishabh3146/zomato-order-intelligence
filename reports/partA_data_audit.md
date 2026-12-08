# Part A - Data Foundation and Statistical Audit

## Project Overview

Zomato Order Intelligence Platform

This report documents data cleaning, validation, preprocessing, exploratory analysis and statistical hypothesis testing performed on the supplied synthetic order dataset.

## Reproduction

Run the following command from the repository root:

```bash
python -m scripts.partA_clean_and_audit
```

## A1 - Repository and Data Dictionary

The repository structure, dataset descriptions and order data dictionary are documented in [README.md](../README.md).

## Data Leakage Prevention

The cleaned dataset was split before calculating outlier thresholds, imputation parameters and exploratory statistics. IQR fences and imputation parameters were derived exclusively from training data and applied unchanged to the test split. All exploratory statistics and hypothesis tests used the imputed training dataset only. Raw-data quality checks were conducted separately.

## A2 - Data Cleaning

Exact duplicates were removed, city and weather strings were standardised, timestamps and currency values were converted, and impossible orders were removed.

| stage | rows | missing_cells |
| --- | --- | --- |
| Raw dataset | 12400 | 1245 |
| Duplicate removal | 12000 | 1200 |
| String standardisation | 12000 | 1440 |
| Data type conversion | 12000 | 1440 |
| Impossible values removal | 11960 | 1437 |

Raw orders: 12400

Cleaned orders: 11960

Total removed rows: 440

Missing-cell counts initially increase after string standardisation because literal weather NA values are converted into genuine missing values.

## A3 - Data Validation

All validation assertions passed:

- No exact duplicate rows.
- All five expected cities are present, with no unexpected city names.
- All item counts are at least one.
- All non-missing distances are positive.
- All timestamps were parsed successfully.
- All timestamps fall within January-April 2026.
- Order value has a numeric data type.

## A4 - Train/Test Split and Preprocessing

An 80/20 stratified split was performed using random_state=42 and cancelled as the stratification variable. No order IDs overlap between the splits.

Cleaned dataset cancellation rate: 6.5468%

| metric | training | testing |
| --- | --- | --- |
| Rows | 9568.000000 | 2392.000000 |
| Cancellation rate (%) | 6.542642 | 6.563545 |
| Outlier count | 124.000000 | 30.000000 |
| Outlier percentage | 1.295987 | 1.254181 |
| Missing cells before imputation | 1148.000000 | 289.000000 |
| Missing cells after imputation | 0.000000 | 0.000000 |

### IQR Outlier Detection

- Q1: 404.00
- Q3: 1066.00
- IQR: 662.00
- Lower fence: -589.00
- Upper fence: 2059.00

Both IQR fences were calculated using training data only and applied unchanged to the test data. Outliers were flagged rather than removed.

### Missing Value Imputation

| feature | strategy | fill_value |
| --- | --- | --- |
| distance_km | Training median | 3.560000 |
| prep_time_min | Training median | 18.200000 |
| rider_load | Training median | 2.000000 |
| weather | Training mode | clear |

All imputation parameters were calculated using training data only and applied unchanged to both splits.

The original train and test datasets retain their missing values. Separate imputed datasets contain no missing cells.

### Generated Datasets

- `data/train.csv`
- `data/test.csv`
- `data/train_imputed.csv`
- `data/test_imputed.csv`

## A5 - Pandas Merging and Aggregation

The imputed training dataset was left-joined with restaurant and customer metadata using their respective identifiers. Merge validation confirmed that all training orders were retained and matched.

### City and Weather Summary

| city | weather | mean_delivery_time | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Delhi | clear | 51.387730 | 1304 | 0.052147 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | heavy_rain | 64.611290 | 186 | 0.134409 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Pune | clear | 51.621429 | 1372 | 0.051020 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |
| Pune | rain | 57.215187 | 428 | 0.056075 |

Cancellation rates are expressed as proportions between zero and one.

Heavy rain is associated with higher mean delivery times and cancellation rates across all five cities in the observed training data.

### Percentage of Orders Exceeding 60 Minutes

| city | delayed_percentage |
| --- | --- |
| Bengaluru | 30.285412 |
| Delhi | 30.719656 |
| Hyderabad | 29.197923 |
| Mumbai | 30.108542 |
| Pune | 30.020387 |

## A6 - NumPy Vectorised Verification

Both calculations were independently reproduced using NumPy broadcasting and Boolean masks without explicit Python loops over individual orders.

### NumPy Delayed-Order Percentages

| city | delayed_percentage |
| --- | --- |
| Bengaluru | 30.285412 |
| Delhi | 30.719656 |
| Hyderabad | 29.197923 |
| Mumbai | 30.108542 |
| Pune | 30.020387 |

Maximum absolute difference from Pandas: 0.000000e+00

### NumPy City-Weather Mean Delivery-Time Matrix

| index | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

Maximum absolute difference from Pandas: 1.065814e-13

Both NumPy calculations passed verification against their Pandas equivalents within the absolute tolerance of 1e-6.

## A7 - Exploratory Data Analysis

All exploratory statistics were calculated exclusively from the imputed training dataset.

### Skewness Before and After Log Transformation

| index | original_skewness | log_transformed_skewness |
| --- | --- | --- |
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

The log1p transformation substantially reduces absolute skewness in both delivery time and order value. Reduced skewness does not establish normality. The transformation was evaluated for analysis only.

### Top Three Correlated Features

| index | correlation | absolute_correlation |
| --- | --- | --- |
| distance_km | 0.782005 | 0.782005 |
| prep_time_min | 0.370282 | 0.370282 |
| rider_load | 0.191450 | 0.191450 |

Pearson correlation coefficients were ranked by absolute magnitude while preserving their original signs. Identifier columns, refund information and the target's self-correlation were excluded.

Distance has the strongest observed linear association with delivery time among the numerical features considered, followed by preparation time and rider load.

Correlation does not establish causation.

### Data-Quality Assessment

| dimension | defects | affected_rows | cleaning_step |
| --- | --- | --- | --- |
| Accuracy | Zero item counts and negative distances | 40 | Step 4 |
| Completeness | Missing values and literal weather NA | 1382 | Step 2 and Task A4 imputation |
| Consistency | Inconsistent cities, mixed date formats and formatted currency | 4408 | Steps 2 and 3 |
| Timeliness | None found | 0 | Step 3 and Task A3 validation |

Data-quality defects were assessed using the raw orders after exact duplicate removal but before other cleaning steps. Each affected order was counted only once within each quality dimension.

The data-quality audit examines source records, whereas exploratory statistics remain restricted to training data.

## A8 - Statistical Hypothesis Testing

All statistical tests were performed exclusively on the imputed training dataset using a significance level of 0.05.

### A8(i) - Clear versus Rainy Weather

#### Shapiro-Wilk Normality Tests

- H0: Delivery times follow a normal distribution.
- H1: Delivery times do not follow a normal distribution.

A reproducible random sample of 500 observations was selected from each weather group using random_state=42.

| weather | sample_size | statistic | p_value | reject_normality |
| --- | --- | --- | --- | --- |
| clear | 500 | 0.965823 | 2.174667e-09 | True |
| rain | 500 | 0.982344 | 9.231739e-06 | True |

Normality was rejected for both weather groups. Therefore, the Mann-Whitney U test was selected instead of an independent two-sample t-test.

#### Weather Descriptive Statistics

| weather | order_count | mean_delivery_time | median_delivery_time |
| --- | --- | --- | --- |
| clear | 6759 | 51.522903 | 49.700000 |
| rain | 2053 | 57.468680 | 55.500000 |

#### Hypothesis Test Results

- Statistical test: Mann-Whitney U
- H0: Clear and rain delivery-time distributions are identical
- H1: Clear and rain delivery-time distributions differ
- Test statistic: 5216525.000000
- p-value: 3.269917e-65
- Significance level: 0.05
- Decision: Reject H0

Business interpretation: Rainy orders have an observed mean delivery time approximately 5.95 minutes longer than clear orders. The Mann-Whitney U test provides statistically significant evidence of a distribution difference.

The Mann-Whitney U test compares distributions using ranks rather than directly testing means.

### A8(ii) - Delivery Times Across Cities

| city | order_count | mean_delivery_time | median_delivery_time |
| --- | --- | --- | --- |
| Bengaluru | 1892 | 54.113636 | 52.400000 |
| Delhi | 1862 | 53.733727 | 52.000000 |
| Hyderabad | 1733 | 53.510271 | 51.500000 |
| Mumbai | 2119 | 54.000236 | 51.900000 |
| Pune | 1962 | 54.168756 | 52.500000 |

Kruskal-Wallis was selected following the assignment's normality-based test-selection rule.

- Statistical test: Kruskal-Wallis
- H0: Delivery-time distributions are identical across all cities
- H1: At least one city's delivery-time distribution differs
- Test statistic: 2.993592
- p-value: 5.588984e-01
- Significance level: 0.05
- Decision: Fail to reject H0

Degrees of freedom: 4

Business interpretation: There is insufficient statistical evidence of delivery-time distribution differences across the five cities at the 5% significance level. This does not establish that all city distributions are identical.

### A8(iii) - Payment Mode and Cancellation

#### Observed Frequency Table

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

#### Expected Frequency Table

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

Cancellation status: 0 represents not cancelled and 1 represents cancelled.

#### Cancellation Rates by Payment Mode

| payment_mode | cancellation_percentage |
| --- | --- |
| card | 4.956118 |
| cod | 13.563976 |
| upi | 5.002042 |
| wallet | 4.166667 |

- Statistical test: Chi-square test of independence
- H0: Payment mode and cancellation are independent
- H1: Payment mode and cancellation are associated
- Test statistic: 182.224912
- p-value: 2.917233e-39
- Significance level: 0.05
- Decision: Reject H0

Degrees of freedom: 3

Minimum expected frequency: 59.668896

All expected frequencies exceed five, satisfying the conventional expected-frequency guideline.

Business interpretation: Payment mode and cancellation status are statistically associated. COD orders exhibit the highest observed cancellation rate in the training dataset.

Association does not establish causation because other variables may influence both payment choice and cancellation risk.

### A8(iv) - 95% Confidence Interval

Formula: sample mean +/- 1.96 * sample standard deviation / sqrt(n).

- Sample size: 9568
- Sample mean: 53.916607
- Sample standard deviation: 14.557477
- Standard error: 0.148825
- Margin of error: 0.291697

**95% confidence interval: [53.624911, 54.208304] minutes.**

Interpretation: If we repeatedly drew samples and constructed intervals using the same method, approximately 95% of those intervals would contain the true population mean, assuming the method's conditions hold.

#### Type I and Type II Errors

- Type I error: Concluding that delivery-time distributions differ between clear and rainy weather when they actually do not.
- Type II error: Failing to detect a difference between clear and rainy delivery-time distributions when a genuine difference exists.

### Statistical Limitations

- The dataset is synthetic; findings should not be generalised directly to real Zomato operations.
- Statistical tests treat order observations as independent, although customers and restaurants may appear repeatedly.
- Weather-group normality tests do not directly establish normality within individual city groups.
- Weather imputation may influence comparisons between weather categories.
- Statistical significance does not establish causation or predictive usefulness.

## Conclusion

All implemented Part A cleaning, preprocessing, aggregation, numerical verification and statistical validation checks completed successfully. The four processed datasets are available for subsequent machine learning tasks.
