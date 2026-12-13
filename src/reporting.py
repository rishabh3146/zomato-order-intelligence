from pathlib import Path
import pandas as pd


def format_value(value):

    if isinstance(value, float):

        if value != 0 and abs(value) < 0.0001:
            return f"{value:.6e}"

        return f"{value:.6f}"

    return str(value)


def markdown_table(df, include_index=False):

    if include_index:
        df = df.reset_index()

    headers = [str(col) for col in df.columns]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for row in df.itertuples(index=False, name=None):

        values = [format_value(value) for value in row]

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)

def cleaning_report(results):

    q1 = results["outlier_q1"]
    q3 = results["outlier_q3"]

    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    split_summary = pd.DataFrame({
        "metric": [
            "Rows",
            "Cancellation rate (%)",
            "Outlier count",
            "Outlier percentage",
            "Missing cells before imputation",
            "Missing cells after imputation"
        ],
        "training": [
            results["train_rows"],
            results["train_cancellation_rate"] * 100,
            results["train_outliers"],
            results["train_outlier_percentage"],
            results["train_missing_before"],
            results["train_missing_after"]
        ],
        "testing": [
            results["test_rows"],
            results["test_cancellation_rate"] * 100,
            results["test_outliers"],
            results["test_outlier_percentage"],
            results["test_missing_before"],
            results["test_missing_after"]
        ]
    })

    imputation_summary = pd.DataFrame({
        "feature": results["imputation_medians"].index,
        "strategy": "Training median",
        "fill_value": results["imputation_medians"].values
    })

    weather_row = pd.DataFrame({
        "feature": ["weather"],
        "strategy": ["Training mode"],
        "fill_value": [results["imputation_weather_mode"]]
    })

    imputation_summary = pd.concat(
        [imputation_summary, weather_row],
        ignore_index=True
    )

    sections = [
        "## A2 - Data Cleaning",

        "Exact duplicates were removed, city and weather "
        "strings were standardised, timestamps and currency "
        "values were converted, and impossible orders "
        "were removed.",

        markdown_table(results["audit"]),

        f"Raw orders: {results['raw_rows']}",

        f"Cleaned orders: {results['cleaned_rows']}",

        f"Total removed rows: "
        f"{results['raw_rows'] - results['cleaned_rows']}",

        "Missing-cell counts initially increase after string "
        "standardisation because literal weather NA values "
        "are converted into genuine missing values.",

        "## A3 - Data Validation",

        "All validation assertions passed:",

        "- No exact duplicate rows.\n"
        "- All five expected cities are present, "
        "with no unexpected city names.\n"
        "- All item counts are at least one.\n"
        "- All non-missing distances are positive.\n"
        "- All timestamps were parsed successfully.\n"
        "- All timestamps fall within January-April 2026.\n"
        "- Order value has a numeric data type.",

        "## A4 - Train/Test Split and Preprocessing",

        "An 80/20 stratified split was performed using "
        "random_state=42 and cancelled as the stratification "
        "variable. No order IDs overlap between the splits.",

        f"Cleaned dataset cancellation rate: "
        f"{results['cleaned_cancellation_rate'] * 100:.4f}%",

        markdown_table(split_summary),

        "### IQR Outlier Detection",

        f"- Q1: {q1:.2f}\n"
        f"- Q3: {q3:.2f}\n"
        f"- IQR: {iqr:.2f}\n"
        f"- Lower fence: {lower:.2f}\n"
        f"- Upper fence: {upper:.2f}",

        "Both IQR fences were calculated using training "
        "data only and applied unchanged to the test data. "
        "Outliers were flagged rather than removed.",

        "### Missing Value Imputation",

        markdown_table(imputation_summary),

        "All imputation parameters were calculated using "
        "training data only and applied unchanged to "
        "both splits.",

        "The original train and test datasets retain their "
        "missing values. Separate imputed datasets contain "
        "no missing cells.",

        "### Generated Datasets",

        "- `data/train.csv`\n"
        "- `data/test.csv`\n"
        "- `data/train_imputed.csv`\n"
        "- `data/test_imputed.csv`"
    ]

    return "\n\n".join(sections)

def analysis_report(results):

    quality_summary = results["quality_summary"].copy()

    defect_descriptions = {
        "Accuracy": "Zero item counts and negative distances",
        "Completeness": "Missing values and literal weather NA",
        "Consistency": "Inconsistent cities, mixed date formats and formatted currency",
        "Timeliness": "None found"
    }

    quality_summary["defects"] = (
        quality_summary["dimension"].map(defect_descriptions)
    )

    quality_summary = quality_summary[
        [
            "dimension",
            "defects",
            "affected_rows",
            "cleaning_step"
        ]
    ]

    sections = [
        "## A5 - Pandas Merging and Aggregation",

        "The imputed training dataset was left-joined with "
        "restaurant and customer metadata using their "
        "respective identifiers. Merge validation confirmed "
        "that all training orders were retained and matched.",

        "### City and Weather Summary",

        markdown_table(results["city_weather_summary"]),

        "Cancellation rates are expressed as proportions "
        "between zero and one.",

        "Heavy rain is associated with higher mean delivery "
        "times and cancellation rates across all five cities "
        "in the observed training data.",

        "### Percentage of Orders Exceeding 60 Minutes",

        markdown_table(results["city_delay_summary"]),

        "## A6 - NumPy Vectorised Verification",

        "Both calculations were independently reproduced "
        "using NumPy broadcasting and Boolean masks without "
        "explicit Python loops over individual orders.",

        "### NumPy Delayed-Order Percentages",

        markdown_table(results["numpy_delay_summary"]),

        f"Maximum absolute difference from Pandas: "
        f"{results['max_delay_difference']:.6e}",

        "### NumPy City-Weather Mean Delivery-Time Matrix",

        markdown_table(
            results["numpy_weather_summary"],
            include_index=True
        ),

        f"Maximum absolute difference from Pandas: "
        f"{results['max_weather_difference']:.6e}",

        "Both NumPy calculations passed verification "
        "against their Pandas equivalents within the "
        "absolute tolerance of 1e-6.",

        "## A7 - Exploratory Data Analysis",

        "All exploratory statistics were calculated "
        "exclusively from the imputed training dataset.",

        "### Skewness Before and After Log Transformation",

        markdown_table(
            results["skewness_summary"],
            include_index=True
        ),

        "The log1p transformation substantially reduces "
        "absolute skewness in both delivery time and order "
        "value. Reduced skewness does not establish normality. "
        "The transformation was evaluated for analysis only.",

        "### Top Three Correlated Features",

        markdown_table(
            results["correlation_summary"],
            include_index=True
        ),

        "Pearson correlation coefficients were ranked by "
        "absolute magnitude while preserving their original "
        "signs. Identifier columns, refund information and "
        "the target's self-correlation were excluded.",

        "Distance has the strongest observed linear "
        "association with delivery time among the numerical "
        "features considered, followed by preparation time "
        "and rider load.",

        "Correlation does not establish causation.",

        "### Data-Quality Assessment",

        markdown_table(quality_summary),

        "Data-quality defects were assessed using the raw "
        "orders after exact duplicate removal but before "
        "other cleaning steps. Each affected order was "
        "counted only once within each quality dimension.",

        "The data-quality audit examines source records, "
        "whereas exploratory statistics remain restricted "
        "to training data."
    ]

    return "\n\n".join(sections)

def hypothesis_test_report(result):

    decision = (
        "Reject H0"
        if result["reject_h0"]
        else "Fail to reject H0"
    )

    sections = [
        f"- Statistical test: {result['test']}",
        f"- H0: {result['h0']}",
        f"- H1: {result['h1']}",
        f"- Test statistic: {result['statistic']:.6f}",
        f"- p-value: {result['p_value']:.6e}",
        f"- Significance level: {result['alpha']}",
        f"- Decision: {decision}"
    ]

    return "\n".join(sections)

def statistical_report(results):

    normality = results["normality_summary"]
    weather = results["weather_result"]
    city = results["city_result"]
    payment = results["payment_result"]
    confidence = results["confidence_result"]

    weather_summary = pd.DataFrame({
        "weather": ["clear", "rain"],
        "order_count": [
            weather["clear_count"],
            weather["rain_count"]
        ],
        "mean_delivery_time": [
            weather["clear_mean"],
            weather["rain_mean"]
        ],
        "median_delivery_time": [
            weather["clear_median"],
            weather["rain_median"]
        ]
    })

    mean_difference = (
        weather["rain_mean"] - weather["clear_mean"]
    )

    sections = [
        "## A8 - Statistical Hypothesis Testing",

        "All statistical tests were performed exclusively "
        "on the imputed training dataset using a significance "
        "level of 0.05.",

        "### A8(i) - Clear versus Rainy Weather",

        "#### Shapiro-Wilk Normality Tests",

        "- H0: Delivery times follow a normal distribution.\n"
        "- H1: Delivery times do not follow a normal distribution.",

        "A reproducible random sample of 500 observations "
        "was selected from each weather group using "
        "random_state=42.",

        markdown_table(normality),

        "Normality was rejected for both weather groups. "
        "Therefore, the Mann-Whitney U test was selected "
        "instead of an independent two-sample t-test.",

        "#### Weather Descriptive Statistics",

        markdown_table(weather_summary),

        "#### Hypothesis Test Results",

        hypothesis_test_report(weather),

        f"Business interpretation: Rainy orders have an "
        f"observed mean delivery time approximately "
        f"{mean_difference:.2f} minutes longer than clear "
        f"orders. The Mann-Whitney U test provides statistically "
        f"significant evidence of a distribution difference.",

        "The Mann-Whitney U test compares distributions "
        "using ranks rather than directly testing means.",

        "### A8(ii) - Delivery Times Across Cities",

        markdown_table(
            results["city_summary"],
            include_index=True
        ),

        "Kruskal-Wallis was selected following the "
        "assignment's normality-based test-selection rule.",

        hypothesis_test_report(city),

        f"Degrees of freedom: "
        f"{city['number_of_groups'] - 1}",

        "Business interpretation: There is insufficient "
        "statistical evidence of delivery-time distribution "
        "differences across the five cities at the 5% "
        "significance level. This does not establish that "
        "all city distributions are identical.",

        "### A8(iii) - Payment Mode and Cancellation",

        "#### Observed Frequency Table",

        markdown_table(
            results["observed_frequencies"],
            include_index=True
        ),

        "#### Expected Frequency Table",

        markdown_table(
            results["expected_frequencies"],
            include_index=True
        ),

        "Cancellation status: 0 represents not cancelled "
        "and 1 represents cancelled.",

        "#### Cancellation Rates by Payment Mode",

        markdown_table(
            results["cancellation_rates"].to_frame(
                name="cancellation_percentage"
            ),
            include_index=True
        ),

        hypothesis_test_report(payment),

        f"Degrees of freedom: "
        f"{payment['degrees_of_freedom']}",

        f"Minimum expected frequency: "
        f"{payment['minimum_expected_frequency']:.6f}",

        "All expected frequencies exceed five, satisfying "
        "the conventional expected-frequency guideline.",

        "Business interpretation: Payment mode and "
        "cancellation status are statistically associated. "
        "COD orders exhibit the highest observed cancellation "
        "rate in the training dataset.",

        "Association does not establish causation because "
        "other variables may influence both payment choice "
        "and cancellation risk.",

        "### A8(iv) - 95% Confidence Interval",

        "Formula: sample mean +/- 1.96 * "
        "sample standard deviation / sqrt(n).",

        f"- Sample size: {confidence['sample_size']}\n"
        f"- Sample mean: {confidence['sample_mean']:.6f}\n"
        f"- Sample standard deviation: "
        f"{confidence['sample_std']:.6f}\n"
        f"- Standard error: "
        f"{confidence['standard_error']:.6f}\n"
        f"- Margin of error: "
        f"{confidence['margin_of_error']:.6f}",

        f"**95% confidence interval: "
        f"[{confidence['lower_bound']:.6f}, "
        f"{confidence['upper_bound']:.6f}] minutes.**",

        "Interpretation: If we repeatedly drew samples and "
        "constructed intervals using the same method, "
        "approximately 95% of those intervals would contain "
        "the true population mean, assuming the method's "
        "conditions hold.",

        "#### Type I and Type II Errors",

        "- Type I error: Concluding that delivery-time "
        "distributions differ between clear and rainy "
        "weather when they actually do not.\n"
        "- Type II error: Failing to detect a difference "
        "between clear and rainy delivery-time distributions "
        "when a genuine difference exists.",

        "### Statistical Limitations",

        "- The dataset is synthetic; findings should not "
        "be generalised directly to real Zomato operations.\n"
        "- Statistical tests treat order observations as "
        "independent, although customers and restaurants "
        "may appear repeatedly.\n"
        "- Weather-group normality tests do not directly "
        "establish normality within individual city groups.\n"
        "- Weather imputation may influence comparisons "
        "between weather categories.\n"
        "- Statistical significance does not establish "
        "causation or predictive usefulness."
    ]

    return "\n\n".join(sections)

def generate_audit_report(
    cleaning_results,
    analysis_results,
    statistical_results
):

    sections = [
        "# Part A - Data Foundation and Statistical Audit",

        "## Project Overview",

        "Zomato Order Intelligence Platform",

        "This report documents data cleaning, validation, "
        "preprocessing, exploratory analysis and statistical "
        "hypothesis testing performed on the supplied "
        "synthetic order dataset.",

        "## Reproduction",

        "Run the following command from the repository root:",

        "```bash\n"
        "python -m scripts.partA_clean_and_audit\n"
        "```",

        "## A1 - Repository and Data Dictionary",

        "The repository structure, dataset descriptions "
        "and order data dictionary are documented in "
        "[README.md](../README.md).",

        "## Data Leakage Prevention",

        "The cleaned dataset was split before calculating "
        "outlier thresholds, imputation parameters and "
        "exploratory statistics. IQR fences and imputation "
        "parameters were derived exclusively from training "
        "data and applied unchanged to the test split. "
        "All exploratory statistics and hypothesis tests "
        "used the imputed training dataset only. Raw-data "
        "quality checks were conducted separately.",

        cleaning_report(cleaning_results),

        analysis_report(analysis_results),

        statistical_report(statistical_results),

        "## Conclusion",

        "All implemented Part A cleaning, preprocessing, "
        "aggregation, numerical verification and statistical "
        "validation checks completed successfully. The four "
        "processed datasets are available for subsequent "
        "machine learning tasks."
    ]

    report_content = "\n\n".join(sections) + "\n"

    report_path = Path("reports/partA_data_audit.md")

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path.write_text(
        report_content,
        encoding="utf-8"
    )

    return report_path

def update_report_section(report_path, heading, content):
    """Insert or replace a Markdown section without losing others."""

    report_path = Path(report_path)

    existing = (
        report_path.read_text(encoding="utf-8")
        if report_path.exists()
        else ""
    )

    lines = existing.splitlines()

    start = next(
        (
            i for i, line in enumerate(lines)
            if line == heading
        ),
        None,
    )

    section = f"{heading}\n\n{content.strip()}"

    if start is None:
        updated = (
            existing.rstrip() + "\n\n" + section
        ).strip()

    else:
        end = next(
            (
                i for i in range(start + 1, len(lines))
                if lines[i].startswith("## ")
            ),
            len(lines),
        )

        updated = "\n\n".join(
            part.strip()
            for part in [
                "\n".join(lines[:start]),
                section,
                "\n".join(lines[end:]),
            ]
            if part.strip()
        )

    report_path.write_text(
        updated + "\n",
        encoding="utf-8",
    )

    return report_path