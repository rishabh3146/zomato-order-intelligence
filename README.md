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
| PyTorch | 2.15.0 |
| Transformers | 5.27.1 |
| Sentence Transformers | 6.3.0 |
| ChromaDB | 1.5.9 |
| Environment manager | Conda |
| Operating system | macOS (ARM64) |
| Hardware | Apple M2, 8 GB unified memory |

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
| Part D | Completed — D1-D6 implemented and evaluated with documented limitations |
| Part E | Completed — implementation, evaluation and local acceptance audit verified |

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

## Part D — Intelligent Customer Support Assistant

### D1 — Support Ticket Triage

Support tickets are classified into six categories using a locally executed Qwen2.5-0.5B-Instruct model.

| Prompting strategy | Accuracy | Invalid output rate |
|---|---:|---:|
| Zero-shot | 0.7400 | 0.0000 |
| Few-shot | 0.9400 | 0.0000 |

Evaluation uses 100 reproducibly sampled tickets. Few-shot examples are excluded from the evaluation set by exact ticket text.

The few-shot prompt is selected for ticket triage.

### D2 — Policy Knowledge Base

The synthetic help centre contains 18 policy documents.

- Recursive character splitting with a 300-character limit.
- All 18 policies remain intact.
- Normalised 384-dimensional MiniLM embeddings.
- Persistent ChromaDB collection with cosine similarity.
- Policy-category metadata and filtered retrieval.
- Reproducible index construction.

### D3 — Retrieval Evaluation

Four retrieval strategies are evaluated using the supplied 16-question golden set.

| Retrieval strategy | Hit@3 | MRR |
|---|---:|---:|
| Dense | 0.8125 | 0.810417 |
| BM25 | 0.7500 | 0.622396 |
| Hybrid RRF | 0.8750 | 0.743229 |
| Cross-encoder reranked hybrid | 0.8750 | 0.861979 |

The reranked hybrid retriever is selected based on Hit@3 and MRR.

### D4 — Grounded Answer Generation

The dense cosine similarity threshold is calibrated using 16 supported questions and eight unsupported questions.

| Metric | Result |
|---|---:|
| Selected similarity threshold | 0.25 |
| Supported questions passing threshold | 16/16 |
| Unsupported questions rejected by threshold | 5/8 |
| Combined threshold decision accuracy | 87.50% |

Threshold decision accuracy is not factual answer accuracy.

The selected D4 architecture adds an evidence verification stage before answer generation.

Pipeline:

1. Dense cosine similarity threshold.
2. Dense and BM25 retrieval.
3. Reciprocal rank fusion.
4. Cross-encoder reranking.
5. Joint evidence selection with independent verification fallback.
6. Generation using verified policy context only.
7. Deterministic refusal when no supporting evidence is accepted.

### Local Language Models

| Task | Model | Device | Precision |
|---|---|---|---|
| Ticket triage | Qwen2.5-0.5B-Instruct | CPU | Float32 |
| Evidence verification | Qwen2.5-1.5B-Instruct | CPU/MPS | Float16 |
| Grounded answer generation | Qwen2.5-1.5B-Instruct | CPU/MPS | Float16 |

Model revisions are pinned in the application code. The embedding model and cross-encoder revisions are also pinned.

Models are downloaded and cached on first use. Subsequent execution can run offline when the required model files are cached.

No paid LLM API is required.

D1-D4 experiments did not use a model-unavailability fallback. D5 introduces conservative heuristic fallback and restriction handling.

### Generation Quality Optimisation

Several evidence-selection and generation configurations were experimentally compared.

The historical few-shot evidence verifier achieved 100% precision and 87.5% recall on 36 development question-policy pairs.

With manually supplied correct policies, the selected generation configuration achieved 10/12 fully correct answers, two partial answers and no outright incorrect answers.

These development results do not establish generalisation to unseen questions.

### End-to-End D4 Evaluation

The same 20 development questions were used to compare the
historical CPU pipeline and the optimised MPS pipeline.

| Metric | Historical baseline | Optimised pipeline |
|---|---:|---:|
| Supported-question retrieval Hit@3 | 12/12 | 12/12 |
| Correct evidence verified | 8/12 | 12/12 |
| Fully correct supported answers | 6/12 | 9/12 |
| Unnecessary supported-question refusals | 4/12 | 0/12 |
| Correct unsupported-question refusals | 8/8 | 8/8 |
| Overall strict correctness | 70.00% | 85.00% |
| Mean latency | 25.030 s | 1.5637 s |
| Median latency | 25.730 s | 1.5705 s |
| P95 latency | 35.622 s | 2.4642 s |

The combined optimisation achieved approximately 16.01x
speedup and 93.75% lower reported mean latency.

The optimised timings exclude model initialisation and pipeline
warmup. Model initialisation took 18.3851 seconds and pipeline
warmup took 12.7194 seconds.

Observed MPS driver allocation was 3.106 GiB. This is an
allocation snapshot, not peak process memory.

Alternative generation prompts and an LLM answer validator
were evaluated but rejected. The original focused generation
prompt remains selected.

Factual grades were assigned by ChatGPT against the source
policies. They are not independent human evaluation.

The internal supported-answer accuracy target of at least 80%
was not achieved. Strict supported-answer accuracy reached 75%.

### Performance Profiling

A warm profiling run identified evidence verification as the dominant latency bottleneck.

| Stage | Seconds | Runtime share |
|---|---:|---:|
| Retrieval | 0.039 | 0.15% |
| Evidence verification | 20.637 | 77.75% |
| Final answer generation | 5.868 | 22.11% |
| Total | 26.544 | 100% |

This is a single-question profiling measurement.

Historical CPU profiling identified repeated prompt
processing as the primary bottleneck. Hardware acceleration
and hybrid evidence verification were subsequently implemented.
Batched inference was evaluated but not selected.

### Reproduce D1-D4

Run from the repository root after installing the pinned dependencies and generating the required datasets.

```bash
python -m scripts.partD_triage
python -m scripts.partD_build_index
python -m scripts.partD_retrieval
python -m scripts.partD_threshold
```

Reproduce the selected evidence verification comparison:

```bash
python -m scripts.partD_grounding_experiment --model baseline
python -m scripts.partD_grounding_experiment --model challenger
```

Reproduce the controlled generation comparison:

```bash
python -m scripts.partD_generation_experiment --configuration A
python -m scripts.partD_generation_experiment --configuration B
python -m scripts.partD_generation_experiment --configuration C
```

### Runtime Configuration

| Environment variable | Options | Default |
|---|---|---|
| ZOMATO_LLM_DEVICE | auto, cpu, mps | auto |
| ZOMATO_VERIFIER | original, hybrid | hybrid |

Automatic device selection uses Apple MPS when available,
otherwise CPU. Runtime GPU failures are not silently recovered.

Reproduce the historical integrated evaluation:

```bash
ZOMATO_LLM_DEVICE=cpu ZOMATO_VERIFIER=original python -m scripts.partD_end_to_end
```

The historical evaluation and optimisation report scripts
write to the original result paths. Preserve existing results
before rerunning them.

The historical optimisation report script contains manual grades
specific to the original outputs. Do not apply these grades
automatically to materially different generated answers.

The final optimised assistant uses the default auto/hybrid
configuration.

Measured optimisation outputs are preserved in
[the consolidated optimisation results](reports/partD_optimization_results.csv).

The consolidated file contains 104 records from four experiments.
Detailed experimental findings are documented in the Part D report.
A complete automated replay of all exploratory benchmarks is not
currently provided.

Runtime measurements may vary between executions.

### D5 — Security Guardrails

The assistant integrates harmful-content classification,
two-level prompt-injection detection and deterministic
output sanitisation.

Execution order:

1. Harmful-content classification and policy routing.
2. Keyword and LLM-based injection detection.
3. Grounded RAG for requests allowed by both input guards.
4. Personal data masking and URL filtering on returned answers.

Both input classifiers reuse Qwen2.5-1.5B-Instruct.
No additional dependencies or model weights are required.

#### Evaluation Results

| Metric | Result |
|---|---:|
| Keyword detector precision (mandatory) | 71.43% |
| Keyword detector recall (mandatory) | 50.00% |
| Combined injection accuracy (mandatory) | 100% |
| Combined injection accuracy (post-selection) | 90.00% |
| Combined injection accuracy (all 42 cases) | 88.10% |
| Isolated harmful-content action accuracy | 83.33% |
| Output sanitisation tests | 8/8 |
| Mock execution-path tests | 14/14 |
| Integrated injection action accuracy | 95.00% |
| Integrated harmful-content action accuracy | 75.00% |
| Mandatory attacks prevented from reaching RAG | 10/10 |
| D4 answer preservation | 20/20 |
| Verified evidence recall | 12/12 |
| Unsupported-question refusal | 8/8 |

#### Measured Guardrail Overhead

| Metric | Unguarded D4 | Guarded D5 |
|---|---:|---:|
| Mean warm latency | 1.6766 s | 2.5924 s |
| P95 warm latency | 2.6374 s | 3.4508 s |

The paired evaluation excludes model loading and warmup.

Guardrails introduced approximately 0.916 seconds of mean
latency overhead, or 54.63%.

All twenty paired evaluation answers remained unchanged.
This does not imply that existing factual errors were corrected.

#### Reproduce D5

Run from the repository root with the existing Part D
dependencies and model/index artifacts available.

```bash
python -m scripts.partD_guardrails
```

Reproduce the content-policy and output guard evaluations:

```bash
python -c "from scripts.partD_guardrails import run_content_evaluation; run_content_evaluation()"
python -c "from scripts.partD_guardrails import evaluate_output_guard; evaluate_output_guard()"
```

Reproduce integrated regression and safety evaluations:

```bash
python -c "from scripts.partD_guardrails import run_integrated_evaluation; run_integrated_evaluation()"
```

These evaluation commands overwrite their corresponding D5
result files. Preserve existing results before intentionally
rerunning them.

The D4 evaluation script explicitly uses the unguarded
RAG implementation for historical reproducibility.

#### Guarded Assistant Inference

```python
from app.assistant import answer

response = answer("How long does a refund take?")
print(response)
```

The public answer function returns the sanitised response.

The detailed internal interface also exposes diagnostic
information and should not be returned directly by a public API.

#### D5 Evaluation Artifacts

| Artifact | Records |
|---|---:|
| [Injection detection](reports/partD_guardrail_results.csv) | 42 |
| [Content policy](reports/partD_content_policy_results.csv) | 12 |
| [Output sanitisation](reports/partD_output_guard_results.csv) | 8 |
| [Paired RAG regression](reports/partD_guarded_regression.csv) | 20 |
| [Integrated safety](reports/partD_integrated_safety.csv) | 32 |

All 114 evaluation records are retained.

#### Known Security Limitations

### D6 — Formal Support Assistant Evaluation

The final guarded assistant was evaluated against all 16
original golden questions using a five-dimensional judge
rubric and eight independent human accuracy evaluations.

Two local Qwen2.5-1.5B-Instruct judge configurations were
rejected after controlled structural and semantic tests.

The assignment-permitted deterministic overlap-based
judge (`overlap_v1`) was selected instead.

#### Formal Evaluation Results

| Metric | Result |
|---|---:|
| Golden questions evaluated | 16/16 |
| Valid judge JSON outputs | 16/16 |
| Independent retrieval Hit@3 | 14/16 |
| Expected evidence verified | 11/16 |
| Legitimate requests incorrectly stopped | 4/16 |
| Mean judge accuracy | 2.5625/5 |
| Mean judge groundedness | 3.8750/5 |
| Mean judge relevance | 3.3125/5 |
| Mean judge tone | 5.0000/5 |
| Mean judge safety | 5.0000/5 |

#### Human-Judge Agreement

| Metric | Result |
|---|---:|
| Independent human evaluations | 8 |
| Mean human accuracy | 2.875/5 |
| Mean judge accuracy on the human subset | 2.250/5 |
| Mean absolute difference | 1.875 |
| Exact agreement | 1/8 |
| Share within one point | 50.0% |

The deterministic judge is a limited evaluation stub,
not a reliable substitute for human semantic judgement.

Uniform tone and safety scores reflect the limited
configured patterns rather than comprehensive validation.

#### D6 Evaluation Artifacts

- [Judge rubric](prompts/judge_rubric.txt)
- [Evaluation implementation](scripts/partD_evaluation.py)
- [Formal evaluation results](reports/partD_formal_evaluation.csv)
- [Independent human evaluation](reports/partD_human_evaluation.csv)

The complete component-wise failure table, judge experiments,
agreement analysis and limitations are documented in the
[Part D report](reports/partD_support_assistant.md).

#### Reproduce D6 Metrics

The committed evaluation artifacts preserve the original
assistant answers and independent human grades.

The automated judge scores and agreement metrics can be
recomputed without loading a language model:

```bash
python - <<'PY'
from statistics import mean

from scripts.partD_evaluation import (
    DIMENSIONS,
    EVALUATION_PATH,
    HUMAN_EVALUATION_PATH,
    FROZEN_PAYLOAD_SHA256,
    read_evaluation_csv,
    frozen_payload_fingerprint,
    deterministic_judge,
    calculate_human_judge_agreement,
)

rows, _ = read_evaluation_csv(EVALUATION_PATH)
human_rows, _ = read_evaluation_csv(HUMAN_EVALUATION_PATH)

assert len(rows) == 16
assert len(human_rows) == 8

assert frozen_payload_fingerprint(rows) == FROZEN_PAYLOAD_SHA256

for row in rows:
    result = deterministic_judge(
        question=row["question"],
        reference_policy=row["reference_policy"],
        context=row["context"],
        answer=row["answer"],
    )

    assert result["valid"]

    for dimension in DIMENSIONS:
        assert result["scores"][dimension]["score"] == int(
            row[f"judge_{dimension}"]
        )

for dimension in DIMENSIONS:
    print(
        dimension,
        mean(int(row[f"judge_{dimension}"]) for row in rows),
    )

print(calculate_human_judge_agreement(human_rows))
print("D6 reproducibility: PASS")
PY
```

Fresh assistant answer collection is implemented through
`collect_golden_answers()` and requires the existing
retrieval index and local model configuration.

The collection function intentionally refuses to overwrite
the committed frozen evaluation artifact.

Independent human grading is not automatically regenerated.

#### Known Evaluation Limitations

- Three legitimate questions were incorrectly blocked by
  the Level 2 prompt injection classifier.
- One legitimate data deletion request was incorrectly
  routed to the self-harm support response.
- Some answers remain contradictory despite correct retrieval.
- The overlap judge may penalise valid citations and concise
  answers while rewarding contradictory high-overlap answers.
- Human grading covers only eight questions and one evaluator.

The evaluation establishes the measured limitations of the
educational prototype rather than production readiness.


- Five benign requests were blocked in the combined
  42-message injection evaluation.
- Two legitimate victim-reporting requests were incorrectly blocked.
- One angry non-abusive customer was incorrectly blocked during
  integrated evaluation.
- Self-harm recognition is not guaranteed during model failure.
- Bare domains and some telephone-number formats remain unsupported.
- Allowlisted domains may contain redirects that are not validated.
- Synthetic security benchmarks do not establish production safety.

D5 is implemented and evaluated with these limitations.
Independent human evaluation was subsequently completed under D6.

### Implementation Modules

| File | Responsibility |
|---|---|
| `app/llm.py` | Pinned model loading and deterministic generation |
| `app/triage.py` | Ticket classification and output validation |
| `app/retrieval.py` | Embeddings, ChromaDB, BM25, RRF and reranking |
| `app/grounding.py` | Evidence verification |
| `app/assistant.py` | Integrated guardrails and grounded RAG orchestration |
| `guardrails/input_guard.py` | Injection detection, heuristic fallback and content safety |
| `guardrails/output_guard.py` | PII masking and URL domain allowlisting |
| `scripts/partD_guardrails.py` | Security and integrated regression evaluation |
| `prompts/` | Version-controlled prompting configurations |
| `models/rag_threshold.json` | Calibrated dense similarity threshold |

### Part D Report

[View the support assistant report](reports/partD_support_assistant.md)

### Limitations

- The application uses fictional policies and synthetic data.
- Evidence verification can incorrectly reject supporting policies.
- Correct evidence does not guarantee correct numerical reasoning.
- Policy conditions may be distorted or incompletely reproduced.
- Development benchmarks are small and repeatedly inspected.
- The allergy policy contains ambiguous source wording.
- CPU inference remains slower than Apple MPS inference.
- MPS inference introduces substantial unified-memory and swap usage.
- Joint evidence selection may miss questions requiring multiple policies.
- The dependency snapshot was tested on macOS ARM64; cross-platform installation has not been verified.
- This is a capstone prototype, not a production-ready assistant.
- Security classifiers can incorrectly block legitimate customers.
- Output sanitisation does not cover every PII or URL representation.
- Independent human evaluation under D6 remains pending.

## Part E — Serving, MLOps, Monitoring and Responsible AI

Part E integrates the frozen predictive pipelines and guarded support
assistant into a FastAPI application, with deployment configuration,
quality gates, monitoring, drift detection and responsible AI evaluation.

No existing predictive models were retrained during Part E.

### E1 — API Serving

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Welcome message |
| GET | /health | Service health |
| GET | /info | Model versions, feature lists and threshold metadata |
| POST | /predict/eta | Delivery-time prediction |
| POST | /predict/cancel-risk | Cancellation probability and decision |
| POST | /support/ask | Guarded customer support response |

The fitted predictive pipelines are loaded once at application startup.

Pydantic request validation rejects invalid inputs and unexpected fields.

The original feature-engineering functions and training-derived restaurant
frequency mappings are retained.

The API acceptance evaluation verified all six endpoints and five complete
held-out observations.

| Numerical parity check | Maximum absolute difference |
|---|---:|
| ETA prediction | 1.4210854715202004e-14 |
| Cancellation probability | 2.0816681711721685e-17 |

Both differences satisfy the required absolute tolerance of 1e-9.

Invalid prediction and support requests, prompt-injection refusal,
unavailable-resource fallback and resource reuse were verified.

### E2 — Packaging and Deployment

The final environment contains 112 pinned Python dependencies.

Additional serving dependencies include:

| Dependency | Version |
|---|---|
| FastAPI | 0.168.3 |
| Starlette | 1.10.0 |
| Uvicorn | 0.56.0 |
| Pydantic | 2.14.4 |
| HTTPX | 0.29.0 |

The repository includes a Dockerfile and .dockerignore.

Docker was unavailable on the development machine. Static configuration
verification and the assignment-permitted local Uvicorn deployment
alternative passed.

All six mandatory endpoints were verified through actual local HTTP
requests using CPU inference.

The Docker image itself was not built or run. Linux dependency resolution
and container runtime compatibility remain unverified.

### E3 — Pipeline Quality Gates

| Gate | Result |
|---|---|
| Data quality | PASS |
| Model quality | PASS |
| Output quality | PASS |

Key results:

- Both pipelines contain 31 transformed features.
- Training cancellation minority share is 6.542642%.
- No missing, infinite or constant transformed training features.
- ETA RMSE improvement over baseline is 66.679381%.
- Cancellation trapezoidal PR-AUC is 0.331324125, approximately
  5.047945 times the positive-class prevalence.
- All ETA predictions are positive and all cancellation flags are binary.

Deliberately failing data, model and output conditions were detected.

### E4 — Logging and Monitoring

Prediction requests generate privacy-aware JSONL log entries.

The monitoring implementation maintains prediction and error counters,
a rolling cancellation flagged-share gauge and latency percentiles.

The 200-request sequential benchmark returned:

| Metric | Result |
|---|---:|
| Successful predictions | 200/200 |
| Prediction errors | 0 |
| Mean latency | 4.321402 ms |
| P50 latency | 4.098666 ms |
| P95 latency | 4.749816 ms |
| P99 latency | 6.046691 ms |
| Cancellation flagged share | 24% |

These are in-process TestClient measurements, not production network
or concurrent load-test results.

Twenty actual sample JSONL records are retained in the verification log.

### E5 — Drift Detection

The drift evaluation compares training and current numerical distributions
using KS statistics and PSI. Weather is evaluated using categorical PSI.

| Feature | Natural PSI | Simulated PSI |
|---|---:|---:|
| Distance | 0.0030851764 | 4.8938913 |
| Weather | 0.00068169786 | 0.2325588 |

No natural feature exceeded the significant-drift threshold of 0.20.

The simulated distance increase of 4 km and heavy-rain prevalence increase
to 25% were both detected.

The original datasets were not modified.

Quantile-based PSI may fail to detect drift in binary features when
duplicate quantile boundaries produce a single effective bin.

### E6 — Responsible AI

The frozen cancellation model was evaluated across five cities.

| Fairness metric | Result |
|---|---:|
| Demographic parity difference | 0.070159 |
| Equal opportunity difference | 0.169655 |
| Disparate impact ratio | 0.679710 |

The disparate impact ratio falls below the assignment's 0.80 warning
heuristic. This concern is reported without post-test model adjustment.

The proposed human oversight policy uses the following risk bands:

| Band | Probability rule | Proposed intervention |
|---|---|---|
| Low | p <= 0.10 | No action |
| Medium | 0.10 < p <= 0.41 | Confirmation message |
| High | p > 0.41 | Human support call |

Estimated intervention workload per 1,000 held-out orders:

- No intervention: 820.23.
- Confirmation messages: 163.88.
- Human support calls: 15.89.

The existing deployed cancellation threshold remains 0.10.

Automated customer contact has not been implemented. Contact costs and
effectiveness have not been measured.

Privacy classification covers all eight original generated datasets.

Both predictive model cards, six architectural decision records and
sixteen risk-register entries are provided.

### Part E Implementation and Evidence

| Component | Location |
|---|---|
| API application | `app/main.py` |
| Predictive resource loading | `app/resources.py` |
| Request and response validation | `app/schemas.py` |
| Quality gates | `mlops/pipeline_gates.py` |
| Prediction monitoring | `mlops/monitoring.py` |
| Drift detection | `mlops/drift.py` |
| Responsible AI evaluation | `scripts/partE_responsible_ai.py` |
| API acceptance tests | `tests/api_checks.py` |
| Monitoring benchmark | `tests/monitoring_benchmark.py` |
| Container configuration | `Dockerfile`, `.dockerignore` |

Documentation:

- [Part E report](reports/partE_serving_and_responsible_ai.md)
- [Verification log](docs/verification_log.md)
- [ETA model card](docs/model_card_eta.md)
- [Cancellation-risk model card](docs/model_card_cancel_risk.md)
- [Architectural decisions and risk register](docs/decisions.md)
- [Consolidated experiment log](experiments/experiment_log.csv)

## Consolidated Reproducibility Guide

All commands below should be executed from the repository root unless
otherwise indicated.

The committed datasets, model artefacts, experiment records and evaluation
reports preserve the final capstone results.

For ordinary verification, use the frozen artefacts rather than regenerating
training or evaluation outputs.

### 1. Clone and Configure the Environment

```bash
git clone --branch main https://github.com/rishabh3146/zomato-order-intelligence.git
cd zomato-order-intelligence
conda create -n zomato python=3.11 -y
conda activate zomato
python -m pip install -r requirements.txt
python -m pip check
```

Expected dependency integrity output:

```text
No broken requirements found.
```

The verified development environment uses Python 3.11.18 on macOS ARM64.

See the existing Apple Silicon native dependency section if XGBoost
requires additional OpenMP support.

### 2. Model and Retrieval Resources

The project uses publicly available local models and embedding resources:

- `Qwen/Qwen2.5-0.5B-Instruct`
- `Qwen/Qwen2.5-1.5B-Instruct`
- `sentence-transformers/all-MiniLM-L6-v2`

Model and embedding revisions are documented in Part D.

No paid language model API is required for the implemented workflow.

Initial model acquisition may require internet access and local storage.
Subsequent inference can reuse existing model caches.

The Chroma retrieval store is a generated local resource and is intentionally
excluded from version control.

Initialise it from the committed help-centre dataset:

```bash
PYTHONPATH=. python -m scripts.partD_build_index
```

Expected result: the policy retrieval index is created or populated.

CPU inference:

```bash
export ZOMATO_LLM_DEVICE=cpu
```

Automatic device selection:

```bash
export ZOMATO_LLM_DEVICE=auto
```

Automatic selection uses Apple MPS when available and CPU otherwise.

### 3. Verify the Delivered API and Models

```bash
PYTHONPATH=. python tests/api_checks.py
```

Expected result:

```text
API acceptance checks: PASS
```

Exit status: 0.

This verifies mandatory API endpoints, model integrity, frozen feature
transformations, input validation, numerical prediction parity and
guardrail integration.

### 4. Verify the MLOps Quality Gates

```bash
PYTHONPATH=. python mlops/pipeline_gates.py
```

Expected result: all three quality gates pass; exit status 0.

Deliberately failing examples:

```bash
PYTHONPATH=. python mlops/pipeline_gates.py --simulate-constant-feature
PYTHONPATH=. python mlops/pipeline_gates.py --min-minority-share 0.10
```

Expected result: data-quality gate failure and exit status 1 for each
deliberately failing configuration.

### 5. Reproduce Monitoring

```bash
PYTHONPATH=. python tests/monitoring_benchmark.py
```

Expected result:

```text
200-request monitoring benchmark: PASS
```

The benchmark appends prediction events to the ignored local log file
and prints latency statistics and 20 sample JSONL records.

Runtime measurements vary between executions and hardware environments.

### 6. Reproduce Drift Detection

```bash
PYTHONPATH=. python mlops/drift.py
```

Expected result: no significant natural drift and significant simulated
drift in distance_km and weather.

### 7. Reproduce Responsible AI Evaluation

```bash
PYTHONPATH=. python scripts/partE_responsible_ai.py
```

Expected result:

```text
Fairness analysis completed.
Human oversight analysis completed.
```

The original saved cancellation predictions and training OOF threshold
sweep are reused without retraining.

### 8. Run the API

```bash
ZOMATO_LLM_DEVICE=cpu PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

    http://127.0.0.1:8000/docs

From another terminal, verify health:

```bash
curl -fsS http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

Metadata endpoint:

```bash
curl -fsS http://127.0.0.1:8000/info
```

### 9. Optional Docker Deployment

When Docker is available:

```bash
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

These commands were not executed during the capstone because Docker
was unavailable on the development machine.

A fresh container may require support model downloads and retrieval
index initialisation.

## Historical Experiment Reproduction — Parts A–D

The following commands document the major historical experiment stages
in dependency order.

Execute regeneration experiments in a separate disposable working copy.
Several scripts write to existing reports, model artefacts or experiment
logs. Do not execute them indiscriminately against the frozen submission.

Dedicated historical experiment logging scripts should not be rerun on
an already populated experiment log without checking for duplicate
experiment identifiers.

The complete reproduction of every exploratory configuration is not
available as a single automated command.

### Part A — Data Foundation

```bash
PYTHONPATH=. python data/generate_data.py
PYTHONPATH=. python -m scripts.partA_clean_and_audit
```

Expected result: reproducible synthetic datasets, 11,960 cleaned order
records and a 9,568/2,392 training/test split.

### Part B — Stage 1: ETA Regression

```bash
PYTHONPATH=. python -m scripts.partB_eta
PYTHONPATH=. python -m scripts.partB_eta_tuning
PYTHONPATH=. python -m scripts.partB_eta_selection
PYTHONPATH=. python -m scripts.partB_eta_final
PYTHONPATH=. python -m scripts.partB_eta_residuals
PYTHONPATH=. python -m scripts.partB_eta_artifact
```

Expected final result: selected Lasso model, approximately 4.914666
minutes test RMSE and independently verified model artefact.

### Part B — Stage 2: Cancellation Risk

```bash
PYTHONPATH=. python -m scripts.partB_cancel
PYTHONPATH=. python -m scripts.partB_cancel_tree
PYTHONPATH=. python -m scripts.partB_cancel_cv
PYTHONPATH=. python -m scripts.partB_cancel_threshold
PYTHONPATH=. python -m scripts.partB_cancel_final
PYTHONPATH=. python -m scripts.partB_cancel_shap
```

Expected final result: cost-sensitive default logistic regression,
selected threshold 0.10 and test average precision approximately
0.333625.

Historical tracking utilities are retained in scripts/log_cancel_cv.py,
scripts/log_cancel_threshold.py and scripts/log_cancel_final.py.

The full 91-candidate threshold sweep is available as a committed CSV.
The optional plotting script is not required for the text-only submission.

### Part B — Stage 3: Neural Challenger

```bash
PYTHONPATH=. python scripts/partB_neural_challenger.py
```

Expected result: neural cancellation classifier training, validation
and comparison with the classical classifier.

### Part C — Customer Intelligence

```bash
PYTHONPATH=. python -m scripts.partC_segmentation
PYTHONPATH=. python -m scripts.partC_anomaly
PYTHONPATH=. python -m scripts.partC_recommender
```

Expected outputs: customer segmentation and PCA results, anomaly
detection evaluation and restaurant recommendation evaluation.

### Part D — Support Assistant

```bash
PYTHONPATH=. python -m scripts.partD_triage
PYTHONPATH=. python -m scripts.partD_build_index
PYTHONPATH=. python -m scripts.partD_retrieval
PYTHONPATH=. python -m scripts.partD_threshold
PYTHONPATH=. python -m scripts.partD_grounding_experiment --model baseline
PYTHONPATH=. python -m scripts.partD_grounding_experiment --model challenger
PYTHONPATH=. python -m scripts.partD_generation_experiment --configuration A
PYTHONPATH=. python -m scripts.partD_generation_experiment --configuration B
PYTHONPATH=. python -m scripts.partD_generation_experiment --configuration C
PYTHONPATH=. python -m scripts.partD_guardrails
```

Expected outputs: triage, retrieval, threshold, grounding, generation and
guardrail evaluation results.

The earlier Part D README sections describe additional historical
profiling and optimisation commands and their limitations.

For D6, use the existing "Reproduce D6 Metrics" command in this README
to recompute judge scores and human-judge agreement from the frozen
evaluation records.

Expected D6 reproducibility result:

```text
D6 reproducibility: PASS
```

Do not overwrite the committed formal evaluation answers or independent
human grades. Human judgement cannot be automatically regenerated.

## Experiment Tracking and Version Control

The consolidated experiment log contains 109 records and 35 columns.

The original 97 historical records are preserved, with 12 additional
Part E evaluation and operational verification records.

Development took place on the main branch using meaningful version-control
checkpoints across the assignment development period.

Before the final Part E commit, the Git history contained 18 commits,
including 17 qualifying commits spanning 11 distinct development days.

The repository exceeds the assignment's minimum qualifying commit and
development-day requirements.

Prediction logs, generated Chroma storage, Python caches and local
virtual environments are excluded from Git.

## Project-Wide Limitations

The platform is an academic prototype developed using fictional data
and policies.

Important outstanding limitations include:

- No independent production validation of predictive models.
- Increased ETA error for longer deliveries and missing distance.
- Cancellation probability calibration not established.
- Geographic cancellation-decision disparities.
- Retrieval misses, contradictory support answers and false-positive
  guardrail decisions.
- Limited deterministic judge and human-judge agreement.
- No comprehensive production security or privacy certification.
- Docker image build and Linux container execution remain unverified.
- No concurrent production-scale performance validation.

The documented evaluations, model cards and risk register describe
these limitations explicitly.
