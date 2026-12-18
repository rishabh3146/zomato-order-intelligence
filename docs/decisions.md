# Architectural Decisions and Risk Register

## Project Information

- Project: Zomato Order Intelligence Platform
- Scope: Parts A–E
- Documentation date: 18 December 2026
- Environment: macOS ARM64, Python 3.11.18
- Purpose: Record significant architectural decisions, their consequences
  and outstanding system risks.

## 1. Architectural Decision Records

### ADR-001 — Serve Complete Fitted Prediction Pipelines

**Status:** Accepted and implemented.

**Context**

The ETA and cancellation models require feature engineering, training-derived
restaurant frequency mappings, missing-value imputation and categorical
encoding before prediction.

Reimplementing preprocessing independently in the serving layer could
introduce training-serving inconsistencies.

**Decision**

Serialise and serve the complete fitted scikit-learn pipelines.

Load the pipelines once during FastAPI application startup and reuse them
for subsequent prediction requests.

Preserve the existing feature-building functions and frozen training
frequency mappings.

**Consequences**

- Reduced duplication between training and serving.
- Consistent preprocessing across offline and API predictions.
- Reduced repeated model-loading overhead.
- Dependence on compatible Python and scikit-learn versions.
- Continued dependence on restaurant metadata and model artefact integrity.

**Verification**

Model loading, transformed feature counts, model integrity checks and
offline/API prediction parity were verified during Part E.

---

### ADR-002 — Cost-Sensitive Cancellation Decisions with Human Oversight

**Status:** Accepted. Binary threshold implemented; intervention policy proposed.

**Context**

Cancellation is an imbalanced classification task. Accuracy alone does not
adequately represent the operational consequences of missed cancellations.

The assignment applies a higher cost to false negatives than false positives.

**Decision**

Use the frozen cancellation threshold of 0.10, selected by minimising
classification cost using training-only out-of-fold predictions.

For the proposed human oversight policy, divide flagged orders into medium
and high-risk bands using an upper threshold of 0.41.

The upper threshold is selected from existing training OOF results using
a proposed minimum precision target of 50%.

**Consequences**

- Lower estimated classification cost than the default threshold of 0.50.
- Increased cancellation recall, accompanied by additional false positives.
- Human review can be prioritised for higher-risk orders.
- The high-risk threshold does not replace the deployed binary decision rule.
- Customer contact costs and intervention effectiveness remain unknown.
- Geographic disparities require further investigation.

**Verification**

Part B threshold evaluation, Part E threshold boundary tests, fairness
evaluation and human oversight workload calculations were completed.

Automated customer contact is outside the implemented scope.

---

### ADR-003 — Guarded Retrieval-Augmented Support Assistant

**Status:** Accepted and implemented, with documented limitations.

**Context**

A standalone language model may generate unsupported policy claims,
contradictory answers or responses to adversarial instructions.

Local inference resources are also constrained by the development machine.

**Decision**

Retain the final Part D support architecture combining dense retrieval,
BM25 retrieval, reranking, evidence verification, grounded answer generation,
threshold-based refusal, security guardrails and output sanitisation.

Prefer the evaluated local inference configuration rather than introducing
paid external model dependencies.

**Consequences**

- Answers can reference verified help-centre document identifiers.
- Unsupported or blocked requests can receive refusal responses.
- Retrieval, verification and guardrails introduce additional latency.
- Guardrail false positives can incorrectly block legitimate requests.
- Retrieved evidence does not guarantee a correct generated answer.
- Model availability and local hardware affect response times.

**Verification**

Part D retrieval, generation, guardrail and formal evaluation results
are retained without alteration.

Part E verifies API integration and safe refusal for blocked or unavailable
support processing.

No post-D6 optimisation was performed.

---

### ADR-004 — Privacy-Aware Prediction Monitoring

**Status:** Accepted and implemented.

**Context**

Prediction services require operational visibility, but retaining raw
request bodies can expose sensitive customer or order information.

**Decision**

Record prediction events as JSONL entries using a fixed field allowlist.

Include timestamp, model version, endpoint, prediction, confidence,
latency, HTTP status and cancellation flag.

Exclude raw request bodies, customer identifiers and support questions.

Maintain process-local counters, a rolling cancellation flagged-share
gauge and latency percentile statistics.

**Consequences**

- Prediction behaviour and failures can be monitored.
- Reduced exposure of raw user information.
- Logging provides traceability to deployed model versions.
- In-memory monitoring statistics reset when the application restarts.
- Logs still require suitable access control and retention policies.
- The ETA confidence value is a historical aggregate reliability measure,
  not an individual prediction probability.
- A log-write failure may affect request availability.

**Verification**

Synthetic monitoring checks, real prediction logging, validation failures,
simulated inference failures and a 200-request benchmark were completed.

The log field allowlist and Git exclusions were verified.

---

### ADR-005 — Explicit Quality Gates and Drift Investigation

**Status:** Accepted and implemented.

**Context**

A model may load successfully while producing invalid outputs or failing
required performance and data-quality conditions.

Changes in operational data distributions may also reduce model reliability.

**Decision**

Implement explicit data-quality, model-quality and output-quality gates.

Use non-zero process exit status when mandatory gates fail.

Monitor numerical features using KS statistics and PSI, together with
categorical PSI for weather.

Use distribution changes as investigation signals rather than automatic
authorisation to retrain or replace models.

**Consequences**

- Invalid model candidates can be detected before deployment.
- Gate failures provide explicit reasons for rejection.
- Natural and simulated data drift can be distinguished.
- Quantile-based PSI may lose sensitivity for discrete features with
  duplicate quantile boundaries.
- Drift does not necessarily establish degraded prediction performance.
- Labelled recent observations are required to assess actual deterioration.

**Verification**

Passing and deliberately failing quality-gate scenarios were verified.

Drift testing detected the simulated distance and weather shifts while
preserving the original datasets.

The single-bin PSI limitation was demonstrated using a separate synthetic
test case.

---

### ADR-006 — Lightweight and Reproducible API Packaging

**Status:** Configuration implemented; local deployment verified.

**Context**

The application must be reproducible outside the original development
environment.

The development machine uses macOS ARM64 and does not have Docker installed.

**Decision**

Maintain pinned Python dependencies and provide a Dockerfile based on
Python 3.11 slim.

Use a CPU-oriented inference configuration and exclude local caches,
virtual environments, logs and Chroma storage from the Docker build context.

Verify the application using the assignment-permitted local Uvicorn
alternative when Docker execution is unavailable.

**Consequences**

- Provides an explicit container deployment configuration.
- Retains the required predictive model resources.
- Reduces unnecessary local artefacts entering the build context.
- Container dependency resolution and Linux native-library compatibility
  remain unverified.
- A fresh support deployment may require retrieval-index initialisation
  and model downloads.
- The Python base image is not pinned by image digest.

**Verification**

Pinned dependency validation, static packaging checks and live local HTTP
verification passed.

Docker image building and container runtime testing were not executed.

---

## 2. Risk Register

Likelihood and impact ratings are qualitative engineering assessments,
not statistically estimated probabilities.

Residual risks remain open unless the relevant mitigation and production
validation have been completed.

| ID | Risk | Likelihood | Impact | Existing controls and proposed mitigation | Status |
|---|---|---|---|---|---|
| R01 | Training on synthetic data may limit real-world generalisation | High | High | Document data limitations; require representative independent production validation before deployment | Open |
| R02 | Training-serving preprocessing inconsistency | Low | High | Serve fitted pipelines, preserve training mappings and verify offline/API prediction parity | Mitigated |
| R03 | Incorrect ETA when delivery distance is missing | Medium | High | Document missing-distance RMSE of 13.793329 minutes; require valid API input and investigate missingness | Partially mitigated |
| R04 | Unnecessary cancellation-risk interventions | High | Medium | Preserve cost-sensitive threshold; introduce proposed message and human-review bands; monitor false positives | Open |
| R05 | Geographic cancellation decision disparities | Medium | High | Report disparate impact ratio of 0.679710; investigate subgroup calibration, data coverage and alternative operating points | Open |
| R06 | Prompt injection or disclosure attempts | Medium | High | Two-level input security, guarded routing, output sanitisation and refusal behaviour | Partially mitigated |
| R07 | Incorrect or contradictory support answers | High | High | Retrieval, evidence verification and refusal controls; require improved grounding evaluation and human escalation before production use | Open |
| R08 | Legitimate support requests blocked by security guardrails | Medium | Medium | Report observed false positives and D6 incorrectly stopped legitimate questions; evaluate mitigation on independent benign examples | Open |
| R09 | Sensitive information exposed through application logs | Medium | High | Fixed prediction-log allowlist, no raw request bodies, no customer identifiers, Git exclusions; require access and retention controls | Partially mitigated |
| R10 | Distribution changes reduce model performance | Medium | High | PSI and KS monitoring, quality gates and investigation using recent labelled observations | Partially mitigated |
| R11 | Single-bin PSI fails to detect discrete-feature drift | Medium | Medium | Report effective bin counts, retain KS statistics and consider categorical PSI for binary features in production | Open |
| R12 | Model or retrieval resources unavailable | Medium | High | Startup resource checks, model integrity verification and safe support refusal when processing fails | Partially mitigated |
| R13 | Linux container build or runtime incompatibility | Unknown | High | Dockerfile and dependency configuration provided; local Uvicorn verified; execute a real Docker build and runtime test when available | Open |
| R14 | Monitoring counters reset or logs grow indefinitely | Medium | Medium | Process-local metrics and JSONL persistence implemented; future production deployment should add log rotation and external monitoring | Open |
| R15 | Predictions used for automatic adverse customer decisions | Medium | High | Model cards restrict intended use; proposed human oversight; prohibit service denial or punitive action based solely on predictions | Open |
| R16 | Evaluation reuse creates overly optimistic performance claims | Medium | Medium | Preserve frozen configurations, distinguish development and held-out results, document limitations and require fresh independent evaluation | Open |

## 3. Risk Review and Escalation

High-impact risks should receive priority during any future production
deployment assessment.

Invalid model outputs or failed mandatory quality gates should prevent
deployment of the affected model.

Significant distribution changes should trigger additional investigation
rather than immediate automatic retraining.

Incorrect or contradictory support responses, repeated legitimate-request
refusals and suspected information disclosure should be reviewed before
expanding support coverage.

The current project establishes a reproducible academic prototype, not a
production safety, privacy or fairness certification.

## 4. Supporting Evidence

- `reports/partB_eta_model.md`
- `reports/partB_cancel_risk.md`
- `reports/partD_support_assistant.md`
- `reports/partD_formal_evaluation.csv`
- `reports/partD_human_evaluation.csv`
- `reports/partE_serving_and_responsible_ai.md`
- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`
- `docs/verification_log.md`
- `experiments/experiment_log.csv`
