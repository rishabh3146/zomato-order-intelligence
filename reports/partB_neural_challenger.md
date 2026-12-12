# Part B — Stage 3: Neural-Network Challenger

## 1. Objective

Develop a PyTorch multilayer perceptron for cancellation risk classification and compare its predictive performance and business operating cost against the selected Stage 2 logistic regression classifier.

## 2. Task 17 — Neural-Network Architecture

The network reuses the fitted feature engineering and preprocessing components from `models/cancel_pipeline.joblib`.

The original training dataset contains 9,568 observations and produces a dense float32 feature matrix of shape `(9568, 31)`.

The 31 transformed features consist of 15 numeric features and 16 one-hot encoded categorical features.

### Architecture

| Layer | Output dimension | Trainable parameters |
|---|---:|---:|
| Input | 31 | 0 |
| Linear 1 | 64 | 2,048 |
| BatchNorm 1 | 64 | 128 |
| ReLU | 64 | 0 |
| Linear 2 | 32 | 2,080 |
| BatchNorm 2 | 32 | 64 |
| ReLU | 32 | 0 |
| Output linear | 1 | 33 |
| Total | | 4,353 |

All linear layers use He/Kaiming normal weight initialization with zero-initialized biases.

The final layer produces a single raw logit without batch normalization or activation. Sigmoid is applied during inference.

### Parameter Verification

Manual parameter calculation:

P = 64d + 2369

For d = 31:

P = 64 × 31 + 2369 = 4353

The manually calculated parameter count exactly matches PyTorch's trainable parameter count.

A forward pass using a batch of 256 observations produced 256 finite logits and valid sigmoid scores.

All architecture assertions passed.

## 3. Task 18 — Loss Function and Optimizer

Weighted binary cross-entropy was implemented using `BCEWithLogitsLoss`.

The neural training partition contains:

- Negative observations: 7,153
- Positive observations: 501
- Positive-class weight: 7153 / 501 = 14.277445

The positive-class weight was calculated exclusively from the neural training partition.

Adam was used with an initial learning rate of 0.001.

The model was trained on CPU using PyTorch 2.15.0.

## 4. Task 19 — DataLoader and Training Loop

The existing training dataset was divided into an 80:20 stratified training-validation split with random seed 42.

| Partition | Observations | Cancellation rate |
|---|---:|---:|
| Neural training | 7,654 | 6.5456% |
| Neural validation | 1,914 | 6.5308% |
| Original test | 2,392 | 6.5635% |

The DataLoader configuration used a batch size of 256, with training shuffle enabled and validation shuffle disabled.

The training loop performs gradient reset, forward propagation, loss calculation, backpropagation and optimizer update in sequence.

Validation uses evaluation mode and disabled gradient tracking.

A preliminary three-epoch smoke test verified that model parameters changed and that training and validation computations were numerically valid.

The final experiment was initialized independently from the smoke test.

## 5. Task 20 — Training Improvements

### Configuration

| Parameter | Value |
|---|---|
| Maximum epochs | 60 |
| Early-stopping metric | Validation average precision |
| Early-stopping patience | 8 |
| Scheduler | ReduceLROnPlateau |
| Scheduler mode | max |
| Scheduler patience | 3 |
| LR reduction factor | 0.5 |
| Minimum learning rate | 0.000001 |
| Random seed | 42 |

### Training Results

| Metric | Result |
|---|---:|
| Epochs completed | 31 |
| Best epoch | 23 |
| Best validation PR-AUC (AP) | 0.272559 |
| Training loss at best epoch | 0.803439 |
| Validation loss at best epoch | 1.101412 |
| Final training loss | 0.707800 |
| Final validation loss | 1.158806 |
| Final validation AP | 0.261749 |

The learning rate was reduced from 0.001 to 0.0005 after epoch 27 and from 0.0005 to 0.00025 after epoch 31.

The second reduction occurred immediately before early stopping, so no subsequent epoch used the final reduced learning rate.

Training stopped after eight consecutive epochs without improvement in validation average precision.

The increasing validation loss alongside decreasing training loss indicates overfitting. The selected checkpoint nevertheless corresponds to the highest validation average precision, consistent with the specified selection criterion.

Complete epoch-level loss, learning rate and validation AP records are available in `reports/partB_neural_training_history.csv`.

### Checkpoint Verification

The best model weights were saved to `models/cancel_mlp.pt`.

- Checkpoint size: 24,053 bytes
- Original validation AP: 0.272559
- Reloaded validation AP: 0.272559
- Maximum absolute validation logit difference: 0.0000000000
- Required absolute tolerance: 0.000001

The checkpoint was loaded into a fresh model instance. All checkpoint and logit-equivalence assertions passed.

## 6. Task 21 — Business-Cost Threshold Optimization

The Stage 2 business-cost function was reused:

Total cost = 120 × FN + 15 × FP

Cost per 1,000 orders = Total cost / N × 1000

Candidate thresholds ranged from 0.05 to 0.95 in increments of 0.01.

The neural-network threshold was selected exclusively from validation predictions.

Thresholds 0.61 and 0.62 achieved the same minimum validation cost of INR 10,185. The existing tie-breaking rule selects the highest equal-cost threshold.

Selected neural threshold: 0.62

Validation cost per 1,000 orders: INR 5,321.3166

The Stage 2 logistic regression threshold remained fixed at 0.10, previously selected using training out-of-fold predictions.

Both thresholds were frozen before the final test evaluation.

The complete threshold sweep is available in `reports/partB_neural_threshold_sweep.csv`.

## 7. Final Held-Out Test Comparison

Both models were evaluated on the same 2,392 test observations.

PR-AUC is reported using average precision, consistent with Stage 2.

| Metric | Logistic Regression | PyTorch MLP |
|---|---:|---:|
| Threshold | 0.10 | 0.62 |
| PR-AUC (AP) | 0.333625 | 0.257001 |
| Precision | 0.213953 | 0.225131 |
| Recall | 0.585987 | 0.547771 |
| F1-score | 0.313458 | 0.319109 |
| True negatives | 1,897 | 1,939 |
| False positives | 338 | 296 |
| False negatives | 65 | 71 |
| True positives | 92 | 86 |
| Total cost (INR) | 12,870 | 12,960 |
| Cost per 1,000 orders (INR) | 5,380.4348 | 5,418.0602 |

The Stage 2 baseline reproduced its previously reported performance.

Relative to logistic regression, the MLP reduced false positives by 42 but increased false negatives by six. This resulted in an additional test operating cost of INR 90.

The MLP achieved slightly higher precision and F1-score but lower average precision and recall.

## 8. Deployment Recommendation

Deploy the Stage 2 logistic regression model with its optimized threshold of 0.10. It achieves higher test PR-AUC (0.3336 versus 0.2570), higher recall (0.5860 versus 0.5478), and lower business cost per 1,000 orders (INR 5,380.43 versus INR 5,418.06). Although the neural network provides slightly better precision and F1-score, these improvements do not compensate for its weaker ranking performance and additional missed cancellations. Logistic regression also offers greater interpretability and simpler deployment, monitoring and maintenance. Retain the PyTorch MLP as an experimental challenger rather than the production classifier. Further neural-network development should be evaluated using new validation data rather than tuning against the existing test results.

## 9. Methodological Limitations

The assignment requires reuse of the fitted Stage 2 preprocessing pipeline. Consequently, its imputation, scaling, encoding and restaurant-frequency statistics were fitted using the complete original training dataset, including observations subsequently assigned to neural validation.

This introduces a preprocessing-related limitation to the independence of neural validation. The original test dataset was excluded from preprocessing fitting and neural model training.

The logistic regression classifier was fitted on 9,568 training observations, whereas the neural network was fitted on 7,654 observations with 1,914 reserved for validation.

The neural network uses positive-class-weighted binary cross-entropy. Its sigmoid outputs should therefore be interpreted as cancellation risk scores rather than assumed to be calibrated probabilities.

The operating cost difference is small and is based on a single held-out test dataset. No statistical significance or guaranteed production savings are claimed.

## 10. Reproducibility and Artefacts

Run from the repository root:

`python scripts/partB_neural_challenger.py`

### Implementation

- `src/neural_challenger.py`
- `scripts/partB_neural_challenger.py`

### Model Artefacts

- `models/cancel_mlp.pt`
- `models/cancel_mlp_threshold.json`
- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`

### Evaluation Artefacts

- `reports/partB_neural_training_history.csv`
- `reports/partB_neural_threshold_sweep.csv`
- `reports/partB_neural_comparison.csv`
- `reports/partB_neural_test_predictions.csv`
- `experiments/experiment_log.csv`

## 11. Conclusion

All five Stage 3 tasks were implemented and quantitatively verified. The neural challenger was successfully trained, checkpointed, reloaded and compared against the Stage 2 champion.

Logistic regression remains the selected cancellation risk classifier for subsequent system integration.