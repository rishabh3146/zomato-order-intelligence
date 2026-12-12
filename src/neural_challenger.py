import pandas as pd

from src.cancel_threshold import (
    evaluate_threshold,
    sweep_thresholds,
    validate_threshold_sweep,
    select_optimal_threshold
)
from copy import deepcopy
import random

import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

from torch.utils.data import (
    TensorDataset,
    DataLoader
)


RANDOM_STATE = 42


def set_random_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CancellationMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

        self.initialize_weights()

    def initialize_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):

                nn.init.kaiming_normal_(
                    layer.weight,
                    mode="fan_in",
                    nonlinearity="relu"
                )

                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x).squeeze(-1)


def calculate_manual_parameters(input_dim):

    counts = {
        "Linear 1": input_dim * 64 + 64,
        "BatchNorm 1": 64 * 2,
        "Linear 2": 64 * 32 + 32,
        "BatchNorm 2": 32 * 2,
        "Output": 32 * 1 + 1
    }

    return counts


def verify_parameter_count(model, input_dim):

    manual_counts = calculate_manual_parameters(
        input_dim
    )

    manual_total = sum(manual_counts.values())

    pytorch_total = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nManual parameter calculation")
    print("-" * 45)

    for layer, count in manual_counts.items():
        print(f"{layer}: {count}")

    print("\nManual total:", manual_total)
    print("PyTorch total:", pytorch_total)

    assert manual_total == pytorch_total

    print("Parameter count assertion passed.")

    return manual_total

def prepare_dataloaders(
    X,
    y,
    batch_size=256
):

    y = np.asarray(y, dtype=np.float32)

    assert len(X) == len(y)
    assert set(np.unique(y)) == {0, 1}

    indices = np.arange(len(y))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    assert len(
        np.intersect1d(train_idx, val_idx)
    ) == 0

    assert len(train_idx) + len(val_idx) == len(y)

    X_train = torch.from_numpy(X[train_idx])
    X_val = torch.from_numpy(X[val_idx])

    y_train = torch.from_numpy(y[train_idx])
    y_val = torch.from_numpy(y[val_idx])

    train_dataset = TensorDataset(
        X_train,
        y_train
    )

    val_dataset = TensorDataset(
        X_val,
        y_val
    )

    generator = torch.Generator()

    generator.manual_seed(RANDOM_STATE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    assert abs(
        y_train.mean().item() -
        y_val.mean().item()
    ) < 0.005

    assert len(train_dataset) == len(train_idx)
    assert len(val_dataset) == len(val_idx)

    assert len(train_dataset) % batch_size != 1

    print("\nTraining and validation split")
    print("-" * 45)

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    print(
        "Training cancellation rate:",
        round(y_train.mean().item(), 6)
    )

    print(
        "Validation cancellation rate:",
        round(y_val.mean().item(), 6)
    )

    print("Batch size:", batch_size)
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    print("\nDataLoader assertions passed.")

    return train_loader, val_loader, y_train

def build_training_components(
    model,
    y_train,
    learning_rate=0.001
):

    n_positive = int(
        (y_train == 1).sum().item()
    )

    n_negative = int(
        (y_train == 0).sum().item()
    )

    assert n_positive > 0
    assert n_negative > 0

    assert (
        n_positive + n_negative
    ) == len(y_train)

    positive_weight = torch.tensor(
        n_negative / n_positive,
        dtype=torch.float32
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    print("\nLoss and optimizer configuration")
    print("-" * 45)

    print("Negative observations:", n_negative)
    print("Positive observations:", n_positive)

    print(
        "Positive class weight:",
        round(positive_weight.item(), 6)
    )

    print("Loss:", type(criterion).__name__)
    print("Optimizer:", type(optimizer).__name__)
    print("Learning rate:", learning_rate)

    assert torch.isclose(
        criterion.pos_weight,
        torch.tensor(n_negative / n_positive)
    )

    print("\nLoss configuration assertions passed.")

    return criterion, optimizer

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for X_batch, y_batch in train_loader:

        # Step 1: Reset gradients
        optimizer.zero_grad()

        # Step 2: Forward pass
        logits = model(X_batch)

        # Step 3: Calculate loss
        loss = criterion(logits, y_batch)

        assert torch.isfinite(loss).item()

        # Step 4: Backpropagation
        loss.backward()

        # Step 5: Update parameters
        optimizer.step()

        batch_size = len(y_batch)

        total_loss += loss.item() * batch_size

        total_samples += batch_size

    assert total_samples == len(
        train_loader.dataset
    )

    epoch_loss = total_loss / total_samples

    assert np.isfinite(epoch_loss)

    return epoch_loss

def evaluate_network(
    model,
    data_loader,
    criterion
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_logits = []
    all_targets = []

    with torch.no_grad():

        for X_batch, y_batch in data_loader:

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch
            )

            assert torch.isfinite(loss).item()

            batch_size = len(y_batch)

            total_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

            all_logits.append(
                logits.cpu()
            )

            all_targets.append(
                y_batch.cpu()
            )

    logits = torch.cat(all_logits)

    targets = torch.cat(
        all_targets
    ).numpy()

    probabilities = torch.sigmoid(
        logits
    ).numpy()

    assert total_samples == len(
        data_loader.dataset
    )

    assert len(probabilities) == len(targets)

    assert np.isfinite(probabilities).all()

    assert np.all(
        (probabilities >= 0)
        & (probabilities <= 1)
    )

    average_precision = average_precision_score(
        targets,
        probabilities
    )

    assert 0 <= average_precision <= 1

    return {
        "loss": total_loss / total_samples,
        "average_precision": average_precision,
        "logits": logits.numpy(),
        "probabilities": probabilities,
        "targets": targets
    }


def train_with_early_stopping(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    max_epochs=60,
    patience=8
):

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3,
            threshold=0.0,
            min_lr=1e-6
        )
    )

    best_ap = float("-inf")
    best_epoch = None
    best_state = None
    best_logits = None

    epochs_without_improvement = 0

    history = []

    print("\nTask 20: Full Neural Network Training")
    print("=" * 85)

    for epoch in range(1, max_epochs + 1):

        learning_rate = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_metrics = evaluate_network(
            model,
            val_loader,
            criterion
        )

        val_loss = val_metrics["loss"]

        val_ap = val_metrics["average_precision"]

        improved = val_ap > best_ap

        if improved:

            best_ap = val_ap
            best_epoch = epoch

            best_state = deepcopy(
                model.state_dict()
            )

            best_logits = (
                val_metrics["logits"].copy()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        scheduler.step(val_ap)

        next_learning_rate = (
            optimizer.param_groups[0]["lr"]
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_average_precision": val_ap,
            "learning_rate": learning_rate,
            "next_learning_rate": next_learning_rate,
            "improved": improved,
            "epochs_without_improvement":
                epochs_without_improvement
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Train loss: {train_loss:.6f} | "
            f"Val loss: {val_loss:.6f} | "
            f"Val AP: {val_ap:.6f} | "
            f"LR: {learning_rate:.6f}"
            f"{' | BEST' if improved else ''}"
        )

        if next_learning_rate < learning_rate:

            print(
                f"Learning rate reduced: "
                f"{learning_rate:.6f} -> "
                f"{next_learning_rate:.6f}"
            )

        if epochs_without_improvement >= patience:

            print(
                f"\nEarly stopping triggered "
                f"at epoch {epoch}."
            )

            break

    assert best_state is not None
    assert best_epoch is not None
    assert best_logits is not None

    assert 1 <= len(history) <= max_epochs

    assert best_ap == max(
        row["val_average_precision"]
        for row in history
    )

    assert history[best_epoch - 1]["improved"]

    model.load_state_dict(best_state)

    restored_metrics = evaluate_network(
        model,
        val_loader,
        criterion
    )

    np.testing.assert_allclose(
        restored_metrics["logits"],
        best_logits,
        atol=1e-6,
        rtol=0
    )

    assert np.isclose(
        restored_metrics["average_precision"],
        best_ap
    )

    print("\nTraining summary")
    print("-" * 45)

    print("Epochs completed:", len(history))
    print("Best epoch:", best_epoch)
    print("Best validation AP:", round(best_ap, 6))

    print(
        "Early stopping triggered:",
        epochs_without_improvement >= patience
    )

    print("Best model restoration verified.")

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_ap": best_ap,
        "best_state": best_state,
        "best_logits": best_logits,
        "early_stopped":
            epochs_without_improvement >= patience
    }

def save_and_verify_checkpoint(
    training_result,
    input_dim,
    val_loader,
    criterion,
    checkpoint_path
):

    torch.save(
        training_result["best_state"],
        checkpoint_path
    )

    fresh_model = CancellationMLP(
        input_dim
    )

    saved_state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    fresh_model.load_state_dict(
        saved_state,
        strict=True
    )

    reloaded_metrics = evaluate_network(
        fresh_model,
        val_loader,
        criterion
    )

    original_logits = (
        training_result["best_logits"]
    )

    reloaded_logits = (
        reloaded_metrics["logits"]
    )

    max_difference = float(
        np.max(
            np.abs(
                original_logits -
                reloaded_logits
            )
        )
    )

    np.testing.assert_allclose(
        original_logits,
        reloaded_logits,
        atol=1e-6,
        rtol=0
    )

    assert np.isclose(
        reloaded_metrics["average_precision"],
        training_result["best_ap"]
    )

    assert checkpoint_path.exists()

    print("\nCheckpoint verification")
    print("=" * 45)

    print("Checkpoint path:", checkpoint_path)

    print(
        "Checkpoint size (bytes):",
        checkpoint_path.stat().st_size
    )

    print(
        "Original validation AP:",
        round(training_result["best_ap"], 6)
    )

    print(
        "Reloaded validation AP:",
        round(
            reloaded_metrics["average_precision"],
            6
        )
    )

    print(
        "Maximum absolute logit difference:",
        f"{max_difference:.10f}"
    )

    print("Fresh model checkpoint reload passed.")
    print("Validation logit equivalence passed.")

    return fresh_model, reloaded_metrics

def optimize_neural_threshold(
    validation_metrics
):

    targets = validation_metrics["targets"]

    probabilities = (
        validation_metrics["probabilities"]
    )

    print("\nTask 21: Neural Threshold Optimization")
    print("=" * 60)

    sweep = sweep_thresholds(
        targets,
        probabilities
    )

    validate_threshold_sweep(sweep)

    best = select_optimal_threshold(sweep)

    threshold = float(best["threshold"])

    print("\nFive lowest-cost thresholds")
    print("-" * 60)

    print(
        sweep.sort_values(
            by=["total_cost_inr", "threshold"],
            ascending=[True, False]
        ).head(5).round(4).to_string(
            index=False
        )
    )

    assert 0.05 <= threshold <= 0.95

    assert best["total_cost_inr"] == (
        sweep["total_cost_inr"].min()
    )

    print("\nNeural threshold selection passed.")
    print("Threshold selected using validation only.")

    return threshold, sweep, best

def compare_cancellation_models(
    baseline_pipeline,
    neural_model,
    X_test,
    y_test,
    X_test_processed,
    baseline_threshold,
    neural_threshold
):

    y_test = np.asarray(
        y_test,
        dtype=np.int64
    )

    assert len(X_test) == len(y_test)

    assert len(X_test_processed) == len(y_test)

    assert set(np.unique(y_test)) == {0, 1}

    assert list(
        baseline_pipeline.classes_
    ) == [0, 1]

    # Stage 2 predictions
    baseline_probabilities = (
        baseline_pipeline.predict_proba(
            X_test
        )[:, 1]
    )

    # Stage 3 predictions
    neural_model.eval()

    X_tensor = torch.from_numpy(
        X_test_processed
    )

    with torch.no_grad():

        neural_logits = neural_model(
            X_tensor
        )

        neural_probabilities = torch.sigmoid(
            neural_logits
        ).numpy()

    assert len(baseline_probabilities) == len(y_test)

    assert len(neural_probabilities) == len(y_test)

    assert np.isfinite(
        neural_probabilities
    ).all()

    baseline_metrics = evaluate_threshold(
        y_test,
        baseline_probabilities,
        baseline_threshold
    )

    neural_metrics = evaluate_threshold(
        y_test,
        neural_probabilities,
        neural_threshold
    )

    baseline_ap = average_precision_score(
        y_test,
        baseline_probabilities
    )

    neural_ap = average_precision_score(
        y_test,
        neural_probabilities
    )

    comparison = pd.DataFrame([
        {
            "model": "Logistic Regression",
            "average_precision": baseline_ap,
            **baseline_metrics
        },
        {
            "model": "PyTorch MLP",
            "average_precision": neural_ap,
            **neural_metrics
        }
    ])

    assert not comparison.isna().any().any()

    assert comparison["average_precision"].between(
        0, 1
    ).all()

    total_orders = (
        comparison["tn"]
        + comparison["fp"]
        + comparison["fn"]
        + comparison["tp"]
    )

    assert (total_orders == len(y_test)).all()

    assert (
        comparison["fn"] + comparison["tp"]
    ).nunique() == 1

    assert (
        comparison["tn"] + comparison["fp"]
    ).nunique() == 1

    return comparison, (
        baseline_probabilities
    ), neural_probabilities