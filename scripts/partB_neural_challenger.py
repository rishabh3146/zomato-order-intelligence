import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.cancel_models import (
    prepare_classification_data
)

from src.neural_challenger import (
    CancellationMLP,
    set_random_seed,
    verify_parameter_count,
    prepare_dataloaders,
    build_training_components,
    train_one_epoch,
    evaluate_network,
    train_with_early_stopping,
    save_and_verify_checkpoint,
    optimize_neural_threshold,
    compare_cancellation_models
)


def main():

    print("Part B - Stage 3")
    print("Task 17: Neural Network Architecture")

    set_random_seed()

    train = pd.read_csv(
        ROOT / "data/train.csv"
    )

    X_train, y_train = (
        prepare_classification_data(train)
    )

    pipeline = joblib.load(
        ROOT / "models/cancel_pipeline.joblib"
    )

    assert list(pipeline.named_steps) == [
        "features",
        "preprocessor",
        "model"
    ]

    fitted_preprocessing = pipeline[:-1]

    X_processed = fitted_preprocessing.transform(
        X_train
    )

    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    X_processed = np.asarray(
        X_processed,
        dtype=np.float32
    )

    feature_names = (
        pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    assert X_processed.ndim == 2

    assert len(X_processed) == len(y_train)

    assert np.isfinite(X_processed).all()

    assert X_processed.shape[1] == len(
        feature_names
    )

    assert X_processed.shape[1] == (
        pipeline.named_steps["model"].n_features_in_
    )

    input_dim = X_processed.shape[1]

    print("\nPreprocessing verification")
    print("-" * 45)

    print("Original shape:", X_train.shape)
    print("Processed shape:", X_processed.shape)
    print("Data type:", X_processed.dtype)
    print("Input dimension:", input_dim)

    print("\nTransformed feature names:")

    for index, name in enumerate(
        feature_names,
        start=1
    ):
        print(f"{index}. {name}")

    print("\nPreprocessing assertions passed.")

    model = CancellationMLP(input_dim)

    print("\nNeural network architecture")
    print("-" * 45)

    print(model)

    verify_parameter_count(
        model,
        input_dim
    )

    model.eval()

    sample = torch.from_numpy(
        X_processed[:256]
    )

    with torch.no_grad():

        logits = model(sample)

        probabilities = torch.sigmoid(logits)

    assert logits.shape == (256,)

    assert torch.isfinite(logits).all()

    assert torch.isfinite(probabilities).all()

    assert torch.all(
        (probabilities >= 0)
        & (probabilities <= 1)
    )

    print("\nForward pass verification")
    print("-" * 45)

    print("Input shape:", sample.shape)
    print("Logit shape:", logits.shape)
    print("Probability shape:", probabilities.shape)

    print("\nFirst five probabilities:")
    print(probabilities[:5])

    print("\nForward pass assertions passed.")
    print("Task 17 architecture verification completed.")

    print("\nTask 18: Loss and Optimizer")
    print("Task 19: DataLoader and Training Loop")

    train_loader, val_loader, y_mlp_train = (
        prepare_dataloaders(
            X_processed,
            y_train,
            batch_size=256
        )
    )

    criterion, optimizer = (
        build_training_components(
            model,
            y_mlp_train,
            learning_rate=0.001
        )
    )

    print("\nTraining-loop smoke test")
    print("=" * 55)

    initial_metrics = evaluate_network(
        model,
        val_loader,
        criterion
    )

    print(
        "Initial validation loss:",
        round(initial_metrics["loss"], 6)
    )

    print(
        "Initial validation PR-AUC (AP):",
        round(
            initial_metrics["average_precision"],
            6
        )
    )

    parameters_before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    for epoch in range(1, 4):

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

        print(
            f"Epoch {epoch:02d} | "
            f"Train loss: {train_loss:.6f} | "
            f"Val loss: {val_metrics['loss']:.6f} | "
            f"Val PR-AUC: "
            f"{val_metrics['average_precision']:.6f}"
        )

    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            parameters_before,
            model.parameters()
        )
    )

    print("\nModel parameter update verified.")
    print("Training-loop assertions passed.")

    print("\nTask 18 completed.")
    print("Task 19 completed.")
    print("Test dataset has not been accessed.")

    # Start the final experiment from scratch.
    # Do not continue from the smoke-test weights.

    set_random_seed()

    model = CancellationMLP(
        input_dim
    )

    train_loader, val_loader, y_mlp_train = (
        prepare_dataloaders(
            X_processed,
            y_train,
            batch_size=256
        )
    )

    criterion, optimizer = (
        build_training_components(
            model,
            y_mlp_train,
            learning_rate=0.001
        )
    )

    training_result = train_with_early_stopping(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        max_epochs=60,
        patience=8
    )

    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"

    models_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (
        models_dir / "cancel_mlp.pt"
    )

    reloaded_model, reloaded_metrics = (
        save_and_verify_checkpoint(
            training_result,
            input_dim,
            val_loader,
            criterion,
            checkpoint_path
        )
    )

    history_df = pd.DataFrame(
        training_result["history"]
    )

    history_path = (
        reports_dir /
        "partB_neural_training_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    assert history_path.exists()

    assert not history_df.isna().any().any()

    assert history_df["epoch"].is_unique

    assert np.isfinite(
        history_df.select_dtypes(
            include=[np.number]
        ).to_numpy()
    ).all()

    assert np.all(
        np.diff(
            history_df["learning_rate"]
        ) <= 0
    )

    print("\nTraining history saved:")
    print(history_path)

    print("Training history assertions passed.")

    print("\nTask 20 completed.")
    print("Test dataset has not been accessed.")

    # Task 21: Select threshold before accessing test data.

    neural_threshold, threshold_sweep, best_threshold = (
        optimize_neural_threshold(
            reloaded_metrics
        )
    )

    threshold_sweep_path = (
        reports_dir /
        "partB_neural_threshold_sweep.csv"
    )

    threshold_sweep.to_csv(
        threshold_sweep_path,
        index=False
    )

    baseline_threshold_path = (
        models_dir / "cancel_threshold.json"
    )

    with baseline_threshold_path.open(
        encoding="utf-8"
    ) as file:

        baseline_config = json.load(file)

    baseline_threshold = float(
        baseline_config["threshold"]
    )

    neural_config = {
        "model": "PyTorch MLP",
        "input_dim": input_dim,
        "hidden_layers": [64, 32],
        "threshold": neural_threshold,
        "decision_rule": "probability > threshold",
        "selection_method":
            "Minimum validation business cost",
        "false_negative_cost_inr": int(
            baseline_config["false_negative_cost_inr"]
        ),
        "false_positive_cost_inr": int(
            baseline_config["false_positive_cost_inr"]
        ),
        "threshold_grid":
            baseline_config["threshold_grid"],
        "random_state": 42,
        "validation_size": 0.2,
        "best_epoch": int(
            training_result["best_epoch"]
        ),
        "best_validation_ap": float(
            training_result["best_ap"]
        ),
        "validation_cost_per_1000": float(
            best_threshold["cost_per_1000"]
        ),
        "positive_class_weight": float(
            criterion.pos_weight.item()
        ),
        "checkpoint": "models/cancel_mlp.pt",
        "preprocessing_artifact":
            "models/cancel_pipeline.joblib",
        "data_version":
            baseline_config["data_version"]
    }

    neural_threshold_path = (
        models_dir /
        "cancel_mlp_threshold.json"
    )

    neural_threshold_path.write_text(
        json.dumps(
            neural_config,
            indent=4
        ) + "\n",
        encoding="utf-8"
    )

    assert neural_threshold_path.exists()

    print("\nNeural threshold artefact saved:")
    print(neural_threshold_path)

    print("\nThresholds frozen before test evaluation.")
    print("Logistic threshold:", baseline_threshold)
    print("Neural threshold:", neural_threshold)

    print("\nFinal Held-out Test Evaluation")
    print("=" * 65)

    test = pd.read_csv(
        ROOT / "data/test.csv"
    )

    X_test, y_test = (
        prepare_classification_data(test)
    )

    assert len(test) == 2392

    assert set(
        train["order_id"]
    ).isdisjoint(
        test["order_id"]
    )

    X_test_processed = (
        fitted_preprocessing.transform(
            X_test
        )
    )

    if hasattr(X_test_processed, "toarray"):

        X_test_processed = (
            X_test_processed.toarray()
        )

    X_test_processed = np.asarray(
        X_test_processed,
        dtype=np.float32
    )

    assert X_test_processed.shape == (
        len(test),
        input_dim
    )

    assert np.isfinite(
        X_test_processed
    ).all()

    comparison, baseline_probs, neural_probs = (
        compare_cancellation_models(
            pipeline,
            reloaded_model,
            X_test,
            y_test,
            X_test_processed,
            baseline_threshold,
            neural_threshold
        )
    )

    comparison_path = (
        reports_dir /
        "partB_neural_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    display_columns = [
        "model",
        "threshold",
        "average_precision",
        "precision",
        "recall",
        "f1",
        "cost_per_1000"
    ]

    print("\nFinal Model Comparison")
    print("=" * 100)

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    baseline = comparison.iloc[0]

    challenger = comparison.iloc[1]

    ap_difference = (
        challenger["average_precision"]
        - baseline["average_precision"]
    )

    cost_savings = (
        baseline["cost_per_1000"]
        - challenger["cost_per_1000"]
    )

    print("\nChallenger Performance Difference")
    print("-" * 55)

    print(
        f"PR-AUC difference: "
        f"{ap_difference:+.6f}"
    )

    print(
        f"Recall difference: "
        f"{challenger['recall'] - baseline['recall']:+.6f}"
    )

    print(
        f"Precision difference: "
        f"{challenger['precision'] - baseline['precision']:+.6f}"
    )

    print(
        f"MLP cost savings per 1000 orders: "
        f"INR {cost_savings:+.4f}"
    )

    if baseline["cost_per_1000"] > 0:

        relative_savings = (
            cost_savings /
            baseline["cost_per_1000"]
            * 100
        )

        print(
            f"Relative MLP cost savings: "
            f"{relative_savings:+.2f}%"
        )

    # Save prediction-level evaluation evidence.

    predictions = pd.DataFrame({
        "order_id": test["order_id"].to_numpy(),
        "actual_class": y_test.to_numpy(),
        "logistic_probability": baseline_probs,
        "mlp_probability": neural_probs,
        "logistic_prediction": (
            baseline_probs > baseline_threshold
        ).astype(int),
        "mlp_prediction": (
            neural_probs > neural_threshold
        ).astype(int)
    })

    assert len(predictions) == len(test)

    assert predictions["order_id"].is_unique

    predictions_path = (
        reports_dir /
        "partB_neural_test_predictions.csv"
    )

    predictions.to_csv(
        predictions_path,
        index=False
    )

    print("\nFinal comparison saved:")
    print(comparison_path)

    print("\nTest predictions saved:")
    print(predictions_path)

    print("\nModel comparison assertions passed.")
    print("Task 21 quantitative evaluation completed.")


if __name__ == "__main__":
    main()