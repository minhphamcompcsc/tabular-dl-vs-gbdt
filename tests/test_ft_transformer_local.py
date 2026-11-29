
"""
Local classification tests for FT-Transformer.

"""

import time

import numpy as np
import pytest
import torch

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

from src.models.ft_transformer import FTTransformerModel


def test_ft_transformer_classification():

    # 1. Generate synthetic dataset
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        random_state=42,
    )

    X = X.astype(np.float32)
    y = y.astype(np.float32)

    # 2. Split dataset: 60% / 20% / 20%
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=42,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp,
    )

    # 3. Initialize FT-Transformer
    model = FTTransformerModel(
        task="binary",
        seed=42,
        n_blocks=3,
        d_block=192,
        attention_n_heads=8,
        ffn_d_hidden_multiplier=4 / 3,
        attention_dropout=0.2,
        ffn_dropout=0.1,
        residual_dropout=0.0,
        lr=1e-4,
        weight_decay=1e-5,
        batch_size=128,
        epochs=100,
        patience=10,
    )

    print("\n" + "=" * 60)
    print("FT-Transformer classification test")
    print("=" * 60)
    print(f"Device: {model.device}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    print("Training started...", flush=True)

    # 4. Train model
    start_time = time.perf_counter()

    fitted_model = model.fit(
        X_train,
        y_train,
        X_val,
        y_val,
    )

    train_time = time.perf_counter() - start_time

    assert fitted_model is model

    # 5. Predict test probabilities
    probabilities = model.predict(X_test)

    assert probabilities.shape == (len(X_test),)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)

    # 6. Compute evaluation metrics
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)

    assert accuracy > 0.8
    assert roc_auc > 0.8

    # 7. Check number of trainable parameters
    assert model.n_params == 899521

    # 8. Check training history
    history = model.history

    assert 1 <= len(history) <= model.epochs

    train_losses = np.array([
        row["train_loss"] for row in history
    ])

    val_losses = np.array([
        row["val_loss"] for row in history
    ])

    assert np.isfinite(train_losses).all()
    assert np.isfinite(val_losses).all()

    best_index = int(np.argmin(val_losses))
    best_epoch = best_index + 1
    best_val_loss = float(val_losses[best_index])

    stopped_epoch = len(history)
    last_val_loss = float(val_losses[-1])

    # 9. Verify early stopping behavior
    epochs_without_improvement = (
        stopped_epoch - best_epoch
    )

    assert epochs_without_improvement <= model.patience

    if stopped_epoch < model.epochs:
        assert (
            epochs_without_improvement == model.patience
        )

    # 10. Verify restored best checkpoint
    model.model.eval()

    X_val_tensor = torch.as_tensor(
        X_val,
        dtype=torch.float32,
        device=model.device,
    )

    y_val_tensor = torch.as_tensor(
        y_val,
        dtype=torch.float32,
        device=model.device,
    ).reshape(-1, 1)

    criterion = torch.nn.BCEWithLogitsLoss()

    with torch.no_grad():
        logits = model.model(X_val_tensor)

        restored_val_loss = criterion(
            logits,
            y_val_tensor,
        ).item()

    assert np.isclose(
        restored_val_loss,
        best_val_loss,
        rtol=1e-5,
        atol=1e-6,
    )

    # 11. Display evaluation results
    print("\n" + "=" * 60)
    print("FT-Transformer classification results")
    print("=" * 60)

    print(f"Device: {model.device}")
    print(f"Accuracy: {accuracy:.6f}")
    print(f"ROC-AUC: {roc_auc:.6f}")
    print(f"Number of parameters: {model.n_params:,}")
    print(f"Training time: {train_time:.2f} seconds")

    print(f"Maximum epochs: {model.epochs}")
    print(f"Patience: {model.patience}")
    print(f"Total epochs: {stopped_epoch}")
    print(f"Best epoch: {best_epoch}")

    print(f"Best validation loss: {best_val_loss}")
    print(f"Last validation loss: {last_val_loss}")
    print(f"Restored validation loss: {restored_val_loss}")

    if stopped_epoch < model.epochs:
        print("Early stopping triggered: YES")
    else:
        print("Early stopping triggered: NO")

    print("\nTraining history:")

    for row in history:
        print(
            f"Epoch {row['epoch']:3d} | "
            f"Train loss: {row['train_loss']:.6f} | "
            f"Val loss: {row['val_loss']:.6f}"
        )

    print("\nPrediction: PASS")
    print("Evaluation metrics: PASS")
    print("Parameter counting: PASS")
    print("Training history: PASS")
    print("Early stopping behavior: PASS")
    print("Best checkpoint restoration: PASS")
    print("=" * 60)


def test_ft_transformer_optimizer():

    # Use non-default values to simulate Optuna parameters
    custom_lr = 5e-4
    custom_weight_decay = 3e-4

    model = FTTransformerModel(
        task="binary",
        seed=42,
        lr=custom_lr,
        weight_decay=custom_weight_decay,
    )

    # Initialize network without full training
    model.model = model._build_network(
        input_dim=20
    ).to(model.device)

    # Create optimizer through the project wrapper
    optimizer = model._make_optimizer()

    assert isinstance(optimizer, torch.optim.AdamW)

    groups = optimizer.param_groups

    assert len(groups) == 2

    # Verify custom learning rate
    for group in groups:
        assert group["lr"] == custom_lr

    # Verify custom weight decay and zero-decay policy
    assert groups[0]["weight_decay"] == custom_weight_decay
    assert groups[1]["weight_decay"] == 0.0

    # Verify parameter coverage
    main_ids = {
        id(p) for p in groups[0]["params"]
    }

    zero_wd_ids = {
        id(p) for p in groups[1]["params"]
    }

    all_ids = {
        id(p) for p in model.model.parameters()
    }

    assert main_ids.isdisjoint(zero_wd_ids)
    assert main_ids | zero_wd_ids == all_ids

    print("\n" + "=" * 60)
    print("FT-Transformer optimizer test")
    print("=" * 60)

    print(f"Learning rate: {custom_lr}")
    print(f"Main group weight decay: {groups[0]['weight_decay']}")
    print(f"Zero group weight decay: {groups[1]['weight_decay']}")

    print("Custom learning rate: PASS")
    print("Custom weight decay: PASS")
    print("Zero weight decay policy: PASS")
    print("Parameter coverage: PASS")
    print("=" * 60)


if __name__ == "__main__":
    test_ft_transformer_optimizer()
    test_ft_transformer_classification()
