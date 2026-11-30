
"""
Local regression tests for FT-Transformer.

"""

import time

import numpy as np
import torch

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from src.models.ft_transformer import FTTransformerModel


def test_ft_transformer_regression():

    # 1. Generate synthetic regression dataset
    X, y = make_regression(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        noise=10,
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
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
    )

    # 3. Initialize FT-Transformer
    model = FTTransformerModel(
        task="regression",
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
    print("FT-Transformer regression test")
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

    # 5. Predict test values
    predictions = model.predict(X_test)

    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all()

    # 6. Compute regression metrics
    rmse = float(
        np.sqrt(mean_squared_error(y_test, predictions))
    )

    mae = float(
        mean_absolute_error(y_test, predictions)
    )

    r2 = float(
        r2_score(y_test, predictions)
    )

    assert np.isfinite(rmse)
    assert np.isfinite(mae)
    assert np.isfinite(r2)

    assert rmse >= 0.0
    assert mae >= 0.0

    # 7. Mean prediction baseline
    baseline_predictions = np.full(
        shape=len(y_test),
        fill_value=float(np.mean(y_train)),
        dtype=np.float64,
    )

    baseline_rmse = float(
        np.sqrt(
            mean_squared_error(
                y_test,
                baseline_predictions,
            )
        )
    )

    assert rmse < baseline_rmse

    improvement = (
        (baseline_rmse - rmse)
        / baseline_rmse
        * 100
    )

    # 8. Check number of trainable parameters
    assert model.n_params == 899521

    # 9. Check training history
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

    assert np.all(train_losses >= 0.0)
    assert np.all(val_losses >= 0.0)

    best_index = int(np.argmin(val_losses))
    best_epoch = best_index + 1
    best_val_loss = float(val_losses[best_index])

    stopped_epoch = len(history)
    last_val_loss = float(val_losses[-1])

    # 10. Verify early stopping behavior
    epochs_without_improvement = (
        stopped_epoch - best_epoch
    )

    assert epochs_without_improvement <= model.patience

    if stopped_epoch < model.epochs:
        assert (
            epochs_without_improvement == model.patience
        )

    # 11. Verify restored best checkpoint
    model.model.eval()

    X_val_tensor = torch.as_tensor(
        X_val,
        dtype=torch.float32,
        device=model.device,
    )

    # Verify target statistics independently from training targets.
    y_train_float64 = np.asarray(y_train, dtype=np.float64)
    expected_mean = float(np.mean(y_train_float64))
    expected_std = float(np.std(y_train_float64))
    if expected_std < 1e-8:
        expected_std = 1.0

    np.testing.assert_allclose(model.y_mean, expected_mean)
    np.testing.assert_allclose(model.y_std, expected_std)

    # The network output and validation loss use standardized targets.
    y_val_scaled = (
        np.asarray(y_val, dtype=np.float64) - expected_mean
    ) / expected_std

    y_val_tensor = torch.as_tensor(
        y_val_scaled,
        dtype=torch.float32,
        device=model.device,
    ).reshape(-1, 1)

    # Public predict() must return predictions on the original scale.
    model.model.eval()
    with torch.no_grad():
        raw_predictions = model.model(X_val_tensor).cpu().numpy().reshape(-1)
    expected_predictions = raw_predictions * expected_std + expected_mean
    np.testing.assert_allclose(
        model.predict(X_val), expected_predictions, rtol=1e-5, atol=1e-6
    )

    criterion = torch.nn.MSELoss()

    with torch.no_grad():
        val_predictions = model.model(X_val_tensor)

        restored_val_loss = criterion(
            val_predictions,
            y_val_tensor,
        ).item()

    assert np.isclose(
        restored_val_loss,
        best_val_loss,
        rtol=1e-5,
        atol=1e-6,
    )

    # 12. Display evaluation results
    print("\n" + "=" * 60)
    print("FT-Transformer regression results")
    print("=" * 60)

    print(f"Device: {model.device}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R2: {r2:.6f}")

    print(f"Baseline RMSE: {baseline_rmse:.6f}")
    print(f"RMSE improvement: {improvement:.2f}%")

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
    print("Baseline comparison: PASS")
    print("Parameter counting: PASS")
    print("Training history: PASS")
    print("Early stopping behavior: PASS")
    print("Best checkpoint restoration: PASS")
    print("=" * 60)


if __name__ == "__main__":
    test_ft_transformer_regression()
