"""Synthetic ResNet learning and training checks."""

import numpy as np
import torch

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.models.nn import ResNetModel


def test_resnet_regression():
    # 1. Generate synthetic regression data
    X, y = make_regression(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        noise=10,
        random_state=42
    )


    # 2. Split data: 60% train, 20% validation, 20% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.4,
        random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42
    )


    # 3. Initialize ResNet
    model = ResNetModel(
        task="regression",
        seed=42,
        n_blocks=3,
        d_main=128,
        hidden_factor=2,
        dropout_first=0.1,
        dropout_second=0.0,
        lr=0.001,
        weight_decay=0.0001,
        batch_size=128,
        epochs=100,
        patience=10,
    )


    # 4. Train
    model.fit(X_train, y_train, X_val, y_val)
    assert model.n_params == 201601


    # 5. Predict
    y_pred = model.predict(X_test)


    # 6. Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("Device:", model.device)
    print("Number of parameters:", model.n_params)
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2:", r2)


    # 7. Compare with a simple baseline
    y_baseline = np.full(
        y_test.shape,
        np.mean(y_train)
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_test, y_baseline)
    )

    print("Baseline RMSE:", baseline_rmse)


    # 8. Training history
    print("\nTraining history:")

    for record in model.history:
        print(
            f"Epoch {record['epoch']:3d} | "
            f"Train loss: {record['train_loss']:.4f} | "
            f"Val loss: {record['val_loss']:.4f}"
        )

    best = min(
        model.history,
        key=lambda x: x["val_loss"]
    )

    print("\nTotal epochs:", len(model.history))
    print("Best epoch:", best["epoch"])
    print("Best validation loss:", best["val_loss"])


    # 9. Verify best weights restoration
    X_val_tensor = torch.as_tensor(
        X_val, dtype=torch.float32
    ).to(model.device)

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
        y_val_scaled, dtype=torch.float32
    ).reshape(-1, 1).to(model.device)

    # Public predict() must return predictions on the original scale.
    model.model.eval()
    with torch.no_grad():
        raw_predictions = model.model(X_val_tensor).cpu().numpy().reshape(-1)
    expected_predictions = raw_predictions * expected_std + expected_mean
    np.testing.assert_allclose(
        model.predict(X_val), expected_predictions, rtol=1e-5, atol=1e-6
    )

    criterion = torch.nn.MSELoss()

    model.model.eval()

    with torch.no_grad():
        outputs = model.model(X_val_tensor)
        restored_val_loss = criterion(
            outputs, y_val_tensor
        ).item()

    best_val_loss = best["val_loss"]
    last_val_loss = model.history[-1]["val_loss"]

    print("\n--- Best Weights Verification ---")

    print("Best validation loss:", best_val_loss)
    print("Last validation loss:", last_val_loss)
    print("Restored validation loss:", restored_val_loss)

    assert np.isclose(
        restored_val_loss,
        best_val_loss,
        rtol=1e-5,
        atol=1e-6
    ), "Best weights were not restored correctly."

    print("PASS: Best validation loss recovered.")


    # 10. Verify prediction quality
    assert y_pred.shape == y_test.shape
    assert np.all(np.isfinite(y_pred))
    assert rmse < baseline_rmse

    print("PASS: Regression prediction verified.")

    # 11. Verify stopping condition and training history
    assert 1 <= len(model.history) <= 100
    assert all(np.isfinite(record["train_loss"]) and
               np.isfinite(record["val_loss"]) for record in model.history)
    assert len(model.history) - best["epoch"] <= 10
    if len(model.history) < 100:
        assert len(model.history) - best["epoch"] == 10
    print("PASS: Training stopping condition verified.")

if __name__ == "__main__":
    test_resnet_regression()
