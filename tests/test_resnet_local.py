"""Synthetic MLP learning and training checks."""

import numpy as np
import torch

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

from src.models.nn import ResNetModel


def test_resnet_classification():
    # 1. Generate synthetic data
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        random_state=42
    )

    # 2. Split data: 60% train, 20% validation, 20% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.4,
        random_state=42,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )

    # 3. Create MLP model
    model = ResNetModel(
        task="binary",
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

    # 4. Train model
    model.fit(X_train, y_train, X_val, y_val)
    assert model.n_params == 201601

    # 5. Predict
    y_prob = model.predict(X_test)
    y_pred = (y_prob >= 0.5).astype(int)

    # 6. Evaluate
    print("Device:", model.device)
    print("Number of parameters:", model.n_params)
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    print("Accuracy:", accuracy)
    print("ROC-AUC:", roc_auc)

    # 7. Inspect training history
    print("\nTraining history:")

    for record in model.history:
        print(
            f"Epoch {record['epoch']:3d} | "
            f"Train loss: {record['train_loss']:.4f} | "
            f"Val loss: {record['val_loss']:.4f}"
        )

    # 8. Inspect early stopping
    best = min(
        model.history,
        key=lambda record: record["val_loss"]
    )

    print("\nTotal epochs:", len(model.history))
    print("Best epoch:", best["epoch"])
    print("Best validation loss:", best["val_loss"])

    # 9. Verify best weights restoration

    X_val_tensor = torch.as_tensor(
        X_val, dtype=torch.float32
    ).to(model.device)

    y_val_tensor = torch.as_tensor(
        y_val, dtype=torch.float32
    ).reshape(-1, 1).to(model.device)

    criterion = torch.nn.BCEWithLogitsLoss()

    model.model.eval()

    with torch.no_grad():
        outputs = model.model(X_val_tensor)
        restored_val_loss = criterion(
            outputs, y_val_tensor
        ).item()

    best_val_loss = min(
        record["val_loss"]
        for record in model.history
    )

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
    assert y_prob.shape == y_test.shape
    assert np.isfinite(y_prob).all()
    assert ((y_prob >= 0) & (y_prob <= 1)).all()
    assert accuracy > 0.8
    assert roc_auc > 0.8
    print("PASS: Classification prediction verified.")

    # 11. Verify stopping condition and training history
    assert 1 <= len(model.history) <= 100
    assert all(np.isfinite(record["train_loss"]) and
               np.isfinite(record["val_loss"]) for record in model.history)
    assert len(model.history) - best["epoch"] <= 10
    if len(model.history) < 100:
        assert len(model.history) - best["epoch"] == 10
    print("PASS: Training stopping condition verified.")


if __name__ == "__main__":
    test_resnet_classification()
