
"""
FT-Transformer regression convergence investigation.

Investigate the effects of:
1. Learning rate.
2. Target standardization.
3. Their combined effects.

"""

import time

import numpy as np
import pandas as pd
import torch

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from src.models.ft_transformer import FTTransformerModel


EXPERIMENTS = [
    {
        "name": "E0 - Control",
        "lr": 1e-4,
        "scale_target": False,
    },
    {
        "name": "E1 - Higher LR",
        "lr": 1e-3,
        "scale_target": False,
    },
    {
        "name": "E2 - Target Scaling",
        "lr": 1e-4,
        "scale_target": True,
    },
    {
        "name": "E3 - Combined",
        "lr": 1e-3,
        "scale_target": True,
    },
]


def create_dataset():

    X, y = make_regression(
        n_samples=2000,
        n_features=20,
        n_informative=10,
        noise=10,
        random_state=42,
    )

    X = X.astype(np.float32)
    y = y.astype(np.float32)

    # Split: 60% / 20% / 20%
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

    # The test set is intentionally not returned.
    # It must not be used for configuration selection.
    return X_train, y_train, X_val, y_val


def run_experiment(
    config,
    X_train,
    y_train,
    X_val,
    y_val,
):

    print("\n" + "=" * 70)
    print(config["name"])
    print("=" * 70)

    print(f"Learning rate: {config['lr']}")
    print(f"Target scaling: {config['scale_target']}")

    # 1. Prepare regression targets
    scaler = None

    if config["scale_target"]:

        scaler = StandardScaler()

        # Fit on training targets only
        y_train_fit = scaler.fit_transform(
            y_train.reshape(-1, 1)
        ).reshape(-1).astype(np.float32)

        # Use training statistics for validation targets
        y_val_fit = scaler.transform(
            y_val.reshape(-1, 1)
        ).reshape(-1).astype(np.float32)

        print(f"Target mean: {scaler.mean_[0]:.6f}")
        print(f"Target std: {scaler.scale_[0]:.6f}")

        assert np.isclose(
            np.mean(y_train_fit),
            0.0,
            atol=1e-5,
        )

        assert np.isclose(
            np.std(y_train_fit),
            1.0,
            atol=1e-5,
        )

    else:

        y_train_fit = y_train.copy()
        y_val_fit = y_val.copy()

    # 2. Initialize model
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
        lr=config["lr"],
        weight_decay=1e-5,
        batch_size=128,
        epochs=100,
        patience=10,
    )

    print(f"Device: {model.device}")
    print("Training started...", flush=True)

    # 3. Train model
    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train_fit,
        X_val,
        y_val_fit,
    )

    train_time = time.perf_counter() - start_time

    # 4. Predict validation targets
    predictions = model.predict(X_val)

    assert predictions.shape == y_val.shape
    assert np.isfinite(predictions).all()

    # 5. Restore the original target scale
    if scaler is not None:

        predictions = scaler.inverse_transform(
            predictions.reshape(-1, 1)
        ).reshape(-1)

    assert np.isfinite(predictions).all()

    # 6. Evaluate on the original target scale
    rmse = float(
        np.sqrt(
            mean_squared_error(y_val, predictions)
        )
    )

    mae = float(
        mean_absolute_error(y_val, predictions)
    )

    r2 = float(
        r2_score(y_val, predictions)
    )

    assert np.isfinite(rmse)
    assert np.isfinite(mae)
    assert np.isfinite(r2)

    # 7. Analyze training history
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

    assert stopped_epoch - best_epoch <= model.patience

    if stopped_epoch < model.epochs:

        assert (
            stopped_epoch - best_epoch
            == model.patience
        )

    # 8. Convert history to the original target scale
    #
    # If y' = (y - mean) / std:
    #
    # MSE_original = MSE_scaled * std^2
    #
    # RMSE_original = sqrt(MSE_scaled) * std

    target_std = (
        float(scaler.scale_[0])
        if scaler is not None
        else 1.0
    )

    train_rmse_history = (
        np.sqrt(train_losses) * target_std
    )

    val_rmse_history = (
        np.sqrt(val_losses) * target_std
    )

    best_val_rmse = (
        np.sqrt(best_val_loss) * target_std
    )

    # Verify best checkpoint restoration
    assert np.isclose(
        rmse,
        best_val_rmse,
        rtol=1e-5,
        atol=1e-5,
    )

    assert model.n_params == 899521

    # 9. Print results
    print("\nValidation results:")

    print(f"RMSE: {rmse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R2: {r2:.6f}")

    print(f"Parameters: {model.n_params:,}")
    print(f"Training time: {train_time:.2f} seconds")
    print(f"Total epochs: {stopped_epoch}")
    print(f"Best epoch: {best_epoch}")

    print(
        "Early stopping triggered:",
        "YES" if stopped_epoch < model.epochs else "NO",
    )

    print(f"Best validation RMSE: {best_val_rmse:.6f}")
    print(f"Restored validation RMSE: {rmse:.6f}")

    print("\nLearning curves (original target scale):")

    selected_epochs = {
        1,
        5,
        10,
        20,
        30,
        40,
        50,
        60,
        70,
        80,
        90,
        100,
        best_epoch,
        stopped_epoch,
    }

    for i in range(stopped_epoch):

        epoch = i + 1

        if epoch in selected_epochs:

            print(
                f"Epoch {epoch:3d} | "
                f"Train RMSE: {train_rmse_history[i]:.6f} | "
                f"Val RMSE: {val_rmse_history[i]:.6f}"
            )

    print("\nBest checkpoint restoration: PASS")

    result = {
        "experiment": config["name"],
        "lr": config["lr"],
        "target_scaling": config["scale_target"],
        "val_rmse": rmse,
        "val_mae": mae,
        "val_r2": r2,
        "best_epoch": best_epoch,
        "total_epochs": stopped_epoch,
        "early_stopping": stopped_epoch < model.epochs,
        "train_time_s": train_time,
        "n_params": model.n_params,
    }

    # Release the trained model before the next experiment
    device = str(model.device)

    del model

    if device.startswith("mps"):
        torch.mps.empty_cache()

    elif device.startswith("cuda"):
        torch.cuda.empty_cache()

    return result


def test_ft_transformer_regression_diagnostic():

    # 1. Create one shared dataset
    X_train, y_train, X_val, y_val = create_dataset()

    print("\n" + "=" * 70)
    print("FT-Transformer Regression Convergence Investigation")
    print("=" * 70)

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    print(f"Target mean: {np.mean(y_train):.6f}")
    print(f"Target std: {np.std(y_train):.6f}")
    print(f"Target min: {np.min(y_train):.6f}")
    print(f"Target max: {np.max(y_train):.6f}")

    # 2. Validation baseline
    baseline_predictions = np.full(
        len(y_val),
        float(np.mean(y_train)),
        dtype=np.float64,
    )

    baseline_rmse = float(
        np.sqrt(
            mean_squared_error(
                y_val,
                baseline_predictions,
            )
        )
    )

    print(f"Validation baseline RMSE: {baseline_rmse:.6f}")

    # 3. Run all experiments
    results = []

    for config in EXPERIMENTS:

        result = run_experiment(
            config,
            X_train,
            y_train,
            X_val,
            y_val,
        )

        results.append(result)

    # 4. Create comparison table
    df = pd.DataFrame(results)

    control_rmse = float(
        df.loc[0, "val_rmse"]
    )

    assert control_rmse > 0

    df["improvement_vs_E0_pct"] = (
        (control_rmse - df["val_rmse"])
        / control_rmse
        * 100
    )

    df["improvement_vs_baseline_pct"] = (
        (baseline_rmse - df["val_rmse"])
        / baseline_rmse
        * 100
    )

    # 5. Validate experiment results
    assert len(df) == 4
    assert df["experiment"].is_unique
    assert np.isfinite(df["val_rmse"]).all()
    assert np.isfinite(df["val_mae"]).all()
    assert np.isfinite(df["val_r2"]).all()

    # 6. Print comparison
    print("\n" + "=" * 100)
    print("EXPERIMENT COMPARISON")
    print("=" * 100)

    columns = [
        "experiment",
        "lr",
        "target_scaling",
        "val_rmse",
        "val_mae",
        "val_r2",
        "best_epoch",
        "total_epochs",
        "train_time_s",
        "improvement_vs_E0_pct",
    ]

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # 7. Factor comparisons
    e0 = float(df.loc[0, "val_rmse"])
    e1 = float(df.loc[1, "val_rmse"])
    e2 = float(df.loc[2, "val_rmse"])
    e3 = float(df.loc[3, "val_rmse"])

    print("\nFactor comparisons:")

    print(
        f"E0 -> E1 (Higher LR): "
        f"{(1 - e1 / e0) * 100:.2f}%"
    )

    print(
        f"E0 -> E2 (Target scaling): "
        f"{(1 - e2 / e0) * 100:.2f}%"
    )

    print(
        f"E1 -> E3 (Target scaling at higher LR): "
        f"{(1 - e3 / e1) * 100:.2f}%"
    )

    print(
        f"E2 -> E3 (Higher LR with scaled target): "
        f"{(1 - e3 / e2) * 100:.2f}%"
    )

    print(
        f"E0 -> E3 (Combined): "
        f"{(1 - e3 / e0) * 100:.2f}%"
    )

    # 8. Identify best validation configuration
    best_index = df["val_rmse"].idxmin()
    best_result = df.loc[best_index]

    print("\n" + "=" * 70)
    print("BEST VALIDATION CONFIGURATION")
    print("=" * 70)

    print(f"Experiment: {best_result['experiment']}")
    print(f"Learning rate: {best_result['lr']}")
    print(f"Target scaling: {best_result['target_scaling']}")
    print(f"Validation RMSE: {best_result['val_rmse']:.6f}")
    print(f"Validation R2: {best_result['val_r2']:.6f}")

    print(
        "Improvement vs E0: "
        f"{best_result['improvement_vs_E0_pct']:.2f}%"
    )

    print("\nDiagnostic experiment: PASS")
    print("=" * 70)


if __name__ == "__main__":
    test_ft_transformer_regression_diagnostic()
