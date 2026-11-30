
"""
Target standardization across neural models.

Investigate the effects of target standardization on:
- MLP
- ResNet
- FT-Transformer

All comparisons use validation data and metrics on the original target scale.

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

from src.models.nn import MLPModel, ResNetModel


# --------------------------------------------------
# 1. Experiment configurations
# --------------------------------------------------

EXPERIMENTS = [
    {
        "experiment": "M0",
        "model": "MLP",
        "model_class": MLPModel,
        "scale_target": False,
    },
    {
        "experiment": "M1",
        "model": "MLP",
        "model_class": MLPModel,
        "scale_target": True,
    },
    {
        "experiment": "R0",
        "model": "ResNet",
        "model_class": ResNetModel,
        "scale_target": False,
    },
    {
        "experiment": "R1",
        "model": "ResNet",
        "model_class": ResNetModel,
        "scale_target": True,
    },
]


MODEL_PARAMS = {
    "MLP": {
        "hidden_dims": [128, 64],
        "dropout": 0.1,
        "lr": 1e-3,
        "weight_decay": 1e-4,
    },
    "ResNet": {
        "n_blocks": 3,
        "d_main": 128,
        "hidden_factor": 2,
        "dropout_first": 0.1,
        "dropout_second": 0.0,
        "lr": 1e-3,
        "weight_decay": 1e-4,
    },
}


EXPECTED_PARAMS = {
    "MLP": 11009,
    "ResNet": 201601,
}


# --------------------------------------------------
# 2. Create shared synthetic dataset
# --------------------------------------------------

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

    # Test data is intentionally excluded.
    return X_train, y_train, X_val, y_val


# --------------------------------------------------
# 3. Run one experiment
# --------------------------------------------------

def run_experiment(
    config,
    X_train,
    y_train,
    X_val,
    y_val,
):

    experiment = config["experiment"]
    model_name = config["model"]
    model_class = config["model_class"]
    scale_target = config["scale_target"]

    params = MODEL_PARAMS[model_name].copy()

    print("\n" + "=" * 70)
    print(f"{experiment} - {model_name}")
    print("=" * 70)

    print(f"Learning rate: {params['lr']}")
    print(f"Target scaling: {scale_target}")

    # 3.1. Prepare regression targets

    scaler = None

    if scale_target:

        scaler = StandardScaler()

        # Fit on training targets only
        y_train_fit = scaler.fit_transform(
            y_train.reshape(-1, 1)
        ).reshape(-1).astype(np.float32)

        # Use training statistics for validation
        y_val_fit = scaler.transform(
            y_val.reshape(-1, 1)
        ).reshape(-1).astype(np.float32)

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

        print(f"Target mean: {scaler.mean_[0]:.6f}")
        print(f"Target std: {scaler.scale_[0]:.6f}")

    else:

        y_train_fit = y_train.copy()
        y_val_fit = y_val.copy()

    # 3.2. Initialize model

    model = model_class(
        task="regression",
        seed=42,
        batch_size=128,
        epochs=100,
        patience=10,
        **params,
    )

    print(f"Device: {model.device}")
    print("Training started...", flush=True)

    # 3.3. Train model

    start_time = time.perf_counter()

    fitted_model = model.fit(
        X_train,
        y_train_fit,
        X_val,
        y_val_fit,
    )

    train_time = time.perf_counter() - start_time

    assert fitted_model is model

    # 3.4. Predict validation targets

    predictions = model.predict(X_val)

    assert predictions.shape == y_val.shape
    assert np.isfinite(predictions).all()

    # Restore original target scale
    if scaler is not None:

        predictions = scaler.inverse_transform(
            predictions.reshape(-1, 1)
        ).reshape(-1)

    assert np.isfinite(predictions).all()

    # 3.5. Evaluate on the original scale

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

    assert rmse >= 0
    assert mae >= 0

    # 3.6. Verify number of parameters

    assert model.n_params == EXPECTED_PARAMS[model_name]

    # 3.7. Analyze training history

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

    assert np.all(train_losses >= 0)
    assert np.all(val_losses >= 0)

    best_index = int(np.argmin(val_losses))
    best_epoch = best_index + 1

    best_val_loss = float(val_losses[best_index])
    stopped_epoch = len(history)

    # 3.8. Verify early stopping

    assert stopped_epoch - best_epoch <= model.patience

    if stopped_epoch < model.epochs:

        assert (
            stopped_epoch - best_epoch
            == model.patience
        )

    # 3.9. Convert learning curves to original scale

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

    # 3.10. Print experiment results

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
        1, 5, 10, 20, 30, 40,
        50, 60, 70, 80, 90, 100,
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

    # 3.11. Store experiment result

    result = {
        "experiment": experiment,
        "model": model_name,
        "lr": params["lr"],
        "target_scaling": scale_target,
        "val_rmse": rmse,
        "val_mae": mae,
        "val_r2": r2,
        "best_epoch": best_epoch,
        "total_epochs": stopped_epoch,
        "early_stopping": stopped_epoch < model.epochs,
        "train_time_s": train_time,
        "n_params": model.n_params,
        "source": "current_run",
    }

    # Release model before the next experiment
    device = str(model.device)

    del fitted_model
    del model

    if device.startswith("mps"):
        torch.mps.empty_cache()

    elif device.startswith("cuda"):
        torch.cuda.empty_cache()

    return result


# --------------------------------------------------
# 4. FT-Transformer reference results
# --------------------------------------------------

def get_ft_transformer_reference():

    """
    Recorded results from Step 3.6.1.

    E0 -> F0
    E2 -> F1

    These results are reused, not recomputed.
    """

    return [
        {
            "experiment": "F0",
            "model": "FT-Transformer",
            "lr": 1e-4,
            "target_scaling": False,
            "val_rmse": 157.136721,
            "val_mae": 122.265450,
            "val_r2": 0.145420,
            "best_epoch": 100,
            "total_epochs": 100,
            "early_stopping": False,
            "train_time_s": 35.402762,
            "n_params": 899521,
            "source": "step_3.6.1_reference",
        },
        {
            "experiment": "F1",
            "model": "FT-Transformer",
            "lr": 1e-4,
            "target_scaling": True,
            "val_rmse": 12.165479,
            "val_mae": 9.618985,
            "val_r2": 0.994878,
            "best_epoch": 91,
            "total_epochs": 100,
            "early_stopping": False,
            "train_time_s": 33.358216,
            "n_params": 899521,
            "source": "step_3.6.1_reference",
        },
    ]


# --------------------------------------------------
# 5. Compare scaling effects
# --------------------------------------------------

def compare_scaling_effects(df):

    comparisons = []

    for model_name in [
        "MLP",
        "ResNet",
        "FT-Transformer",
    ]:

        model_results = df[
            df["model"] == model_name
        ]

        without_scaling = model_results[
            model_results["target_scaling"] == False
        ].iloc[0]

        with_scaling = model_results[
            model_results["target_scaling"] == True
        ].iloc[0]

        rmse_before = float(
            without_scaling["val_rmse"]
        )

        rmse_after = float(
            with_scaling["val_rmse"]
        )

        time_before = float(
            without_scaling["train_time_s"]
        )

        time_after = float(
            with_scaling["train_time_s"]
        )

        assert rmse_before > 0
        assert time_before > 0
        assert time_after > 0

        rmse_improvement = (
            (rmse_before - rmse_after)
            / rmse_before
            * 100
        )

        time_reduction = (
            (time_before - time_after)
            / time_before
            * 100
        )

        comparisons.append({
            "model": model_name,
            "rmse_without_scaling": rmse_before,
            "rmse_with_scaling": rmse_after,
            "rmse_improvement_pct": rmse_improvement,
            "r2_without_scaling": without_scaling["val_r2"],
            "r2_with_scaling": with_scaling["val_r2"],
            "epochs_without_scaling": without_scaling["total_epochs"],
            "epochs_with_scaling": with_scaling["total_epochs"],
            "time_without_scaling": time_before,
            "time_with_scaling": time_after,
            "time_reduction_pct": time_reduction,
        })

    return pd.DataFrame(comparisons)


# --------------------------------------------------
# 6. Main diagnostic test
# --------------------------------------------------

def test_nn_target_scaling_diagnostic():

    X_train, y_train, X_val, y_val = create_dataset()

    print("\n" + "=" * 70)
    print("Target Standardization Across Neural Models")
    print("=" * 70)

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    print(f"Target mean: {np.mean(y_train):.6f}")
    print(f"Target std: {np.std(y_train):.6f}")
    print(f"Target min: {np.min(y_train):.6f}")
    print(f"Target max: {np.max(y_train):.6f}")

    # 6.1. Validation baseline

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

    # 6.2. Run MLP and ResNet experiments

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

    # 6.3. Add FT-Transformer reference results

    results.extend(
        get_ft_transformer_reference()
    )

    df = pd.DataFrame(results)

    assert len(df) == 6
    assert df["experiment"].is_unique

    assert np.isfinite(df["val_rmse"]).all()
    assert np.isfinite(df["val_mae"]).all()
    assert np.isfinite(df["val_r2"]).all()

    df["improvement_vs_baseline_pct"] = (
        (baseline_rmse - df["val_rmse"])
        / baseline_rmse
        * 100
    )

    # 6.4. Print all experiment results

    print("\n" + "=" * 100)
    print("ALL EXPERIMENT RESULTS")
    print("=" * 100)

    columns = [
        "experiment",
        "model",
        "lr",
        "target_scaling",
        "val_rmse",
        "val_mae",
        "val_r2",
        "best_epoch",
        "total_epochs",
        "train_time_s",
        "source",
    ]

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # 6.5. Compare target scaling effects

    comparison = compare_scaling_effects(df)

    print("\n" + "=" * 100)
    print("TARGET SCALING EFFECTS")
    print("=" * 100)

    columns = [
        "model",
        "rmse_without_scaling",
        "rmse_with_scaling",
        "rmse_improvement_pct",
        "r2_without_scaling",
        "r2_with_scaling",
    ]

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # 6.6. Compare training efficiency

    print("\n" + "=" * 100)
    print("TRAINING EFFICIENCY COMPARISON")
    print("=" * 100)

    columns = [
        "model",
        "epochs_without_scaling",
        "epochs_with_scaling",
        "time_without_scaling",
        "time_with_scaling",
        "time_reduction_pct",
    ]

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # 6.7. Summarize observed effects

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    for _, row in comparison.iterrows():

        improvement = row["rmse_improvement_pct"]

        if improvement > 0:

            effect = "IMPROVED"

        elif improvement < 0:

            effect = "DEGRADED"

        else:

            effect = "UNCHANGED"

        print(
            f"{row['model']:15s} | "
            f"RMSE improvement: {improvement:8.2f}% | "
            f"{effect}"
        )

    # 6.8. Best validation configuration

    best_result = df.loc[
        df["val_rmse"].idxmin()
    ]

    print("\nBest observed validation configuration:")

    print(f"Model: {best_result['model']}")
    print(f"Experiment: {best_result['experiment']}")
    print(f"Target scaling: {best_result['target_scaling']}")
    print(f"Validation RMSE: {best_result['val_rmse']:.6f}")
    print(f"Validation R2: {best_result['val_r2']:.6f}")

    print("\nDiagnostic experiment: PASS")
    print("=" * 70)


if __name__ == "__main__":
    test_nn_target_scaling_diagnostic()
