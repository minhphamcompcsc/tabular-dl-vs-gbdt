
"""Local integration tests for ResNet hyperparameter tuning.

Synthetic datasets are used to verify the integration between:
- Official ResNet implementation
- ResNetModel wrapper
- Preprocessing pipeline
- Optuna tuning
- YAML search space
"""

from unittest.mock import patch

import numpy as np
import pandas as pd

from sklearn.datasets import (
    make_classification,
    make_regression,
)

from src.interfaces import DatasetMeta
from src.tune import tune


N_TRIALS = 5
DATASET_SEED = 42
TUNING_SEED = 0


def create_synthetic_dataset(task):
    """Create synthetic tabular data."""

    if task == "binary":

        X, y = make_classification(
            n_samples=2000,
            n_features=20,
            n_informative=10,
            random_state=DATASET_SEED,
        )

    elif task == "regression":

        X, y = make_regression(
            n_samples=2000,
            n_features=20,
            n_informative=10,
            noise=10,
            random_state=DATASET_SEED,
        )

    else:
        raise ValueError(f"Unsupported task: {task}")

    columns = [
        f"feature_{i}"
        for i in range(X.shape[1])
    ]

    X = pd.DataFrame(X, columns=columns)

    meta = DatasetMeta(
        name=f"synthetic_{task}",
        task=task,
        num_cols=columns,
        cat_cols=[],
        source="scikit-learn synthetic dataset",
    )

    return X, y, meta


def verify_search_space(best_params):
    """Verify the selected ResNet hyperparameters."""

    assert 1 <= best_params["n_blocks"] <= 4

    assert best_params["d_main"] in [
        64, 128, 256
    ]

    assert best_params["hidden_factor"] in [
        1, 2, 4
    ]

    assert (
        0.0 <= best_params["dropout_first"] <= 0.5
    )

    assert best_params["dropout_second"] in [
        0.0, 0.1, 0.2
    ]

    assert (
        0.0001 <= best_params["lr"] <= 0.01
    )

    assert (
        0.000001
        <= best_params["weight_decay"]
        <= 0.01
    )

    assert best_params["batch_size"] in [
        64, 128, 256
    ]

    assert best_params["epochs"] == 100
    assert best_params["patience"] == 10

    print("PASS: Search space verified.")


def run_resnet_tuning(task):
    """Run and verify Optuna tuning."""

    X, y, meta = create_synthetic_dataset(task)

    print("\n--- ResNet Optuna Integration ---")
    print("Task:", task)
    print("Dataset shape:", X.shape)
    print("Number of trials:", N_TRIALS)

    # Replace only the real dataset loader.
    # Keep the original tuning pipeline unchanged.
    with patch(
        "src.tune.load_dataset",
        return_value=(X, y, meta),
    ):

        best_params, history = tune(
            model_name="resnet",
            dataset=meta.name,
            n_trials=N_TRIALS,
            seed=TUNING_SEED,
        )

    # 1. Display trial history
    print("\nTrial history:")
    print(history.to_string(index=False))

    # 2. Verify trial count
    assert len(history) == N_TRIALS

    print("PASS: Trial count verified.")

    # 3. Verify trial completion
    assert (history["state"] == "COMPLETE").all()

    print("PASS: All trials completed.")

    # 4. Verify metric values
    assert np.isfinite(
        history["value"].to_numpy()
    ).all()

    if task == "binary":

        assert (
            history["metric_name"] == "roc_auc"
        ).all()

        assert history["value"].between(
            0.0, 1.0
        ).all()

        best_index = history["value"].idxmax()

    else:

        assert (
            history["metric_name"] == "rmse"
        ).all()

        assert (history["value"] >= 0).all()

        best_index = history["value"].idxmin()

    print("PASS: Metric values verified.")

    # 5. Identify the best trial
    best_trial = history.loc[best_index]

    print("\nBest trial:", best_trial["number"])
    print("Best metric:", best_trial["metric_name"])
    print("Best value:", best_trial["value"])

    # 6. Verify best hyperparameters
    print("\nBest hyperparameters:")

    for name, value in best_params.items():

        print(f"{name}: {value}")

        trial_value = best_trial[f"params_{name}"]

        assert np.isclose(
            value,
            trial_value,
        ), f"Parameter mismatch: {name}"

    print("PASS: Best trial selection verified.")

    # 7. Verify YAML search space
    verify_search_space(best_params)

    print("\nALL TUNING TESTS PASSED.")


def test_resnet_tuning_binary():
    run_resnet_tuning("binary")


def test_resnet_tuning_regression():
    run_resnet_tuning("regression")


if __name__ == "__main__":

    test_resnet_tuning_binary()
    test_resnet_tuning_regression()
