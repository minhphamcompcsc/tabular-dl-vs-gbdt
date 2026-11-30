
"""Local integration tests for MLP hyperparameter tuning."""

import numpy as np
import pandas as pd

from unittest.mock import patch
from sklearn.datasets import make_classification, make_regression

from src.interfaces import DatasetMeta
from src.tune import tune


def run_tuning_test(task):

    # 1. Generate synthetic dataset
    if task == "binary":

        X, y = make_classification(
            n_samples=2000,
            n_features=20,
            n_informative=10,
            random_state=42
        )

        dataset_name = "synthetic_binary"
        source = "sklearn.datasets.make_classification"
        metric_name = "roc_auc"
        direction = "maximize"

    elif task == "regression":

        X, y = make_regression(
            n_samples=2000,
            n_features=20,
            n_informative=10,
            noise=10,
            random_state=42
        )

        dataset_name = "synthetic_regression"
        source = "sklearn.datasets.make_regression"
        metric_name = "rmse"
        direction = "minimize"

    else:
        raise ValueError(f"Unsupported task: {task}")

    # 2. Convert X to DataFrame
    columns = [f"x{i}" for i in range(X.shape[1])]
    X = pd.DataFrame(X, columns=columns)

    # 3. Define dataset metadata
    meta = DatasetMeta(
        name=dataset_name,
        task=task,
        num_cols=columns,
        cat_cols=[],
        source=source
    )

    print("\n" + "=" * 60)
    print(f"MLP OPTUNA INTEGRATION TEST: {task.upper()}")
    print("=" * 60)

    print("\n--- Dataset Information ---")
    print("Dataset:", meta.name)
    print("Task:", meta.task)
    print("Number of samples:", X.shape[0])
    print("Number of features:", X.shape[1])
    print("Primary metric:", metric_name)
    print("Optimization direction:", direction)

    # 4. Run Optuna tuning
    n_trials = 5

    with patch(
        "src.tune.load_dataset",
        return_value=(X, y, meta)
    ):

        best_params, history = tune(
            model_name="mlp",
            dataset=dataset_name,
            n_trials=n_trials,
            seed=0
        )

    # 5. Display best hyperparameters
    print("\n--- Best Hyperparameters ---")

    for name, value in best_params.items():
        print(f"{name}: {value}")

    # 6. Display trial history
    print("\n--- Trial History ---")
    print(history.to_string(index=False))

    # 7. Verify trial results
    assert len(history) == n_trials
    assert (history["state"] == "COMPLETE").all()
    assert np.isfinite(history["value"]).all()
    assert (history["metric_name"] == metric_name).all()

    # 8. Verify metric range and identify best trial
    if task == "binary":

        assert history["value"].between(0, 1).all()

        best_trial = history.loc[
            history["value"].idxmax()
        ]

    else:

        assert (history["value"] >= 0).all()

        best_trial = history.loc[
            history["value"].idxmin()
        ]

    print("\n--- Best Trial ---")
    print("Trial number:", best_trial["number"])
    print(f"Best {metric_name.upper()}:", best_trial["value"])

    print("\nPASS: All trials completed successfully.")
    print("PASS: Metric values verified.")

    # 9. Verify best hyperparameters
    assert set(best_params) == {
        "lr",
        "weight_decay",
        "dropout",
        "batch_size",
        "epochs",
        "patience"
    }

    for name, value in best_params.items():

        recorded_value = best_trial[f"params_{name}"]

        if isinstance(value, float):
            assert np.isclose(value, recorded_value)
        else:
            assert value == recorded_value

    print("PASS: Best hyperparameters verified.")
    print("PASS: Optimization direction verified.")

    # 10. Verify search space
    assert history["params_lr"].between(
        0.0001, 0.01
    ).all()

    assert history["params_weight_decay"].between(
        0.000001, 0.01
    ).all()

    assert history["params_dropout"].between(
        0.0, 0.5
    ).all()

    assert history["params_batch_size"].isin(
        [64, 128, 256]
    ).all()

    print("PASS: Hyperparameter search space verified.")

    # 11. Verify fixed hyperparameters
    assert (history["params_epochs"] == 100).all()
    assert (history["params_patience"] == 10).all()

    print("PASS: Fixed hyperparameters verified.")

    print(f"\nPASS: MLP Optuna integration ({task}) verified.")


def test_mlp_tuning_binary():

    run_tuning_test("binary")


def test_mlp_tuning_regression():

    run_tuning_test("regression")


if __name__ == "__main__":

    test_mlp_tuning_binary()
    test_mlp_tuning_regression()

    print("\n" + "=" * 60)
    print("ALL MLP OPTUNA INTEGRATION TESTS PASSED")
    print("=" * 60)
