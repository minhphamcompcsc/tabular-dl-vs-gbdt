
"""
Local Optuna integration tests for FT-Transformer.

"""

from pathlib import Path
from unittest.mock import patch
import time

import numpy as np
import pandas as pd
import pytest
import yaml

from sklearn.datasets import (
    make_classification,
    make_regression,
)

from src.interfaces import DatasetMeta
from src.tune import tune


MODEL_NAME = "ft_transformer"

N_TRIALS = 5
TUNING_SEED = 0
DATASET_SEED = 42

SEARCH_SPACE_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "search_spaces"
    / "ft_transformer.yaml"
)


# --------------------------------------------------
# 1. Create synthetic datasets
# --------------------------------------------------

def create_synthetic_dataset(task):

    if task == "binary":

        X, y = make_classification(
            n_samples=2000,
            n_features=20,
            n_informative=10,
            random_state=DATASET_SEED,
        )

        y = y.astype(np.int64)

        dataset_name = "synthetic_classification"

    elif task == "regression":

        X, y = make_regression(
            n_samples=2000,
            n_features=20,
            n_informative=10,
            noise=10,
            random_state=DATASET_SEED,
        )

        y = y.astype(np.float32)

        dataset_name = "synthetic_regression"

    else:

        raise ValueError(f"Unsupported task: {task}")

    columns = [
        f"feature_{i}"
        for i in range(X.shape[1])
    ]

    X = pd.DataFrame(
        X.astype(np.float32),
        columns=columns,
    )

    meta = DatasetMeta(
        name=dataset_name,
        task=task,
        num_cols=columns,
        cat_cols=[],
    )

    return X, y, meta


# --------------------------------------------------
# 2. Load hyperparameter search space
# --------------------------------------------------

def load_search_space():

    with SEARCH_SPACE_PATH.open(
        encoding="utf-8"
    ) as config_file:

        search_space = yaml.safe_load(
            config_file
        )

    return search_space


# --------------------------------------------------
# 3. Validate sampled hyperparameters
# --------------------------------------------------

def validate_parameter(name, value, spec):

    kind = spec["type"]

    if kind == "int":

        assert float(value).is_integer(), (
            f"{name} must be an integer"
        )

        assert spec["low"] <= value <= spec["high"]

    elif kind == "float":

        assert np.isfinite(value)

        assert spec["low"] <= value <= spec["high"]

        if spec.get("log", False):

            assert value > 0

    elif kind == "categorical":

        assert value in spec["choices"], (
            f"Invalid categorical value: "
            f"{name}={value}"
        )

    else:

        raise ValueError(
            f"Unsupported parameter type: {kind}"
        )


def validate_search_space(
    best_params,
    history,
    search_space,
):

    # Every search-space parameter must be present
    assert set(best_params) == set(search_space)

    for name, spec in search_space.items():

        # Validate best parameter
        validate_parameter(
            name,
            best_params[name],
            spec,
        )

        # Validate every sampled parameter
        column = f"params_{name}"

        assert column in history.columns

        for value in history[column]:

            validate_parameter(
                name,
                value,
                spec,
            )

    # FT-Transformer architectural constraints
    assert (
        best_params["d_block"]
        % best_params["attention_n_heads"]
        == 0
    )

    for _, trial in history.iterrows():

        assert (
            trial["params_d_block"]
            % trial["params_attention_n_heads"]
            == 0
        )

        assert int(
            trial["params_d_block"]
            * trial["params_ffn_d_hidden_multiplier"]
        ) >= 1

    # Fixed training budget
    assert best_params["epochs"] == 100
    assert best_params["patience"] == 10
    assert best_params["attention_n_heads"] == 8


# --------------------------------------------------
# 4. Validate best trial selection
# --------------------------------------------------

def validate_best_trial(
    task,
    best_params,
    history,
):

    if task == "binary":

        best_index = history["value"].idxmax()

    else:

        best_index = history["value"].idxmin()

    best_trial = history.loc[best_index]

    for name, expected_value in best_params.items():

        actual_value = best_trial[
            f"params_{name}"
        ]

        if isinstance(
            expected_value,
            (int, float, np.number),
        ):

            assert np.isclose(
                actual_value,
                expected_value,
                rtol=1e-9,
                atol=1e-12,
            )

        else:

            assert actual_value == expected_value

    return best_trial


# --------------------------------------------------
# 5. Run one tuning experiment
# --------------------------------------------------

def run_tuning_test(task):

    X, y, meta = create_synthetic_dataset(task)

    search_space = load_search_space()

    expected_metric = (
        "roc_auc"
        if task == "binary"
        else "rmse"
    )

    expected_direction = (
        "maximize"
        if task == "binary"
        else "minimize"
    )

    print("\n" + "=" * 70)
    print("FT-Transformer Optuna tuning test")
    print("=" * 70)

    print(f"Task: {task}")
    print(f"Dataset: {meta.name}")
    print(f"Samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Number of trials: {N_TRIALS}")
    print(f"Tuning seed: {TUNING_SEED}")
    print(f"Dataset seed: {DATASET_SEED}")
    print(f"Objective metric: {expected_metric}")
    print(f"Optimization direction: {expected_direction}")
    print("Target standardization: False")

    print("\nTuning started...", flush=True)

    # Replace dataset loading only.
    # The actual tuning pipeline remains unchanged.

    start_time = time.perf_counter()

    with patch(
        "src.tune.load_dataset",
        return_value=(X, y, meta),
    ) as mock_loader:

        best_params, history = tune(
            model_name=MODEL_NAME,
            dataset=meta.name,
            n_trials=N_TRIALS,
            seed=TUNING_SEED,
        )

        mock_loader.assert_called_once_with(
            meta.name
        )

    tuning_time = time.perf_counter() - start_time

    # --------------------------------------------------
    # 6. Validate tuning output
    # --------------------------------------------------

    assert isinstance(best_params, dict)

    assert isinstance(history, pd.DataFrame)

    assert len(history) == N_TRIALS

    required_columns = {
        "number",
        "value",
        "state",
        "metric_name",
    }

    assert required_columns.issubset(
        history.columns
    )

    assert history["number"].is_unique

    assert set(history["number"]) == set(
        range(N_TRIALS)
    )

    # All trials must complete successfully
    assert (
        history["state"] == "COMPLETE"
    ).all()

    # Objective values must be finite
    assert np.isfinite(
        history["value"].to_numpy()
    ).all()

    # Validate metric name
    assert (
        history["metric_name"] == expected_metric
    ).all()

    # Validate metric range
    if task == "binary":

        assert (
            history["value"] >= 0.0
        ).all()

        assert (
            history["value"] <= 1.0
        ).all()

    else:

        assert (
            history["value"] >= 0.0
        ).all()

    # Validate sampled hyperparameters
    validate_search_space(
        best_params,
        history,
        search_space,
    )

    # Validate best trial
    best_trial = validate_best_trial(
        task,
        best_params,
        history,
    )

    # --------------------------------------------------
    # 7. Print tuning results
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("TUNING RESULTS")
    print("=" * 70)

    print(f"Task: {task}")
    print(f"Completed trials: {len(history)}")
    print(f"Total tuning time: {tuning_time:.2f} seconds")

    print(
        f"Average time per trial: "
        f"{tuning_time / N_TRIALS:.2f} seconds"
    )

    print("\nTrial history:")

    print(
        history.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )

    print("\nObjective values:")

    for _, trial in history.iterrows():

        print(
            f"Trial {int(trial['number']):2d} | "
            f"{expected_metric}: "
            f"{trial['value']:.8f} | "
            f"State: {trial['state']}"
        )

    print("\n" + "=" * 70)
    print("BEST TRIAL")
    print("=" * 70)

    print(
        f"Best trial number: "
        f"{int(best_trial['number'])}"
    )

    print(
        f"Best validation {expected_metric}: "
        f"{best_trial['value']:.8f}"
    )

    print("\nBest hyperparameters:")

    for name, value in best_params.items():

        print(f"  {name}: {value}")

    print("\n" + "=" * 70)
    print("VALIDATION CHECKS")
    print("=" * 70)

    print("Dataset loading integration: PASS")
    print("Model registry integration: PASS")
    print("Search space validation: PASS")
    print("Hyperparameter sampling: PASS")
    print("Architecture constraints: PASS")
    print("All trials completed: PASS")
    print("Objective metric validation: PASS")
    print("Best trial selection: PASS")
    print("Fixed training budget: PASS")
    print("Optuna integration: PASS")

    print("=" * 70)


# --------------------------------------------------
# 8. Pytest test cases
# --------------------------------------------------

@pytest.mark.parametrize(
    "task",
    ["binary", "regression"],
    ids=["classification", "regression"],
)
def test_ft_transformer_tuning(task):

    run_tuning_test(task)


if __name__ == "__main__":

    run_tuning_test("binary")
    run_tuning_test("regression")
