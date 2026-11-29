import numpy as np
import pytest

from src.models.nn import ResNetModel


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_resnet_singleton_batch_fit(task):
    """Exercise fit and predict when the last ordinary batch has one sample."""
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(257, 20)).astype(np.float32)
    X_val = rng.normal(size=(64, 20)).astype(np.float32)
    if task == "binary":
        y_train = (X_train[:, 0] > 0).astype(np.float32)
        y_val = (X_val[:, 0] > 0).astype(np.float32)
    else:
        y_train = 2 * X_train[:, 0] + X_train[:, 1]
        y_val = 2 * X_val[:, 0] + X_val[:, 1]

    model = ResNetModel(task=task, seed=42, n_blocks=1, d_main=64,
                        hidden_factor=2, batch_size=128, epochs=3, patience=3)
    batch_sizes = []
    original_build = model._build_network

    def build_with_hook(input_dim):
        network = original_build(input_dim)
        def record_batch(module, inputs):
            if module.training:
                batch_sizes.append(inputs[0].shape[0])
        network.register_forward_pre_hook(record_batch)
        return network

    model._build_network = build_with_hook
    assert model.fit(X_train, y_train, X_val, y_val) is model
    assert batch_sizes == [128, 129] * 3
    assert len(model.history) == 3
    assert all(np.isfinite(row["train_loss"]) and np.isfinite(row["val_loss"])
               for row in model.history)
    predictions = model.predict(X_val)
    assert predictions.shape == (64,)
    assert np.isfinite(predictions).all()
    assert model.n_params > 0
    if task == "binary":
        assert ((predictions >= 0) & (predictions <= 1)).all()
    print(f"PASS: Singleton batch fit - {task}; batches={batch_sizes}")
