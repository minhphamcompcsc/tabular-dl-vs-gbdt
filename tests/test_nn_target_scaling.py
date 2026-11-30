"""Focused checks for shared neural-network target standardization."""
import numpy as np
import pytest
import torch
from src.models.nn import MLPModel


def make_model(task='regression'):
    return MLPModel(task=task, seed=42, hidden_dims=[4], dropout=0.0,
                    batch_size=4, epochs=2, patience=2)


def fit_and_capture(model, X, y, X_val, y_val):
    """Capture actual targets passed to the training loader and loss."""
    captured = {}
    original_loader = model._make_train_loader
    def loader(dataset):
        captured['train'] = dataset.tensors[1].numpy().copy().reshape(-1)
        return original_loader(dataset)
    model._make_train_loader = loader
    # The final validation loss is checked independently below.
    try:
        assert model.fit(X, y, X_val, y_val) is model
    finally:
        model._make_train_loader = original_loader
    return captured['train']


def raw_predictions(model, X):
    model.model.eval()
    with torch.no_grad():
        return model.model(torch.as_tensor(X, dtype=torch.float32,
                                           device=model.device)).cpu().numpy().reshape(-1)


@pytest.mark.parametrize('constant', [False, True])
def test_regression_target_scaling(constant):
    X = np.arange(16, dtype=np.float32).reshape(8, 2) / 16
    X_val = X[:4].copy()
    y = np.full(8, 100.0) if constant else np.arange(8, dtype=float)*10 + 100
    y_val = np.array([200., 220., 240., 260.])
    originals = [a.copy() for a in (X, y, X_val, y_val)]
    model = make_model()
    actual = fit_and_capture(model, X, y, X_val, y_val)
    mean = float(y.mean())
    std = 1.0 if constant else float(y.std())
    assert model.y_mean == pytest.approx(mean)
    assert model.y_std == pytest.approx(std)
    np.testing.assert_allclose(actual, (y-mean)/std, atol=1e-6)
    raw = raw_predictions(model, X_val)
    np.testing.assert_allclose(model.predict(X_val), raw*std+mean, rtol=1e-6, atol=1e-5)
    expected_loss = np.mean((raw.astype(np.float64)-(y_val-mean)/std)**2)
    assert expected_loss == pytest.approx(min(r['val_loss'] for r in model.history), rel=1e-5, abs=1e-6)
    for a, b in zip((X, y, X_val, y_val), originals):
        np.testing.assert_array_equal(a, b)
    assert np.isfinite(model.predict(X_val)).all()


def test_target_statistics_reset_on_refit():
    X = np.zeros((8, 2), dtype=np.float32)
    model = make_model()
    y = np.arange(8, dtype=float)
    model.fit(X, y, X[:4], y[:4])
    y2 = np.full(8, 500.0)
    model.fit(X, y2, X[:4], y2[:4])
    assert model.y_mean == 500.0
    assert model.y_std == 1.0
    np.testing.assert_allclose(model.predict(X[:4]), raw_predictions(model, X[:4])+500, atol=1e-5)


def test_binary_targets_unchanged():
    X = np.zeros((8, 2), dtype=np.float32)
    y = np.array([0, 1, 0, 1, 1, 0, 1, 1], dtype=np.float32)
    model = make_model('binary')
    actual = fit_and_capture(model, X, y, X[:4], y[:4])
    np.testing.assert_array_equal(actual, y)
    assert model.y_mean == 0.0
    assert model.y_std == 1.0
    raw = raw_predictions(model, X[:4])
    np.testing.assert_allclose(model.predict(X[:4]), torch.sigmoid(torch.from_numpy(raw)).numpy(), atol=1e-6)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(raw), torch.from_numpy(y[:4])).item()
    assert expected == pytest.approx(min(r['val_loss'] for r in model.history), rel=1e-5, abs=1e-6)
