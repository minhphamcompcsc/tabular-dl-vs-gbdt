
"""
Compatibility tests for the official FT-Transformer implementation.

"""

import pytest
import torch
from torch import nn

from rtdl_revisiting_models import FTTransformer


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("task", ["binary", "regression"])
def test_ft_transformer_package(device, task):

    # 1. Check device availability
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available.")

    torch.manual_seed(42)

    # 2. Synthetic input
    batch_size = 32
    input_dim = 20

    X = torch.randn(batch_size, input_dim).to(device)

    if task == "binary":
        y = torch.randint(0, 2, (batch_size, 1))
        y = y.float().to(device)
        criterion = nn.BCEWithLogitsLoss()
    else:
        y = torch.randn(batch_size, 1).to(device)
        criterion = nn.MSELoss()

    # 3. Initialize the official FT-Transformer
    model = FTTransformer(
        n_cont_features=input_dim,
        cat_cardinalities=[],
        d_out=1,
        **FTTransformer.get_default_kwargs(),
    ).to(device)

    n_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert n_params > 0

    # 4. Check parameter groups
    lr = 1e-4
    weight_decay = 1e-5

    groups = model.make_parameter_groups()

    assert len(groups) == 2
    assert groups[1]["weight_decay"] == 0.0

    main_ids = {
        id(p) for p in groups[0]["params"]
    }

    zero_wd_ids = {
        id(p) for p in groups[1]["params"]
    }

    all_ids = {
        id(p) for p in model.parameters()
    }

    # Every parameter belongs to exactly one group
    assert main_ids.isdisjoint(zero_wd_ids)
    assert main_ids | zero_wd_ids == all_ids

    # Biases must not receive weight decay
    for name, param in model.named_parameters():
        if name.endswith(".bias"):
            assert id(param) in zero_wd_ids

    # 5. Initialize AdamW
    optimizer = torch.optim.AdamW(
        groups,
        lr=lr,
        weight_decay=weight_decay,
    )

    assert optimizer.param_groups[0]["weight_decay"] == weight_decay
    assert optimizer.param_groups[1]["weight_decay"] == 0.0

    for group in optimizer.param_groups:
        assert group["lr"] == lr

    # 6. Forward propagation
    model.train()
    optimizer.zero_grad()

    outputs = model(x_cont=X, x_cat=None)

    assert outputs.shape == (batch_size, 1)
    assert torch.isfinite(outputs).all().item()

    # 7. Compute loss
    loss = criterion(outputs, y)

    assert torch.isfinite(loss).item()

    # 8. Backward propagation
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all().item(), name

    # 9. Save parameters before optimizer step
    before_step = [
        p.detach().clone()
        for p in model.parameters()
        if p.requires_grad
    ]

    optimizer.step()

    after_step = [
        p.detach()
        for p in model.parameters()
        if p.requires_grad
    ]

    # Verify that at least one parameter was updated
    assert any(
        not torch.equal(before, after)
        for before, after in zip(before_step, after_step)
    )

    # Check parameters after the update
    for param in after_step:
        assert torch.isfinite(param).all().item()

    # 10. Prediction
    model.eval()

    with torch.no_grad():
        predictions = model(x_cont=X, x_cat=None)

        if task == "binary":
            predictions = torch.sigmoid(predictions)

    assert predictions.shape == (batch_size, 1)
    assert torch.isfinite(predictions).all().item()

    if task == "binary":
        assert (predictions >= 0).all().item()
        assert (predictions <= 1).all().item()

    # 11. Display test results
    print("\n" + "=" * 50)
    print("FT-Transformer official package test")
    print("=" * 50)
    print(f"Device: {device}")
    print(f"Task: {task}")
    print(f"Input shape: {tuple(X.shape)}")
    print(f"Output shape: {tuple(outputs.shape)}")
    print(f"Number of parameters: {n_params:,}")
    print(f"Loss: {loss.item():.6f}")
    print(f"Main group parameters: {len(main_ids)}")
    print(f"Zero weight decay parameters: {len(zero_wd_ids)}")
    print("Forward: PASS")
    print("Parameter groups: PASS")
    print("Backward: PASS")
    print("Optimizer step: PASS")
    print("Prediction: PASS")
    print("=" * 50)
