
import pytest
import torch
from torch import nn

from rtdl_revisiting_models import ResNet


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("task", ["binary", "regression"])
def test_resnet_package(device, task):

    # Skip MPS test if unavailable
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")

    torch.manual_seed(42)

    print("\n--- Official ResNet Package Test ---")
    print("PyTorch version:", torch.__version__)
    print("Device:", device)
    print("Task:", task)

    # 1. Initialize official ResNet
    model = ResNet(
        d_in=20,
        d_out=1,
        n_blocks=3,
        d_block=128,
        d_hidden=None,
        d_hidden_multiplier=2.0,
        dropout1=0.1,
        dropout2=0.0,
    ).to(device)

    print("PASS: Model initialization.")

    # 2. Count trainable parameters
    n_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", n_params)

    assert n_params == 201601

    print("PASS: Parameter count.")

    # 3. Generate synthetic input
    X = torch.randn(32, 20).to(device)

    if task == "binary":
        y = torch.randint(0, 2, (32, 1)).float().to(device)
        criterion = nn.BCEWithLogitsLoss()
    else:
        y = torch.randn(32, 1).to(device)
        criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    # 4. Forward pass
    model.train()
    optimizer.zero_grad()

    outputs = model(X)

    print("Input shape:", X.shape)
    print("Output shape:", outputs.shape)

    assert outputs.shape == (32, 1)
    assert torch.isfinite(outputs).all()

    print("PASS: Forward pass.")

    # 5. Loss calculation
    loss = criterion(outputs, y)

    print("Loss:", loss.item())

    assert torch.isfinite(loss)

    print("PASS: Loss calculation.")

    # 6. Backward pass
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name

    print("PASS: Backward pass.")

    # 7. Optimizer step
    old_params = [
        p.detach().clone()
        for p in model.parameters()
        if p.requires_grad
    ]

    optimizer.step()

    new_params = [
        p.detach()
        for p in model.parameters()
        if p.requires_grad
    ]

    assert any(
        not torch.equal(old, new)
        for old, new in zip(old_params, new_params)
    )

    assert all(
        torch.isfinite(p).all()
        for p in new_params
    )

    print("PASS: Optimizer step.")

    # 8. Inference
    model.eval()

    with torch.no_grad():
        predictions = model(X)

        if task == "binary":
            predictions = torch.sigmoid(predictions)

    assert predictions.shape == (32, 1)
    assert torch.isfinite(predictions).all()

    if task == "binary":
        assert (predictions >= 0).all()
        assert (predictions <= 1).all()

    print("PASS: Inference.")

    print("ALL TESTS PASSED.")
