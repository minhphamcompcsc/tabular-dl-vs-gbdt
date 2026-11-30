
import pytest
import torch

from torch.utils.data import RandomSampler

from src.models.nn import (
    _MergeSingletonBatchSampler,
    ResNetModel,
)


@pytest.mark.parametrize(
    "n_samples, batch_size, expected_sizes",
    [
        (2, 128, [2]),
        (128, 128, [128]),
        (129, 128, [129]),
        (256, 128, [128, 128]),
        (257, 128, [128, 129]),
        (258, 128, [128, 128, 2]),
        (385, 128, [128, 128, 129]),
        (3, 2, [3]),
    ],
)
def test_resnet_batch_sampler(
    n_samples, batch_size, expected_sizes
):
    generator = torch.Generator()
    generator.manual_seed(42)

    sampler = RandomSampler(
        range(n_samples),
        generator=generator,
    )

    batch_sampler = _MergeSingletonBatchSampler(
        sampler=sampler,
        batch_size=batch_size,
        drop_last=False,
    )

    batches = list(batch_sampler)

    # 1. Check batch sizes
    actual_sizes = [len(batch) for batch in batches]
    assert actual_sizes == expected_sizes

    # 2. Check number of batches
    assert len(batch_sampler) == len(batches)

    # 3. No singleton batch
    assert all(len(batch) >= 2 for batch in batches)

    # 4. No missing or duplicated samples
    indices = [
        index
        for batch in batches
        for index in batch
    ]

    assert len(indices) == n_samples
    assert sorted(indices) == list(range(n_samples))

    print(
        f"PASS: n_samples={n_samples}, "
        f"batch_size={batch_size}, "
        f"batches={actual_sizes}"
    )


def test_resnet_invalid_batch_size():
    with pytest.raises(ValueError):
        ResNetModel(
            task="binary",
            batch_size=1,
        )


def test_resnet_single_training_sample():
    model = ResNetModel(task="binary")

    with pytest.raises(ValueError):
        model._make_train_loader([0])
