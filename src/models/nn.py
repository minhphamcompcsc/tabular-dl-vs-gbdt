"""MLP and ResNet for tabular data (PyTorch).

Shared training with AdamW and validation-loss early stopping.
ResNet uses the official rtdl_revisiting_models implementation
from Gorishniy et al. (NeurIPS 2021).

OWNER: B (Thu).
"""
from __future__ import annotations

import copy
from numbers import Integral, Real
import numpy as np
import torch
from torch import nn
from torch.utils.data import (
    DataLoader,
    TensorDataset,
    RandomSampler,
    BatchSampler,
)


class _NNStub:
    preprocess_kind = "nn"
    device = "cpu"

    def __init__(self, task: str, seed: int = 0, **params):
        self.task = task
        self.seed = seed
        self.params = params
        self.n_params = 0


    def fit(self, X_tr, y_tr, X_val, y_val):
        raise NotImplementedError(
            f"{type(self).__name__} chưa được cài đặt (owner B)"
        )

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError(
            f"{type(self).__name__} chưa được cài đặt (owner B)"
        )


class _MergeSingletonBatchSampler(BatchSampler):
    """Merge a final singleton batch into the preceding batch.

    This prevents BatchNorm errors without dropping training samples.
    """

    def __iter__(self):

        previous_batch = None

        for batch in super().__iter__():

            if previous_batch is None:
                previous_batch = batch
                continue

            if len(batch) == 1:
                yield previous_batch + batch
                previous_batch = None
            else:
                yield previous_batch
                previous_batch = batch

        if previous_batch is not None:
            yield previous_batch

    def __len__(self):

        n_batches = super().__len__()

        if (
            not self.drop_last
            and n_batches > 1
            and len(self.sampler) % self.batch_size == 1
        ):
            return n_batches - 1

        return n_batches


class _BaseNNModel(_NNStub):
    """Shared training and prediction for PyTorch tabular networks."""

    def __init__(self, task: str, seed: int = 0, **params):
        super().__init__(task, seed, **params)

        if task not in ("binary", "regression"):
            raise ValueError(f"Unsupported task: {task}")

        # 1. Hyperparameters
        self.dropout = params.get("dropout", 0.1)
        self.lr = params.get("lr", 0.001)
        self.batch_size = params.get("batch_size", 128)
        self.epochs = params.get("epochs", 100)
        self.patience = params.get("patience", 10)
        self.weight_decay = params.get("weight_decay", 0.0001)

        for name in ("batch_size", "epochs", "patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        for name in ("lr", "weight_decay", "dropout"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")

        if self.lr <= 0:
            raise ValueError("lr must be positive.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")

        # 2. Select hardware
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        self.model = None
        self.history = []

        # Target standardization statistics for regression
        self.y_mean = 0.0
        self.y_std = 1.0


    def _build_network(self, input_dim):
        raise NotImplementedError("Subclasses must define the network.")

    def _make_train_loader(self, train_dataset):

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        return DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )
    def _make_optimizer(self):
        """Create the default optimizer for neural networks."""

        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
    def fit(self, X_tr, y_tr, X_val, y_val):

        # 1. Set random seed
        torch.manual_seed(self.seed)

        if self.device == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.history = []

        # Reset target standardization statistics for each fit
        self.y_mean = 0.0
        self.y_std = 1.0

        # Standardize regression targets using training statistics only
        if self.task == "regression":
            y_tr = np.asarray(y_tr, dtype=np.float64)
            y_val = np.asarray(y_val, dtype=np.float64)
            self.y_mean = float(np.mean(y_tr))
            self.y_std = float(np.std(y_tr))

            # Avoid division by zero for constant targets
            if self.y_std < 1e-8:
                self.y_std = 1.0

            y_tr = (y_tr - self.y_mean) / self.y_std
            y_val = (y_val - self.y_mean) / self.y_std

        # 2. Convert NumPy arrays to tensors
        X_train = torch.as_tensor(
            np.asarray(X_tr), dtype=torch.float32
        )

        y_train = torch.as_tensor(
            np.asarray(y_tr), dtype=torch.float32
        ).reshape(-1, 1)

        X_valid = torch.as_tensor(
            np.asarray(X_val), dtype=torch.float32
        ).to(self.device)

        y_valid = torch.as_tensor(
            np.asarray(y_val), dtype=torch.float32
        ).reshape(-1, 1).to(self.device)

        # 3. Create mini-batches

        train_dataset = TensorDataset(X_train, y_train)

        train_loader = self._make_train_loader(train_dataset)

        # 4. Build network
        input_dim = X_train.shape[1]

        self.model = self._build_network(input_dim)
        self.model = self.model.to(self.device)

        # 5. Count trainable parameters
        self.n_params = sum(
            p.numel()
            for p in self.model.parameters()
            if p.requires_grad
        )

        # 6. Select loss function
        if self.task == "binary":
            criterion = nn.BCEWithLogitsLoss()
        else:
            criterion = nn.MSELoss()

        # 7. Create optimizer
        optimizer = self._make_optimizer()

        # 8. Early stopping variables
        best_loss = float("inf")
        best_state = None
        wait = 0

        # 9. Training loop
        for epoch in range(self.epochs):

            self.model.train()
            total_loss = 0.0

            for X_batch, y_batch in train_loader:

                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()

                outputs = self.model(X_batch)

                loss = criterion(outputs, y_batch)

                loss.backward()

                optimizer.step()

                total_loss += (
                    loss.item() * X_batch.shape[0]
                )

            train_loss = total_loss / len(train_dataset)

            # 10. Validation
            self.model.eval()

            with torch.no_grad():
                val_outputs = self.model(X_valid)

                val_loss = criterion(
                    val_outputs, y_valid
                ).item()

            self.history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss
            })

            if not np.isfinite(val_loss):
                raise RuntimeError(
                    "Validation loss is not finite."
                )

            # 11. Early stopping
            if val_loss < best_loss:

                best_loss = val_loss

                best_state = copy.deepcopy(
                    self.model.state_dict()
                )

                wait = 0

            else:

                wait += 1

                if wait >= self.patience:
                    break

        # 12. Restore the best model
        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.model.eval()

        return self

    def predict(self, X) -> np.ndarray:

        if self.model is None:
            raise RuntimeError(
                "The model must be fitted before prediction."
            )

        X_tensor = torch.as_tensor(
            np.asarray(X), dtype=torch.float32
        ).to(self.device)

        self.model.eval()

        with torch.no_grad():

            outputs = self.model(X_tensor)

            if self.task == "binary":
                outputs = torch.sigmoid(outputs)

        predictions = outputs.cpu().numpy().reshape(-1)

        # Restore regression predictions to the original target scale
        if self.task == "regression":
            predictions = predictions * self.y_std + self.y_mean

        return predictions


class MLPModel(_BaseNNModel):
    """Multilayer perceptron with configurable hidden dimensions."""

    def __init__(self, task: str, seed: int = 0, **params):
        super().__init__(task, seed, **params)
        self.hidden_dims = params.get("hidden_dims", [128, 64])
        if (not isinstance(self.hidden_dims, (list, tuple))
                or not self.hidden_dims
                or any(isinstance(d, bool) or not isinstance(d, Integral) or d <= 0
                       for d in self.hidden_dims)):
            raise ValueError("hidden_dims must contain positive integers.")

    def _build_network(self, input_dim):

        layers = []
        in_features = input_dim

        for hidden_dim in self.hidden_dims:
            layers.append(
                nn.Linear(in_features, hidden_dim)
            )
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))

            in_features = hidden_dim

        # Output layer: one neuron
        layers.append(nn.Linear(in_features, 1))

        return nn.Sequential(*layers)


class ResNetModel(_BaseNNModel):
    """Tabular ResNet using the official implementation.

    Reference:
        Gorishniy et al. (2021).
        Revisiting Deep Learning Models for Tabular Data.

    Package:
        rtdl_revisiting_models==0.0.2
    """

    def __init__(self, task: str, seed: int = 0, **params):
        super().__init__(task, seed, **params)

        # 1. Architecture hyperparameters
        self.n_blocks = params.get("n_blocks", 3)
        self.d_main = params.get("d_main", 128)
        self.hidden_factor = params.get("hidden_factor", 2)

        self.dropout_first = params.get("dropout_first", 0.1)
        self.dropout_second = params.get("dropout_second", 0.0)

        # 2. Validate integer hyperparameters
        for name in ("n_blocks", "d_main"):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        # 3. Validate hidden factor
        if (
            isinstance(self.hidden_factor, bool)
            or not isinstance(self.hidden_factor, Real)
            or not np.isfinite(self.hidden_factor)
            or self.hidden_factor <= 0
        ):
            raise ValueError(
                "hidden_factor must be a positive finite number."
            )

        if int(self.d_main * self.hidden_factor) < 1:
            raise ValueError(
                "Hidden dimension must be at least 1."
            )

        # 4. Validate dropout probabilities
        for name in ("dropout_first", "dropout_second"):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or not 0 <= value < 1
            ):
                raise ValueError(
                    f"{name} must be in [0, 1)."
                )

        # BatchNorm requires at least two training samples
        # per mini-batch.
        if self.batch_size < 2:
            raise ValueError(
                "ResNet requires batch_size >= 2."
            )

    def _build_network(self, input_dim):

        from rtdl_revisiting_models import ResNet

        return ResNet(
            d_in=input_dim,
            d_out=1,
            n_blocks=self.n_blocks,
            d_block=self.d_main,
            d_hidden=None,
            d_hidden_multiplier=self.hidden_factor,
            dropout1=self.dropout_first,
            dropout2=self.dropout_second,
        )

    def _make_train_loader(self, train_dataset):

        if len(train_dataset) < 2:
            raise ValueError(
                "ResNet requires at least two training samples."
            )

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        sampler = RandomSampler(
            train_dataset,
            generator=generator,
        )

        batch_sampler = _MergeSingletonBatchSampler(
            sampler=sampler,
            batch_size=self.batch_size,
            drop_last=False,
        )

        return DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            generator=generator,
        )
