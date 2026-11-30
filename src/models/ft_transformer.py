"""FT-Transformer for tabular data.

Original implementation:
https://github.com/yandex-research/rtdl-revisiting-models


OWNER: B (Thu).
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
import torch
from torch import nn

from src.models.nn import _BaseNNModel


class _FTTransformerAdapter(nn.Module):
    """Adapt FT-Transformer to the shared single-input interface."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(
            x_cont=x,
            x_cat=None,
        )


class FTTransformerModel(_BaseNNModel):
    """Official FT-Transformer with assignment-specific training."""

    def __init__(self, task: str, seed: int = 0, **params):

        # 1. FT-Transformer optimizer defaults
        params.setdefault("lr", 1e-4)
        params.setdefault("weight_decay", 1e-5)

        # 2. Initialize shared training configuration
        super().__init__(task, seed, **params)

        # 3. Architecture hyperparameters
        self.n_blocks = params.get("n_blocks", 3)
        self.d_block = params.get("d_block", 192)

        self.attention_n_heads = params.get(
            "attention_n_heads", 8
        )

        self.ffn_d_hidden_multiplier = params.get(
            "ffn_d_hidden_multiplier", 4 / 3
        )

        self.attention_dropout = params.get(
            "attention_dropout", 0.2
        )

        self.ffn_dropout = params.get(
            "ffn_dropout", 0.1
        )

        self.residual_dropout = params.get(
            "residual_dropout", 0.0
        )

        # 4. Validate integer hyperparameters
        for name in (
            "n_blocks",
            "d_block",
            "attention_n_heads",
        ):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        # 5. Validate attention dimensions
        if self.d_block % self.attention_n_heads != 0:
            raise ValueError(
                "d_block must be divisible by "
                "attention_n_heads."
            )

        # 6. Validate FFN hidden dimension
        factor = self.ffn_d_hidden_multiplier

        if (
            isinstance(factor, bool)
            or not isinstance(factor, Real)
            or not np.isfinite(factor)
            or factor <= 0
        ):
            raise ValueError(
                "ffn_d_hidden_multiplier must be "
                "a positive finite number."
            )

        if int(self.d_block * factor) < 1:
            raise ValueError(
                "FFN hidden dimension must be at least 1."
            )

        # 7. Validate dropout hyperparameters
        for name in (
            "attention_dropout",
            "ffn_dropout",
            "residual_dropout",
        ):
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

    def _build_network(self, input_dim):
        """Build the official FT-Transformer architecture."""

        from rtdl_revisiting_models import FTTransformer

        backbone = FTTransformer(
            n_cont_features=input_dim,
            cat_cardinalities=[],
            d_out=1,
            n_blocks=self.n_blocks,
            d_block=self.d_block,
            attention_n_heads=self.attention_n_heads,
            attention_dropout=self.attention_dropout,
            ffn_d_hidden=None,
            ffn_d_hidden_multiplier=(
                self.ffn_d_hidden_multiplier
            ),
            ffn_dropout=self.ffn_dropout,
            ffn_activation="ReGLU",
            residual_dropout=self.residual_dropout,
        )

        return _FTTransformerAdapter(backbone)

    def _make_optimizer(self):
        """Preserve the official parameter grouping policy."""

        return torch.optim.AdamW(
            self.model.backbone.make_parameter_groups(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
