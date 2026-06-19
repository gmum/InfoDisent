"""
models/utils.py — Shared building blocks for InfoDisent models.

Exports:
    UnitaryMatrixMultiplication  Learnable orthogonal feature rotation.
    NonNegativeLinear            Linear layer constrained to non-negative weights.
    GumbelScheduler              Anneals the Gumbel-Softmax temperature τ.
    train_phase                  Freeze/unfreeze layers by name for fine-tuning.
"""

from __future__ import annotations

from math import cos, exp, log, pi, sqrt

import torch
import torch.nn as nn
from torch import Tensor


class UnitaryMatrixMultiplication(nn.Module):
    """Learnable orthogonal (unitary) linear map applied channel-wise.

    The orthogonal matrix is parameterised via matrix exponentiation of a
    skew-symmetric matrix, ensuring det = +1 and U^T U = I at all times.

    The channel-wise transformation is:
        output[b, j, ...] = sum_i  U[i, j] * x[b, i, ...]

    where U = matrix_exp(-(W - W^T) / 2) and W is the learned parameter.

    Args:
        num_features: Number of channels (produces a square num_features×num_features map).
    """

    def __init__(self, num_features: int, device=None, dtype=None) -> None:
        super().__init__()
        self.num_features = num_features
        self.weight = nn.Parameter(
            torch.empty(num_features, num_features, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.weight, a=sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        # Skew-symmetric part: W_skew = (W - W^T) / 2
        W_skew = (self.weight - self.weight.t()) / 2
        # Orthogonal map: U = exp(-W_skew)
        U = torch.linalg.matrix_exp(-W_skew)
        return torch.einsum("ij,bi...->bj...", U, x)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(num_features={self.num_features})"


class NonNegativeLinear(nn.Linear):
    """Linear layer with non-negative weight constraint.

    Enforces non-negativity by taking the absolute value of the stored
    weights on every forward pass.  This makes classification scores a
    non-negative combination of the disentangled features, improving
    interpretability of the per-channel contributions.
    """

    def forward(self, input: Tensor) -> Tensor:
        self.weight.data = self.weight.data.abs()
        return super().forward(input)


class GumbelScheduler:
    """Anneals the Gumbel-Softmax temperature τ over training batches.

    Four annealing strategies are supported: ``"linear"``,
    ``"exponential"``, ``"cosine"``, and ``"constant"``.
    Temperature is updated by calling :meth:`step` once per training batch.

    Args:
        model:          Model instance whose ``name_attr`` will be updated.
        name_attr:      Attribute name to set on the model (e.g. ``"tau"``).
        start_factor:   Starting temperature value.
        end_factor:     Final temperature value.
        total_iters:    Total number of :meth:`step` calls for the schedule.
        annealing_type: One of ``"linear"``, ``"exponential"``,
                        ``"cosine"``, ``"constant"``.
        last_iter:      Step index to resume from (``-1`` = not yet started).
    """

    def __init__(
        self,
        model: nn.Module,
        name_attr: str,
        start_factor: float,
        end_factor: float,
        total_iters: int,
        annealing_type: str = "linear",
        last_iter: int = -1,
    ) -> None:
        self.model = model
        self.name_attr = name_attr
        self.start_factor = start_factor
        self.end_factor = end_factor
        self.total_iters = total_iters
        self.annealing_type = annealing_type
        self.last_iter = last_iter

    def _compute_value(self) -> float:
        t = min(max(0, self.last_iter) / self.total_iters, 1.0)
        s, e = self.start_factor, self.end_factor

        if self.annealing_type == "linear":
            return s + (e - s) * t
        if self.annealing_type == "exponential":
            return s * exp(t * (log(e) - log(s))) if s > 0 else e
        if self.annealing_type == "cosine":
            return e + (s - e) * (1 + cos(pi * t)) / 2
        return s  # constant

    def step(self) -> None:
        """Advance schedule by one step and update the model attribute."""
        self.last_iter += 1
        setattr(self.model, self.name_attr, self._compute_value())


def train_phase(module: nn.Module, changed_layers: list[str]) -> None:
    """Freeze/unfreeze sub-modules by name for fine-tuning.

    Sets ``training=True`` only for sub-modules whose full dotted name
    starts with any entry in ``changed_layers``; all others are frozen.

    Args:
        module:         Root module to traverse.
        changed_layers: List of sub-module name prefixes to keep trainable.
    """
    stack = [(module, "")]
    while stack:
        mod, prefix = stack.pop()
        for name, child in mod.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            child.train(any(full_name.startswith(l) for l in changed_layers))
            stack.append((child, full_name))
