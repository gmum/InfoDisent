"""Alternative skew-symmetric parameterisation of the unitary map (unused in main pipeline)."""
import math

import torch
from torch.nn import Parameter


class TargetMatrix(torch.nn.Module):
    def __init__(self, num_features: int, device=None, dtype=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.num_features = num_features
        self.weight = Parameter(
            torch.empty((num_features, num_features), **factory_kwargs)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, A):
        W = (
            self.weight - torch.transpose(self.weight, 0, 1)
        ) / 2  # a skew-symmetric matrix W
        product = torch.matmul(A, torch.linalg.matrix_exp(-W))
        return product

    def get_U(self):
        W = (
            self.weight - torch.transpose(self.weight, 0, 1)
        ) / 2  # a skew-symmetric matrix W
        U = torch.linalg.matrix_exp(W)
        return U

    def __repr__(self):
        return f"{self.__class__.__name__}(num_features={self.num_features})"
