"""Minimal CNN for MNIST / toy experiments (with optional InfoDisent head)."""
from typing import Any

import torch
from torch import nn
from torchvision.models._api import register_model

from models.utils import UnitaryMatrixMultiplication, NonNegativeLinear

__all__ = [
    "SimpleCNN",
    "simple_cnn",
    "own_simple_cnn",
]


class SimpleCNN(nn.Module):
    def __init__(
        self, num_classes: int = 10, our_model: bool = False, **kwargs: Any
    ) -> None:
        super(SimpleCNN, self).__init__()
        self.num_classes = num_classes
        self.our_model = our_model

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=0),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        if our_model:
            self.tau = kwargs.get("tau", 1)
            self.gumbel_dim = kwargs.get("gumbel_dim", -1)

            self.unitary_matrix = UnitaryMatrixMultiplication(64)
            self.classifier = nn.Sequential(
                nn.Flatten(), NonNegativeLinear(64, num_classes)
            )

            self.changed_layers = ["unitary_matrix", "classifier"]
        else:
            self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64, num_classes))

    def apply_gumbel_softmax(self, x):
        shape = x.shape
        if self.gumbel_dim == -1:
            x = x.view(*shape[:-2], -1)

        if self.training and self.tau > 0:
            x = x * nn.functional.gumbel_softmax(x, tau=self.tau, dim=self.gumbel_dim)
        else:
            index = x.argmax(dim=self.gumbel_dim, keepdim=True)
            mask = torch.zeros_like(x).scatter_(self.gumbel_dim, index, 1.0)
            x = x * mask

        if self.gumbel_dim == -1:
            x = x.view(*shape)
        return x

    def forward(self, x):
        out = self.features(x)

        ########################################
        if self.our_model:
            out = self.unitary_matrix(out)

            v_positive = torch.relu(out)
            v_positive = self.apply_gumbel_softmax(v_positive)

            v_negative = torch.relu(torch.neg(out))
            v_negative = self.apply_gumbel_softmax(v_negative)

            out = v_positive - v_negative
        ########################################

        out = self.avgpool(out)
        out = self.classifier(out)
        return out


@register_model()
def simple_cnn(**kwargs: Any) -> SimpleCNN:
    return SimpleCNN(**kwargs)


@register_model()
def own_simple_cnn(**kwargs: Any) -> SimpleCNN:
    return SimpleCNN(our_model=True, **kwargs)
