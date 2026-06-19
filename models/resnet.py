"""
InfoDisent ResNet variants.

Registers four torchvision-compatible model factories:

  base_resnet34 / base_resnet50
      Standard ResNet with the original average-pooling head.
      Useful as a accuracy-matched baseline.

  own_resnet34 / own_resnet50
      InfoDisent-equipped ResNet: the standard avg-pool head is replaced by
      (1) a learnable orthogonal rotation (UnitaryMatrixMultiplication),
      (2) sparse max-pooling via Gumbel-Softmax,
      (3) a non-negative linear classifier (NonNegativeLinear).

The ``changed_layers`` attribute lists the layer names trained during
fine-tuning; the backbone is frozen.
"""

from typing import Any, Callable, List, Optional, Type, Union

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet
from torchvision.models._api import WeightsEnum, register_model
from torchvision.models._utils import handle_legacy_interface
from torchvision.models.resnet import (
    BasicBlock,
    Bottleneck,
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
)

from .utils import GumbelScheduler, NonNegativeLinear, UnitaryMatrixMultiplication

__all__ = [
    "CustomResNet",
    "base_resnet18",
    "base_resnet34",
    "base_resnet50",
    "own_resnet18",
    "own_resnet34",
    "own_resnet50",
]


class CustomResNet(ResNet):
    """ResNet extended with the InfoDisent head.

    Args:
        block:       ResNet block type (BasicBlock or Bottleneck).
        layers:      Number of blocks per stage.
        num_classes: Number of output classes.
        gumbel_dim:  Dimension along which Gumbel-Softmax is applied.
                     Use ``-1`` to flatten spatial dimensions first (CNN mode),
                     use ``1`` to operate on the channel axis only (ViT-like).
        tau:         Initial Gumbel-Softmax temperature.
        **kwargs:    Forwarded to the torchvision ResNet constructor.
    """

    def __init__(
        self,
        block: Type[Union[BasicBlock, Bottleneck]],
        layers: List[int],
        num_classes: int = 1000,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Optional[List[bool]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        gumbel_dim: int = 1,
        tau: float = 1.0,
    ) -> None:
        super().__init__(
            block=block,
            layers=layers,
            num_classes=num_classes,
            zero_init_residual=zero_init_residual,
            groups=groups,
            width_per_group=width_per_group,
            replace_stride_with_dilation=replace_stride_with_dilation,
            norm_layer=norm_layer,
        )

        self.tau = tau
        self.gumbel_dim = gumbel_dim

        in_features = 512 * block.expansion
        self.unitary_matrix = UnitaryMatrixMultiplication(in_features)
        self.fc = NonNegativeLinear(in_features, num_classes)

        # Names of layers updated during fine-tuning; backbone is frozen.
        self.changed_layers = ["unitary_matrix", "fc"]

    # ------------------------------------------------------------------
    # Gumbel-Softmax sparse pooling
    # ------------------------------------------------------------------

    def apply_gumbel_softmax(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sparse max-pooling via Gumbel-Softmax.

        During training (``tau > 0``) a soft, differentiable approximation
        of argmax is used.  At inference the hard argmax mask is applied.

        Args:
            x: Feature map of shape ``(B, C, H, W)`` or ``(B, C)``.

        Returns:
            Sparse feature map of the same shape.
        """
        shape = x.shape
        if self.gumbel_dim == -1:
            # Flatten spatial dimensions: (B, C, H, W) → (B, C*H*W)
            x = x.view(*shape[:-2], -1)

        if self.training and self.tau > 0:
            x = x * F.gumbel_softmax(x, tau=self.tau, dim=self.gumbel_dim)
        else:
            # Hard argmax mask
            idx = x.argmax(dim=self.gumbel_dim, keepdim=True)
            mask = torch.zeros_like(x).scatter_(self.gumbel_dim, idx, 1.0)
            x = x * mask

        if self.gumbel_dim == -1:
            x = x.view(shape)
        return x

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        # Standard ResNet backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # InfoDisent head: orthogonal rotation → sparse positive/negative pooling
        x = self.unitary_matrix(x)
        v_pos = self.apply_gumbel_softmax(torch.relu(x))
        v_neg = self.apply_gumbel_softmax(torch.relu(-x))
        x = v_pos - v_neg

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ---------------------------------------------------------------------------
# Factory functions registered with torchvision
# ---------------------------------------------------------------------------

@register_model()
@handle_legacy_interface(weights=("pretrained", ResNet18_Weights.IMAGENET1K_V1))
def base_resnet18(
    *, weights: Optional[WeightsEnum] = None, progress: bool = True, **kwargs: Any
) -> ResNet:
    """Standard ResNet-18 (no InfoDisent head)."""
    from torchvision.models.resnet import resnet18
    return resnet18(weights=weights, progress=progress, **kwargs)


@register_model()
@handle_legacy_interface(weights=("pretrained", ResNet34_Weights.IMAGENET1K_V1))
def base_resnet34(
    *, weights: Optional[WeightsEnum] = None, progress: bool = True, **kwargs: Any
) -> ResNet:
    """Standard ResNet-34 (no InfoDisent head)."""
    from torchvision.models.resnet import resnet34
    return resnet34(weights=weights, progress=progress, **kwargs)


@register_model()
@handle_legacy_interface(weights=("pretrained", ResNet50_Weights.IMAGENET1K_V1))
def base_resnet50(
    *, weights: Optional[WeightsEnum] = None, progress: bool = True, **kwargs: Any
) -> ResNet:
    """Standard ResNet-50 (no InfoDisent head)."""
    from torchvision.models.resnet import resnet50
    return resnet50(weights=weights, progress=progress, **kwargs)


@register_model()
@handle_legacy_interface(weights=("pretrained", ResNet18_Weights.IMAGENET1K_V1))
def own_resnet18(
    *, weights: Optional[WeightsEnum] = None, progress: bool = True, **kwargs: Any
) -> CustomResNet:
    """ResNet-18 with InfoDisent head."""
    model = CustomResNet(BasicBlock, [2, 2, 2, 2], **kwargs)
    if weights is not None:
        model.load_state_dict(weights.get_state_dict(progress=progress), strict=False)
    return model


@register_model()
@handle_legacy_interface(weights=("pretrained", ResNet34_Weights.IMAGENET1K_V1))
def own_resnet34(
    *, weights: Optional[WeightsEnum] = None, progress: bool = True, **kwargs: Any
) -> CustomResNet:
    """ResNet-34 with InfoDisent head."""
    model = CustomResNet(BasicBlock, [3, 4, 6, 3], **kwargs)
    if weights is not None:
        model.load_state_dict(weights.get_state_dict(progress=progress), strict=False)
    return model


@register_model()
@handle_legacy_interface(weights=("pretrained", ResNet50_Weights.IMAGENET1K_V1))
def own_resnet50(
    *, weights: Optional[WeightsEnum] = None, progress: bool = True, **kwargs: Any
) -> CustomResNet:
    """ResNet-50 with InfoDisent head."""
    model = CustomResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    if weights is not None:
        model.load_state_dict(weights.get_state_dict(progress=progress), strict=False)
    return model
