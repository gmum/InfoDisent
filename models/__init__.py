"""
InfoDisent model registry.

All model factories defined here are registered with torchvision via
``@register_model`` so they can be instantiated with::

    import torchvision
    import models  # triggers registration

    model = torchvision.models.get_model("own_resnet34", num_classes=200)

Available model names
---------------------
CNN backbones:
    base_resnet18, base_resnet34, base_resnet50
    own_resnet18,  own_resnet34,  own_resnet50
    base_densenet121, own_densenet121
    base_convnext_tiny, base_convnext_large
    own_convnext_tiny,  own_convnext_large
    simple_cnn, own_simple_cnn

Transformer backbones:
    base_vit_b_16,     own_vit_b_16
    base_swin_v2_s,    own_swin_v2_s
    base_maxvit_t,     own_maxvit_t
"""

from .convnext import *
from .densenet import *
from .maxvit import *
from .resnet import *
from .simple_cnn import *
from .swin_transformer import *
from .utils import GumbelScheduler, NonNegativeLinear, UnitaryMatrixMultiplication, train_phase
from .vision_transformer import *
