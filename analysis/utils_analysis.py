"""
utils_analysis.py — Shared analysis utilities for InfoDisent notebooks.

Provides four public functions used across the analysis notebooks:

    load_data(args, data_type, output_train=False)
        Build torchvision datasets from a parsed training-args namespace.

    patch_model_for_representation(model, model_name, output_rep=False)
        Monkey-patch model.forward to return (logits, heatmap[, rep]).

    generate_heatmap(model, final_layer, images, labels, device, draw_mode)
        Compute the per-channel class-activation decomposition.

    get_last_layer(model)
        Return the final nn.Linear classification layer.
"""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import ImageFolder
from torchvision.models import (
    ConvNeXt,
    DenseNet,
    MaxVit,
    ResNet,
    SwinTransformer,
    VisionTransformer,
)
from torchvision.transforms.v2 import InterpolationMode

from models import CustomVisionTransformer
from utils import presets


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(args, data_type: str, output_train: bool = False):
    """Build validation (and optionally training) ImageFolder datasets.

    Args:
        args:         Parsed argument namespace from train.get_args_parser().
        data_type:    One of ``"cropped"``, ``"full"``, ``"other"``.
        output_train: If True, also return the training split.

    Returns:
        dataset_test                if output_train is False.
        (dataset_train, dataset_test) if output_train is True.
    """
    interpolation = InterpolationMode(args.interpolation)

    val_dir = Path(args.data_path) / "val"
    val_dir = str(val_dir) if val_dir.is_dir() else args.data_path

    if data_type == "cropped":
        tfm = presets.ClassificationCropped(
            resize_size=args.val_crop_size,
            interpolation=interpolation,
            use_v2=args.use_v2,
        )
    elif data_type == "full":
        tfm = presets.ClassificationFull(
            resize_size=args.val_crop_size,
            interpolation=interpolation,
            train=False,
            use_v2=args.use_v2,
        )
    else:
        tfm = presets.ClassificationPresetEval(
            crop_size=args.val_crop_size,
            resize_size=args.val_resize_size,
            interpolation=interpolation,
            use_v2=args.use_v2,
        )

    dataset_test = ImageFolder(val_dir, tfm)

    if not output_train:
        return dataset_test

    trn_dir = Path(args.data_path) / "train"
    trn_dir = str(trn_dir) if trn_dir.is_dir() else args.data_path
    return ImageFolder(trn_dir, tfm), dataset_test


# ---------------------------------------------------------------------------
# Model patching
# ---------------------------------------------------------------------------

def patch_model_for_representation(
    model: torch.nn.Module,
    model_name: str,
    output_rep: bool = False,
) -> None:
    """Monkey-patch model.forward to expose (logits, heatmap[, rep]).

    The patch is applied in-place; nothing is returned.

    Args:
        model:       Trained model instance.
        model_name:  String key used to select the correct forward template
                     (e.g. ``"own_resnet34"``, ``"densenet121"``).
        output_rep:  If True the patched forward returns a 3-tuple
                     ``(logits, heatmap, representation)`` where
                     ``representation`` is the tensor immediately after the
                     orthogonal map (InfoDisent) or the final feature map
                     (baseline).  If False only ``(logits, heatmap)`` is
                     returned.

    Raises:
        NotImplementedError: For unsupported model names.
    """
    # ------------------------------------------------------------------
    # Helper: build the return statement according to output_rep flag.
    # We define one forward function per architecture family and attach it.
    # ------------------------------------------------------------------

    if model_name in ("own_resnet34", "own_resnet50"):
        def fwd(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            rep = self.unitary_matrix(x)
            v_pos = self.apply_gumbel_softmax(torch.relu(rep))
            v_neg = self.apply_gumbel_softmax(torch.relu(-rep))
            heatmap = v_pos - v_neg
            out = self.avgpool(heatmap)
            out = torch.flatten(out, 1)
            out = self.fc(out)
            return (out, heatmap, rep) if output_rep else (out, heatmap)

    elif model_name == "own_densenet121":
        def fwd(self, x):
            features = self.features(x)
            rep = self.unitary_matrix(features)
            v_pos = self.apply_gumbel_softmax(torch.relu(rep))
            v_neg = self.apply_gumbel_softmax(torch.relu(-rep))
            heatmap = v_pos - v_neg
            out = torch.nn.functional.adaptive_avg_pool2d(heatmap, (1, 1))
            out = torch.flatten(out, 1)
            out = self.classifier(out)
            return (out, heatmap, rep) if output_rep else (out, heatmap)

    elif model_name in ("own_convnext_tiny", "own_convnext_large"):
        def fwd(self, x):
            x = self.features(x)
            rep = self.unitary_matrix(x)
            v_pos = self.apply_gumbel_softmax(torch.relu(rep))
            v_neg = self.apply_gumbel_softmax(torch.relu(-rep))
            heatmap = v_pos - v_neg
            out = self.avgpool(heatmap)
            out = self.classifier[1:](out)
            return (out, heatmap, rep) if output_rep else (out, heatmap)

    elif model_name == "own_vit_b_16":
        def fwd(self, x):
            x = self._process_input(x)
            x = torch.cat([self.class_token.expand(x.shape[0], -1, -1), x], dim=1)
            x = self.encoder(x)
            rep = self.unitary_matrix(x)
            v_pos = self.apply_gumbel_softmax(torch.relu(rep))
            v_neg = self.apply_gumbel_softmax(torch.relu(-rep))
            heatmap = v_pos - v_neg
            out = self.heads(heatmap[:, 0])
            return (out, heatmap, rep) if output_rep else (out, heatmap)

    elif model_name == "own_swin_v2_s":
        def fwd(self, x):
            x = self.features(x)
            x = self.norm(x)
            x = self.permute(x)
            rep = self.unitary_matrix(x)
            v_pos = self.apply_gumbel_softmax(torch.relu(rep))
            v_neg = self.apply_gumbel_softmax(torch.relu(-rep))
            heatmap = v_pos - v_neg
            out = self.avgpool(heatmap)
            out = self.flatten(out)
            out = self.head(out)
            return (out, heatmap, rep) if output_rep else (out, heatmap)

    elif model_name == "own_maxvit_t":
        def fwd(self, x):
            x = self.stem(x)
            for block in self.blocks:
                x = block(x)
            rep = self.unitary_matrix(x)
            v_pos = self.apply_gumbel_softmax(torch.relu(rep))
            v_neg = self.apply_gumbel_softmax(torch.relu(-rep))
            heatmap = v_pos - v_neg
            out = self.classifier(heatmap)
            return (out, heatmap, rep) if output_rep else (out, heatmap)

    # -- Baseline (non-InfoDisent) models ------------------------------------
    elif model_name in ("resnet34", "resnet50"):
        def fwd(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            heatmap = self.layer4(x)
            out = self.avgpool(heatmap)
            out = torch.flatten(out, 1)
            out = self.fc(out)
            return (out, heatmap, heatmap) if output_rep else (out, heatmap)

    elif model_name == "densenet121":
        def fwd(self, x):
            features = self.features(x)
            heatmap = torch.nn.functional.relu(features, inplace=True)
            out = torch.nn.functional.adaptive_avg_pool2d(heatmap, (1, 1))
            out = torch.flatten(out, 1)
            out = self.classifier(out)
            return (out, heatmap, heatmap) if output_rep else (out, heatmap)

    elif model_name in ("convnext_tiny", "convnext_large"):
        eps = model.classifier[0].eps
        gamma = model.classifier[0].weight
        beta = model.classifier[0].bias

        def fwd(self, x):
            x = self.features(x)
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            var  = x.mean(dim=(2, 3), keepdim=True).var(dim=1, keepdim=True, unbiased=False)
            heatmap = (x - mean).div((var + eps).sqrt()).mul(
                gamma.view(1, -1, 1, 1)
            ).add(beta.view(1, -1, 1, 1))
            out = self.avgpool(heatmap)
            out = self.classifier[1:](out)
            return (out, heatmap, heatmap) if output_rep else (out, heatmap)

    elif model_name == "vit_b_16":
        def fwd(self, x):
            x = self._process_input(x)
            x = torch.cat([self.class_token.expand(x.shape[0], -1, -1), x], dim=1)
            heatmap = self.encoder(x)
            out = self.heads(heatmap[:, 0])
            return (out, heatmap, heatmap) if output_rep else (out, heatmap)

    elif model_name == "swin_v2_s":
        def fwd(self, x):
            x = self.features(x)
            x = self.norm(x)
            heatmap = self.permute(x)
            out = self.avgpool(heatmap)
            out = self.flatten(out)
            out = self.head(out)
            return (out, heatmap, heatmap) if output_rep else (out, heatmap)

    elif model_name == "maxvit_t":
        def fwd(self, x):
            x = self.stem(x)
            for block in self.blocks:
                x = block(x)
            heatmap = x
            out = self.classifier(heatmap)
            return (out, heatmap, heatmap) if output_rep else (out, heatmap)

    else:
        raise NotImplementedError(f"patch_model_for_representation: unsupported model '{model_name}'")

    model.forward = types.MethodType(fwd, model)


# ---------------------------------------------------------------------------
# Heatmap verification helper
# ---------------------------------------------------------------------------

def find_smallest_atol(t1: torch.Tensor, t2: torch.Tensor) -> int | None:
    """Return the smallest exponent k such that allclose(t1, t2, atol=10^k).

    Used to verify that the per-channel heatmap decomposition exactly
    reconstructs the model logit.

    Returns:
        Integer k in [-8, -1], or None if no match is found in that range.
    """
    if t1.shape != t2.shape:
        return None
    for k in range(-8, 0):
        if torch.allclose(t1, t2, atol=10 ** k):
            return k
    print(f"  Warning: max diff = {(t1 - t2).abs().max():.4g}")
    return None


# ---------------------------------------------------------------------------
# Heatmap generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_heatmap(
    model: torch.nn.Module,
    final_layer: torch.nn.Linear,
    input_images: torch.Tensor,
    true_labels: torch.Tensor,
    device: torch.device,
    draw_mode: bool = True,
) -> tuple:
    """Compute the per-channel class-activation heatmap.

    Decomposes the model logit for the true class into per-channel
    contributions:  logit_y = sum_k  w_{y,k} * z_k(x)

    where w_{y,k} are classifier weights and z_k(x) are the (pooled)
    channel activations.  This is the decomposition described in the paper.

    Args:
        model:        Patched model that returns (logits, feature_maps, ...).
        final_layer:  Final nn.Linear layer (from get_last_layer).
        input_images: (B, C, H, W) tensor — will be moved to device.
        true_labels:  (B,) integer tensor — will be moved to device.
        device:       Target device.
        draw_mode:    If True  → return spatial heatmap (B', K, H_fm, W_fm).
                      If False → return pooled vector  (B', K) for sparsity
                      analysis (fewer spatial dimensions = faster).

    Returns:
        heatmap (Tensor | None): Decomposed activations, None if no correct
            predictions in the batch.
        correct_mask (BoolTensor): Mask of shape (B,) selecting correct preds.
        atol_exp (int | None): Exponent from find_smallest_atol for the
            decomposition verification.
    """
    images  = input_images.to(device, non_blocking=True)
    labels  = true_labels.to(device, non_blocking=True)

    logits, feature_maps = model(images)[:2]  # ignore optional rep output

    correct_mask = labels == logits.argmax(1)
    if not correct_mask.any():
        return None, correct_mask, None

    # Keep only correctly classified samples
    images, logits, feature_maps, labels = (
        t[correct_mask] for t in [images, logits, feature_maps, labels]
    )

    # ------------------------------------------------------------------
    # Optional: pool spatial dimensions for non-draw mode
    # ------------------------------------------------------------------
    if not draw_mode:
        if isinstance(model, (ResNet, SwinTransformer)):
            feature_maps = model.avgpool(feature_maps).flatten(1)
        elif isinstance(model, (DenseNet, ConvNeXt)):
            feature_maps = torch.nn.functional.adaptive_avg_pool2d(
                feature_maps, (1, 1)
            ).flatten(1)
        elif type(model) is CustomVisionTransformer:
            feature_maps = feature_maps.mean(dim=model.gumbel_dim)
        elif isinstance(model, VisionTransformer):
            feature_maps = feature_maps[:, 0]

    if isinstance(model, MaxVit):
        feature_maps = (
            model.classifier[:-1](feature_maps)
            if not draw_mode
            else model.classifier[:-1](feature_maps).unsqueeze(-1).unsqueeze(-1)
            * feature_maps.div(feature_maps.sum(dim=[-2, -1], keepdim=True))
        )

    # ------------------------------------------------------------------
    # Weighted decomposition:  heatmap_k = w_{y,k} * z_k(x)
    # Non-negative head → take abs of weights (they are stored as abs
    # already, but abs() here makes the decomposition work for both).
    # ------------------------------------------------------------------
    weights = (
        final_layer.weight[labels].abs()
        if model.__class__.__name__.startswith("Custom")
        else final_layer.weight[labels]
    )

    if isinstance(model, VisionTransformer):
        einstr, mul_ch = ("bi,bai->bia", 2) if draw_mode else ("bi,bi->bi", 1)
    else:
        einstr, mul_ch = ("bi,biwh->biwh", 3) if draw_mode else ("bi,bi->bi", 1)

    heatmap = torch.einsum(einstr, weights, feature_maps)

    # Add bias contribution (distributed uniformly across channels)
    if final_layer.bias is not None:
        pad = (-1, *((1,) * mul_ch))
        heatmap = heatmap + final_layer.bias[labels].view(*pad) / heatmap.shape[1]

    # ------------------------------------------------------------------
    # Verify exact decomposition: sum(heatmap) should equal the logit
    # ------------------------------------------------------------------
    if draw_mode:
        if isinstance(model, VisionTransformer):
            logit_recon = heatmap.sum(dim=[-2, -1]).div(heatmap.shape[-1])
        elif isinstance(model, MaxVit):
            logit_recon = heatmap.sum(dim=[-3, -2, -1])
        else:
            logit_recon = heatmap.sum(dim=[-3, -2, -1]).div(
                np.prod(heatmap.shape[-2:])
            )
    else:
        logit_recon = heatmap.sum(-1)

    atol_exp = find_smallest_atol(logits[range(len(labels)), labels], logit_recon)
    assert atol_exp is not None, "Heatmap decomposition does not match logit."

    # Reshape ViT tokens back to spatial grid
    if isinstance(model, VisionTransformer) and draw_mode:
        B, _, H, W = images.shape
        nh, nw = H // model.patch_size, W // model.patch_size
        heatmap = heatmap[..., 1:].view(B, -1, nh, nw)

    return heatmap, correct_mask, atol_exp


# ---------------------------------------------------------------------------
# Final-layer accessor
# ---------------------------------------------------------------------------

def get_last_layer(model: torch.nn.Module) -> torch.nn.Linear:
    """Return the final linear classification layer of a supported backbone.

    Args:
        model: Any supported torchvision or InfoDisent model instance.

    Returns:
        The nn.Linear layer used to produce class logits.

    Raises:
        NotImplementedError: For unsupported model types.
    """
    if isinstance(model, ResNet):
        return model.fc
    if isinstance(model, DenseNet):
        return model.classifier
    if isinstance(model, (ConvNeXt, MaxVit)):
        return model.classifier[-1]
    if isinstance(model, VisionTransformer):
        return model.heads.head
    if isinstance(model, SwinTransformer):
        return model.head
    raise NotImplementedError(f"get_last_layer: unsupported model type {type(model)}")
