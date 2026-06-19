#!/usr/bin/env bash
# =============================================================================
# Train InfoDisent Vision Transformer (ViT-B/16) on ImageNet (fine-tuning).
#
# The backbone is initialised from the torchvision pretrained weights
# (ViT_B_16_Weights.IMAGENET1K_V1) and then FROZEN.  Only the InfoDisent
# head (orthogonal map + non-negative classifier) is trained.
#
# Pretrained baseline weights are taken from:
#   https://docs.pytorch.org/vision/main/models.html
#
# Usage:
#   bash scripts/train_vit_imagenet.sh [GPU_ID] [OUTPUT_DATE]
#
# Arguments:
#   GPU_ID       CUDA device index (default: 0)
#   OUTPUT_DATE  Subdirectory name for results (default: today's date)
#
# Notes:
#   - ViT-B/16 uses gumbel-dim=1 (channel axis), not -1 (spatial flatten),
#     because the ViT produces a 1-D class token — there are no spatial dims
#     to flatten.  This matches the forward pass in models/vision_transformer.py.
#   - Standard input size is 224×224.
#   - Set RESUME to fine-tune from a previous InfoDisent checkpoint instead
#     of the torchvision pretrained weights.
# =============================================================================

set -euo pipefail

GPU_ID="${1:-0}"
OUTPUT_DATE="${2:-$(date +%Y-%m-%d)}"

# ── User configuration ───────────────────────────────────────────────────────
DATA_PATH="/path/to/ImageNet"
RESUME=""
OUTPUT_DIR="./results"
# ─────────────────────────────────────────────────────────────────────────────

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

RESUME_ARG=""
if [[ -n "${RESUME}" ]]; then
    RESUME_ARG="--resume ${RESUME}"
else
    # Load torchvision pretrained ViT-B/16 backbone weights.
    # Weights page: https://docs.pytorch.org/vision/main/models.html
    RESUME_ARG="--weights ViT_B_16_Weights.IMAGENET1K_V1"
fi

python train.py \
    --data-path        "${DATA_PATH}" \
    --dataset-name     imagenet \
    --data_type        other \
    --model            own_vit_b_16 \
    ${RESUME_ARG} \
    --output-dir       "${OUTPUT_DIR}/${OUTPUT_DATE}" \
    --epochs           80 \
    --batch-size       32 \
    --workers          10 \
    --opt              adamw \
    --lr               1e-5 \
    --wd               1e-4 \
    --lr-scheduler     reducelronplateau \
    --lr-warmup-epochs 0 \
    --label-smoothing  0.0 \
    --mixup-alpha      0.0 \
    --cutmix-alpha     0.0 \
    --use-v2 \
    --val-resize-size  256 \
    --val-crop-size    224 \
    --gumbel-dim       1 \
    --gumbel_tau       1.0 0.2 \
    --gumbel_range     20 80 \
    --gumbel_annealing_strategy cosine \
    --finetuning \
    --print-freq       500
