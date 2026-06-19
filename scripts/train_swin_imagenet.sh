#!/usr/bin/env bash
# =============================================================================
# Train InfoDisent Swin Transformer V2-S on ImageNet (fine-tuning stage).
#
# The backbone is initialised from the torchvision pretrained weights
# (Swin_V2_S_Weights.IMAGENET1K_V1) and then FROZEN.  Only the InfoDisent
# head (orthogonal map + non-negative classifier) is trained.
#
# Pretrained baseline weights are taken from:
#   https://docs.pytorch.org/vision/main/models.html
#
# Usage:
#   bash scripts/train_swin_imagenet.sh [GPU_ID] [OUTPUT_DATE]
#
# Arguments:
#   GPU_ID       CUDA device index (default: 0)
#   OUTPUT_DATE  Subdirectory name for results (default: today's date)
#
# Notes:
#   - Swin V2-S expects input size 256×256; val crop is 256.
#   - Set RESUME to fine-tune from a previous InfoDisent checkpoint instead
#     of the torchvision pretrained weights.
# =============================================================================

set -euo pipefail

GPU_ID="${1:-0}"
OUTPUT_DATE="${2:-$(date +%Y-%m-%d)}"

# ── User configuration ───────────────────────────────────────────────────────
# ImageNet root (standard ImageFolder layout):
#   <DATA_PATH>/train/<synset>/*.JPEG
#   <DATA_PATH>/val/<synset>/*.JPEG
DATA_PATH="/path/to/ImageNet"

# Set to a .pth checkpoint path to resume from a previous run;
# leave empty to start from torchvision ImageNet pretrained weights.
RESUME=""

OUTPUT_DIR="./results"
# ─────────────────────────────────────────────────────────────────────────────

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

RESUME_ARG=""
if [[ -n "${RESUME}" ]]; then
    RESUME_ARG="--resume ${RESUME}"
else
    # Load torchvision pretrained Swin V2-S backbone weights.
    # Weights page: https://docs.pytorch.org/vision/main/models.html
    RESUME_ARG="--weights Swin_V2_S_Weights.IMAGENET1K_V1"
fi

python train.py \
    --data-path        "${DATA_PATH}" \
    --dataset-name     imagenet \
    --data_type        other \
    --model            own_swin_v2_s \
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
    --val-resize-size  270 \
    --val-crop-size    256 \
    --gumbel-dim       1 \
    --gumbel_tau       1.0 0.2 \
    --gumbel_range     20 80 \
    --gumbel_annealing_strategy cosine \
    --finetuning \
    --print-freq       500
