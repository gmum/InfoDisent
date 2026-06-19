#!/usr/bin/env bash
# =============================================================================
# Train InfoDisent MaxViT-T on ImageNet (fine-tuning stage).
#
# The backbone is initialised from the torchvision pretrained weights
# (MaxVit_T_Weights.IMAGENET1K_V1) and then FROZEN.  Only the InfoDisent
# head (orthogonal map + non-negative classifier) is trained.
#
# Pretrained baseline weights are taken from:
#   https://docs.pytorch.org/vision/main/models.html
#
# Usage:
#   bash scripts/train_maxvit_imagenet.sh [GPU_ID] [OUTPUT_DATE]
#
# Arguments:
#   GPU_ID       CUDA device index (default: 0)
#   OUTPUT_DATE  Subdirectory name for results (default: today's date)
#
# Notes:
#   - MaxViT-T expects input size 224×224.
#   - The val resize is set to 224 (no additional crop) to match the
#     torchvision evaluation protocol for this model.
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
    # Load torchvision pretrained MaxViT-T backbone weights.
    # Weights page: https://docs.pytorch.org/vision/main/models.html
    RESUME_ARG="--weights MaxVit_T_Weights.IMAGENET1K_V1"
fi

python train.py \
    --data-path        "${DATA_PATH}" \
    --dataset-name     imagenet \
    --data_type        other \
    --model            own_maxvit_t \
    ${RESUME_ARG} \
    --output-dir       "${OUTPUT_DIR}/${OUTPUT_DATE}" \
    --epochs           80 \
    --batch-size       16 \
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
    --val-resize-size  224 \
    --val-crop-size    224 \
    --gumbel-dim       1 \
    --gumbel_tau       1.0 0.2 \
    --gumbel_range     20 80 \
    --gumbel_annealing_strategy cosine \
    --finetuning \
    --print-freq       500
