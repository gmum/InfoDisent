#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Train InfoDisent ResNet-34 or ResNet-50 on ImageNet (fine-tuning stage).
#
# Usage:
#   bash scripts/train_resnet_imagenet.sh [GPU_ID] [OUTPUT_DATE]
#
# Notes:
#   - Expects ImageNet in standard ImageFolder layout:
#       <DATA_PATH>/train/<synset>/*.JPEG
#       <DATA_PATH>/val/<synset>/*.JPEG
#   - Set RESUME to start from a pretrained checkpoint.
# ---------------------------------------------------------------------------

set -euo pipefail

GPU_ID="${1:-0}"
OUTPUT_DATE="${2:-$(date +%Y-%m-%d)}"

# ── User configuration ──────────────────────────────────────────────────────
DATA_PATH="/path/to/ImageNet"
RESUME=""
OUTPUT_DIR="./results"
MODEL="own_resnet34"   # own_resnet34 | own_resnet50
# ────────────────────────────────────────────────────────────────────────────

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

RESUME_ARG=""
if [[ -n "${RESUME}" ]]; then
    RESUME_ARG="--resume ${RESUME}"
fi

python train.py \
    --data-path        "${DATA_PATH}" \
    --dataset-name     imagenet \
    --data_type        other \
    --model            "${MODEL}" \
    ${RESUME_ARG} \
    --output-dir       "${OUTPUT_DIR}/${OUTPUT_DATE}" \
    --epochs           80 \
    --batch-size       64 \
    --workers          10 \
    --opt              sgd \
    --lr               5e-6 \
    --wd               1e-4 \
    --lr-scheduler     reducelronplateau \
    --lr-step-size     20 \
    --lr-gamma         0.5 \
    --lr-warmup-epochs 0 \
    --label-smoothing  0.0 \
    --mixup-alpha      0.0 \
    --cutmix-alpha     0.0 \
    --use-v2 \
    --gumbel-dim       -1 \
    --gumbel_tau       1.0 0.2 \
    --gumbel_range     20 80 \
    --gumbel_annealing_strategy cosine \
    --finetuning \
    --print-freq       500
