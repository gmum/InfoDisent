#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Train InfoDisent ResNet-34 or ResNet-50 on CUB-200-2011 (fine-tuning stage).
#
# Usage:
#   bash scripts/train_resnet_cub.sh [GPU_ID] [OUTPUT_DATE]
#
# Arguments:
#   GPU_ID       CUDA device index (default: 0)
#   OUTPUT_DATE  Subdirectory name for results (default: today's date)
#
# Examples:
#   bash scripts/train_resnet_cub.sh
#   bash scripts/train_resnet_cub.sh 1
#   bash scripts/train_resnet_cub.sh 0 2025-08-01
#
# Notes:
#   - Set DATA_PATH to the root of your CUB-200-2011 dataset before running.
#   - Set RESUME to the path of a pretrained checkpoint to fine-tune from.
#   - Results are saved to OUTPUT_DIR/<OUTPUT_DATE>/<timestamp>/.
# ---------------------------------------------------------------------------

set -euo pipefail

GPU_ID="${1:-0}"
OUTPUT_DATE="${2:-$(date +%Y-%m-%d)}"

# ── User configuration ──────────────────────────────────────────────────────
# Path to the cropped CUB-200-2011 dataset (ImageFolder layout):
#   <DATA_PATH>/train/<class_name>/*.jpg
#   <DATA_PATH>/val/<class_name>/*.jpg
DATA_PATH="/path/to/CUB_200_2011/cub200_cropped"

# Checkpoint to resume from (leave empty to train from scratch):
RESUME=""

# Directory where run subdirectories will be created:
OUTPUT_DIR="./results"

# Model: own_resnet34 | own_resnet50 | base_resnet34 | base_resnet50
MODEL="own_resnet34"
# ────────────────────────────────────────────────────────────────────────────

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

RESUME_ARG=""
if [[ -n "${RESUME}" ]]; then
    RESUME_ARG="--resume ${RESUME}"
fi

python train.py \
    --data-path        "${DATA_PATH}" \
    --dataset-name     CUB_200_2011 \
    --data_type        cropped \
    --model            "${MODEL}" \
    ${RESUME_ARG} \
    --output-dir       "${OUTPUT_DIR}/${OUTPUT_DATE}" \
    --epochs           25 \
    --batch-size       16 \
    --workers          8 \
    --opt              adamw \
    --lr               1e-5 \
    --wd               1e-4 \
    --lr-scheduler     reducelronplateau \
    --lr-warmup-epochs 0 \
    --label-smoothing  0.0 \
    --mixup-alpha      0.0 \
    --cutmix-alpha     0.0 \
    --use-v2 \
    --gumbel-dim       -1 \
    --gumbel_tau       1.0 0.2 \
    --gumbel_range     5 25 \
    --gumbel_annealing_strategy cosine \
    --finetuning \
    --print-freq       50
