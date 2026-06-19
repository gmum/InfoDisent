#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Train InfoDisent ConvNeXt-Tiny on CUB-200-2011 (fine-tuning stage).
#
# Usage:
#   bash scripts/train_convnext_cub.sh [GPU_ID] [OUTPUT_DATE]
# ---------------------------------------------------------------------------

set -euo pipefail

GPU_ID="${1:-0}"
OUTPUT_DATE="${2:-$(date +%Y-%m-%d)}"

DATA_PATH="/path/to/CUB_200_2011/cub200_cropped"
RESUME=""
OUTPUT_DIR="./results"
MODEL="own_convnext_tiny"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

RESUME_ARG=""
if [[ -n "${RESUME}" ]]; then RESUME_ARG="--resume ${RESUME}"; fi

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
