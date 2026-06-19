#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Train ALL baseline models (no InfoDisent head) on CUB-200-2011.
#
# Runs three backbones sequentially on a single GPU:
#   base_resnet34, base_resnet50, base_densenet121, base_convnext_tiny
#
# Usage:
#   bash scripts/train_baselines_cub.sh [GPU_ID] [OUTPUT_DATE]
# ---------------------------------------------------------------------------

set -euo pipefail

GPU_ID="${1:-0}"
OUTPUT_DATE="${2:-$(date +%Y-%m-%d)}"

DATA_PATH="/path/to/CUB_200_2011/cub200_cropped"
OUTPUT_DIR="./results"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

COMMON_ARGS=(
    --data-path        "${DATA_PATH}"
    --dataset-name     CUB_200_2011
    --data_type        cropped
    --output-dir       "${OUTPUT_DIR}/${OUTPUT_DATE}"
    --epochs           90
    --batch-size       32
    --workers          8
    --opt              sgd
    --lr               0.01
    --wd               1e-4
    --lr-scheduler     steplr
    --lr-step-size     30
    --lr-gamma         0.1
    --lr-warmup-epochs 0
    --label-smoothing  0.0
    --use-v2
    --gumbel-dim       -1
    --gumbel_tau       0.0 0.0
    --gumbel_range     1  90
    --print-freq       50
)

for MODEL in base_resnet34 base_resnet50 base_densenet121 base_convnext_tiny; do
    echo "================================================================"
    echo " Training baseline: ${MODEL}"
    echo "================================================================"
    python train.py "${COMMON_ARGS[@]}" --model "${MODEL}"
done

echo "All baselines finished."
