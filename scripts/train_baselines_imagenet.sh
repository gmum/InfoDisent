#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Train ALL baseline models (no InfoDisent head) on ImageNet.
#
# Runs four backbones sequentially on a single GPU.
# For multi-GPU training pass --distributed to train.py and launch with
# torchrun.
#
# Usage:
#   bash scripts/train_baselines_imagenet.sh [GPU_ID] [OUTPUT_DATE]
# ---------------------------------------------------------------------------

set -euo pipefail

GPU_ID="${1:-0}"
OUTPUT_DATE="${2:-$(date +%Y-%m-%d)}"

DATA_PATH="/path/to/ImageNet"
OUTPUT_DIR="./results"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

COMMON_ARGS=(
    --data-path        "${DATA_PATH}"
    --dataset-name     imagenet
    --data_type        other
    --output-dir       "${OUTPUT_DIR}/${OUTPUT_DATE}"
    --epochs           90
    --batch-size       128
    --workers          10
    --opt              sgd
    --lr               0.1
    --wd               1e-4
    --lr-scheduler     steplr
    --lr-step-size     30
    --lr-gamma         0.1
    --lr-warmup-epochs 5
    --lr-warmup-method linear
    --label-smoothing  0.1
    --use-v2
    --gumbel-dim       -1
    --gumbel_tau       0.0 0.0
    --gumbel_range     1  90
    --print-freq       500
    --amp
)

for MODEL in base_resnet34 base_resnet50 base_densenet121 base_convnext_tiny; do
    echo "================================================================"
    echo " Training baseline: ${MODEL}"
    echo "================================================================"
    python train.py "${COMMON_ARGS[@]}" --model "${MODEL}"
done

echo "All baselines finished."
