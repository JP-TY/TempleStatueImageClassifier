#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/jpty/Downloads/ChulaModel"
PY="$ROOT/.venv/bin/python"
cd "$ROOT"

score_fold() {
  local fold="$1"
  local split="$2"
  local out_dir="$ROOT/artifacts/ensemble/$fold"
  "$PY" ensemble.py \
    --data-dir "$ROOT/base_dataset" \
    --split "$split" \
    --checkpoint "$out_dir/efficientnet_s42/best.pt" \
    --checkpoint "$out_dir/efficientnet_s123/best.pt" \
    --checkpoint "$out_dir/mobilenet_s42/best.pt" \
    --output "$out_dir/ensemble_metrics.json"
  "$PY" ensemble.py \
    --data-dir "$ROOT/base_dataset" \
    --split "$split" \
    --checkpoint "$out_dir/efficientnet_s42/best.pt" \
    --checkpoint "$out_dir/efficientnet_s123/best.pt" \
    --checkpoint "$out_dir/mobilenet_s42/best.pt" \
    --tta-flip \
    --output "$out_dir/ensemble_tta_metrics.json"
}

score_fold fold_a val
score_fold fold_b train
echo "=== ensemble scoring complete ==="
