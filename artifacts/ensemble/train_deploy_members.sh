#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/jpty/Downloads/ChulaModel"
PY="$ROOT/.venv/bin/python"
cd "$ROOT"

train_member() {
  local output_dir="$1"
  local seed="$2"
  mkdir -p "$output_dir"
  echo "=== deploy train-all recipe=baseline seed=$seed out=$output_dir ==="
  "$PY" train.py \
    --data-dir "$ROOT/base_dataset" \
    --output-dir "$output_dir" \
    --model efficientnet_b0 \
    --recipe baseline \
    --seed "$seed" \
    --train-all \
    | tee "$output_dir/train.log"
}

train_member "$ROOT/artifacts/ensemble/deploy/baseline_s42" 42
train_member "$ROOT/artifacts/ensemble/deploy/baseline_s123" 123
train_member "$ROOT/artifacts/ensemble/deploy/baseline_s7" 7

echo "=== deployment ensemble training complete ==="
