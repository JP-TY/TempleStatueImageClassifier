#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/jpty/Downloads/ChulaModel"
PY="$ROOT/.venv/bin/python"
cd "$ROOT"

train_member() {
  local data_dir="$1"
  local output_dir="$2"
  local seed="$3"
  mkdir -p "$output_dir"
  echo "=== train data=$data_dir out=$output_dir recipe=baseline seed=$seed ==="
  "$PY" train.py \
    --data-dir "$data_dir" \
    --output-dir "$output_dir" \
    --model efficientnet_b0 \
    --recipe baseline \
    --seed "$seed" \
    | tee "$output_dir/train.log"
}

train_member "$ROOT/base_dataset" "$ROOT/artifacts/ensemble/fold_a/baseline_s123" 123
train_member "$ROOT/base_dataset" "$ROOT/artifacts/ensemble/fold_a/baseline_s7" 7
train_member "$ROOT/artifacts/fold_b_view" "$ROOT/artifacts/ensemble/fold_b/baseline_s123" 123
train_member "$ROOT/artifacts/fold_b_view" "$ROOT/artifacts/ensemble/fold_b/baseline_s7" 7

echo "=== baseline-recipe member training complete ==="
