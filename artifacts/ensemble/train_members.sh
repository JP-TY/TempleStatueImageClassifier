#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/jpty/Downloads/ChulaModel"
PY="$ROOT/.venv/bin/python"
cd "$ROOT"

train_member() {
  local data_dir="$1"
  local output_dir="$2"
  local model="$3"
  local seed="$4"
  mkdir -p "$output_dir"
  echo "=== train data=$data_dir out=$output_dir model=$model seed=$seed ==="
  "$PY" train.py \
    --data-dir "$data_dir" \
    --output-dir "$output_dir" \
    --model "$model" \
    --seed "$seed" \
    | tee "$output_dir/train.log"
}

# Fold A: train on original train clips, select on original val.
train_member "$ROOT/base_dataset" "$ROOT/artifacts/ensemble/fold_a/efficientnet_s42" efficientnet_b0 42
train_member "$ROOT/base_dataset" "$ROOT/artifacts/ensemble/fold_a/efficientnet_s123" efficientnet_b0 123
train_member "$ROOT/base_dataset" "$ROOT/artifacts/ensemble/fold_a/mobilenet_s42" mobilenet_v3_small 42

# Fold B: train on original val clips via the swap view, select on original train.
train_member "$ROOT/artifacts/fold_b_view" "$ROOT/artifacts/ensemble/fold_b/efficientnet_s42" efficientnet_b0 42
train_member "$ROOT/artifacts/fold_b_view" "$ROOT/artifacts/ensemble/fold_b/efficientnet_s123" efficientnet_b0 123
train_member "$ROOT/artifacts/fold_b_view" "$ROOT/artifacts/ensemble/fold_b/mobilenet_s42" mobilenet_v3_small 42

echo "=== fold member training complete ==="
