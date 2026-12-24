# Project guide

This guide explains how to set up the temple statue classifier, how the data are organized, and how to train, score, and run predictions.

## 1. What the project does

The task is closed-set classification of 16 named Buddha statues plus a temple-background class. Input images are JPEG frames from short walk-around videos. Consecutive frames from the same clip are highly correlated, so evaluation is done by holding out a whole clip, not by shuffling frames.

The current headline result is the three-member ensemble on the original clips:

| Fold | Held-out frames | Frame accuracy | Clip majority |
|---|---:|---:|---:|
| A | val, 1,241 | 99.19% (1,231/1,241) | 100% (18/18) |
| B | train, 1,397 | 82.10% (1,147/1,397) | 94.44% (17/18) |
| Average | | **90.65%** | 97.22% |

The earlier single-model fold average was 90.28%. Neither number is a new-day or new-phone accuracy. There is still no independent test visit.

## 2. Setup

Requirements: Python 3.11, a CUDA GPU if you want to retrain, and the packages in `requirements.txt`.

```bash
cd /path/to/ChulaModel
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The saved environment used for the reported runs was PyTorch 2.16.0+cu132, torchvision 0.29.2+cu132, and an NVIDIA GeForce RTX 3050 Ti Laptop GPU.

Check that the environment can see the GPU:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. Data layout

```text
base_dataset/
  train/<class>/*.jpg
  val/<class>/*.jpg
  test/<class>/          # empty until a later visit is photographed
base_dataset_clean/      # cleaned copy of train and val
classes.txt
```

Rules that must stay intact:

- Keep clip-level splits. Do not shuffle frames across `train/` and `val/`.
- Train statue clips use a `b` suffix, for example `statue1_02b_000010.jpg`. Val statue clips use the bare class name, for example `statue1_02_000010.jpg`.
- Put new photos from another visit only in `base_dataset/test/<class>/`.
- Do not copy train or val frames into test.
- `base_dataset.zip` is the original archive. It is not stored in git because it exceeds GitHub's file-size limit.

`base_dataset_clean/` was produced by `clean_frames.py`. That script drops frames where the named statue is mostly out of frame, crops neighbor leaks, and purges background frames that still contain a statue. Re-running it deletes and rebuilds `base_dataset_clean/`.

```bash
.venv/bin/python clean_frames.py
```

## 4. Classes

The model uses the order in `classes.txt`:

```text
statue1_02
statue1_03
statue1_04
statue1_05
statue1_06
statue1_07
statue1_08
statue3_01
statue3_02
statue3_03
statue3_04
statue3_05
statue3_09
statue3_10
statue3_11
statue3_12
templebackground
```

The hard lookalikes are the grey seated Buddhas `statue3_09`, `statue3_10`, and `statue3_11`. On Fold B, `statue3_10` remains the main failure.

## 5. Training

`train.py` fine-tunes in two stages: classifier head first, then the last three backbone blocks. The default model is EfficientNet-B0.

Two augmentation recipes are available:

- `--recipe baseline`: resize, random crop, horizontal flip, and light color jitter. This is the recipe used by the original checkpoints and the headline ensemble.
- `--recipe current`: adds rotation and a bounded random resized crop. This recipe weakened Fold B.

### Fold A

```bash
.venv/bin/python train.py \
  --data-dir base_dataset \
  --output-dir artifacts/my_fold_a \
  --model efficientnet_b0 \
  --recipe baseline \
  --seed 42
```

This trains on `base_dataset/train` and selects the best epoch on `base_dataset/val`.

### Fold B

Fold B swaps the clips. Recreate the local view directory first. These symlinks are machine-specific and are not stored in git.

```bash
mkdir -p artifacts/fold_b_view
ln -sfn "$(pwd)/base_dataset/val" artifacts/fold_b_view/train
ln -sfn "$(pwd)/base_dataset/train" artifacts/fold_b_view/val

.venv/bin/python train.py \
  --data-dir artifacts/fold_b_view \
  --output-dir artifacts/my_fold_b \
  --model efficientnet_b0 \
  --recipe baseline \
  --seed 42
```

### Both-clip deployment training

Use this only after the clip-swap scores are known. The run sees every available clip, so its training accuracy is not an evaluation score.

```bash
.venv/bin/python train.py \
  --data-dir base_dataset_clean \
  --output-dir artifacts/my_deploy \
  --recipe baseline \
  --train-all
```

Useful training flags: `--model`, `--seed`, `--batch-size`, `--head-epochs`, `--finetune-epochs`, `--recipe`.

## 6. Evaluation

### Single checkpoint on val

```bash
.venv/bin/python evaluate.py \
  --checkpoint artifacts/best.pt \
  --output artifacts/val_metrics.json
```

`evaluate.py` always scores `val/`. That is Fold A. It is not the Fold B score.

### Ensemble on a held-out split

`ensemble.py` averages member softmax vectors. Repeat `--checkpoint` for each member. Use `--split val` for Fold A and `--split train` for Fold B.

Headline Fold A ensemble:

```bash
.venv/bin/python ensemble.py \
  --split val \
  --checkpoint artifacts/best.pt \
  --checkpoint artifacts/ensemble/fold_a/baseline_s123/best.pt \
  --checkpoint artifacts/ensemble/fold_a/baseline_s7/best.pt \
  --output artifacts/ensemble/fold_a/baseline_ensemble_metrics.json
```

Headline Fold B ensemble:

```bash
.venv/bin/python ensemble.py \
  --split train \
  --checkpoint artifacts/fold_b/best.pt \
  --checkpoint artifacts/ensemble/fold_b/baseline_s123/best.pt \
  --checkpoint artifacts/ensemble/fold_b/baseline_s7/best.pt \
  --output artifacts/ensemble/fold_b/baseline_ensemble_metrics.json
```

Do not put a Fold A checkpoint and a Fold B checkpoint in the same ensemble. Fold B was trained on the Fold A held-out clip, and the reverse is also true.

### Later test visit

```bash
.venv/bin/python score_test.py --checkpoint artifacts/deploy/best.pt
```

If `base_dataset/test/` has no images, the script says so and exits. Score a new visit once, then keep those photos out of training.

## 7. Prediction

`predict.py` loads one checkpoint by default: `artifacts/best.pt`, the original Fold A evaluation model. For later closed-set use on this temple, pass the deployment checkpoint.

Single image:

```bash
.venv/bin/python predict.py path/to/image.jpg \
  --checkpoint artifacts/deploy/best.pt \
  --threshold 0.55
```

Burst or directory:

```bash
.venv/bin/python predict.py path/to/burst_dir \
  --checkpoint artifacts/deploy/best.pt \
  --threshold 0.55 \
  --per-frame
```

Ensemble inference:

```bash
.venv/bin/python predict.py path/to/image.jpg \
  --checkpoint artifacts/best.pt \
  --checkpoint artifacts/ensemble/fold_a/baseline_s123/best.pt \
  --checkpoint artifacts/ensemble/fold_a/baseline_s7/best.pt
```

Output behavior:

- One image prints `label` and confidence.
- Several frames print the majority label, vote count, and mean confidence.
- If the top probability is below `--threshold`, the printed label is `unknown`.
- `--topk N` also prints the top N classes.

The 0.55 threshold is a practical default. It was not calibrated on a held-out visit. High-confidence lookalike errors can still pass the reject rule.

## 8. Saved artifacts

| Artifact | Meaning |
|---|---|
| `artifacts/best.pt` | Original Fold A single model, 98.95% on val |
| `artifacts/fold_b/best.pt` | Original Fold B single model, 81.60% on train |
| `artifacts/ensemble/fold_a/baseline_s123/best.pt` | Fold A ensemble member, seed 123 |
| `artifacts/ensemble/fold_a/baseline_s7/best.pt` | Fold A ensemble member, seed 7 |
| `artifacts/ensemble/fold_b/baseline_s123/best.pt` | Fold B ensemble member, seed 123 |
| `artifacts/ensemble/fold_b/baseline_s7/best.pt` | Fold B ensemble member, seed 7 |
| `artifacts/ensemble/summary.json` | Ensemble experiment summary |
| `artifacts/current_score.json` | Current headline score record |
| `artifacts/deploy/best.pt` | Both-clip deployment checkpoint on the cleaned frames |
| `artifacts/clean_fold_a/best.pt` | Fold A retrained on cleaned clips |
| `artifacts/clean_fold_b/best.pt` | Fold B retrained on cleaned clips |

Use Fold A and Fold B checkpoints for evaluation. Use `artifacts/deploy/best.pt` for later closed-set inference. Do not quote both-clip training accuracy as a generalization score.

## 9. Reports

- `statue-academic-report.pdf`: earlier report of the original clip-swap study
- `statue-academic-report-updated.pdf`: updated report with the ensemble headline
- `statue-academic-report-updated.md`: markdown source of the updated report

## 10. Common mistakes

- Treating 98.95% or 99.19% Fold A as the whole result. Fold B is the harder direction.
- Mixing Fold A and Fold B checkpoints in one ensemble.
- Scoring a both-clip model on the same frames it trained on and calling that accuracy.
- Copying train or val frames into `test/`.
- Re-running `clean_frames.py` without intending to replace `base_dataset_clean/`.
- Using `--recipe current` when you want to reproduce the original or headline ensemble recipe.
