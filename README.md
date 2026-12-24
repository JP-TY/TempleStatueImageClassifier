# Temple statue classifier

Closed-set identification of 16 named temple statues plus a temple-background class.

The current evaluation headline is the three-member ensemble fold average on the original clips: Fold A 99.19%, Fold B 82.10%, average **90.65%**. The earlier single-model fold average was 90.28%.

## Layout

- `base_dataset/` original clip-level train/val split
- `base_dataset_clean/` cleaned copy of the same clips
- `train.py` fine-tunes EfficientNet-B0 or MobileNet-V3-Small
- `evaluate.py` scores a checkpoint on `val/`
- `ensemble.py` scores a softmax-average ensemble on a held-out split
- `predict.py` classifies one image or a burst, with an `unknown` reject rule
- `score_test.py` scores `base_dataset/test/` when a later visit is added
- `artifacts/` saved checkpoints, metrics, and logs
- `statue-academic-report.pdf` earlier academic report of the original clip-swap study
- `statue-academic-report-updated.pdf` updated academic report with the ensemble headline

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Evaluation notes

Fold A trains on `base_dataset/train` and scores `base_dataset/val`.
Fold B trains on `base_dataset/val` and scores `base_dataset/train`.
Do not mix Fold A and Fold B checkpoints in one ensemble: each member must be trained only on that fold's training clip.

`artifacts/deploy/best.pt` is a both-clip deployment checkpoint. Its training accuracy is not a clip-swap score.
