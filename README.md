# Temple statue classifier

Closed-set identification of 16 named temple statues plus a `templebackground` class. The model is an ImageNet-pretrained EfficientNet-B0 fine-tuned on walk-around video frames from one temple visit.

The current evaluation headline is the three-member ensemble fold average on the original clips: Fold A **99.19%**, Fold B **82.10%**, average **90.65%**. The earlier single-model fold average was 90.28%. These scores measure a second walk-around of the same statues in the same rooms. They are not a new-visit accuracy.

Read [GUIDE.md](GUIDE.md) for setup, data layout, training, evaluation, prediction, and artifact locations.

## Quick start

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

.venv/bin/python predict.py path/to/image.jpg --checkpoint artifacts/deploy/best.pt
.venv/bin/python predict.py path/to/burst_dir --checkpoint artifacts/deploy/best.pt --per-frame
```

If the top probability is below 0.55, `predict.py` prints `unknown`. A directory of frames is treated as a burst and voted by majority.

## Repository layout

| Path | Role |
|---|---|
| `base_dataset/` | Original clip-level `train/` and `val/` split |
| `base_dataset_clean/` | Cleaned copy of the same clips |
| `classes.txt` | The 17 class names, in model order |
| `train.py` | Fine-tune EfficientNet-B0 or MobileNet-V3-Small |
| `evaluate.py` | Score one checkpoint on `val/` |
| `ensemble.py` | Score a softmax-average ensemble on a held-out split |
| `predict.py` | Classify one image or a burst |
| `score_test.py` | Score `base_dataset/test/` after a later visit |
| `clean_frames.py` | Rebuild `base_dataset_clean/` from the original clips |
| `artifacts/` | Checkpoints, metrics, and logs |
| `GUIDE.md` | Full project guide |
| `statue-academic-report-updated.pdf` | Academic report with the ensemble headline |

## Evaluation rules

- Fold A trains on `base_dataset/train` and scores `base_dataset/val`.
- Fold B trains on `base_dataset/val` and scores `base_dataset/train`.
- An ensemble may average only models trained on the same fold. Do not mix Fold A and Fold B checkpoints.
- `artifacts/deploy/best.pt` is a both-clip deployment checkpoint. Its training accuracy is not a clip-swap score.
- `base_dataset/test/` is reserved for a later photographed visit. Do not copy train or val frames into test.

## Classes

`statue1_02`, `statue1_03`, `statue1_04`, `statue1_05`, `statue1_06`, `statue1_07`, `statue1_08`, `statue3_01`, `statue3_02`, `statue3_03`, `statue3_04`, `statue3_05`, `statue3_09`, `statue3_10`, `statue3_11`, `statue3_12`, `templebackground`.
