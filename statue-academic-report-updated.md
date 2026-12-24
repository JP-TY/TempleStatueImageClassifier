# Fine-grained identification of temple statues: methodology, decisions, results, and interpretation

**Project:** `/home/jpty/Downloads/ChulaModel`  
**Repository:** `https://github.com/JP-TY/ChulaModel` (private)  
**Date:** 24 December 2026 (Asia/Bangkok)  
**Task:** closed-set classification of 16 named temple statues plus a temple-background class  
**Headline evaluation:** three-member ensemble fold average on the original clips, **90.65%** frame accuracy  
**Earlier single-model result:** Fold A 98.95%, Fold B 81.60%, fold average 90.28%

This document updates the earlier academic report. The original clip-swap study, cleaning experiments, and inference rules are retained. The new material is the ensemble study.

## Abstract

This study develops a compact convolutional classifier for identifying individual Buddha statues photographed during walk-around video capture inside one temple. The source collection contains 2,638 JPEG frames from approximately 36 short clips. Because consecutive frames share pose, lighting, and architecture, evaluation is performed at clip level rather than by randomly shuffling frames. An EfficientNet-B0 backbone pretrained on ImageNet-1K is fine-tuned in two stages. The original validation score of 98.95% overstates generalization: swapping which clip is held out yields Fold A 98.95%, Fold B 81.60%, and a single-model fold average of 90.28%. Subsequent work cleaned invalid frames, added a confidence reject rule and burst voting, retrained the clip-swap models, and trained a both-clip deployment checkpoint. Cleaning the held-out frames raises the original Fold B score from 81.60% to 87.30%. Retraining on the cleaned clips with rotation and resized-crop augmentation did not improve clip-swap accuracy: Fold B fell to 76.30%, and the cleaned fold average was 86.42%.

A later ensemble study averaged softmax outputs from models trained only on the same fold. Horizontal-flip test-time averaging left the original fold scores unchanged. An ensemble of models trained with the later augmentation recipe fell to a fold average of 84.04%. The ensemble of three EfficientNet-B0 models trained with the original recipe scored Fold A 99.19%, Fold B 82.10%, and fold average **90.65%**. That is the current headline result. It is a 0.37 point gain over the earlier single-model fold average of 90.28%. The gain is small, and it is not uniform: Fold B seed 123 alone scored 82.68%, which is higher than the Fold B ensemble. `statue3_10` remained the principal lookalike failure, and its Fold B clip majority still voted `statue3_11`. No independent test visit exists, so none of these figures should be treated as real-world accuracy on a new day, phone, or building.

## 1. Introduction

The practical goal is to name a statue from a handheld photograph or a short burst of frames, and to refuse a forced label when the image is not one of the known classes. The scientific goal is narrower: measure whether a model trained on one walk-around of each statue can recognize a second walk-around of the same object in the same rooms.

Two facts dominate the experimental design. First, the 2,638 files are video frames, mostly sampled every 10 frames, not 2,638 independent photographs. Second, each statue class has essentially one training clip and one validation clip. A high score on the original validation split can therefore reflect memorization of a particular clip, window, pedestal, or neighboring statue, as well as recognition of the named figure.

The original validation accuracy of 98.95% is reported only as a historical baseline. The earlier single-model clip-swap fold average is 90.28%. The current headline is the three-member ensemble fold average, 90.65%. The ensemble study asks whether averaging models trained on the same clip, with different seeds, improves the held-out clip score.

## 2. Dataset

### 2.1 Inventory

The collection is stored under `base_dataset/train/<class>/` and `base_dataset/val/<class>/`. Class names are listed in `classes.txt`:

`statue1_02`, `statue1_03`, `statue1_04`, `statue1_05`, `statue1_06`, `statue1_07`, `statue1_08`, `statue3_01`, `statue3_02`, `statue3_03`, `statue3_04`, `statue3_05`, `statue3_09`, `statue3_10`, `statue3_11`, `statue3_12`, `templebackground`.

Missing identifiers in the numbering (`statue1_01`, `statue3_06`, `statue3_07`, `statue3_08`) are simply absent from the collection.

| Split | Frames | Role |
|---|---:|---|
| Train | 1,397 | one clip per statue, plus two background clips |
| Val | 1,241 | a second clip per statue, plus two background clips |
| Test | 0 | folders exist; no images have been collected |

All files are readable RGB JPEGs in portrait orientation. Train frames are 1080×1920. Val is mixed: 586 frames at 1080×1920 and 655 frames at 720×1280. Train statue clips use a `b` suffix (`statue1_02b_*`). Val statue clips use the bare class name (`statue1_02_*`). Background has two clips in each split.

Class counts are moderately imbalanced. The smallest original train folder is `statue1_08` (41 frames). The smallest original val folder is `statue3_10` (29 frames).

### 2.2 Capture structure and leakage controls

Filenames are video-frame dumps. Train and val prefixes do not overlap. Exact hashes do not leak across splits. Perceptual hashes found no close train/val near-duplicates. The split is therefore clip-level, which is the correct unit for this data. Frames were never shuffled across splits, and no train or val frame was copied into test.

The limitation is that both clips of a class come from the same temple visit and the same object. Clip-level validation measures a second walk-around, not a new visit.

### 2.3 Visual structure of the classes

Several classes are fine-grained lookalikes:

- `statue3_09`, `statue3_10`, and `statue3_11` are grey seated Buddhas on similar carved gold bases in the same corridor. Neighboring figures often remain at the frame edge.
- `statue1_06` and `statue1_07` are dark seated Buddhas with patterned or orange sashes and similar ornate bases.
- `statue1_08` and `statue3_03` are dark standing figures with gold or orange sashes.
- `statue3_02` is a standing gold Buddha holding a bowl. `statue3_05` is a seated gold Buddha, also associated with a bowl. Close-ups of gold surfaces and hands can collapse these identities.
- `statue1_02` is a standing gold Buddha with a patterned sash. Close-ups of this figure were confused with other gold statues.

`templebackground` is a negative class of floors, walls, windows, and doorways. Early sampling showed that some background frames still contained pedestals, partial statues, or distant figures through openings.

## 3. Methodology

### 3.1 Model

Transfer learning was chosen over training from scratch. Each statue has only a few dozen to about 150 correlated frames from one room. A randomly initialized network would be likely to memorize background, lighting, and architecture. ImageNet pretraining supplies generic visual features for materials, pose, and edges.

The main architecture is EfficientNet-B0 with ImageNet-1K weights and a replaced 17-way classifier head. Input resolution is 224×224. This model fits the local RTX 3050 Ti Laptop GPU (4 GB) at batch size 16 with mixed precision. MobileNet-V3-Small was later trained as a candidate ensemble member.

### 3.2 Training procedure

Training uses two stages:

1. Freeze the backbone and train the classifier head for 8 epochs with AdamW, learning rate \(1 \times 10^{-3}\), weight decay \(1 \times 10^{-4}\).
2. Unfreeze the last three feature blocks and continue for 12 epochs with learning rate \(1 \times 10^{-4}\).

The loss is class-weighted cross-entropy, with weights inversely proportional to class frequency. The original checkpoints used seed 42. The best checkpoint is the epoch with the highest held-out frame accuracy. For a both-clip deployment run, the selection score is training accuracy, because that run has no unused clip left for model selection.

Two train-time augmentation recipes appear in this project.

**Original recipe.** Resize, random crop, horizontal flip, and light color jitter. The original Fold A and Fold B checkpoints, and the ensemble members used for the 90.65% headline, were trained with this recipe.

**Later recipe.** The later trainer added `RandomRotation(10)` and replaced the random crop with `RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.90, 1.10))`. Color jitter remained brightness 0.15, contrast 0.15, saturation 0.10, hue 0.02. The cleaned retrain and the first ensemble members used this later recipe.

Evaluation uses a deterministic resize and center crop. Validation and test frames are never augmented, except in the separate flip test-time experiment.

### 3.3 Evaluation protocol

Three scores are reported throughout:

- **Frame accuracy:** fraction of held-out frames whose top class is correct.
- **Clip majority accuracy:** each clip votes by majority over its frames; the clip is correct if the majority class matches the true class.
- **Fold average:** arithmetic mean of Fold A and Fold B frame accuracies.

Leave-one-clip-out is implemented as a clip swap:

- **Fold A:** train on `train/`, evaluate on `val/`.
- **Fold B:** train on `val/`, evaluate on `train/`. The swap is realized with a view directory so that the original folders remain unchanged.

Fold B is the harder direction in this collection. The original val clips are, for several classes, cleaner or more canonical than the train clips. A single validation score therefore conceals the weaker direction.

The both-clip deployment model is trained only after the clip-swap scores are known. Its apparent accuracy is measured on the same frames used for training and is not an evaluation score.

### 3.4 Frame cleaning

No new photographs were collected. Cleaning reused the existing clips and wrote a separate tree, `base_dataset_clean/`. The original `base_dataset/` was left intact so that the 90.28% baseline remains reproducible.

Cleaning had three operations, implemented in `clean_frames.py`:

1. **Drop** frames in which the named statue is mostly out of frame: empty pedestal, floor, feet, or a sliver of the figure.
2. **Crop** frames in which the named statue is present but a neighboring statue leaks into the same image.
3. **Purge** `templebackground` frames that contain a statue, partial statue, pedestal, plaque, or a distant figure through a doorway or window. Where a leak occupied only an edge, a crop was used; otherwise the frame was dropped.

The cleaned tree retains 2,409 frames, drops 229, and crops 53. Cleaned train has 1,228 frames; cleaned val has 1,181. Background falls from 113 train and 119 val frames to 56 and 68. Contact-sheet review of the remaining background frames found floors, walls, windows, and steps without identifiable statues.

Cleaning is manual and range-based. A few residual close-ups remain, notably `statue3_02b_000340.jpg` and `statue3_02b_000350.jpg`, which still show mainly feet and pedestal.

### 3.5 Inference rules

`predict.py` adds two deployment safeguards.

**Reject rule.** If the top softmax probability is below 0.55, the printed label is `unknown`. The threshold is a fixed operating point, not a calibrated rejection curve.

**Burst voting.** If several frames of the same statue are supplied, each frame is classified independently, low-confidence frames become `unknown`, and the burst label is the majority vote. Ties are broken by mean confidence of the tied labels.

These rules change the user-facing output. They are not used to compute the frame-accuracy scores in this report. Frame accuracy remains a closed-set argmax score so that folds stay comparable.

`predict.py` can also accept more than one `--checkpoint`. In that case it averages the member softmax vectors before applying the reject rule.

### 3.6 Ensemble protocol

An ensemble is valid for clip-swap evaluation only if every member was trained on the same fold's training clip. Fold A members must not have seen `val/`. Fold B members must not have seen `train/`. Averaging the original Fold A checkpoint with the original Fold B checkpoint would leak, because Fold B was trained on the Fold A held-out clip.

The ensemble prediction is the unweighted mean of member softmax vectors. The reported class is the argmax of that mean. `ensemble.py` implements this scoring.

Three ensemble experiments were run on the original clips:

1. **Flip test-time averaging** of each original single model.
2. **Later-recipe three-member ensemble:** EfficientNet-B0 seed 42, EfficientNet-B0 seed 123, and MobileNet-V3-Small seed 42, all trained with rotation and resized crop.
3. **Original-recipe three-member ensemble:** the original seed-42 EfficientNet-B0 checkpoint plus two new EfficientNet-B0 members, seeds 123 and 7, trained with the original recipe.

The third ensemble is the headline comparison against the earlier 90.28% single-model fold average. Pairwise combinations were scored afterwards and are reported as secondary analyses.

### 3.7 Hardware and software

Training ran locally on an NVIDIA GeForce RTX 3050 Ti Laptop GPU with CUDA, PyTorch 2.16.0+cu132, torchvision 0.29.2+cu132, and Python 3.11 in `/home/jpty/Downloads/ChulaModel/.venv`. Each original single-fold run took about 5 minutes. The both-clip deployment run took about 11 minutes. Ensemble member training used the same hardware.

## 4. Decisions

The following decisions were made explicitly and are part of the method, not after-the-fact rationalizations.

1. **Keep clip-level splits.** Random frame splits would leak near-duplicate video frames and inflate accuracy.
2. **Treat 90.65% as the current headline.** The three-member ensemble fold average is the main result. The earlier single-model fold average of 90.28% remains the baseline for comparison.
3. **Do not collect new photographs in this round.** All cleaning, retraining, ensembling, and reporting use the existing clips.
4. **Clean frames rather than relabel neighbors as a second class.** The task remains single-label identification of the named statue. Frames that no longer show that statue were dropped or cropped.
5. **Keep original and cleaned trees separate.** The baseline checkpoints continue to refer to `base_dataset/`. Cleaned experiments use `base_dataset_clean/`.
6. **Keep ensemble members inside one fold.** A Fold A ensemble may use only models trained on `train/`. A Fold B ensemble may use only models trained on `val/`.
7. **Use the original-recipe three-member ensemble as the main ensemble result.** Later pairwise scores are secondary.
8. **Do not mix weak later-recipe members into the original checkpoints and then call that the ensemble result.** Those mixed averages were scored and retained as negative results.
9. **Add rejection and voting at inference, not as a substitute for evaluation.** A deployed camera should be able to say `unknown`. Reported fold scores remain closed-set so that they can be compared with the baseline.
10. **Keep Fold A and Fold B as the evaluation models.** Both-clip checkpoints are for later use only.
11. **Do not treat cleaned-set gains as a new-visit result.** Cleaning removes invalid labels. It does not create a new day, phone, or building.
12. **Report negative results.** The cleaned retrain did not raise Fold B above 81.60%. The later-recipe ensemble did not recover 90.28%. Fold B seed 123 beat the Fold B ensemble. Those outcomes are retained.

## 5. Results

### 5.1 Baseline clip-swap scores on the original clips

| Fold | Held-out frames | Frame accuracy | Clip majority |
|---|---:|---:|---:|
| A | val, 1,241 | 98.95% (1,228/1,241) | 100% (18/18) |
| B | train, 1,397 | 81.60% (1,140/1,397) | 94.44% (17/18) |
| Average | | 90.28% | 97.22% |

Fold B is 17.35 points below Fold A. The only Fold B clip whose majority vote failed was `statue3_10b`, which voted `statue3_11`.

Per-class frame accuracy on the original clips:

| Class | Fold A | Fold B |
|---|---:|---:|
| statue1_02 | 100% (59/59) | 68.18% (45/66) |
| statue1_03 | 100% (151/151) | 100% (78/78) |
| statue1_04 | 100% (69/69) | 100% (52/52) |
| statue1_05 | 100% (64/64) | 74.63% (50/67) |
| statue1_06 | 100% (59/59) | 88.46% (115/130) |
| statue1_07 | 100% (67/67) | 92.38% (97/105) |
| statue1_08 | 100% (56/56) | 87.80% (36/41) |
| statue3_01 | 100% (58/58) | 75.82% (69/91) |
| statue3_02 | 100% (53/53) | 51.02% (50/98) |
| statue3_03 | 98.70% (76/77) | 61.54% (64/104) |
| statue3_04 | 100% (75/75) | 91.53% (54/59) |
| statue3_05 | 100% (90/90) | 100% (95/95) |
| statue3_09 | 97.73% (43/44) | 89.89% (80/89) |
| statue3_10 | 96.55% (28/29) | 27.40% (20/73) |
| statue3_11 | 92.55% (87/94) | 100% (57/57) |
| statue3_12 | 96.10% (74/77) | 82.28% (65/79) |
| templebackground | 100% (119/119) | 100% (113/113) |

### 5.2 Inspection of original Fold B errors

The named weak classes were inspected frame by frame.

**`statue3_10` (27.40%).** Errors are true lookalikes. Full, sharp views of the grey seated Buddha were called `statue3_11` (40 frames) or `statue3_09` (13 frames). Neighboring grey Buddhas often remain visible at the edge, which makes the corridor itself a weak cue. The held-out clip majority was `statue3_11`.

**`statue3_02` (51.02%).** Many misses were called `statue3_05` (37 frames). Inspected frames include valid close-ups of the standing gold figure holding a bowl, plus residual feet and pedestal shots. The confusion is a gold-Buddha lookalike error, not only a neighbor leak. Cleaning later removed the empty-statue ranges `(160, 330)`, `(790, 850)`, and frame 1190.

**`statue3_03` (61.54%).** Errors mixed three causes: pedestal-only frames in which the standing figure was gone; neighbor leakage, including the naga-protected seated figure later cropped from the start of the clip; and genuine lookalike confusion with other dark figures such as `statue1_08` and `statue3_12`. Cleaning dropped the empty ranges and cropped the opening neighbor frames.

**`statue1_02` (68.18%).** Close-ups of the gold torso and head were called other gold classes, especially `statue3_05`. Later frames in the same clip contained a neighboring seated figure and were often called `templebackground`. Those later frames were cropped in the cleaned tree.

Other original Fold B drops included `statue1_05` empty pedestal shots at the start of the clip, and `statue3_01` confusion with `statue3_05` and `statue1_03`.

### 5.3 Original models scored on the cleaned held-out frames

The baseline checkpoints were then scored on the cleaned held-out frames without retraining. This isolates the effect of removing invalid evaluation frames.

| Fold | Held-out set | Frame accuracy | Clip majority |
|---|---|---:|---:|
| Original A on cleaned val | 1,181 frames | 99.15% (1,171/1,181) | 100% (18/18) |
| Original B on cleaned train | 1,228 frames | 87.30% (1,072/1,228) | 94.44% (17/18) |
| Average | | 93.22% | 97.22% |

On the cleaned Fold B held-out set, several classes improved because invalid frames were removed:

| Class | Original Fold B | Original Fold B on cleaned train |
|---|---:|---:|
| statue1_02 | 68.18% (45/66) | 83.33% (55/66) |
| statue1_05 | 74.63% (50/67) | 98.00% (49/50) |
| statue1_08 | 87.80% (36/41) | 100% (29/29) |
| statue3_02 | 51.02% (50/98) | 68.06% (49/72) |
| statue3_03 | 61.54% (64/104) | 87.32% (62/71) |
| statue3_12 | 82.28% (65/79) | 96.72% (59/61) |
| statue3_10 | 27.40% (20/73) | 27.40% (20/73) |

`statue3_10` is unchanged because none of its frames were dropped. The lookalike failure is independent of the empty-statue problem. `statue3_10b` still votes `statue3_11`.

### 5.4 Retraining Fold A and Fold B on the cleaned clips

Both folds were retrained from ImageNet initialization on `base_dataset_clean`, using the later trainer and augmentation.

| Fold | Best epoch | Held-out frames | Frame accuracy | Clip majority |
|---|---|---:|---:|---:|
| Clean Fold A | finetune 11 | cleaned val, 1,181 | 96.53% (1,140/1,181) | 100% (18/18) |
| Clean Fold B | finetune 9 | cleaned train, 1,228 | 76.30% (937/1,228) | 94.44% (17/18) |
| Average | | | 86.42% | 97.22% |

Clean Fold B did not rise above the original 81.60%. It also sits below the original Fold B checkpoint scored on the same cleaned frames (87.30%). Clean Fold A likewise sits below the original Fold A checkpoint on cleaned val (99.15%).

The later ensemble study helps interpret this drop. On the original clips, retraining EfficientNet-B0 with the later recipe produced Fold A 96.78% and Fold B 71.15%. The cleaned retrain therefore changed both the frames and the augmentation, and the later recipe alone is already enough to weaken Fold B.

### 5.5 Flip test-time averaging

Each original checkpoint was scored again with horizontal-flip test-time averaging: the softmax of the upright image and the softmax of the mirrored image were averaged.

| Fold | Original | Flip TTA |
|---|---:|---:|
| A | 98.95% (1,228/1,241) | 98.95% (1,228/1,241) |
| B | 81.60% (1,140/1,397) | 81.60% (1,140/1,397) |
| Average | 90.28% | 90.28% |

Flip TTA did not change either fold accuracy. A few class counts moved by one frame, but the totals did not.

### 5.6 Later-recipe ensemble

The first multi-model ensemble used the later augmentation recipe. Members were EfficientNet-B0 seed 42, EfficientNet-B0 seed 123, and MobileNet-V3-Small seed 42.

| Member | Fold A | Fold B |
|---|---:|---:|
| EfficientNet-B0 seed 42 | 96.78% | 71.15% |
| EfficientNet-B0 seed 123 | 97.02% | 70.51% |
| MobileNet-V3-Small seed 42 | 93.71% | 62.35% |
| Softmax average | 97.50% (1,210/1,241) | 70.58% (986/1,397) |
| Fold average | | 84.04% |

The later-recipe ensemble beat its own Fold A members and did not beat its best Fold B member. Both fold scores sit well below the original 90.28% baseline. Adding these weaker members to the original checkpoints also reduced accuracy: Fold B original plus later-recipe seed 42 scored 78.24%, and Fold B original plus all three later-recipe members scored 73.80%.

### 5.7 Original-recipe three-member ensemble

The headline ensemble used the original augmentation recipe. Fold A members were the original `artifacts/best.pt` plus new seeds 123 and 7. Fold B members were the original `artifacts/fold_b/best.pt` plus new seeds 123 and 7.

| Member | Fold A | Fold B |
|---|---:|---:|
| Original EfficientNet-B0 seed 42 | 98.95% | 81.60% |
| EfficientNet-B0 seed 123 | 98.63% | 82.68% |
| EfficientNet-B0 seed 7 | 98.79% | 81.32% |
| Softmax average | **99.19% (1,231/1,241)** | **82.10% (1,147/1,397)** |
| Clip majority | 100% (18/18) | 94.44% (17/18) |

The ensemble fold average is **90.65%**. Fold A rose by 0.24 points. Fold B rose by 0.50 points. Clip majority was unchanged: Fold B still missed `statue3_10b`, which voted `statue3_11`.

Per-class frame accuracy for the headline ensemble:

| Class | Fold A ensemble | Fold B ensemble |
|---|---:|---:|
| statue1_02 | 100% (59/59) | 68.18% (45/66) |
| statue1_03 | 100% (151/151) | 100% (78/78) |
| statue1_04 | 100% (69/69) | 100% (52/52) |
| statue1_05 | 98.44% (63/64) | 74.63% (50/67) |
| statue1_06 | 100% (59/59) | 88.46% (115/130) |
| statue1_07 | 100% (67/67) | 93.33% (98/105) |
| statue1_08 | 100% (56/56) | 90.24% (37/41) |
| statue3_01 | 100% (58/58) | 72.53% (66/91) |
| statue3_02 | 100% (53/53) | 56.12% (55/98) |
| statue3_03 | 97.40% (75/77) | 57.69% (60/104) |
| statue3_04 | 98.67% (74/75) | 89.83% (53/59) |
| statue3_05 | 100% (90/90) | 100% (95/95) |
| statue3_09 | 100% (44/44) | 93.26% (83/89) |
| statue3_10 | 100% (29/29) | 35.62% (26/73) |
| statue3_11 | 94.68% (89/94) | 100% (57/57) |
| statue3_12 | 98.70% (76/77) | 81.01% (64/79) |
| templebackground | 100% (119/119) | 100% (113/113) |

On Fold B, `statue3_10` rose from 27.40% to 35.62%. The remaining 47 misses were 36 frames called `statue3_11` and 11 frames called `statue3_09`. `statue3_02` rose from 51.02% to 56.12%. `statue3_03` fell from 61.54% to 57.69%. `statue3_01` fell from 75.82% to 72.53%.

### 5.8 Secondary ensemble comparisons

These combinations are diagnostic. They are not a replacement for the 90.65% headline.

| Combination | Fold A | Fold B | Fold average |
|---|---:|---:|---:|
| Original single models | 98.95% | 81.60% | 90.28% |
| Three-member ensemble | 99.19% | 82.10% | **90.65%** |
| Original Fold A + seed 7 | 99.27% (1,232/1,241) | | |
| Fold B seed 123 alone | | 82.68% (1,155/1,397) | |
| Fold B seeds 123 and 7 | | 82.25% (1,149/1,397) | |
| Fold B original + seed 123 | | 81.60% (1,140/1,397) | |

Fold B seed 123 is the strongest single Fold B model in this study. Averaging it with the original Fold B checkpoint returned 81.60%. Averaging it with seed 7 raised `statue3_10` to 42.47% and made the Fold B clip majority 18/18, but frame accuracy was 82.25%, still below seed 123 alone.

### 5.9 Inference checks

The reject rule and burst vote were exercised on saved checkpoints.

- A cleaned `statue1_03` frame with the original Fold A checkpoint returned `statue1_03` at 0.9997.
- The cleaned `statue1_03` val clip voted `statue1_03` on 151/151 frames.
- The cleaned background val clips voted `templebackground` on 68/68 frames with the original checkpoint, and 68/68 with the deployment checkpoint.
- Raising the threshold to 0.99 on the `statue3_10` val clip produced `unknown` as the majority label.
- The original-recipe Fold A ensemble classified the original `statue3_10` val burst as `statue3_10` on 28/29 frames. That burst is Fold A held-out data, so it is an evaluation example, not a deployment score.

`score_test.py` reports that the test folders still contain no images.

### 5.10 Deployment models

A both-clip model was trained on all cleaned frames and saved to `artifacts/deploy/best.pt`. Training and resubstitution accuracy reached 100%. That number measures fit to the clips already seen. It is not a Fold A, Fold B, or test score.

A both-clip original-recipe ensemble was also started, with seeds 42, 123, and 7, under `artifacts/ensemble/deploy/`. Those checkpoints are for later closed-set inference only. Their training accuracy is not a clip-swap score. At the time of this report, seed 42 had finished and the remaining seeds were still training.

Recommended later-use command for the existing single deployment checkpoint:

```bash
/home/jpty/Downloads/ChulaModel/.venv/bin/python /home/jpty/Downloads/ChulaModel/predict.py \
  /path/to/image_or_burst \
  --checkpoint /home/jpty/Downloads/ChulaModel/artifacts/deploy/best.pt \
  --threshold 0.55
```

The default checkpoint in `predict.py` remains `artifacts/best.pt`, the original Fold A evaluation model.

## 6. Interpretation

### 6.1 Why 98.95% was not the right headline

Fold A and the original validation score are the same experiment. The model saw one clip of each statue and was scored on the other clip. That score is high because the second walk-around is still the same object in the same room, and because several val clips are comparatively clean. Fold B reverses the direction and falls to 81.60%. The 17-point gap is evidence of clip dependence. The single-model fold average, 90.28%, is a fair summary of those two directions. The current headline is the ensemble fold average, 90.65%.

Clip majority vote is higher than frame accuracy because each statue has one held-out clip. Scattered frame errors are outvoted. The exception is `statue3_10` on Fold B, where the errors are systematic rather than sparse.

### 6.2 What cleaning changed

Cleaning improved the original models' scores on the remaining frames. Original Fold B rose from 81.60% to 87.30% when empty-statue and leak frames were removed from the held-out set. Classes whose clips contained many pedestal or partial-figure shots, especially `statue1_05`, `statue3_03`, and `statue1_02`, account for much of that rise. Background stayed at 100% after the negative class was purged.

This gain is partly a change in the evaluation set. Dropping frames that do not show the named statue removes items that should not have been scored as successful identifications of that statue. The remaining frames are a cleaner test of statue identity. They are still frames from the same visit.

Cleaning did not repair `statue3_10`. That class stayed at 27.40% under the original Fold B checkpoint. The failure is visual similarity among grey seated Buddhas, compounded by neighboring lookalikes in the same corridor.

### 6.3 Why the cleaned retrain did not raise Fold B

The cleaned retrain combined two changes: a smaller, cleaner training set, and the later augmentation recipe with rotation and a bounded random resized crop. Fold B fell from 81.60% on the original clips, and from 87.30% for the original checkpoint on cleaned frames, to 76.30%.

The later-recipe ensemble members, trained on the original clips, already scored Fold B at 71.15% and 70.51%. That comparison isolates augmentation more clearly than the cleaned retrain did. Rotation and resized crop weakened Fold B even before cleaning. Stronger train-time jitter can reduce memorization of exact pixels. In this collection it also weakened the already fragile separation of lookalike classes.

### 6.4 What the ensemble changed

The original-recipe ensemble produced a small, real gain on the same original clips: 90.28% to 90.65%. Fold A was already near ceiling, so most of the useful movement had to come from Fold B. Fold B rose from 81.60% to 82.10%, and `statue3_10` rose from 27.40% to 35.62%. The clip-level failure remained: `statue3_10b` still voted `statue3_11`.

The ensemble did not uniformly beat its members. Fold B seed 123 scored 82.68% alone. Averaging three similar EfficientNet-B0 models reduced some class errors and introduced others. `statue3_03` and `statue3_01` were worse under the three-member Fold B ensemble than under the original Fold B checkpoint. Softmax averaging helps when members make different mistakes. Here the members often made the same lookalike mistakes, so the average could not invent a distinction the models did not have.

Flip TTA did nothing. The later-recipe ensemble did harm. Those two results show that "ensemble" is not automatically better. Diversity of architecture or seed helps only when the members are individually competent on the held-out clip.

### 6.5 What the model appears to use

The error pattern is consistent with a mixture of statue identity and clip context.

- Full-figure views of distinctive statues (`statue1_03`, `statue3_05`, and several others) transfer well across clips.
- Close-ups of gold surfaces, bowls, and hands collapse standing and seated gold Buddhas.
- Grey seated Buddhas in the same corridor collapse into one another, especially when the training clip and held-out clip emphasize different neighbors or lighting.
- Empty pedestal shots previously allowed the model to attach a statue label to architecture. Removing those shots raises scores without teaching a new identity.

Background accuracy of 100% on both original folds, even before cleaning, shows that the negative class was easy on this visit. After cleaning, that score is more meaningful because the remaining background frames no longer contain statues. It still does not show that the model would reject a statue from another temple.

### 6.6 Deployment implications

For later use, a both-clip checkpoint has seen every available clip and is the appropriate artifact for a closed-set demo on this temple. It should be paired with the 0.55 reject rule and burst voting. A single frame of a lookalike or a close-up can still be confidently wrong; several of the original Fold B mistakes had confidences above 0.90. Rejection helps uncertain frames. It does not correct high-confidence lookalike errors.

The ensemble is optional at inference. It costs three forward passes and, on this clip-swap test, improved the fold average by less than half a point. If a single model is preferred, Fold B seed 123 is the stronger Fold B checkpoint, but Fold A and Fold B remain separate evaluation models. Neither should be mixed into one score.

Until a new visit is photographed and scored once, the operational claim should stay limited: the system can often name these 16 statues from additional frames of the same objects in the same rooms, and it can refuse some low-confidence inputs. It has not been shown to identify the statues on a new day.

## 7. Limitations

- There is still no held-out test set from another visit, phone, or lighting condition.
- Each statue still has only two clips. Fold average is a two-fold estimate, not a multi-visit cross-validation.
- Cleaning is manual. Residual feet and pedestal frames remain, including `statue3_02b_000340.jpg` and `statue3_02b_000350.jpg`.
- Horizontal flip can mirror plaques and Thai text. Plaques were not systematically cropped. Flip TTA did not change accuracy, but that does not prove mirrored text is harmless.
- The reject threshold of 0.55 was chosen as a practical default. It was not fitted on a calibration set.
- The cleaned retrain changed both the data and the augmentation recipe. The later-recipe original-clip members make the augmentation effect clearer, but they do not fully separate cleaning from recipe.
- The original recipe used for the new ensemble members matches the recorded original procedure of resize, random crop, flip, and light jitter. The exact original jitter values were reconstructed from the later trainer, so seed-42 retraining was not required to match 98.95% or 81.60% exactly.
- Pairwise ensemble scores were inspected after the held-out results were known. They are secondary.
- Train-all accuracy of 100% is resubstitution fit.
- The earlier 90.28% single-model score, the cleaned-set scores, and the 90.65% ensemble headline use related but not identical procedures. They should not be mixed into a single ranking without stating the evaluation set and the model combination.
- The both-clip deployment ensemble was not finished when this report was written.

## 8. Future improvements

The next gains are more likely to come from data and evaluation design than from a larger backbone or a larger ensemble.

1. **Collect a true test visit.** Photograph the same statues on another day, with another phone if possible, at several distances, including close-ups and full-figure views. Place those images only in `base_dataset/test/<class>/`. Score them once with `score_test.py`. Do not copy them into train or val.
2. **Keep the ensemble as the current evaluation record.** Report Fold A 99.19%, Fold B 82.10%, and fold average 90.65%. Keep the earlier single-model checkpoints `artifacts/best.pt` and `artifacts/fold_b/best.pt` as the 90.28% baseline. Use both-clip checkpoints only for later closed-set inference.
3. **Finish the both-clip deployment ensemble only as an inference artifact.** Do not quote its training accuracy as a generalization score.
4. **Treat lookalikes as a separate subproblem.** `statue3_09` / `statue3_10` / `statue3_11` need more distinctive views: base carving, hand position, ushnisha, sash, and neighboring context recorded as metadata rather than as accidental leakage. A second-stage classifier or metric-learning head on cropped statue regions may help more than another full-image fine-tune or another seed average.
5. **Add a detector or statue crop before classification.** A crop that isolates the named figure would reduce neighbor leakage and empty-pedestal errors at inference, including on future photos that cleaning cannot anticipate.
6. **Finish residual frame review.** Drop remaining feet-and-pedestal shots, and crop remaining neighbor leaks that cleaning missed.
7. **Calibrate rejection.** Fit the unknown threshold on held-out clips, and report coverage versus accuracy. High-confidence lookalike errors will remain even after calibration; those need better features or more views.
8. **Prefer clip-level and visit-level reporting.** Continue to publish frame accuracy, clip majority, and fold average together. After a test visit exists, publish visit-level accuracy as the primary real-world number.
9. **Keep the original augmentation recipe unless a controlled ablation says otherwise.** The later rotation and resized-crop recipe weakened Fold B. Mosaic, MixUp, grayscale, and aggressive crops should still be avoided.
10. **Do not grow the ensemble by adding weaker members.** Extra seeds helped only when they were trained with the original recipe and were individually close to the baseline.

## 9. Conclusion

The statue classifier is a 17-way EfficientNet-B0 fine-tune evaluated by clip swap. The current headline on the original clips is the three-member ensemble: Fold A 99.19%, Fold B 82.10%, and fold-average **90.65%**. The earlier single-model fold average was 90.28%. Cleaning the existing frames removed 229 invalid images and cropped 53 leaks, which raises the original Fold B checkpoint to 87.30% on the cleaned held-out frames. Retraining on the cleaned clips with the later augmentation did not improve generalization.

The ensemble gain over 90.28% is modest. Fold B seed 123 alone scored 82.68%, `statue3_10` remained a lookalike failure, and the later-recipe ensemble fell to 84.04%. A both-clip deployment checkpoint is available at `artifacts/deploy/best.pt`, with reject, burst-vote, and optional multi-checkpoint averaging in `predict.py`. The next necessary evidence is a new photographed visit, scored once and kept out of training.

## Appendix A. Artifact index

| Item | Path |
|---|---|
| Original dataset | `/home/jpty/Downloads/ChulaModel/base_dataset` |
| Cleaned dataset | `/home/jpty/Downloads/ChulaModel/base_dataset_clean` |
| Cleaning script | `/home/jpty/Downloads/ChulaModel/clean_frames.py` |
| Trainer | `/home/jpty/Downloads/ChulaModel/train.py` |
| Ensemble scorer | `/home/jpty/Downloads/ChulaModel/ensemble.py` |
| Predictor | `/home/jpty/Downloads/ChulaModel/predict.py` |
| Test scorer | `/home/jpty/Downloads/ChulaModel/score_test.py` |
| Baseline Fold A | `/home/jpty/Downloads/ChulaModel/artifacts/best.pt` |
| Baseline Fold B | `/home/jpty/Downloads/ChulaModel/artifacts/fold_b/best.pt` |
| Headline score record | `/home/jpty/Downloads/ChulaModel/artifacts/current_score.json` |
| Ensemble summary | `/home/jpty/Downloads/ChulaModel/artifacts/ensemble/summary.json` |
| Fold A ensemble metrics | `/home/jpty/Downloads/ChulaModel/artifacts/ensemble/fold_a/baseline_ensemble_metrics.json` |
| Fold B ensemble metrics | `/home/jpty/Downloads/ChulaModel/artifacts/ensemble/fold_b/baseline_ensemble_metrics.json` |
| Clean Fold A | `/home/jpty/Downloads/ChulaModel/artifacts/clean_fold_a/best.pt` |
| Clean Fold B | `/home/jpty/Downloads/ChulaModel/artifacts/clean_fold_b/best.pt` |
| Deployment checkpoint | `/home/jpty/Downloads/ChulaModel/artifacts/deploy/best.pt` |
| Earlier report | `/home/jpty/.local/state/cursor/agent-stores/cursor_agent_stores/bc-73ac56f5-cef0-4338-9578-fa111a650472/files/internal/statue-academic-report.md` |

## Appendix B. Score summary

| Experiment | Fold A | Fold B | Fold average |
|---|---:|---:|---:|
| Original clips, original models | 98.95% | 81.60% | 90.28% |
| Original models, flip TTA | 98.95% | 81.60% | 90.28% |
| Later-recipe three-member ensemble | 97.50% | 70.58% | 84.04% |
| Original-recipe three-member ensemble | 99.19% | 82.10% | **90.65%** |
| Fold B seed 123 alone | | 82.68% | |
| Cleaned held-out frames, original models | 99.15% | 87.30% | 93.22% |
| Cleaned clips, retrained models | 96.53% | 76.30% | 86.42% |
| Both cleaned clips, deployment model | resubstitution 100% | | not an evaluation score |
