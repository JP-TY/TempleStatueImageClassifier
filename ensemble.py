#!/usr/bin/env python3
"""Evaluate a softmax-average ensemble of statue classifiers on one held-out split."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train import (
    PathImageFolder,
    build_model,
    build_transforms,
    clip_id,
    load_class_names,
)


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "base_dataset")
    parser.add_argument(
        "--split",
        choices=("train", "val"),
        default="val",
        help="Held-out split to score. Fold A uses val; Fold B uses train.",
    )
    parser.add_argument("--classes-file", type=Path, default=ROOT / "classes.txt")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        dest="checkpoints",
        required=True,
        help="Member checkpoint. Repeat for each model in the ensemble.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--tta-flip",
        action="store_true",
        help="Average each member with its horizontally flipped view.",
    )
    return parser.parse_args()


def load_member(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(checkpoint["model_name"], len(checkpoint["class_names"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return checkpoint, model


@torch.no_grad()
def member_probs(model, images, tta_flip: bool) -> torch.Tensor:
    probs = torch.softmax(model(images), dim=1)
    if tta_flip:
        flipped = torch.softmax(model(torch.flip(images, dims=[3])), dim=1)
        probs = 0.5 * (probs + flipped)
    return probs


@torch.no_grad()
def evaluate_ensemble(models, loader, device, class_names: list[str], tta_flip: bool) -> dict:
    correct = 0
    total = 0
    per_class_total = Counter()
    per_class_correct = Counter()
    confusion = defaultdict(Counter)
    clip_votes = defaultdict(list)
    clip_true = {}
    member_correct = [0] * len(models)

    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        stacked = []
        for idx, model in enumerate(models):
            probs = member_probs(model, images, tta_flip)
            stacked.append(probs)
            member_correct[idx] += int((probs.argmax(dim=1) == labels).sum().item())
        mean_probs = torch.stack(stacked, dim=0).mean(dim=0)
        preds = mean_probs.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)
        for path, true_idx, pred_idx in zip(paths, labels.tolist(), preds.tolist()):
            true_name = class_names[true_idx]
            pred_name = class_names[pred_idx]
            per_class_total[true_name] += 1
            if true_idx == pred_idx:
                per_class_correct[true_name] += 1
            confusion[true_name][pred_name] += 1
            cid = f"{true_name}/{clip_id(path)}"
            clip_votes[cid].append(pred_name)
            clip_true[cid] = true_name

    per_class = {}
    for name in class_names:
        n = per_class_total[name]
        per_class[name] = {
            "correct": per_class_correct[name],
            "total": n,
            "accuracy": (per_class_correct[name] / n) if n else 0.0,
        }

    clip_correct = 0
    clip_rows = []
    for cid, votes in sorted(clip_votes.items()):
        vote = Counter(votes).most_common(1)[0][0]
        true_name = clip_true[cid]
        ok = vote == true_name
        clip_correct += int(ok)
        clip_rows.append(
            {
                "clip": cid,
                "true": true_name,
                "majority": vote,
                "frames": len(votes),
                "correct": ok,
            }
        )

    return {
        "overall_accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "per_class": per_class,
        "confusion": {true: dict(preds) for true, preds in confusion.items()},
        "clip_majority_accuracy": clip_correct / len(clip_rows) if clip_rows else 0.0,
        "clip_correct": clip_correct,
        "clip_total": len(clip_rows),
        "clips": clip_rows,
        "member_accuracy": [c / total if total else 0.0 for c in member_correct],
        "tta_flip": tta_flip,
    }


def main() -> None:
    args = parse_args()
    class_names = load_class_names(args.classes_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    members = []
    image_size = None
    for path in args.checkpoints:
        if not path.is_file():
            raise SystemExit(f"Checkpoint not found: {path}")
        checkpoint, model = load_member(path, device)
        if checkpoint["class_names"] != class_names:
            raise SystemExit(f"Class names in {path} do not match {args.classes_file}")
        if image_size is None:
            image_size = int(checkpoint["image_size"])
        elif int(checkpoint["image_size"]) != image_size:
            raise SystemExit("Ensemble members must share the same image size")
        members.append((path, checkpoint, model))

    _, eval_tf = build_transforms(image_size)
    eval_ds = PathImageFolder(args.data_dir / args.split, class_names, transform=eval_tf)
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    metrics = evaluate_ensemble(
        [model for _, _, model in members],
        eval_loader,
        device,
        class_names,
        args.tta_flip,
    )
    metrics["checkpoints"] = [str(path) for path, _, _ in members]
    metrics["members"] = [
        {
            "checkpoint": str(path),
            "model_name": checkpoint["model_name"],
            "accuracy": metrics["member_accuracy"][idx],
        }
        for idx, (path, checkpoint, _) in enumerate(members)
    ]
    metrics["split"] = args.split
    metrics["data_dir"] = str(args.data_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")

    print(
        f"ensemble_accuracy={metrics['overall_accuracy']:.4f} "
        f"({metrics['correct']}/{metrics['total']})"
    )
    print(
        f"clip_majority_accuracy={metrics['clip_majority_accuracy']:.4f} "
        f"({metrics['clip_correct']}/{metrics['clip_total']})"
    )
    print("members:")
    for row in metrics["members"]:
        print(f"  {row['model_name']}: {row['accuracy']:.4f}  {row['checkpoint']}")
    print("per_class:")
    for name, row in metrics["per_class"].items():
        print(f"  {name}: {row['accuracy']:.4f} ({row['correct']}/{row['total']})")


if __name__ == "__main__":
    main()
