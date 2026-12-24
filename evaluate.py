#!/usr/bin/env python3
"""Evaluate the saved statue classifier on the existing val split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from train import (
    PathImageFolder,
    build_model,
    build_transforms,
    evaluate,
    load_class_names,
)


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "base_dataset")
    parser.add_argument("--classes-file", type=Path, default=ROOT / "classes.txt")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "val_metrics.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = load_class_names(args.classes_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    _, eval_tf = build_transforms(int(checkpoint["image_size"]))
    val_ds = PathImageFolder(args.data_dir / "val", class_names, transform=eval_tf)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(checkpoint["model_name"], len(class_names)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = evaluate(model, val_loader, device, class_names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"overall_accuracy={metrics['overall_accuracy']:.4f} ({metrics['correct']}/{metrics['total']})")
    print(
        f"clip_majority_accuracy={metrics['clip_majority_accuracy']:.4f} "
        f"({metrics['clip_correct']}/{metrics['clip_total']})"
    )
    print("per_class:")
    for name, row in metrics["per_class"].items():
        print(f"  {name}: {row['accuracy']:.4f} ({row['correct']}/{row['total']})")
    print("clips:")
    for row in metrics["clips"]:
        mark = "ok" if row["correct"] else "MISS"
        print(f"  {row['clip']}: {row['majority']} [{mark}] frames={row['frames']}")


if __name__ == "__main__":
    main()
