#!/usr/bin/env python3
"""Score images in base_dataset/test/<class>/ with the existing best.pt checkpoint."""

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
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "base_dataset")
    parser.add_argument("--classes-file", type=Path, default=ROOT / "classes.txt")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "test_metrics.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def list_test_images(test_dir: Path, class_names: list[str]) -> list[Path]:
    images = []
    for name in class_names:
        class_dir = test_dir / name
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                images.append(path)
    return images


def main() -> None:
    args = parse_args()
    class_names = load_class_names(args.classes_file)
    test_dir = args.data_dir / "test"
    if not test_dir.is_dir():
        print(f"No test images yet: {test_dir} does not exist.")
        return

    images = list_test_images(test_dir, class_names)
    if not images:
        print(f"No test images yet in {test_dir}.")
        print("Add new photos from another visit under base_dataset/test/<class>/.")
        print("Do not copy train or val frames into test.")
        return

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    _, eval_tf = build_transforms(int(checkpoint["image_size"]))
    test_ds = PathImageFolder(test_dir, class_names, transform=eval_tf)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(checkpoint["model_name"], len(class_names)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = evaluate(model, test_loader, device, class_names)

    mistakes = []
    model.eval()
    with torch.no_grad():
        for batch_images, labels, paths in test_loader:
            logits = model(batch_images.to(device))
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1).cpu()
            conf = probs.max(dim=1).values.cpu()
            for path, true_idx, pred_idx, score in zip(
                paths, labels.tolist(), preds.tolist(), conf.tolist()
            ):
                if true_idx != pred_idx:
                    mistakes.append(
                        {
                            "path": path,
                            "true": class_names[true_idx],
                            "pred": class_names[pred_idx],
                            "confidence": score,
                        }
                    )
    metrics["mistakes"] = mistakes
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"overall_accuracy={metrics['overall_accuracy']:.4f} ({metrics['correct']}/{metrics['total']})")
    print("per_class:")
    for name, row in metrics["per_class"].items():
        if row["total"] == 0:
            print(f"  {name}: no test images")
        else:
            print(f"  {name}: {row['accuracy']:.4f} ({row['correct']}/{row['total']})")
    print(f"mistakes: {len(mistakes)}")
    for row in mistakes:
        print(
            f"  {Path(row['path']).name}: {row['true']} -> {row['pred']} "
            f"({row['confidence']:.3f})"
        )


if __name__ == "__main__":
    main()
