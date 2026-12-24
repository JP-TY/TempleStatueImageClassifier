#!/usr/bin/env python3
"""Classify statue images. Low-confidence frames print unknown; bursts use majority vote."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms
from torch import nn


ROOT = Path(__file__).resolve().parent
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
UNKNOWN = "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "images",
        nargs="+",
        type=Path,
        help="One image, several frames of the same statue, or a directory of frames",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        dest="checkpoints",
        help="Member checkpoint. Repeat to softmax-average an ensemble. "
        "Defaults to artifacts/best.pt.",
    )
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        help="If the top class probability is below this, print unknown",
    )
    parser.add_argument(
        "--per-frame",
        action="store_true",
        help="Also print each frame result when voting over a burst",
    )
    return parser.parse_args()


def build_model(name: str, num_classes: int) -> nn.Module:
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model
    raise SystemExit(f"Unsupported model in checkpoint: {name}")


def collect_images(paths: list[Path]) -> list[Path]:
    images: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if not found:
                raise SystemExit(f"No images found in directory: {path}")
            images.extend(found)
        elif path.is_file():
            images.append(path)
        else:
            raise SystemExit(f"Image not found: {path}")
    return images


def decide(class_name: str, confidence: float, threshold: float) -> str:
    return UNKNOWN if confidence < threshold else class_name


def majority_vote(rows: list[dict]) -> tuple[str, float, int]:
    votes = [row["label"] for row in rows]
    counts = Counter(votes)
    top_count = counts.most_common(1)[0][1]
    tied = [name for name, count in counts.items() if count == top_count]
    if len(tied) == 1:
        winner = tied[0]
    else:
        mean_conf = defaultdict(list)
        for row in rows:
            mean_conf[row["label"]].append(row["confidence"])
        winner = max(tied, key=lambda name: sum(mean_conf[name]) / len(mean_conf[name]))
    winner_confs = [row["confidence"] for row in rows if row["label"] == winner]
    mean = sum(winner_confs) / len(winner_confs)
    return winner, mean, top_count


def load_members(paths: list[Path], device: torch.device):
    members = []
    class_names = None
    image_size = None
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"Checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if class_names is None:
            class_names = checkpoint["class_names"]
            image_size = int(checkpoint["image_size"])
        elif checkpoint["class_names"] != class_names:
            raise SystemExit(f"Class names in {path} do not match the first checkpoint")
        elif int(checkpoint["image_size"]) != image_size:
            raise SystemExit("Ensemble members must share the same image size")
        model = build_model(checkpoint["model_name"], len(class_names))
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
        members.append(model)
    return members, class_names, image_size


def ensemble_probs(members, tensor: torch.Tensor) -> torch.Tensor:
    probs = None
    for model in members:
        member = torch.softmax(model(tensor), dim=1)[0]
        probs = member if probs is None else probs + member
    return probs / len(members)


def main() -> None:
    args = parse_args()
    checkpoints = args.checkpoints or [ROOT / "artifacts" / "best.pt"]
    images = collect_images(args.images)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members, class_names, image_size = load_members(checkpoints, device)

    transform = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    rows = []
    with torch.no_grad():
        for path in images:
            image = Image.open(path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            probs = ensemble_probs(members, tensor)
            topk = min(args.topk, len(class_names))
            values, indices = torch.topk(probs, k=topk)
            best_idx = int(indices[0].item())
            confidence = float(values[0].item())
            raw = class_names[best_idx]
            label = decide(raw, confidence, args.threshold)
            rows.append(
                {
                    "path": path,
                    "raw": raw,
                    "label": label,
                    "confidence": confidence,
                    "topk": list(zip(values.tolist(), indices.tolist())),
                }
            )

    if len(rows) == 1:
        row = rows[0]
        print(f"{row['label']}\t{row['confidence']:.4f}")
        if args.topk > 1:
            for score, idx in row["topk"]:
                print(f"  {class_names[idx]}\t{score:.4f}")
        return

    winner, mean_conf, votes = majority_vote(rows)
    print(f"{winner}\tmajority={votes}/{len(rows)}\tmean_conf={mean_conf:.4f}")
    if args.per_frame or args.topk > 1:
        for row in rows:
            print(f"  {row['path'].name}\t{row['label']}\t{row['confidence']:.4f}")


if __name__ == "__main__":
    main()
