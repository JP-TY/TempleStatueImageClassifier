#!/usr/bin/env python3
"""Fine-tune a compact ImageNet backbone on the existing clip-level statue split."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import EfficientNet_B0_Weights, MobileNet_V3_Small_Weights


ROOT = Path(__file__).resolve().parent
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "base_dataset")
    parser.add_argument("--classes-file", type=Path, default=ROOT / "classes.txt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument(
        "--model",
        choices=("efficientnet_b0", "mobilenet_v3_small"),
        default="efficientnet_b0",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=12)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unfreeze-blocks", type=int, default=3)
    parser.add_argument(
        "--train-all",
        action="store_true",
        help="Train on both existing clips. Use only after clip-swap scores are known.",
    )
    parser.add_argument(
        "--recipe",
        choices=("current", "baseline"),
        default="current",
        help="current: rotation and resized crop. baseline: the original resize, crop, flip, and jitter recipe.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_class_names(path: Path) -> list[str]:
    names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not names:
        raise SystemExit(f"No class names found in {path}")
    return names


class OrderedImageFolder(datasets.ImageFolder):
    """ImageFolder that keeps the class order from classes.txt."""

    def __init__(self, root: Path, class_names: list[str], transform=None):
        self._forced_classes = class_names
        super().__init__(str(root), transform=transform)

    def find_classes(self, directory: str):
        classes = list(self._forced_classes)
        missing = [name for name in classes if not (Path(directory) / name).is_dir()]
        extra = sorted(
            p.name
            for p in Path(directory).iterdir()
            if p.is_dir() and p.name not in classes
        )
        if missing or extra:
            raise SystemExit(
                f"Class folders in {directory} do not match classes.txt. "
                f"missing={missing} extra={extra}"
            )
        class_to_idx = {name: idx for idx, name in enumerate(classes)}
        return classes, class_to_idx


def clip_id(path: str) -> str:
    return Path(path).stem.rsplit("_", 1)[0]


def build_transforms(image_size: int, recipe: str = "current"):
    # Modest train-only jitter. Eval stays deterministic.
    if recipe == "baseline":
        train_tf = transforms.Compose(
            [
                transforms.Resize(image_size + 32),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    else:
        train_tf = transforms.Compose(
            [
                transforms.Resize(image_size + 32),
                transforms.RandomRotation(degrees=10),
                transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.90, 1.10)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def build_model(name: str, num_classes: int) -> nn.Module:
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(name)


def backbone_blocks(model: nn.Module, name: str) -> nn.Sequential:
    if name in {"efficientnet_b0", "mobilenet_v3_small"}:
        return model.features
    raise ValueError(name)


def set_trainable(model: nn.Module, name: str, mode: str, unfreeze_blocks: int) -> None:
    for param in model.parameters():
        param.requires_grad = False
    if name == "efficientnet_b0":
        for param in model.classifier.parameters():
            param.requires_grad = True
    else:
        for param in model.classifier.parameters():
            param.requires_grad = True
    if mode == "finetune":
        blocks = backbone_blocks(model, name)
        for block in list(blocks.children())[-unfreeze_blocks:]:
            for param in block.parameters():
                param.requires_grad = True


def dataset_samples(dataset) -> list[tuple[str, int]]:
    if isinstance(dataset, ConcatDataset):
        samples = []
        for child in dataset.datasets:
            samples.extend(dataset_samples(child))
        return samples
    return list(dataset.samples)


def class_weights(dataset, num_classes: int) -> torch.Tensor:
    counts = Counter(label for _, label in dataset_samples(dataset))
    total = sum(counts.values())
    weights = []
    for idx in range(num_classes):
        count = counts[idx]
        weights.append(total / (num_classes * count) if count else 0.0)
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device, class_names: list[str]) -> dict:
    model.eval()
    correct = 0
    total = 0
    per_class_total = Counter()
    per_class_correct = Counter()
    confusion = defaultdict(Counter)
    clip_votes = defaultdict(list)
    clip_true = {}

    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1)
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
    }


class PathImageFolder(OrderedImageFolder):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path, _ = self.samples[index]
        return image, label, path


def run_epoch(model, loader, criterion, optimizer, device, scaler, train: bool) -> tuple[float, float]:
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        if train:
            images, labels = batch
        else:
            images, labels, _ = batch
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)
        if train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_loss += float(loss.item()) * labels.size(0)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += labels.size(0)
    return total_loss / total, correct / total


def save_checkpoint(path: Path, model, args, class_names, metrics, stage: str, epoch: int) -> None:
    torch.save(
        {
            "model_name": args.model,
            "image_size": args.image_size,
            "recipe": getattr(args, "recipe", "current"),
            "class_names": class_names,
            "state_dict": model.state_dict(),
            "stage": stage,
            "epoch": epoch,
            "val_accuracy": metrics["overall_accuracy"],
            "clip_majority_accuracy": metrics["clip_majority_accuracy"],
        },
        path,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    class_names = load_class_names(args.classes_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "classes.txt").write_text("\n".join(class_names) + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf, eval_tf = build_transforms(args.image_size, args.recipe)
    if args.train_all:
        train_parts = [
            OrderedImageFolder(args.data_dir / "train", class_names, transform=train_tf),
            OrderedImageFolder(args.data_dir / "val", class_names, transform=train_tf),
        ]
        val_parts = [
            PathImageFolder(args.data_dir / "train", class_names, transform=eval_tf),
            PathImageFolder(args.data_dir / "val", class_names, transform=eval_tf),
        ]
        train_ds = ConcatDataset(train_parts)
        val_ds = ConcatDataset(val_parts)
    else:
        train_ds = OrderedImageFolder(args.data_dir / "train", class_names, transform=train_tf)
        val_ds = PathImageFolder(args.data_dir / "val", class_names, transform=eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(args.model, len(class_names)).to(device)
    weights = class_weights(train_ds, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    best_acc = -1.0
    best_path = args.output_dir / "best.pt"

    stages = [
        ("head", args.head_epochs, args.head_lr),
        ("finetune", args.finetune_epochs, args.finetune_lr),
    ]
    for stage, epochs, lr in stages:
        set_trainable(model, args.model, stage, args.unfreeze_blocks)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
        print(f"stage={stage} epochs={epochs} lr={lr} trainable={sum(p.numel() for p in params)}")
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, optimizer, device, scaler, train=True
            )
            metrics = evaluate(model, val_loader, device, class_names)
            row = {
                "stage": stage,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_acc": metrics["overall_accuracy"],
                "clip_majority_acc": metrics["clip_majority_accuracy"],
            }
            history.append(row)
            print(
                f"{stage} {epoch:02d}/{epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_acc={metrics['overall_accuracy']:.4f} "
                f"clip_acc={metrics['clip_majority_accuracy']:.4f}"
            )
            score = train_acc if args.train_all else metrics["overall_accuracy"]
            if score > best_acc:
                best_acc = score
                save_checkpoint(best_path, model, args, class_names, metrics, stage, epoch)
                (args.output_dir / "best_metrics.json").write_text(
                    json.dumps(metrics, indent=2) + "\n"
                )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    final_metrics = evaluate(model, val_loader, device, class_names)
    summary = {
        "model": args.model,
        "recipe": args.recipe,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "best_checkpoint": str(best_path),
        "best_stage": checkpoint["stage"],
        "best_epoch": checkpoint["epoch"],
        "history": history,
        "val": final_metrics,
        "train_all": args.train_all,
        "note": (
            "Deployment checkpoint trained on both clips. Do not treat this accuracy as a clip-swap score."
            if args.train_all
            else "Clip-swap evaluation checkpoint."
        ),
    }
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"best val_acc={final_metrics['overall_accuracy']:.4f} "
        f"clip_majority={final_metrics['clip_majority_accuracy']:.4f} "
        f"saved={best_path}"
    )


if __name__ == "__main__":
    main()
