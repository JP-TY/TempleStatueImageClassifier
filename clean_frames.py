#!/usr/bin/env python3
"""Copy the existing clips into a cleaned view: drop empty-statue shots and crop leaks."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def frame_no(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[1])


def clip_prefix(path: Path) -> str:
    return path.stem.rsplit("_", 1)[0]


def in_ranges(n: int, ranges: list[tuple[int, int]]) -> bool:
    return any(lo <= n <= hi for lo, hi in ranges)


# Frames where the named statue is mostly gone: pedestal, floor, feet, or a sliver.
DROP_RANGES: dict[tuple[str, str], list[tuple[int, int]]] = {
    ("train", "statue1_05"): [(0, 130), (590, 620)],
    ("train", "statue1_08"): [(240, 350)],
    ("train", "statue3_02"): [(160, 330), (790, 850), (1190, 1190)],
    ("train", "statue3_03"): [(220, 470), (720, 740), (1100, 1160), (1270, 1290)],
    ("train", "statue3_04"): [(350, 370)],
    ("train", "statue3_09"): [(440, 540)],
    ("train", "statue3_12"): [(580, 710), (910, 980)],
    ("val", "statue1_05"): [(320, 350)],
    ("val", "statue3_03"): [(440, 470)],
    ("val", "statue3_11"): [(1340, 1360)],
}

# Background clips reuse frame numbers, so drops are keyed by filename prefix.
# Remaining leaks after the first pass: distant statues through doorways, pedestals,
# partial figures, and shrine bases that a crop could not remove cleanly.
BACKGROUND_DROPS: dict[tuple[str, str], list[tuple[int, int]]] = {
    ("train", "background01b"): [
        (60, 70),
        (110, 110),
        (230, 240),
        (290, 290),
        (490, 510),
        (540, 560),
        (590, 590),
        (600, 630),
    ],
    ("train", "backgroundb"): [
        (20, 30),
        (70, 90),
        (130, 150),
        (190, 200),
        (240, 290),
        (330, 350),
        (380, 380),
        (400, 400),
        (460, 460),
        (520, 540),
        (660, 690),
        (700, 730),
        (770, 790),
        (820, 820),
        (860, 880),
    ],
    ("val", "background01"): [
        (20, 30),
        (90, 110),
        (300, 380),
        (430, 430),
        (450, 500),
        (570, 660),
        (810, 820),
    ],
    ("val", "background"): [
        (50, 80),
        (210, 220),
        (420, 430),
        (470, 470),
        (550, 550),
        (590, 600),
        (640, 670),
        (740, 760),
    ],
}

# Relative crop boxes (left, top, right, bottom) that keep the named statue or drop a leak.
CROPS: dict[tuple[str, str], list[tuple[tuple[int, int], tuple[float, float, float, float]]]] = {
    ("train", "statue1_02"): [((770, 870), (0.40, 0.00, 1.00, 0.82))],
    ("train", "statue3_02"): [((400, 530), (0.00, 0.00, 0.78, 1.00))],
    ("train", "statue3_03"): [((0, 90), (0.00, 0.00, 0.72, 1.00))],
    ("val", "statue3_02"): [((570, 690), (0.00, 0.00, 0.82, 1.00))],
}

BACKGROUND_CROPS: dict[tuple[str, str], list[tuple[tuple[int, int], tuple[float, float, float, float]]]] = {
    ("train", "backgroundb"): [((390, 390), (0.28, 0.18, 1.00, 1.00))],
    ("val", "background01"): [
        ((0, 10), (0.30, 0.00, 1.00, 1.00)),
        ((80, 80), (0.38, 0.00, 1.00, 1.00)),
    ],
    ("val", "background"): [((730, 730), (0.00, 0.00, 0.78, 1.00))],
}


def crop_box(path: Path, split: str, class_name: str) -> tuple[float, float, float, float] | None:
    n = frame_no(path)
    if class_name == "templebackground":
        rules = BACKGROUND_CROPS.get((split, clip_prefix(path)), [])
    else:
        rules = CROPS.get((split, class_name), [])
    for (lo, hi), box in rules:
        if lo <= n <= hi:
            return box
    return None


def should_drop(path: Path, split: str, class_name: str) -> bool:
    n = frame_no(path)
    if class_name != "templebackground":
        return in_ranges(n, DROP_RANGES.get((split, class_name), []))
    return in_ranges(n, BACKGROUND_DROPS.get((split, clip_prefix(path)), []))


def apply_crop(src: Path, dst: Path, box: tuple[float, float, float, float]) -> None:
    image = Image.open(src).convert("RGB")
    w, h = image.size
    left, top, right, bottom = box
    cropped = image.crop(
        (
            int(round(left * w)),
            int(round(top * h)),
            int(round(right * w)),
            int(round(bottom * h)),
        )
    )
    cropped.save(dst, quality=95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT / "base_dataset")
    parser.add_argument("--dst", type=Path, default=ROOT / "base_dataset_clean")
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts" / "clean_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dst.exists():
        shutil.rmtree(args.dst)
    dropped = []
    cropped = []
    kept = 0
    for split in ("train", "val"):
        src_split = args.src / split
        for class_dir in sorted(p for p in src_split.iterdir() if p.is_dir()):
            dst_dir = args.dst / split / class_dir.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in sorted(class_dir.iterdir()):
                if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
                    continue
                if should_drop(src, split, class_dir.name):
                    dropped.append(f"{split}/{class_dir.name}/{src.name}")
                    continue
                dst = dst_dir / src.name
                box = crop_box(src, split, class_dir.name)
                if box is not None:
                    apply_crop(src, dst, box)
                    cropped.append(
                        {
                            "file": f"{split}/{class_dir.name}/{src.name}",
                            "box": box,
                        }
                    )
                else:
                    shutil.copy2(src, dst)
                kept += 1
    test_src = args.src / "test"
    if test_src.exists():
        shutil.copytree(test_src, args.dst / "test")
    report = {
        "src": str(args.src),
        "dst": str(args.dst),
        "kept": kept,
        "dropped": len(dropped),
        "cropped": len(cropped),
        "dropped_files": dropped,
        "cropped_files": cropped,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"kept={kept} dropped={len(dropped)} cropped={len(cropped)} dst={args.dst}")


if __name__ == "__main__":
    main()
