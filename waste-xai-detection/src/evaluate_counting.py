"""Evaluate waste counting on a YOLO-format split (gt boxes vs predicted boxes)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import yaml
from ultralytics import YOLO

from .constants import PROJECT_ROOT
from .eval_metrics import CountSample, counting_metrics, format_metrics_table


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_pair_dirs(split_dir: Path) -> Tuple[Path, Path]:
    img_dir = split_dir / "images" if (split_dir / "images").exists() else split_dir
    lbl_dir = split_dir / "labels" if (split_dir / "labels").exists() else split_dir
    return img_dir, lbl_dir


def gt_count_from_label(label_path: Path) -> int:
    if not label_path.exists():
        return 0
    lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return len(lines)


def list_images(img_dir: Path) -> List[Path]:
    return sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])


def parse_args():
    p = argparse.ArgumentParser(description="Counting evaluation for YOLO waste detector")
    p.add_argument("--weights", type=str, required=True, help="Path to best.pt")
    p.add_argument(
        "--data-root",
        type=str,
        default="",
        help="Dataset root containing train/valid/test (and optionally data.yaml)",
    )
    p.add_argument("--split", type=str, default="valid", choices=["train", "valid", "test", "val"])
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "outputs" / "counting_metrics.json"))
    p.add_argument("--max-images", type=int, default=0, help="0 = all")
    return p.parse_args()


def main():
    args = parse_args()
    split = "valid" if args.split == "val" else args.split

    data_root = Path(args.data_root) if args.data_root else None
    if data_root is None or not data_root.exists():
        raise FileNotFoundError("Provide --data-root pointing to the TrashNet YOLO dataset folder")

    split_dir = data_root / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split not found: {split_dir}")

    img_dir, lbl_dir = resolve_pair_dirs(split_dir)
    images = list_images(img_dir)
    if args.max_images > 0:
        images = images[: args.max_images]

    model = YOLO(args.weights)
    samples: List[CountSample] = []

    for img_path in images:
        label_path = lbl_dir / f"{img_path.stem}.txt"
        gt = gt_count_from_label(label_path)
        result = model.predict(source=str(img_path), conf=args.conf, iou=args.iou, verbose=False)[0]
        pred = 0 if result.boxes is None else len(result.boxes)
        samples.append(CountSample(image_id=img_path.name, gt_count=gt, pred_count=pred))

    metrics = counting_metrics(samples)
    metrics["conf"] = args.conf
    metrics["iou"] = args.iou
    metrics["split"] = split
    metrics["weights"] = str(args.weights)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metrics": metrics,
        "per_image": [s.__dict__ | {"abs_error": s.abs_error} for s in samples],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== Counting metrics ===")
    print(format_metrics_table(metrics))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
