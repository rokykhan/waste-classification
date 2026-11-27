"""Cross-dataset evaluation scaffold (e.g., TrashNet-trained classifier -> RealWaste).

RealWaste classes often include: cardboard, glass, metal, paper, plastic, textile trash,
food organics, vegetation, miscellaneous trash.
This script evaluates only overlapping class folders.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from .classify import WasteClassifier
from .constants import CLASS_NAMES, PROJECT_ROOT

# Map RealWaste-style names -> TrashNet 6-class names
DEFAULT_MAP = {
    "cardboard": "cardboard",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "trash": "trash",
    "miscellaneous trash": "trash",
    "miscellaneous_trash": "trash",
    "misc": "trash",
}


def parse_args():
    p = argparse.ArgumentParser(description="Cross-dataset classifier evaluation")
    p.add_argument("--classifier", type=str, required=True)
    p.add_argument("--model-name", type=str, default="efficientnet_b0")
    p.add_argument("--data-dir", type=str, required=True, help="Root with class subfolders")
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "outputs" / "cross_dataset_metrics.json"))
    p.add_argument("--max-per-class", type=int, default=200)
    return p.parse_args()


def collect_samples(data_dir: Path, max_per_class: int) -> List[Tuple[Path, str]]:
    samples: List[Tuple[Path, str]] = []
    for folder in sorted([p for p in data_dir.iterdir() if p.is_dir()]):
        key = folder.name.strip().lower()
        mapped = DEFAULT_MAP.get(key)
        if mapped is None:
            continue
        files = [f for f in folder.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        files = files[:max_per_class]
        for f in files:
            samples.append((f, mapped))
    return samples


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    samples = collect_samples(data_dir, args.max_per_class)
    if not samples:
        raise RuntimeError(
            f"No overlapping class folders found in {data_dir}. "
            f"Expected some of: {list(DEFAULT_MAP.keys())}"
        )

    clf = WasteClassifier(model_name=args.model_name, weights_path=args.classifier)
    y_true: List[str] = []
    y_pred: List[str] = []

    for path, gt in tqdm(samples, desc="Cross-dataset"):
        pred, conf, _ = clf.predict_path(path)
        y_true.append(gt)
        y_pred.append(pred)

    labels = [c for c in CLASS_NAMES if c in set(y_true + y_pred)]
    report = classification_report(y_true, y_pred, labels=labels, digits=4, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    acc = float(sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n": len(y_true),
        "accuracy": acc,
        "labels": labels,
        "classification_report": report,
        "confusion_matrix": cm,
        "note": "Only overlapping mapped classes are evaluated.",
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"accuracy={acc:.4f} n={len(y_true)}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
