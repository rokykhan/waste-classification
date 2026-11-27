"""Train YOLO on a waste detection dataset (Ultralytics format).

Expected:
  data/waste_yolo/
    data.yaml
    images/train ...
    images/val ...
    labels/train ...
    labels/val ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from .constants import PROJECT_ROOT


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO waste detector")
    p.add_argument("--data-yaml", type=str, default=str(PROJECT_ROOT / "data" / "waste_yolo" / "data.yaml"))
    p.add_argument("--model", type=str, default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--project", type=str, default=str(PROJECT_ROOT / "outputs" / "yolo"))
    p.add_argument("--name", type=str, default="waste_detect")
    return p.parse_args()


def main():
    args = parse_args()
    data_yaml = Path(args.data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Missing {data_yaml}. Prepare a YOLO dataset (images + labels + data.yaml) first.\n"
            "On Kaggle you can use a public waste/litter detection dataset and point --data-yaml to it."
        )

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )
    best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"Training done. Best weights: {best}")


if __name__ == "__main__":
    main()
