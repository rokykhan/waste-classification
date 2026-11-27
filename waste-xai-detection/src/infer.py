"""Run full analysis on one image and save annotated output."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .constants import PROJECT_ROOT
from .pipeline import WasteAnalysisPipeline


def parse_args():
    p = argparse.ArgumentParser(description="Detect, count, classify, explain waste in one image")
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--detector", type=str, default=str(PROJECT_ROOT / "models" / "yolo_waste_best.pt"))
    p.add_argument("--classifier", type=str, default=str(PROJECT_ROOT / "models" / "efficientnet_b0_best.pt"))
    p.add_argument("--classifier-name", type=str, default="efficientnet_b0")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "outputs" / "result.jpg"))
    p.add_argument("--no-gradcam", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    classifier = args.classifier if Path(args.classifier).exists() else None
    detector = args.detector
    if not Path(detector).exists():
        print(f"Detector weights not found at {detector}. Falling back to yolov8n.pt (COCO).")
        print("For real waste detection, train YOLO with src/train_yolo.py first.")
        detector = "yolov8n.pt"

    pipe = WasteAnalysisPipeline(
        detector_weights=detector,
        classifier_weights=classifier,
        classifier_name=args.classifier_name,
        conf_threshold=args.conf,
        # YOLO provides labels; CNN is for Grad-CAM only unless explicitly refined later
        enable_gradcam=not args.no_gradcam and classifier is not None,
        refine_with_classifier=False,
    )
    result = pipe.analyze(args.image)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), result.annotated_bgr)

    print(f"Waste count: {result.waste_count}")
    print(f"Class summary: {result.class_summary}")
    for obj in result.objects:
        print(
            f"  #{obj.index}: {obj.class_name} "
            f"(cls={obj.class_confidence:.2f}, det={obj.detector_confidence:.2f}) box={obj.box}"
        )
        if obj.gradcam_bgr is not None:
            gpath = out_path.parent / f"{out_path.stem}_gradcam_{obj.index}.jpg"
            cv2.imwrite(str(gpath), obj.gradcam_bgr)
            print(f"    Grad-CAM saved: {gpath}")
    print(f"Annotated image: {out_path}")


if __name__ == "__main__":
    main()
