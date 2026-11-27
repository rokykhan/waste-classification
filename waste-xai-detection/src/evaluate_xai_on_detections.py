"""Score Grad-CAM against detector boxes on full images (journal-style XAI metric)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from .classify import WasteClassifier
from .constants import CLASS_TO_IDX, PROJECT_ROOT
from .eval_metrics import energy_inside_box, pointing_game_hit
from .explain import GradCAMExplainer

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--detector", type=str, required=True)
    p.add_argument("--classifier", type=str, required=True)
    p.add_argument("--model-name", type=str, default="efficientnet_b0")
    p.add_argument("--image-dir", type=str, required=True, help="Folder of full scene images")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--max-images", type=int, default=40)
    p.add_argument("--max-boxes-per-image", type=int, default=5)
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "outputs" / "xai_detection_scores.json"))
    return p.parse_args()


def main():
    args = parse_args()
    detector = YOLO(args.detector)
    clf = WasteClassifier(model_name=args.model_name, weights_path=args.classifier)
    explainer = GradCAMExplainer(clf.model, device=clf.device)

    image_dir = Path(args.image_dir)
    images = sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])[: args.max_images]

    pointing, energies = [], []
    rows: List[dict] = []

    for img_path in tqdm(images, desc="XAI on detections"):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        result = detector.predict(source=bgr, conf=args.conf, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue

        for j, box in enumerate(result.boxes[: args.max_boxes_per_image]):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            crop = bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if crop.size == 0:
                continue
            pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            pred_name, conf, probs = clf.predict_pil(pil)
            class_idx = int(np.argmax(probs))
            _, cam = explainer.explain_pil(pil, class_idx=class_idx)

            # Map CAM (crop-sized) scores relative to crop box itself
            ch, cw = cam.shape[:2]
            local_box = (0.0, 0.0, float(cw - 1), float(ch - 1))
            hit = pointing_game_hit(cam, local_box, (ch, cw))
            # More meaningful: energy in central 70% of crop (approx object)
            margin_x = 0.15 * cw
            margin_y = 0.15 * ch
            inner = (margin_x, margin_y, cw - 1 - margin_x, ch - 1 - margin_y)
            energy = energy_inside_box(cam, inner, (ch, cw))

            pointing.append(float(hit))
            energies.append(float(energy))
            rows.append(
                {
                    "image": str(img_path),
                    "box": [x1, y1, x2, y2],
                    "pred": pred_name,
                    "conf": conf,
                    "detector_conf": float(box.conf.item()),
                    "pointing_hit": bool(hit),
                    "energy_center70": energy,
                }
            )

    summary = {
        "n_boxes": len(rows),
        "n_images": len(images),
        "pointing_acc": float(np.mean(pointing)) if pointing else 0.0,
        "mean_energy_center70": float(np.mean(energies)) if energies else 0.0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
