"""Score Grad-CAM on classified crops using the full crop as the object box."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from torchvision import datasets
from tqdm import tqdm

from .classify import WasteClassifier, get_eval_transform
from .constants import PROJECT_ROOT
from .eval_metrics import energy_inside_box, pointing_game_hit
from .explain import GradCAMExplainer


def parse_args():
    p = argparse.ArgumentParser(description="Grad-CAM pointing/energy evaluation on ImageFolder crops")
    p.add_argument("--classifier", type=str, required=True)
    p.add_argument("--model-name", type=str, default="efficientnet_b0")
    p.add_argument("--data-dir", type=str, required=True, help="ImageFolder root (class subfolders)")
    p.add_argument("--max-images", type=int, default=80)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "outputs" / "gradcam_scores.json"))
    return p.parse_args()


def main():
    args = parse_args()
    clf = WasteClassifier(model_name=args.model_name, weights_path=args.classifier, image_size=args.image_size)
    explainer = GradCAMExplainer(clf.model, device=clf.device, image_size=args.image_size)

    ds = datasets.ImageFolder(args.data_dir)
    n = min(args.max_images, len(ds))
    indices = list(range(n))

    pointing_hits = []
    energies = []
    correct_flags = []
    rows: List[dict] = []

    for i in tqdm(indices, desc="Grad-CAM score"):
        path, gt_idx = ds.samples[i]
        image = Image.open(path).convert("RGB")
        pred_name, conf, probs = clf.predict_pil(image)
        pred_idx = int(np.argmax(probs))
        correct = pred_idx == gt_idx

        overlay, cam = explainer.explain_pil(image, class_idx=pred_idx)
        # For a crop dataset, the object is the whole image
        h = w = args.image_size
        box = (0.0, 0.0, float(w - 1), float(h - 1))
        hit = pointing_game_hit(cam, box, (h, w))
        energy = energy_inside_box(cam, box, (h, w))
        # On full-crop boxes energy should be ~1; more useful when using detector boxes on full images.
        pointing_hits.append(float(hit))
        energies.append(float(energy))
        correct_flags.append(float(correct))
        rows.append(
            {
                "path": path,
                "gt": ds.classes[gt_idx],
                "pred": pred_name,
                "conf": conf,
                "correct": correct,
                "pointing_hit": bool(hit),
                "energy": energy,
            }
        )

    summary = {
        "n": n,
        "accuracy": float(np.mean(correct_flags)) if correct_flags else 0.0,
        "pointing_acc": float(np.mean(pointing_hits)) if pointing_hits else 0.0,
        "mean_energy": float(np.mean(energies)) if energies else 0.0,
        "pointing_acc_correct": float(np.mean([h for h, c in zip(pointing_hits, correct_flags) if c])) if any(correct_flags) else None,
        "pointing_acc_wrong": float(np.mean([h for h, c in zip(pointing_hits, correct_flags) if not c])) if any(1 - np.array(correct_flags)) else None,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
