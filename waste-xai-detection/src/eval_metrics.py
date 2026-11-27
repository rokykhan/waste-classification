"""Journal-oriented metrics: counting, classification summary, Grad-CAM scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CountSample:
    image_id: str
    gt_count: int
    pred_count: int

    @property
    def abs_error(self) -> int:
        return abs(self.pred_count - self.gt_count)


def counting_metrics(samples: Sequence[CountSample]) -> Dict[str, float]:
    if not samples:
        return {"n": 0, "mae": 0.0, "exact_acc": 0.0, "mean_gt": 0.0, "mean_pred": 0.0}
    abs_errors = [s.abs_error for s in samples]
    exact = sum(1 for e in abs_errors if e == 0)
    return {
        "n": float(len(samples)),
        "mae": float(np.mean(abs_errors)),
        "exact_acc": float(exact / len(samples)),
        "mean_gt": float(np.mean([s.gt_count for s in samples])),
        "mean_pred": float(np.mean([s.pred_count for s in samples])),
    }


def pointing_game_hit(cam: np.ndarray, box_xyxy: Tuple[float, float, float, float], image_hw: Tuple[int, int]) -> bool:
    """True if the hottest CAM pixel falls inside the GT/object box (in image coords)."""
    h, w = image_hw
    cam_h, cam_w = cam.shape[:2]
    # CAM is usually on resized crop; for full-image CAM use image size. Here assume cam aligned to image_hw.
    if (cam_h, cam_w) != (h, w):
        # nearest resize indices
        ys = np.linspace(0, h - 1, cam_h)
        xs = np.linspace(0, w - 1, cam_w)
        # find max on cam grid then map to image
        flat = int(np.argmax(cam))
        cy, cx = divmod(flat, cam_w)
        iy = int(round(ys[cy]))
        ix = int(round(xs[cx]))
    else:
        flat = int(np.argmax(cam))
        iy, ix = divmod(flat, w)

    x1, y1, x2, y2 = box_xyxy
    return (x1 <= ix <= x2) and (y1 <= iy <= y2)


def energy_inside_box(cam: np.ndarray, box_xyxy: Tuple[float, float, float, float], image_hw: Tuple[int, int]) -> float:
    """Fraction of positive CAM energy inside the box."""
    h, w = image_hw
    cam_r = cam
    if cam.shape[:2] != (h, w):
        # simple nearest upsample to image size
        yy = (np.linspace(0, cam.shape[0] - 1, h)).astype(int)
        xx = (np.linspace(0, cam.shape[1] - 1, w)).astype(int)
        cam_r = cam[yy][:, xx]

    pos = np.maximum(cam_r, 0)
    total = float(pos.sum())
    if total <= 1e-12:
        return 0.0
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    inside = float(pos[y1:y2, x1:x2].sum())
    return inside / total


def summarize_class_counts(labels: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for lab in labels:
        out[lab] = out.get(lab, 0) + 1
    return out


def format_metrics_table(metrics: Dict[str, float]) -> str:
    lines = [f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in metrics.items()]
    return "\n".join(lines)
