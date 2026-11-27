"""YOLO-based multi-object waste detection and counting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np
from ultralytics import YOLO

from .constants import CLASS_NAMES


@dataclass
class Detection:
    xyxy: tuple  # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float

    def crop(self, image_bgr: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = map(int, self.xyxy)
        h, w = image_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        return image_bgr[y1:y2, x1:x2].copy()


class WasteDetector:
    """Detect waste objects with YOLO and count them."""

    def __init__(
        self,
        weights_path: Union[str, Path] = "yolov8n.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        class_names: Optional[List[str]] = None,
    ):
        self.model = YOLO(str(weights_path))
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        # Prefer project class names; fall back to model names
        self.class_names = class_names or CLASS_NAMES

    def predict(self, image: Union[str, Path, np.ndarray]) -> List[Detection]:
        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections

        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return detections

        names = r0.names or {i: n for i, n in enumerate(self.class_names)}
        for box in r0.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
            name = names.get(cls_id, self.class_names[cls_id] if cls_id < len(self.class_names) else str(cls_id))
            detections.append(
                Detection(xyxy=xyxy, class_id=cls_id, class_name=str(name), confidence=conf)
            )
        return detections

    @staticmethod
    def count(detections: List[Detection]) -> int:
        return len(detections)

    @staticmethod
    def draw(
        image_bgr: np.ndarray,
        detections: List[Detection],
        refined_labels: Optional[List[str]] = None,
    ) -> np.ndarray:
        out = image_bgr.copy()
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = map(int, det.xyxy)
            label = refined_labels[i] if refined_labels else det.class_name
            text = f"{label} {det.confidence:.2f}"
            cv2.rectangle(out, (x1, y1), (x2, y2), (46, 204, 113), 2)
            cv2.putText(
                out,
                text,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (40, 40, 40),
                2,
                cv2.LINE_AA,
            )
        # count badge
        count = len(detections)
        cv2.rectangle(out, (10, 10), (210, 45), (236, 240, 241), -1)
        cv2.putText(
            out,
            f"Waste count: {count}",
            (18, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (39, 174, 96),
            2,
            cv2.LINE_AA,
        )
        return out


def load_image_bgr(path: Union[str, Path]) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image
