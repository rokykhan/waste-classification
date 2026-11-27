"""End-to-end: detect -> count -> (YOLO) classify -> optional Grad-CAM.

Design choice for the course paper:
  - YOLO is the primary detector + class label source (strong mAP).
  - CNN is optional and used mainly for Grad-CAM explanations.
  - CNN label refinement is OFF by default (older CNN ~62%, "improved" ~52%).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np
from PIL import Image

from .classify import WasteClassifier
from .constants import CLASS_TO_IDX
from .detect import Detection, WasteDetector, load_image_bgr
from .explain import GradCAMExplainer


@dataclass
class ObjectResult:
    index: int
    box: tuple
    detector_label: str
    detector_confidence: float
    class_name: str
    class_confidence: float
    gradcam_bgr: Optional[np.ndarray] = None


@dataclass
class AnalysisResult:
    waste_count: int
    objects: List[ObjectResult] = field(default_factory=list)
    annotated_bgr: Optional[np.ndarray] = None
    class_summary: dict = field(default_factory=dict)


class WasteAnalysisPipeline:
    def __init__(
        self,
        detector_weights: Union[str, Path],
        classifier_weights: Optional[Union[str, Path]] = None,
        classifier_name: str = "efficientnet_b0",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        refine_with_classifier: bool = False,
        enable_gradcam: bool = True,
    ):
        self.detector = WasteDetector(
            weights_path=detector_weights,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        # Default: trust YOLO labels; CNN only for explanations
        self.refine_with_classifier = bool(refine_with_classifier and classifier_weights)
        self.enable_gradcam = enable_gradcam
        self.classifier = None
        self.explainer = None

        if classifier_weights is not None and Path(classifier_weights).exists():
            self.classifier = WasteClassifier(
                model_name=classifier_name,
                weights_path=classifier_weights,
            )
            if enable_gradcam:
                self.explainer = GradCAMExplainer(
                    self.classifier.model, device=self.classifier.device
                )

    def analyze(self, image: Union[str, Path, np.ndarray], max_gradcam: int = 6) -> AnalysisResult:
        if isinstance(image, (str, Path)):
            image_bgr = load_image_bgr(image)
        else:
            image_bgr = image

        detections: List[Detection] = self.detector.predict(image_bgr)
        objects: List[ObjectResult] = []
        labels_for_draw: List[str] = []

        for i, det in enumerate(detections):
            # Primary label = YOLO
            class_name = str(det.class_name).strip().lower()
            class_conf = float(det.confidence)
            gradcam = None
            crop = det.crop(image_bgr)

            # Optional CNN refinement (off by default)
            if self.refine_with_classifier and self.classifier is not None and crop.size > 0:
                pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                class_name, class_conf, _ = self.classifier.predict_pil(pil)
                class_name = str(class_name).strip().lower()

            # Grad-CAM explanation (CNN required); target class follows displayed label when possible
            if (
                self.enable_gradcam
                and self.explainer is not None
                and self.classifier is not None
                and crop.size > 0
                and i < max_gradcam
            ):
                class_idx = CLASS_TO_IDX.get(class_name)
                if class_idx is None:
                    # fall back to CNN prediction index for CAM target
                    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    pred_name, _, probs = self.classifier.predict_pil(pil)
                    class_idx = CLASS_TO_IDX.get(str(pred_name).lower(), int(np.argmax(probs)))
                gradcam = self.explainer.explain_bgr_crop(crop, class_idx=class_idx)

            labels_for_draw.append(class_name)
            objects.append(
                ObjectResult(
                    index=i,
                    box=det.xyxy,
                    detector_label=str(det.class_name),
                    detector_confidence=float(det.confidence),
                    class_name=class_name,
                    class_confidence=class_conf,
                    gradcam_bgr=gradcam,
                )
            )

        annotated = self.detector.draw(image_bgr, detections, refined_labels=labels_for_draw)
        summary: dict = {}
        for obj in objects:
            summary[obj.class_name] = summary.get(obj.class_name, 0) + 1

        return AnalysisResult(
            waste_count=len(objects),
            objects=objects,
            annotated_bgr=annotated,
            class_summary=summary,
        )
