"""Grad-CAM explanations for waste classification decisions."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install grad-cam: pip install grad-cam") from exc


def get_target_layer(model: torch.nn.Module):
    if hasattr(model, "_xai_target_layer"):
        return model._xai_target_layer
    # Fallbacks
    if hasattr(model, "features"):
        return model.features[-1]
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    raise ValueError("Cannot find a convolutional target layer for Grad-CAM")


class GradCAMExplainer:
    def __init__(self, model: torch.nn.Module, device: Optional[torch.device] = None, image_size: int = 224):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.image_size = image_size
        self.target_layer = get_target_layer(model)
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def explain_pil(
        self,
        image: Image.Image,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (overlay_rgb_uint8, grayscale_cam)."""
        rgb = np.array(image.convert("RGB").resize((self.image_size, self.image_size))).astype(np.float32) / 255.0
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

        # Optionally infer class if not provided
        if class_idx is None:
            with torch.inference_mode():
                logits = self.model(tensor)
                class_idx = int(torch.argmax(logits, dim=1).item())

        targets = [ClassifierOutputTarget(class_idx)]
        with GradCAM(model=self.model, target_layers=[self.target_layer]) as cam:
            grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]

        overlay = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)
        return overlay, grayscale_cam

    def explain_bgr_crop(self, crop_bgr: np.ndarray, class_idx: Optional[int] = None) -> np.ndarray:
        if crop_bgr.size == 0:
            return crop_bgr
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        overlay_rgb, _ = self.explain_pil(pil, class_idx=class_idx)
        return cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
