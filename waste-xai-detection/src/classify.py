"""CNN waste classifiers: MobileNetV2, EfficientNet-B0, ResNet50."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from .constants import CLASS_NAMES, IDX_TO_CLASS


def build_classifier(model_name: str = "efficientnet_b0", num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    name = model_name.lower()
    weights_flag = "DEFAULT" if pretrained else None

    if name in {"mobilenet_v2", "mobilenetv2"}:
        model = models.mobilenet_v2(weights=weights_flag)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        model._xai_target_layer = model.features[-1]
    elif name in {"efficientnet_b0", "efficientnet-b0"}:
        model = models.efficientnet_b0(weights=weights_flag)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        model._xai_target_layer = model.features[-1]
    elif name in {"resnet50"}:
        model = models.resnet50(weights=weights_flag)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        model._xai_target_layer = model.layer4[-1]
    else:
        raise ValueError(f"Unsupported classifier: {model_name}")

    model.model_name = name
    return model


def get_eval_transform(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_train_transform(image_size: int = 224):
    """Stronger augmentation to reduce overfitting on waste crops."""
    return transforms.Compose(
        [
            transforms.Resize((image_size + 48, image_size + 48)),
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.15),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.08),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ]
    )


class WasteClassifier:
    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        weights_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        image_size: int = 224,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size
        self.model = build_classifier(model_name, num_classes=len(CLASS_NAMES), pretrained=weights_path is None)
        if weights_path is not None:
            ckpt = torch.load(weights_path, map_location=self.device)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self.transform = get_eval_transform(image_size)

    @torch.inference_mode()
    def predict_pil(self, image: Image.Image) -> Tuple[str, float, List[float]]:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
        return IDX_TO_CLASS[int(idx)], float(conf), probs.cpu().tolist()

    def predict_path(self, image_path: str | Path) -> Tuple[str, float, List[float]]:
        return self.predict_pil(Image.open(image_path))
