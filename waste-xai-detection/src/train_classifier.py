"""Train MobileNetV2 / EfficientNet-B0 / ResNet50 on TrashNet-style folders.

Improvements for journal-quality CNN:
  - class-weighted loss (helps rare 'trash' class)
  - label smoothing
  - 2-stage fine-tuning (freeze backbone, then unfreeze)
  - cosine LR schedule
  - stronger augmentation
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
from torchvision import datasets
from tqdm import tqdm

from .classify import build_classifier, get_eval_transform, get_train_transform
from .constants import PROJECT_ROOT


def parse_args():
    p = argparse.ArgumentParser(description="Train waste image classifier (improved)")
    p.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data" / "TrashNet"))
    p.add_argument("--model-name", type=str, default="efficientnet_b0")
    p.add_argument("--epochs", type=int, default=25, help="Total epochs (stage1 + stage2)")
    p.add_argument("--stage1-epochs", type=int, default=8, help="Frozen-backbone epochs")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-stage2", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "models"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    return p.parse_args()


def freeze_backbone(model: nn.Module, model_name: str, freeze: bool):
    name = model_name.lower()
    if name in {"mobilenet_v2", "mobilenetv2", "efficientnet_b0", "efficientnet-b0"}:
        for p in model.features.parameters():
            p.requires_grad = not freeze
    elif name in {"resnet50"}:
        for child_name, child in model.named_children():
            if child_name != "fc":
                for p in child.parameters():
                    p.requires_grad = not freeze


def compute_class_weights(subset, num_classes: int) -> torch.Tensor:
    # subset.indices point into ImageFolder
    targets = [subset.dataset.samples[i][1] for i in subset.indices]
    counts = Counter(targets)
    weights = []
    for c in range(num_classes):
        n = counts.get(c, 1)
        weights.append(1.0 / n)
    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.sum() * num_classes
    return w


def make_sampler(subset, num_classes: int) -> WeightedRandomSampler:
    targets = [subset.dataset.samples[i][1] for i in subset.indices]
    counts = Counter(targets)
    sample_w = [1.0 / counts[t] for t in targets]
    return WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    y_true, y_pred = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
    return correct / max(total, 1), y_true, y_pred


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_train = datasets.ImageFolder(args.data_dir, transform=get_train_transform(args.image_size))
    base_eval = datasets.ImageFolder(args.data_dir, transform=get_eval_transform(args.image_size))
    print("Found classes:", base_train.classes)

    n = len(base_train)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    n_test = n - n_train - n_val
    full_indices = list(range(n))
    train_subset, val_subset, test_subset = random_split(
        full_indices, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(args.seed)
    )
    train_idx, val_idx, test_idx = list(train_subset), list(val_subset), list(test_subset)

    train_ds = torch.utils.data.Subset(base_train, train_idx)
    val_ds = torch.utils.data.Subset(base_eval, val_idx)
    test_ds = torch.utils.data.Subset(base_eval, test_idx)

    class_weights = compute_class_weights(train_ds, len(base_train.classes)).to(device)
    print("class_weights:", {base_train.classes[i]: float(class_weights[i]) for i in range(len(base_train.classes))})
    sampler = make_sampler(train_ds, len(base_train.classes))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_classifier(args.model_name, num_classes=len(base_train.classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    best_val = 0.0
    best_path = out_dir / f"{args.model_name}_best.pt"
    history = []

    stage1 = min(args.stage1_epochs, args.epochs)
    stage2 = max(0, args.epochs - stage1)

    # ---- Stage 1: freeze backbone ----
    freeze_backbone(model, args.model_name, freeze=True)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(stage1, 1))

    for epoch in range(1, stage1 + 1):
        model.train()
        correct = total = 0
        for images, labels in tqdm(train_loader, desc=f"S1 {epoch}/{stage1}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        scheduler.step()
        train_acc = correct / max(total, 1)
        val_acc, _, _ = evaluate(model, val_loader, device)
        history.append({"stage": 1, "epoch": epoch, "train_acc": train_acc, "val_acc": val_acc})
        print(f"[S1] epoch={epoch} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")
        if val_acc >= best_val:
            best_val = val_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_name": args.model_name,
                    "classes": base_train.classes,
                    "val_acc": val_acc,
                },
                best_path,
            )
            print("  saved", best_path)

    # ---- Stage 2: unfreeze all ----
    if stage2 > 0:
        freeze_backbone(model, args.model_name, freeze=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_stage2, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage2)
        for epoch in range(1, stage2 + 1):
            model.train()
            correct = total = 0
            for images, labels in tqdm(train_loader, desc=f"S2 {epoch}/{stage2}"):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                correct += (logits.argmax(1) == labels).sum().item()
                total += labels.size(0)
            scheduler.step()
            train_acc = correct / max(total, 1)
            val_acc, _, _ = evaluate(model, val_loader, device)
            history.append({"stage": 2, "epoch": epoch, "train_acc": train_acc, "val_acc": val_acc})
            print(f"[S2] epoch={epoch} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")
            if val_acc >= best_val:
                best_val = val_acc
                torch.save(
                    {
                        "model": model.state_dict(),
                        "model_name": args.model_name,
                        "classes": base_train.classes,
                        "val_acc": val_acc,
                    },
                    best_path,
                )
                print("  saved", best_path)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    test_acc, y_true, y_pred = evaluate(model, test_loader, device)
    report = classification_report(y_true, y_pred, target_names=base_train.classes, digits=4)
    cm = confusion_matrix(y_true, y_pred).tolist()
    print(report)
    print(f"test_acc={test_acc:.4f} best_val={best_val:.4f}")

    metrics_path = out_dir / f"{args.model_name}_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "test_acc": test_acc,
                "best_val_acc": best_val,
                "test_report": report,
                "confusion_matrix": cm,
                "history": history,
                "classes": base_train.classes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Metrics saved to {metrics_path}")
    print(f"Best model: {best_path}")


if __name__ == "__main__":
    main()
