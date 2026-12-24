# %% [markdown]
# # Crop & Leaf Disease Identifier — Training & Evaluation Pipeline
#
# Colab-ready, end-to-end PyTorch script to fine-tune **MobileNetV3-Small**
# on a PlantVillage subset (Tomato, Potato, and Corn/Maize) structured in
# standard `ImageFolder` format:
#
# ```text
# dataset/
# ├── train/<class_name>/*.jpg
# ├── val/<class_name>/*.jpg
# └── test/<class_name>/*.jpg
# ```
#
# **Outputs saved to `--output-dir` (default: `models/`):**
# - `best_model.pt` — best checkpoint by validation accuracy
# - `class_names.json` — ordered list of class folder names
# - `training_history.png` — train/val loss & accuracy curves
# - `confusion_matrix.png` — test set confusion matrix heatmap
# - `classification_report.txt` — precision, recall, and F1 per class
# - `classification_report.json` — machine-readable evaluation metrics

# %%
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    """Configuration for two-stage MobileNetV3-Small transfer learning."""

    data_dir: Path = Path("data/plantvillage_split")
    output_dir: Path = Path("models")
    img_size: int = 224
    batch_size: int = 32
    epochs_head: int = 5
    epochs_finetune: int = 12
    lr_head: float = 1e-3
    lr_finetune: float = 2e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    seed: int = 42


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select CUDA, Apple MPS, or CPU automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(img_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    """Create training (with outdoor-robust augmentations) and evaluation transforms."""
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(
                brightness=0.25,
                contrast=0.25,
                saturation=0.20,
                hue=0.05,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(img_size * 256 / 224)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def create_dataloaders(
    config: TrainConfig,
    device: torch.device,
) -> Tuple[Dict[str, DataLoader], List[str]]:
    """Load train/val/test ImageFolder datasets and return DataLoaders + class names."""
    train_tf, eval_tf = build_transforms(config.img_size)
    split_transforms = {"train": train_tf, "val": eval_tf, "test": eval_tf}

    image_datasets: Dict[str, datasets.ImageFolder] = {}
    for split, tf in split_transforms.items():
        split_dir = config.data_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Expected '{split}' split directory at: {split_dir.resolve()}\n"
                "Ensure dataset follows ImageFolder layout: train/, val/, test/."
            )
        image_datasets[split] = datasets.ImageFolder(root=str(split_dir), transform=tf)

    class_names = image_datasets["train"].classes
    for split in ("val", "test"):
        if image_datasets[split].classes != class_names:
            raise ValueError(
                f"Class folder mismatch between 'train' and '{split}'. "
                "All splits must contain identical class subdirectories."
            )

    pin_memory = device.type == "cuda"
    dataloaders = {
        split: DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=(split == "train"),
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        )
        for split, ds in image_datasets.items()
    }
    return dataloaders, class_names


def build_model(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    """Load pretrained MobileNetV3-Small and replace the final classification layer."""
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze all feature extractor layers for end-to-end fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float]:
    """Run one training or evaluation epoch and return (average_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, labels in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            preds = outputs.argmax(dim=1)
            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            running_corrects += (preds == labels).sum().item()
            total_samples += batch_size

    epoch_loss = running_loss / max(total_samples, 1)
    epoch_acc = running_corrects / max(total_samples, 1)
    return epoch_loss, epoch_acc


def train_stage(
    model: nn.Module,
    dataloaders: Dict[str, DataLoader],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR,
    device: torch.device,
    epochs: int,
    stage_name: str,
    best_val_acc: float,
    best_weights: dict,
    history: Dict[str, List[float]],
) -> Tuple[float, dict]:
    """Train for a given number of epochs while tracking metrics and best weights."""
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        train_loss, train_acc = run_epoch(
            model, dataloaders["train"], criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = run_epoch(
            model, dataloaders["val"], criterion, device, optimizer=None
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - start_time
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            marker = "  [best]"

        print(
            f"[{stage_name}] Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}{marker}"
        )

    return best_val_acc, best_weights


def plot_training_history(history: Dict[str, List[float]], save_path: Path) -> None:
    """Plot and save training/validation loss and accuracy curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s")
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc", marker="o")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc", marker="s")
    axes[1].set_title("Accuracy over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def evaluate_and_save_reports(
    model: nn.Module,
    test_loader: DataLoader,
    class_names: List[str],
    device: torch.device,
    output_dir: Path,
) -> float:
    """Evaluate best model on the test set and save confusion matrix + classification report."""
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    test_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    print(f"\nTest Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")

    # Classification report (text + JSON)
    report_text = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    print("\nClassification Report:\n")
    print(report_text)

    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    (output_dir / "classification_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )

    # Confusion matrix heatmap
    cm = confusion_matrix(all_labels, all_preds)
    short_names = [name.replace("___", "\n").replace("_", " ") for name in class_names]

    fig_size = max(8, int(len(class_names) * 0.85))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=f"Test Confusion Matrix (Accuracy: {test_acc * 100:.2f}%)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)
    return test_acc


def save_artifacts(
    best_weights: dict,
    class_names: List[str],
    best_val_acc: float,
    config: TrainConfig,
) -> None:
    """Persist model checkpoint and class_names.json for inference."""
    config.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "arch": "mobilenet_v3_small",
        "num_classes": len(class_names),
        "img_size": config.img_size,
        "val_acc": best_val_acc,
        "class_names": class_names,
        "model_state_dict": best_weights,
    }
    torch.save(checkpoint, config.output_dir / "best_model.pt")
    (config.output_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )


def train_and_evaluate(config: TrainConfig) -> None:
    """Execute the full two-stage training, checkpointing, and test evaluation pipeline."""
    set_seed(config.seed)
    device = get_device()
    config.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Loading dataset from: {config.data_dir.resolve()}")

    dataloaders, class_names = create_dataloaders(config, device)
    print(f"Detected {len(class_names)} classes: {class_names}")

    model = build_model(num_classes=len(class_names), freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss()

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    # Stage 1: Train classifier head with frozen feature extractor
    if config.epochs_head > 0:
        print("\n--- Stage 1: Training Classifier Head (Backbone Frozen) ---")
        head_optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.lr_head,
            weight_decay=config.weight_decay,
        )
        head_scheduler = CosineAnnealingLR(head_optimizer, T_max=config.epochs_head)
        best_val_acc, best_weights = train_stage(
            model=model,
            dataloaders=dataloaders,
            criterion=criterion,
            optimizer=head_optimizer,
            scheduler=head_scheduler,
            device=device,
            epochs=config.epochs_head,
            stage_name="Head",
            best_val_acc=best_val_acc,
            best_weights=best_weights,
            history=history,
        )

    # Stage 2: Unfreeze backbone and fine-tune end-to-end with lower LR
    if config.epochs_finetune > 0:
        print("\n--- Stage 2: Fine-Tuning Full Network ---")
        model.load_state_dict(best_weights)
        unfreeze_backbone(model)
        ft_optimizer = AdamW(
            model.parameters(),
            lr=config.lr_finetune,
            weight_decay=config.weight_decay,
        )
        ft_scheduler = CosineAnnealingLR(ft_optimizer, T_max=config.epochs_finetune)
        best_val_acc, best_weights = train_stage(
            model=model,
            dataloaders=dataloaders,
            criterion=criterion,
            optimizer=ft_optimizer,
            scheduler=ft_scheduler,
            device=device,
            epochs=config.epochs_finetune,
            stage_name="FineTune",
            best_val_acc=best_val_acc,
            best_weights=best_weights,
            history=history,
        )

    print(f"\nBest Validation Accuracy: {best_val_acc:.4f} ({best_val_acc * 100:.2f}%)")
    save_artifacts(best_weights, class_names, best_val_acc, config)
    plot_training_history(history, config.output_dir / "training_history.png")

    # Reload best weights for final test evaluation
    model.load_state_dict(best_weights)
    evaluate_and_save_reports(
        model=model,
        test_loader=dataloaders["test"],
        class_names=class_names,
        device=device,
        output_dir=config.output_dir,
    )
    print(f"\nAll training artifacts saved to: {config.output_dir.resolve()}")


def parse_args() -> TrainConfig:
    """Parse command-line arguments into a TrainConfig instance."""
    parser = argparse.ArgumentParser(
        description="Train MobileNetV3-Small on PlantVillage ImageFolder splits."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/plantvillage_split"),
        help="Root directory containing train/, val/, and test/ folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models"),
        help="Directory where best_model.pt, class_names.json, and plots are saved.",
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-head", type=int, default=5)
    parser.add_argument("--epochs-finetune", type=int, default=12)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    return TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs_head=args.epochs_head,
        epochs_finetune=args.epochs_finetune,
        lr_head=args.lr_head,
        lr_finetune=args.lr_finetune,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    cfg = parse_args()
    train_and_evaluate(cfg)
