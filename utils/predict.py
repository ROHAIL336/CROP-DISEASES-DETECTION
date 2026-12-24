"""Image preprocessing, model loading, TTA inference, and confidence guardrail."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models, transforms

from utils.gradcam import isolate_leaf_for_inference

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_CONFIDENCE_THRESHOLD = 0.70

DEFAULT_MODEL_PATH = Path("models/best_model.pt")
DEFAULT_CLASS_NAMES_PATH = Path("models/class_names.json")


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained model weights or class names file is missing."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference output with low-confidence guardrail metadata."""

    predicted_class: str
    class_index: int
    confidence: float
    is_confident: bool
    warning_message: Optional[str]
    top_k: List[Tuple[str, float]]


def get_inference_device() -> torch.device:
    """Return the best available PyTorch device for inference."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_mobilenet_v3_small(num_classes: int) -> nn.Module:
    """Construct MobileNetV3-Small architecture matching the training pipeline."""
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def get_eval_transform(img_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Build deterministic preprocessing pipeline for leaf inference."""
    return transforms.Compose(
        [
            transforms.Resize(int(img_size * 256 / 224)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_image(
    image: Image.Image,
    img_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Convert a PIL image to a normalized 4D batch tensor `(1, 3, H, W)`."""
    rgb_image = image.convert("RGB")
    tensor = get_eval_transform(img_size=img_size)(rgb_image)
    return tensor.unsqueeze(0)


def _build_tta_batch(image: Image.Image, img_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Create a 3-view batch (center, horizontal flip, resized full leaf) for robust TTA."""
    rgb = image.convert("RGB")
    eval_tf = get_eval_transform(img_size=img_size)
    full_resize_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    views = [
        eval_tf(rgb),
        eval_tf(ImageOps.mirror(rgb)),
        full_resize_tf(rgb),
    ]
    return torch.stack(views, dim=0)


def load_model_and_classes(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    class_names_path: Path | str = DEFAULT_CLASS_NAMES_PATH,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, List[str], torch.device]:
    """Load trained MobileNetV3-Small weights and ordered class names.

    Raises:
        ModelNotFoundError: If either `model_path` or `class_names_path` does not exist.
    """
    model_file = Path(model_path)
    classes_file = Path(class_names_path)

    missing = [str(p) for p in (model_file, classes_file) if not p.is_file()]
    if missing:
        raise ModelNotFoundError(
            "Missing trained model artifact(s): "
            + ", ".join(missing)
            + ". Run `notebooks/train_model.py` first to generate weights and class labels."
        )

    target_device = device or get_inference_device()
    class_names = json.loads(classes_file.read_text(encoding="utf-8"))
    if not isinstance(class_names, list) or not class_names:
        raise ValueError(f"Invalid or empty class names JSON at: {classes_file}")

    checkpoint = torch.load(model_file, map_location=target_device, weights_only=True)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )

    model = build_mobilenet_v3_small(num_classes=len(class_names))
    model.load_state_dict(state_dict)
    model.to(target_device)
    model.eval()

    return model, class_names, target_device


def predict_image(
    image: Image.Image,
    model: nn.Module,
    class_names: List[str],
    device: torch.device,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    top_k: int = 3,
    img_size: int = IMAGE_SIZE,
    isolate_leaf: bool = True,
) -> Tuple[PredictionResult, torch.Tensor]:
    """Run disease classification (with automatic leaf isolation + 3-view TTA).

    Returns:
        A tuple of `(PredictionResult, single_view_tensor)` so downstream Grad-CAM
        can compute spatial attributions cleanly.
    """
    target_image = isolate_leaf_for_inference(image) if isolate_leaf else image.convert("RGB")
    input_tensor = preprocess_image(target_image, img_size=img_size).to(device)
    tta_batch = _build_tta_batch(target_image, img_size=img_size).to(device)

    with torch.no_grad():
        logits = model(tta_batch)
        probs = F.softmax(logits, dim=1).mean(dim=0)

    k = min(top_k, len(class_names))
    top_probs, top_indices = torch.topk(probs, k=k)

    top_k_results = [
        (class_names[idx.item()], float(prob.item()))
        for prob, idx in zip(top_probs, top_indices)
    ]

    best_idx = int(top_indices[0].item())
    best_class = class_names[best_idx]
    best_conf = float(top_probs[0].item())
    is_confident = best_conf >= threshold

    warning_message = None
    if not is_confident:
        warning_message = (
            f"Model confidence ({best_conf * 100:.1f}%) is below the {threshold * 100:.0f}% exact-species threshold "
            "— this may be an outdoor background photo or a plant species outside the 38 trained classes. "
            "Showing the detected lesion regions, closest disease match, and broad-spectrum care & medication below."
        )

    result = PredictionResult(
        predicted_class=best_class,
        class_index=best_idx,
        confidence=best_conf,
        is_confident=is_confident,
        warning_message=warning_message,
        top_k=top_k_results,
    )
    return result, input_tensor
