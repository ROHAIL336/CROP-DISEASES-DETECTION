"""Utility package for leaf disease inference, Grad-CAM explainability, and remedies."""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "GradCAM",
    "LesionAnalysis",
    "ModelNotFoundError",
    "PredictionResult",
    "analyze_leaf_lesions",
    "format_class_label",
    "generate_disease_region_analysis",
    "generate_gradcam_overlay",
    "get_treatment_info",
    "get_universal_remedy",
    "get_vegetable_matched_remedy",
    "isolate_leaf_for_inference",
    "list_supported_classes",
    "load_model_and_classes",
    "load_treatment_db",
    "overlay_gradcam",
    "predict_image",
]


def __getattr__(name: str) -> Any:
    """Lazily expose package symbols so lightweight submodules import without torch."""
    if name in {
        "GradCAM",
        "LesionAnalysis",
        "analyze_leaf_lesions",
        "generate_disease_region_analysis",
        "generate_gradcam_overlay",
        "isolate_leaf_for_inference",
        "overlay_gradcam",
    }:
        from utils import gradcam

        return getattr(gradcam, name)
    if name in {
        "DEFAULT_CONFIDENCE_THRESHOLD",
        "ModelNotFoundError",
        "PredictionResult",
        "load_model_and_classes",
        "predict_image",
    }:
        from utils import predict

        return getattr(predict, name)
    if name in {
        "format_class_label",
        "get_treatment_info",
        "get_universal_remedy",
        "get_vegetable_matched_remedy",
        "list_supported_classes",
        "load_treatment_db",
    }:
        from utils import remedies

        return getattr(remedies, name)
    raise AttributeError(f"module 'utils' has no attribute {name!r}")
