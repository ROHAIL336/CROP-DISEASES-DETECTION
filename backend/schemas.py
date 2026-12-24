"""Pydantic response schemas for the Crop & Leaf Disease Identifier API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., description="API service status ('ok' or 'degraded').")
    model_loaded: bool = Field(..., description="Whether trained PyTorch weights are loaded.")
    device: str = Field(..., description="Compute device used for inference.")
    num_classes: int = Field(..., description="Number of classes in the loaded model.")
    treatment_classes_count: int = Field(
        ..., description="Number of classes documented in treatment_info.json."
    )
    message: str = Field(..., description="Human-readable readiness status.")


class MedicationCard(BaseModel):
    name: str
    category: str
    image_url: str
    usage_tip: str


class TreatmentDetail(BaseModel):
    common_name: str
    crop: str
    is_healthy: bool
    severity: str
    pathogen_or_cause: str
    symptoms: List[str]
    medications: List[str] = Field(default_factory=list)
    medication_cards: List[MedicationCard] = Field(default_factory=list)
    treatment: List[str]
    prevention: List[str]


class DiseaseCatalogItem(TreatmentDetail):
    label: str


class DiseaseCatalogResponse(BaseModel):
    count: int
    diseases: List[DiseaseCatalogItem]


class TopPrediction(BaseModel):
    class_label: str
    display_name: str
    confidence: float


class PredictResponse(BaseModel):
    predicted_class: str
    display_name: str
    confidence: float
    is_confident: bool
    threshold: float
    warning_message: Optional[str] = None
    affected_percentage: float = Field(
        default=0.0, description="Estimated percentage of leaf area showing disease lesions."
    )
    lesion_count: int = Field(
        default=0, description="Number of contiguous diseased regions boxed on the leaf."
    )
    visual_pattern: str = Field(
        default="healthy_foliage",
        description="Dominant visual symptom pattern detected on the leaf.",
    )
    top_k: List[TopPrediction]
    remedy: TreatmentDetail
    isolated_leaf_image_base64: Optional[str] = Field(
        default=None,
        description="Data URI (data:image/png;base64,...) of the cropped, background-removed leaf passed to the model.",
    )
    gradcam_image_base64: Optional[str] = Field(
        default=None,
        description="Data URI (data:image/png;base64,...) of the Grad-CAM + lesion box overlay.",
    )
