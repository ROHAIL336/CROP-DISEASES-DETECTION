"""FastAPI backend for Crop & Leaf Disease Identification and Grad-CAM explainability."""

from __future__ import annotations

import base64
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.schemas import (
    DiseaseCatalogItem,
    DiseaseCatalogResponse,
    HealthResponse,
    PredictResponse,
    TopPrediction,
    TreatmentDetail,
)
from utils.gradcam import (
    generate_disease_region_analysis,
    isolate_leaf_for_inference,
    validate_leaf_image,
)
from utils.predict import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    ModelNotFoundError,
    load_model_and_classes,
    predict_image,
)
from utils.remedies import (
    format_class_label,
    get_treatment_info,
    get_universal_remedy,
    get_vegetable_matched_remedy,
    list_supported_classes,
    load_treatment_db,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "best_model.pt"))
CLASS_NAMES_PATH = Path(
    os.getenv("CLASS_NAMES_PATH", PROJECT_ROOT / "models" / "class_names.json")
)
TREATMENT_DB_PATH = Path(
    os.getenv("TREATMENT_DB_PATH", PROJECT_ROOT / "data" / "treatment_info.json")
)
FRONTEND_DIR = PROJECT_ROOT / "frontend"

MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB upload guard


class AppState:
    """In-memory runtime state shared across FastAPI requests."""

    def __init__(self) -> None:
        self.model: Optional[torch.nn.Module] = None
        self.class_names: List[str] = []
        self.device: torch.device = torch.device("cpu")
        self.model_error: Optional[str] = None
        self.treatment_db: Dict[str, Dict[str, Any]] = {}


state = AppState()


def _encode_pil_to_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as a PNG base64 data URI for direct frontend rendering."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load treatment database and PyTorch model weights on startup."""
    state.treatment_db = load_treatment_db(TREATMENT_DB_PATH)
    try:
        model, class_names, device = load_model_and_classes(
            model_path=MODEL_PATH,
            class_names_path=CLASS_NAMES_PATH,
        )
        state.model = model
        state.class_names = class_names
        state.device = device
        state.model_error = None
    except ModelNotFoundError as exc:
        state.model = None
        state.class_names = []
        state.model_error = str(exc)
    yield
    state.model = None


app = FastAPI(
    title="Crop & Leaf Disease Identifier API",
    description=(
        "REST API serving MobileNetV3-Small leaf disease predictions, "
        "70% low-confidence guardrails, Grad-CAM visual explanations, and treatment guides."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in cors_origins if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Report backend readiness, device info, and whether trained weights are loaded."""
    if state.model is not None:
        return HealthResponse(
            status="ok",
            model_loaded=True,
            device=str(state.device),
            num_classes=len(state.class_names),
            treatment_classes_count=len(state.treatment_db),
            message="Model loaded and ready for inference.",
        )

    return HealthResponse(
        status="degraded",
        model_loaded=False,
        device=str(state.device),
        num_classes=0,
        treatment_classes_count=len(state.treatment_db),
        message=state.model_error
        or "Model weights not loaded. Train with `notebooks/train_model.py` first.",
    )


@app.get("/api/diseases", response_model=DiseaseCatalogResponse, tags=["Remedies"])
def get_all_diseases() -> DiseaseCatalogResponse:
    """List all crops, diseases, symptoms, treatments, and prevention tips."""
    items = [DiseaseCatalogItem(**entry) for entry in list_supported_classes(TREATMENT_DB_PATH)]
    return DiseaseCatalogResponse(count=len(items), diseases=items)


@app.get("/api/diseases/{class_label}", response_model=TreatmentDetail, tags=["Remedies"])
def get_disease_detail(class_label: str) -> TreatmentDetail:
    """Fetch treatment metadata for a single PlantVillage class label."""
    info = get_treatment_info(class_label, db=state.treatment_db)
    return TreatmentDetail(**info)


@app.post("/api/predict", response_model=PredictResponse, tags=["Inference"])
async def predict_leaf_disease(
    file: UploadFile = File(..., description="Leaf photo (JPG, PNG, or WEBP)."),
    threshold: float = Form(default=DEFAULT_CONFIDENCE_THRESHOLD, ge=0.1, le=0.99),
    alpha: float = Form(default=0.45, ge=0.0, le=1.0),
    include_gradcam: bool = Form(default=True),
    vegetable: str = Form(
        default="auto",
        description="Optional vegetable hint ('auto' or a specific vegetable name like 'Cucumber', 'Potato', 'Tomato', 'Okra').",
    ),
) -> PredictResponse:
    """Classify a leaf image, check confidence threshold, and generate a Grad-CAM overlay."""
    if state.model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_not_loaded",
                "message": (
                    state.model_error
                    or "Trained model weights are missing. Run `python notebooks/train_model.py` "
                    "to generate `models/best_model.pt` and `models/class_names.json`, then restart the API."
                ),
            },
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB size limit.",
        )

    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    is_leaf, leaf_msg = validate_leaf_image(image)
    if not is_leaf:
        raise HTTPException(status_code=422, detail=leaf_msg)

    # Automatically remove background and crop tightly around ONLY the leaf before inference
    isolated_leaf = isolate_leaf_for_inference(image)
    isolated_leaf_data_uri = _encode_pil_to_data_uri(isolated_leaf)

    result, input_tensor = predict_image(
        image=isolated_leaf,
        model=state.model,
        class_names=state.class_names,
        device=state.device,
        threshold=threshold,
        isolate_leaf=False,
    )

    preliminary_remedy = get_treatment_info(result.predicted_class, db=state.treatment_db)
    selected_veg = (vegetable or "auto").strip()
    use_specific_veg = bool(selected_veg) and selected_veg.lower() != "auto"

    lesion_analysis = generate_disease_region_analysis(
        model=state.model,
        input_tensor=input_tensor,
        original_image=isolated_leaf,
        target_class_idx=result.class_index,
        is_healthy_prediction=(
            result.is_confident
            and bool(preliminary_remedy.get("is_healthy"))
            and not use_specific_veg
        ),
        alpha=alpha,
    )

    gradcam_data_uri: Optional[str] = (
        _encode_pil_to_data_uri(lesion_analysis.overlay_image) if include_gradcam else None
    )

    if use_specific_veg:
        remedy_dict = get_vegetable_matched_remedy(
            selected_vegetable=selected_veg,
            closest_class_label=result.predicted_class,
            visual_pattern=lesion_analysis.visual_pattern,
            affected_percentage=lesion_analysis.affected_percentage,
            confidence=result.confidence,
            is_confident=result.is_confident,
            db=state.treatment_db,
        )
    elif result.is_confident:
        remedy_dict = preliminary_remedy
    else:
        remedy_dict = get_universal_remedy(
            closest_class_label=result.predicted_class,
            visual_pattern=lesion_analysis.visual_pattern,
            affected_percentage=lesion_analysis.affected_percentage,
            confidence=result.confidence,
            db=state.treatment_db,
        )

    remedy = TreatmentDetail(**remedy_dict)

    top_k_items = [
        TopPrediction(
            class_label=label,
            display_name=get_treatment_info(label, db=state.treatment_db).get(
                "common_name", format_class_label(label)
            ),
            confidence=prob,
        )
        for label, prob in result.top_k
    ]

    return PredictResponse(
        predicted_class=result.predicted_class,
        display_name=remedy.common_name,
        confidence=result.confidence,
        is_confident=result.is_confident,
        threshold=threshold,
        warning_message=result.warning_message,
        affected_percentage=lesion_analysis.affected_percentage,
        lesion_count=lesion_analysis.lesion_count,
        visual_pattern=lesion_analysis.visual_pattern,
        top_k=top_k_items,
        remedy=remedy,
        isolated_leaf_image_base64=isolated_leaf_data_uri,
        gradcam_image_base64=gradcam_data_uri,
    )


# Serve the frontend SPA directly when static assets exist alongside the backend
if FRONTEND_DIR.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend",
    )
