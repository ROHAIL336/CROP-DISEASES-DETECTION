"""Streamlit web application for Crop & Leaf Disease Identification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import streamlit as st
from PIL import Image, ImageOps

from utils.gradcam import (
    LesionAnalysis,
    generate_disease_region_analysis,
    isolate_leaf_for_inference,
)
from utils.predict import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    ModelNotFoundError,
    PredictionResult,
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

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pt"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
TREATMENT_DB_PATH = PROJECT_ROOT / "data" / "treatment_info.json"


@st.cache_resource(show_spinner="Loading MobileNetV3-Small disease classifier...")
def get_loaded_model():
    """Load and cache the PyTorch model, class names, and inference device."""
    return load_model_and_classes(
        model_path=MODEL_PATH,
        class_names_path=CLASS_NAMES_PATH,
    )


@st.cache_data(show_spinner=False)
def get_treatment_database() -> Dict[str, Dict[str, Any]]:
    """Load and cache the local treatment knowledge base."""
    return load_treatment_db(TREATMENT_DB_PATH)


def render_missing_model_notice(error_detail: str) -> None:
    """Display an actionable setup guide when trained weights are not yet present."""
    st.error("Trained model files were not found in `models/`.")
    st.markdown(
        f"""
        **Details:** `{error_detail}`

        To enable live leaf diagnosis and Grad-CAM heatmaps, train the model first and place the outputs in `models/`:
        1. Prepare your PlantVillage subset (`train/`, `val/`, `test/` folders).
        2. Run the training script locally or on Google Colab:
           ```bash
           python notebooks/train_model.py --data-dir data/plantvillage_split --output-dir models
           ```
        3. Verify that both `models/best_model.pt` and `models/class_names.json` exist, then refresh this page.
        """
    )

    with st.expander("Preview Supported Crops & Diseases in Local Remedy Database"):
        entries = list_supported_classes(TREATMENT_DB_PATH)
        for item in entries:
            status = "Healthy" if item.get("is_healthy") else f"Severity: {item.get('severity', 'Unknown')}"
            st.markdown(f"- **{item['common_name']}** (`{item['label']}`) — {status}")


VEGETABLE_OPTIONS = [
    "Auto-Detect (All Leaves)",
    "Tomato",
    "Potato",
    "Bell Pepper",
    "Chili Pepper",
    "Cucumber",
    "Cabbage & Cauliflower",
    "Eggplant (Brinjal)",
    "Okra",
    "Onion & Garlic",
    "Spinach & Beetroot",
    "Carrot",
    "Beans & Peas",
    "Lettuce",
    "Radish & Turnip",
    "Squash",
    "Gourds & Pumpkin",
    "Corn (Maize)",
]


def render_sidebar() -> tuple[str, float, float]:
    """Render sidebar controls and photography tips; return `(vegetable, threshold, alpha)`."""
    with st.sidebar:
        st.header("Model & Display Settings")
        selected_vegetable = st.selectbox(
            "Vegetable / Leaf Type",
            options=VEGETABLE_OPTIONS,
            index=0,
            help="Keep Auto-Detect or pick a specific vegetable for tailored disease & medicine matching.",
        )
        confidence_threshold = st.slider(
            "Confidence Guardrail Threshold",
            min_value=0.50,
            max_value=0.95,
            value=DEFAULT_CONFIDENCE_THRESHOLD,
            step=0.05,
            format="%.2f",
            help="Predictions below this probability trigger an uncertainty warning instead of a forced diagnosis.",
        )
        overlay_alpha = st.slider(
            "Grad-CAM Heatmap Opacity",
            min_value=0.15,
            max_value=0.80,
            value=0.45,
            step=0.05,
            help="Controls how strongly the affected-region heatmap blends over the original leaf photo.",
        )

        st.divider()
        st.subheader("Supported Crops (38 Classes)")
        st.markdown("- **Apple** (Scab, Black Rot, Cedar Apple Rust, Healthy)")
        st.markdown("- **Cherry, Grape, Peach, Orange** (Powdery Mildew, Black Rot, Esca, HLB, Bacterial Spot)")
        st.markdown("- **Corn / Maize** (Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy)")
        st.markdown("- **Potato & Bell Pepper** (Early/Late Blight, Bacterial Spot, Healthy)")
        st.markdown("- **Tomato** (10 classes incl. Blights, Leaf Mold, Septoria, Spider Mites, Viruses)")
        st.markdown("- **Squash, Strawberry, Blueberry, Raspberry, Soybean**")

        st.divider()
        st.subheader("Photo Tips for Best Accuracy")
        st.markdown(
            """
            - Capture a **single leaf** filling most of the frame.
            - Use **bright, even natural light** without harsh shadows.
            - Ensure the lesion area is **sharp and in focus**.
            """
        )

    return selected_vegetable, confidence_threshold, overlay_alpha


def render_treatment_card(remedy: Dict[str, Any], expanded: bool = True) -> None:
    """Render the expandable medication, symptoms, treatment, and prevention card."""
    title = f"Treatment, Prevention & Medicine Guide — {remedy['common_name']}"
    with st.expander(title, expanded=expanded):
        meta_col1, meta_col2, meta_col3 = st.columns(3)
        meta_col1.metric("Crop", remedy.get("crop", "Unknown"))
        meta_col2.metric("Severity", remedy.get("severity", "Unknown"))
        meta_col3.metric(
            "Status",
            "Healthy" if remedy.get("is_healthy") else "Disease Detected",
        )

        st.markdown(f"**Pathogen / Cause:** {remedy.get('pathogen_or_cause', 'N/A')}")

        st.markdown("#### 💊 Required Medicines & Spray Products")
        med_cards = remedy.get("medication_cards", [])
        if med_cards:
            cols = st.columns(min(len(med_cards), 3))
            for idx, card in enumerate(med_cards):
                col = cols[idx % len(cols)]
                with col:
                    rel_path = card.get("image_url", "").lstrip("./")
                    img_path = PROJECT_ROOT / "frontend" / rel_path
                    if img_path.is_file():
                        st.image(str(img_path), use_container_width=True)
                    st.caption(f"**{card.get('category', 'Treatment')}**")
                    st.markdown(f"**{card.get('name', '')}**")
                    if card.get("usage_tip"):
                        st.caption(card["usage_tip"])
        else:
            for med in remedy.get("medications", []):
                st.markdown(f"- {med}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Visual Symptoms")
            for symptom in remedy.get("symptoms", []):
                st.markdown(f"- {symptom}")

            st.markdown("#### How to Prevent")
            for tip in remedy.get("prevention", []):
                st.markdown(f"- {tip}")

        with col_b:
            st.markdown("#### How to Treat")
            for step in remedy.get("treatment", []):
                st.markdown(f"- {step}")


def render_prediction_results(
    result: PredictionResult,
    remedy: Dict[str, Any],
    original_image: Image.Image,
    isolated_leaf: Image.Image,
    lesion_analysis: LesionAnalysis,
) -> None:
    """Display original, isolated leaf, lesion boxes, and Pakistan farmer remedies."""
    img_col1, img_col2, img_col3 = st.columns(3)
    with img_col1:
        st.subheader("1. Your Photo")
        st.image(original_image, use_container_width=True)
    with img_col2:
        st.subheader("2. Leaf Only (No Background)")
        st.image(
            isolated_leaf,
            caption="Auto-cropped leaf passed to the AI model.",
            use_container_width=True,
        )
    with img_col3:
        st.subheader("3. Diseased Spots Found")
        st.image(
            lesion_analysis.overlay_image,
            caption=(
                f"Detected {lesion_analysis.lesion_count} diseased area(s) "
                f"(~{lesion_analysis.affected_percentage:.1f}% leaf area)."
            ),
            use_container_width=True,
        )

    st.divider()
    st.subheader("Diagnostic Summary")

    display_name = remedy.get("common_name") or format_class_label(result.predicted_class)
    if not result.is_confident:
        st.warning(result.warning_message or "Low prediction confidence.")
    elif remedy.get("is_healthy"):
        st.success(f"**Prediction:** {display_name} ({result.confidence * 100:.1f}% confidence)")
    else:
        st.info(f"**Prediction:** {display_name} ({result.confidence * 100:.1f}% confidence)")

    st.progress(
        result.confidence,
        text=f"Confidence Score: {result.confidence * 100:.1f}% | Affected Leaf Area: {lesion_analysis.affected_percentage:.1f}%",
    )

    with st.expander("Top-3 Model Predictions"):
        for label, prob in result.top_k:
            st.write(f"- **{format_class_label(label)}** (`{label}`): `{prob * 100:.2f}%`")

    render_treatment_card(remedy=remedy, expanded=True)


def main() -> None:
    st.set_page_config(
        page_title="Crop & Leaf Disease Identifier",
        page_icon="🌿",
        layout="wide",
    )

    st.title("🌿 Crop & Leaf Disease Identifier")
    st.caption(
        "Lightweight MobileNetV3-Small vision classifier with Grad-CAM explainability "
        "and offline treatment recommendations."
    )

    selected_vegetable, confidence_threshold, overlay_alpha = render_sidebar()

    try:
        model, class_names, device = get_loaded_model()
    except ModelNotFoundError as exc:
        render_missing_model_notice(str(exc))
        return
    except Exception as exc:
        st.error(f"Failed to load model artifacts: {exc}")
        return

    treatment_db = get_treatment_database()

    upload_tab, camera_tab = st.tabs(["Upload Leaf Image", "Take Photo with Camera"])
    uploaded_file = None
    camera_file = None

    with upload_tab:
        uploaded_file = st.file_uploader(
            "Choose a leaf image (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

    with camera_tab:
        camera_file = st.camera_input("Capture a close-up photo of the affected leaf")

    active_file = camera_file if camera_file is not None else uploaded_file
    if active_file is None:
        st.info("Upload a leaf photo or capture one with your camera to begin diagnosis.")
        return

    try:
        image = ImageOps.exif_transpose(Image.open(active_file)).convert("RGB")
    except Exception as exc:
        st.error(f"Unable to read the provided image file: {exc}")
        return

    use_specific_veg = selected_vegetable != "Auto-Detect (All Leaves)"

    with st.spinner("Removing background, cropping leaf, and checking diseases..."):
        isolated_leaf = isolate_leaf_for_inference(image)
        result, input_tensor = predict_image(
            image=isolated_leaf,
            model=model,
            class_names=class_names,
            device=device,
            threshold=confidence_threshold,
            isolate_leaf=False,
        )
        preliminary_remedy = get_treatment_info(result.predicted_class, db=treatment_db)
        lesion_analysis = generate_disease_region_analysis(
            model=model,
            input_tensor=input_tensor,
            original_image=isolated_leaf,
            target_class_idx=result.class_index,
            is_healthy_prediction=(
                result.is_confident
                and bool(preliminary_remedy.get("is_healthy"))
                and not use_specific_veg
            ),
            alpha=overlay_alpha,
        )
        if use_specific_veg:
            remedy = get_vegetable_matched_remedy(
                selected_vegetable=selected_vegetable,
                closest_class_label=result.predicted_class,
                visual_pattern=lesion_analysis.visual_pattern,
                affected_percentage=lesion_analysis.affected_percentage,
                confidence=result.confidence,
                is_confident=result.is_confident,
                db=treatment_db,
            )
        elif result.is_confident:
            remedy = preliminary_remedy
        else:
            remedy = get_universal_remedy(
                closest_class_label=result.predicted_class,
                visual_pattern=lesion_analysis.visual_pattern,
                affected_percentage=lesion_analysis.affected_percentage,
                confidence=result.confidence,
                db=treatment_db,
            )

    render_prediction_results(
        result=result,
        remedy=remedy,
        original_image=image,
        isolated_leaf=isolated_leaf,
        lesion_analysis=lesion_analysis,
    )


if __name__ == "__main__":
    main()
