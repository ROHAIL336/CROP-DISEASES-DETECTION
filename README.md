# Crop & Leaf Disease Identifier

An end-to-end computer vision web application that identifies **Tomato**, **Potato**, and **Corn (Maize)** leaf diseases from photos using **MobileNetV3-Small** transfer learning, explains each prediction with **Grad-CAM** visual heatmaps, enforces a **70% confidence guardrail**, and surfaces actionable remedies from an offline JSON database.

Includes both a **FastAPI REST Backend + Responsive HTML/CSS/JS Frontend** and a standalone **Streamlit UI**.

---

## Key Features

- **Lightweight Transfer Learning Backbone:** Two-stage fine-tuning of `MobileNetV3-Small` (~2.5M parameters) for fast CPU inference and straightforward export to ONNX / TFLite for offline mobile apps.
- **Full-Stack Architecture:**
  - **Backend (`backend/`):** FastAPI REST API exposing `/api/health`, `/api/diseases`, `/api/diseases/{class_label}`, and `/api/predict` (returning prediction metadata, treatment details, and a base64 PNG Grad-CAM overlay).
  - **Frontend (`frontend/`):** Responsive, zero-build SPA supporting drag-and-drop image upload, live webcam capture, adjustable confidence threshold & Grad-CAM opacity sliders, side-by-side image comparison, and a searchable Disease Encyclopedia.
  - **Streamlit Alternative (`app.py`):** Single-file Streamlit interface sharing the same `utils/` core.
- **Low-Confidence Guardrail (< 70%):** Flags blurry, poorly lit, or out-of-distribution (non-leaf) photos with a clear warning instead of forcing an unreliable diagnosis.
- **Grad-CAM Explainability:** Highlights the exact leaf lesions driving the model's decision side-by-side with the original image.
- **Offline Remedy Knowledge Base:** Maps predicted classes to structured symptoms, pathogen cause, treatment steps, and prevention tips in `data/treatment_info.json`.

---

## Project Structure

```text
crop-disease-identifier/
├── backend/
│   ├── __init__.py
│   ├── main.py                  # FastAPI server (/api/health, /api/diseases, /api/predict)
│   └── schemas.py               # Pydantic request/response models
├── frontend/
│   ├── index.html               # Responsive web UI (Diagnose + Disease Encyclopedia)
│   ├── styles.css               # Modern agritech styling & mobile layout
│   └── app.js                   # Upload/webcam client, Grad-CAM viewer & API integration
├── data/
│   └── treatment_info.json      # Disease metadata: symptoms, cause, treatment & prevention
├── models/                      # Saved weights (best_model.pt), class_names.json & eval plots
├── notebooks/
│   └── train_model.py           # Colab-ready end-to-end training & evaluation script
├── utils/
│   ├── __init__.py
│   ├── predict.py               # Preprocessing, inference, and 70% confidence guardrail
│   ├── gradcam.py               # Grad-CAM heatmap generation & RGB overlay
│   └── remedies.py              # Lookup helper for treatment_info.json
├── app.py                       # Alternative Streamlit UI
├── requirements.txt             # Minimal pinned dependencies
└── README.md
```

---

## Supported Classes (38 PlantVillage Leaf Classes)

| Crop | Classes |
| :--- | :--- |
| **Apple** | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| **Blueberry** | Healthy |
| **Cherry** | Powdery Mildew, Healthy |
| **Corn (Maize)** | Gray Leaf Spot (`Cercospora_leaf_spot`), Common Rust, Northern Leaf Blight, Healthy |
| **Grape** | Black Rot, Esca (Black Measles), Isariopsis Leaf Blight, Healthy |
| **Orange (Citrus)** | Huanglongbing (Citrus Greening) |
| **Peach** | Bacterial Spot, Healthy |
| **Bell Pepper** | Bacterial Spot, Healthy |
| **Potato** | Early Blight, Late Blight, Healthy |
| **Raspberry** | Healthy |
| **Soybean** | Healthy |
| **Squash** | Powdery Mildew |
| **Strawberry** | Leaf Scorch, Healthy |
| **Tomato** | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

---

## Step 1: Prepare the Dataset (`ImageFolder` Layout)

Organize your PlantVillage subset into `train/`, `val/`, and `test/` splits with matching class subdirectories:

```text
data/plantvillage_split/
├── train/
│   ├── Corn_(maize)___Common_rust_/
│   ├── Potato___Early_blight/
│   └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

A standard split ratio is **70% train / 15% val / 15% test**.

---

## Step 2: Train on Google Colab (Recommended)

1. Open a new **Google Colab** notebook and enable a GPU runtime (**Runtime → Change runtime type → T4 GPU**).
2. Upload or clone this repository into Colab and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Mount Google Drive (or download the PlantVillage subset to `/content/data/plantvillage_split`).
4. Run the end-to-end training & evaluation script:
   ```bash
   python notebooks/train_model.py \
     --data-dir /content/data/plantvillage_split \
     --output-dir models \
     --epochs-head 5 \
     --epochs-finetune 12 \
     --batch-size 32
   ```
5. Download the generated artifacts from `models/`:
   - `models/best_model.pt`
   - `models/class_names.json`
   - `models/confusion_matrix.png`
   - `models/classification_report.txt`
   - `models/training_history.png`

---

## Step 3: Run Locally

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Place `best_model.pt` and `class_names.json` inside `models/` (if missing, both the FastAPI server and Streamlit app stay online and display setup instructions).

### 2. Option A — FastAPI Backend + Web Frontend (Recommended)

Start the FastAPI backend (which also serves the `frontend/` SPA at `/` and interactive OpenAPI docs at `/docs`):

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- Web App: `http://127.0.0.1:8000`
- Swagger API Docs: `http://127.0.0.1:8000/docs`

*(Optional)* To run the frontend as a completely separate static server:

```bash
python -m http.server 3000 -d frontend
```

Then open `http://127.0.0.1:3000` and set **API Settings** in the top bar to `http://127.0.0.1:8000`.

### 3. Option B — Streamlit UI

```bash
streamlit run app.py
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend readiness, device, and model load status |
| `GET` | `/api/diseases` | Full disease & treatment catalog from `treatment_info.json` |
| `GET` | `/api/diseases/{class_label}` | Treatment details for a specific class label |
| `POST` | `/api/predict` | Multipart image upload (`file`, `threshold`, `alpha`, `include_gradcam`) returning prediction, warning, remedy, and base64 Grad-CAM PNG |

---

## Architecture & Sample Benchmark Template

1. **Stage 1 (Head Warmup):** Freeze `MobileNetV3-Small` convolutional features (`IMAGENET1K_V1`), replace `classifier[3]` with a `num_classes` linear head, and train with `AdamW` (`lr=1e-3`) + cosine annealing.
2. **Stage 2 (Fine-Tuning):** Unfreeze the full network and fine-tune end-to-end with `AdamW` (`lr=2e-4`) + cosine annealing, saving the checkpoint with highest validation accuracy.
3. **Evaluation:** After running `notebooks/train_model.py`, record your observed test metrics below from `models/classification_report.txt`:

| Metric | Expected Range (13-Class PlantVillage Subset) | Your Run |
| :--- | :--- | :--- |
| **Model Size (`best_model.pt`)** | ~6–10 MB | _Run training to populate_ |
| **Test Accuracy** | ~96% – 99% | _Run training to populate_ |
| **Macro F1-Score** | ~0.96 – 0.99 | _Run training to populate_ |
| **CPU Inference Latency** | ~25 – 60 ms / image | _Run training to populate_ |

---

## Exporting to ONNX (Optional Mobile Deployment)

Once `models/best_model.pt` is trained, you can export it for mobile/edge inference:

```python
import torch
from utils.predict import load_model_and_classes

model, _, _ = load_model_and_classes()
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model,
    dummy_input,
    "models/leaf_disease_mobilenetv3.onnx",
    input_names=["image"],
    output_names=["logits"],
    dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
    opset_version=17,
)
```
