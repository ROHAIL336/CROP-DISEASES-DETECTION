"""Helper utilities to load and query disease remedies and medications."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_TREATMENT_PATH = Path("data/treatment_info.json")
DEFAULT_VEGETABLE_PATH = Path("data/vegetable_diseases.json")

UNIVERSAL_SYMPTOM_PROFILES: Dict[str, Dict[str, Any]] = {
    "necrotic_blight": {
        "common_name": "Leaf Spot / Fungal Blight (Visual Symptom Match)",
        "crop": "General Leaf / Broad-Spectrum",
        "is_healthy": False,
        "severity": "Moderate to High",
        "pathogen_or_cause": "Fungal or Bacterial Leaf Spot / Blight (e.g., Alternaria, Cercospora, Septoria, or Xanthomonas)",
        "symptoms": [
            "Dark brown, black, or water-soaked necrotic spots and blighted patches detected on the leaf blade.",
            "Lesions may show yellow chlorotic halos or concentric target-like rings.",
        ],
        "medications": [
            "Dithane M-45 / Mancozeb 80% WP (Corteva Pakistan, 50 g per 20L tank) — spray every 7–10 days",
            "Kavach / Chlorothalonil (Syngenta Pakistan, 40 g per 20L tank) — protective barrier spray",
            "Kocide 3000 / Copper Oxychloride (45–50 g per 20L tank) — covers fungal & bacterial spots (organic)",
            "Amistar Top (Azoxystrobin + Difenoconazole, Syngenta Pakistan, 20 mL per 20L tank) — systemic control",
        ],
        "treatment": [
            "Prune and bag heavily spotted leaves immediately using sanitized shears (do not compost diseased foliage).",
            "Apply a protective fungicide or copper bactericide thoroughly to both upper and lower leaf surfaces.",
            "Stop overhead watering immediately to prevent water-splash spore dispersal.",
        ],
        "prevention": [
            "Water only at the soil/root zone early in the morning so leaves dry rapidly.",
            "Space plants and prune lower shoots for strong air circulation.",
            "Apply clean mulch under plants and rotate susceptible crops each season.",
        ],
    },
    "rust_pustules": {
        "common_name": "Leaf Rust (Visual Symptom Match)",
        "crop": "General Leaf / Broad-Spectrum",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen_or_cause": "Rust Fungus (Puccinia / Gymnosporangium / Phakopsora spp.)",
        "symptoms": [
            "Orange, cinnamon-brown, or rusty-red spots and raised pustules detected on the leaf surface.",
            "Surrounding tissue may turn yellow and dry out prematurely.",
        ],
        "medications": [
            "Tilt (Propiconazole, Syngenta Pakistan, 20 mL per 20L tank) — systemic rust control",
            "Folicur / Nativo (Bayer Pakistan, 15–20 mL per 20L tank) — stops rust pustules",
            "Thiovit Jet / Kumulus DF (Sulfur 80%, 40 g per 20L tank) or Neem Oil — organic option",
        ],
        "treatment": [
            "Remove severely rusted leaves early and dispose of them away from the garden.",
            "Spray a rust-targeted systemic fungicide (triazole or strobilurin) at 7–14 day intervals.",
            "Avoid working among wet plants to reduce spore transfer.",
        ],
        "prevention": [
            "Select rust-resistant varieties and avoid overhead evening irrigation.",
            "Clear plant debris and alternate hosts at the end of the growing season.",
            "Maintain balanced nitrogen/potassium nutrition without excess soft growth.",
        ],
    },
    "powdery_mildew": {
        "common_name": "Powdery Mildew (Visual Symptom Match)",
        "crop": "General Leaf / Broad-Spectrum",
        "is_healthy": False,
        "severity": "Moderate",
        "pathogen_or_cause": "Powdery Mildew Fungus (Erysiphales)",
        "symptoms": [
            "Pale whitish-gray powdery patches detected across the leaf surface.",
            "Leaves may curl slightly or turn yellow beneath older mildew colonies.",
        ],
        "medications": [
            "Thiovit Jet / Kumulus DF (Sulfur 80%, Syngenta/BASF, 40 g per 20L tank) — spray in cool morning",
            "Neem Oil or Potassium Bicarbonate (60–80 mL per 20L tank) — organic contact spray",
            "Score / Amistar Top (Syngenta Pakistan, 20 mL per 20L tank) — for severe white mildew",
        ],
        "treatment": [
            "Coat both sides of affected leaves with potassium bicarbonate, sulfur, or neem oil every 7 days.",
            "Prune shaded, overcrowded interior shoots to improve sunlight penetration.",
            "Avoid heavy nitrogen feeding during active outbreaks.",
        ],
        "prevention": [
            "Plant in full sun with wide spacing and strong airflow.",
            "Choose powdery-mildew-resistant cultivars whenever available.",
            "Avoid fluctuating drought stress followed by high humidity.",
        ],
    },
    "chlorosis_viral": {
        "common_name": "Yellowing / Viral Mosaic or Nutrient Chlorosis (Visual Match)",
        "crop": "General Leaf / Broad-Spectrum",
        "is_healthy": False,
        "severity": "Moderate to High",
        "pathogen_or_cause": "Sucking-Insect Vector / Mosaic Virus, Early Chlorosis, or Micronutrient Deficiency",
        "symptoms": [
            "Widespread yellowing, mottling, or interveinal chlorosis detected across the leaf blade.",
            "May indicate viral infection (whitefly/aphid-borne), spider mite feeding, or iron/magnesium deficiency.",
        ],
        "medications": [
            "Neem Oil or Insecticidal Soap (80 mL per 20L tank) — controls whiteflies, aphids & mites",
            "Confidor (Imidacloprid, Bayer, 20 mL) or Actara (Thiamethoxam, Syngenta, 10 g per 20L tank) — vector control",
            "Zinc Sulfate + Chelated Iron Foliar Spray — corrects yellow leaf nutrient deficiency",
            "No chemical cures viral mosaic/curl — pull & bury severely curled plants to protect healthy crop",
        ],
        "treatment": [
            "Inspect leaf undersides for whiteflies, aphids, or spider mites and treat pests immediately.",
            "If pests are absent and yellowing is uniform between veins, test soil pH and apply chelated micronutrients.",
            "If mosaic mottling or severe upward leaf curl is confirmed, remove infected plants to protect neighbors.",
        ],
        "prevention": [
            "Use yellow sticky traps, reflective mulch, or insect netting to block sap-feeding vectors.",
            "Sanitize pruning tools with 10% bleach or 70% alcohol between plants.",
            "Plant virus-resistant varieties and maintain balanced soil pH and fertilization.",
        ],
    },
    "healthy_foliage": {
        "common_name": "Healthy Leaf / No Major Lesions Detected",
        "crop": "General Leaf",
        "is_healthy": True,
        "severity": "None",
        "pathogen_or_cause": "No significant disease lesions detected",
        "symptoms": [
            "Leaf surface shows predominantly healthy green chlorophyll with minimal or no necrotic spotting.",
        ],
        "medications": [
            "No medicine needed (کوئی دوائی ضروری نہیں).",
        ],
        "treatment": [
            "No disease treatment needed at this time.",
            "Continue routine weekly leaf inspections on both upper and lower surfaces.",
        ],
        "prevention": [
            "Water at the base of the plant in the morning and keep good airflow around foliage.",
            "Maintain balanced fertilization and remove dead lower leaves touching the soil.",
        ],
    },
}


def _normalize_label(label: str) -> str:
    """Normalize class labels for resilient matching across slight naming variations."""
    return re.sub(r"[\s_]+", "_", label.strip().lower())


def format_class_label(class_label: str) -> str:
    """Convert raw PlantVillage label (e.g. `Tomato___Early_blight`) into readable text."""
    if "___" in class_label:
        crop, disease = class_label.split("___", maxsplit=1)
        crop_clean = crop.replace("_", " ").strip()
        disease_clean = disease.replace("_", " ").strip().title()
        return f"{crop_clean} — {disease_clean}"
    return class_label.replace("_", " ").strip().title()


def _infer_visual_pattern(label: str, entry: Dict[str, Any]) -> str:
    """Infer a symptom pattern key for entries that omit an explicit visual_pattern."""
    if "visual_pattern" in entry:
        return str(entry["visual_pattern"])
    if entry.get("is_healthy"):
        return "healthy_foliage"
    text = f"{label} {entry.get('common_name', '')}".lower()
    if "rust" in text:
        return "rust_pustules"
    if "powdery" in text or "leaf_mold" in text:
        return "powdery_mildew"
    if "virus" in text or "yellow" in text or "mosaic" in text or "mite" in text or "greening" in text:
        return "chlorosis_viral"
    return "necrotic_blight"


PRODUCT_IMAGE_RULES: List[tuple[tuple[str, ...], str, str, str]] = [
    (("ridomil", "metalaxyl"), "Ridomil Gold (Syngenta)", "ridomil_gold.jpg", "Mix 50 g per 20L tank (ٹینکی) for fast blight / downy mildew control."),
    (("curzate", "acrobat", "cymoxanil"), "Curzate M8 / Acrobat MZ", "curzate_acrobat.jpg", "Mix 50 g per 20L tank (ٹینکی) and spray both leaf surfaces."),
    (("revus", "mandipropamid"), "Revus (Syngenta)", "revus.jpg", "Mix 20 mL per 20L tank (ٹینکی) — strong rainfast oomycete control."),
    (("amistar", "azoxystrobin"), "Amistar Top (Syngenta)", "amistar_top.jpg", "Mix 20 mL per 20L tank (ٹینکی); alternate with contact sprays."),
    (("score", "difenoconazole"), "Score (Syngenta)", "score.jpg", "Mix 10–15 mL per 20L tank (ٹینکی) for scab, mildew & spots."),
    (("tilt", "propiconazole"), "Tilt (Syngenta)", "tilt.jpg", "Mix 20 mL per 20L tank (ٹینکی) for rust and leaf blight."),
    (("nativo", "folicur", "tebuconazole"), "Nativo / Folicur (Bayer)", "folicur_nativo.jpg", "Mix 15–20 g per 20L tank (ٹینکی) to stop active leaf spots."),
    (("topsin", "thiophanate"), "Topsin-M (UPL / Arysta)", "topsin_m.jpg", "Mix 20–25 g per 20L tank (ٹینکی) or use as pruning wound paste."),
    (("antracol", "propineb"), "Antracol (Bayer)", "antracol.jpg", "Mix 50 g per 20L tank (ٹینکی) + zinc leaf protection."),
    (("dithane", "mancozeb"), "Dithane M-45 (Corteva)", "dithane_m45.jpg", "Mix 50 g per 20L tank (ٹینکی) every 7–10 days as barrier spray."),
    (("kavach", "chlorothalonil"), "Kavach (Syngenta)", "kavach.jpg", "Mix 40 g per 20L tank (ٹینکی) to protect healthy upper leaves."),
    (("captan",), "Captan 50% WP", "captan.jpg", "Mix 40–50 g per 20L tank (ٹینکی) during wet spring weather."),
    (("kasumin", "kasugamycin", "oxytetracycline", "streptomycin"), "Kasumin Bactericide", "kasumin.jpg", "Mix 30–40 mL per 20L tank (ٹینکی) for bacterial spot control."),
    (("kocide", "copper", "blitox", "cuprofix", "bordeaux"), "Kocide / Copper Spray", "kocide_copper.jpg", "Mix 40–50 g per 20L tank (ٹینکی) every 7 days in damp weather."),
    (("thiovit", "kumulus", "sulfur", "bicarbonate", "milstop"), "Thiovit Jet / Sulfur 80%", "thiovit_jet.jpg", "Mix 40 g per 20L tank (ٹینکی); spray in cool morning below 32 °C."),
    (("oberon", "spiromesifen"), "Oberon Miticide (Bayer)", "oberon.jpg", "Mix 20–25 mL per 20L tank (ٹینکی) and spray leaf undersides for mites."),
    (("vertimec", "abamectin"), "Vertimec Miticide (Syngenta)", "vertimec.jpg", "Mix 15–20 mL per 20L tank (ٹینکی) and coat underside of leaves."),
    (("confidor", "imidacloprid"), "Confidor (Bayer)", "confidor.jpg", "Mix 20 mL per 20L tank (ٹینکی) to kill whitefly/aphid carriers."),
    (("actara", "thiamethoxam"), "Actara (Syngenta)", "actara.jpg", "Mix 8–10 g per 20L tank (ٹینکی) against whitefly & psyllid vectors."),
    (("mospilan", "ulala", "radiant", "movento", "karate", "acetamiprid", "flonicamid", "spinetoram"), "Mospilan / Radiant Vector Spray", "mospilan_radiant.jpg", "Spray new shoots & leaf undersides to stop thrips & whiteflies."),
    (("neem", "soap", "bacillus", "serenade", "horticultural", "skim milk", "trichoderma"), "Neem Oil Bio-Spray", "neem_bio.jpg", "Mix 80 mL per 20L tank (ٹینکی); safe organic spray in morning/dusk."),
    (("zinc", "iron", "boron", "urea", "micronutrient"), "Zinc + Micronutrient Care", "zinc_micronutrient.jpg", "Foliar feed to correct yellow leaf nutrient deficiency."),
    (("dettol", "bleach", "tsp", "sanitizer"), "Tool & Hand Sanitizer", "dettol_bleach.jpg", "Dip pruning knife/shears between cuts so virus does not spread."),
    (("no cure", "no spray", "no chemical", "no medicine"), "Virus Removal & Care", "hygiene_care.jpg", "Pull & bury virus-affected plants early to protect healthy crops."),
]


def resolve_medication_cards(
    medications: List[str],
    is_healthy: bool = False,
) -> List[Dict[str, str]]:
    """Map each medication recommendation to its own unique product image and tank tip."""
    if is_healthy:
        return [
            {
                "name": medications[0] if medications else "No medicine needed (کوئی دوائی ضروری نہیں)",
                "category": "Healthy Crop Care",
                "image_url": "./assets/medicines/hygiene_care.jpg",
                "usage_tip": "No spray needed — keep checking leaves once a week and water at the base.",
            }
        ]

    cards: List[Dict[str, str]] = []
    used_images: set[str] = set()
    for raw in medications:
        text = raw.lower()
        matches = [
            (cat, img, tip)
            for keywords, cat, img, tip in PRODUCT_IMAGE_RULES
            if any(kw in text for kw in keywords)
        ]

        if matches:
            chosen = next((m for m in matches if m[1] not in used_images), matches[0])
            category, image_file, tip = chosen
        else:
            category = "Contact Fungicide"
            image_file = "dithane_m45.jpg"
            tip = "Mix ~40–50 g per 20L tank (ٹینکی) and coat both leaf surfaces."

        used_images.add(image_file)
        cards.append(
            {
                "name": raw,
                "category": category,
                "image_url": f"./assets/medicines/{image_file}",
                "usage_tip": tip,
            }
        )
    return cards


def _ensure_medications(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Guarantee `medications` and `medication_cards` are always populated."""
    enriched = dict(entry)
    if "medications" not in enriched or not isinstance(enriched["medications"], list):
        enriched["medications"] = (
            ["No medication required."]
            if enriched.get("is_healthy")
            else list(enriched.get("treatment", []))[:2]
            or ["Consult a local agricultural extension office for labeled fungicides/bactericides."]
        )
    enriched["medication_cards"] = resolve_medication_cards(
        enriched["medications"],
        is_healthy=bool(enriched.get("is_healthy")),
    )
    return enriched


def load_treatment_db(
    json_path: Path | str = DEFAULT_TREATMENT_PATH,
    vegetable_json_path: Optional[Path | str] = None,
    include_vegetables: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Load the core PlantVillage treatment JSON and optional vegetable diseases JSON."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Treatment database not found at: {path.resolve()}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")

    merged: Dict[str, Dict[str, Any]] = {k: _ensure_medications(v) for k, v in data.items()}

    if include_vegetables:
        veg_path = (
            Path(vegetable_json_path)
            if vegetable_json_path is not None
            else path.parent / "vegetable_diseases.json"
        )
        if veg_path.is_file():
            veg_data = json.loads(veg_path.read_text(encoding="utf-8"))
            if isinstance(veg_data, dict):
                for key, val in veg_data.items():
                    if key not in merged:
                        merged[key] = _ensure_medications(val)

    return merged


def get_treatment_info(
    class_label: str,
    db: Optional[Dict[str, Dict[str, Any]]] = None,
    json_path: Path | str = DEFAULT_TREATMENT_PATH,
) -> Dict[str, Any]:
    """Fetch treatment metadata for a predicted class label with graceful fallback."""
    database = db if db is not None else load_treatment_db(json_path)

    if class_label in database:
        return _ensure_medications(database[class_label])

    target_norm = _normalize_label(class_label)
    for key, entry in database.items():
        if _normalize_label(key) == target_norm:
            return _ensure_medications(entry)

    is_healthy = "healthy" in target_norm
    fallback_profile = (
        UNIVERSAL_SYMPTOM_PROFILES["healthy_foliage"]
        if is_healthy
        else UNIVERSAL_SYMPTOM_PROFILES["necrotic_blight"]
    )
    return _ensure_medications({
        **fallback_profile,
        "common_name": format_class_label(class_label),
        "crop": class_label.split("___")[0].replace("_", " ") if "___" in class_label else "General Leaf",
    })


def _crop_matches(entry_crop: str, selected_vegetable: str) -> bool:
    """Match a user-selected vegetable name against an entry's `crop` field."""
    sel = selected_vegetable.strip().lower()
    crop = entry_crop.strip().lower()
    if sel in crop or crop in sel:
        return True
    sel_tokens = {tok for tok in re.split(r"[\s/&(),]+", sel) if len(tok) > 2}
    crop_tokens = {tok for tok in re.split(r"[\s/&(),]+", crop) if len(tok) > 2}
    return bool(sel_tokens & crop_tokens)


def get_vegetable_matched_remedy(
    selected_vegetable: str,
    closest_class_label: str,
    visual_pattern: str,
    affected_percentage: float,
    confidence: float = 0.0,
    is_confident: bool = False,
    db: Optional[Dict[str, Dict[str, Any]]] = None,
    json_path: Path | str = DEFAULT_TREATMENT_PATH,
) -> Dict[str, Any]:
    """Resolve the best disease, medicine & prevention guide for a specific vegetable."""
    database = db if db is not None else load_treatment_db(json_path)

    # If the trained CNN confidently matched a class belonging to the selected vegetable, use it
    if is_confident:
        cnn_entry = get_treatment_info(closest_class_label, db=database, json_path=json_path)
        if _crop_matches(cnn_entry.get("crop", ""), selected_vegetable):
            return cnn_entry

    # Prefer exact/substring crop match first (e.g. "Chili Pepper" vs "Bell Pepper")
    sel_lower = selected_vegetable.strip().lower()
    exact_entries = [
        (key, entry)
        for key, entry in database.items()
        if sel_lower in entry.get("crop", "").strip().lower()
        or entry.get("crop", "").strip().lower() in sel_lower
    ]
    veg_entries = exact_entries or [
        (key, entry)
        for key, entry in database.items()
        if _crop_matches(entry.get("crop", ""), selected_vegetable)
    ]

    if not veg_entries:
        return get_universal_remedy(
            closest_class_label=closest_class_label,
            visual_pattern=visual_pattern,
            affected_percentage=affected_percentage,
            confidence=confidence,
            db=database,
            json_path=json_path,
        )

    if visual_pattern == "healthy_foliage" and affected_percentage < 2.5:
        for _key, entry in veg_entries:
            if entry.get("is_healthy"):
                return _ensure_medications(entry)

    diseased_entries = [(k, e) for k, e in veg_entries if not e.get("is_healthy")]
    for key, entry in diseased_entries:
        if _infer_visual_pattern(key, entry) == visual_pattern:
            matched = dict(entry)
            matched["common_name"] = f"{entry['common_name']} (~{affected_percentage:.1f}% leaf affected)"
            return _ensure_medications(matched)

    if diseased_entries:
        fallback_entry = dict(diseased_entries[0][1])
        fallback_entry["common_name"] = (
            f"{fallback_entry['common_name']} (~{affected_percentage:.1f}% leaf affected)"
        )
        return _ensure_medications(fallback_entry)

    return _ensure_medications(veg_entries[0][1])


def get_universal_remedy(
    closest_class_label: str,
    visual_pattern: str,
    affected_percentage: float,
    confidence: float = 0.0,
    db: Optional[Dict[str, Dict[str, Any]]] = None,
    json_path: Path | str = DEFAULT_TREATMENT_PATH,
) -> Dict[str, Any]:
    """Provide actionable disease diagnosis, medicine, treatment & prevention for ANY leaf."""
    closest_entry = get_treatment_info(closest_class_label, db=db, json_path=json_path)
    closest_name = closest_entry.get("common_name", format_class_label(closest_class_label))

    if visual_pattern == "healthy_foliage" and affected_percentage < 2.5:
        healthy_base = dict(UNIVERSAL_SYMPTOM_PROFILES["healthy_foliage"])
        healthy_base["common_name"] = f"Healthy Leaf (Closest match: {closest_name})"
        return _ensure_medications(healthy_base)

    closest_is_healthy = bool(closest_entry.get("is_healthy"))
    if confidence >= 0.50 and not closest_is_healthy:
        remedy = dict(closest_entry)
        remedy["common_name"] = f"{closest_name} (Visual Match)"
        return _ensure_medications(remedy)

    profile_key = visual_pattern if visual_pattern in UNIVERSAL_SYMPTOM_PROFILES else "necrotic_blight"
    profile = dict(UNIVERSAL_SYMPTOM_PROFILES[profile_key])
    profile["common_name"] = f"{profile['common_name']} (~{affected_percentage:.1f}% leaf area affected)"
    return _ensure_medications(profile)


def list_supported_classes(
    json_path: Path | str = DEFAULT_TREATMENT_PATH,
) -> List[Dict[str, Any]]:
    """Return all documented classes (PlantVillage + extended vegetables) for reference."""
    database = load_treatment_db(json_path, include_vegetables=True)
    return [{"label": key, **_ensure_medications(value)} for key, value in database.items()]
