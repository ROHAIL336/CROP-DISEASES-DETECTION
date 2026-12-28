"""Generate 999 agronomically structured vegetable disease profiles and sync frontend fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VEG_JSON_PATH = PROJECT_ROOT / "data" / "vegetable_diseases.json"
TREATMENT_JSON_PATH = PROJECT_ROOT / "data" / "treatment_info.json"
FALLBACK_JS_PATH = PROJECT_ROOT / "frontend" / "diseases_fallback.js"

# 50+ vegetables grown in Pakistan and globally, grouped by botanical family
VEGETABLES: List[Dict[str, str]] = [
    {"id": "Tomato", "name": "Tomato (Tamatar)", "family": "solanaceae"},
    {"id": "Potato", "name": "Potato (Aloo)", "family": "solanaceae"},
    {"id": "Chili_Pepper", "name": "Chili Pepper (Mirch)", "family": "solanaceae"},
    {"id": "Bell_Pepper", "name": "Bell Pepper (Shimla Mirch)", "family": "solanaceae"},
    {"id": "Eggplant", "name": "Eggplant (Brinjal / Baingan)", "family": "solanaceae"},
    {"id": "Okra", "name": "Okra (Bhindi)", "family": "malvaceae"},
    {"id": "Cucumber", "name": "Cucumber (Kheera)", "family": "cucurbit"},
    {"id": "Bitter_Gourd", "name": "Bitter Gourd (Karela)", "family": "cucurbit"},
    {"id": "Bottle_Gourd", "name": "Bottle Gourd (Lauki)", "family": "cucurbit"},
    {"id": "Ridge_Gourd", "name": "Ridge Gourd (Tori)", "family": "cucurbit"},
    {"id": "Sponge_Gourd", "name": "Sponge Gourd (Ghia Tori)", "family": "cucurbit"},
    {"id": "Pumpkin", "name": "Pumpkin (Kaddu)", "family": "cucurbit"},
    {"id": "Squash", "name": "Squash (Tinda / Zucchini)", "family": "cucurbit"},
    {"id": "Ash_Gourd", "name": "Ash Gourd (Petha)", "family": "cucurbit"},
    {"id": "Watermelon", "name": "Watermelon (Tarbooz)", "family": "cucurbit"},
    {"id": "Muskmelon", "name": "Muskmelon (Kharbooza)", "family": "cucurbit"},
    {"id": "Pointed_Gourd", "name": "Pointed Gourd (Parwal)", "family": "cucurbit"},
    {"id": "Snake_Gourd", "name": "Snake Gourd (Chichinda)", "family": "cucurbit"},
    {"id": "Cabbage", "name": "Cabbage (Band Gobhi)", "family": "brassica"},
    {"id": "Cauliflower", "name": "Cauliflower (Phool Gobhi)", "family": "brassica"},
    {"id": "Broccoli", "name": "Broccoli", "family": "brassica"},
    {"id": "Radish", "name": "Radish (Mooli)", "family": "brassica"},
    {"id": "Turnip", "name": "Turnip (Shalgam)", "family": "brassica"},
    {"id": "Mustard_Greens", "name": "Mustard Greens (Sarson)", "family": "brassica"},
    {"id": "Kale", "name": "Kale", "family": "brassica"},
    {"id": "Kohlrabi", "name": "Kohlrabi (Ganth Gobhi)", "family": "brassica"},
    {"id": "Brussels_Sprouts", "name": "Brussels Sprouts", "family": "brassica"},
    {"id": "Chinese_Cabbage", "name": "Chinese Cabbage (Bok Choy)", "family": "brassica"},
    {"id": "Onion", "name": "Onion (Piyaz)", "family": "allium"},
    {"id": "Garlic", "name": "Garlic (Lehsan)", "family": "allium"},
    {"id": "Leek", "name": "Leek", "family": "allium"},
    {"id": "Shallot", "name": "Shallot", "family": "allium"},
    {"id": "Spring_Onion", "name": "Spring Onion (Hara Piyaz)", "family": "allium"},
    {"id": "Spinach", "name": "Spinach (Palak)", "family": "leafy"},
    {"id": "Beetroot", "name": "Beetroot (Chukandar)", "family": "leafy"},
    {"id": "Lettuce", "name": "Lettuce (Salad Patta)", "family": "leafy"},
    {"id": "Swiss_Chard", "name": "Swiss Chard", "family": "leafy"},
    {"id": "Amaranth", "name": "Amaranth Greens (Chaulai)", "family": "leafy"},
    {"id": "Coriander", "name": "Coriander (Dhania)", "family": "herb"},
    {"id": "Mint", "name": "Mint (Podina)", "family": "herb"},
    {"id": "Fenugreek", "name": "Fenugreek (Methi)", "family": "herb"},
    {"id": "Celery", "name": "Celery (Ajwain Patta)", "family": "apiaceae"},
    {"id": "Carrot", "name": "Carrot (Gajar)", "family": "apiaceae"},
    {"id": "Parsley", "name": "Parsley", "family": "apiaceae"},
    {"id": "Fennel", "name": "Fennel (Saunf)", "family": "apiaceae"},
    {"id": "Peas", "name": "Peas (Matar)", "family": "legume"},
    {"id": "French_Bean", "name": "French Bean (Frash Bean)", "family": "legume"},
    {"id": "Cowpea", "name": "Cowpea (Lobia)", "family": "legume"},
    {"id": "Cluster_Bean", "name": "Cluster Bean (Guar)", "family": "legume"},
    {"id": "Broad_Bean", "name": "Broad Bean (Baqla)", "family": "legume"},
    {"id": "Chickpea", "name": "Chickpea (Chana)", "family": "legume"},
    {"id": "Sweet_Potato", "name": "Sweet Potato (Shakarkandi)", "family": "root"},
    {"id": "Ginger", "name": "Ginger (Adrak)", "family": "root"},
    {"id": "Turmeric", "name": "Turmeric (Haldi)", "family": "root"},
    {"id": "Taro", "name": "Taro (Arvi)", "family": "root"},
    {"id": "Sweet_Corn", "name": "Sweet Corn (Makai)", "family": "cereal"},
    {"id": "Drumstick", "name": "Drumstick (Moringa / Sohanjna)", "family": "tree_veg"},
]

# 18 realistic disease/disorder templates applicable across vegetables
DISEASE_TEMPLATES: List[Dict[str, Any]] = [
    {
        "slug": "Alternaria_leaf_blight",
        "title": "Alternaria Leaf Blight",
        "severity": "High",
        "visual_pattern": "necrotic_blight",
        "pathogen": "Fungus (Alternaria spp.)",
        "wiki_query": "Alternaria leaf blight",
        "symptoms": [
            "Dark brown to black circular leaf spots with concentric target-like rings on {crop} leaves.",
            "Yellow chlorotic halos surround older spots, causing premature leaf yellowing and drop.",
        ],
        "medications": [
            "Score (Difenoconazole, Syngenta Pakistan, 20 mL per 20L tank) — systemic blight control",
            "Dithane M-45 (Mancozeb, Corteva, 50 g per 20L tank) or Antracol (Bayer, 50 g per 20L tank)",
            "Amistar Top (Syngenta Pakistan, 20 mL per 20L tank) — protective & curative",
        ],
        "treatment": [
            "Remove heavily spotted lower {crop} leaves and burn or bury away from the field.",
            "Spray Mancozeb or Amistar Top on both upper and lower leaf surfaces every 7–10 days.",
        ],
        "prevention": [
            "Use certified disease-free seed and practice 2–3 year crop rotation.",
            "Irrigate at soil level early morning so {crop} foliage dries quickly.",
        ],
    },
    {
        "slug": "Cercospora_leaf_spot",
        "title": "Cercospora Leaf Spot",
        "severity": "Moderate to High",
        "visual_pattern": "necrotic_blight",
        "pathogen": "Fungus (Cercospora spp.)",
        "wiki_query": "Cercospora leaf spot",
        "symptoms": [
            "Small circular tan-to-gray spots with dark reddish-brown margins ('frogeye' spots) on {crop} foliage.",
            "Centers of older lesions may dry out and tear, giving a shot-hole appearance.",
        ],
        "medications": [
            "Kavach (Chlorothalonil, Syngenta Pakistan, 40 g per 20L tank) — protective barrier",
            "Amistar Top (Azoxystrobin + Difenoconazole, 20 mL per 20L tank)",
            "Kocide 3000 / Copper Oxychloride (45 g per 20L tank) — organic copper option",
        ],
        "treatment": [
            "Spray Chlorothalonil or Azoxystrobin at first appearance of frogeye leaf spots.",
            "Avoid working in wet {crop} rows to prevent spreading spores.",
        ],
        "prevention": [
            "Remove infected crop residue after harvest and maintain wide plant spacing.",
            "Avoid overhead sprinkler irrigation during humid evenings.",
        ],
    },
    {
        "slug": "Downy_mildew",
        "title": "Downy Mildew",
        "severity": "Critical",
        "visual_pattern": "necrotic_blight",
        "pathogen": "Oomycete (Peronospora / Pseudoperonospora spp.)",
        "wiki_query": "Downy mildew",
        "symptoms": [
            "Angular yellow-to-brown patches bounded by veins on upper {crop} leaf surfaces.",
            "Purplish-gray or white fuzzy downy growth on leaf undersides during cool humid mornings.",
        ],
        "medications": [
            "Ridomil Gold (Metalaxyl-M + Mancozeb, Syngenta Pakistan, 50 g per 20L tank)",
            "Revus (Mandipropamid, Syngenta, 20 mL per 20L tank) or Acrobat MZ (BASF, 50 g per 20L tank)",
            "Curzate M8 (Cymoxanil + Mancozeb, Corteva, 50 g per 20L tank)",
        ],
        "treatment": [
            "Spray oomycete-specific systemic fungicides (Ridomil Gold or Revus) immediately on leaf undersides.",
            "Remove severely blighted older {crop} leaves to improve airflow.",
        ],
        "prevention": [
            "Plant downy-mildew-tolerant {crop} hybrids and avoid dense canopy shading.",
            "Use drip or furrow irrigation in early morning rather than evening overhead spray.",
        ],
    },
    {
        "slug": "Powdery_mildew",
        "title": "Powdery Mildew",
        "severity": "Moderate",
        "visual_pattern": "powdery_mildew",
        "pathogen": "Fungus (Erysiphe / Podosphaera / Leveillula spp.)",
        "wiki_query": "Powdery mildew",
        "symptoms": [
            "White talcum-like powdery fungal patches spreading across upper and lower {crop} leaves.",
            "Affected leaves gradually yellow, curl upward, and dry prematurely.",
        ],
        "medications": [
            "Thiovit Jet / Kumulus DF (Sulfur 80% WDG, 40 g per 20L tank) — spray in cool morning",
            "Topas (Penconazole, Syngenta, 15 mL) or Score (20 mL per 20L tank)",
            "Neem Oil (80 mL per 20L tank) — organic contact spray",
        ],
        "treatment": [
            "Coat both sides of {crop} leaves with wettable sulfur or Penconazole every 7–10 days.",
            "Do not apply sulfur when daytime temperature exceeds 32°C to avoid leaf burn.",
        ],
        "prevention": [
            "Grow {crop} in full sunlight with good airflow and avoid excessive nitrogen fertilizer.",
            "Remove volunteer weeds around field borders that harbor mildew spores.",
        ],
    },
    {
        "slug": "Anthracnose",
        "title": "Anthracnose Leaf & Fruit Spot",
        "severity": "High",
        "visual_pattern": "necrotic_blight",
        "pathogen": "Fungus (Colletotrichum spp.)",
        "wiki_query": "Anthracnose",
        "symptoms": [
            "Dark sunken brown-to-black spots on {crop} leaves, veins, petioles, and fruits.",
            "Pinkish-orange gelatinous spore masses may appear in lesion centers during rainy weather.",
        ],
        "medications": [
            "Amistar Top (Syngenta Pakistan, 20 mL per 20L tank) — high efficacy",
            "Antracol (Propineb, Bayer, 50 g per 20L tank) or Dithane M-45 (50 g per 20L tank)",
            "Carbendazim / Bavistin (25 g per 20L tank) — systemic control",
        ],
        "treatment": [
            "Prune infected foliage and harvest/discard spotted pods or fruits immediately.",
            "Apply Azoxystrobin or Propineb before predicted monsoon rain.",
        ],
        "prevention": [
            "Treat {crop} seed with fungicide prior to sowing and rotate crops for 2+ years.",
            "Mulch beds to prevent rain-splash of soilborne spores onto lower leaves.",
        ],
    },
    {
        "slug": "Bacterial_leaf_spot",
        "title": "Bacterial Leaf Spot & Blight",
        "severity": "High",
        "visual_pattern": "necrotic_blight",
        "pathogen": "Bacterium (Xanthomonas / Pseudomonas spp.)",
        "wiki_query": "Bacterial leaf spot",
        "symptoms": [
            "Small dark water-soaked angular spots on {crop} leaves that turn greasy black with yellow halos.",
            "Lesions coalesce during warm rains, causing leaf blighting and tattered margins.",
        ],
        "medications": [
            "Kocide 3000 (Copper Hydroxide, 40 g per 20L tank) or Copper Oxychloride (50 g per 20L tank)",
            "Kasumin (Kasugamycin, 30 mL per 20L tank) — targeted bactericide",
            "Copper Oxychloride (40 g) + Mancozeb (40 g per 20L tank) tank mix",
        ],
        "treatment": [
            "Spray copper bactericide + mancozeb every 5–7 days during wet periods (fungicides alone will not stop bacteria).",
            "Avoid touching or pruning wet {crop} plants to prevent mechanical spread.",
        ],
        "prevention": [
            "Use hot-water-treated or certified pathogen-free {crop} seed.",
            "Sanitize tools and stakes between seasons and eliminate overhead watering.",
        ],
    },
    {
        "slug": "Leaf_rust",
        "title": "Leaf Rust",
        "severity": "Moderate to High",
        "visual_pattern": "rust_pustules",
        "pathogen": "Rust Fungus (Puccinia / Uromyces spp.)",
        "wiki_query": "Rust (fungus)",
        "symptoms": [
            "Raised orange, cinnamon-brown, or rusty-red powdery pustules erupting on {crop} leaf undersides.",
            "Yellow halos form around pustules; severe rust causes rapid leaf desiccation.",
        ],
        "medications": [
            "Tilt (Propiconazole, Syngenta Pakistan, 20 mL per 20L tank) — systemic rust control",
            "Folicur / Nativo (Tebuconazole, Bayer Pakistan, 15–20 mL per 20L tank)",
            "Thiovit Jet (Sulfur 80%, 40 g per 20L tank) — organic protective option",
        ],
        "treatment": [
            "Apply Propiconazole or Tebuconazole at the first sign of orange pustules.",
            "Remove severely rusted lower leaves in small plots.",
        ],
        "prevention": [
            "Choose rust-resistant {crop} varieties and avoid evening overhead irrigation.",
            "Destroy crop debris and nearby alternate weed hosts after harvest.",
        ],
    },
    {
        "slug": "Septoria_leaf_spot",
        "title": "Septoria Leaf Spot",
        "severity": "Moderate to High",
        "visual_pattern": "necrotic_blight",
        "pathogen": "Fungus (Septoria spp.)",
        "wiki_query": "Septoria",
        "symptoms": [
            "Numerous small circular spots with ash-gray centers and dark brown borders on lower {crop} leaves.",
            "Tiny black fungal fruiting dots (pycnidia) visible inside pale spot centers.",
        ],
        "medications": [
            "Kavach (Chlorothalonil, Syngenta, 40 g per 20L tank) — strong protectant",
            "Dithane M-45 (Mancozeb, 50 g per 20L tank) every 7–10 days",
            "Amistar Top (20 mL per 20L tank) — for spreading infection",
        ],
        "treatment": [
            "Prune off infected bottom leaves touching the soil immediately.",
            "Spray Chlorothalonil or Mancozeb thoroughly from bottom canopy upward.",
        ],
        "prevention": [
            "Stake or mulch {crop} plants so soil splash cannot reach lower foliage.",
            "Rotate out of susceptible crops for at least 2 years.",
        ],
    },
    {
        "slug": "Mosaic_virus",
        "title": "Mosaic Virus",
        "severity": "High",
        "visual_pattern": "chlorosis_viral",
        "pathogen": "Plant Virus (Potyvirus / Cucumovirus / Tobamovirus)",
        "wiki_query": "Mosaic virus",
        "symptoms": [
            "Light-green and dark-green mottled mosaic patterns across young {crop} leaves.",
            "Leaf distortion, shoestring narrowing, blistering, and stunted plant growth.",
        ],
        "medications": [
            "Confidor (Imidacloprid, Bayer, 20 mL) or Actara (Thiamethoxam, Syngenta, 10 g per 20L tank) — stops aphid/whitefly vectors",
            "Neem Oil (80 mL per 20L tank) — organic vector repellent",
            "No chemical cures viral infection — uproot & bury severely mottled plants",
        ],
        "treatment": [
            "Rogue out and destroy infected young {crop} plants immediately so aphids cannot spread virus.",
            "Spray Imidacloprid or Neem Oil on surrounding healthy plants to eliminate insect vectors.",
        ],
        "prevention": [
            "Use virus-resistant {crop} seed, yellow sticky traps, and 50-mesh nursery netting.",
            "Wash hands and tools with soap/milk solution when handling plants.",
        ],
    },
    {
        "slug": "Leaf_curl_virus",
        "title": "Yellow Leaf Curl Virus",
        "severity": "Critical",
        "visual_pattern": "chlorosis_viral",
        "pathogen": "Begomovirus (transmitted by Whitefly — Bemisia tabaci)",
        "wiki_query": "Tomato yellow leaf curl virus",
        "symptoms": [
            "Upward or downward cupping and severe curling of young {crop} leaves with yellow margins.",
            "Vein clearing, thickened leathery foliage, and severe stunting with flower drop.",
        ],
        "medications": [
            "Polo (Diafenthiuron, Syngenta, 40 mL per 20L tank) or Ulala (Flonicamid, UPL, 15 g per 20L tank) — whitefly control",
            "Movento (Spirotetramat, Bayer, 25 mL per 20L tank) — systemic sucking-pest control",
            "No medicine cures the virus itself — control whiteflies & remove early infected plants",
        ],
        "treatment": [
            "Immediately spray whitefly-targeted insecticides (Diafenthiuron or Flonicamid) on leaf undersides.",
            "Pull out and bag early-infected {crop} seedlings to protect the rest of the field.",
        ],
        "prevention": [
            "Raise {crop} seedlings under insect-proof 50-mesh net tunnels.",
            "Install yellow sticky traps (20–25 per acre) and remove whitefly host weeds.",
        ],
    },
    {
        "slug": "Fusarium_wilt",
        "title": "Fusarium Wilt & Leaf Yellowing",
        "severity": "Critical",
        "visual_pattern": "chlorosis_viral",
        "pathogen": "Soilborne Fungus (Fusarium oxysporum)",
        "wiki_query": "Fusarium wilt",
        "symptoms": [
            "One-sided yellowing and drooping of lower {crop} leaves during warm afternoon sun.",
            "Brown discoloration inside lower stem vascular tissue when sliced open.",
        ],
        "medications": [
            "Topsin-M (Thiophanate-Methyl, 40 g per 20L tank) — root-zone soil drench",
            "Carbendazim (30 g per 20L tank) — drench around stem base of neighboring healthy plants",
            "Trichoderma viride / harzianum bio-fungicide mixed with compost — preventive soil treatment",
        ],
        "treatment": [
            "Uproot and destroy wilted {crop} plants along with adhering root soil.",
            "Drench the root zone of adjacent healthy plants with Thiophanate-Methyl or Trichoderma.",
        ],
        "prevention": [
            "Plant Fusarium-resistant {crop} varieties and solarize nursery beds in summer.",
            "Avoid over-irrigation and rotate with non-host crops for 3–4 years.",
        ],
    },
    {
        "slug": "Verticillium_wilt",
        "title": "Verticillium Wilt",
        "severity": "High",
        "visual_pattern": "chlorosis_viral",
        "pathogen": "Soilborne Fungus (Verticillium dahliae)",
        "wiki_query": "Verticillium wilt",
        "symptoms": [
            "V-shaped yellow blotches starting at {crop} leaf tips and margins, turning brown and necrotic.",
            "Older leaves wilt and shed progressively upward while younger leaves remain stunted.",
        ],
        "medications": [
            "Topsin-M (Thiophanate-Methyl, 40 g per 20L tank) — preventive root drench",
            "Trichoderma bio-agent soil application + balanced Potash foliar spray",
            "No curative foliar spray once vascular system is blocked — manage via soil health",
        ],
        "treatment": [
            "Remove severely wilted plants and improve soil drainage immediately.",
            "Apply balanced potassium-rich foliar nutrition to reduce stress on mildly affected plants.",
        ],
        "prevention": [
            "Use certified Verticillium-resistant cultivars and soil solarization before planting.",
            "Rotate {crop} with cereals/corn for 3–4 years.",
        ],
    },
    {
        "slug": "Gray_mold_Botrytis",
        "title": "Gray Mold (Botrytis Blight)",
        "severity": "High",
        "visual_pattern": "necrotic_blight",
        "pathogen": "Fungus (Botrytis cinerea)",
        "wiki_query": "Botrytis cinerea",
        "symptoms": [
            "Water-soaked tan-to-brown leaf and stem lesions covered in velvety gray-brown mold.",
            "Rapid decay of injured {crop} leaves, flowers, and tender shoots under cool damp conditions.",
        ],
        "medications": [
            "Switch (Cyprodinil + Fludioxonil, Syngenta, 20 g per 20L tank) — gold-standard Botrytis control",
            "Nativo (Tebuconazole + Trifloxystrobin, Bayer, 15 g per 20L tank)",
            "Kavach (Chlorothalonil, 40 g per 20L tank) — protective spray",
        ],
        "treatment": [
            "Prune out gray-moldy leaves carefully into a bag so spore clouds do not disperse.",
            "Spray Switch or Chlorothalonil and improve tunnel/greenhouse ventilation immediately.",
        ],
        "prevention": [
            "Reduce canopy humidity, avoid overcrowding, and remove dead flowers/leaves promptly.",
            "Avoid bruising stems during harvesting or staking.",
        ],
    },
    {
        "slug": "Spider_mite_damage",
        "title": "Two-Spotted Spider Mite Damage",
        "severity": "Moderate to High",
        "visual_pattern": "chlorosis_viral",
        "pathogen": "Arachnid Pest (Tetranychus urticae)",
        "wiki_query": "Tetranychus urticae",
        "symptoms": [
            "Fine yellow-white stippling dots across {crop} leaves that turn bronze and papery.",
            "Silky fine webbing and tiny moving mites visible on leaf undersides during hot dry weather.",
        ],
        "medications": [
            "Oberon (Spiromesifen, Bayer Pakistan, 20 mL per 20L tank) — kills eggs & mites",
            "Vertimec / Abamectin 1.8% EC (Syngenta, 20 mL per 20L tank) — spray undersides",
            "Neem Oil (80 mL) or Wettable Sulfur (40 g per 20L tank) — organic miticide",
        ],
        "treatment": [
            "Direct spray nozzles upward to thoroughly drench {crop} leaf undersides with Abamectin or Oberon.",
            "Repeat spray after 7 days to kill newly hatched larvae.",
        ],
        "prevention": [
            "Avoid drought stress and dusty field borders that trigger spider mite outbreaks.",
            "Avoid broad-spectrum pyrethroids that wipe out beneficial predatory mites.",
        ],
    },
    {
        "slug": "Leaf_miner_damage",
        "title": "Serpentine Leaf Miner Damage",
        "severity": "Moderate",
        "visual_pattern": "powdery_mildew",
        "pathogen": "Insect Pest (Liriomyza spp.)",
        "wiki_query": "Leaf miner",
        "symptoms": [
            "Winding white or silvery squiggly tunnels (mines) etched inside {crop} leaf blades.",
            "Heavy mining reduces photosynthesis, causing leaves to dry and scorch.",
        ],
        "medications": [
            "Vertimec / Abamectin 1.8% EC (Syngenta, 20 mL per 20L tank) — penetrates leaf mines",
            "Coragen (Chlorantraniliprole, FMC, 10 mL per 20L tank) or Radiant (Spinetoram, 15 mL)",
            "Neem Oil (80 mL per 20L tank) — deters egg-laying flies",
        ],
        "treatment": [
            "Spray Abamectin or Spinetoram early when white tunnels first appear on lower leaves.",
            "Pick and crush heavily mined leaves in kitchen gardens.",
        ],
        "prevention": [
            "Hang yellow sticky traps to catch adult leaf-miner flies.",
            "Clear infested crop residue immediately after harvest.",
        ],
    },
    {
        "slug": "Aphid_thrips_curling",
        "title": "Aphid & Thrips Sap-Sucking Injury",
        "severity": "Moderate",
        "visual_pattern": "chlorosis_viral",
        "pathogen": "Sucking Insects (Aphis / Myzus / Thrips tabaci)",
        "wiki_query": "Aphid",
        "symptoms": [
            "Curled, crinkled young {crop} leaves with silvery-bronze streaks or sticky honeydew.",
            "Black sooty mold may grow on honeydew; clusters of tiny pests visible under shoots.",
        ],
        "medications": [
            "Actara (Thiamethoxam, Syngenta, 10 g per 20L tank) or Confidor (Imidacloprid, 20 mL)",
            "Radiant (Spinetoram, Corteva, 15 mL per 20L tank) — strong thrips control",
            "Neem Oil + liquid soap (80 mL per 20L tank) — organic spray",
        ],
        "treatment": [
            "Spray Thiamethoxam, Spinetoram, or Neem Oil thoroughly onto growing tips and leaf undersides.",
            "Rotate insecticide groups to prevent pest resistance.",
        ],
        "prevention": [
            "Use blue sticky traps (thrips) and yellow sticky traps (aphids) around beds.",
            "Preserve ladybugs and lacewings by avoiding unnecessary harsh sprays.",
        ],
    },
    {
        "slug": "Nutrient_deficiency_chlorosis",
        "title": "Nitrogen / Iron / Magnesium Chlorosis",
        "severity": "Low to Moderate",
        "visual_pattern": "chlorosis_viral",
        "pathogen": "Abiotic Nutrient Deficiency (N, Fe, or Mg)",
        "wiki_query": "Chlorosis",
        "symptoms": [
            "Uniform pale yellowing of older leaves (Nitrogen) or green veins with yellow leaf tissue (Iron/Magnesium).",
            "No fungal spores, concentric rings, or insect webbing present on {crop} foliage.",
        ],
        "medications": [
            "Isabion / NPK 20-20-20 Foliar Fertilizer (Syngenta, 40 g per 20L tank)",
            "Chelated Iron (Fe-EDTA) + Magnesium Sulfate (Epsom Salt, 40 g per 20L tank)",
            "Zinc Sulfate (21%) Foliar Spray (30 g per 20L tank) — corrects Pakistani alkaline soil lockup",
        ],
        "treatment": [
            "Apply a balanced NPK + chelated micronutrient foliar spray in early morning.",
            "Side-dress well-rotted farmyard manure or Urea/DAP according to crop stage.",
        ],
        "prevention": [
            "Test soil pH (Pakistani soils are often alkaline pH 7.8–8.4, locking up iron & zinc).",
            "Add organic compost and sulfur/gypsum to improve nutrient uptake.",
        ],
    },
    {
        "slug": "Healthy",
        "title": "Healthy Leaf",
        "severity": "None",
        "visual_pattern": "healthy_foliage",
        "pathogen": "No pathogen detected",
        "wiki_query": "{crop} cultivation",
        "symptoms": [
            "Uniformly vibrant green {crop} foliage with clean veins and no necrotic spots, rust, or mildew.",
        ],
        "medications": [
            "No medicine needed (کوئی دوائی ضروری نہیں).",
        ],
        "treatment": [
            "No chemical spray required; continue weekly inspection of leaf undersides.",
        ],
        "prevention": [
            "Irrigate at soil level in the morning, keep weeds clear, and maintain balanced nutrition.",
        ],
    },
]

# Extra family-specific signature diseases to reach exactly 999 distinct vegetable entries
FAMILY_EXTRAS: Dict[str, List[Dict[str, Any]]] = {
    "solanaceae": [
        {
            "slug": "Late_blight",
            "title": "Late Blight (Phytophthora)",
            "severity": "Critical",
            "visual_pattern": "necrotic_blight",
            "pathogen": "Oomycete (Phytophthora infestans)",
            "wiki_query": "Phytophthora infestans",
            "symptoms": [
                "Large irregular dark green-to-black water-soaked blotches on {crop} leaves and stems.",
                "White cottony fungal ring appears around lesion undersides during cool foggy weather.",
            ],
            "medications": [
                "Ridomil Gold (Syngenta Pakistan, 50 g per 20L tank) or Revus (20 mL per 20L tank)",
                "Curzate M8 (Corteva, 50 g per 20L tank) or Acrobat MZ (BASF, 50 g per 20L tank)",
            ],
            "treatment": [
                "Spray Ridomil Gold or Revus immediately before the entire field collapses.",
                "Destroy severely blighted plants and avoid evening irrigation.",
            ],
            "prevention": [
                "Use certified blight-free seed/tubers and spray preventive Mancozeb ahead of foggy spells.",
            ],
        },
        {
            "slug": "Bacterial_wilt",
            "title": "Bacterial Wilt (Ralstonia)",
            "severity": "Critical",
            "visual_pattern": "chlorosis_viral",
            "pathogen": "Bacterium (Ralstonia solanacearum)",
            "wiki_query": "Ralstonia solanacearum",
            "symptoms": [
                "Sudden green wilting of entire {crop} plant without prior leaf yellowing.",
                "Cut stem placed in clear water oozes milky white bacterial threads.",
            ],
            "medications": [
                "Kocide 3000 / Copper Oxychloride (50 g per 20L tank) — soil drench for adjacent plants",
                "Bleaching powder soil treatment before planting + crop rotation (no curative foliar spray)",
            ],
            "treatment": [
                "Uproot and burn wilted plants immediately; do not allow irrigation water to flow from infected beds.",
            ],
            "prevention": [
                "Rotate with rice, maize, or brassicas for 3+ years and improve field drainage.",
            ],
        },
    ],
    "brassica": [
        {
            "slug": "Black_rot",
            "title": "Black Rot (Xanthomonas)",
            "severity": "Critical",
            "visual_pattern": "necrotic_blight",
            "pathogen": "Bacterium (Xanthomonas campestris pv. campestris)",
            "wiki_query": "Black rot",
            "symptoms": [
                "Characteristic yellow V-shaped lesions starting at {crop} leaf margins and pointing inward.",
                "Blackened leaf veins visible inside the yellow V-shaped necrotic tissue.",
            ],
            "medications": [
                "Kocide 3000 / Copper Oxychloride (45 g per 20L tank) — protective bactericide",
                "Kasumin (Kasugamycin, 30 mL per 20L tank) — bacterial blight suppression",
            ],
            "treatment": [
                "Remove infected outer leaves and apply copper bactericide before rains.",
            ],
            "prevention": [
                "Hot-water treat brassica seed (50°C for 25 min) and rotate out of brassicas for 3 years.",
            ],
        },
        {
            "slug": "White_rust",
            "title": "White Rust (Albugo candida)",
            "severity": "High",
            "visual_pattern": "powdery_mildew",
            "pathogen": "Oomycete (Albugo candida)",
            "wiki_query": "Albugo candida",
            "symptoms": [
                "Shiny chalk-white blister-like pustules on {crop} leaf undersides with yellow patches above.",
                "Severe infection causes distorted swollen stems ('staghead' deformity).",
            ],
            "medications": [
                "Ridomil Gold (Syngenta, 50 g per 20L tank) — targeted oomycete control",
                "Dithane M-45 (Mancozeb, 50 g per 20L tank) — preventive spray",
            ],
            "treatment": [
                "Spray Metalaxyl-M + Mancozeb at first appearance of white chalky blisters.",
            ],
            "prevention": [
                "Remove wild mustard weeds and rotate brassica crops every 2–3 years.",
            ],
        },
    ],
    "allium": [
        {
            "slug": "Purple_blotch",
            "title": "Purple Blotch",
            "severity": "Critical",
            "visual_pattern": "necrotic_blight",
            "pathogen": "Fungus (Alternaria porri)",
            "wiki_query": "Alternaria porri",
            "symptoms": [
                "Sunken elliptical purple-brown lesions with yellow halos on {crop} tubular leaves.",
                "Leaves girdle, bend over, and dry out, drastically shrinking bulb size.",
            ],
            "medications": [
                "Amistar Top (Syngenta, 20 mL per 20L tank) or Score (20 mL per 20L tank)",
                "Dithane M-45 (Mancozeb, 50 g per 20L tank) + sticker/spreader",
            ],
            "treatment": [
                "Spray Azoxystrobin or Mancozeb with a sticking agent so spray clings to waxy {crop} leaves.",
            ],
            "prevention": [
                "Control onion thrips (their feeding wounds let purple blotch enter) and ensure good drainage.",
            ],
        },
        {
            "slug": "Stemphylium_leaf_blight",
            "title": "Stemphylium Leaf Blight",
            "severity": "High",
            "visual_pattern": "necrotic_blight",
            "pathogen": "Fungus (Stemphylium vesicarium)",
            "wiki_query": "Stemphylium vesicarium",
            "symptoms": [
                "Small pale-yellow water-soaked streaks that rapidly turn dark olive-brown to black on {crop} leaf tips.",
                "Tip dieback progresses down the entire leaf blade under humid conditions.",
            ],
            "medications": [
                "Nativo (Bayer Pakistan, 15 g per 20L tank) or Amistar Top (20 mL per 20L tank)",
                "Kavach (Chlorothalonil, 40 g per 20L tank) — preventive rotation",
            ],
            "treatment": [
                "Alternate triazole/strobilurin sprays with Chlorothalonil every 7–10 days.",
            ],
            "prevention": [
                "Avoid excess nitrogen, control thrips, and plow under old allium debris.",
            ],
        },
    ],
    "cucurbit": [
        {
            "slug": "Gummy_stem_blight",
            "title": "Gummy Stem Blight",
            "severity": "High",
            "visual_pattern": "necrotic_blight",
            "pathogen": "Fungus (Stagonosporopsis cucurbitacearum)",
            "wiki_query": "Gummy stem blight",
            "symptoms": [
                "Circular dark-brown lesions starting at {crop} leaf margins with amber gummy ooze on stems.",
                "Vines crack and wilt rapidly during warm humid weather.",
            ],
            "medications": [
                "Amistar Top (Syngenta, 20 mL per 20L tank) or Nativo (Bayer, 15 g per 20L tank)",
                "Kavach (Chlorothalonil, 40 g per 20L tank) — protective barrier",
            ],
            "treatment": [
                "Spray Azoxystrobin or Chlorothalonil thoroughly on both vines and foliage every 7–10 days.",
            ],
            "prevention": [
                "Use disease-free seed, trellis vines off damp soil, and rotate out of cucurbits for 2+ years.",
            ],
        },
    ],
}


def main() -> None:
    # 1. Start with existing curated vegetable diseases
    existing: Dict[str, Dict[str, Any]] = {}
    if VEG_JSON_PATH.exists():
        existing = json.loads(VEG_JSON_PATH.read_text(encoding="utf-8"))

    # Add wiki_query to any existing entries that lack it
    for key, val in existing.items():
        if "wiki_query" not in val:
            cname = val.get("common_name", key)
            disease_part = cname.split("—")[-1].strip() if "—" in cname else cname
            val["wiki_query"] = disease_part

    catalog: Dict[str, Dict[str, Any]] = dict(existing)

    # 2. Generate structured entries across all 57 vegetables x 18 templates + family extras
    #    until we reach exactly 999 distinct vegetable disease entries
    target_count = 999

    for veg in VEGETABLES:
        veg_id = veg["id"]
        veg_name = veg["name"]
        veg_short = veg_name.split("(")[0].strip()
        family = veg["family"]

        templates = list(DISEASE_TEMPLATES) + FAMILY_EXTRAS.get(family, [])
        for tpl in templates:
            if len(catalog) >= target_count:
                break
            key = f"{veg_id}___{tpl['slug']}"
            if key in catalog:
                continue

            is_healthy = tpl["slug"] == "Healthy"
            catalog[key] = {
                "common_name": f"{veg_name} — {tpl['title']}",
                "crop": veg_name,
                "is_healthy": is_healthy,
                "severity": tpl["severity"],
                "visual_pattern": tpl["visual_pattern"],
                "pathogen_or_cause": tpl["pathogen"],
                "wiki_query": tpl["wiki_query"].format(crop=veg_short),
                "symptoms": [s.format(crop=veg_short) for s in tpl["symptoms"]],
                "medications": list(tpl["medications"]),
                "treatment": [t.format(crop=veg_short) for t in tpl["treatment"]],
                "prevention": [p.format(crop=veg_short) for p in tpl["prevention"]],
            }
        if len(catalog) >= target_count:
            break

    assert len(catalog) == target_count, f"Expected {target_count}, got {len(catalog)}"

    # Save data/vegetable_diseases.json (compact indented)
    VEG_JSON_PATH.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3. Sync frontend/diseases_fallback.js with treatment_info.json + 999 vegetable diseases
    treatment_db = json.loads(TREATMENT_JSON_PATH.read_text(encoding="utf-8"))
    combined: List[Dict[str, Any]] = []
    seen = set()

    for label, entry in treatment_db.items():
        if label in seen:
            continue
        seen.add(label)
        item = {"label": label, **entry}
        if "wiki_query" not in item:
            cname = item.get("common_name", label)
            item["wiki_query"] = cname.split("—")[-1].strip() if "—" in cname else cname
        combined.append(item)

    for label, entry in catalog.items():
        if label in seen:
            continue
        seen.add(label)
        combined.append({"label": label, **entry})

    js_payload = (
        "// Auto-generated catalog: 38 PlantVillage classes + 999 Vegetable Diseases\n"
        f"window.OFFLINE_DISEASES = {json.dumps(combined, ensure_ascii=False, separators=(',', ':'))};\n"
        f"window.VEGETABLE_DISEASE_COUNT = {len(catalog)};\n"
    )
    FALLBACK_JS_PATH.write_text(js_payload, encoding="utf-8")

    print(
        f"SUCCESS: Generated {len(catalog)} vegetable diseases in {VEG_JSON_PATH.name} "
        f"and {len(combined)} total entries in {FALLBACK_JS_PATH.name} "
        f"({FALLBACK_JS_PATH.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
