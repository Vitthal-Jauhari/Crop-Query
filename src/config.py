import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = "/kaggle/working/chroma_db"

# ── Device assignment ──────────────────────────────────────────────
BACKBONE_DEVICE = "cuda:0"
VLM_DEVICE      = "cuda:1"
LLAVA_DEVICE    = VLM_DEVICE  # legacy alias

# ── Checkpoint paths — F2 fine-tuned (June 2026) ──────────────────
RUNS_DIR          = "/kaggle/input/datasets/vitthaljauhari2/cropquerydataset"
RESNET_CKPT       = os.path.join(RUNS_DIR, "resnet50_f2_best.pth")
EFFICIENTNET_CKPT = os.path.join(RUNS_DIR, "efficientnet_f2_best.pth")
DENSENET_CKPT     = os.path.join(RUNS_DIR, "densenet_f2_best.pth")

# ── FAISS feature bank — F2 features (rebuilt June 2026) ──────────
BANK_FEATURES = "/kaggle/input/datasets/vitthaljauhari2/cropquerydataset/feature_bank_features.npy"
BANK_LABELS   = "/kaggle/input/datasets/vitthaljauhari2/cropquerydataset/feature_bank_labels.npy"

# F2 finding: FAISS prediction override is a net negative post-F2.
# Override disabled; FAISS kept for UX only (similar-image display).
FAISS_DISABLE_OVERRIDE = True

# ── Class map ──────────────────────────────────────────────────────
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")
NUM_CLASSES      = 64

# ── Vision / combiner ──────────────────────────────────────────────
IMG_SIZE                = 224
CONFIDENCE_GATE         = 80.0
CONFIDENCE_MARGIN_FLOOR = 70.0
CONFIDENCE_MARGIN_GATE  = 30.0
FAISS_MIN_SIMILARITY    = 0.65
KNN_K                = 7
TOP_K                = 3

# ── Embedding / RAG ────────────────────────────────────────────────
EMBED_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "cropquery_knowledge"
TOP_CHUNKS      = 5
TOP_K_AGROBENCH = 3
TOP_K_KISAN     = 2

# ── VLM / Advisory (Qwen3-VL-8B-Instruct) ──────────────────────────
VLM_MODEL_ID     = "Qwen/Qwen3-VL-8B-Instruct"
VLM_CACHE_DIR    = "/kaggle/working/qwen3_vl_8b_cache"
VLM_MIN_PIXELS   = 256 * 28 * 28
VLM_MAX_PIXELS   = 768 * 28 * 28
VLM_MAX_TOKENS   = 768
LLAVA_CACHE_DIR  = VLM_CACHE_DIR   # legacy alias
LLAVA_MODEL_ID   = VLM_MODEL_ID    # legacy alias
LLAVA_MAX_TOKENS = VLM_MAX_TOKENS  # legacy alias
LOAD_IN_4BIT     = True

# ── Translation (aligned with src/translator.py _GOOGLE_LANG_CODES) ─
DEFAULT_LANGUAGE = "Hindi"
LANGUAGE_CODES = {
    "Hindi":     "hi",
    "Marathi":   "mr",
    "Bengali":   "bn",
    "Telugu":    "te",
    "Tamil":     "ta",
    "Kannada":   "kn",
    "Gujarati":  "gu",
    "Punjabi":   "pa",
    "Odia":      "or",
    "Malayalam": "ml",
    "Urdu":      "ur",
    "English":   None,
}

# ── Weather / Location ─────────────────────────────────────────────
WEATHER_API_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODE_API_URL = "https://nominatim.openstreetmap.org/reverse"

# ── HuggingFace dataset ────────────────────────────────────────────
HF_AGROBENCH_DATASET = "vitthaljauhari/agrobench"
HF_KISAN_DATASET     = "Franklin01/Dataset_prep01"