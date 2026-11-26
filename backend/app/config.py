"""Central configuration for TruthLens AI Image-Based Deepfake Detection backend."""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / '.env')

def _env_path(var_name: str, default: Path) -> Path:
    raw = os.environ.get(var_name, "").strip()
    return Path(raw).expanduser().resolve() if raw else default


BASE_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = BASE_DIR / "backend"
DATA_DIR = _env_path("TRUTHLENS_DATA_DIR", BASE_DIR / "data")
IMAGES_DIR = DATA_DIR / "images"
MULTIMODAL_DIR = DATA_DIR / "multimodal"
UPLOADS_DIR = _env_path("TRUTHLENS_UPLOADS_DIR", DATA_DIR / "uploads")
ARTIFACTS_DIR = _env_path("TRUTHLENS_ARTIFACTS_DIR", DATA_DIR / "artifacts")
XAI_ARTIFACTS_DIR = ARTIFACTS_DIR / "xai"
CHECKPOINTS_DIR = _env_path("TRUTHLENS_CHECKPOINTS_DIR", BACKEND_DIR / "checkpoints")
REPORTS_DIR = _env_path("TRUTHLENS_REPORTS_DIR", BASE_DIR / "reports")
DB_PATH = _env_path("TRUTHLENS_DB_PATH", DATA_DIR / "truthlens.db")

RANDOM_SEED = 42
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

MAX_UPLOAD_MB = int(os.environ.get("TRUTHLENS_MAX_UPLOAD_MB", "150"))
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_ARCHIVE_EXTENSIONS = {".zip"}

# Three-class prediction system: REAL / FAKE / UNCERTAIN
LABELS = ("REAL", "FAKE", "UNCERTAIN")
BINARY_LABEL_TO_ID = {"REAL": 0, "FAKE": 1}
ID_TO_BINARY_LABEL = {0: "REAL", 1: "FAKE"}

# Default abstention & consensus thresholds
DEFAULT_ABSTENTION_THRESHOLD = 0.62
DEFAULT_CONSENSUS_DISAGREEMENT_MARGIN = 0.25

# Four Image Deepfake Detection Models (Strictly CNN Only â€” No ViT)
IMAGE_MODELS = [
    {
        "id": "xception",
        "name": "XceptionNet",
        "family": "Depthwise Separable CNN",
        "backbone_id": "xception",
        "checkpoint_file": "image/xception.pt",
        "input_size": 299,
        "description": "Depthwise separable convolutions widely benchmarked on FaceForensics++ facial manipulation.",
    },
    {
        "id": "efficientnet_b0",
        "name": "EfficientNet-B0",
        "family": "Compound-Scaled CNN",
        "backbone_id": "efficientnet_b0",
        "checkpoint_file": "image/efficientnet_b0.pt",
        "input_size": 224,
        "description": "Mobile inverted bottleneck CNN with compound width, depth, and resolution scaling.",
    },
    {
        "id": "resnet50",
        "name": "ResNet-50",
        "family": "Residual CNN",
        "backbone_id": "resnet50",
        "checkpoint_file": "image/resnet50.pt",
        "input_size": 224,
        "description": "50-layer residual network fine-tuned for spatial forgery & blending boundary artifacts.",
    },
    {
        "id": "densenet121",
        "name": "DenseNet-121",
        "family": "Densely Connected CNN",
        "backbone_id": "densenet121",
        "checkpoint_file": "image/densenet121.pt",
        "input_size": 224,
        "description": "121-layer densely connected convolutional network capturing multi-scale spatial forgery features.",
    },
]

# Five Text Fake Content Detection Models (4 Transformers + 1 Traditional ML Baseline)
TEXT_MODELS = [
    {
        "id": "bert",
        "name": "BERT",
        "architecture": "bert-base-uncased Â· Transformer Encoder",
        "model_category": "Transformer NLP",
        "backbone_id": "bert-base-uncased",
        "checkpoint_file": "text/bert",
        "description": "Bidirectional Encoder Representations from Transformers fine-tuned for binary real vs fake text classification.",
    },
    {
        "id": "roberta",
        "name": "RoBERTa",
        "architecture": "roberta-base Â· Robustly Optimized BERT",
        "model_category": "Transformer NLP",
        "backbone_id": "roberta-base",
        "checkpoint_file": "text/roberta",
        "description": "Dynamic-masked Transformer encoder pre-trained on large corpora for deceptive phrasing detection.",
    },
    {
        "id": "distilbert",
        "name": "DistilBERT",
        "architecture": "distilbert-base-uncased Â· Distilled Transformer",
        "model_category": "Transformer NLP",
        "backbone_id": "distilbert-base-uncased",
        "checkpoint_file": "text/distilbert",
        "description": "Lightweight 6-layer distilled BERT architecture balancing inference latency and semantic representation.",
    },
    {
        "id": "deberta_v3",
        "name": "DeBERTa-v3",
        "architecture": "microsoft/deberta-v3-base Â· Disentangled Attention",
        "model_category": "Transformer NLP",
        "backbone_id": "microsoft/deberta-v3-base",
        "checkpoint_file": "text/deberta_v3",
        "description": "Disentangled relative attention Transformer with ELECTRA-style pre-training for subtle misinformation cues.",
    },
    {
        "id": "tfidf_logreg",
        "name": "TF-IDF + Logistic Regression",
        "architecture": "TfidfVectorizer + LogisticRegression Â· Linear Classifier",
        "model_category": "Traditional ML Baseline",
        "backbone_id": "sklearn_tfidf_logreg",
        "checkpoint_file": "text/tfidf_logreg.joblib",
        "description": "Classical n-gram TF-IDF feature baseline with L2-regularized Logistic Regression for lexical benchmarking.",
    },
]

# Three Multimodal Fusion Strategies (Phase 7)
FUSION_MODELS = [
    {
        "id": "late_fusion",
        "name": "Late Probability Fusion",
        "architecture": "Calibrated Probability Meta-Learner + Configurable Weighting",
        "checkpoint_file": "fusion/late_fusion_meta.joblib",
        "description": "Combines verified text and CNN image probabilities using a trained logistic meta-classifier or validation-performance-weighted fallback.",
    },
]

CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "TRUTHLENS_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]


def get_device() -> str:
    """Resolve torch computation device safely without forcing torch import at config load."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def ensure_directories() -> None:
    """Ensure required runtime directories exist."""
    for folder in (
        DATA_DIR,
        IMAGES_DIR,
        MULTIMODAL_DIR,
        UPLOADS_DIR,
        ARTIFACTS_DIR,
        XAI_ARTIFACTS_DIR,
        CHECKPOINTS_DIR,
        CHECKPOINTS_DIR / "image",
        CHECKPOINTS_DIR / "text",
        CHECKPOINTS_DIR / "fusion",
        REPORTS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def get_gemini_api_key() -> str | None:
    """Read Gemini API key from environment without exposing it."""
    return os.environ.get("GEMINI_API_KEY")


