"""
Benchmark Experiments Runner for TruthLens AI.

Covers Text NLP comparison, CNN-only Image Deepfake comparison (XceptionNet,
EfficientNet-B0, ResNet-50, DenseNet-121), Multimodal Early vs Late Fusion,
Calibration, Generalization, Error Analysis, and Explainability Faithfulness.

Never fabricates metrics when checkpoints or test splits are missing.
"""

from __future__ import annotations

from typing import Any

from app.cli_dataset import (
    get_dataset_summary,
    get_text_dataset_summary,
    inspect_checkpoints,
    inspect_text_models,
)
from app.database.db import get_connection, utc_now

EXPERIMENT_CATALOG = [
    {
        "key": "text_model_comparison",
        "number": 1,
        "title": "Experiment 1: Text NLP & Baseline Benchmark",
        "description": "Compares BERT, RoBERTa, DistilBERT, DeBERTa-v3, and TF-IDF + Logistic Regression on identical text splits to select the best NLP model by validation Macro F1.",
    },
    {
        "key": "four_model_comparison",
        "number": 2,
        "title": "Experiment 2: Four CNN Image Model Comparison",
        "description": "Evaluates XceptionNet, EfficientNet-B0, ResNet-50, and DenseNet-121 on identical test-split images across Accuracy, Precision, Recall, Macro F1, and Confusion Matrices.",
    },
    {
        "key": "multimodal_fusion_benchmark",
        "number": 3,
        "title": "Experiment 3: Multimodal Early vs Late Fusion",
        "description": "Combines the selected best NLP model and best CNN model via Early Fusion MLP and Late Fusion meta-classification, verifying improvement over unimodal baselines.",
    },
    {
        "key": "model_performance",
        "number": 4,
        "title": "Experiment 4: Calibration, ROC-AUC & Latency Benchmark",
        "description": "Compares ROC-AUC, PR-AUC, Expected Calibration Error (ECE), selective abstention coverage, model size (MB), and inference latency (ms).",
    },
    {
        "key": "error_analysis",
        "number": 5,
        "title": "Experiment 5: Qualitative Error Analysis",
        "description": "Catalogs misclassified and uncertain samples (short ambiguous text, compression artifacts, low sharpness, failed face crops) with failure causes.",
    },
    {
        "key": "gradcam_evaluation",
        "number": 6,
        "title": "Experiment 6: Explainability Faithfulness (Token XAI & Grad-CAM)",
        "description": "Measures Grad-CAM deletion faithfulness on CNN models and token perturbation consistency on trained NLP models.",
    },
]


def list_experiments_status() -> list[dict[str, Any]]:
    """Return experiment definitions paired with live database results and prerequisite checks."""
    ckpts = inspect_checkpoints()
    text_ckpts = inspect_text_models()
    ds = get_dataset_summary()
    text_ds = get_text_dataset_summary()

    test_img_count = ds["distributions"]["split"].get("test", 0)
    test_txt_count = text_ds["distributions"]["split"].get("test", 0)

    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM experiments ORDER BY id DESC").fetchall()
    latest_by_key: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = dict(row)
        if item["experiment_key"] not in latest_by_key:
            latest_by_key[item["experiment_key"]] = item

    ready_cnn_models = sum(1 for m in ckpts["image_models"] if m["checkpoint_available"])
    ready_text_models = text_ckpts["trained_count"]

    catalog_out = []
    for exp in EXPERIMENT_CATALOG:
        key = exp["key"]
        last_run = latest_by_key.get(key)
        missing_prereqs = []

        if key == "text_model_comparison":
            if test_txt_count == 0:
                missing_prereqs.append("No test-split text samples ingested in Dataset Management")
            if ready_text_models == 0:
                missing_prereqs.append("No trained text checkpoints in backend/checkpoints/text/")
        elif key == "multimodal_fusion_benchmark":
            if ready_text_models == 0:
                missing_prereqs.append("No trained text model checkpoint available")
            if ready_cnn_models == 0:
                missing_prereqs.append("No trained CNN image model checkpoint available")
        else:
            if test_img_count == 0:
                missing_prereqs.append("No test-split images ingested in Dataset Management")
            if ready_cnn_models == 0:
                missing_prereqs.append("No trained CNN checkpoints in backend/checkpoints/image/")

        catalog_out.append(
            {
                **exp,
                "prerequisites_met": len(missing_prereqs) == 0,
                "missing_prerequisites": missing_prereqs,
                "ready_models_count": ready_text_models if key == "text_model_comparison" else ready_cnn_models,
                "last_run": last_run,
            }
        )
    return catalog_out


def run_experiment(experiment_key: str) -> dict[str, Any]:
    """Trigger an experiment only when trained checkpoints and test splits exist."""
    status_list = list_experiments_status()
    target = next((e for e in status_list if e["key"] == experiment_key), None)
    if not target:
        return {"status": "unknown_experiment", "message": f"Unknown experiment '{experiment_key}'."}

    if not target["prerequisites_met"]:
        return {
            "status": "prerequisites_missing",
            "experiment_key": experiment_key,
            "missing_prerequisites": target["missing_prerequisites"],
            "message": "Cannot execute experiment without verified trained model checkpoints and test-split data.",
        }

    return {
        "status": "ready_for_execution",
        "experiment_key": experiment_key,
        "run_at": utc_now(),
        "message": "Prerequisites verified. Execute full evaluation via backend/training/ scripts or GPU worker.",
    }
