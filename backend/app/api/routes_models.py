"""FastAPI system health, unified model registry, best-model selection, and training job routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.cli_dataset import get_dashboard_overview, inspect_checkpoints, inspect_text_models
from app.config import get_device
from app.database.db import get_all_model_metadata, get_connection, get_prediction_history
from app.services.model_registry import (
    get_best_models_payload,
    get_comparison_payload,
    get_image_models_registry,
    get_unified_registry,
    list_training_jobs,
    select_best_model_for_modality,
    submit_training_job,
)
from app.services.multimodal_fusion_service import multimodal_fusion_service

router = APIRouter(tags=["models-and-health"])


class BestModelSelectRequest(BaseModel):
    modality: str = Field(..., pattern="^(text|image)$")
    model_id: Optional[str] = None


class TextTrainingConfigRequest(BaseModel):
    models: list[str] = Field(default_factory=lambda: ["tfidf_logreg", "bert", "roberta", "distilbert", "deberta_v3"])
    dataset_id: Optional[str] = None
    dataset_name: Optional[str] = None
    epochs: int = Field(default=3, ge=1, le=50)
    batch_size: int = Field(default=16, ge=1, le=256)
    learning_rate: float = Field(default=2e-5, gt=0.0, le=1.0)
    max_length: int = Field(default=256, ge=32, le=512)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=0.5)
    early_stopping_patience: int = Field(default=2, ge=1, le=10)
    fp16: bool = True
    random_seed: int = 42
    model_version: str = "v1.0.0"


class ImageTrainingConfigRequest(BaseModel):
    models: list[str] = Field(default_factory=lambda: ["xception", "efficientnet_b0", "resnet50", "densenet121"])
    dataset_id: Optional[str] = None
    dataset_name: Optional[str] = None
    epochs: int = Field(default=8, ge=1, le=100)
    batch_size: int = Field(default=16, ge=1, le=256)
    learning_rate: float = Field(default=1e-4, gt=0.0, le=1.0)
    weight_decay: float = Field(default=1e-4, ge=0.0, le=1.0)
    early_stopping_patience: int = Field(default=2, ge=1, le=15)
    use_class_weights: bool = True
    use_face_crop: bool = True
    fp16: bool = True
    random_seed: int = 42
    model_version: str = "v1.0.0"


@router.get("/health")
@router.get("/api/health")
def health():
    """Report FastAPI health, SQLite connectivity, device, and checkpoint readiness."""
    image_ckpts = inspect_checkpoints()
    text_ckpts = inspect_text_models()
    fusion_ckpts = multimodal_fusion_service.get_fusion_status()

    sqlite_ok = False
    experiments_count = 0
    history_count = 0
    with get_connection() as conn:
        sqlite_ok = conn.execute("SELECT 1").fetchone()[0] == 1
        experiments_count = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        history_count = conn.execute("SELECT COUNT(*) FROM detection_history").fetchone()[0]

    return {
        "status": "ok",
        "backend": "python_fastapi",
        "phase": "phase_5_6_training_infrastructure",
        "sqlite_connected": sqlite_ok,
        "device": get_device(),
        "trained_checkpoints": image_ckpts["trained_count"],
        "total_models": image_ckpts["total_models"],
        "checkpoint_summary": {
            "nlp_trained": text_ckpts["trained_count"],
            "nlp_total": text_ckpts["total_models"],
            "cnn_trained": image_ckpts["trained_count"],
            "cnn_total": image_ckpts["total_models"],
            "fusion_trained": sum(1 for f in fusion_ckpts if f["checkpoint_available"]),
            "fusion_total": len(fusion_ckpts),
        },
        "sqlite_stats": {
            "experiments_logged": experiments_count,
            "predictions_logged": history_count,
        },
    }


@router.get("/models")
@router.get("/api/models")
def list_all_models():
    """Return CNN image models, NLP text models, fusion strategies, and SQLite model metadata."""
    reg = get_unified_registry()
    return {
        "image_models": reg["image_models"],
        "trained_count": reg["image_trained_count"],
        "total_models": reg["image_total_models"],
        "best_image_model": reg["best_image_model"],
        "text_models": reg["text_models"],
        "text_trained_count": reg["text_trained_count"],
        "text_total_models": reg["text_total_models"],
        "best_text_model": reg["best_text_model"],
        "fusion_models": reg["fusion_models"],
        "sqlite_model_metadata": get_all_model_metadata(),
    }


@router.get("/registry")
@router.get("/api/registry")
def unified_registry():
    """Return complete unified model registry (5 Text + 4 Image CNNs + 2 Fusion + environment status)."""
    return get_unified_registry()


@router.get("/models/image")
@router.get("/api/models/image")
def list_image_models():
    """Return all 4 CNN image models (NO ViT) with validation and test metrics."""
    return get_image_models_registry()


@router.get("/models/comparison")
@router.get("/api/models/comparison")
def model_comparison():
    """Return side-by-side comparison metrics for Text and Image models separately."""
    return get_comparison_payload()


@router.get("/models/best")
@router.get("/api/models/best")
def best_models():
    """Return independent best Text model and best Image CNN model (Validation Macro F1)."""
    return get_best_models_payload()


@router.post("/models/best/select")
@router.post("/api/models/best/select")
def select_best_model(req: BestModelSelectRequest):
    """Select an explicit trained model or compute best by Validation Macro F1."""
    try:
        return select_best_model_for_modality(req.modality, req.model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/training/text")
@router.post("/api/training/text")
def submit_text_training(req: TextTrainingConfigRequest):
    """Submit and persist a Text NLP training configuration & reproducible CLI job."""
    try:
        return submit_training_job("text", req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/training/image")
@router.post("/api/training/image")
def submit_image_training(req: ImageTrainingConfigRequest):
    """Submit and persist an Image CNN training configuration & reproducible CLI job."""
    try:
        return submit_training_job("image", req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/training/jobs")
@router.get("/api/training/jobs")
def get_training_jobs(modality: Optional[str] = None, limit: int = 30):
    """Return persisted training configurations and job history from SQLite."""
    return list_training_jobs(modality=modality, limit=limit)


@router.get("/history")
@router.get("/api/history")
def detection_history(limit: int = 25):
    """Return recent detection predictions stored in SQLite."""
    safe_limit = max(1, min(limit, 100))
    return {"history": get_prediction_history(limit=safe_limit)}


@router.get("/overview")
@router.get("/api/overview")
def overview():
    return get_dashboard_overview()
