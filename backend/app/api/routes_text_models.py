"""FastAPI routes for Module A Text Models Registry (4 NLP Transformers + TF-IDF Baseline)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.cli_dataset import inspect_text_models

router = APIRouter(tags=["text-models"])


@router.get("/text-models")
@router.get("/api/text-models")
def get_text_models():
    """Return all 5 registered text models with real SQLite status, dataset, and evaluation metrics."""
    return inspect_text_models()


@router.get("/text-models/{model_id}")
@router.get("/api/text-models/{model_id}")
def get_text_model_detail(model_id: str):
    """Return detailed status and metrics for a single text model."""
    registry = inspect_text_models()
    match = next((m for m in registry["text_models"] if m["id"] == model_id), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"Unknown text model '{model_id}'.")
    return match
