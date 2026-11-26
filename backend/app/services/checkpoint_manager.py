"""
Checkpoint & Versioned Artifact Manifest Manager for TruthLens AI.

Pure Python 3.10+ stdlib so both FastAPI and cli_dataset.py can inspect,
validate, and read/write checkpoint manifests without forcing torch imports.

Weights remain strictly on disk under:
  - backend/checkpoints/text/<model_id>/   (Transformer checkpoints)
  - backend/checkpoints/text/tfidf_logreg.joblib
  - backend/checkpoints/image/<model_id>.pt
SQLite stores only paths, versions, configurations, and evaluation metrics.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import CHECKPOINTS_DIR, IMAGE_MODELS, TEXT_MODELS, ensure_directories

TEXT_MODEL_MAP = {m["id"]: m for m in TEXT_MODELS}
IMAGE_MODEL_MAP = {m["id"]: m for m in IMAGE_MODELS}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_checkpoint_path(model_id: str, modality: str) -> Path:
    """Resolve canonical disk path for a Text or Image CNN checkpoint."""
    ensure_directories()
    if modality == "text" and model_id in TEXT_MODEL_MAP:
        return CHECKPOINTS_DIR / TEXT_MODEL_MAP[model_id]["checkpoint_file"]
    if modality == "image" and model_id in IMAGE_MODEL_MAP:
        return CHECKPOINTS_DIR / IMAGE_MODEL_MAP[model_id]["checkpoint_file"]
    raise ValueError(f"Unknown model_id='{model_id}' for modality='{modality}'.")


def get_manifest_path(checkpoint_path: Path) -> Path:
    """
    Resolve companion manifest JSON path:
    - Directory checkpoint (HuggingFace Transformers): <dir>/checkpoint_manifest.json
    - File checkpoint (.pt / .joblib): <file>.manifest.json
    """
    if checkpoint_path.suffix:
        return checkpoint_path.with_name(f"{checkpoint_path.name}.manifest.json")
    return checkpoint_path / "checkpoint_manifest.json"


def inspect_checkpoint_artifact(checkpoint_path: Path) -> tuple[bool, float | None]:
    """Check whether a saved file or Transformer checkpoint directory exists and is non-empty."""
    if checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0:
        return True, round(checkpoint_path.stat().st_size / (1024 * 1024), 3)
    if checkpoint_path.is_dir():
        files = [
            p
            for p in checkpoint_path.rglob("*")
            if p.is_file() and p.stat().st_size > 0 and p.name != "checkpoint_manifest.json"
        ]
        if files:
            total_bytes = sum(p.stat().st_size for p in files)
            return True, round(total_bytes / (1024 * 1024), 3)
    return False, None


def read_checkpoint_manifest(model_id: str, modality: str) -> dict[str, Any] | None:
    """Read companion manifest JSON if present on disk."""
    try:
        ckpt_path = get_checkpoint_path(model_id, modality)
    except ValueError:
        return None
    manifest_path = get_manifest_path(ckpt_path)
    if not manifest_path.is_file():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_checkpoint_manifest(
    *,
    model_id: str,
    modality: str,
    architecture: str,
    dataset_name: str,
    model_version: str = "v1.0.0",
    training_config: dict[str, Any] | None = None,
    val_metrics: dict[str, Any] | None = None,
    test_metrics: dict[str, Any] | None = None,
    param_count: int | None = None,
    checkpoint_path: str | Path | None = None,
) -> Path:
    """Write versioned checkpoint manifest JSON next to saved weights on disk."""
    ckpt_path = Path(checkpoint_path) if checkpoint_path else get_checkpoint_path(model_id, modality)
    if not ckpt_path.suffix:
        ckpt_path.mkdir(parents=True, exist_ok=True)
    else:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    exists, size_mb = inspect_checkpoint_artifact(ckpt_path)
    manifest_path = get_manifest_path(ckpt_path)
    existing: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    payload = {
        "model_id": model_id,
        "modality": modality,
        "architecture": architecture,
        "model_version": model_version or existing.get("model_version") or "v1.0.0",
        "dataset_name": dataset_name,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_verified": exists,
        "model_size_mb": size_mb,
        "param_count": param_count if param_count is not None else existing.get("param_count"),
        "training_config": training_config if training_config is not None else existing.get("training_config"),
        "val_metrics": val_metrics if val_metrics is not None else existing.get("val_metrics"),
        "test_metrics": test_metrics if test_metrics is not None else existing.get("test_metrics"),
        "created_at": existing.get("created_at") or _utc_now(),
        "updated_at": _utc_now(),
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path
