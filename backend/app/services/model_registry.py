"""
Unified Model Registry & Training Job Persistence Service for TruthLens AI.

Pure Python 3.10+ stdlib so both FastAPI and cli_dataset.py share the exact same
source of truth without requiring PyTorch/Transformers at import time.

Enforces:
- 5 Text models: BERT, RoBERTa, DistilBERT, DeBERTa-v3, TF-IDF + Logistic Regression
- 4 Image CNN models ONLY: XceptionNet, EfficientNet-B0, ResNet-50, DenseNet-121 (NO ViT)
- Strict separation of validation metrics (used for checkpoint saving & best selection)
  and held-out test metrics (reported independently, never used for selection)
- Independent Text vs Image best-model selection (never cross-modality comparison)
- Zero fabricated accuracies or synthetic completed training jobs
"""

from __future__ import annotations

import importlib.util
import json
import shlex
from typing import Any
import uuid

from app.config import CHECKPOINTS_DIR, FUSION_MODELS, IMAGE_MODELS, RANDOM_SEED, TEXT_MODELS
from app.database.db import get_connection, init_db, utc_now
from app.services.checkpoint_manager import inspect_checkpoint_artifact, read_checkpoint_manifest

TEXT_MODEL_MAP = {m["id"]: m for m in TEXT_MODELS}
IMAGE_MODEL_MAP = {m["id"]: m for m in IMAGE_MODELS}

ALLOWED_STATUSES = {"Not Trained", "Configured", "Training", "Trained", "Failed"}


def _safe_json_loads(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def check_ml_environment() -> dict[str, Any]:
    """Detect available Python ML libraries cleanly using importlib without importing heavy packages."""
    packages = {
        "torch": importlib.util.find_spec("torch") is not None,
        "torchvision": importlib.util.find_spec("torchvision") is not None,
        "timm": importlib.util.find_spec("timm") is not None,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "sklearn": importlib.util.find_spec("sklearn") is not None,
        "joblib": importlib.util.find_spec("joblib") is not None,
        "cv2": importlib.util.find_spec("cv2") is not None,
        "PIL": importlib.util.find_spec("PIL") is not None,
        "pytorch_grad_cam": importlib.util.find_spec("pytorch_grad_cam") is not None,
    }
    text_ready = packages["torch"] and packages["transformers"] and packages["sklearn"]
    image_ready = packages["torch"] and packages["torchvision"] and packages["timm"] and packages["PIL"]
    return {
        "packages": packages,
        "text_training_ready": text_ready,
        "image_training_ready": image_ready,
        "tfidf_ready": packages["sklearn"] and packages["joblib"],
        "gradcam_ready": packages["pytorch_grad_cam"] and packages["cv2"],
    }


def _compact_metrics_summary(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    return {
        "dataset_name": row.get("dataset_name"),
        "split": row.get("split"),
        "model_version": row.get("model_version") or "v1.0.0",
        "accuracy": row.get("accuracy"),
        "precision_macro": row.get("precision_macro"),
        "recall_macro": row.get("recall_macro"),
        "f1_macro": row.get("f1_macro"),
        "f1_weighted": row.get("f1_weighted"),
        "precision_weighted": row.get("precision_weighted"),
        "recall_weighted": row.get("recall_weighted"),
        "roc_auc": row.get("roc_auc"),
        "pr_auc": row.get("pr_auc"),
        "ece": row.get("ece"),
        "train_time_sec": row.get("train_time_sec"),
        "inference_time_ms": row.get("inference_time_ms"),
        "model_size_mb": row.get("model_size_mb"),
        "param_count": row.get("param_count"),
        "confusion_matrix_json": row.get("confusion_matrix_json"),
        "loss_history_json": row.get("loss_history_json"),
        "per_class_json": row.get("per_class_json"),
        "evaluated_at": row.get("evaluated_at"),
    }


def record_model_status(
    model_id: str,
    modality: str,
    status: str,
    *,
    dataset_name: str | None = None,
    model_version: str | None = None,
    training_config: dict[str, Any] | None = None,
    error_message: str | None = None,
) -> None:
    """Update live training lifecycle status across model_metadata (and text_models for NLP)."""
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Allowed: {sorted(ALLOWED_STATUSES)}")

    init_db()
    now = utc_now()
    cfg_json = json.dumps(training_config, ensure_ascii=False) if training_config is not None else None
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE model_metadata
            SET status = ?,
                dataset_name = COALESCE(?, dataset_name),
                model_version = COALESCE(?, model_version),
                training_config_json = COALESCE(?, training_config_json),
                error_message = ?,
                updated_at = ?
            WHERE model_id = ?
            """,
            (status, dataset_name, model_version, cfg_json, error_message, now, model_id),
        )
        if modality == "text":
            txt_status = "Not Trained" if status == "Configured" else status
            conn.execute(
                """
                UPDATE text_models
                SET status = ?,
                    dataset_name = COALESCE(?, dataset_name),
                    error_message = ?,
                    updated_at = ?
                WHERE model_id = ?
                """,
                (txt_status, dataset_name, error_message, now, model_id),
            )
        conn.commit()


def save_evaluation_record(
    *,
    model_id: str,
    modality: str,
    dataset_name: str,
    split: str,
    metrics: dict[str, Any],
    train_time_sec: float | None = None,
    inference_time_ms: float | None = None,
    model_size_mb: float | None = None,
    param_count: int | None = None,
    history: list[dict[str, Any]] | None = None,
    checkpoint_path: str | None = None,
    model_version: str = "v1.0.0",
    training_config: dict[str, Any] | None = None,
) -> None:
    """
    Persist a genuine evaluation record ('val' or 'test') into model_evaluations
    and update val_metrics_json or test_metrics_json in model_metadata.
    """
    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be 'val' or 'test'.")

    init_db()
    now = utc_now()
    selective = metrics.get("selective_prediction") or {}
    cfg_json = json.dumps(training_config, ensure_ascii=False) if training_config is not None else None

    compact_summary = {
        "dataset_name": dataset_name,
        "split": split,
        "model_version": model_version,
        "accuracy": metrics.get("accuracy"),
        "precision_macro": metrics.get("precision_macro"),
        "recall_macro": metrics.get("recall_macro"),
        "f1_macro": metrics.get("f1_macro"),
        "f1_weighted": metrics.get("f1_weighted"),
        "precision_weighted": metrics.get("precision_weighted"),
        "recall_weighted": metrics.get("recall_weighted"),
        "roc_auc": metrics.get("roc_auc"),
        "pr_auc": metrics.get("pr_auc"),
        "ece": metrics.get("ece"),
        "train_time_sec": train_time_sec,
        "inference_time_ms": inference_time_ms,
        "model_size_mb": model_size_mb,
        "param_count": param_count,
        "confusion_matrix": metrics.get("confusion_matrix"),
        "per_class": metrics.get("per_class"),
        "evaluated_at": now,
    }

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO model_evaluations (
                model_id, dataset_name, split, accuracy, precision_macro, recall_macro,
                f1_macro, f1_weighted, precision_weighted, recall_weighted,
                roc_auc, pr_auc, train_time_sec, inference_time_ms, model_size_mb, param_count,
                ece, coverage, abstention_rate, confusion_matrix_json, loss_history_json,
                roc_curve_json, pr_curve_json, per_class_json, checkpoint_path,
                model_version, training_config_json, evaluated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_id,
                dataset_name,
                split,
                metrics.get("accuracy"),
                metrics.get("precision_macro"),
                metrics.get("recall_macro"),
                metrics.get("f1_macro"),
                metrics.get("f1_weighted"),
                metrics.get("precision_weighted"),
                metrics.get("recall_weighted"),
                metrics.get("roc_auc"),
                metrics.get("pr_auc"),
                train_time_sec,
                inference_time_ms,
                model_size_mb,
                param_count,
                metrics.get("ece"),
                selective.get("coverage"),
                selective.get("abstention_rate"),
                json.dumps(metrics.get("confusion_matrix")),
                json.dumps(history) if history is not None else None,
                json.dumps(metrics.get("roc_curve")),
                json.dumps(metrics.get("pr_curve")),
                json.dumps(metrics.get("per_class")),
                checkpoint_path,
                model_version,
                cfg_json,
                now,
            ),
        )

        col_name = "val_metrics_json" if split == "val" else "test_metrics_json"
        conn.execute(
            f"""
            UPDATE model_metadata
            SET {col_name} = ?,
                model_version = COALESCE(?, model_version),
                dataset_name = COALESCE(?, dataset_name),
                training_config_json = COALESCE(?, training_config_json),
                updated_at = ?
            WHERE model_id = ?
            """,
            (
                json.dumps(compact_summary, ensure_ascii=False),
                model_version,
                dataset_name,
                cfg_json,
                now,
                model_id,
            ),
        )
        conn.commit()


def _load_eval_splits() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return latest val, test, and any-split evaluation dicts keyed by model_id."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM model_evaluations ORDER BY evaluated_at DESC, id DESC"
        ).fetchall()

    val_map: dict[str, dict[str, Any]] = {}
    test_map: dict[str, dict[str, Any]] = {}
    latest_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = dict(row)
        mid = item["model_id"]
        if mid not in latest_map:
            latest_map[mid] = item
        if item.get("split") == "val" and mid not in val_map:
            val_map[mid] = item
        elif item.get("split") == "test" and mid not in test_map:
            test_map[mid] = item
    return val_map, test_map, latest_map


def _resolve_best_entry(entries: list[dict[str, Any]], *, prefer_category: str | None = None) -> dict[str, Any] | None:
    """
    Strictly select the best trained model for a single modality using VALIDATION Macro F1.
    Never uses test-split metrics for model selection, and never fabricates a winner before training.
    """
    trained = [m for m in entries if m["checkpoint_available"] and m["status"] == "Trained"]
    if not trained:
        return None

    # Honor explicit user selection if that model is actually trained & evaluated on val
    explicit = [m for m in trained if m.get("is_selected_best")]
    if explicit:
        chosen = explicit[0]
        val_m = chosen.get("validation_metrics") or {}
        if val_m.get("f1_macro") is not None:
            return {
                **chosen,
                "selection_reason": (
                    f"Selected '{chosen['name']}' (explicitly pinned; validation Macro F1 = "
                    f"{float(val_m['f1_macro']) * 100:.2f}%)."
                ),
            }
        return {
            **chosen,
            "selection_reason": f"Selected trained checkpoint '{chosen['name']}' (explicitly pinned).",
        }

    candidates = trained
    if prefer_category:
        cat_matches = [m for m in trained if m.get("model_category") == prefer_category]
        if cat_matches:
            candidates = cat_matches

    evaluated_val = [
        m for m in candidates
        if m.get("validation_metrics") and m["validation_metrics"].get("f1_macro") is not None
    ]
    if evaluated_val:
        chosen = max(evaluated_val, key=lambda m: float(m["validation_metrics"]["f1_macro"] or 0.0))
        return {
            **chosen,
            "selection_reason": (
                f"Selected '{chosen['name']}' by highest validation Macro F1 "
                f"({float(chosen['validation_metrics']['f1_macro']) * 100:.2f}%)."
            ),
        }

    # If prefer_category had trained weights but no val eval, check all trained with val eval
    any_val = [
        m for m in trained
        if m.get("validation_metrics") and m["validation_metrics"].get("f1_macro") is not None
    ]
    if any_val:
        chosen = max(any_val, key=lambda m: float(m["validation_metrics"]["f1_macro"] or 0.0))
        return {
            **chosen,
            "selection_reason": (
                f"Selected '{chosen['name']}' by highest validation Macro F1 "
                f"({float(chosen['validation_metrics']['f1_macro']) * 100:.2f}%)."
            ),
        }

    chosen = candidates[0]
    return {
        **chosen,
        "selection_reason": (
            f"Selected trained checkpoint '{chosen['name']}' (validation Macro F1 evaluation pending)."
        ),
    }


def get_text_models_registry(prefer_transformers: bool = True) -> dict[str, Any]:
    """Return all 5 text models (4 NLP Transformers + TF-IDF baseline) with val/test separation."""
    init_db()
    with get_connection() as conn:
        txt_rows = {r["model_id"]: dict(r) for r in conn.execute("SELECT * FROM text_models").fetchall()}
        meta_rows = {r["model_id"]: dict(r) for r in conn.execute("SELECT * FROM model_metadata WHERE modality = 'text'").fetchall()}

    val_map, test_map, latest_map = _load_eval_splits()
    entries: list[dict[str, Any]] = []

    for item in TEXT_MODELS:
        mid = item["id"]
        txt_row = txt_rows.get(mid, {})
        meta_row = meta_rows.get(mid, {})
        ckpt_path = CHECKPOINTS_DIR / item["checkpoint_file"]
        ckpt_exists, disk_size_mb = inspect_checkpoint_artifact(ckpt_path)
        manifest = read_checkpoint_manifest(mid, "text")

        raw_status = meta_row.get("status") or txt_row.get("status") or "Not Trained"
        if raw_status == "Training":
            status = "Training"
        elif raw_status == "Failed":
            status = "Failed"
        elif ckpt_exists:
            status = "Trained"
        elif raw_status == "Configured":
            status = "Configured"
        else:
            status = "Not Trained"

        val_row = _compact_metrics_summary(val_map.get(mid))
        test_row = _compact_metrics_summary(test_map.get(mid))
        # For display compatibility when only one split exists yet
        compat_metrics = test_row or val_row or _compact_metrics_summary(latest_map.get(mid))

        dataset_name = (
            (val_row.get("dataset_name") if val_row else None)
            or (test_row.get("dataset_name") if test_row else None)
            or (manifest.get("dataset_name") if manifest else None)
            or meta_row.get("dataset_name")
            or txt_row.get("dataset_name")
        )
        training_config = _safe_json_loads(meta_row.get("training_config_json")) or (
            manifest.get("training_config") if manifest else None
        )
        model_version = (
            (manifest.get("model_version") if manifest else None)
            or meta_row.get("model_version")
            or "v1.0.0"
        )
        param_count = (
            (val_row or {}).get("param_count")
            or (test_row or {}).get("param_count")
            or (manifest.get("param_count") if manifest else None)
        )

        entries.append(
            {
                "id": mid,
                "name": item["name"],
                "architecture": item["architecture"],
                "model_category": item["model_category"],
                "backbone_id": item["backbone_id"],
                "checkpoint_file": item["checkpoint_file"],
                "checkpoint_path": str(ckpt_path),
                "checkpoint_available": ckpt_exists,
                "status": status,
                "model_version": model_version,
                "dataset": dataset_name,
                "error_message": meta_row.get("error_message") or txt_row.get("error_message"),
                "size_mb": disk_size_mb if disk_size_mb is not None else (val_row or {}).get("model_size_mb"),
                "param_count": param_count,
                "modality": "text",
                "description": item["description"],
                "training_config": training_config,
                "validation_metrics": val_row,
                "test_metrics": test_row,
                "metrics": compat_metrics,
                "is_selected_best": bool(meta_row.get("is_selected_best")),
                "updated_at": meta_row.get("updated_at") or txt_row.get("updated_at"),
            }
        )

    best_text = _resolve_best_entry(entries, prefer_category="Transformer NLP" if prefer_transformers else None)
    trained_count = sum(1 for e in entries if e["status"] == "Trained")

    return {
        "text_models": entries,
        "trained_count": trained_count,
        "total_models": len(entries),
        "best_text_model": best_text,
    }


def get_image_models_registry() -> dict[str, Any]:
    """Return all 4 required CNN image models (NO ViT) with val/test separation."""
    init_db()
    with get_connection() as conn:
        meta_rows = {r["model_id"]: dict(r) for r in conn.execute("SELECT * FROM model_metadata WHERE modality = 'image'").fetchall()}

    val_map, test_map, latest_map = _load_eval_splits()
    entries: list[dict[str, Any]] = []

    for item in IMAGE_MODELS:
        mid = item["id"]
        meta_row = meta_rows.get(mid, {})
        ckpt_path = CHECKPOINTS_DIR / item["checkpoint_file"]
        ckpt_exists, disk_size_mb = inspect_checkpoint_artifact(ckpt_path)
        manifest = read_checkpoint_manifest(mid, "image")

        raw_status = meta_row.get("status") or "Not Trained"
        if raw_status == "Training":
            status = "Training"
        elif raw_status == "Failed":
            status = "Failed"
        elif ckpt_exists:
            status = "Trained"
        elif raw_status == "Configured":
            status = "Configured"
        else:
            status = "Not Trained"

        val_row = _compact_metrics_summary(val_map.get(mid))
        test_row = _compact_metrics_summary(test_map.get(mid))
        compat_metrics = test_row or val_row or _compact_metrics_summary(latest_map.get(mid))

        dataset_name = (
            (val_row.get("dataset_name") if val_row else None)
            or (test_row.get("dataset_name") if test_row else None)
            or (manifest.get("dataset_name") if manifest else None)
            or meta_row.get("dataset_name")
        )
        training_config = _safe_json_loads(meta_row.get("training_config_json")) or (
            manifest.get("training_config") if manifest else None
        )
        model_version = (
            (manifest.get("model_version") if manifest else None)
            or meta_row.get("model_version")
            or "v1.0.0"
        )
        param_count = (
            (val_row or {}).get("param_count")
            or (test_row or {}).get("param_count")
            or (manifest.get("param_count") if manifest else None)
        )

        entries.append(
            {
                "id": mid,
                "name": item["name"],
                "family": item["family"],
                "architecture": item["family"],
                "backbone_id": item["backbone_id"],
                "input_size": item["input_size"],
                "checkpoint_file": item["checkpoint_file"],
                "checkpoint_path": str(ckpt_path),
                "checkpoint_available": ckpt_exists,
                "status": status,
                "legacy_status": "checkpoint_ready" if ckpt_exists else "model_not_trained",
                "model_version": model_version,
                "dataset": dataset_name,
                "error_message": meta_row.get("error_message"),
                "size_mb": disk_size_mb if disk_size_mb is not None else (val_row or {}).get("model_size_mb"),
                "param_count": param_count,
                "modality": "image",
                "description": item["description"],
                "training_config": training_config,
                "validation_metrics": val_row,
                "test_metrics": test_row,
                "metrics": compat_metrics,
                "is_selected_best": bool(meta_row.get("is_selected_best")),
                "updated_at": meta_row.get("updated_at"),
            }
        )

    best_image = _resolve_best_entry(entries)
    trained_count = sum(1 for e in entries if e["status"] == "Trained")

    return {
        "image_models": entries,
        "trained_count": trained_count,
        "total_models": len(entries),
        "best_image_model": best_image,
        "architecture_policy": "CNN only (XceptionNet, EfficientNet-B0, ResNet-50, DenseNet-121). Vision Transformers prohibited.",
    }


def get_unified_registry() -> dict[str, Any]:
    """Return the complete unified registry for Text (5), Image CNNs (4), Fusion (2), and ML environment status."""
    text_reg = get_text_models_registry()
    img_reg = get_image_models_registry()
    fusion_entries = []
    for item in FUSION_MODELS:
        ckpt_path = CHECKPOINTS_DIR / item["checkpoint_file"]
        exists, size_mb = inspect_checkpoint_artifact(ckpt_path)
        fusion_entries.append(
            {
                **item,
                "modality": "fusion",
                "checkpoint_path": str(ckpt_path),
                "checkpoint_available": exists,
                "status": "Trained" if exists else "Not Trained",
                "size_mb": size_mb,
            }
        )

    return {
        "text_models": text_reg["text_models"],
        "text_trained_count": text_reg["trained_count"],
        "text_total_models": text_reg["total_models"],
        "best_text_model": text_reg["best_text_model"],
        "image_models": img_reg["image_models"],
        "image_trained_count": img_reg["trained_count"],
        "image_total_models": img_reg["total_models"],
        "best_image_model": img_reg["best_image_model"],
        "fusion_models": fusion_entries,
        "environment": check_ml_environment(),
        "selection_policy": "Independent per modality using Validation Macro F1. Held-out test split is never used for selection.",
    }


def get_comparison_payload() -> dict[str, Any]:
    """Side-by-side comparison metrics for Text models and Image CNN models separately."""
    text_reg = get_text_models_registry()
    img_reg = get_image_models_registry()

    def _row(entry: dict[str, Any]) -> dict[str, Any]:
        val = entry.get("validation_metrics") or {}
        tst = entry.get("test_metrics") or {}
        return {
            "id": entry["id"],
            "name": entry["name"],
            "architecture": entry["architecture"],
            "status": entry["status"],
            "model_version": entry["model_version"],
            "dataset": entry["dataset"],
            "is_selected_best": entry["is_selected_best"],
            "val_f1_macro": val.get("f1_macro"),
            "val_accuracy": val.get("accuracy"),
            "test_accuracy": tst.get("accuracy"),
            "test_precision_macro": tst.get("precision_macro"),
            "test_recall_macro": tst.get("recall_macro"),
            "test_f1_macro": tst.get("f1_macro"),
            "test_f1_weighted": tst.get("f1_weighted"),
            "test_roc_auc": tst.get("roc_auc"),
            "test_pr_auc": tst.get("pr_auc"),
            "train_time_sec": val.get("train_time_sec") or tst.get("train_time_sec"),
            "inference_time_ms": tst.get("inference_time_ms") or val.get("inference_time_ms"),
            "size_mb": entry.get("size_mb"),
        }

    return {
        "text_comparison": {
            "models": [_row(m) for m in text_reg["text_models"]],
            "trained_count": text_reg["trained_count"],
            "total_models": text_reg["total_models"],
            "best_text_model": text_reg["best_text_model"],
        },
        "image_comparison": {
            "models": [_row(m) for m in img_reg["image_models"]],
            "trained_count": img_reg["trained_count"],
            "total_models": img_reg["total_models"],
            "best_image_model": img_reg["best_image_model"],
        },
        "note": "Text and Image models are evaluated and ranked strictly within their own modality using Validation Macro F1.",
    }


def get_best_models_payload() -> dict[str, Any]:
    """Return independent best Text model and best Image CNN model."""
    text_reg = get_text_models_registry()
    img_reg = get_image_models_registry()
    return {
        "best_text_model": text_reg["best_text_model"],
        "best_image_model": img_reg["best_image_model"],
        "text_trained_count": text_reg["trained_count"],
        "image_trained_count": img_reg["trained_count"],
        "selection_policy": "Validation Macro F1 (independent per modality; held-out test set untouched during selection).",
    }


def select_best_model_for_modality(modality: str, model_id: str | None = None) -> dict[str, Any]:
    """
    Pin an explicitly chosen trained model or auto-select the highest Validation Macro F1
    trained model for a modality ('text' or 'image').
    """
    if modality not in ("text", "image"):
        raise ValueError("modality must be 'text' or 'image'.")

    reg = get_text_models_registry() if modality == "text" else get_image_models_registry()
    entries = reg["text_models"] if modality == "text" else reg["image_models"]
    trained = [m for m in entries if m["checkpoint_available"] and m["status"] == "Trained"]
    if not trained:
        raise ValueError(f"No trained {modality} model checkpoints available on disk to select.")

    if model_id:
        match = next((m for m in trained if m["id"] == model_id), None)
        if not match:
            raise ValueError(f"Model '{model_id}' is not trained or does not belong to {modality} modality.")
        chosen = match
    else:
        evaluated = [
            m for m in trained
            if m.get("validation_metrics") and m["validation_metrics"].get("f1_macro") is not None
        ]
        if not evaluated:
            raise ValueError(
                f"Cannot select best {modality} model by validation Macro F1 because no validation evaluations have been recorded."
            )
        chosen = max(evaluated, key=lambda m: float(m["validation_metrics"]["f1_macro"] or 0.0))

    init_db()
    with get_connection() as conn:
        conn.execute("UPDATE model_metadata SET is_selected_best = 0 WHERE modality = ?", (modality,))
        conn.execute(
            "UPDATE model_metadata SET is_selected_best = 1, updated_at = ? WHERE model_id = ?",
            (utc_now(), chosen["id"]),
        )
        conn.commit()

    return get_best_models_payload()


def _resolve_dataset_for_training(modality: str, dataset_id: str | None, dataset_name: str | None) -> dict[str, Any]:
    """Verify the target dataset exists in SQLite and has train/val samples."""
    expected_type = "Text" if modality == "text" else "Image"
    sample_table = "text_samples" if modality == "text" else "image_samples"

    with get_connection() as conn:
        ds_row = None
        if dataset_id:
            r = conn.execute("SELECT * FROM dataset_registry WHERE dataset_id = ?", (dataset_id,)).fetchone()
            ds_row = dict(r) if r else None
        elif dataset_name:
            r = conn.execute(
                "SELECT * FROM dataset_registry WHERE dataset_name = ? AND dataset_type = ? ORDER BY created_at DESC LIMIT 1",
                (dataset_name, expected_type),
            ).fetchone()
            ds_row = dict(r) if r else None
        else:
            r = conn.execute(
                "SELECT * FROM dataset_registry WHERE dataset_type = ? ORDER BY created_at DESC LIMIT 1",
                (expected_type,),
            ).fetchone()
            ds_row = dict(r) if r else None

        if ds_row:
            if ds_row["dataset_type"] != expected_type:
                raise ValueError(
                    f"Dataset '{ds_row['dataset_name']}' is type '{ds_row['dataset_type']}', expected '{expected_type}'."
                )
            counts = conn.execute(
                f"SELECT COALESCE(split, 'unassigned') AS s, COUNT(*) AS c FROM {sample_table} WHERE dataset_id = ? OR (dataset_id IS NULL AND dataset_name = ?) GROUP BY COALESCE(split, 'unassigned')",
                (ds_row["dataset_id"], ds_row["dataset_name"]),
            ).fetchall()
            split_counts = {row["s"]: row["c"] for row in counts}
            return {
                "dataset_id": ds_row["dataset_id"],
                "dataset_name": ds_row["dataset_name"],
                "valid_samples": ds_row["valid_samples"],
                "split_counts": split_counts,
            }

        # Fallback check directly on sample table if legacy dataset exists
        where = "WHERE dataset_name = ?" if dataset_name else ""
        params = (dataset_name,) if dataset_name else ()
        rows = conn.execute(
            f"SELECT dataset_name, COALESCE(split, 'unassigned') AS s, COUNT(*) AS c FROM {sample_table} {where} GROUP BY dataset_name, COALESCE(split, 'unassigned')",
            params,
        ).fetchall()
        if not rows:
            raise ValueError(
                f"No ingested {expected_type} dataset found in SQLite. Upload a {expected_type} dataset in Dataset Management first."
            )
        target_name = dataset_name or rows[0]["dataset_name"]
        split_counts = {r["s"]: r["c"] for r in rows if r["dataset_name"] == target_name}
        return {
            "dataset_id": None,
            "dataset_name": target_name,
            "valid_samples": sum(split_counts.values()),
            "split_counts": split_counts,
        }


def submit_training_job(modality: str, config: dict[str, Any]) -> dict[str, Any]:
    """
    Validate and register a reproducible training configuration & job in SQLite.
    Never runs large-scale training or fabricates metrics inside AI Studio sandbox.
    """
    if modality not in ("text", "image"):
        raise ValueError("modality must be 'text' or 'image'.")

    init_db()
    valid_map = TEXT_MODEL_MAP if modality == "text" else IMAGE_MODEL_MAP
    raw_models = config.get("models") or list(valid_map.keys())
    if isinstance(raw_models, str):
        raw_models = [raw_models]
    model_ids = [m for m in raw_models if m in valid_map]
    if not model_ids:
        raise ValueError(f"No valid {modality} model IDs provided. Allowed: {list(valid_map.keys())}")

    ds_info = _resolve_dataset_for_training(modality, config.get("dataset_id"), config.get("dataset_name"))
    train_count = ds_info["split_counts"].get("train", 0)
    val_count = ds_info["split_counts"].get("val", 0)
    if train_count == 0 or val_count == 0:
        raise ValueError(
            f"Dataset '{ds_info['dataset_name']}' needs non-empty train and val splits "
            f"(found train={train_count}, val={val_count}). Run Split Dataset in Dataset Management first."
        )

    env = check_ml_environment()
    job_id = f"job_{modality}_{uuid.uuid4().hex[:10]}"
    epochs = int(config.get("epochs", 3 if modality == "text" else 8))
    batch_size = int(config.get("batch_size", 16))
    learning_rate = float(config.get("learning_rate", 2e-5 if modality == "text" else 1e-4))
    seed = int(config.get("random_seed", RANDOM_SEED))
    patience = int(config.get("early_stopping_patience", 2))
    fp16 = bool(config.get("fp16", True))
    model_version = str(config.get("model_version") or "v1.0.0").strip()

    if modality == "text":
        max_length = int(config.get("max_length", 256))
        warmup_ratio = float(config.get("warmup_ratio", 0.1))
        normalized_cfg = {
            "models": model_ids,
            "dataset_id": ds_info["dataset_id"],
            "dataset_name": ds_info["dataset_name"],
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "warmup_ratio": warmup_ratio,
            "early_stopping_patience": patience,
            "fp16": fp16,
            "random_seed": seed,
            "model_version": model_version,
        }
        cmd_parts = [
            "python",
            "backend/training/train_text_models.py",
            "--dataset-name",
            ds_info["dataset_name"],
            "--epochs",
            str(epochs),
            "--batch-size",
            str(batch_size),
            "--lr",
            str(learning_rate),
            "--max-length",
            str(max_length),
            "--warmup-ratio",
            str(warmup_ratio),
            "--patience",
            str(patience),
            "--seed",
            str(seed),
            "--model-version",
            model_version,
            "--job-id",
            job_id,
            "--models",
            *model_ids,
        ]
        if not fp16:
            cmd_parts.append("--no-fp16")
        deps_ready = env["text_training_ready"] if any(m != "tfidf_logreg" for m in model_ids) else env["tfidf_ready"]
        env_note = (
            "ML runtime verified locally. Execute the generated CLI command on your GPU worker / VS Code terminal to run training."
            if deps_ready
            else "Sandbox environment lacks GPU ML dependencies (torch/transformers/sklearn). Configuration saved; run the generated command in VS Code or Google Colab with GPU."
        )
    else:
        weight_decay = float(config.get("weight_decay", 1e-4))
        use_class_weights = bool(config.get("use_class_weights", True))
        use_face_crop = bool(config.get("use_face_crop", True))
        normalized_cfg = {
            "models": model_ids,
            "dataset_id": ds_info["dataset_id"],
            "dataset_name": ds_info["dataset_name"],
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "early_stopping_patience": patience,
            "use_class_weights": use_class_weights,
            "use_face_crop": use_face_crop,
            "fp16": fp16,
            "random_seed": seed,
            "model_version": model_version,
        }
        cmd_parts = [
            "python",
            "backend/training/train_image_cnns.py",
            "--dataset-name",
            ds_info["dataset_name"],
            "--epochs",
            str(epochs),
            "--batch-size",
            str(batch_size),
            "--lr",
            str(learning_rate),
            "--weight-decay",
            str(weight_decay),
            "--patience",
            str(patience),
            "--seed",
            str(seed),
            "--model-version",
            model_version,
            "--job-id",
            job_id,
            "--models",
            *model_ids,
        ]
        if not use_class_weights:
            cmd_parts.append("--no-class-weights")
        if not use_face_crop:
            cmd_parts.append("--no-face-crop")
        if not fp16:
            cmd_parts.append("--no-fp16")
        deps_ready = env["image_training_ready"]
        env_note = (
            "PyTorch/timm CNN runtime verified locally. Execute the generated CLI command on your GPU worker / VS Code terminal to train."
            if deps_ready
            else "Sandbox environment lacks GPU ML dependencies (torch/torchvision/timm). Configuration saved; run the generated command in VS Code or Google Colab with GPU."
        )

    cli_command = " ".join(shlex.quote(p) for p in cmd_parts)
    job_status = "configured_awaiting_gpu" if not deps_ready else "queued"
    now = utc_now()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO training_jobs (
                job_id, modality, model_ids_json, dataset_id, dataset_name,
                config_json, status, cli_command, environment_note, checkpoint_path,
                error_message, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
            """,
            (
                job_id,
                modality,
                json.dumps(model_ids),
                ds_info["dataset_id"],
                ds_info["dataset_name"],
                json.dumps(normalized_cfg, ensure_ascii=False),
                job_status,
                cli_command,
                env_note,
                now,
                now,
            ),
        )
        # Store configured hyperparameters on model_metadata for models not yet trained
        for mid in model_ids:
            ckpt_path = CHECKPOINTS_DIR / valid_map[mid]["checkpoint_file"]
            ckpt_exists, _ = inspect_checkpoint_artifact(ckpt_path)
            conn.execute(
                """
                UPDATE model_metadata
                SET dataset_name = ?,
                    model_version = ?,
                    training_config_json = ?,
                    status = CASE WHEN ? THEN status ELSE 'Configured' END,
                    updated_at = ?
                WHERE model_id = ?
                """,
                (
                    ds_info["dataset_name"],
                    model_version,
                    json.dumps(normalized_cfg, ensure_ascii=False),
                    1 if ckpt_exists else 0,
                    now,
                    mid,
                ),
            )
        conn.commit()

    return {
        "job_id": job_id,
        "modality": modality,
        "model_ids": model_ids,
        "dataset": ds_info,
        "config": normalized_cfg,
        "status": job_status,
        "cli_command": cli_command,
        "environment_note": env_note,
        "created_at": now,
    }


def update_training_job_status(
    job_id: str | None,
    status: str,
    *,
    checkpoint_path: str | None = None,
    error_message: str | None = None,
) -> None:
    """Update a persisted training_jobs record when executed from CLI / VS Code / Colab."""
    if not job_id:
        return
    init_db()
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE training_jobs
            SET status = ?,
                checkpoint_path = COALESCE(?, checkpoint_path),
                error_message = ?,
                updated_at = ?
            WHERE job_id = ?
            """,
            (status, checkpoint_path, error_message, utc_now(), job_id),
        )
        conn.commit()


def list_training_jobs(modality: str | None = None, limit: int = 30) -> dict[str, Any]:
    """List persisted training configurations and job executions from SQLite."""
    init_db()
    safe_limit = max(1, min(int(limit), 100))
    where = "WHERE modality = ?" if modality in ("text", "image") else ""
    params: tuple[Any, ...] = (modality, safe_limit) if where else (safe_limit,)
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT * FROM training_jobs {where} ORDER BY created_at DESC LIMIT ?",
            params,
        ).fetchall()

    jobs = []
    for r in rows:
        item = dict(r)
        jobs.append(
            {
                "job_id": item["job_id"],
                "modality": item["modality"],
                "model_ids": _safe_json_loads(item["model_ids_json"]) or [],
                "dataset_id": item["dataset_id"],
                "dataset_name": item["dataset_name"],
                "config": _safe_json_loads(item["config_json"]) or {},
                "status": item["status"],
                "cli_command": item["cli_command"],
                "environment_note": item["environment_note"],
                "checkpoint_path": item["checkpoint_path"],
                "error_message": item["error_message"],
                "created_at": item["created_at"],
                "updated_at": item["updated_at"],
            }
        )

    return {
        "jobs": jobs,
        "total_jobs": len(jobs),
        "environment": check_ml_environment(),
    }
