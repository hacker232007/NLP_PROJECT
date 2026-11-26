"""SQLite persistence layer for Image-Only Deepfake Detection in TruthLens AI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import DB_PATH, TEXT_MODELS, ensure_directories

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dataset_registry (
    dataset_id TEXT PRIMARY KEY,
    dataset_name TEXT NOT NULL,
    description TEXT,
    dataset_type TEXT NOT NULL,
    task_subtype TEXT,
    source_filename TEXT NOT NULL,
    total_rows INTEGER NOT NULL,
    valid_samples INTEGER NOT NULL,
    real_count INTEGER NOT NULL,
    fake_count INTEGER NOT NULL,
    invalid_count INTEGER NOT NULL,
    duplicate_count INTEGER NOT NULL,
    missing_modality_count INTEGER NOT NULL DEFAULT 0,
    dataset_size_bytes INTEGER NOT NULL DEFAULT 0,
    validation_status TEXT NOT NULL,
    validation_report_json TEXT,
    split_config_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS multimodal_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    sample_id TEXT NOT NULL UNIQUE,
    pair_key TEXT NOT NULL,
    original_text TEXT NOT NULL,
    cleaned_text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    image_path TEXT NOT NULL,
    image_filename TEXT NOT NULL,
    image_sha256 TEXT NOT NULL,
    image_format TEXT NOT NULL,
    image_width INTEGER,
    image_height INTEGER,
    image_size_bytes INTEGER NOT NULL,
    label TEXT NOT NULL,
    source_group TEXT NOT NULL,
    split TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT,
    dataset_name TEXT NOT NULL,
    description TEXT,
    upload_type TEXT NOT NULL,
    task_subtype TEXT,
    source_filename TEXT NOT NULL,
    total_files INTEGER NOT NULL,
    valid_images INTEGER NOT NULL,
    corrupted_count INTEGER NOT NULL,
    duplicate_count INTEGER NOT NULL,
    license_or_provenance TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS image_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT,
    sample_id TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    label TEXT NOT NULL,
    image_format TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    file_size_bytes INTEGER NOT NULL,
    blur_score REAL,
    face_detected INTEGER,
    source_group TEXT NOT NULL,
    manipulation_type TEXT DEFAULT 'unspecified',
    task_subtype TEXT DEFAULT 'ai_generated_image',
    dataset_name TEXT NOT NULL,
    split TEXT,
    license_or_provenance TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preprocessing_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    step_name TEXT NOT NULL,
    status TEXT NOT NULL,
    details TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS text_models (
    model_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    architecture TEXT NOT NULL,
    model_category TEXT NOT NULL,
    backbone_id TEXT NOT NULL,
    checkpoint_file TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Not Trained',
    dataset_name TEXT,
    error_message TEXT,
    description TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    split TEXT NOT NULL,
    accuracy REAL,
    precision_macro REAL,
    recall_macro REAL,
    f1_macro REAL,
    f1_weighted REAL,
    roc_auc REAL,
    pr_auc REAL,
    train_time_sec REAL,
    inference_time_ms REAL,
    model_size_mb REAL,
    param_count INTEGER,
    ece REAL,
    coverage REAL,
    abstention_rate REAL,
    confusion_matrix_json TEXT,
    loss_history_json TEXT,
    roc_curve_json TEXT,
    pr_curve_json TEXT,
    per_class_json TEXT,
    checkpoint_path TEXT,
    evaluated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_key TEXT NOT NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL,
    dataset_name TEXT,
    split TEXT,
    config_json TEXT,
    results_json TEXT,
    notes TEXT,
    run_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id TEXT NOT NULL UNIQUE,
    sample_id TEXT,
    image_ref TEXT NOT NULL,
    image_width INTEGER,
    image_height INTEGER,
    image_format TEXT,
    final_prediction TEXT NOT NULL,
    confidence REAL,
    model_predictions_json TEXT,
    gradcam_json TEXT,
    quality_metrics_json TEXT,
    gemini_summary TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS text_datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT,
    dataset_name TEXT NOT NULL,
    description TEXT,
    source_filename TEXT NOT NULL,
    total_rows INTEGER NOT NULL,
    valid_samples INTEGER NOT NULL,
    duplicate_count INTEGER NOT NULL,
    invalid_count INTEGER NOT NULL,
    text_column TEXT NOT NULL,
    label_column TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS text_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT,
    sample_id TEXT NOT NULL UNIQUE,
    text_content TEXT NOT NULL,
    cleaned_text TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    label TEXT NOT NULL,
    char_length INTEGER NOT NULL,
    word_count INTEGER NOT NULL,
    source_group TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    split TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detection_id TEXT NOT NULL UNIQUE,
    modality TEXT NOT NULL,
    input_summary TEXT NOT NULL,
    selected_models_json TEXT,
    prediction TEXT NOT NULL,
    confidence REAL,
    probabilities_json TEXT,
    risk_level TEXT,
    fusion_strategy TEXT,
    details_json TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS error_cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL,
    ground_truth TEXT NOT NULL,
    xception_prediction TEXT,
    efficientnet_prediction TEXT,
    resnet_prediction TEXT,
    densenet_prediction TEXT,
    consensus_prediction TEXT,
    confidence REAL,
    is_correct INTEGER NOT NULL,
    error_category TEXT NOT NULL,
    evidence_summary TEXT,
    failure_explanation TEXT,
    possible_improvement TEXT,
    dataset_name TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_metadata (
    model_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    modality TEXT NOT NULL,
    architecture TEXT NOT NULL,
    backbone_id TEXT NOT NULL,
    checkpoint_file TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Not Trained',
    model_version TEXT DEFAULT 'v1.0.0',
    dataset_name TEXT,
    training_config_json TEXT,
    val_metrics_json TEXT,
    test_metrics_json TEXT,
    is_selected_best INTEGER DEFAULT 0,
    error_message TEXT,
    description TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_jobs (
    job_id TEXT PRIMARY KEY,
    modality TEXT NOT NULL,
    model_ids_json TEXT NOT NULL,
    dataset_id TEXT,
    dataset_name TEXT,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,
    cli_command TEXT NOT NULL,
    environment_note TEXT,
    checkpoint_path TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seed_text_models_registry(conn: sqlite3.Connection) -> None:
    """Idempotently register all 5 required text models while preserving live training statuses."""
    now = utc_now()
    for item in TEXT_MODELS:
        conn.execute(
            """
            INSERT INTO text_models (
                model_id, name, architecture, model_category, backbone_id,
                checkpoint_file, status, dataset_name, error_message, description, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'Not Trained', NULL, NULL, ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET
                name=excluded.name,
                architecture=excluded.architecture,
                model_category=excluded.model_category,
                backbone_id=excluded.backbone_id,
                checkpoint_file=excluded.checkpoint_file,
                description=excluded.description
            """,
            (
                item["id"],
                item["name"],
                item["architecture"],
                item["model_category"],
                item["backbone_id"],
                item["checkpoint_file"],
                item["description"],
                now,
            ),
        )


def _seed_unified_model_metadata(conn: sqlite3.Connection) -> None:
    """Idempotently register NLP, CNN image, and Multimodal fusion metadata in SQLite."""
    from app.config import FUSION_MODELS, IMAGE_MODELS

    now = utc_now()
    records: list[tuple[str, str, str, str, str, str, str]] = []
    for item in TEXT_MODELS:
        records.append(
            (
                item["id"],
                item["name"],
                "text",
                item["architecture"],
                item["backbone_id"],
                item["checkpoint_file"],
                item["description"],
            )
        )
    for item in IMAGE_MODELS:
        records.append(
            (
                item["id"],
                item["name"],
                "image",
                item["family"],
                item["backbone_id"],
                item["checkpoint_file"],
                item["description"],
            )
        )
    for item in FUSION_MODELS:
        records.append(
            (
                item["id"],
                item["name"],
                "fusion",
                item["architecture"],
                item["id"],
                item["checkpoint_file"],
                item["description"],
            )
        )

    for model_id, name, modality, architecture, backbone_id, checkpoint_file, description in records:
        conn.execute(
            """
            INSERT INTO model_metadata (
                model_id, name, modality, architecture, backbone_id,
                checkpoint_file, status, description, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'Not Trained', ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET
                name=excluded.name,
                modality=excluded.modality,
                architecture=excluded.architecture,
                backbone_id=excluded.backbone_id,
                checkpoint_file=excluded.checkpoint_file,
                description=excluded.description
            """,
            (model_id, name, modality, architecture, backbone_id, checkpoint_file, description, now),
        )


def _ensure_column_migrations(conn: sqlite3.Connection) -> None:
    migrations: dict[str, list[tuple[str, str]]] = {
        "error_cases": [("densenet_prediction", "TEXT")],
        "datasets": [("dataset_id", "TEXT"), ("description", "TEXT"), ("task_subtype", "TEXT")],
        "image_samples": [("dataset_id", "TEXT"), ("task_subtype", "TEXT DEFAULT 'ai_generated_image'")],
        "text_datasets": [("dataset_id", "TEXT"), ("description", "TEXT")],
        "text_samples": [("dataset_id", "TEXT")],
        "model_metadata": [
            ("model_version", "TEXT DEFAULT 'v1.0.0'"),
            ("dataset_name", "TEXT"),
            ("training_config_json", "TEXT"),
            ("val_metrics_json", "TEXT"),
            ("test_metrics_json", "TEXT"),
            ("is_selected_best", "INTEGER DEFAULT 0"),
            ("error_message", "TEXT"),
        ],
        "model_evaluations": [
            ("model_version", "TEXT DEFAULT 'v1.0.0'"),
            ("training_config_json", "TEXT"),
            ("precision_weighted", "REAL"),
            ("recall_weighted", "REAL"),
        ],
    }
    for table, additions in migrations.items():
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for col_name, col_type in additions:
            if col_name not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}")


def init_db(db_path: Path = DB_PATH) -> None:
    ensure_directories()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _ensure_column_migrations(conn)
        _seed_text_models_registry(conn)
        _seed_unified_model_metadata(conn)
        conn.commit()


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def log_preprocessing(dataset_name: str, step_name: str, status: str, details: str, db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO preprocessing_logs (dataset_name, step_name, status, details, created_at) VALUES (?, ?, ?, ?, ?)",
            (dataset_name, step_name, status, details, utc_now()),
        )
        conn.commit()


def save_detection_history(
    *,
    detection_id: str,
    modality: str,
    input_summary: str,
    selected_models: dict[str, Any],
    prediction: str | None,
    confidence: float | None,
    probabilities: dict[str, Any] | None,
    risk_level: str | None,
    fusion_strategy: str | None,
    details: dict[str, Any],
    status: str,
    db_path: Path = DB_PATH,
) -> None:
    """Persist prediction history record to SQLite."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO detection_history (
                detection_id, modality, input_summary, selected_models_json,
                prediction, confidence, probabilities_json, risk_level,
                fusion_strategy, details_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                detection_id,
                modality,
                input_summary[:240],
                json.dumps(selected_models),
                prediction or "NOT_AVAILABLE",
                confidence,
                json.dumps(probabilities) if probabilities else None,
                risk_level,
                fusion_strategy,
                json.dumps(details),
                status,
                utc_now(),
            ),
        )
        conn.commit()


def get_prediction_history(limit: int = 25, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM detection_history ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_all_model_metadata(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM model_metadata ORDER BY modality ASC, model_id ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def json_dumps_safe(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)
