"""
Pure Python 3.10+ stdlib CLI & Dataset Infrastructure for TruthLens AI.

Handles Phase 1-4 capabilities:
- Text datasets (.csv, .json, .jsonl) with column auto-detection, explicit validation reports,
  and TextPreprocessingConfig preserving original_text alongside cleaned_text
- Image datasets (.zip with REAL/ & FAKE/ folders or individual image batches),
  explicitly separating ai_generated_image detection from face_swap_deepfake / video_deepfake
- Paired Multimodal datasets (.zip archive with metadata + images, or .csv/.json/.jsonl referencing
  valid images on disk) with strict pair integrity and missing-modality tracking
- Reproducible, leakage-free stratified Train/Val/Test splitting via Union-Find grouping
- Full dataset registry listing, detail inspection, resplitting, and safe deletion
- Checkpoint inspection for Image CNNs, NLP Text Models, and Multimodal Fusion models
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import struct
import sys
from typing import Any
import uuid
import zipfile

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import (  # noqa: E402
    ALLOWED_IMAGE_EXTENSIONS,
    CHECKPOINTS_DIR,
    FUSION_MODELS,
    IMAGE_MODELS,
    IMAGES_DIR,
    MULTIMODAL_DIR,
    RANDOM_SEED,
    SPLIT_RATIOS,
    TEXT_MODELS,
    ensure_directories,
)
from app.database.db import get_connection, init_db, log_preprocessing, utc_now  # noqa: E402
from app.preprocessing.image_transforms import ImagePreprocessingConfig  # noqa: E402
from app.preprocessing.splitter import (  # noqa: E402
    SplitConfig,
    assign_stratified_group_splits,
    build_split_summary,
    compute_near_duplicate_signature,
)
from app.preprocessing.text_cleaner import (  # noqa: E402
    TextPreprocessingConfig,
    compute_text_length_stats,
    prepare_tokenizer_input,
)

VALID_TASK_SUBTYPES = {
    "ai_generated_image",
    "face_swap_deepfake",
    "video_deepfake",
    "text_verification",
    "multimodal_verification",
}

TEXT_COL_CANDIDATES = (
    "text",
    "content",
    "statement",
    "headline",
    "claim",
    "caption",
    "body",
    "article",
    "title",
    "sentence",
    "post",
    "tweet",
    "description",
)
LABEL_COL_CANDIDATES = (
    "label",
    "target",
    "class",
    "verdict",
    "ground_truth",
    "truth",
    "is_fake",
    "fake",
    "category",
)
IMAGE_COL_CANDIDATES = (
    "image_path",
    "image",
    "img_path",
    "image_file",
    "file_path",
    "filename",
    "media_path",
    "img",
    "photo",
)
SAMPLE_ID_CANDIDATES = ("sample_id", "id", "pair_id", "record_id", "uid", "item_id")
SOURCE_GROUP_CANDIDATES = (
    "source_group",
    "group",
    "source",
    "author",
    "publisher",
    "identity",
    "video_id",
    "subject_id",
    "domain",
)


def inspect_checkpoints() -> dict[str, Any]:
    """Scan checkpoints/image/ and return honest CNN image model status via unified model_registry."""
    from app.services.model_registry import get_image_models_registry

    reg = get_image_models_registry()
    return {
        "image_models": [
            {
                **m,
                "status": m["legacy_status"],
                "registry_status": m["status"],
            }
            for m in reg["image_models"]
        ],
        "trained_count": reg["trained_count"],
        "total_models": reg["total_models"],
        "best_image_model": reg["best_image_model"],
    }


def inspect_fusion_models() -> list[dict[str, Any]]:
    """Scan checkpoints/fusion/ and return honest fusion checkpoint status."""
    from app.services.model_registry import get_unified_registry

    return get_unified_registry()["fusion_models"]


def _checkpoint_exists_and_size(ckpt_path: Path) -> tuple[bool, float | None]:
    """Check whether a saved file or Transformer checkpoint directory exists and is non-empty."""
    from app.services.checkpoint_manager import inspect_checkpoint_artifact

    return inspect_checkpoint_artifact(ckpt_path)


def inspect_text_models() -> dict[str, Any]:
    """
    Read all 5 required text models from SQLite via unified model_registry
    with strict separation of validation vs test metrics.
    """
    from app.services.model_registry import get_text_models_registry

    return get_text_models_registry()


def inspect_image_bytes(data: bytes, filename: str) -> dict[str, Any]:
    """
    Validate real image magic bytes and extract format, width, and height in pure Python stdlib.
    Falls back to Pillow if installed for deep frame verification.
    """
    if len(data) < 12:
        return {"valid": False, "reason": f"File '{filename}' is empty or truncated (<12 bytes)."}

    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img2:
            w, h = img2.size
            fmt = (img2.format or Path(filename).suffix.lstrip(".")).upper()
        return {"valid": True, "format": fmt, "width": int(w), "height": int(h)}
    except ImportError:
        pass
    except Exception as exc:
        return {"valid": False, "reason": f"Corrupted image '{filename}': {exc}"}

    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        if w > 0 and h > 0:
            return {"valid": True, "format": "PNG", "width": int(w), "height": int(h)}
        return {"valid": False, "reason": f"Invalid PNG dimensions in '{filename}'."}

    if data[:3] == b"\xff\xd8\xff":
        idx = 2
        n = len(data)
        while idx + 4 < n:
            if data[idx] != 0xFF:
                idx += 1
                continue
            marker = data[idx + 1]
            idx += 2
            if marker == 0xD8 or marker == 0xD9 or (0xD0 <= marker <= 0xD7):
                continue
            if idx + 2 > n:
                break
            seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
            if seg_len < 2 or idx + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if idx + 7 <= n:
                    h, w = struct.unpack(">HH", data[idx + 3 : idx + 7])
                    if w > 0 and h > 0:
                        return {"valid": True, "format": "JPEG", "width": int(w), "height": int(h)}
                break
            idx += seg_len
        return {"valid": False, "reason": f"Corrupted or unreadable JPEG structure in '{filename}'."}

    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        chunk = data[12:16]
        if chunk == b"VP8 " and len(data) >= 30:
            w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            if w > 0 and h > 0:
                return {"valid": True, "format": "WEBP", "width": int(w), "height": int(h)}
        elif chunk == b"VP8L" and len(data) >= 25:
            b0, b1, b2, b3 = data[21], data[22], data[23], data[24]
            w = 1 + (((b1 & 0x3F) << 8) | b0)
            h = 1 + (((b3 & 0x0F) << 10) | (b2 << 2) | ((b1 & 0xC0) >> 6))
            return {"valid": True, "format": "WEBP", "width": int(w), "height": int(h)}
        elif chunk == b"VP8X" and len(data) >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return {"valid": True, "format": "WEBP", "width": int(w), "height": int(h)}
        return {"valid": False, "reason": f"Unrecognized WebP header in '{filename}'."}

    return {"valid": False, "reason": f"Unsupported or corrupted image signature in '{filename}'."}


def _normalize_binary_label(val: Any) -> tuple[str | None, str]:
    """Normalize supported label encodings strictly to REAL or FAKE."""
    if val is None:
        return None, "missing"
    raw = str(val).strip()
    if raw == "" or raw.lower() in ("nan", "null", "none", "n/a", "na"):
        return None, "missing"
    norm = raw.upper()
    if norm in ("REAL", "TRUE", "GENUINE", "AUTHENTIC", "ORIGINAL", "PRISTINE", "0", "RELIABLE"):
        return "REAL", "ok"
    if norm in ("FAKE", "FALSE", "MISLEADING", "FABRICATED", "1", "HOAX", "DEEPFAKE", "AI_GENERATED", "SYNTHETIC", "MANIPULATED"):
        return "FAKE", "ok"
    return None, f"invalid:{raw[:40]}"


def _infer_class_from_path(parts: tuple[str, ...]) -> str | None:
    """Detect REAL or FAKE class from ZIP folder structure (case-insensitive)."""
    for part in reversed(parts[:-1]):
        norm = part.strip().upper()
        if norm in ("REAL", "AUTHENTIC", "GENUINE", "ORIGINAL", "PRISTINE"):
            return "REAL"
        if norm in ("FAKE", "DEEPFAKE", "MANIPULATED", "SYNTHETIC", "FORGED", "AI_GENERATED"):
            return "FAKE"
    return None


def _derive_source_group(parts: tuple[str, ...], filename: str) -> str:
    """Extract source/identity/video group from subfolder or filename pattern to prevent leakage."""
    stem = Path(filename).stem
    match = re.match(r"^([a-zA-Z0-9-]+?)(?:[_-](?:frame|f|img|crop)?\d+)$", stem, re.IGNORECASE)
    if match:
        return match.group(1)
    if len(parts) >= 3:
        parent = parts[-2].strip()
        if parent.upper() not in ("REAL", "FAKE", "TRAIN", "VAL", "TEST", "IMAGES"):
            return parent
    return stem


def _parse_tabular_text(raw_text: str, ext: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse CSV, JSON, or JSONL text into list of row dicts and ordered column names."""
    rows: list[dict[str, Any]] = []
    columns: list[str] = []

    if ext == ".csv":
        reader = csv.DictReader(io.StringIO(raw_text))
        columns = list(reader.fieldnames or [])
        for row in reader:
            rows.append(dict(row))
    elif ext == ".json":
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            rows = [r for r in parsed if isinstance(r, dict)]
        elif isinstance(parsed, dict):
            data_candidate = parsed.get("data") or parsed.get("records") or parsed.get("samples") or []
            if isinstance(data_candidate, list):
                rows = [r for r in data_candidate if isinstance(r, dict)]
        seen: list[str] = []
        for r in rows[:50]:
            for k in r.keys():
                if str(k) not in seen:
                    seen.append(str(k))
        columns = seen
    elif ext == ".jsonl":
        seen = []
        for line in raw_text.splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
                if len(rows) <= 50:
                    for k in obj.keys():
                        if str(k) not in seen:
                            seen.append(str(k))
        columns = seen
    else:
        raise ValueError(f"Unsupported tabular dataset format '{ext}'. Use .csv, .json, or .jsonl.")

    return rows, columns


def _match_column_candidates(columns: list[str], candidates: tuple[str, ...]) -> tuple[str | None, bool, list[str]]:
    """Return (best_match, ambiguous, matching_candidates) using priority ordering."""
    lower_map = {col.lower().strip(): col for col in columns}
    matches: list[str] = []
    for cand in candidates:
        if cand in lower_map and lower_map[cand] not in matches:
            matches.append(lower_map[cand])
    if len(matches) == 1:
        return matches[0], False, matches
    if len(matches) > 1:
        return matches[0], True, matches

    # Fuzzy substring fallback
    fuzzy: list[str] = []
    for col in columns:
        cl = col.lower()
        if any(cand in cl for cand in candidates[:5]):
            fuzzy.append(col)
    if len(fuzzy) == 1:
        return fuzzy[0], False, fuzzy
    if len(fuzzy) > 1:
        return fuzzy[0], True, fuzzy
    return None, True, []


def inspect_tabular_columns(file_path: Path) -> dict[str, Any]:
    """
    Inspect .csv, .json, .jsonl, or .zip metadata columns, sample rows,
    and auto-detect column mappings with ambiguity flags.
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()
    metadata_filename = file_path.name
    image_count_in_zip = 0

    if ext == ".zip":
        if not zipfile.is_zipfile(file_path):
            raise ValueError(f"'{file_path.name}' is not a valid ZIP archive.")
        with zipfile.ZipFile(file_path, "r") as zf:
            members = [m for m in zf.infolist() if not m.is_dir() and not m.filename.startswith("__MACOSX")]
            meta_member = None
            for m in members:
                fn = Path(m.filename).name
                if fn.startswith("."):
                    continue
                msuf = Path(fn).suffix.lower()
                if msuf in ALLOWED_IMAGE_EXTENSIONS:
                    image_count_in_zip += 1
                elif msuf in (".csv", ".json", ".jsonl") and meta_member is None:
                    meta_member = m
            if meta_member is None:
                return {
                    "format": "zip",
                    "has_metadata": False,
                    "image_files_detected": image_count_in_zip,
                    "columns": [],
                    "total_rows": 0,
                    "preview_rows": [],
                    "detected": {},
                    "ambiguous": {},
                }
            metadata_filename = meta_member.filename
            raw_text = zf.read(meta_member).decode("utf-8", errors="replace")
            rows, columns = _parse_tabular_text(raw_text, Path(meta_member.filename).suffix.lower())
    else:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        rows, columns = _parse_tabular_text(raw_text, ext)

    text_col, text_amb, text_matches = _match_column_candidates(columns, TEXT_COL_CANDIDATES)
    label_col, label_amb, label_matches = _match_column_candidates(columns, LABEL_COL_CANDIDATES)
    image_col, image_amb, image_matches = _match_column_candidates(columns, IMAGE_COL_CANDIDATES)
    sample_id_col, id_amb, id_matches = _match_column_candidates(columns, SAMPLE_ID_CANDIDATES)
    group_col, group_amb, group_matches = _match_column_candidates(columns, SOURCE_GROUP_CANDIDATES)

    preview = []
    for row in rows[:5]:
        preview.append({str(k): ("" if v is None else str(v)[:140]) for k, v in row.items()})

    return {
        "format": ext.lstrip("."),
        "has_metadata": True,
        "metadata_filename": metadata_filename,
        "image_files_detected": image_count_in_zip,
        "columns": columns,
        "total_rows": len(rows),
        "preview_rows": preview,
        "detected": {
            "text_column": text_col,
            "label_column": label_col,
            "image_column": image_col,
            "sample_id_column": sample_id_col,
            "source_group_column": group_col,
        },
        "candidates": {
            "text_column": text_matches,
            "label_column": label_matches,
            "image_column": image_matches,
            "sample_id_column": id_matches,
            "source_group_column": group_matches,
        },
        "ambiguous": {
            "text_column": text_amb,
            "label_column": label_amb,
            "image_column": image_amb,
            "sample_id_column": id_amb,
            "source_group_column": group_amb,
        },
    }


def _safe_split_config(
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
    stratify: bool,
) -> SplitConfig:
    cfg = SplitConfig(
        train_ratio=float(train_ratio),
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
        random_seed=int(random_seed),
        stratify=bool(stratify),
        group_by_duplicates=True,
    )
    cfg.validate()
    return cfg


def _register_dataset(
    conn: Any,
    *,
    dataset_id: str,
    dataset_name: str,
    description: str,
    dataset_type: str,
    task_subtype: str,
    source_filename: str,
    total_rows: int,
    valid_samples: int,
    real_count: int,
    fake_count: int,
    invalid_count: int,
    duplicate_count: int,
    missing_modality_count: int,
    dataset_size_bytes: int,
    validation_status: str,
    validation_report: dict[str, Any],
    split_summary: dict[str, Any],
    created_at: str,
) -> None:
    conn.execute(
        """
        INSERT INTO dataset_registry (
            dataset_id, dataset_name, description, dataset_type, task_subtype,
            source_filename, total_rows, valid_samples, real_count, fake_count,
            invalid_count, duplicate_count, missing_modality_count, dataset_size_bytes,
            validation_status, validation_report_json, split_config_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(dataset_id) DO UPDATE SET
            validation_status=excluded.validation_status,
            validation_report_json=excluded.validation_report_json,
            split_config_json=excluded.split_config_json
        """,
        (
            dataset_id,
            dataset_name,
            description,
            dataset_type,
            task_subtype,
            source_filename,
            total_rows,
            valid_samples,
            real_count,
            fake_count,
            invalid_count,
            duplicate_count,
            missing_modality_count,
            dataset_size_bytes,
            validation_status,
            json.dumps(validation_report, ensure_ascii=False),
            json.dumps(split_summary, ensure_ascii=False),
            created_at,
        ),
    )


def _persist_ingested_images(
    *,
    dataset_id: str,
    dataset_name: str,
    description: str,
    upload_type: str,
    task_subtype: str,
    source_filename: str,
    total_files: int,
    valid_rows: list[dict[str, Any]],
    corrupted_count: int,
    unlabeled_count: int,
    duplicate_count: int,
    dataset_size_bytes: int,
    issues_sample: list[dict[str, Any]],
    provenance: str,
    auto_split: bool,
    split_config: SplitConfig,
    preserve_splits: bool = False,
) -> dict[str, Any]:
    invalid_total = corrupted_count + unlabeled_count
    if not valid_rows:
        raise ValueError(
            f"No valid images ingested from '{source_filename}'. "
            f"(Corrupted: {corrupted_count}, unlabeled/missing class folder: {unlabeled_count}, duplicates skipped: {duplicate_count})."
        )

    if auto_split and preserve_splits:
        raise ValueError("Cannot use auto_split and preserve_splits together.")

    if auto_split:
        assign_stratified_group_splits(valid_rows, split_config)

    elif preserve_splits:
        allowed_splits = {"train", "val", "test"}
        invalid_splits = [
            row.get("split")
            for row in valid_rows
            if row.get("split") not in allowed_splits
        ]
        if invalid_splits:
            raise ValueError(
                f"Invalid or missing preassigned splits: {invalid_splits[:10]}"
            )

    else:
        for row in valid_rows:
            row["split"] = None

    split_summary = build_split_summary(valid_rows, split_config)

    class_counts = Counter(r["label"] for r in valid_rows)
    format_dist = dict(Counter(r["image_format"] for r in valid_rows))
    dimension_dist = dict(Counter(f"{r['width']}x{r['height']}" for r in valid_rows if r["width"] and r["height"]))
    validation_status = "validated_with_warnings" if (invalid_total > 0 or duplicate_count > 0) else "validated"

    validation_report = {
        "dataset_type": "Image",
        "task_subtype": task_subtype,
        "upload_type": upload_type,
        "total_scanned": total_files,
        "valid_samples": len(valid_rows),
        "real_count": class_counts.get("REAL", 0),
        "fake_count": class_counts.get("FAKE", 0),
        "corrupted_image_count": corrupted_count,
        "unlabeled_image_count": unlabeled_count,
        "invalid_count": invalid_total,
        "duplicate_count": duplicate_count,
        "format_distribution": format_dist,
        "dimension_distribution": dimension_dist,
        "preprocessing_config": ImagePreprocessingConfig(task_subtype=task_subtype).to_dict(),
        "issues_sample": issues_sample[:25],
    }

    now = utc_now()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO datasets (
                dataset_id, dataset_name, description, upload_type, task_subtype, source_filename,
                total_files, valid_images, corrupted_count, duplicate_count, license_or_provenance, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                dataset_name,
                description,
                upload_type,
                task_subtype,
                source_filename,
                total_files,
                len(valid_rows),
                invalid_total,
                duplicate_count,
                provenance,
                now,
            ),
        )
        for row in valid_rows:
            conn.execute(
                """
                INSERT INTO image_samples (
                    dataset_id, sample_id, filename, file_path, sha256, label, image_format,
                    width, height, file_size_bytes, source_group, manipulation_type,
                    task_subtype, dataset_name, split, license_or_provenance, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sample_id) DO UPDATE SET
                    dataset_id=excluded.dataset_id,
                    file_path=excluded.file_path,
                    label=excluded.label,
                    width=excluded.width,
                    height=excluded.height,
                    task_subtype=excluded.task_subtype,
                    split=excluded.split
                """,
                (
                    dataset_id,
                    row["sample_id"],
                    row["filename"],
                    row["file_path"],
                    row["sha256"],
                    row["label"],
                    row["image_format"],
                    row["width"],
                    row["height"],
                    row["file_size_bytes"],
                    row["source_group"],
                    row["manipulation_type"],
                    task_subtype,
                    dataset_name,
                    row.get("split"),
                    provenance,
                    now,
                ),
            )
        _register_dataset(
            conn,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            description=description,
            dataset_type="Image",
            task_subtype=task_subtype,
            source_filename=source_filename,
            total_rows=total_files,
            valid_samples=len(valid_rows),
            real_count=class_counts.get("REAL", 0),
            fake_count=class_counts.get("FAKE", 0),
            invalid_count=invalid_total,
            duplicate_count=duplicate_count,
            missing_modality_count=0,
            dataset_size_bytes=dataset_size_bytes,
            validation_status=validation_status,
            validation_report=validation_report,
            split_summary=split_summary,
            created_at=now,
        )
        conn.commit()

    summary = get_dataset_summary()
    summary["ingested_dataset_id"] = dataset_id
    summary["validation_report"] = validation_report
    summary["split_summary"] = split_summary
    return summary

def ingest_image_folder_dataset(
    folder_path: Path,
    dataset_name: str = "truthlens_image_dataset",
    description: str = "Real vs AI-generated image dataset with original splits preserved",
    provenance: str = "documented_image_dataset",
    manipulation_type: str = "ai_generated",
    task_subtype: str = "ai_generated_image",
) -> dict[str, Any]:
    """Ingest Train/Validation/Test folders without changing their splits."""

    init_db()
    folder_path = folder_path.resolve()

    if not folder_path.is_dir():
        raise ValueError(f"Dataset folder not found: {folder_path}")

    split_map = {
        "train": "train",
        "validation": "val",
        "val": "val",
        "test": "test",
    }
    label_map = {
        "real": "REAL",
        "fake": "FAKE",
    }

    norm_task = (
        task_subtype.strip()
        if task_subtype in VALID_TASK_SUBTYPES
        else "ai_generated_image"
    )

    resolved_name = re.sub(
        r"[^a-zA-Z0-9_-]+", "_", dataset_name.strip()
    ) or "image_dataset"

    dataset_id = f"ds_img_{uuid.uuid4().hex[:10]}"
    dest_root = IMAGES_DIR / dataset_id
    dest_root.mkdir(parents=True, exist_ok=True)

    with get_connection() as conn:
        existing_hashes = {
            r[0] for r in conn.execute(
                "SELECT sha256 FROM image_samples"
            ).fetchall()
        }

    seen_hashes = set(existing_hashes)
    valid_rows = []
    issues_sample = []
    corrupted_count = 0
    unlabeled_count = 0
    duplicate_count = 0
    total_files = 0
    dataset_size_bytes = 0

    for src in folder_path.rglob("*"):
        if not src.is_file():
            continue

        if src.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            continue

        total_files += 1
        relative = src.relative_to(folder_path)
        parts = relative.parts

        if len(parts) < 3:
            unlabeled_count += 1
            continue

        split = split_map.get(parts[0].strip().lower())
        label = label_map.get(parts[1].strip().lower())

        if split is None or label is None:
            unlabeled_count += 1
            continue

        try:
            raw_bytes = src.read_bytes()
            check = inspect_image_bytes(raw_bytes, src.name)

            if not check["valid"]:
                corrupted_count += 1
                continue

            digest = hashlib.sha256(raw_bytes).hexdigest()

            if digest in seen_hashes:
                duplicate_count += 1
                continue

            seen_hashes.add(digest)

            sample_id = f"{dataset_id}_{digest[:12]}"
            cls_dir = dest_root / label
            cls_dir.mkdir(parents=True, exist_ok=True)

            out_path = cls_dir / f"{sample_id}{src.suffix.lower()}"
            out_path.write_bytes(raw_bytes)

            dataset_size_bytes += len(raw_bytes)

            valid_rows.append({
                "sample_id": sample_id,
                "filename": src.name,
                "file_path": str(out_path),
                "sha256": digest,
                "label": label,
                "image_format": check["format"],
                "width": check["width"],
                "height": check["height"],
                "file_size_bytes": len(raw_bytes),
                "source_group": _derive_source_group(
                    parts[1:], src.name
                ),
                "manipulation_type": (
                    manipulation_type if label == "FAKE" else "authentic"
                ),
                "split": split,
            })

        except (OSError, ValueError) as exc:
            corrupted_count += 1
            if len(issues_sample) < 25:
                issues_sample.append({
                    "item": str(relative),
                    "issue": "image_read_error",
                    "detail": str(exc),
                })

    split_cfg = _safe_split_config(
        0.70, 0.15, 0.15, RANDOM_SEED, True
    )

    return _persist_ingested_images(
        dataset_id=dataset_id,
        dataset_name=resolved_name,
        description=description,
        upload_type="folder_preserved_splits",
        task_subtype=norm_task,
        source_filename=folder_path.name,
        total_files=total_files,
        valid_rows=valid_rows,
        corrupted_count=corrupted_count,
        unlabeled_count=unlabeled_count,
        duplicate_count=duplicate_count,
        dataset_size_bytes=dataset_size_bytes,
        issues_sample=issues_sample,
        provenance=provenance,
        auto_split=False,
        split_config=split_cfg,
        preserve_splits=True,
    )


def ingest_zip_dataset(
    zip_path: Path,
    dataset_name: str | None = None,
    description: str = "",
    provenance: str = "documented_image_dataset",
    manipulation_type: str = "unspecified",
    task_subtype: str = "ai_generated_image",
    auto_split: bool = True,
    train_ratio: float = SPLIT_RATIOS["train"],
    val_ratio: float = SPLIT_RATIOS["val"],
    test_ratio: float = SPLIT_RATIOS["test"],
    random_seed: int = RANDOM_SEED,
    stratify: bool = True,
) -> dict[str, Any]:
    """Ingest a ZIP archive organized into REAL/ and FAKE/ folders, preserving original images."""
    init_db()
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"'{zip_path.name}' is not a valid ZIP archive.")

    norm_task = task_subtype.strip() if task_subtype in ("ai_generated_image", "face_swap_deepfake", "video_deepfake") else "ai_generated_image"
    split_cfg = _safe_split_config(train_ratio, val_ratio, test_ratio, random_seed, stratify)

    resolved_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", (dataset_name or zip_path.stem).strip()) or "image_dataset"
    dataset_id = f"ds_img_{uuid.uuid4().hex[:10]}"
    dest_root = IMAGES_DIR / dataset_id
    dest_root.mkdir(parents=True, exist_ok=True)

    with get_connection() as conn:
        existing_hashes = {r[0] for r in conn.execute("SELECT sha256 FROM image_samples").fetchall()}

    seen_hashes = set(existing_hashes)
    valid_rows: list[dict[str, Any]] = []
    issues_sample: list[dict[str, Any]] = []
    corrupted_count = 0
    unlabeled_count = 0
    duplicate_count = 0
    total_files = 0
    dataset_size_bytes = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir() and not m.filename.startswith("__MACOSX")]
        for info in members:
            parts = Path(info.filename).parts
            fname = Path(info.filename).name
            if fname.startswith("."):
                continue
            ext = Path(fname).suffix.lower()
            if ext not in ALLOWED_IMAGE_EXTENSIONS:
                continue
            total_files += 1

            normalized_parts = [part.strip().upper() for part in parts[:-1]]

            split_matches = [
                part for part in normalized_parts
                if part in ("TRAIN", "VALIDATION", "VAL", "TEST")
            ]

            if len(split_matches) != 1:
                unlabeled_count += 1
                continue

            split_folder = split_matches[0]
            assigned_split = {
                "TRAIN": "train",
                "VALIDATION": "val",
                "VAL": "val",
                "TEST": "test",
            }[split_folder]

            cls_label = _infer_class_from_path(parts)
            if cls_label not in ("REAL", "FAKE"):
                unlabeled_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append(
                        {"item": info.filename, "issue": "missing_class_folder", "detail": "Not inside a REAL/ or FAKE/ folder"}
                    )
                continue

            raw_bytes = zf.read(info)
            check = inspect_image_bytes(raw_bytes, fname)
            if not check["valid"]:
                corrupted_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append(
                        {"item": info.filename, "issue": "corrupted_image", "detail": check.get("reason", "Corrupted image bytes")}
                    )
                continue

            digest = hashlib.sha256(raw_bytes).hexdigest()
            if digest in seen_hashes:
                duplicate_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append(
                        {"item": info.filename, "issue": "duplicate_sha256", "detail": f"Duplicate image hash {digest[:12]}"}
                    )
                continue
            seen_hashes.add(digest)

            sample_id = f"{dataset_id}_{digest[:12]}"
            cls_dir = dest_root / cls_label
            cls_dir.mkdir(parents=True, exist_ok=True)
            out_path = cls_dir / f"{sample_id}{ext}"
            out_path.write_bytes(raw_bytes)
            dataset_size_bytes += len(raw_bytes)

            valid_rows.append(
                {
                    "split": assigned_split,
                    "sample_id": sample_id,
                    "filename": fname,
                    "file_path": str(out_path),
                    "sha256": digest,
                    "label": cls_label,
                    "image_format": check["format"],
                    "width": check["width"],
                    "height": check["height"],
                    "file_size_bytes": len(raw_bytes),
                    "source_group": _derive_source_group(parts, fname),
                    "manipulation_type": manipulation_type if cls_label == "FAKE" else "authentic",
                }
            )

    log_preprocessing(
        resolved_name,
        "zip_image_validation",
        "completed",
        f"Scanned {total_files} images in {zip_path.name} ({norm_task}): {len(valid_rows)} valid, "
        f"{corrupted_count} corrupted, {unlabeled_count} unlabeled, {duplicate_count} SHA-256 duplicates skipped.",
    )

    return _persist_ingested_images(
        dataset_id=dataset_id,
        dataset_name=resolved_name,
        description=description.strip() or f"Image ZIP dataset ({norm_task})",
        upload_type="zip_folder",
        task_subtype=norm_task,
        source_filename=zip_path.name,
        total_files=total_files,
        valid_rows=valid_rows,
        corrupted_count=corrupted_count,
        unlabeled_count=unlabeled_count,
        duplicate_count=duplicate_count,
        dataset_size_bytes=dataset_size_bytes,
        issues_sample=issues_sample,
        provenance=provenance,
        auto_split=auto_split,
        split_config=split_cfg,
    )


def ingest_individual_images(
    manifest_path: Path,
    dataset_name: str = "uploaded_images",
    description: str = "",
    label: str = "REAL",
    provenance: str = "documented_image_upload",
    manipulation_type: str = "unspecified",
    task_subtype: str = "ai_generated_image",
    source_group: str | None = None,
    auto_split: bool = True,
    train_ratio: float = SPLIT_RATIOS["train"],
    val_ratio: float = SPLIT_RATIOS["val"],
    test_ratio: float = SPLIT_RATIOS["test"],
    random_seed: int = RANDOM_SEED,
    stratify: bool = True,
    preserve_splits: bool = False,
) -> dict[str, Any]:
    """Ingest a batch of individual uploaded image files from a local temp manifest JSON."""
    init_db()
    norm_label = label.strip().upper()
    if norm_label not in ("REAL", "FAKE"):
        raise ValueError("Image class label must be REAL or FAKE.")

    norm_task = task_subtype.strip() if task_subtype in ("ai_generated_image", "face_swap_deepfake", "video_deepfake") else "ai_generated_image"
    split_cfg = _safe_split_config(train_ratio, val_ratio, test_ratio, random_seed, stratify)

    resolved_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", dataset_name.strip()) or "uploaded_images"
    dataset_id = f"ds_img_{uuid.uuid4().hex[:10]}"
    dest_dir = IMAGES_DIR / dataset_id / norm_label
    dest_dir.mkdir(parents=True, exist_ok=True)

    file_entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    with get_connection() as conn:
        existing_hashes = {r[0] for r in conn.execute("SELECT sha256 FROM image_samples").fetchall()}
    seen_hashes = set(existing_hashes)

    valid_rows: list[dict[str, Any]] = []
    issues_sample: list[dict[str, Any]] = []
    corrupted_count = 0
    duplicate_count = 0
    dataset_size_bytes = 0

    for entry in file_entries:
        src = Path(entry["path"])
        orig_name = entry.get("filename") or src.name
        ext = Path(orig_name).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS or not src.is_file():
            corrupted_count += 1
            if len(issues_sample) < 25:
                issues_sample.append({"item": orig_name, "issue": "unsupported_or_missing", "detail": "Unsupported extension or missing file"})
            continue

        raw_bytes = src.read_bytes()
        check = inspect_image_bytes(raw_bytes, orig_name)
        if not check["valid"]:
            corrupted_count += 1
            if len(issues_sample) < 25:
                issues_sample.append({"item": orig_name, "issue": "corrupted_image", "detail": check.get("reason", "Invalid image bytes")})
            continue

        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in seen_hashes:
            duplicate_count += 1
            if len(issues_sample) < 25:
                issues_sample.append({"item": orig_name, "issue": "duplicate_sha256", "detail": f"Duplicate image hash {digest[:12]}"})
            continue
        seen_hashes.add(digest)

        sample_id = f"{dataset_id}_{digest[:12]}"
        out_path = dest_dir / f"{sample_id}{ext}"
        shutil.copyfile(src, out_path)
        dataset_size_bytes += len(raw_bytes)

        grp = source_group.strip() if source_group and source_group.strip() else _derive_source_group((norm_label, orig_name), orig_name)
        valid_rows.append(
            {
                "sample_id": sample_id,
                "filename": orig_name,
                "file_path": str(out_path),
                "sha256": digest,
                "label": norm_label,
                "image_format": check["format"],
                "width": check["width"],
                "height": check["height"],
                "file_size_bytes": len(raw_bytes),
                "source_group": grp,
                "manipulation_type": manipulation_type if norm_label == "FAKE" else "authentic",
            }
        )

    log_preprocessing(
        resolved_name,
        "individual_image_validation",
        "completed",
        f"Validated {len(file_entries)} uploaded images as {norm_label} ({norm_task}): {len(valid_rows)} valid, "
        f"{corrupted_count} corrupted/unsupported, {duplicate_count} duplicates skipped.",
    )

    return _persist_ingested_images(
        dataset_id=dataset_id,
        dataset_name=resolved_name,
        description=description.strip() or f"Manual image batch ({norm_label}, {norm_task})",
        upload_type="individual_images",
        task_subtype=norm_task,
        source_filename=f"{len(file_entries)} image file(s)",
        total_files=len(file_entries),
        valid_rows=valid_rows,
        corrupted_count=corrupted_count,
        unlabeled_count=0,
        duplicate_count=duplicate_count,
        dataset_size_bytes=dataset_size_bytes,
        issues_sample=issues_sample,
        provenance=provenance,
        auto_split=False if preserve_splits else auto_split,
        split_config=split_cfg,
        preserve_splits=preserve_splits,
    )


def get_dataset_summary() -> dict[str, Any]:
    init_db()
    with get_connection() as conn:
        datasets = [dict(r) for r in conn.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()]
        samples = [dict(r) for r in conn.execute("SELECT * FROM image_samples ORDER BY id DESC").fetchall()]
        logs = [dict(r) for r in conn.execute("SELECT * FROM preprocessing_logs ORDER BY id DESC LIMIT 50").fetchall()]

    total_images = len(samples)
    class_dist = dict(Counter(s["label"] for s in samples))
    format_dist = dict(Counter(s["image_format"] for s in samples))
    split_dist = dict(Counter((s["split"] or "unassigned") for s in samples))
    manipulation_dist = dict(Counter((s["manipulation_type"] or "unspecified") for s in samples))
    task_subtype_dist = dict(Counter((s.get("task_subtype") or "ai_generated_image") for s in samples))
    dimension_dist = dict(Counter(f"{s['width']}x{s['height']}" for s in samples if s["width"] and s["height"]))

    corrupted_total = sum(d["corrupted_count"] for d in datasets)
    duplicate_total = sum(d["duplicate_count"] for d in datasets)

    split_groups: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        if s["split"] in ("train", "val", "test"):
            split_groups[s["split"]].add(s["source_group"])
    leakage_count = (
        len(split_groups["train"] & split_groups["val"])
        + len(split_groups["train"] & split_groups["test"])
        + len(split_groups["val"] & split_groups["test"])
    )

    return {
        "total_images": total_images,
        "real_count": class_dist.get("REAL", 0),
        "fake_count": class_dist.get("FAKE", 0),
        "corrupted_count": corrupted_total,
        "duplicate_count": duplicate_total,
        "group_leakage_count": leakage_count,
        "uploads": datasets,
        "distributions": {
            "class_label": class_dist,
            "format": format_dist,
            "dimensions": dimension_dist,
            "split": split_dist,
            "manipulation_type": manipulation_dist,
            "task_subtype": task_subtype_dist,
        },
        "preprocessing_logs": logs,
        "sample_preview": samples[:32],
    }


def ingest_text_dataset(
    file_path: Path,
    dataset_name: str | None = None,
    description: str = "",
    text_column: str = "text",
    label_column: str = "label",
    source_group_column: str | None = None,
    split_column: str | None = None,
    auto_split: bool = True,
    train_ratio: float = SPLIT_RATIOS["train"],
    val_ratio: float = SPLIT_RATIOS["val"],
    test_ratio: float = SPLIT_RATIOS["test"],
    random_seed: int = RANDOM_SEED,
    stratify: bool = True,
    replace_urls: bool = True,
    lowercase: bool = False,
) -> dict[str, Any]:
    """
    Ingest a CSV, JSON, or JSONL labeled text dataset (REAL/FAKE) with explicit column detection,
    validation reporting (missing text, empty text, invalid labels, exact & near duplicates),
    reusable TextPreprocessingConfig, and reproducible stratified splits.
    """
    init_db()
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = file_path.suffix.lower()
    raw_bytes = file_path.read_bytes()
    dataset_size_bytes = len(raw_bytes)
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    rows, columns = _parse_tabular_text(raw_text, ext)

    # Resolve columns cleanly (honoring explicit choice, or safe candidate if default missing)
    resolved_text_col = text_column
    if columns and resolved_text_col not in columns:
        auto_txt, _, _ = _match_column_candidates(columns, TEXT_COL_CANDIDATES)
        if text_column == "text" and auto_txt:
            resolved_text_col = auto_txt
        else:
            raise ValueError(f"Text column '{text_column}' not found. Available columns: {', '.join(columns)}")

    resolved_label_col = label_column
    if columns and resolved_label_col not in columns:
        auto_lbl, _, _ = _match_column_candidates(columns, LABEL_COL_CANDIDATES)
        if label_column == "label" and auto_lbl:
            resolved_label_col = auto_lbl
        else:
            raise ValueError(f"Label column '{label_column}' not found. Available columns: {', '.join(columns)}")

    resolved_group_col = source_group_column
    if not resolved_group_col and columns:
        auto_grp, _, _ = _match_column_candidates(columns, SOURCE_GROUP_CANDIDATES)
        resolved_group_col = auto_grp

    resolved_split_col = split_column
    if resolved_split_col and columns and resolved_split_col not in columns:
        raise ValueError(
            f"Split column '{resolved_split_col}' not found. "
            f"Available columns: {', '.join(columns)}"
        )

    split_cfg = _safe_split_config(train_ratio, val_ratio, test_ratio, random_seed, stratify)
    prep_cfg = TextPreprocessingConfig(replace_urls=replace_urls, lowercase=lowercase)

    resolved_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", (dataset_name or file_path.stem).strip()) or "text_dataset"
    dataset_id = f"ds_txt_{uuid.uuid4().hex[:10]}"

    if resolved_split_col:
        seen_hashes: set[str] = set()
    else:
        with get_connection() as conn:
            seen_hashes = {r[0] for r in conn.execute("SELECT sha256 FROM text_samples").fetchall()}
    seen_near_sigs: set[str] = set()
    digest_splits: dict[str, str] = {}
    near_signature_splits: dict[str, str] = {}

    valid_rows: list[dict[str, Any]] = []
    issues_sample: list[dict[str, Any]] = []
    exact_duplicate_count = 0
    near_duplicate_count = 0
    missing_text_count = 0
    empty_text_count = 0
    missing_label_count = 0
    invalid_label_count = 0
    invalid_labels_found: set[str] = set()
    truncated_token_count = 0

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            invalid_label_count += 1
            continue

        prep = prepare_tokenizer_input(row.get(resolved_text_col), prep_cfg)
        label, label_status = _normalize_binary_label(row.get(resolved_label_col))

        if prep["is_missing"]:
            missing_text_count += 1
            if len(issues_sample) < 25:
                issues_sample.append({"row_index": idx + 1, "issue": "missing_text", "detail": f"Null/missing value in '{resolved_text_col}'"})
            continue
        if not prep["valid"]:
            empty_text_count += 1
            if len(issues_sample) < 25:
                issues_sample.append({"row_index": idx + 1, "issue": "empty_or_short_text", "detail": f"Text shorter than {prep_cfg.min_char_length} chars"})
            continue
        if label_status == "missing":
            missing_label_count += 1
            if len(issues_sample) < 25:
                issues_sample.append({"row_index": idx + 1, "issue": "missing_label", "detail": f"Missing value in '{resolved_label_col}'"})
            continue
        if label not in ("REAL", "FAKE"):
            invalid_label_count += 1
            raw_lbl = str(row.get(resolved_label_col) or "")
            invalid_labels_found.add(raw_lbl[:40])
            if len(issues_sample) < 25:
                issues_sample.append({"row_index": idx + 1, "issue": "invalid_label", "detail": f"Unrecognized label '{raw_lbl[:40]}'"})
            continue

        assigned_split = None
        if resolved_split_col:
            assigned_split = str(row.get(resolved_split_col) or "").strip().lower()
            if assigned_split not in ("train", "val", "test"):
                raise ValueError(
                    f"Invalid split value at row {idx + 1}: {assigned_split!r}. "
                    "Expected train, val, or test."
                )

        cleaned = prep["cleaned_text"]
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if resolved_split_col and digest in digest_splits:
            previous_split = digest_splits[digest]
            if previous_split != assigned_split:
                raise ValueError(
                    f"Exact duplicate text crosses splits: {previous_split} and {assigned_split}. "
                    "Fix the dataset split leakage before importing."
                )
        if digest in seen_hashes:
            exact_duplicate_count += 1
            if len(issues_sample) < 25:
                issues_sample.append({"row_index": idx + 1, "issue": "exact_duplicate", "detail": f"Duplicate text SHA-256 {digest[:12]}"})
            continue

        near_sig = compute_near_duplicate_signature(cleaned)
        if resolved_split_col:
            previous_split = near_signature_splits.get(near_sig)
            if previous_split and previous_split != assigned_split:
                raise ValueError(
                    f"Near-duplicate text crosses splits: {previous_split} and {assigned_split}. "
                    "Review the dataset for leakage before importing."
                )
            if previous_split == assigned_split:
                near_duplicate_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append({"row_index": idx + 1, "issue": "near_duplicate", "detail": f"Near-duplicate normalized signature {near_sig[:12]}"})
                continue
            near_signature_splits[near_sig] = assigned_split
            digest_splits[digest] = assigned_split
        if near_sig in seen_near_sigs:
            near_duplicate_count += 1
            if len(issues_sample) < 25:
                issues_sample.append({"row_index": idx + 1, "issue": "near_duplicate", "detail": f"Near-duplicate normalized signature {near_sig[:12]}"})
            continue

        seen_hashes.add(digest)
        seen_near_sigs.add(near_sig)
        if prep["truncated"]:
            truncated_token_count += 1

        sample_id = f"{dataset_id}_{digest[:12]}"
        grp = (
            str(row.get(resolved_group_col)).strip()
            if resolved_group_col and row.get(resolved_group_col) not in (None, "")
            else f"row_{idx}"
        )
        valid_rows.append(
            {
                "sample_id": sample_id,
                "text_content": prep["original_text"],
                "cleaned_text": cleaned,
                "sha256": digest,
                "near_dup_sig": near_sig,
                "label": label,
                "char_length": prep["char_length"],
                "word_count": prep["word_count"],
                "source_group": grp,
                "split": assigned_split,
            }
        )

    duplicate_total = exact_duplicate_count + near_duplicate_count
    invalid_total = missing_text_count + empty_text_count + missing_label_count + invalid_label_count

    if not valid_rows:
        raise ValueError(
            f"No valid text samples ingested from '{file_path.name}'. "
            f"(Missing text: {missing_text_count}, empty/short: {empty_text_count}, "
            f"missing labels: {missing_label_count}, invalid labels: {invalid_label_count}, duplicates: {duplicate_total})."
        )

    if resolved_split_col:
        group_splits = {}
        for r in valid_rows:
            group = str(r.get("source_group") or "").strip()
            current_split = r["split"]
            if group in group_splits and group_splits[group] != current_split:
                raise ValueError(
                    f"Source group {group!r} appears in multiple splits: "
                    f"{group_splits[group]} and {current_split}."
                )
            group_splits[group] = current_split
    elif auto_split:
        assign_stratified_group_splits(valid_rows, split_cfg)
    else:
        for r in valid_rows:
            r["split"] = None
    split_summary = build_split_summary(valid_rows, split_cfg)

    class_counts = Counter(r["label"] for r in valid_rows)
    length_stats = compute_text_length_stats([r["cleaned_text"] for r in valid_rows])
    validation_status = "validated_with_warnings" if (invalid_total > 0 or duplicate_total > 0) else "validated"

    validation_report = {
        "dataset_type": "Text",
        "text_column": resolved_text_col,
        "label_column": resolved_label_col,
        "source_group_column": resolved_group_col,
        "split_column": resolved_split_col,
        "total_rows": len(rows),
        "valid_samples": len(valid_rows),
        "real_count": class_counts.get("REAL", 0),
        "fake_count": class_counts.get("FAKE", 0),
        "missing_text_count": missing_text_count,
        "empty_text_count": empty_text_count,
        "missing_label_count": missing_label_count,
        "invalid_label_count": invalid_label_count,
        "invalid_labels_found": sorted(invalid_labels_found),
        "invalid_count": invalid_total,
        "exact_duplicate_count": exact_duplicate_count,
        "near_duplicate_count": near_duplicate_count,
        "duplicate_count": duplicate_total,
        "truncated_over_512_tokens": truncated_token_count,
        "text_length_stats": length_stats,
        "preprocessing_config": {
            "unescape_html": prep_cfg.unescape_html,
            "normalize_whitespace": prep_cfg.normalize_whitespace,
            "replace_urls": prep_cfg.replace_urls,
            "lowercase": prep_cfg.lowercase,
            "max_tokens_estimate": prep_cfg.max_tokens_estimate,
            "preserves_original_text": True,
        },
        "issues_sample": issues_sample[:25],
    }

    now = utc_now()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO text_datasets (
                dataset_id, dataset_name, description, source_filename, total_rows, valid_samples,
                duplicate_count, invalid_count, text_column, label_column, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                resolved_name,
                description.strip() or f"Text dataset ({ext.lstrip('.').upper()})",
                file_path.name,
                len(rows),
                len(valid_rows),
                duplicate_total,
                invalid_total,
                resolved_text_col,
                resolved_label_col,
                now,
            ),
        )
        for r in valid_rows:
            conn.execute(
                """
                INSERT INTO text_samples (
                    dataset_id, sample_id, text_content, cleaned_text, sha256, label,
                    char_length, word_count, source_group, dataset_name, split, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sample_id) DO UPDATE SET
                    dataset_id=excluded.dataset_id,
                    label=excluded.label,
                    split=excluded.split
                """,
                (
                    dataset_id,
                    r["sample_id"],
                    r["text_content"],
                    r["cleaned_text"],
                    r["sha256"],
                    r["label"],
                    r["char_length"],
                    r["word_count"],
                    r["source_group"],
                    resolved_name,
                    r.get("split"),
                    now,
                ),
            )
        _register_dataset(
            conn,
            dataset_id=dataset_id,
            dataset_name=resolved_name,
            description=description.strip() or f"Text classification dataset ({file_path.name})",
            dataset_type="Text",
            task_subtype="text_verification",
            source_filename=file_path.name,
            total_rows=len(rows),
            valid_samples=len(valid_rows),
            real_count=class_counts.get("REAL", 0),
            fake_count=class_counts.get("FAKE", 0),
            invalid_count=invalid_total,
            duplicate_count=duplicate_total,
            missing_modality_count=0,
            dataset_size_bytes=dataset_size_bytes,
            validation_status=validation_status,
            validation_report=validation_report,
            split_summary=split_summary,
            created_at=now,
        )
        conn.commit()

    log_preprocessing(
        resolved_name,
        "text_dataset_ingestion",
        "completed",
        f"Ingested {len(valid_rows)} valid text samples from {file_path.name} "
        f"({duplicate_total} duplicates, {invalid_total} invalid/missing rows reported).",
    )
    summary = get_text_dataset_summary()
    summary["ingested_dataset_id"] = dataset_id
    summary["validation_report"] = validation_report
    summary["split_summary"] = split_summary
    return summary


def get_text_dataset_summary() -> dict[str, Any]:
    init_db()
    with get_connection() as conn:
        uploads = [dict(r) for r in conn.execute("SELECT * FROM text_datasets ORDER BY id DESC").fetchall()]
        samples = [dict(r) for r in conn.execute("SELECT * FROM text_samples ORDER BY id DESC").fetchall()]

    class_dist = dict(Counter(s["label"] for s in samples))
    split_dist = dict(Counter((s["split"] or "unassigned") for s in samples))
    avg_words = round(sum(s["word_count"] for s in samples) / len(samples), 1) if samples else 0.0

    return {
        "total_samples": len(samples),
        "real_count": class_dist.get("REAL", 0),
        "fake_count": class_dist.get("FAKE", 0),
        "duplicate_count": sum(u["duplicate_count"] for u in uploads),
        "invalid_count": sum(u["invalid_count"] for u in uploads),
        "avg_word_count": avg_words,
        "uploads": uploads,
        "distributions": {
            "class_label": class_dist,
            "split": split_dist,
        },
        "sample_preview": samples[:25],
    }


def ingest_multimodal_dataset(
    file_path: Path,
    dataset_name: str | None = None,
    description: str = "",
    text_column: str = "text",
    image_column: str = "image_path",
    label_column: str = "label",
    sample_id_column: str | None = None,
    image_label_column: str | None = None,
    source_group_column: str | None = None,
    task_subtype: str = "multimodal_verification",
    auto_split: bool = True,
    train_ratio: float = SPLIT_RATIOS["train"],
    val_ratio: float = SPLIT_RATIOS["val"],
    test_ratio: float = SPLIT_RATIOS["test"],
    random_seed: int = RANDOM_SEED,
    stratify: bool = True,
) -> dict[str, Any]:
    """
    Ingest a paired Multimodal Text-Image dataset (.zip with metadata + images, OR .csv/.json/.jsonl
    with valid local image paths). Strictly pairs records without ever mixing unrelated text & images.
    Tracks missing modalities, corrupted images, invalid/incompatible labels, and keeps pairs in one split.
    """
    init_db()
    if not file_path.is_file():
        raise FileNotFoundError(f"Multimodal dataset file not found: {file_path}")

    split_cfg = _safe_split_config(train_ratio, val_ratio, test_ratio, random_seed, stratify)
    prep_cfg = TextPreprocessingConfig()
    resolved_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", (dataset_name or file_path.stem).strip()) or "multimodal_dataset"
    dataset_id = f"ds_mm_{uuid.uuid4().hex[:10]}"
    dest_images_dir = MULTIMODAL_DIR / dataset_id / "images"
    dest_images_dir.mkdir(parents=True, exist_ok=True)

    ext = file_path.suffix.lower()
    zip_member_index: dict[str, zipfile.ZipInfo] = {}
    zip_basename_index: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)
    zf_handle: zipfile.ZipFile | None = None

    try:
        if ext == ".zip":
            if not zipfile.is_zipfile(file_path):
                raise ValueError(f"'{file_path.name}' is not a valid ZIP archive.")
            zf_handle = zipfile.ZipFile(file_path, "r")
            members = [m for m in zf_handle.infolist() if not m.is_dir() and not m.filename.startswith("__MACOSX")]
            meta_member = None
            for m in members:
                fn = Path(m.filename).name
                if fn.startswith("."):
                    continue
                msuf = Path(fn).suffix.lower()
                if msuf in (".csv", ".json", ".jsonl") and meta_member is None:
                    meta_member = m
                elif msuf in ALLOWED_IMAGE_EXTENSIONS:
                    norm_member_path = m.filename.replace("\\", "/").lstrip("./")
                    zip_member_index[norm_member_path] = m
                    zip_basename_index[fn.lower()].append(m)
            if meta_member is None:
                raise ValueError(
                    "Multimodal ZIP archive must contain a paired metadata file (.csv, .json, or .jsonl) alongside the images."
                )
            raw_text = zf_handle.read(meta_member).decode("utf-8", errors="replace")
            rows, columns = _parse_tabular_text(raw_text, Path(meta_member.filename).suffix.lower())
        elif ext in (".csv", ".json", ".jsonl"):
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")
            rows, columns = _parse_tabular_text(raw_text, ext)
        else:
            raise ValueError("Multimodal datasets require a .zip (metadata + images) or .csv/.json/.jsonl metadata file.")

        resolved_text_col = text_column
        if columns and resolved_text_col not in columns:
            auto_txt, _, _ = _match_column_candidates(columns, TEXT_COL_CANDIDATES)
            if text_column == "text" and auto_txt:
                resolved_text_col = auto_txt
            else:
                raise ValueError(f"Text column '{text_column}' not found. Available: {', '.join(columns)}")

        resolved_img_col = image_column
        if columns and resolved_img_col not in columns:
            auto_img, _, _ = _match_column_candidates(columns, IMAGE_COL_CANDIDATES)
            if image_column == "image_path" and auto_img:
                resolved_img_col = auto_img
            else:
                raise ValueError(f"Image path column '{image_column}' not found. Available: {', '.join(columns)}")

        resolved_label_col = label_column
        if columns and resolved_label_col not in columns:
            auto_lbl, _, _ = _match_column_candidates(columns, LABEL_COL_CANDIDATES)
            if label_column == "label" and auto_lbl:
                resolved_label_col = auto_lbl
            else:
                raise ValueError(f"Label column '{label_column}' not found. Available: {', '.join(columns)}")

        resolved_id_col = sample_id_column
        if not resolved_id_col and columns:
            auto_id, _, _ = _match_column_candidates(columns, SAMPLE_ID_CANDIDATES)
            resolved_id_col = auto_id

        resolved_group_col = source_group_column
        if not resolved_group_col and columns:
            auto_grp, _, _ = _match_column_candidates(columns, SOURCE_GROUP_CANDIDATES)
            resolved_group_col = auto_grp

        with get_connection() as conn:
            seen_pair_hashes = {
                f"{r[0]}:{r[1]}"
                for r in conn.execute("SELECT text_sha256, image_sha256 FROM multimodal_pairs").fetchall()
            }

        valid_rows: list[dict[str, Any]] = []
        issues_sample: list[dict[str, Any]] = []
        missing_text_count = 0
        missing_image_path_count = 0
        missing_image_file_count = 0
        corrupted_image_count = 0
        missing_label_count = 0
        invalid_label_count = 0
        incompatible_label_count = 0
        duplicate_pair_count = 0
        dataset_size_bytes = 0

        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                invalid_label_count += 1
                continue

            raw_sid = str(row.get(resolved_id_col) or "").strip() if resolved_id_col else ""
            record_ref = raw_sid or f"row_{idx + 1}"

            # 1. Text modality validation
            prep = prepare_tokenizer_input(row.get(resolved_text_col), prep_cfg)
            if prep["is_missing"] or not prep["valid"]:
                missing_text_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append({"row_index": idx + 1, "sample_ref": record_ref, "issue": "missing_text_modality", "detail": "Text field missing or empty"})
                continue

            # 2. Label validation & compatibility
            label, lbl_status = _normalize_binary_label(row.get(resolved_label_col))
            if lbl_status == "missing":
                missing_label_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append({"row_index": idx + 1, "sample_ref": record_ref, "issue": "missing_label", "detail": f"Missing '{resolved_label_col}'"})
                continue
            if label not in ("REAL", "FAKE"):
                invalid_label_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append({"row_index": idx + 1, "sample_ref": record_ref, "issue": "invalid_label", "detail": f"Invalid label '{row.get(resolved_label_col)}'"})
                continue

            if image_label_column and image_label_column in row and row.get(image_label_column) not in (None, ""):
                img_lbl, _ = _normalize_binary_label(row.get(image_label_column))
                if img_lbl in ("REAL", "FAKE") and img_lbl != label:
                    incompatible_label_count += 1
                    if len(issues_sample) < 25:
                        issues_sample.append(
                            {"row_index": idx + 1, "sample_ref": record_ref, "issue": "incompatible_modality_labels", "detail": f"Text label '{label}' conflicts with image label '{img_lbl}'"}
                        )
                    continue

            # 3. Image modality path resolution & integrity verification
            raw_img_ref = str(row.get(resolved_img_col) or "").strip()
            if not raw_img_ref or raw_img_ref.lower() in ("nan", "null", "none", "n/a"):
                missing_image_path_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append({"row_index": idx + 1, "sample_ref": record_ref, "issue": "missing_image_path", "detail": f"Empty '{resolved_img_col}' field"})
                continue

            img_bytes: bytes | None = None
            img_fname = Path(raw_img_ref).name

            if zf_handle is not None:
                norm_ref = raw_img_ref.replace("\\", "/").lstrip("./")
                matched_info = zip_member_index.get(norm_ref)
                if matched_info is None:
                    # Fallback to unique basename match inside ZIP
                    candidates = zip_basename_index.get(img_fname.lower(), [])
                    if len(candidates) == 1:
                        matched_info = candidates[0]
                if matched_info is None:
                    missing_image_file_count += 1
                    if len(issues_sample) < 25:
                        issues_sample.append({"row_index": idx + 1, "sample_ref": record_ref, "issue": "missing_image_file", "detail": f"Image '{raw_img_ref}' not found in ZIP archive"})
                    continue
                img_bytes = zf_handle.read(matched_info)
            else:
                cand_path = Path(raw_img_ref)
                if not cand_path.is_absolute():
                    rel_parent = file_path.parent / cand_path
                    cand_path = rel_parent if rel_parent.is_file() else (IMAGES_DIR / cand_path)
                if not cand_path.is_file():
                    missing_image_file_count += 1
                    if len(issues_sample) < 25:
                        issues_sample.append({"row_index": idx + 1, "sample_ref": record_ref, "issue": "missing_image_file", "detail": f"Image '{raw_img_ref}' not found on disk"})
                    continue
                img_bytes = cand_path.read_bytes()

            ext_img = Path(img_fname).suffix.lower() or ".png"
            if ext_img not in ALLOWED_IMAGE_EXTENSIONS:
                corrupted_image_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append({"row_index": idx + 1, "sample_ref": record_ref, "issue": "unsupported_image_format", "detail": f"Unsupported extension '{ext_img}'"})
                continue

            check = inspect_image_bytes(img_bytes, img_fname)
            if not check["valid"]:
                corrupted_image_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append({"row_index": idx + 1, "sample_ref": record_ref, "issue": "corrupted_image", "detail": check.get("reason", "Corrupted image bytes")})
                continue

            text_sha = hashlib.sha256(prep["cleaned_text"].encode("utf-8")).hexdigest()
            img_sha = hashlib.sha256(img_bytes).hexdigest()
            pair_digest_key = f"{text_sha}:{img_sha}"
            if pair_digest_key in seen_pair_hashes:
                duplicate_pair_count += 1
                if len(issues_sample) < 25:
                    issues_sample.append({"row_index": idx + 1, "sample_ref": record_ref, "issue": "duplicate_pair", "detail": "Identical text+image pair already ingested"})
                continue
            seen_pair_hashes.add(pair_digest_key)

            pair_key = raw_sid or f"{text_sha[:10]}_{img_sha[:10]}"
            sample_id = f"{dataset_id}_{hashlib.sha256(pair_digest_key.encode()).hexdigest()[:12]}"
            out_img_path = dest_images_dir / f"{sample_id}{ext_img}"
            out_img_path.write_bytes(img_bytes)
            dataset_size_bytes += len(img_bytes) + len(prep["original_text"].encode("utf-8"))

            grp = (
                str(row.get(resolved_group_col)).strip()
                if resolved_group_col and row.get(resolved_group_col) not in (None, "")
                else pair_key
            )

            valid_rows.append(
                {
                    "sample_id": sample_id,
                    "pair_key": pair_key,
                    "original_text": prep["original_text"],
                    "cleaned_text": prep["cleaned_text"],
                    "text_sha256": text_sha,
                    "near_dup_sig": compute_near_duplicate_signature(prep["cleaned_text"]),
                    "word_count": prep["word_count"],
                    "image_path": str(out_img_path),
                    "image_filename": img_fname,
                    "image_sha256": img_sha,
                    "image_format": check["format"],
                    "image_width": check["width"],
                    "image_height": check["height"],
                    "image_size_bytes": len(img_bytes),
                    "label": label,
                    "source_group": grp,
                }
            )
    finally:
        if zf_handle is not None:
            zf_handle.close()

    missing_modality_total = missing_text_count + missing_image_path_count + missing_image_file_count
    invalid_total = missing_modality_total + corrupted_image_count + missing_label_count + invalid_label_count + incompatible_label_count

    if not valid_rows:
        raise ValueError(
            f"No valid paired multimodal samples ingested from '{file_path.name}'. "
            f"(Missing text: {missing_text_count}, missing image path/file: {missing_image_path_count + missing_image_file_count}, "
            f"corrupted image: {corrupted_image_count}, invalid/incompatible label: {invalid_label_count + incompatible_label_count})."
        )

    if auto_split:
        assign_stratified_group_splits(valid_rows, split_cfg)
    else:
        for r in valid_rows:
            r["split"] = None
    split_summary = build_split_summary(valid_rows, split_cfg)

    class_counts = Counter(r["label"] for r in valid_rows)
    validation_status = "validated_with_warnings" if (invalid_total > 0 or duplicate_pair_count > 0) else "validated"

    validation_report = {
        "dataset_type": "Multimodal",
        "task_subtype": task_subtype,
        "text_column": resolved_text_col,
        "image_column": resolved_img_col,
        "label_column": resolved_label_col,
        "sample_id_column": resolved_id_col,
        "source_group_column": resolved_group_col,
        "total_rows": len(rows),
        "valid_pairs": len(valid_rows),
        "real_count": class_counts.get("REAL", 0),
        "fake_count": class_counts.get("FAKE", 0),
        "missing_text_count": missing_text_count,
        "missing_image_path_count": missing_image_path_count,
        "missing_image_file_count": missing_image_file_count,
        "missing_modality_count": missing_modality_total,
        "corrupted_image_count": corrupted_image_count,
        "missing_label_count": missing_label_count,
        "invalid_label_count": invalid_label_count,
        "incompatible_label_count": incompatible_label_count,
        "invalid_count": invalid_total,
        "duplicate_pair_count": duplicate_pair_count,
        "text_length_stats": compute_text_length_stats([r["cleaned_text"] for r in valid_rows]),
        "format_distribution": dict(Counter(r["image_format"] for r in valid_rows)),
        "issues_sample": issues_sample[:25],
    }

    now = utc_now()
    with get_connection() as conn:
        for r in valid_rows:
            conn.execute(
                """
                INSERT INTO multimodal_pairs (
                    dataset_id, dataset_name, sample_id, pair_key,
                    original_text, cleaned_text, text_sha256, word_count,
                    image_path, image_filename, image_sha256, image_format,
                    image_width, image_height, image_size_bytes,
                    label, source_group, split, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sample_id) DO UPDATE SET
                    split=excluded.split,
                    label=excluded.label
                """,
                (
                    dataset_id,
                    resolved_name,
                    r["sample_id"],
                    r["pair_key"],
                    r["original_text"],
                    r["cleaned_text"],
                    r["text_sha256"],
                    r["word_count"],
                    r["image_path"],
                    r["image_filename"],
                    r["image_sha256"],
                    r["image_format"],
                    r["image_width"],
                    r["image_height"],
                    r["image_size_bytes"],
                    r["label"],
                    r["source_group"],
                    r.get("split"),
                    now,
                ),
            )
        _register_dataset(
            conn,
            dataset_id=dataset_id,
            dataset_name=resolved_name,
            description=description.strip() or f"Paired text-image multimodal dataset ({file_path.name})",
            dataset_type="Multimodal",
            task_subtype=task_subtype,
            source_filename=file_path.name,
            total_rows=len(rows),
            valid_samples=len(valid_rows),
            real_count=class_counts.get("REAL", 0),
            fake_count=class_counts.get("FAKE", 0),
            invalid_count=invalid_total,
            duplicate_count=duplicate_pair_count,
            missing_modality_count=missing_modality_total,
            dataset_size_bytes=dataset_size_bytes,
            validation_status=validation_status,
            validation_report=validation_report,
            split_summary=split_summary,
            created_at=now,
        )
        conn.commit()

    log_preprocessing(
        resolved_name,
        "multimodal_pair_ingestion",
        "completed",
        f"Ingested {len(valid_rows)} paired text-image samples from {file_path.name} "
        f"(missing modalities: {missing_modality_total}, corrupted images: {corrupted_image_count}, duplicates: {duplicate_pair_count}).",
    )

    summary = get_multimodal_dataset_summary()
    summary["ingested_dataset_id"] = dataset_id
    summary["validation_report"] = validation_report
    summary["split_summary"] = split_summary
    return summary


def get_multimodal_dataset_summary() -> dict[str, Any]:
    init_db()
    with get_connection() as conn:
        pairs = [dict(r) for r in conn.execute("SELECT * FROM multimodal_pairs ORDER BY id DESC").fetchall()]
        reg = [dict(r) for r in conn.execute("SELECT * FROM dataset_registry WHERE dataset_type = 'Multimodal' ORDER BY created_at DESC").fetchall()]

    class_dist = dict(Counter(p["label"] for p in pairs))
    split_dist = dict(Counter((p["split"] or "unassigned") for p in pairs))
    return {
        "total_pairs": len(pairs),
        "real_count": class_dist.get("REAL", 0),
        "fake_count": class_dist.get("FAKE", 0),
        "datasets_count": len(reg),
        "missing_modality_count": sum(r["missing_modality_count"] for r in reg),
        "invalid_count": sum(r["invalid_count"] for r in reg),
        "duplicate_count": sum(r["duplicate_count"] for r in reg),
        "distributions": {
            "class_label": class_dist,
            "split": split_dist,
        },
        "sample_preview": pairs[:24],
    }


def get_multimodal_pair_image_path(sample_id: str) -> str | None:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT image_path FROM multimodal_pairs WHERE sample_id = ?", (sample_id,)).fetchone()
    return row["image_path"] if row else None


def _sync_legacy_datasets_into_registry(conn: Any) -> None:
    """Ensure any Phase 1-3 datasets uploaded before dataset_registry exist in the registry list."""
    existing_ids = {r[0] for r in conn.execute("SELECT dataset_id FROM dataset_registry").fetchall()}

    for row in conn.execute("SELECT * FROM datasets").fetchall():
        d = dict(row)
        ds_id = d.get("dataset_id") or f"legacy_img_{d['id']}_{d['dataset_name']}"
        if ds_id in existing_ids:
            continue
        samples = [
            dict(r)
            for r in conn.execute("SELECT * FROM image_samples WHERE dataset_name = ?", (d["dataset_name"],)).fetchall()
        ]
        if not samples:
            continue
        cls_counts = Counter(s["label"] for s in samples)
        size_bytes = sum(int(s.get("file_size_bytes") or 0) for s in samples)
        split_summary = build_split_summary(samples, SplitConfig())
        _register_dataset(
            conn,
            dataset_id=ds_id,
            dataset_name=d["dataset_name"],
            description=d.get("description") or f"Legacy image dataset ({d['upload_type']})",
            dataset_type="Image",
            task_subtype=d.get("task_subtype") or "ai_generated_image",
            source_filename=d["source_filename"],
            total_rows=d["total_files"],
            valid_samples=len(samples),
            real_count=cls_counts.get("REAL", 0),
            fake_count=cls_counts.get("FAKE", 0),
            invalid_count=d["corrupted_count"],
            duplicate_count=d["duplicate_count"],
            missing_modality_count=0,
            dataset_size_bytes=size_bytes,
            validation_status="validated_with_warnings" if d["corrupted_count"] > 0 else "validated",
            validation_report={"legacy_sync": True, "valid_samples": len(samples)},
            split_summary=split_summary,
            created_at=d["created_at"],
        )
        conn.execute("UPDATE image_samples SET dataset_id = ? WHERE dataset_name = ? AND dataset_id IS NULL", (ds_id, d["dataset_name"]))
        conn.execute("UPDATE datasets SET dataset_id = ? WHERE id = ?", (ds_id, d["id"]))
        existing_ids.add(ds_id)

    for row in conn.execute("SELECT * FROM text_datasets").fetchall():
        d = dict(row)
        ds_id = d.get("dataset_id") or f"legacy_txt_{d['id']}_{d['dataset_name']}"
        if ds_id in existing_ids:
            continue
        samples = [
            dict(r)
            for r in conn.execute("SELECT * FROM text_samples WHERE dataset_name = ?", (d["dataset_name"],)).fetchall()
        ]
        if not samples:
            continue
        cls_counts = Counter(s["label"] for s in samples)
        size_bytes = sum(len(str(s.get("text_content") or "").encode("utf-8")) for s in samples)
        split_summary = build_split_summary(samples, SplitConfig())
        _register_dataset(
            conn,
            dataset_id=ds_id,
            dataset_name=d["dataset_name"],
            description=d.get("description") or f"Text dataset ({d['source_filename']})",
            dataset_type="Text",
            task_subtype="text_verification",
            source_filename=d["source_filename"],
            total_rows=d["total_rows"],
            valid_samples=len(samples),
            real_count=cls_counts.get("REAL", 0),
            fake_count=cls_counts.get("FAKE", 0),
            invalid_count=d["invalid_count"],
            duplicate_count=d["duplicate_count"],
            missing_modality_count=0,
            dataset_size_bytes=size_bytes,
            validation_status="validated_with_warnings" if d["invalid_count"] > 0 else "validated",
            validation_report={"legacy_sync": True, "text_column": d["text_column"], "label_column": d["label_column"]},
            split_summary=split_summary,
            created_at=d["created_at"],
        )
        conn.execute("UPDATE text_samples SET dataset_id = ? WHERE dataset_name = ? AND dataset_id IS NULL", (ds_id, d["dataset_name"]))
        conn.execute("UPDATE text_datasets SET dataset_id = ? WHERE id = ?", (ds_id, d["id"]))
        existing_ids.add(ds_id)
    conn.commit()


def list_datasets(
    search: str | None = None,
    dataset_type: str | None = None,
    validation_status: str | None = None,
) -> dict[str, Any]:
    """List all datasets in dataset_registry with optional search, type, and validation status filtering."""
    init_db()
    with get_connection() as conn:
        _sync_legacy_datasets_into_registry(conn)
        rows = [dict(r) for r in conn.execute("SELECT * FROM dataset_registry ORDER BY created_at DESC").fetchall()]

    items: list[dict[str, Any]] = []
    q = (search or "").strip().lower()
    t_filter = (dataset_type or "").strip().lower()
    s_filter = (validation_status or "").strip().lower()

    for r in rows:
        if t_filter and t_filter != "all" and r["dataset_type"].lower() != t_filter:
            continue
        if s_filter and s_filter != "all" and r["validation_status"].lower() != s_filter:
            continue
        if q:
            hay = f"{r['dataset_name']} {r.get('description') or ''} {r['source_filename']} {r.get('task_subtype') or ''}".lower()
            if q not in hay:
                continue
        split_summary = json.loads(r["split_config_json"]) if r.get("split_config_json") else None
        items.append(
            {
                "dataset_id": r["dataset_id"],
                "dataset_name": r["dataset_name"],
                "description": r["description"],
                "dataset_type": r["dataset_type"],
                "task_subtype": r["task_subtype"],
                "source_filename": r["source_filename"],
                "total_rows": r["total_rows"],
                "valid_samples": r["valid_samples"],
                "real_count": r["real_count"],
                "fake_count": r["fake_count"],
                "invalid_count": r["invalid_count"],
                "duplicate_count": r["duplicate_count"],
                "missing_modality_count": r["missing_modality_count"],
                "dataset_size_bytes": r["dataset_size_bytes"],
                "validation_status": r["validation_status"],
                "split_summary": split_summary,
                "created_at": r["created_at"],
            }
        )

    return {
        "total_datasets": len(rows),
        "filtered_count": len(items),
        "datasets": items,
    }


def get_dataset_details(dataset_id: str) -> dict[str, Any]:
    """Fetch complete metadata, validation report, split audit, and sample previews for a dataset."""
    init_db()
    with get_connection() as conn:
        _sync_legacy_datasets_into_registry(conn)
        reg = conn.execute("SELECT * FROM dataset_registry WHERE dataset_id = ?", (dataset_id,)).fetchone()
        if not reg:
            raise ValueError(f"Dataset '{dataset_id}' not found.")
        meta = dict(reg)
        dtype = meta["dataset_type"]

        if dtype == "Image":
            all_samples = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM image_samples WHERE dataset_id = ? OR (dataset_id IS NULL AND dataset_name = ?) ORDER BY id DESC",
                    (dataset_id, meta["dataset_name"]),
                ).fetchall()
            ]
        elif dtype == "Text":
            all_samples = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM text_samples WHERE dataset_id = ? OR (dataset_id IS NULL AND dataset_name = ?) ORDER BY id DESC",
                    (dataset_id, meta["dataset_name"]),
                ).fetchall()
            ]
            for s in all_samples:
                s["near_dup_sig"] = compute_near_duplicate_signature(s.get("cleaned_text") or "")
        else:
            all_samples = [
                dict(r)
                for r in conn.execute("SELECT * FROM multimodal_pairs WHERE dataset_id = ? ORDER BY id DESC", (dataset_id,)).fetchall()
            ]
            for s in all_samples:
                s["near_dup_sig"] = compute_near_duplicate_signature(s.get("cleaned_text") or "")

    stored_split = json.loads(meta["split_config_json"]) if meta.get("split_config_json") else {}
    cfg_dict = stored_split.get("config") or {}
    cfg = SplitConfig(
        train_ratio=float(cfg_dict.get("train_ratio", SPLIT_RATIOS["train"])),
        val_ratio=float(cfg_dict.get("val_ratio", SPLIT_RATIOS["val"])),
        test_ratio=float(cfg_dict.get("test_ratio", SPLIT_RATIOS["test"])),
        random_seed=int(cfg_dict.get("random_seed", RANDOM_SEED)),
        stratify=bool(cfg_dict.get("stratify", True)),
        group_by_duplicates=True,
    )
    live_split_summary = build_split_summary(all_samples, cfg)

    validation_report = json.loads(meta["validation_report_json"]) if meta.get("validation_report_json") else {}

    return {
        "dataset": {
            "dataset_id": meta["dataset_id"],
            "dataset_name": meta["dataset_name"],
            "description": meta["description"],
            "dataset_type": dtype,
            "task_subtype": meta["task_subtype"],
            "source_filename": meta["source_filename"],
            "total_rows": meta["total_rows"],
            "valid_samples": meta["valid_samples"],
            "real_count": meta["real_count"],
            "fake_count": meta["fake_count"],
            "invalid_count": meta["invalid_count"],
            "duplicate_count": meta["duplicate_count"],
            "missing_modality_count": meta["missing_modality_count"],
            "dataset_size_bytes": meta["dataset_size_bytes"],
            "validation_status": meta["validation_status"],
            "created_at": meta["created_at"],
        },
        "validation_report": validation_report,
        "split_summary": live_split_summary,
        "sample_preview": all_samples[:30],
    }


def resplit_dataset(
    dataset_id: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    stratify: bool = True,
) -> dict[str, Any]:
    """Re-run reproducible, leakage-free stratified splitting on an existing dataset."""
    init_db()
    cfg = _safe_split_config(train_ratio, val_ratio, test_ratio, random_seed, stratify)

    with get_connection() as conn:
        _sync_legacy_datasets_into_registry(conn)
        reg = conn.execute("SELECT * FROM dataset_registry WHERE dataset_id = ?", (dataset_id,)).fetchone()
        if not reg:
            raise ValueError(f"Dataset '{dataset_id}' not found.")
        meta = dict(reg)
        dtype = meta["dataset_type"]

        if dtype == "Image":
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM image_samples WHERE dataset_id = ? OR (dataset_id IS NULL AND dataset_name = ?)",
                    (dataset_id, meta["dataset_name"]),
                ).fetchall()
            ]
            assign_stratified_group_splits(rows, cfg)
            for r in rows:
                conn.execute("UPDATE image_samples SET split = ?, dataset_id = ? WHERE sample_id = ?", (r["split"], dataset_id, r["sample_id"]))
        elif dtype == "Text":
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM text_samples WHERE dataset_id = ? OR (dataset_id IS NULL AND dataset_name = ?)",
                    (dataset_id, meta["dataset_name"]),
                ).fetchall()
            ]
            for r in rows:
                r["near_dup_sig"] = compute_near_duplicate_signature(r.get("cleaned_text") or "")
            assign_stratified_group_splits(rows, cfg)
            for r in rows:
                conn.execute("UPDATE text_samples SET split = ?, dataset_id = ? WHERE sample_id = ?", (r["split"], dataset_id, r["sample_id"]))
        else:
            rows = [dict(r) for r in conn.execute("SELECT * FROM multimodal_pairs WHERE dataset_id = ?", (dataset_id,)).fetchall()]
            for r in rows:
                r["near_dup_sig"] = compute_near_duplicate_signature(r.get("cleaned_text") or "")
            assign_stratified_group_splits(rows, cfg)
            for r in rows:
                conn.execute("UPDATE multimodal_pairs SET split = ? WHERE sample_id = ?", (r["split"], r["sample_id"]))

        split_summary = build_split_summary(rows, cfg)
        conn.execute(
            "UPDATE dataset_registry SET split_config_json = ? WHERE dataset_id = ?",
            (json.dumps(split_summary, ensure_ascii=False), dataset_id),
        )
        conn.commit()

    log_preprocessing(
        meta["dataset_name"],
        "reproducible_resplit",
        "completed",
        f"Updated {dtype} dataset splits ({train_ratio:.0%}/{val_ratio:.0%}/{test_ratio:.0%}, seed={random_seed}, stratify={stratify}).",
    )
    return get_dataset_details(dataset_id)


def delete_dataset(dataset_id: str) -> dict[str, Any]:
    """Delete a dataset from SQLite and clean up its managed image storage directory safely."""
    init_db()
    with get_connection() as conn:
        _sync_legacy_datasets_into_registry(conn)
        reg = conn.execute("SELECT * FROM dataset_registry WHERE dataset_id = ?", (dataset_id,)).fetchone()
        if not reg:
            raise ValueError(f"Dataset '{dataset_id}' not found.")
        meta = dict(reg)
        dtype = meta["dataset_type"]

        if dtype == "Image":
            conn.execute("DELETE FROM image_samples WHERE dataset_id = ? OR (dataset_id IS NULL AND dataset_name = ?)", (dataset_id, meta["dataset_name"]))
            conn.execute("DELETE FROM datasets WHERE dataset_id = ? OR (dataset_id IS NULL AND dataset_name = ?)", (dataset_id, meta["dataset_name"]))
            target_dir = IMAGES_DIR / dataset_id
            if target_dir.is_dir() and target_dir.resolve().parent == IMAGES_DIR.resolve():
                shutil.rmtree(target_dir, ignore_errors=True)
        elif dtype == "Text":
            conn.execute("DELETE FROM text_samples WHERE dataset_id = ? OR (dataset_id IS NULL AND dataset_name = ?)", (dataset_id, meta["dataset_name"]))
            conn.execute("DELETE FROM text_datasets WHERE dataset_id = ? OR (dataset_id IS NULL AND dataset_name = ?)", (dataset_id, meta["dataset_name"]))
        else:
            conn.execute("DELETE FROM multimodal_pairs WHERE dataset_id = ?", (dataset_id,))
            target_dir = MULTIMODAL_DIR / dataset_id
            if target_dir.is_dir() and target_dir.resolve().parent == MULTIMODAL_DIR.resolve():
                shutil.rmtree(target_dir, ignore_errors=True)

        conn.execute("DELETE FROM dataset_registry WHERE dataset_id = ?", (dataset_id,))
        conn.commit()

    log_preprocessing(
        meta["dataset_name"],
        "dataset_deleted",
        "completed",
        f"Deleted {dtype} dataset '{meta['dataset_name']}' ({dataset_id}).",
    )
    return {"status": "deleted", "dataset_id": dataset_id, "dataset_name": meta["dataset_name"], "dataset_type": dtype}


def get_dashboard_overview() -> dict[str, Any]:
    init_db()
    checkpoints = inspect_checkpoints()
    text_models_registry = inspect_text_models()
    fusion_models = inspect_fusion_models()
    dataset_summary = get_dataset_summary()
    text_dataset_summary = get_text_dataset_summary()
    multimodal_summary = get_multimodal_dataset_summary()

    with get_connection() as conn:
        evaluations = [dict(r) for r in conn.execute("SELECT * FROM model_evaluations ORDER BY evaluated_at DESC").fetchall()]
        experiments = [dict(r) for r in conn.execute("SELECT * FROM experiments ORDER BY id DESC LIMIT 10").fetchall()]
        experiments_count = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        analyses = [dict(r) for r in conn.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT 10").fetchall()]
        history = [dict(r) for r in conn.execute("SELECT * FROM detection_history ORDER BY id DESC LIMIT 15").fetchall()]
        error_cases = [dict(r) for r in conn.execute("SELECT * FROM error_cases ORDER BY id DESC LIMIT 30").fetchall()]

    cnn_ids = {m["id"] for m in IMAGE_MODELS}
    valid_cnn_evals = [e for e in evaluations if e.get("model_id") in cnn_ids and e.get("f1_macro") is not None]
    best_image_model = max(valid_cnn_evals, key=lambda x: x["f1_macro"] or 0.0) if valid_cnn_evals else None

    trained_cnns = [m for m in checkpoints["image_models"] if m["checkpoint_available"]]
    trained_text = [m for m in text_models_registry["text_models"] if m["status"] == "Trained"]

    return {
        "dataset_total_images": dataset_summary["total_images"],
        "real_images_count": dataset_summary["real_count"],
        "fake_images_count": dataset_summary["fake_count"],
        "dataset_total_texts": text_dataset_summary["total_samples"],
        "real_texts_count": text_dataset_summary["real_count"],
        "fake_texts_count": text_dataset_summary["fake_count"],
        "dataset_total_multimodal": multimodal_summary["total_pairs"],
        "trained_models_count": checkpoints["trained_count"],
        "total_models_count": checkpoints["total_models"],
        "experiments_catalog_count": 6,
        "experiments_executed_count": experiments_count,
        "best_image_model": best_image_model,
        "best_text_model": text_models_registry.get("best_text_model"),
        "multimodal_ready": len(trained_cnns) > 0 and len(trained_text) > 0,
        "evaluations": evaluations,
        "latest_experiments": experiments,
        "recent_analyses": analyses,
        "detection_history": history,
        "error_cases_count": len(error_cases),
        "checkpoints": checkpoints,
        "text_models": text_models_registry,
        "fusion_models": fusion_models,
    }


def get_samples_list(limit: int = 100) -> list[dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM image_samples ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def get_sample_by_id(sample_id: str) -> dict[str, Any] | None:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM image_samples WHERE sample_id = ?", (sample_id,)).fetchone()
    return dict(row) if row else None


def get_error_cases() -> list[dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM error_cases ORDER BY id ASC").fetchall()
    return [dict(r) for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="TruthLens AI Dataset & Checkpoint CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("overview")
    sub.add_parser("checkpoints")
    sub.add_parser("text-models")
    sub.add_parser("image-models")
    sub.add_parser("unified-registry")
    sub.add_parser("comparison")
    sub.add_parser("best-models")
    sub.add_parser("fusion-models")
    sub.add_parser("dataset-summary")
    sub.add_parser("text-dataset-summary")
    sub.add_parser("multimodal-summary")
    sub.add_parser("samples")
    sub.add_parser("error-cases")

    sel_p = sub.add_parser("select-best")
    sel_p.add_argument("--modality", required=True, choices=["text", "image"])
    sel_p.add_argument("--model-id", default=None)

    sub_tr = sub.add_parser("submit-training")
    sub_tr.add_argument("--modality", required=True, choices=["text", "image"])
    sub_tr.add_argument("--config-file", required=True)

    jobs_p = sub.add_parser("training-jobs")
    jobs_p.add_argument("--modality", default=None)
    jobs_p.add_argument("--limit", type=int, default=30)

    list_p = sub.add_parser("list-datasets")
    list_p.add_argument("--search", default="")
    list_p.add_argument("--type", default="all")
    list_p.add_argument("--status", default="all")

    det_p = sub.add_parser("dataset-details")
    det_p.add_argument("--dataset-id", required=True)

    del_p = sub.add_parser("delete-dataset")
    del_p.add_argument("--dataset-id", required=True)

    split_p = sub.add_parser("resplit-dataset")
    split_p.add_argument("--dataset-id", required=True)
    split_p.add_argument("--train-ratio", type=float, default=0.70)
    split_p.add_argument("--val-ratio", type=float, default=0.15)
    split_p.add_argument("--test-ratio", type=float, default=0.15)
    split_p.add_argument("--seed", type=int, default=RANDOM_SEED)
    split_p.add_argument("--no-stratify", action="store_true")

    cols_p = sub.add_parser("inspect-columns")
    cols_p.add_argument("--file", required=True)

    text_p = sub.add_parser("ingest-text")
    text_p.add_argument("--file", required=True)
    text_p.add_argument("--name", default=None)
    text_p.add_argument("--description", default="")
    text_p.add_argument("--text-col", default="text")
    text_p.add_argument("--label-col", default="label")
    text_p.add_argument("--group-col", default=None)
    text_p.add_argument("--split-col", default=None)
    text_p.add_argument("--train-ratio", type=float, default=0.70)
    text_p.add_argument("--val-ratio", type=float, default=0.15)
    text_p.add_argument("--test-ratio", type=float, default=0.15)
    text_p.add_argument("--seed", type=int, default=RANDOM_SEED)
    text_p.add_argument("--no-stratify", action="store_true")
    text_p.add_argument("--no-split", action="store_true")
    folder_p = sub.add_parser("ingest-image-folder")
    folder_p.add_argument("--folder", required=True)
    folder_p.add_argument("--name", default="truthlens_image_dataset")
    folder_p.add_argument("--description", default="Real vs AI-generated image dataset")
    folder_p.add_argument("--provenance", default="documented_image_dataset")
    folder_p.add_argument("--manipulation-type", default="ai_generated")
    folder_p.add_argument("--task-subtype", default="ai_generated_image")

    zip_p = sub.add_parser("ingest-zip")
    zip_p.add_argument("--file", required=True)
    zip_p.add_argument("--name", default=None)
    zip_p.add_argument("--description", default="")
    zip_p.add_argument("--provenance", default="documented_image_dataset")
    zip_p.add_argument("--manipulation-type", default="unspecified")
    zip_p.add_argument("--task-subtype", default="ai_generated_image")
    zip_p.add_argument("--train-ratio", type=float, default=0.70)
    zip_p.add_argument("--val-ratio", type=float, default=0.15)
    zip_p.add_argument("--test-ratio", type=float, default=0.15)
    zip_p.add_argument("--seed", type=int, default=RANDOM_SEED)
    zip_p.add_argument("--no-stratify", action="store_true")
    zip_p.add_argument("--no-split", action="store_true")
    zip_p.add_argument("--preserve-splits", action="store_true")

    img_p = sub.add_parser("ingest-images")
    img_p.add_argument("--manifest", required=True)
    img_p.add_argument("--name", default="uploaded_images")
    img_p.add_argument("--description", default="")
    img_p.add_argument("--label", required=True)
    img_p.add_argument("--provenance", default="documented_image_upload")
    img_p.add_argument("--manipulation-type", default="unspecified")
    img_p.add_argument("--task-subtype", default="ai_generated_image")
    img_p.add_argument("--source-group", default=None)
    img_p.add_argument("--train-ratio", type=float, default=0.70)
    img_p.add_argument("--val-ratio", type=float, default=0.15)
    img_p.add_argument("--test-ratio", type=float, default=0.15)
    img_p.add_argument("--seed", type=int, default=RANDOM_SEED)
    img_p.add_argument("--no-stratify", action="store_true")
    img_p.add_argument("--no-split", action="store_true")

    mm_p = sub.add_parser("ingest-multimodal")
    mm_p.add_argument("--file", required=True)
    mm_p.add_argument("--name", default=None)
    mm_p.add_argument("--description", default="")
    mm_p.add_argument("--text-col", default="text")
    mm_p.add_argument("--image-col", default="image_path")
    mm_p.add_argument("--label-col", default="label")
    mm_p.add_argument("--sample-id-col", default=None)
    mm_p.add_argument("--image-label-col", default=None)
    mm_p.add_argument("--group-col", default=None)
    mm_p.add_argument("--task-subtype", default="multimodal_verification")
    mm_p.add_argument("--train-ratio", type=float, default=0.70)
    mm_p.add_argument("--val-ratio", type=float, default=0.15)
    mm_p.add_argument("--test-ratio", type=float, default=0.15)
    mm_p.add_argument("--seed", type=int, default=RANDOM_SEED)
    mm_p.add_argument("--no-stratify", action="store_true")
    mm_p.add_argument("--no-split", action="store_true")

    insp_p = sub.add_parser("inspect-image")
    insp_p.add_argument("--file", required=True)

    samp_p = sub.add_parser("get-sample")
    samp_p.add_argument("--sample-id", required=True)

    mm_samp_p = sub.add_parser("get-mm-image")
    mm_samp_p.add_argument("--sample-id", required=True)

    args = parser.parse_args()

    if args.command == "overview":
        print(json.dumps(get_dashboard_overview()))
    elif args.command == "checkpoints":
        print(json.dumps(inspect_checkpoints()))
    elif args.command == "text-models":
        print(json.dumps(inspect_text_models()))
    elif args.command == "image-models":
        from app.services.model_registry import get_image_models_registry

        print(json.dumps(get_image_models_registry()))
    elif args.command == "unified-registry":
        from app.services.model_registry import get_unified_registry

        print(json.dumps(get_unified_registry()))
    elif args.command == "comparison":
        from app.services.model_registry import get_comparison_payload

        print(json.dumps(get_comparison_payload()))
    elif args.command == "best-models":
        from app.services.model_registry import get_best_models_payload

        print(json.dumps(get_best_models_payload()))
    elif args.command == "select-best":
        from app.services.model_registry import select_best_model_for_modality

        print(json.dumps(select_best_model_for_modality(args.modality, args.model_id)))
    elif args.command == "submit-training":
        from app.services.model_registry import submit_training_job

        cfg = json.loads(Path(args.config_file).read_text(encoding="utf-8"))
        print(json.dumps(submit_training_job(args.modality, cfg)))
    elif args.command == "training-jobs":
        from app.services.model_registry import list_training_jobs

        print(json.dumps(list_training_jobs(modality=args.modality, limit=args.limit)))
    elif args.command == "fusion-models":
        print(json.dumps({"fusion_models": inspect_fusion_models()}))
    elif args.command == "dataset-summary":
        print(json.dumps(get_dataset_summary()))
    elif args.command == "text-dataset-summary":
        print(json.dumps(get_text_dataset_summary()))
    elif args.command == "multimodal-summary":
        print(json.dumps(get_multimodal_dataset_summary()))
    elif args.command == "list-datasets":
        print(json.dumps(list_datasets(search=args.search, dataset_type=args.type, validation_status=args.status)))
    elif args.command == "dataset-details":
        print(json.dumps(get_dataset_details(args.dataset_id)))
    elif args.command == "delete-dataset":
        print(json.dumps(delete_dataset(args.dataset_id)))
    elif args.command == "resplit-dataset":
        print(
            json.dumps(
                resplit_dataset(
                    args.dataset_id,
                    train_ratio=args.train_ratio,
                    val_ratio=args.val_ratio,
                    test_ratio=args.test_ratio,
                    random_seed=args.seed,
                    stratify=not args.no_stratify,
                    preserve_splits=args.preserve_splits,
                )
            )
        )
    elif args.command == "inspect-columns":
        print(json.dumps(inspect_tabular_columns(Path(args.file))))
    elif args.command == "ingest-text":
        print(
            json.dumps(
                ingest_text_dataset(
                    Path(args.file),
                    dataset_name=args.name,
                    description=args.description,
                    text_column=args.text_col,
                    label_column=args.label_col,
                    source_group_column=args.group_col,
                    split_column=args.split_col,
                    auto_split=not args.no_split,
                    train_ratio=args.train_ratio,
                    val_ratio=args.val_ratio,
                    test_ratio=args.test_ratio,
                    random_seed=args.seed,
                    stratify=not args.no_stratify,
                )
            )
        )
    elif args.command == "samples":
        print(json.dumps(get_samples_list()))
    elif args.command == "error-cases":
        print(json.dumps(get_error_cases()))
    elif args.command == "ingest-image-folder":
        print(
            json.dumps(
                ingest_image_folder_dataset(
                    Path(args.folder),
                    dataset_name=args.name,
                    description=args.description,
                    provenance=args.provenance,
                    manipulation_type=args.manipulation_type,
                    task_subtype=args.task_subtype,
                )
            )
        )
    elif args.command == "ingest-zip":
        print(
            json.dumps(
                ingest_zip_dataset(
                    Path(args.file),
                    dataset_name=args.name,
                    description=args.description,
                    provenance=args.provenance,
                    manipulation_type=args.manipulation_type,
                    task_subtype=args.task_subtype,
                    auto_split=not args.no_split,
                    train_ratio=args.train_ratio,
                    val_ratio=args.val_ratio,
                    test_ratio=args.test_ratio,
                    random_seed=args.seed,
                    stratify=not args.no_stratify,
                )
            )
        )
    elif args.command == "ingest-images":
        print(
            json.dumps(
                ingest_individual_images(
                    Path(args.manifest),
                    dataset_name=args.name,
                    description=args.description,
                    label=args.label,
                    provenance=args.provenance,
                    manipulation_type=args.manipulation_type,
                    task_subtype=args.task_subtype,
                    source_group=args.source_group,
                    auto_split=not args.no_split,
                    train_ratio=args.train_ratio,
                    val_ratio=args.val_ratio,
                    test_ratio=args.test_ratio,
                    random_seed=args.seed,
                    stratify=not args.no_stratify,
                )
            )
        )
    elif args.command == "ingest-multimodal":
        print(
            json.dumps(
                ingest_multimodal_dataset(
                    Path(args.file),
                    dataset_name=args.name,
                    description=args.description,
                    text_column=args.text_col,
                    image_column=args.image_col,
                    label_column=args.label_col,
                    sample_id_column=args.sample_id_col,
                    image_label_column=args.image_label_col,
                    source_group_column=args.group_col,
                    task_subtype=args.task_subtype,
                    auto_split=not args.no_split,
                    train_ratio=args.train_ratio,
                    val_ratio=args.val_ratio,
                    test_ratio=args.test_ratio,
                    random_seed=args.seed,
                    stratify=not args.no_stratify,
                )
            )
        )
    elif args.command == "inspect-image":
        p = Path(args.file)
        print(json.dumps(inspect_image_bytes(p.read_bytes(), p.name)))
    elif args.command == "get-sample":
        print(json.dumps(get_sample_by_id(args.sample_id) or {}))
    elif args.command == "get-mm-image":
        print(json.dumps({"file_path": get_multimodal_pair_image_path(args.sample_id)}))


if __name__ == "__main__":
    main()
