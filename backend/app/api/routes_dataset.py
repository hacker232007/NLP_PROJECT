"""FastAPI routes for Phase 4 Dataset Management & Preprocessing Infrastructure."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, Body, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.cli_dataset import (
    delete_dataset,
    get_dataset_details,
    get_dataset_summary,
    get_multimodal_dataset_summary,
    get_multimodal_pair_image_path,
    get_sample_by_id,
    get_samples_list,
    get_text_dataset_summary,
    ingest_individual_images,
    ingest_multimodal_dataset,
    ingest_text_dataset,
    ingest_zip_dataset,
    inspect_tabular_columns,
    list_datasets,
    resplit_dataset,
)
from app.config import (
    ALLOWED_ARCHIVE_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    MAX_UPLOAD_MB,
    RANDOM_SEED,
    UPLOADS_DIR,
)

router = APIRouter(prefix="/dataset", tags=["dataset"])


class SplitUpdateRequest(BaseModel):
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = RANDOM_SEED
    stratify: bool = True


@router.get("/list")
def dataset_registry_list(
    search: str = Query("", description="Search dataset name, description, or filename"),
    dataset_type: str = Query("all", description="Filter by Text, Image, or Multimodal"),
    validation_status: str = Query("all", description="Filter by validation status"),
):
    return list_datasets(search=search, dataset_type=dataset_type, validation_status=validation_status)


@router.get("/{dataset_id}/details")
def dataset_details(dataset_id: str):
    try:
        return get_dataset_details(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/{dataset_id}")
def dataset_delete(dataset_id: str):
    try:
        return delete_dataset(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{dataset_id}/split")
def dataset_resplit(dataset_id: str, req: SplitUpdateRequest = Body(...)):
    try:
        return resplit_dataset(
            dataset_id,
            train_ratio=req.train_ratio,
            val_ratio=req.val_ratio,
            test_ratio=req.test_ratio,
            random_seed=req.random_seed,
            stratify=req.stratify,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/inspect-columns")
async def dataset_inspect_columns(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".csv", ".json", ".jsonl", ".zip"):
        raise HTTPException(status_code=400, detail="Supported formats for column inspection: .csv, .json, .jsonl, .zip.")

    content = await file.read()
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS_DIR / f"inspect_{uuid.uuid4()}_{Path(file.filename or 'data.csv').name}"
    dest.write_bytes(content)

    try:
        return inspect_tabular_columns(dest)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        dest.unlink(missing_ok=True)


@router.post("/upload-zip")
async def upload_zip_dataset(
    file: UploadFile = File(...),
    dataset_name: str = Form("image_zip_dataset"),
    description: str = Form(""),
    license_or_provenance: str = Form("documented_image_dataset"),
    manipulation_type: str = Form("unspecified"),
    task_subtype: str = Form("ai_generated_image"),
    auto_split: bool = Form(True),
    train_ratio: float = Form(0.70),
    val_ratio: float = Form(0.15),
    test_ratio: float = Form(0.15),
    random_seed: int = Form(RANDOM_SEED),
    stratify: bool = Form(True),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_ARCHIVE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only .zip archives organized by REAL/ and FAKE/ folders are supported.")

    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Archive exceeds {MAX_UPLOAD_MB} MB limit.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS_DIR / f"{uuid.uuid4()}_{Path(file.filename or 'dataset.zip').name}"
    dest.write_bytes(content)

    try:
        summary = ingest_zip_dataset(
            dest,
            dataset_name=dataset_name,
            description=description,
            provenance=license_or_provenance,
            manipulation_type=manipulation_type,
            task_subtype=task_subtype,
            auto_split=auto_split,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
            stratify=stratify,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"status": "ok", "summary": summary}


@router.post("/upload-images")
async def upload_individual_images(
    files: List[UploadFile] = File(...),
    dataset_name: str = Form("uploaded_images"),
    description: str = Form(""),
    label: str = Form(...),
    license_or_provenance: str = Form("documented_image_upload"),
    manipulation_type: str = Form("unspecified"),
    task_subtype: str = Form("ai_generated_image"),
    source_group: str = Form(""),
    auto_split: bool = Form(True),
    train_ratio: float = Form(0.70),
    val_ratio: float = Form(0.15),
    test_ratio: float = Form(0.15),
    random_seed: int = Form(RANDOM_SEED),
    stratify: bool = Form(True),
):
    if label.strip().upper() not in ("REAL", "FAKE"):
        raise HTTPException(status_code=400, detail="Class label must be REAL or FAKE.")

    batch_dir = UPLOADS_DIR / f"batch_{uuid.uuid4()}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    for f in files:
        fname = Path(f.filename or "image.png").name
        ext = Path(fname).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            continue
        data = await f.read()
        target = batch_dir / fname
        target.write_bytes(data)
        manifest.append({"path": str(target), "filename": fname})

    if not manifest:
        raise HTTPException(status_code=400, detail="No valid .jpg, .jpeg, .png, or .webp images found in upload.")

    manifest_path = batch_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    try:
        summary = ingest_individual_images(
            manifest_path,
            dataset_name=dataset_name,
            description=description,
            label=label,
            provenance=license_or_provenance,
            manipulation_type=manipulation_type,
            task_subtype=task_subtype,
            source_group=source_group or None,
            auto_split=auto_split,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
            stratify=stratify,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"status": "ok", "summary": summary}


@router.post("/text/upload")
async def upload_text_dataset(
    file: UploadFile = File(...),
    dataset_name: str = Form("text_dataset"),
    description: str = Form(""),
    text_column: str = Form("text"),
    label_column: str = Form("label"),
    source_group_column: str = Form(""),
    auto_split: bool = Form(True),
    train_ratio: float = Form(0.70),
    val_ratio: float = Form(0.15),
    test_ratio: float = Form(0.15),
    random_seed: int = Form(RANDOM_SEED),
    stratify: bool = Form(True),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".csv", ".json", ".jsonl"):
        raise HTTPException(status_code=400, detail="Supported text dataset formats are .csv, .json, and .jsonl.")

    content = await file.read()
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS_DIR / f"{uuid.uuid4()}_{Path(file.filename or 'text_dataset.csv').name}"
    dest.write_bytes(content)

    try:
        summary = ingest_text_dataset(
            dest,
            dataset_name=dataset_name,
            description=description,
            text_column=text_column,
            label_column=label_column,
            source_group_column=source_group_column or None,
            auto_split=auto_split,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
            stratify=stratify,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"status": "ok", "summary": summary}


@router.post("/multimodal/upload")
async def upload_multimodal_dataset(
    file: UploadFile = File(...),
    dataset_name: str = Form("multimodal_dataset"),
    description: str = Form(""),
    text_column: str = Form("text"),
    image_column: str = Form("image_path"),
    label_column: str = Form("label"),
    sample_id_column: str = Form(""),
    image_label_column: str = Form(""),
    source_group_column: str = Form(""),
    task_subtype: str = Form("multimodal_verification"),
    auto_split: bool = Form(True),
    train_ratio: float = Form(0.70),
    val_ratio: float = Form(0.15),
    test_ratio: float = Form(0.15),
    random_seed: int = Form(RANDOM_SEED),
    stratify: bool = Form(True),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".zip", ".csv", ".json", ".jsonl"):
        raise HTTPException(
            status_code=400,
            detail="Supported multimodal dataset formats are .zip (metadata + images) or .csv/.json/.jsonl.",
        )

    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Dataset exceeds {MAX_UPLOAD_MB} MB limit.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS_DIR / f"{uuid.uuid4()}_{Path(file.filename or 'multimodal.zip').name}"
    dest.write_bytes(content)

    try:
        summary = ingest_multimodal_dataset(
            dest,
            dataset_name=dataset_name,
            description=description,
            text_column=text_column,
            image_column=image_column,
            label_column=label_column,
            sample_id_column=sample_id_column or None,
            image_label_column=image_label_column or None,
            source_group_column=source_group_column or None,
            task_subtype=task_subtype,
            auto_split=auto_split,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
            stratify=stratify,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"status": "ok", "summary": summary}


@router.get("/text/summary")
def text_dataset_summary():
    return get_text_dataset_summary()


@router.get("/multimodal/summary")
def multimodal_dataset_summary():
    return get_multimodal_dataset_summary()


@router.get("/multimodal/image/{sample_id}")
def get_multimodal_image(sample_id: str):
    file_path = get_multimodal_pair_image_path(sample_id)
    if not file_path or not Path(file_path).is_file():
        raise HTTPException(status_code=404, detail="Multimodal image sample not found.")
    return FileResponse(file_path)


@router.get("/summary")
def dataset_summary():
    return get_dataset_summary()


@router.get("/samples")
def dataset_samples(limit: int = 100):
    return {"samples": get_samples_list(limit=limit)}


@router.get("/image/{sample_id}")
def get_dataset_image(sample_id: str):
    sample = get_sample_by_id(sample_id)
    if not sample or not Path(sample["file_path"]).is_file():
        raise HTTPException(status_code=404, detail="Image sample not found.")
    return FileResponse(sample["file_path"])
