from pathlib import Path
import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.cli_dataset import inspect_image_bytes
from app.config import ALLOWED_IMAGE_EXTENSIONS, MAX_UPLOAD_MB, UPLOADS_DIR
from app.services.clip_consistency_service import clip_consistency_service

router = APIRouter(tags=["image-text-consistency"])


@router.post("/api/detection/consistency")
async def detect_consistency(
    text: str = Form(..., min_length=3, max_length=10000),
    image: UploadFile = File(...),
):
    """Check whether an uploaded image semantically matches its accompanying text."""

    cleaned_text = text.strip()
    if len(cleaned_text) < 3:
        raise HTTPException(status_code=400, detail="Enter at least 3 characters of text.")

    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Use JPG, JPEG, PNG, or WEBP.",
        )

    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {MAX_UPLOAD_MB} MB upload size limit.",
        )

    header_check = inspect_image_bytes(data, image.filename or "consistency_image")
    if not header_check.get("valid"):
        raise HTTPException(
            status_code=400,
            detail=header_check.get("reason", "Invalid or corrupted image."),
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    analysis_id = f"cons_{uuid.uuid4().hex[:12]}"
    image_path = UPLOADS_DIR / f"{analysis_id}{suffix}"
    image_path.write_bytes(data)

    result = clip_consistency_service.predict(image_path, cleaned_text)

    if result.get("status") == "inference_error":
        raise HTTPException(status_code=500, detail=result.get("message"))

    if result.get("status") == "model_unavailable":
        raise HTTPException(status_code=503, detail=result.get("message"))

    if result.get("status") != "ok":
        raise HTTPException(status_code=400, detail=result.get("message", "Unable to analyze input."))

    return {
        "analysis_id": analysis_id,
        "modality": "image_text_consistency",
        "image_info": header_check,
        "input_text": cleaned_text,
        **result,
    }
