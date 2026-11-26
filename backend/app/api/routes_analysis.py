
"""
FastAPI Routes for the Three Primary Detection Functions of TruthLens AI:
1. Text Detection: POST /api/detection/text (+ aliases /api/detect/text, /detect/text)
2. Image Detection: POST /api/detection/image (+ aliases /api/detect/image, /detect/image, /analyze/image)
3. Multimodal Detection: POST /api/detection/multimodal (+ aliases /api/detect/multimodal, /detect/multimodal)

Backed by dedicated NLPModelService, CNNModelService, and MultimodalFusionService.
Never fabricates predictions when model checkpoints are unavailable.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.cli_dataset import inspect_image_bytes
from app.config import ALLOWED_IMAGE_EXTENSIONS, MAX_UPLOAD_MB, UPLOADS_DIR
from app.database.db import get_connection, save_detection_history, utc_now
from app.logging_config import logger
from app.services.cnn_model_service import cnn_model_service
from app.services.gemini_explainer import (
    generate_grounded_explanation,
    generate_multimodal_analysis,
)
from app.services.multimodal_fusion_service import multimodal_fusion_service
from app.services.nlp_model_service import nlp_model_service

router = APIRouter(tags=["primary-detection"])


class TextDetectionRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=50000, description="Claim, headline, or article text to verify")
    model_id: Optional[str] = Field(default=None, description="Optional explicit NLP model ID")
    include_explainability: bool = True
    include_gemini: bool = False


def _save_image_analysis_row(
    analysis_id: str,
    img_path: Path,
    header_check: dict,
    best_result: dict,
    gradcam_out: dict | None,
    preprocessing: dict | None,
    gemini_out: dict | None,
) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                analysis_id, sample_id, image_ref, image_width, image_height, image_format,
                final_prediction, confidence, model_predictions_json, gradcam_json,
                quality_metrics_json, gemini_summary, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_id,
                None,
                str(img_path),
                header_check.get("width"),
                header_check.get("height"),
                header_check.get("format"),
                best_result.get("final_prediction") or "UNCERTAIN",
                best_result.get("confidence"),
                json.dumps(best_result.get("model_predictions", [])),
                json.dumps(gradcam_out),
                json.dumps(preprocessing),
                (gemini_out or {}).get("summary"),
                best_result.get("status", "model_not_trained"),
                utc_now(),
            ),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# 1. PRIMARY FUNCTION: TEXT DETECTION
# ---------------------------------------------------------------------------
@router.post("/api/detection/text")
@router.post("/api/detect/text")
@router.post("/detect/text")
async def detect_text(req: TextDetectionRequest):
    """Classify input text as REAL or FAKE using the best trained NLP model."""

    cleaned_input = req.text.strip()
    if len(cleaned_input) < 3:
        raise HTTPException(
            status_code=400,
            detail="Enter at least 3 characters of text content to analyze.",
        )

    detection_id = f"txt_{uuid.uuid4().hex[:12]}"

    logger.info(
        "Text detection requested | detection_id=%s | model_id=%s",
        detection_id,
        req.model_id or "auto-best",
    )

    result = nlp_model_service.predict(cleaned_input, model_id=req.model_id)

    if result.get("status") == "unknown_model":
        raise HTTPException(
            status_code=400,
            detail=result.get("message", "Unknown NLP model requested."),
        )

    if result.get("status") == "invalid_input":
        raise HTTPException(
            status_code=400,
            detail=result.get("message", "Invalid text input."),
        )

    text_xai = None

    if result.get("status") == "ok" and req.include_explainability:
        sel = result.get("selected_model") or {}

        if sel.get("id"):
            from app.explainability.text_xai import explain_text_prediction

            text_xai = explain_text_prediction(sel["id"], cleaned_input)

    gemini_out = None

    if req.include_gemini:
        gemini_out = generate_grounded_explanation(
            {**result, "text_xai": text_xai},
            modality="text",
        )

    save_detection_history(
        detection_id=detection_id,
        modality="text",
        input_summary=cleaned_input,
        selected_models={"text": result.get("selected_model")},
        prediction=result.get("prediction"),
        confidence=result.get("confidence"),
        probabilities=result.get("probabilities"),
        risk_level=result.get("risk_level"),
        fusion_strategy=None,
        details={
            "quality": result.get("quality"),
            "message": result.get("message"),
        },
        status=result.get("status", "model_not_trained"),
    )

    return {
        "detection_id": detection_id,
        "modality": "text",
        **result,
        "text_xai": text_xai,
        "gemini_explanation": gemini_out,
    }


# ---------------------------------------------------------------------------
# 2. PRIMARY FUNCTION: IMAGE DETECTION
# ---------------------------------------------------------------------------
@router.post("/api/detection/image")
@router.post("/api/detect/image")
@router.post("/detect/image")
@router.post("/analyze/image")
async def detect_image(
    image: UploadFile = File(...),
    use_face_crop: bool = Form(True),
    include_gradcam: bool = Form(True),
    gradcam_model_id: str = Form(""),
    include_gemini: bool = Form(True),
):
    """Classify an uploaded image as REAL or FAKE using the best trained CNN model."""

    suffix = Path(image.filename or "").suffix.lower()

    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Use .jpg, .jpeg, .png, or .webp.",
        )

    data = await image.read()

    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {MAX_UPLOAD_MB} MB upload size limit.",
        )

    header_check = inspect_image_bytes(data, image.filename or "uploaded_image")

    if not header_check.get("valid"):
        raise HTTPException(
            status_code=400,
            detail=header_check.get("reason", "Invalid or corrupted image file."),
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    analysis_id = f"img_{uuid.uuid4().hex[:12]}"
    img_path = UPLOADS_DIR / f"{analysis_id}{suffix}"
    img_path.write_bytes(data)

    logger.info(
        "Image detection requested | analysis_id=%s | filename=%s",
        analysis_id,
        image.filename,
    )

    preprocessing = None

    try:
        from app.preprocessing.image_transforms import generate_preprocessing_preview

        preprocessing = generate_preprocessing_preview(img_path)

    except Exception as exc:
        logger.warning("Preprocessing preview skipped: %s", exc)
        preprocessing = {"quality": None, "face_detection": None}

    best_result = cnn_model_service.predict(
        img_path,
        use_face_crop=use_face_crop,
    )

    cam_target = (
        gradcam_model_id.strip()
        or ((best_result.get("selected_model") or {}).get("id"))
        or "efficientnet_b0"
    )

    gradcam_out = None

    if include_gradcam:
        if (
            best_result.get("status") == "ok"
            or cnn_model_service.is_checkpoint_available(cam_target)
        ):
            from app.explainability.xai_engine import compute_image_gradcam

            gradcam_out = compute_image_gradcam(
                cam_target,
                img_path,
                use_face_crop=use_face_crop,
            )
        else:
            gradcam_out = {
                "status": "model_not_trained",
                "model_id": cam_target,
                "message": "Model not trained or checkpoint unavailable for Grad-CAM heatmap generation.",
            }

    gemini_out = None

    if include_gemini:
        gemini_out = generate_grounded_explanation(
            {
                "consensus": best_result,
                "quality": (preprocessing or {}).get("quality"),
                "gradcam": {
                    k: v
                    for k, v in (gradcam_out or {}).items()
                    if k not in ("original_png_base64", "heatmap_png_base64")
                },
            },
            modality="image",
        )

    _save_image_analysis_row(
        analysis_id,
        img_path,
        header_check,
        best_result,
        gradcam_out,
        preprocessing,
        gemini_out,
    )

    save_detection_history(
        detection_id=analysis_id,
        modality="image",
        input_summary=f"{image.filename} ({header_check.get('width')}x{header_check.get('height')})",
        selected_models={"image": best_result.get("selected_model")},
        prediction=best_result.get("final_prediction"),
        confidence=best_result.get("confidence"),
        probabilities=best_result.get("probabilities"),
        risk_level=best_result.get("risk_level"),
        fusion_strategy=None,
        details={
            "image_info": header_check,
            "message": best_result.get("message"),
        },
        status=best_result.get("status", "model_not_trained"),
    )

    return {
        "analysis_id": analysis_id,
        "modality": "image",
        "image_info": header_check,
        "preprocessing": preprocessing,
        **best_result,
        "gradcam": gradcam_out,
        "gemini_explanation": gemini_out,
    }


# ---------------------------------------------------------------------------
# 3. PRIMARY FUNCTION: MULTIMODAL DETECTION
# ---------------------------------------------------------------------------
@router.post("/api/detection/multimodal")
@router.post("/api/detect/multimodal")
@router.post("/detect/multimodal")
async def detect_multimodal(
    text: str = Form(...),
    image: UploadFile = File(...),
    fusion_strategy: Literal["late", "early"] = Form("late"),
    use_face_crop: bool = Form(True),
    include_explainability: bool = Form(True),
    include_gemini: bool = Form(True),
):
    """
    Analyze text and image independently using trained NLP and CNN models,
    fuse their predictions, and optionally request Gemini contextual analysis.
    """

    cleaned_text = text.strip()

    if len(cleaned_text) < 3:
        raise HTTPException(
            status_code=400,
            detail="Both text content (min 3 characters) and its associated image are required for Multimodal Detection.",
        )

    suffix = Path(image.filename or "").suffix.lower()

    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Use .jpg, .jpeg, .png, or .webp.",
        )

    data = await image.read()

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image file is empty.",
        )

    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {MAX_UPLOAD_MB} MB upload size limit.",
        )

    header_check = inspect_image_bytes(
        data,
        image.filename or "multimodal_image",
    )

    if not header_check.get("valid"):
        raise HTTPException(
            status_code=400,
            detail=header_check.get("reason", "Invalid or corrupted image file."),
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    detection_id = f"mm_{uuid.uuid4().hex[:12]}"
    img_path = UPLOADS_DIR / f"{detection_id}{suffix}"
    img_path.write_bytes(data)

    logger.info(
        "Multimodal detection requested | detection_id=%s | strategy=%s | filename=%s",
        detection_id,
        fusion_strategy,
        image.filename,
    )

    # Step 1: Run trained NLP + CNN + Fusion pipeline.
    fusion_res = multimodal_fusion_service.predict(
        text=cleaned_text,
        image_path=img_path,
        fusion_strategy=fusion_strategy,
        use_face_crop=use_face_crop,
        include_explainability=include_explainability,
    )

    # Step 2: Gemini contextual multimodal analysis.
    # Gemini receives original text, original image and verified model outputs.
    # It does not replace the trained detector predictions.
    gemini_out = None

    if include_gemini:
        mime_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }

        gemini_payload = {
            "status": fusion_res.get("status"),
            "final_prediction": fusion_res.get("final_prediction"),
            "confidence": fusion_res.get("confidence"),
            "probabilities": fusion_res.get("probabilities"),
            "fusion_metadata": fusion_res.get("fusion_metadata"),
            "cross_modal_agreement": fusion_res.get("cross_modal_agreement"),
            "text_result": fusion_res.get("text_result"),
            "image_result": fusion_res.get("image_result"),
            "text_xai": fusion_res.get("text_xai"),
            "image_gradcam": fusion_res.get("image_gradcam"),
        }

        gemini_out = generate_multimodal_analysis(
            text=cleaned_text,
            image_bytes=data,
            mime_type=mime_types[suffix],
            model_outputs=gemini_payload,
        )

    # Step 3: Save trained-model detection history.
    save_detection_history(
        detection_id=detection_id,
        modality="multimodal",
        input_summary=f"{cleaned_text[:90]} | {image.filename}",
        selected_models={
            "text": (fusion_res.get("text_result") or {}).get("selected_model"),
            "image": (fusion_res.get("image_result") or {}).get("selected_model"),
        },
        prediction=fusion_res.get("final_prediction"),
        confidence=fusion_res.get("confidence"),
        probabilities=fusion_res.get("probabilities"),
        risk_level=fusion_res.get("risk_level"),
        fusion_strategy=fusion_strategy,
        details={
            "fusion_metadata": fusion_res.get("fusion_metadata"),
            "message": fusion_res.get("message"),
        },
        status=fusion_res.get("status", "model_not_trained"),
    )

    # Step 4: Return trained predictions and Gemini analysis separately.
    return {
        "detection_id": detection_id,
        "modality": "multimodal",
        "image_info": header_check,
        **fusion_res,
        "gemini_explanation": gemini_out,
    }
