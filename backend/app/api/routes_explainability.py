"""FastAPI routes for Image Grad-CAM Explainability & Preprocessing Inspection."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.cli_dataset import get_sample_by_id
from app.explainability.xai_engine import compute_image_gradcam
from app.preprocessing.image_transforms import generate_preprocessing_preview

router = APIRouter(prefix="/explainability", tags=["explainability"])


@router.get("/{sample_id}")
def get_explainability(sample_id: str, model_id: str = "efficientnet_b0", use_face_crop: bool = True):
    sample = get_sample_by_id(sample_id)
    if not sample or not Path(sample["file_path"]).is_file():
        raise HTTPException(status_code=404, detail=f"Image sample '{sample_id}' not found in dataset.")

    preprocessing = generate_preprocessing_preview(sample["file_path"])
    gradcam = compute_image_gradcam(model_id, sample["file_path"], use_face_crop=use_face_crop)

    return {
        "sample_id": sample_id,
        "ground_truth": sample["label"],
        "preprocessing": preprocessing,
        "gradcam": gradcam,
    }
