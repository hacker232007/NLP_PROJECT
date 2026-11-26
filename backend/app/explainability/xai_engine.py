"""
Image Explainability (XAI) Engine for TruthLens AI.

Implements:
- Grad-CAM spatial heatmaps via pytorch-grad-cam + OpenCV overlay
- Suspicious region bounding-box extraction from peak activation masks
- Original vs analyzed heatmap side-by-side output
- Deletion faithfulness check (drop in target-class probability when masking top-activated pixels)
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from app.config import CHECKPOINTS_DIR, IMAGE_MODELS, get_device
from app.models.image.image_models import VisionManipulationClassifier
from app.preprocessing.image_transforms import detect_and_crop_face, get_eval_transforms

IMAGE_MODEL_MAP = {m["id"]: m for m in IMAGE_MODELS}


def _extract_suspicious_regions(grayscale_cam: np.ndarray, threshold: float = 0.6) -> list[dict[str, Any]]:
    """Extract normalized bounding boxes for high-activation regions in Grad-CAM."""
    mask = (grayscale_cam >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = grayscale_cam.shape[:2]
    regions = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < 16:
            continue
        region_cam = grayscale_cam[y : y + bh, x : x + bw]
        regions.append(
            {
                "x_pct": round((x / w) * 100.0, 1),
                "y_pct": round((y / h) * 100.0, 1),
                "width_pct": round((bw / w) * 100.0, 1),
                "height_pct": round((bh / h) * 100.0, 1),
                "peak_intensity": round(float(np.max(region_cam)), 4),
            }
        )
    return regions


def get_gradcam_target_layer(model: Any, model_id: str) -> Any:
    """Resolve the final convolutional activation layer for each CNN architecture."""
    backbone = getattr(model, "backbone", model)
    if model_id == "resnet50":
        return backbone.layer4[-1]
    if model_id == "efficientnet_b0":
        return getattr(backbone, "conv_head", None) or backbone.blocks[-1]
    if model_id == "xception":
        return getattr(backbone, "act4", None) or getattr(backbone, "conv4", None)
    if model_id == "densenet121":
        features = getattr(backbone, "features", backbone)
        return getattr(features, "norm5", None) or getattr(features, "denseblock4", None)
    raise ValueError(f"Unsupported CNN model_id for Grad-CAM: {model_id}")


def compute_image_gradcam(
    model_id: str,
    image_path: str | Path,
    target_class: int = 1,
    use_face_crop: bool = True,
) -> dict[str, Any]:
    """Generate Grad-CAM heatmap overlay, suspicious region summary, and deletion faithfulness score."""
    meta = IMAGE_MODEL_MAP.get(model_id)
    if not meta:
        return {"status": "unknown_model"}

    ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        return {
            "status": "model_not_trained",
            "model_id": model_id,
            "checkpoint_path": str(ckpt_path),
            "message": f"Checkpoint missing for {meta['name']}. Train model first to generate Grad-CAM heatmaps.",
        }

    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    device = get_device()
    checkpoint = torch.load(ckpt_path, map_location=device)
    model = VisionManipulationClassifier(model_id=model_id, pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    class _LogitWrapper(torch.nn.Module):
        def __init__(self, inner: VisionManipulationClassifier) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits, _ = self.inner(x)
            return logits

    wrapped = _LogitWrapper(model)

    reshape_transform = None
    try:
        target_layers = [get_gradcam_target_layer(model, model_id)]
    except ValueError:
        return {"status": "unsupported_model"}

    size = meta["input_size"]
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if use_face_crop:
            rgb, _ = detect_and_crop_face(rgb)
        rgb_pil = rgb.resize((size, size))

    rgb_float = np.asarray(rgb_pil).astype(np.float32) / 255.0
    input_tensor = get_eval_transforms(size)(rgb_pil).unsqueeze(0).to(device)

    cam = GradCAM(model=wrapped, target_layers=target_layers, reshape_transform=reshape_transform)
    grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(target_class)])[0]
    overlay_rgb = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

    # Faithfulness deletion check: blur/zero top-15% salient pixels and measure probability drop
    with torch.no_grad():
        orig_prob = float(torch.softmax(wrapped(input_tensor), dim=-1)[0, target_class].item())

    salient_thresh = np.quantile(grayscale_cam, 0.85)
    masked_arr = np.asarray(rgb_pil).copy()
    masked_arr[grayscale_cam >= salient_thresh] = 128
    masked_tensor = get_eval_transforms(size)(Image.fromarray(masked_arr)).unsqueeze(0).to(device)
    with torch.no_grad():
        masked_prob = float(torch.softmax(wrapped(masked_tensor), dim=-1)[0, target_class].item())

    buf_orig = io.BytesIO()
    rgb_pil.save(buf_orig, format="PNG")
    orig_b64 = base64.b64encode(buf_orig.getvalue()).decode("ascii")

    buf_cam = io.BytesIO()
    Image.fromarray(overlay_rgb).save(buf_cam, format="PNG")
    cam_b64 = base64.b64encode(buf_cam.getvalue()).decode("ascii")

    return {
        "status": "ok",
        "model_id": model_id,
        "model_name": meta["name"],
        "target_class": target_class,
        "original_png_base64": orig_b64,
        "heatmap_png_base64": cam_b64,
        "mean_activation": round(float(np.mean(grayscale_cam)), 4),
        "peak_activation": round(float(np.max(grayscale_cam)), 4),
        "suspicious_regions": _extract_suspicious_regions(grayscale_cam),
        "faithfulness_deletion_drop": round(orig_prob - masked_prob, 4),
        "caveat": "Grad-CAM localizes gradient sensitivity; it supports visual inspection rather than standalone causal proof.",
    }
