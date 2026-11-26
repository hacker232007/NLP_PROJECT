"""
Image Preprocessing, Integrity Validation, Face Cropping, and Configurable Transforms.

Provides:
- Configurable ImagePreprocessingConfig (resize, normalization, RGB conversion, task subtype)
- Image decoding & structural integrity validation preserving original images on disk
- OpenCV Haar-cascade face detection & margin-expanded face cropping (when applicable)
- Image quality assessment (Laplacian blur variance, brightness, resolution check)
- Training-only augmentation vs deterministic evaluation resizing & normalization
- Graceful fallback when optional ML libraries (cv2, numpy, PIL, torchvision) are unavailable during lightweight inspection
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import io
from pathlib import Path
from typing import Any

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    from PIL import Image, UnidentifiedImageError  # type: ignore
except ImportError:
    Image = None  # type: ignore
    UnidentifiedImageError = Exception  # type: ignore

try:
    from torchvision import transforms  # type: ignore
except ImportError:
    transforms = None  # type: ignore


@dataclass
class ImagePreprocessingConfig:
    target_size: int = 224
    normalize_mean: tuple[float, float, float] = IMAGENET_MEAN
    normalize_std: tuple[float, float, float] = IMAGENET_STD
    convert_rgb: bool = True
    apply_face_crop: bool = False
    face_margin_ratio: float = 0.25
    task_subtype: str = "ai_generated_image"  # 'ai_generated_image' | 'face_swap_deepfake' | 'video_deepfake'
    preserve_original: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_and_validate_image(image_path: str | Path, convert_rgb: bool = True) -> Any:
    """Load an image, verify structural integrity, and convert to RGB while preserving original on disk."""
    if Image is None:
        raise ImportError("Pillow (PIL) is required for full image decoding.")
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    try:
        with Image.open(path) as probe:
            probe.verify()
        with Image.open(path) as img:
            return img.convert("RGB") if convert_rgb else img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Corrupted or unreadable image '{path.name}': {exc}") from exc


def assess_image_quality(pil_img: Any) -> dict[str, Any]:
    """Compute Laplacian variance (sharpness), luminance mean, and resolution adequacy."""
    if cv2 is None or np is None:
        raise ImportError("OpenCV (cv2) and NumPy are required for visual quality assessment.")
    rgb = np.asarray(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    w, h = pil_img.size

    warnings = []
    if blur_score < 60.0:
        warnings.append("Low sharpness / high blur (Laplacian variance < 60)")
    if min(w, h) < 128:
        warnings.append("Low spatial resolution (< 128px on shortest side)")
    if brightness < 35.0 or brightness > 225.0:
        warnings.append("Extreme exposure (underexposed or overexposed)")

    return {
        "width": w,
        "height": h,
        "blur_variance": round(blur_score, 2),
        "mean_brightness": round(brightness, 2),
        "contrast_std": round(contrast, 2),
        "quality_warnings": warnings,
    }


def detect_and_crop_face(
    pil_img: Any,
    margin_ratio: float = 0.25,
) -> tuple[Any, dict[str, Any]]:
    """Detect the primary face using OpenCV Haar cascade and crop with context margin."""
    if cv2 is None or np is None or Image is None:
        return pil_img, {"face_detected": False, "face_count": 0, "bbox": None}
    rgb = np.asarray(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    if len(faces) == 0:
        return pil_img, {"face_detected": False, "face_count": 0, "bbox": None}

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    img_h, img_w = rgb.shape[:2]
    pad_w = int(w * margin_ratio)
    pad_h = int(h * margin_ratio)
    x1 = max(0, int(x) - pad_w)
    y1 = max(0, int(y) - pad_h)
    x2 = min(img_w, int(x + w) + pad_w)
    y2 = min(img_h, int(y + h) + pad_h)

    cropped = Image.fromarray(rgb[y1:y2, x1:x2])
    return cropped, {
        "face_detected": True,
        "face_count": int(len(faces)),
        "bbox": [int(x1), int(y1), int(x2), int(y2)],
    }


def get_train_transforms(
    input_size: int = 224,
    config: ImagePreprocessingConfig | None = None,
) -> Any:
    """Apply forensic-safe data augmentations strictly on training samples."""
    if transforms is None:
        raise ImportError("torchvision is required to construct PyTorch training transforms.")
    cfg = config or ImagePreprocessingConfig(target_size=input_size)
    size = cfg.target_size if config is not None else input_size
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=8),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.06),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.normalize_mean, std=cfg.normalize_std),
        ]
    )


def get_eval_transforms(
    input_size: int = 224,
    config: ImagePreprocessingConfig | None = None,
) -> Any:
    """Deterministic resize and normalization for validation, testing, and inference."""
    if transforms is None:
        raise ImportError("torchvision is required to construct PyTorch evaluation transforms.")
    cfg = config or ImagePreprocessingConfig(target_size=input_size)
    size = cfg.target_size if config is not None else input_size
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg.normalize_mean, std=cfg.normalize_std),
        ]
    )


def generate_preprocessing_preview(
    image_path: str | Path,
    target_size: int = 224,
    config: ImagePreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Generate quality metrics, optional face-crop detection, and base64 visualization preview."""
    cfg = config or ImagePreprocessingConfig(target_size=target_size, apply_face_crop=True)
    size = cfg.target_size
    original = load_and_validate_image(image_path, convert_rgb=cfg.convert_rgb)
    quality = assess_image_quality(original)
    if cfg.apply_face_crop or cfg.task_subtype in ("face_swap_deepfake", "video_deepfake"):
        prepared, face_meta = detect_and_crop_face(original, margin_ratio=cfg.face_margin_ratio)
    else:
        prepared, face_meta = original, {"face_detected": False, "face_count": 0, "bbox": None, "skipped_for_task": cfg.task_subtype}

    resized = prepared.resize((size, size))

    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    cropped_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "quality": quality,
        "face_detection": face_meta,
        "preprocessed_png_base64": cropped_b64,
        "target_size": size,
        "config": cfg.to_dict(),
    }
