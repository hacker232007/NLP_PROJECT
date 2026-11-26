"""
CNN Image Model-Loading Service for TruthLens AI (Phase 2 -> Phase 5+6 Upgraded).

Strictly manages the 4 CNN architectures (NO ViT):
1. XceptionNet (xception)
2. EfficientNet-B0 (efficientnet_b0)
3. ResNet-50 (resnet50)
4. DenseNet-121 (densenet121)

Checks checkpoint existence before loading PyTorch weights, selects best CNN
strictly via Validation Macro F1, caches loaded models in memory, and returns a
clear "Model not trained or checkpoint unavailable" status whenever trained
weights do not exist.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from app.config import CHECKPOINTS_DIR, ID_TO_BINARY_LABEL, IMAGE_MODELS, get_device
from app.logging_config import logger
from app.services.checkpoint_manager import inspect_checkpoint_artifact, read_checkpoint_manifest
from app.services.model_registry import get_image_models_registry

UNAVAILABLE_MSG = "Model not trained or checkpoint unavailable"


class CNNModelService:
    """Thread-safe model loader and inference service for CNN deepfake detectors."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cnn_cache: dict[str, tuple[Any, str]] = {}
        self._model_map = {m["id"]: m for m in IMAGE_MODELS}

    def list_models(self) -> dict[str, Any]:
        return get_image_models_registry()

    def is_checkpoint_available(self, model_id: str) -> bool:
        meta = self._model_map.get(model_id)
        if not meta:
            return False
        ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
        exists, _ = inspect_checkpoint_artifact(ckpt_path)
        return exists

    def select_best_model(self) -> dict[str, Any] | None:
        registry = get_image_models_registry()
        return registry.get("best_image_model")

    def _load_cnn(self, model_id: str) -> tuple[Any, str]:
        with self._lock:
            if model_id in self._cnn_cache:
                return self._cnn_cache[model_id]

            if model_id not in self._model_map:
                raise ValueError(f"Unsupported CNN image model '{model_id}'.")

            ckpt_path = CHECKPOINTS_DIR / self._model_map[model_id]["checkpoint_file"]
            if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
                raise FileNotFoundError(f"{UNAVAILABLE_MSG}: '{ckpt_path}'")

            import torch
            from app.models.image.image_models import build_cnn_classifier

            device = get_device()
            logger.info("Loading CNN checkpoint '%s' onto device=%s", model_id, device)
            checkpoint = torch.load(ckpt_path, map_location=device)
            model = build_cnn_classifier(model_id=model_id, pretrained=False).to(device)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            self._cnn_cache[model_id] = (model, device)
            return model, device

    def clear_cache(self) -> None:
        with self._lock:
            self._cnn_cache.clear()

    def encode_embedding(self, model_id: str, image_path: str | Path, use_face_crop: bool = True) -> Any:
        if not self.is_checkpoint_available(model_id):
            raise FileNotFoundError(f"{UNAVAILABLE_MSG}: {model_id}")

        import torch
        from PIL import Image
        from app.preprocessing.image_transforms import detect_and_crop_face, get_eval_transforms

        model, device = self._load_cnn(model_id)
        transform = get_eval_transforms(self._model_map[model_id]["input_size"])
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            if use_face_crop:
                rgb, _ = detect_and_crop_face(rgb)
            tensor = transform(rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            return model.encode(tensor).squeeze(0).cpu().numpy()

    def predict_single(
        self,
        model_id: str,
        image_path: str | Path,
        use_face_crop: bool = True,
    ) -> dict[str, Any]:
        if model_id not in self._model_map:
            return {"model_id": model_id, "status": "unknown_model", "message": f"Unknown CNN model '{model_id}'."}

        meta = self._model_map[model_id]
        ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
        if not self.is_checkpoint_available(model_id):
            return {
                "model_id": model_id,
                "name": meta["name"],
                "family": meta["family"],
                "status": "model_not_trained",
                "checkpoint_path": str(ckpt_path),
                "message": f"{UNAVAILABLE_MSG} for {meta['name']}.",
            }

        import torch
        from PIL import Image
        from app.preprocessing.image_transforms import detect_and_crop_face, get_eval_transforms

        model, device = self._load_cnn(model_id)
        manifest = read_checkpoint_manifest(model_id, "image") or {}
        transform = get_eval_transforms(meta["input_size"])
        t0 = time.perf_counter()
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            if use_face_crop:
                rgb, _ = detect_and_crop_face(rgb)
            tensor = transform(rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, _ = model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        p_real, p_fake = float(probs[0]), float(probs[1])
        confidence = round(max(p_real, p_fake), 4)
        pred_label = ID_TO_BINARY_LABEL[int(p_fake >= p_real)]
        risk = "High" if pred_label == "FAKE" and p_fake >= 0.75 else ("Moderate" if pred_label == "FAKE" or confidence < 0.65 else "Low")

        return {
            "model_id": model_id,
            "name": meta["name"],
            "family": meta["family"],
            "model_version": manifest.get("model_version", "v1.0.0"),
            "status": "ok",
            "prediction": pred_label,
            "raw_binary_prediction": pred_label,
            "confidence": confidence,
            "probabilities": {"REAL": round(p_real, 4), "FAKE": round(p_fake, 4)},
            "risk_level": risk,
            "inference_time_ms": latency_ms,
        }

    def predict(
        self,
        image_path: str | Path,
        use_face_crop: bool = True,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        best_meta = self._model_map.get(model_id) if model_id else self.select_best_model()
        per_model = [
            self.predict_single(m["id"], image_path, use_face_crop=use_face_crop)
            for m in IMAGE_MODELS
        ]

        if not best_meta or not self.is_checkpoint_available(best_meta["id"]):
            return {
                "status": "model_not_trained",
                "final_prediction": "UNCERTAIN",
                "confidence": None,
                "probabilities": None,
                "risk_level": None,
                "selected_model": None,
                "model_predictions": per_model,
                "message": f"{UNAVAILABLE_MSG}. No trained CNN checkpoints found in backend/checkpoints/image/.",
                "consensus_note": f"{UNAVAILABLE_MSG}. Cannot issue a REAL or FAKE image classification without a trained CNN checkpoint.",
            }

        chosen = next((p for p in per_model if p["model_id"] == best_meta["id"]), None)
        if not chosen or chosen.get("status") != "ok":
            return {
                "status": "model_not_trained",
                "final_prediction": "UNCERTAIN",
                "confidence": None,
                "probabilities": None,
                "risk_level": None,
                "selected_model": best_meta,
                "model_predictions": per_model,
                "message": f"{UNAVAILABLE_MSG} for {best_meta['name']}.",
                "consensus_note": f"{UNAVAILABLE_MSG} for {best_meta['name']}.",
            }

        import numpy as np

        ready_preds = [p for p in per_model if p.get("status") == "ok"]
        spread = float(np.std([p["probabilities"]["FAKE"] for p in ready_preds])) if len(ready_preds) > 1 else 0.0
        disagreement = len({p["prediction"] for p in ready_preds}) > 1
        val_metrics = best_meta.get("validation_metrics") or {}

        return {
            "status": "ok",
            "final_prediction": chosen["prediction"],
            "confidence": chosen["confidence"],
            "probabilities": chosen["probabilities"],
            "risk_level": chosen["risk_level"],
            "selected_model": {
                "id": best_meta["id"],
                "name": best_meta["name"],
                "family": best_meta.get("family"),
                "model_version": chosen.get("model_version", "v1.0.0"),
                "f1_macro": val_metrics.get("f1_macro") or best_meta.get("f1_macro"),
                "selection_reason": best_meta.get("selection_reason") or f"Selected trained CNN '{best_meta['name']}'.",
                "inference_time_ms": chosen.get("inference_time_ms"),
            },
            "inter_model_std": round(spread, 4),
            "disagreement_detected": disagreement,
            "models_evaluated": len(ready_preds),
            "model_predictions": per_model,
            "consensus_note": (
                f"Primary classification issued by best CNN ({best_meta['name']}) · "
                f"{len(ready_preds)}/4 CNN checkpoints evaluated."
            ),
        }


cnn_model_service = CNNModelService()
