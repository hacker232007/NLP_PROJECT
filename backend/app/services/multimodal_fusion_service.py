"""
Multimodal Fusion Model-Loading Service for TruthLens AI (Phase 2 Backend Foundation).

Coordinates:
- NLPModelService (best trained NLP checkpoint)
- CNNModelService (best trained CNN image checkpoint)
- Multimodal Fusion checkpoints (late_fusion_meta.joblib / early_fusion_mlp.pt)

Always refuses to fabricate predictions and returns a clear
"Model not trained or checkpoint unavailable" message if any required checkpoint is absent.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from app.config import CHECKPOINTS_DIR, FUSION_MODELS, ID_TO_BINARY_LABEL
from app.logging_config import logger
from app.services.cnn_model_service import cnn_model_service
from app.services.nlp_model_service import nlp_model_service

UNAVAILABLE_MSG = "Model not trained or checkpoint unavailable"
LATE_FUSION_CKPT = CHECKPOINTS_DIR / "fusion" / "late_fusion_meta.joblib"
EARLY_FUSION_CKPT = CHECKPOINTS_DIR / "fusion" / "early_fusion_mlp.pt"


class MultimodalFusionService:
    """Thread-safe service coordinating NLP, CNN, and Multimodal Fusion checkpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._late_meta_cache: Any = None
        self._early_mlp_cache: tuple[Any, int] | None = None

    def get_fusion_status(self) -> list[dict[str, Any]]:
        results = []
        for item in FUSION_MODELS:
            ckpt_path = CHECKPOINTS_DIR / item["checkpoint_file"]
            available = ckpt_path.is_file() and ckpt_path.stat().st_size > 0
            results.append(
                {
                    **item,
                    "checkpoint_path": str(ckpt_path),
                    "checkpoint_available": available,
                    "status": "Trained" if available else "Not Trained",
                }
            )
        return results

    def _load_late_meta(self) -> Any:
        with self._lock:
            if self._late_meta_cache is not None:
                return self._late_meta_cache
            if not LATE_FUSION_CKPT.is_file() or LATE_FUSION_CKPT.stat().st_size == 0:
                return None
            import joblib

            logger.info("Loading Late Fusion meta-classifier from '%s'", LATE_FUSION_CKPT)
            self._late_meta_cache = joblib.load(LATE_FUSION_CKPT)
            return self._late_meta_cache

    def _load_early_mlp(self) -> tuple[Any, int]:
        with self._lock:
            if self._early_mlp_cache is not None:
                return self._early_mlp_cache
            if not EARLY_FUSION_CKPT.is_file() or EARLY_FUSION_CKPT.stat().st_size == 0:
                raise FileNotFoundError(f"{UNAVAILABLE_MSG}: '{EARLY_FUSION_CKPT}'")

            import torch
            import torch.nn as nn

            logger.info("Loading Early Fusion MLP checkpoint from '%s'", EARLY_FUSION_CKPT)
            ckpt = torch.load(EARLY_FUSION_CKPT, map_location="cpu")
            in_dim = int(ckpt["input_dim"])
            mlp = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 2),
            )
            mlp.load_state_dict(ckpt["state_dict"])
            mlp.eval()
            self._early_mlp_cache = (mlp, in_dim)
            return self._early_mlp_cache

    def predict(
        self,
        text: str,
        image_path: str | Path,
        fusion_strategy: str = "late",
        use_face_crop: bool = True,
        include_explainability: bool = True,
    ) -> dict[str, Any]:
        text_res = nlp_model_service.predict(text)
        image_res = cnn_model_service.predict(image_path, use_face_crop=use_face_crop)

        missing_modalities: list[str] = []
        if text_res.get("status") != "ok":
            missing_modalities.append("text")
        if image_res.get("status") != "ok":
            missing_modalities.append("image")

        if missing_modalities:
            return {
                "status": "model_not_trained",
                "final_prediction": None,
                "confidence": None,
                "probabilities": None,
                "risk_level": None,
                "fusion_strategy": fusion_strategy,
                "missing_modalities": missing_modalities,
                "text_result": text_res,
                "image_result": image_res,
                "text_xai": None,
                "image_gradcam": None,
                "message": (
                    f"{UNAVAILABLE_MSG} for modality: {', '.join(missing_modalities)}. "
                    "Both trained NLP and CNN image checkpoints are required for Multimodal Detection."
                ),
            }

        import numpy as np

        if fusion_strategy == "early":
            if not EARLY_FUSION_CKPT.is_file() or EARLY_FUSION_CKPT.stat().st_size == 0:
                return {
                    "status": "model_not_trained",
                    "final_prediction": None,
                    "confidence": None,
                    "probabilities": None,
                    "risk_level": None,
                    "fusion_strategy": "early",
                    "text_result": text_res,
                    "image_result": image_res,
                    "message": f"{UNAVAILABLE_MSG} for Early Fusion MLP ({EARLY_FUSION_CKPT.name}).",
                }
            text_id = text_res["selected_model"]["id"]
            image_id = image_res["selected_model"]["id"]
            if text_id == "tfidf_logreg":
                return {
                    "status": "model_not_trained",
                    "final_prediction": None,
                    "confidence": None,
                    "probabilities": None,
                    "risk_level": None,
                    "fusion_strategy": "early",
                    "text_result": text_res,
                    "image_result": image_res,
                    "message": f"{UNAVAILABLE_MSG}: Early Fusion requires a Transformer NLP checkpoint.",
                }

            import torch

            text_emb = nlp_model_service.encode_embedding(text_id, text)
            img_emb = cnn_model_service.encode_embedding(image_id, image_path, use_face_crop=use_face_crop)
            joint_vec = np.concatenate([text_emb, img_emb]).astype(np.float32)
            mlp, in_dim = self._load_early_mlp()
            if joint_vec.shape[0] != in_dim:
                return {
                    "status": "dimension_mismatch",
                    "final_prediction": None,
                    "confidence": None,
                    "probabilities": None,
                    "risk_level": None,
                    "fusion_strategy": "early",
                    "text_result": text_res,
                    "image_result": image_res,
                    "message": f"Early Fusion checkpoint expects dim={in_dim}, received dim={joint_vec.shape[0]}.",
                }
            with torch.no_grad():
                probs = torch.softmax(mlp(torch.from_numpy(joint_vec).unsqueeze(0)), dim=-1).squeeze(0).numpy()
            p_real, p_fake = float(probs[0]), float(probs[1])
            fusion_meta = {
                "method": "trained_early_fusion_mlp",
                "checkpoint_used": str(EARLY_FUSION_CKPT),
                "weights": None,
                "note": "Classified via joint text + CNN Early Fusion MLP checkpoint.",
            }
        else:
            p_fake_text = float(text_res["probabilities"]["FAKE"])
            p_fake_image = float(image_res["probabilities"]["FAKE"])
            conf_text = float(text_res["confidence"])
            conf_image = float(image_res["confidence"])
            meta_clf = self._load_late_meta()
            if meta_clf is not None:
                feats = np.array([[p_fake_text, p_fake_image, conf_text, conf_image, abs(p_fake_text - p_fake_image)]])
                probs = meta_clf.predict_proba(feats)[0]
                p_real, p_fake = float(probs[0]), float(probs[1])
                fusion_meta = {
                    "method": "trained_late_fusion_meta_classifier",
                    "checkpoint_used": str(LATE_FUSION_CKPT),
                    "weights": None,
                    "note": "Combined via trained multimodal late-fusion meta-classifier.",
                }
            else:
                text_score = float((text_res.get("selected_model") or {}).get("f1_macro") or 0.5)
                image_score = float((image_res.get("selected_model") or {}).get("f1_macro") or 0.5)
                total = text_score + image_score
                w_text = round(text_score / total, 4) if total > 0 else 0.5
                w_image = round(1.0 - w_text, 4)
                p_fake = w_text * p_fake_text + w_image * p_fake_image
                p_real = 1.0 - p_fake
                fusion_meta = {
                    "method": "calibrated_late_fusion",
                    "checkpoint_used": None,
                    "weights": {"text_weight": w_text, "image_weight": w_image},
                    "note": (
                        f"Combined verified Text ({w_text * 100:.1f}%) and Image CNN ({w_image * 100:.1f}%) "
                        "probabilities weighted by validation performance."
                    ),
                }

        final_pred = ID_TO_BINARY_LABEL[int(p_fake >= p_real)]
        confidence = round(max(p_real, p_fake), 4)
        agreed = text_res["prediction"] == image_res["final_prediction"]
        risk = (
            "High"
            if (final_pred == "FAKE" and ((p_fake >= 0.72 and agreed) or p_fake >= 0.8))
            else ("Moderate" if (final_pred == "FAKE" or not agreed) else "Low")
        )

        text_xai = None
        image_gradcam = None
        if include_explainability:
            from app.explainability.text_xai import explain_text_prediction
            from app.explainability.xai_engine import compute_image_gradcam

            text_xai = explain_text_prediction(text_res["selected_model"]["id"], text)
            image_gradcam = compute_image_gradcam(
                image_res["selected_model"]["id"],
                image_path,
                use_face_crop=use_face_crop,
            )

        return {
            "status": "ok",
            "final_prediction": final_pred,
            "confidence": confidence,
            "probabilities": {"REAL": round(p_real, 4), "FAKE": round(p_fake, 4)},
            "risk_level": risk,
            "fusion_strategy": fusion_strategy,
            "fusion_metadata": fusion_meta,
            "cross_modal_agreement": agreed,
            "text_result": text_res,
            "image_result": image_res,
            "text_xai": text_xai,
            "image_gradcam": image_gradcam,
        }


multimodal_fusion_service = MultimodalFusionService()
