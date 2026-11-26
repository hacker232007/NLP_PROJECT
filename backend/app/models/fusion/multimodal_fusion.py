"""
Module C — Multimodal Detection and Fusion Engine for TruthLens AI.

Primary Function 3:
1. Selects the best trained NLP model (Module A) and the best trained CNN image model (Module B).
2. Evaluates the input text and its associated image independently using those trained checkpoints.
3. Combines their verified predictions via:
   - Late Fusion: Uses a trained fusion meta-classifier (backend/checkpoints/fusion/late_fusion_meta.joblib)
     when present, or Macro-F1 calibrated probability fusion across the two verified predictions.
   - Early Fusion: Uses a trained joint feature MLP (backend/checkpoints/fusion/early_fusion_mlp.pt)
     combining text + CNN embeddings when trained on paired multimodal data.
4. Strictly refuses to fabricate a multimodal REAL/FAKE verdict if either required text or CNN checkpoint is missing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.config import CHECKPOINTS_DIR, ID_TO_BINARY_LABEL
from app.explainability.text_xai import explain_text_prediction
from app.explainability.xai_engine import compute_image_gradcam
from app.models.image.image_models import extract_image_embedding, predict_image_best
from app.models.text.text_models import TransformerTextClassifier, predict_text_best

LATE_FUSION_CKPT = CHECKPOINTS_DIR / "fusion" / "late_fusion_meta.joblib"
EARLY_FUSION_CKPT = CHECKPOINTS_DIR / "fusion" / "early_fusion_mlp.pt"


def _compute_multimodal_risk(prediction: str, p_fake: float, agreed: bool) -> str:
    if prediction == "FAKE":
        return "High" if (p_fake >= 0.72 and agreed) or p_fake >= 0.8 else "Moderate"
    if not agreed:
        return "Moderate"
    return "Low"


def _run_late_fusion(
    text_res: dict[str, Any],
    image_res: dict[str, Any],
) -> dict[str, Any]:
    p_fake_text = float(text_res["probabilities"]["FAKE"])
    p_fake_image = float(image_res["probabilities"]["FAKE"])
    conf_text = float(text_res["confidence"])
    conf_image = float(image_res["confidence"])

    if LATE_FUSION_CKPT.is_file() and LATE_FUSION_CKPT.stat().st_size > 0:
        import joblib

        meta_clf = joblib.load(LATE_FUSION_CKPT)
        feats = np.array([[p_fake_text, p_fake_image, conf_text, conf_image, abs(p_fake_text - p_fake_image)]])
        probs = meta_clf.predict_proba(feats)[0]
        p_real, p_fake = float(probs[0]), float(probs[1])
        return {
            "fusion_method": "trained_late_fusion_meta_classifier",
            "checkpoint_used": str(LATE_FUSION_CKPT),
            "p_real": round(p_real, 4),
            "p_fake": round(p_fake, 4),
            "weights": None,
            "note": "Combined via trained multimodal late-fusion meta-classifier.",
        }

    # Calibrated Macro-F1 weighted combination using both verified model outputs
    text_score = float((text_res.get("selected_model") or {}).get("f1_macro") or 0.5)
    image_score = float((image_res.get("selected_model") or {}).get("f1_macro") or 0.5)
    total = text_score + image_score
    w_text = round(text_score / total, 4) if total > 0 else 0.5
    w_image = round(1.0 - w_text, 4)

    p_fake = w_text * p_fake_text + w_image * p_fake_image
    p_real = 1.0 - p_fake
    return {
        "fusion_method": "calibrated_late_fusion",
        "checkpoint_used": None,
        "p_real": round(p_real, 4),
        "p_fake": round(p_fake, 4),
        "weights": {"text_weight": w_text, "image_weight": w_image},
        "note": (
            f"Combined verified Text ({w_text * 100:.1f}%) and Image CNN ({w_image * 100:.1f}%) probabilities "
            "weighted by validation performance."
        ),
    }


def _run_early_fusion(
    text: str,
    image_path: str | Path,
    text_res: dict[str, Any],
    image_res: dict[str, Any],
    use_face_crop: bool = True,
) -> dict[str, Any]:
    if not EARLY_FUSION_CKPT.is_file() or EARLY_FUSION_CKPT.stat().st_size == 0:
        return {
            "status": "early_fusion_not_trained",
            "message": (
                "Early Fusion joint MLP checkpoint (backend/checkpoints/fusion/early_fusion_mlp.pt) is not trained yet. "
                "Train via backend/training/train_fusion.py or switch to Late Fusion."
            ),
        }

    import torch
    import torch.nn as nn

    text_id = text_res["selected_model"]["id"]
    image_id = image_res["selected_model"]["id"]
    if text_id == "tfidf_logreg":
        return {
            "status": "early_fusion_requires_transformer",
            "message": "Early Fusion feature concatenation requires a Transformer text encoder checkpoint.",
        }

    text_clf = TransformerTextClassifier(model_id=text_id)
    text_emb = text_clf.encode_embedding(text)
    img_emb = extract_image_embedding(image_id, image_path, use_face_crop=use_face_crop)
    joint_vec = np.concatenate([text_emb, img_emb]).astype(np.float32)

    ckpt = torch.load(EARLY_FUSION_CKPT, map_location="cpu")
    in_dim = int(ckpt["input_dim"])
    if joint_vec.shape[0] != in_dim:
        return {
            "status": "dimension_mismatch",
            "message": f"Early Fusion checkpoint expects dim={in_dim}, received dim={joint_vec.shape[0]}.",
        }

    mlp = nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 2),
    )
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()

    with torch.no_grad():
        logits = mlp(torch.from_numpy(joint_vec).unsqueeze(0))
        probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()

    return {
        "status": "ok",
        "fusion_method": "trained_early_fusion_mlp",
        "checkpoint_used": str(EARLY_FUSION_CKPT),
        "p_real": round(float(probs[0]), 4),
        "p_fake": round(float(probs[1]), 4),
        "weights": None,
        "note": "Classified via joint text-embedding + CNN-embedding Early Fusion MLP checkpoint.",
    }


def predict_multimodal(
    text: str,
    image_path: str | Path,
    fusion_strategy: str = "late",
    use_face_crop: bool = True,
    include_explainability: bool = True,
) -> dict[str, Any]:
    """
    Primary Function 3 (Multimodal Detection):
    Analyzes both text and associated image independently via best trained NLP & CNN models,
    then fuses them into a single REAL or FAKE verdict.
    """
    text_res = predict_text_best(text)
    image_res = predict_image_best(image_path, use_face_crop=use_face_crop)

    missing_modalities: list[str] = []
    if text_res.get("status") != "ok":
        missing_modalities.append("text")
    if image_res.get("status") != "ok":
        missing_modalities.append("image")

    if missing_modalities:
        return {
            "status": "prerequisites_missing",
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
                f"Cannot issue a Multimodal verdict because trained checkpoint(s) are missing for: "
                f"{', '.join(missing_modalities)}. Both the best trained NLP model and best trained CNN model are required."
            ),
        }

    if fusion_strategy == "early":
        early = _run_early_fusion(text, image_path, text_res, image_res, use_face_crop=use_face_crop)
        if early.get("status") != "ok":
            return {
                "status": early["status"],
                "final_prediction": None,
                "confidence": None,
                "probabilities": None,
                "risk_level": None,
                "fusion_strategy": "early",
                "text_result": text_res,
                "image_result": image_res,
                "message": early["message"],
            }
        fused = early
    else:
        fused = _run_late_fusion(text_res, image_res)

    p_real = float(fused["p_real"])
    p_fake = float(fused["p_fake"])
    final_pred = ID_TO_BINARY_LABEL[int(p_fake >= p_real)]
    confidence = round(max(p_real, p_fake), 4)
    agreed = text_res["prediction"] == image_res["final_prediction"]
    risk_level = _compute_multimodal_risk(final_pred, p_fake, agreed)

    text_xai = None
    image_gradcam = None
    if include_explainability:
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
        "risk_level": risk_level,
        "fusion_strategy": fusion_strategy,
        "fusion_metadata": {
            "method": fused["fusion_method"],
            "checkpoint_used": fused.get("checkpoint_used"),
            "weights": fused.get("weights"),
            "note": fused["note"],
        },
        "cross_modal_agreement": agreed,
        "text_result": text_res,
        "image_result": image_res,
        "text_xai": text_xai,
        "image_gradcam": image_gradcam,
    }
