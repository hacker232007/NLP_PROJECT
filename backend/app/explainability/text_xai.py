"""
Text Explainability (XAI) Module for TruthLens AI.

Provides honest, model-derived token/feature importance:
- For TF-IDF + Logistic Regression: exact TF-IDF weight * logistic coefficient per matched n-gram
- For fine-tuned Transformer models (BERT, RoBERTa, DistilBERT, DeBERTa-v3):
  1. Leave-one-word-out probability perturbation importance using the loaded checkpoint
  2. Mean last-layer CLS Attention Weights extraction (`extract_transformer_attention_weights`)
  3. Optional SHAP/LIME hook (`explain_with_shap_hook`) when installed in Python runtime
Always preserves `original_text` for highlighting without fabricating scores when checkpoints are absent.
"""

from __future__ import annotations

import importlib.util
import re
from typing import Any

from app.config import CHECKPOINTS_DIR, TEXT_MODELS
from app.preprocessing.text_cleaner import clean_text
from app.services.checkpoint_manager import inspect_checkpoint_artifact

TEXT_MODEL_MAP = {m["id"]: m for m in TEXT_MODELS}


def check_xai_libraries() -> dict[str, bool]:
    """Inspect whether optional XAI libraries (shap, lime) are installed."""
    return {
        "shap": importlib.util.find_spec("shap") is not None,
        "lime": importlib.util.find_spec("lime") is not None,
    }


def explain_with_shap_hook(model_id: str, raw_text: str, max_evals: int = 128) -> dict[str, Any]:
    """Optional SHAP hook for Transformer or TF-IDF classifiers."""
    if not check_xai_libraries()["shap"]:
        return {
            "status": "library_unavailable",
            "method": "shap",
            "message": "Optional package 'shap' is not installed; using built-in perturbation/attention XAI.",
        }
    meta = TEXT_MODEL_MAP.get(model_id)
    if not meta:
        return {"status": "unknown_model", "tokens": []}
    ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
    exists, _ = inspect_checkpoint_artifact(ckpt_path)
    if not exists:
        return {"status": "Not Trained", "tokens": [], "message": "Checkpoint missing."}

    import shap  # type: ignore
    from app.models.text.text_models import build_text_classifier
    from app.models.text.tfidf_baseline import TfidfLogRegBaseline

    cleaned = clean_text(raw_text)
    if model_id == "tfidf_logreg":
        baseline = TfidfLogRegBaseline()
        baseline.load(ckpt_path)
        def _pred_fn(texts):
            return baseline.pipeline.predict_proba(list(texts))
    else:
        clf = build_text_classifier(model_id=model_id)
        clf.load_from_checkpoint(ckpt_path)
        def _pred_fn(texts):
            return [[r["probabilities"]["REAL"], r["probabilities"]["FAKE"]] for r in (clf.predict(t) for t in texts)]

    masker = shap.maskers.Text(r"\W+")
    explainer = shap.Explainer(_pred_fn, masker, output_names=["REAL", "FAKE"])
    shap_values = explainer([cleaned], max_evals=max_evals)
    tokens = list(shap_values.data[0])
    fake_vals = list(shap_values.values[0][:, 1])
    items = [
        {"token": str(tok).strip(), "importance": round(float(val), 4), "direction": "FAKE" if val >= 0 else "REAL"}
        for tok, val in zip(tokens, fake_vals)
        if str(tok).strip()
    ]
    items.sort(key=lambda x: abs(x["importance"]), reverse=True)
    return {
        "status": "ok",
        "method": "shap_partition_explainer",
        "model_id": model_id,
        "original_text": raw_text,
        "tokens": items[:12],
    }


def explain_text_prediction(model_id: str, raw_text: str, max_tokens: int = 12) -> dict[str, Any]:
    """Compute genuine word/token-level contributions from the selected trained text model."""
    meta = TEXT_MODEL_MAP.get(model_id)
    if not meta:
        return {"status": "unknown_model", "tokens": []}

    ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
    cleaned = clean_text(raw_text)

    if model_id == "tfidf_logreg":
        if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
            return {"status": "Not Trained", "tokens": [], "message": "Checkpoint missing."}
        import joblib

        pipeline = joblib.load(ckpt_path)
        vec = pipeline.named_steps["tfidf"]
        clf = pipeline.named_steps["clf"]
        x = vec.transform([cleaned])
        feature_names = vec.get_feature_names_out()
        coefs = clf.coef_[0]
        row_indices = x.nonzero()[1]
        contributions = []
        for idx in row_indices:
            weight = float(x[0, idx] * coefs[idx])
            contributions.append(
                {
                    "token": str(feature_names[idx]),
                    "importance": round(weight, 4),
                    "direction": "FAKE" if weight > 0 else "REAL",
                }
            )
        contributions.sort(key=lambda item: abs(item["importance"]), reverse=True)
        return {
            "status": "ok",
            "method": "tfidf_linear_coefficients",
            "model_id": model_id,
            "original_text": raw_text,
            "tokens": contributions[:max_tokens],
        }

    exists, _ = inspect_checkpoint_artifact(ckpt_path)
    if not exists:
        return {"status": "Not Trained", "tokens": [], "message": "Checkpoint missing."}

    from app.models.text.text_models import build_text_classifier

    clf = build_text_classifier(model_id=model_id)
    clf.load_from_checkpoint(ckpt_path)
    base_res = clf.predict(cleaned)
    base_p_fake = float(base_res["probabilities"]["FAKE"])

    attention_summary = None
    try:
        attention_summary = clf.extract_attention_weights(cleaned)
    except Exception:
        attention_summary = None

    words = re.findall(r"\S+", cleaned)[:48]
    if len(words) <= 1:
        return {
            "status": "ok",
            "method": "transformer_token_occlusion",
            "model_id": model_id,
            "original_text": raw_text,
            "tokens": [],
            "attention_tokens": (attention_summary or {}).get("tokens", [])[:max_tokens],
        }

    contributions = []
    mask_tok = str(clf.tokenizer.mask_token) if getattr(clf.tokenizer, "mask_token", None) else "..."
    for i, w in enumerate(words):
        masked_words = words[:i] + [mask_tok] + words[i + 1 :]
        perturbed = clf.predict(" ".join(masked_words))
        delta = base_p_fake - float(perturbed["probabilities"]["FAKE"])
        contributions.append(
            {
                "token": w,
                "importance": round(delta, 4),
                "direction": "FAKE" if delta >= 0 else "REAL",
            }
        )

    contributions.sort(key=lambda item: abs(item["importance"]), reverse=True)
    return {
        "status": "ok",
        "method": "transformer_token_occlusion",
        "model_id": model_id,
        "original_text": raw_text,
        "tokens": contributions[:max_tokens],
        "attention_tokens": (attention_summary or {}).get("tokens", [])[:max_tokens],
        "xai_hooks": check_xai_libraries(),
    }
