"""
NLP Model-Loading Service for TruthLens AI (Phase 2 -> Phase 5+6 Upgraded).

Manages checkpoint inspection, lazy-loaded in-memory caching, Validation Macro F1
best-model selection, and inference across:
- BERT (bert-base-uncased)
- RoBERTa (roberta-base)
- DistilBERT (distilbert-base-uncased)
- DeBERTa-v3 (microsoft/deberta-v3-base)
- TF-IDF + Logistic Regression baseline

Returns a clear "Model not trained or checkpoint unavailable" status when trained
checkpoints are absent. Never generates dummy predictions.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from app.config import CHECKPOINTS_DIR, ID_TO_BINARY_LABEL, TEXT_MODELS, get_device
from app.logging_config import logger
from app.preprocessing.text_cleaner import clean_text, inspect_text_quality
from app.services.checkpoint_manager import inspect_checkpoint_artifact, read_checkpoint_manifest
from app.services.model_registry import get_text_models_registry

UNAVAILABLE_MSG = "Model not trained or checkpoint unavailable"


class NLPModelService:
    """Thread-safe model loader and inference service for trained NLP models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._transformer_cache: dict[str, tuple[Any, Any, str]] = {}
        self._tfidf_cache: Any = None
        self._model_map = {m["id"]: m for m in TEXT_MODELS}

    def list_models(self) -> dict[str, Any]:
        return get_text_models_registry()

    def is_checkpoint_available(self, model_id: str) -> bool:
        meta = self._model_map.get(model_id)
        if not meta:
            return False
        ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
        exists, _ = inspect_checkpoint_artifact(ckpt_path)
        return exists

    def select_best_model(self, prefer_transformers: bool = True) -> dict[str, Any] | None:
        registry = get_text_models_registry(prefer_transformers=prefer_transformers)
        return registry.get("best_text_model")

    def _load_transformer(self, model_id: str) -> tuple[Any, Any, str]:
        with self._lock:
            if model_id in self._transformer_cache:
                return self._transformer_cache[model_id]

            meta = self._model_map[model_id]
            ckpt_dir = CHECKPOINTS_DIR / meta["checkpoint_file"]
            exists, _ = inspect_checkpoint_artifact(ckpt_dir)
            if not exists:
                raise FileNotFoundError(f"{UNAVAILABLE_MSG}: '{ckpt_dir}'")

            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            device = get_device()
            logger.info("Loading NLP Transformer checkpoint '%s' onto device=%s", model_id, device)
            tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir)).to(device)
            model.eval()
            self._transformer_cache[model_id] = (tokenizer, model, device)
            return tokenizer, model, device

    def _load_tfidf(self) -> Any:
        with self._lock:
            if self._tfidf_cache is not None:
                return self._tfidf_cache

            ckpt_path = CHECKPOINTS_DIR / self._model_map["tfidf_logreg"]["checkpoint_file"]
            if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
                raise FileNotFoundError(f"{UNAVAILABLE_MSG}: '{ckpt_path}'")

            import joblib

            logger.info("Loading TF-IDF + LogisticRegression checkpoint from '%s'", ckpt_path)
            self._tfidf_cache = joblib.load(ckpt_path)
            return self._tfidf_cache

    def clear_cache(self) -> None:
        with self._lock:
            self._transformer_cache.clear()
            self._tfidf_cache = None

    def encode_embedding(self, model_id: str, text: str, max_length: int = 256) -> Any:
        if model_id not in self._model_map or model_id == "tfidf_logreg":
            raise ValueError("Feature embedding extraction requires a trained Transformer NLP model.")
        if not self.is_checkpoint_available(model_id):
            raise FileNotFoundError(f"{UNAVAILABLE_MSG}: {model_id}")

        import torch

        tokenizer, model, device = self._load_transformer(model_id)
        encoded = tokenizer(
            clean_text(text),
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = model(**encoded, output_hidden_states=True)
            return out.hidden_states[-1][:, 0, :].squeeze(0).cpu().numpy()

    def predict(self, text: str, model_id: str | None = None) -> dict[str, Any]:
        quality = inspect_text_quality(text)
        if not quality["valid"]:
            return {
                "status": "invalid_input",
                "message": "Provide at least 3 characters of valid non-empty text.",
                "quality": quality,
            }

        if model_id:
            if model_id not in self._model_map:
                return {"status": "unknown_model", "message": f"Unknown NLP model '{model_id}'."}
            selected = self._model_map[model_id]
            selection_reason = f"Explicitly requested NLP model '{selected['name']}'."
        else:
            best = self.select_best_model(prefer_transformers=True)
            if not best:
                registry = get_text_models_registry()
                return {
                    "status": "model_not_trained",
                    "prediction": None,
                    "confidence": None,
                    "probabilities": None,
                    "risk_level": None,
                    "selected_model": None,
                    "quality": quality,
                    "available_models": registry["text_models"],
                    "message": f"{UNAVAILABLE_MSG}. No trained NLP checkpoints exist in backend/checkpoints/text/.",
                }
            selected = best
            selection_reason = best["selection_reason"]

        chosen_id = selected["id"]
        if not self.is_checkpoint_available(chosen_id):
            return {
                "status": "model_not_trained",
                "prediction": None,
                "confidence": None,
                "probabilities": None,
                "risk_level": None,
                "selected_model": selected,
                "quality": quality,
                "message": f"{UNAVAILABLE_MSG} for {selected['name']}.",
            }

        manifest = read_checkpoint_manifest(chosen_id, "text") or {}
        model_version = manifest.get("model_version") or selected.get("model_version") or "v1.0.0"

        t0 = time.perf_counter()
        if chosen_id == "tfidf_logreg":
            pipeline = self._load_tfidf()
            probs = pipeline.predict_proba([quality["cleaned_text"]])[0]
            p_real, p_fake = float(probs[0]), float(probs[1])
        else:
            import torch

            tokenizer, model, device = self._load_transformer(chosen_id)
            max_len = int((manifest.get("training_config") or {}).get("max_length", 256))
            encoded = tokenizer(
                quality["cleaned_text"],
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                logits = model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            p_real, p_fake = float(probs[0]), float(probs[1])

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pred_label = ID_TO_BINARY_LABEL[int(p_fake >= p_real)]
        confidence = round(max(p_real, p_fake), 4)
        risk = "High" if pred_label == "FAKE" and p_fake >= 0.75 else ("Moderate" if pred_label == "FAKE" or confidence < 0.65 else "Low")

        val_metrics = selected.get("validation_metrics") or selected.get("metrics") or {}

        return {
            "status": "ok",
            "prediction": pred_label,
            "confidence": confidence,
            "probabilities": {"REAL": round(p_real, 4), "FAKE": round(p_fake, 4)},
            "risk_level": risk,
            "selected_model": {
                "id": chosen_id,
                "name": selected["name"],
                "architecture": selected.get("architecture"),
                "model_version": model_version,
                "f1_macro": val_metrics.get("f1_macro"),
                "selection_reason": selection_reason,
                "inference_time_ms": latency_ms,
            },
            "quality": quality,
        }


nlp_model_service = NLPModelService()
