"""
Modular Transformer Text Fake Content Detection Models for TruthLens AI (Part A).

Implements dedicated, modular classes for the 4 NLP Transformer architectures:
1. BERTClassifier (bert-base-uncased)
2. RoBERTaClassifier (roberta-base)
3. DistilBERTClassifier (distilbert-base-uncased)
4. DeBERTaV3Classifier (microsoft/deberta-v3-base)

Reproducible training pipeline features:
- Streaming PyTorch Dataset (no full-corpus tensor pre-allocation)
- Linear warmup LR scheduler + AdamW + gradient clipping
- Optional CUDA mixed-precision AMP (autocast + GradScaler)
- Early stopping + best checkpoint saving strictly on VALIDATION Macro F1
- Separate single-pass evaluation on held-out TEST split (never used for selection)
- Versioned checkpoint manifests + inference latency + model size tracking
"""

from __future__ import annotations
from tqdm.auto import tqdm
import random
import time
from pathlib import Path
from typing import Any

from app.config import (
    BINARY_LABEL_TO_ID,
    CHECKPOINTS_DIR,
    ID_TO_BINARY_LABEL,
    RANDOM_SEED,
    TEXT_MODELS,
    get_device,
)
from app.preprocessing.text_cleaner import clean_text, inspect_text_quality
from app.services.checkpoint_manager import inspect_checkpoint_artifact, read_checkpoint_manifest, write_checkpoint_manifest
from app.services.model_registry import (
    get_text_models_registry,
    record_model_status,
    save_evaluation_record,
)

TRANSFORMER_TEXT_MODELS = {
    m["id"]: m for m in TEXT_MODELS if m["model_category"] == "Transformer NLP"
}
ALL_TEXT_MODEL_MAP = {m["id"]: m for m in TEXT_MODELS}


def get_text_model_specs() -> list[dict[str, Any]]:
    """Return canonical specifications for all registered text models."""
    return list(TEXT_MODELS)


def compute_risk_level(prediction: str, p_fake: float, confidence: float) -> str:
    """Derive human-readable risk level strictly from calibrated probability/prediction."""
    if prediction == "FAKE":
        return "High" if p_fake >= 0.75 else "Moderate"
    if confidence < 0.65:
        return "Moderate"
    return "Low"


def update_text_model_status(
    model_id: str,
    status: str,
    dataset_name: str | None = None,
    error_message: str | None = None,
) -> None:
    """Persist real training status transitions (Not Trained, Configured, Training, Trained, Failed) to SQLite."""
    record_model_status(
        model_id,
        "text",
        status,
        dataset_name=dataset_name,
        error_message=error_message,
    )


def select_best_text_model(prefer_transformers: bool = True) -> dict[str, Any] | None:
    """Select the best trained NLP model from backend/checkpoints/text/ using VALIDATION Macro F1."""
    registry = get_text_models_registry(prefer_transformers=prefer_transformers)
    return registry.get("best_text_model")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class TransformerTextClassifier:
    """Modular base wrapper around HuggingFace AutoModelForSequenceClassification for binary REAL/FAKE text classification."""

    DEFAULT_MODEL_ID: str | None = None

    def __init__(self, model_id: str | None = None, max_length: int = 256, dropout: float = 0.1) -> None:
        resolved_id = model_id or self.DEFAULT_MODEL_ID
        if not resolved_id or resolved_id not in TRANSFORMER_TEXT_MODELS:
            raise ValueError(f"Unsupported Transformer text model_id: {resolved_id}")
        self.model_id = resolved_id
        self.meta = TRANSFORMER_TEXT_MODELS[resolved_id]
        self.backbone_id = self.meta["backbone_id"]
        self.max_length = max_length
        self.dropout = dropout
        self.device = get_device()
        self.tokenizer = None
        self.model = None
        self.manifest: dict[str, Any] | None = None
        self._torch = None

    def load_pretrained_for_training(self) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        cfg = AutoConfig.from_pretrained(self.backbone_id, num_labels=2)
        for attr in ("hidden_dropout_prob", "attention_probs_dropout_prob", "dropout", "seq_classif_dropout"):
            if hasattr(cfg, attr):
                setattr(cfg, attr, self.dropout)
        self.tokenizer = AutoTokenizer.from_pretrained(self.backbone_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.backbone_id, config=cfg).to(self.device)
        self._torch = torch

    def load_from_checkpoint(self, checkpoint_dir: str | Path | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        ckpt_path = Path(checkpoint_dir) if checkpoint_dir else CHECKPOINTS_DIR / self.meta["checkpoint_file"]
        exists, _ = inspect_checkpoint_artifact(ckpt_path)
        if not exists:
            raise FileNotFoundError(
                f"Trained checkpoint missing for {self.meta['name']} at '{ckpt_path}'."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_path)).to(self.device)
        self.model.eval()
        self.manifest = read_checkpoint_manifest(self.model_id, "text")
        self._torch = torch

    def encode_embedding(self, text: str) -> Any:
        """Extract pooled [CLS]/first-token hidden representation for multimodal Early Fusion."""
        if self.model is None or self.tokenizer is None:
            self.load_from_checkpoint()

        encoded = self.tokenizer(
            clean_text(text),
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with self._torch.no_grad():
            out = self.model(**encoded, output_hidden_states=True)
            last_hidden = out.hidden_states[-1]
            cls_vec = last_hidden[:, 0, :].squeeze(0).cpu().numpy()
        return cls_vec

    def extract_attention_weights(self, text: str) -> dict[str, Any]:
        """Extract token-level mean last-layer CLS attention weights for Transformer explainability."""
        if self.model is None or self.tokenizer is None:
            self.load_from_checkpoint()

        encoded = self.tokenizer(
            clean_text(text),
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with self._torch.no_grad():
            outputs = self.model(**encoded, output_attentions=True)
        attentions = getattr(outputs, "attentions", None)
        if not attentions:
            return {"status": "unavailable", "tokens": [], "reason": "Model did not return attention tensors."}

        # Average across heads in the final Transformer block for CLS token -> all tokens
        last_attn = attentions[-1].squeeze(0).mean(dim=0)  # [seq, seq]
        cls_weights = last_attn[0].cpu().numpy().tolist()
        input_ids = encoded["input_ids"].squeeze(0).cpu().tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        special = set(self.tokenizer.all_special_tokens)

        items = [
            {"token": tok, "attention": round(float(w), 5)}
            for tok, w in zip(tokens, cls_weights)
            if tok not in special
        ]
        items.sort(key=lambda x: x["attention"], reverse=True)
        return {"status": "ok", "method": "last_layer_cls_attention", "tokens": items}

    def predict(self, text: str) -> dict[str, Any]:
        if self.model is None or self.tokenizer is None:
            self.load_from_checkpoint()

        cleaned = clean_text(text)
        t0 = time.perf_counter()
        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with self._torch.no_grad():
            outputs = self.model(**encoded)
            probs = self._torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu().numpy()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        p_real, p_fake = float(probs[0]), float(probs[1])
        pred_label = ID_TO_BINARY_LABEL[int(p_fake >= p_real)]
        confidence = max(p_real, p_fake)

        return {
            "model_id": self.model_id,
            "name": self.meta["name"],
            "architecture": self.meta["architecture"],
            "model_version": (self.manifest or {}).get("model_version", "v1.0.0"),
            "status": "ok",
            "prediction": pred_label,
            "confidence": round(confidence, 4),
            "probabilities": {"REAL": round(p_real, 4), "FAKE": round(p_fake, 4)},
            "risk_level": compute_risk_level(pred_label, p_fake, confidence),
            "inference_time_ms": round(latency_ms, 2),
        }


class BERTClassifier(TransformerTextClassifier):
    DEFAULT_MODEL_ID = "bert"


class RoBERTaClassifier(TransformerTextClassifier):
    DEFAULT_MODEL_ID = "roberta"


class DistilBERTClassifier(TransformerTextClassifier):
    DEFAULT_MODEL_ID = "distilbert"


class DeBERTaV3Classifier(TransformerTextClassifier):
    DEFAULT_MODEL_ID = "deberta_v3"


TEXT_MODEL_CLASS_REGISTRY: dict[str, type[TransformerTextClassifier]] = {
    "bert": BERTClassifier,
    "roberta": RoBERTaClassifier,
    "distilbert": DistilBERTClassifier,
    "deberta_v3": DeBERTaV3Classifier,
}


def build_text_classifier(model_id: str, max_length: int = 256, dropout: float = 0.1) -> TransformerTextClassifier:
    cls = TEXT_MODEL_CLASS_REGISTRY.get(model_id)
    if not cls:
        raise ValueError(f"Unsupported Transformer text model_id: {model_id}")
    return cls(model_id=model_id, max_length=max_length, dropout=dropout)


def _evaluate_transformer_split(
    model: Any,
    loader: Any,
    device: str,
    torch_mod: Any,
) -> tuple[Any, Any]:
    import numpy as np

    model.eval()
    probs_list: list[float] = []
    labels_list: list[int] = []
    with torch_mod.no_grad():
        for batch in loader:
            labels = batch.pop("labels").numpy()
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            probs = torch_mod.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs_list.extend(probs.tolist())
            labels_list.extend(labels.tolist())
    return np.array(labels_list, dtype=int), np.array(probs_list, dtype=float)


def train_text_transformer(
    model_id: str,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    dataset_name: str,
    *,
    test_records: list[dict[str, Any]] | None = None,
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    early_stopping_patience: int = 2,
    fp16: bool = True,
    seed: int = RANDOM_SEED,
    model_version: str = "v1.0.0",
) -> dict[str, Any]:
    """
    Fine-tune one of the 4 NLP Transformer architectures with:
    - Reproducible seeds
    - Streaming PyTorch Dataset + dynamic batch padding
    - Warmup linear LR schedule + gradient clipping + optional CUDA AMP
    - Early stopping & best checkpoint selection strictly on VALIDATION Macro F1
    - Optional untouched TEST evaluation performed once after training completes
    """
    if model_id not in TRANSFORMER_TEXT_MODELS:
        raise ValueError(f"Unknown Transformer text model_id: {model_id}")

    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    from app.evaluation.metrics import evaluate_binary_predictions, measure_inference_latency

    _seed_everything(seed)
    meta = TRANSFORMER_TEXT_MODELS[model_id]
    ckpt_dir = CHECKPOINTS_DIR / meta["checkpoint_file"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    use_amp = bool(fp16 and device == "cuda")

    training_cfg = {
        "model_id": model_id,
        "backbone_id": meta["backbone_id"],
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "early_stopping_patience": early_stopping_patience,
        "fp16": use_amp,
        "seed": seed,
        "model_version": model_version,
    }

    record_model_status(
        model_id,
        "text",
        "Training",
        dataset_name=dataset_name,
        model_version=model_version,
        training_config=training_cfg,
    )
    t0 = time.perf_counter()

    try:
        classifier = build_text_classifier(model_id=model_id, max_length=max_length)
        classifier.load_pretrained_for_training()
        tokenizer = classifier.tokenizer
        model = classifier.model
        model = model.float()
        print("Model parameter dtype:", next(model.parameters()).dtype)
        print("AMP enabled:", use_amp)
        param_count = sum(p.numel() for p in model.parameters())

        class _StreamingTextDataset(Dataset):
            def __init__(self, rows: list[dict[str, Any]]) -> None:
                self.rows = rows

            def __len__(self) -> int:
                return len(self.rows)

            def __getitem__(self, idx: int) -> dict[str, Any]:
                r = self.rows[idx]
                txt = clean_text(r.get("cleaned_text") or r.get("text_content") or r.get("text", ""))
                lbl = BINARY_LABEL_TO_ID[str(r["label"]).upper()]
                return {"text": txt, "label": lbl}

        def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
            enc = tokenizer(
                [b["text"] for b in batch],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
            return enc

        train_loader = DataLoader(_StreamingTextDataset(train_records), batch_size=batch_size, shuffle=True, collate_fn=collate)
        val_loader = DataLoader(_StreamingTextDataset(val_records), batch_size=batch_size, shuffle=False, collate_fn=collate)

        total_steps = max(len(train_loader) * max(epochs, 1), 1)
        warmup_steps = int(total_steps * max(0.0, min(warmup_ratio, 0.5)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_f1 = -1.0
        best_val_metrics: dict[str, Any] = {}
        history: list[dict[str, Any]] = []
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss_sum = 0.0

            progress_bar = tqdm(
                train_loader,
                desc=f"{model_id} Epoch {epoch}/{epochs}",
                unit="batch",
                dynamic_ncols=True
            )

            for batch in progress_bar:
                optimizer.zero_grad(set_to_none=True)
                inputs = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(**inputs)
                    loss = outputs.loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                train_loss_sum += float(loss.item()) * batch["labels"].size(0)
                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}"
                )

            y_val, p_val = _evaluate_transformer_split(model, val_loader, device, torch)
            val_metrics = evaluate_binary_predictions(y_val, p_val)
            val_f1 = float(val_metrics.get("f1_macro") or 0.0)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss_sum / max(len(train_records), 1), 5),
                    "val_f1_macro": val_f1,
                    "val_accuracy": val_metrics["accuracy"],
                    "lr": float(scheduler.get_last_lr()[0]),
                }
            )
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_metrics = val_metrics
                epochs_no_improve = 0
                model.save_pretrained(str(ckpt_dir))
                tokenizer.save_pretrained(str(ckpt_dir))
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= early_stopping_patience:
                    break

        elapsed = round(time.perf_counter() - t0, 3)
        _, model_size_mb = inspect_checkpoint_artifact(ckpt_dir)

        # Measure latency & evaluate held-out TEST split once using best saved checkpoint
        best_model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir)).to(device)
        best_model.eval()
        classifier.model = best_model
        classifier.tokenizer = tokenizer

        sample_texts = [
            clean_text(r.get("cleaned_text") or r.get("text_content") or r.get("text", ""))
            for r in (test_records or val_records)[:16]
        ]
        latency_ms = measure_inference_latency(lambda t: classifier.predict(t), sample_texts)

        test_metrics: dict[str, Any] | None = None
        if test_records:
            test_loader = DataLoader(_StreamingTextDataset(test_records), batch_size=batch_size, shuffle=False, collate_fn=collate)
            y_test, p_test = _evaluate_transformer_split(best_model, test_loader, device, torch)
            test_metrics = evaluate_binary_predictions(y_test, p_test)

        save_evaluation_record(
            model_id=model_id,
            modality="text",
            dataset_name=dataset_name,
            split="val",
            metrics=best_val_metrics,
            train_time_sec=elapsed,
            inference_time_ms=latency_ms,
            model_size_mb=model_size_mb,
            param_count=param_count,
            history=history,
            checkpoint_path=str(ckpt_dir),
            model_version=model_version,
            training_config=training_cfg,
        )

        if test_metrics is not None:
            save_evaluation_record(
                model_id=model_id,
                modality="text",
                dataset_name=dataset_name,
                split="test",
                metrics=test_metrics,
                train_time_sec=elapsed,
                inference_time_ms=latency_ms,
                model_size_mb=model_size_mb,
                param_count=param_count,
                history=history,
                checkpoint_path=str(ckpt_dir),
                model_version=model_version,
                training_config=training_cfg,
            )

        write_checkpoint_manifest(
            model_id=model_id,
            modality="text",
            architecture=meta["architecture"],
            dataset_name=dataset_name,
            model_version=model_version,
            training_config=training_cfg,
            val_metrics=best_val_metrics,
            test_metrics=test_metrics,
            param_count=param_count,
            checkpoint_path=ckpt_dir,
        )
        record_model_status(
            model_id,
            "text",
            "Trained",
            dataset_name=dataset_name,
            model_version=model_version,
            training_config=training_cfg,
        )

        return {
            "model_id": model_id,
            "status": "Trained",
            "model_version": model_version,
            "dataset_name": dataset_name,
            "checkpoint_path": str(ckpt_dir),
            "train_time_sec": elapsed,
            "inference_time_ms": latency_ms,
            "model_size_mb": model_size_mb,
            "param_count": param_count,
            "best_val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "history": history,
        }
    except Exception as exc:
        record_model_status(
            model_id,
            "text",
            "Failed",
            dataset_name=dataset_name,
            model_version=model_version,
            training_config=training_cfg,
            error_message=str(exc),
        )
        raise


def predict_text_transformer(model_id: str, text: str) -> dict[str, Any]:
    """Run honest inference with a trained Transformer checkpoint; never fabricates predictions."""
    if model_id not in TRANSFORMER_TEXT_MODELS:
        return {"model_id": model_id, "status": "unknown_model", "message": f"Unknown text model '{model_id}'."}

    meta = TRANSFORMER_TEXT_MODELS[model_id]
    ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
    exists, _ = inspect_checkpoint_artifact(ckpt_path)
    if not exists:
        return {
            "model_id": model_id,
            "name": meta["name"],
            "status": "Not Trained",
            "checkpoint_path": str(ckpt_path),
            "message": f"Checkpoint missing for {meta['name']}. Train the model before running inference.",
        }

    classifier = build_text_classifier(model_id=model_id)
    return classifier.predict(text)


def predict_text_best(text: str, model_id: str | None = None) -> dict[str, Any]:
    """
    Primary Function 1 (Text Detection):
    Uses the best trained NLP model (by Validation Macro F1) or an explicitly requested trained text model.
    Never fabricates predictions if no trained text checkpoint exists on disk.
    """
    quality = inspect_text_quality(text)
    if not quality["valid"]:
        return {
            "status": "invalid_input",
            "message": "Enter non-empty text content for verification.",
            "quality": quality,
        }

    if model_id:
        if model_id not in ALL_TEXT_MODEL_MAP:
            return {"status": "unknown_model", "message": f"Unknown text model '{model_id}'."}
        selected_meta = ALL_TEXT_MODEL_MAP[model_id]
        selection_reason = f"Explicitly requested trained model '{selected_meta['name']}'."
    else:
        best = select_best_text_model(prefer_transformers=True)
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
                "message": (
                    "No trained NLP text model checkpoint found in backend/checkpoints/text/. "
                    "Train at least one text model via backend/training/train_text_models.py before running Text Detection."
                ),
            }
        selected_meta = best
        selection_reason = best["selection_reason"]

    chosen_id = selected_meta["id"]
    if chosen_id == "tfidf_logreg":
        from app.models.text.tfidf_baseline import predict_tfidf_baseline

        pred = predict_tfidf_baseline(quality["cleaned_text"])
    else:
        pred = predict_text_transformer(chosen_id, quality["cleaned_text"])

    if pred.get("status") != "ok":
        return {
            "status": "model_not_trained",
            "prediction": None,
            "confidence": None,
            "probabilities": None,
            "risk_level": None,
            "selected_model": selected_meta,
            "quality": quality,
            "message": pred.get("message", "Selected model checkpoint is not trained."),
        }

    return {
        "status": "ok",
        "prediction": pred["prediction"],
        "confidence": pred["confidence"],
        "probabilities": pred["probabilities"],
        "risk_level": pred.get("risk_level") or compute_risk_level(
            pred["prediction"], pred["probabilities"]["FAKE"], pred["confidence"]
        ),
        "selected_model": {
            "id": chosen_id,
            "name": pred["name"],
            "architecture": pred.get("architecture"),
            "model_version": pred.get("model_version", "v1.0.0"),
            "selection_reason": selection_reason,
            "inference_time_ms": pred.get("inference_time_ms"),
        },
        "quality": quality,
    }
