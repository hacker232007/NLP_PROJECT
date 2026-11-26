"""
CNN-Only Image Deepfake Detection Models for TruthLens AI (Module B).

Implements the 4 required CNN architectures strictly (NO ViT / Vision Transformers):
1. XceptionNetClassifier (xception)
2. EfficientNetB0Classifier (efficientnet_b0)
3. ResNet50Classifier (resnet50)
4. DenseNet121Classifier (densenet121)

Supports:
- Modular CNN backbones with classification heads and feature extraction for fusion
- Class-imbalance weighted CrossEntropyLoss computed strictly from train split counts
- CosineAnnealingLR scheduler + gradient clipping + optional CUDA AMP mixed precision
- Early stopping & best checkpoint saving strictly on VALIDATION Macro F1
- Untouched held-out TEST split evaluation performed once after training completes
- Versioned checkpoint manifests, latency measurement, and best-CNN selection
Never returns fabricated predictions when checkpoints are missing.
"""

from __future__ import annotations
from tqdm.auto import tqdm

import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from app.config import (
    CHECKPOINTS_DIR,
    DEFAULT_ABSTENTION_THRESHOLD,
    ID_TO_BINARY_LABEL,
    IMAGE_MODELS,
    RANDOM_SEED,
    get_device,
)
from app.preprocessing.image_transforms import detect_and_crop_face, get_eval_transforms
from app.services.checkpoint_manager import inspect_checkpoint_artifact, read_checkpoint_manifest, write_checkpoint_manifest
from app.services.model_registry import (
    get_image_models_registry,
    record_model_status,
    save_evaluation_record,
)

IMAGE_MODEL_MAP = {m["id"]: m for m in IMAGE_MODELS}
TIMM_CNN_BACKBONES = {
    "xception": "xception",
    "efficientnet_b0": "efficientnet_b0",
    "resnet50": "resnet50",
    "densenet121": "densenet121",
}


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_image_risk_level(prediction: str, p_fake: float, confidence: float) -> str:
    if prediction == "FAKE":
        return "High" if p_fake >= 0.75 else "Moderate"
    if confidence < 0.65:
        return "Moderate"
    return "Low"


class CNNManipulationClassifier(nn.Module):
    """Modular CNN classifier base for XceptionNet, EfficientNet-B0, ResNet-50, and DenseNet-121."""

    DEFAULT_MODEL_ID: str | None = None

    def __init__(
        self,
        model_id: str | None = None,
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        resolved_id = model_id or self.DEFAULT_MODEL_ID
        if not resolved_id or resolved_id not in TIMM_CNN_BACKBONES:
            raise ValueError(
                f"Unsupported CNN image model_id: {resolved_id}. "
                "Only CNN backbones (xception, efficientnet_b0, resnet50, densenet121) are permitted; ViT is prohibited."
            )
        self.model_id = resolved_id
        self.backbone = timm.create_model(
            TIMM_CNN_BACKBONES[resolved_id],
            pretrained=pretrained,
            num_classes=0,
        )
        feature_dim = self.backbone.num_features
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode(pixel_values)
        logits = self.classifier(self.dropout(features))
        return logits, features


class XceptionNetClassifier(CNNManipulationClassifier):
    DEFAULT_MODEL_ID = "xception"


class EfficientNetB0Classifier(CNNManipulationClassifier):
    DEFAULT_MODEL_ID = "efficientnet_b0"


class ResNet50Classifier(CNNManipulationClassifier):
    DEFAULT_MODEL_ID = "resnet50"


class DenseNet121Classifier(CNNManipulationClassifier):
    DEFAULT_MODEL_ID = "densenet121"


CNN_CLASS_REGISTRY: dict[str, type[CNNManipulationClassifier]] = {
    "xception": XceptionNetClassifier,
    "efficientnet_b0": EfficientNetB0Classifier,
    "resnet50": ResNet50Classifier,
    "densenet121": DenseNet121Classifier,
}

# Backward-compatible alias referenced by older modules/xai
VisionManipulationClassifier = CNNManipulationClassifier


def build_cnn_classifier(
    model_id: str,
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0.25,
) -> CNNManipulationClassifier:
    cls = CNN_CLASS_REGISTRY.get(model_id)
    if not cls:
        raise ValueError(f"Unsupported CNN image model_id: {model_id}")
    return cls(model_id=model_id, num_classes=num_classes, pretrained=pretrained, dropout=dropout)


def select_best_cnn_model() -> dict[str, Any] | None:
    """Select the best trained CNN model using VALIDATION Macro F1."""
    registry = get_image_models_registry()
    return registry.get("best_image_model")


def _compute_train_class_weights(train_dataset: Any, device: str) -> torch.Tensor | None:
    """Compute inverse-frequency class weights strictly from the training split."""
    samples = getattr(train_dataset, "samples", None)
    if not samples:
        return None
    counts = Counter(0 if str(s.get("label")).upper() == "REAL" else 1 for s in samples)
    if counts.get(0, 0) == 0 or counts.get(1, 0) == 0:
        return None
    total = counts[0] + counts[1]
    w0 = total / (2.0 * counts[0])
    w1 = total / (2.0 * counts[1])
    return torch.tensor([w0, w1], dtype=torch.float32, device=device)


def _evaluate_cnn_loader(
    model: CNNManipulationClassifier,
    loader: DataLoader,
    device: str,
    criterion: nn.Module | None = None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    model.eval()
    probs_list: list[float] = []
    labels_list: list[int] = []
    loss_sum = 0.0
    total = 0
    with torch.no_grad():
        for batch in loader:
            pixels = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            logits, _ = model(pixels)
            if criterion is not None:
                loss_sum += float(criterion(logits, labels).item()) * labels.size(0)
            total += labels.size(0)
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs_list.extend(probs.tolist())
            labels_list.extend(labels.cpu().numpy().tolist())
    avg_loss = (loss_sum / total) if (criterion is not None and total > 0) else None
    return np.array(labels_list, dtype=int), np.array(probs_list, dtype=float), avg_loss


def train_image_model(
    model_id: str,
    train_dataset: Any,
    val_dataset: Any,
    dataset_name: str = "image_dataset",
    *,
    test_dataset: Any | None = None,
    epochs: int = 8,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 2,
    use_class_weights: bool = True,
    fp16: bool = True,
    seed: int = RANDOM_SEED,
    model_version: str = "v1.0.0",
    num_workers: int = 0,
    training_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Fine-tune a CNN deepfake detector with:
    - Reproducible seeds & class-weighted CrossEntropyLoss
    - CosineAnnealingLR scheduler + gradient clipping + optional CUDA AMP
    - Early stopping & best checkpoint saving strictly on VALIDATION Macro F1
    - Separate untouched TEST evaluation run once after training completes
    """
    if model_id not in IMAGE_MODEL_MAP:
        raise ValueError(f"Unknown CNN image model_id: {model_id}")

    from app.evaluation.metrics import evaluate_binary_predictions, measure_inference_latency

    _seed_everything(seed)
    meta = IMAGE_MODEL_MAP[model_id]
    device = get_device()
    use_amp = bool(fp16 and device == "cuda")
    ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = {
        "model_id": model_id,
        "backbone_id": meta["backbone_id"],
        "input_size": meta["input_size"],
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "patience": patience,
        "use_class_weights": use_class_weights,
        "fp16": use_amp,
        "seed": seed,
        "model_version": model_version,
        **(training_config or {}),
    }

    record_model_status(
        model_id,
        "image",
        "Training",
        dataset_name=dataset_name,
        model_version=model_version,
        training_config=cfg,
    )
    start_time = time.perf_counter()

    try:
        model = build_cnn_classifier(model_id=model_id, pretrained=True).to(device)
        param_count = sum(p.numel() for p in model.parameters())

        class_weights = _compute_train_class_weights(train_dataset, device) if use_class_weights else None
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        best_val_f1 = -1.0
        best_val_metrics: dict[str, Any] = {}
        epochs_no_improve = 0
        history: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss_sum = 0.0
            for batch in tqdm(train_loader,desc=f"Epoch {epoch}/{epochs}",unit="batch",dynamic_ncols=True,):
                optimizer.zero_grad(set_to_none=True)
                pixels = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits, _ = model(pixels)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                train_loss_sum += float(loss.item()) * labels.size(0)

            scheduler.step()
            train_loss = train_loss_sum / max(len(train_dataset), 1)

            y_val, p_val, val_loss = _evaluate_cnn_loader(model, val_loader, device, criterion=criterion)
            val_metrics = evaluate_binary_predictions(y_val, p_val)
            val_f1 = float(val_metrics.get("f1_macro") or 0.0)
            print(f"\nEpoch {epoch}/{epochs} | "f"Train Loss: {train_loss:.4f} | "f"Val Loss: {float(val_loss or 0.0):.4f} | "f"Val Macro F1: {val_f1:.4f}",flush=True)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 5),
                    "val_loss": round(float(val_loss or 0.0), 5),
                    "val_f1_macro": val_f1,
                    "val_accuracy": val_metrics["accuracy"],
                    "lr": float(scheduler.get_last_lr()[0]),
                }
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_metrics = val_metrics
                epochs_no_improve = 0
                torch.save(
                    {
                        "model_id": model_id,
                        "model_version": model_version,
                        "input_size": meta["input_size"],
                        "state_dict": model.state_dict(),
                        "history": history,
                        "best_val_f1": best_val_f1,
                        "training_config": cfg,
                    },
                    ckpt_path,
                )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

        elapsed = round(time.perf_counter() - start_time, 3)
        _, model_size_mb = inspect_checkpoint_artifact(ckpt_path)

        # Reload best validation checkpoint for latency benchmarking and optional held-out test eval
        best_ckpt = torch.load(ckpt_path, map_location=device)
        best_model = build_cnn_classifier(model_id=model_id, pretrained=False).to(device)
        best_model.load_state_dict(best_ckpt["state_dict"])
        best_model.eval()

        eval_ds = test_dataset if test_dataset is not None and len(test_dataset) > 0 else val_dataset
        sample_tensors = [eval_ds[i]["pixel_values"].unsqueeze(0).to(device) for i in range(min(16, len(eval_ds)))]

        def _infer_one(t: torch.Tensor) -> None:
            with torch.no_grad():
                best_model(t)

        latency_ms = measure_inference_latency(_infer_one, sample_tensors)

        test_metrics: dict[str, Any] | None = None
        if test_dataset is not None and len(test_dataset) > 0:
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            y_test, p_test, _ = _evaluate_cnn_loader(best_model, test_loader, device)
            test_metrics = evaluate_binary_predictions(y_test, p_test)

        if best_val_metrics:
            save_evaluation_record(
                model_id=model_id,
                modality="image",
                dataset_name=dataset_name,
                split="val",
                metrics=best_val_metrics,
                train_time_sec=elapsed,
                inference_time_ms=latency_ms,
                model_size_mb=model_size_mb,
                param_count=param_count,
                history=history,
                checkpoint_path=str(ckpt_path),
                model_version=model_version,
                training_config=cfg,
            )

        if test_metrics is not None:
            save_evaluation_record(
                model_id=model_id,
                modality="image",
                dataset_name=dataset_name,
                split="test",
                metrics=test_metrics,
                train_time_sec=elapsed,
                inference_time_ms=latency_ms,
                model_size_mb=model_size_mb,
                param_count=param_count,
                history=history,
                checkpoint_path=str(ckpt_path),
                model_version=model_version,
                training_config=cfg,
            )

        write_checkpoint_manifest(
            model_id=model_id,
            modality="image",
            architecture=meta["family"],
            dataset_name=dataset_name,
            model_version=model_version,
            training_config=cfg,
            val_metrics=best_val_metrics,
            test_metrics=test_metrics,
            param_count=param_count,
            checkpoint_path=ckpt_path,
        )
        record_model_status(
            model_id,
            "image",
            "Trained",
            dataset_name=dataset_name,
            model_version=model_version,
            training_config=cfg,
        )

        return {
            "model_id": model_id,
            "status": "Trained",
            "model_version": model_version,
            "checkpoint_path": str(ckpt_path),
            "best_val_f1": best_val_f1,
            "best_val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "train_time_sec": elapsed,
            "inference_time_ms": latency_ms,
            "model_size_mb": model_size_mb,
            "param_count": param_count,
            "history": history,
        }
    except Exception as exc:
        record_model_status(
            model_id,
            "image",
            "Failed",
            dataset_name=dataset_name,
            model_version=model_version,
            training_config=cfg,
            error_message=str(exc),
        )
        raise


def extract_image_embedding(model_id: str, image_path: str | Path, use_face_crop: bool = True) -> np.ndarray:
    """Extract pooled CNN backbone feature vector for multimodal Early Fusion."""
    meta = IMAGE_MODEL_MAP[model_id]
    ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        raise FileNotFoundError(f"Checkpoint missing for CNN '{meta['name']}'.")

    device = get_device()
    checkpoint = torch.load(ckpt_path, map_location=device)
    model = build_cnn_classifier(model_id=model_id, pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    transform = get_eval_transforms(meta["input_size"])
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if use_face_crop:
            rgb, _ = detect_and_crop_face(rgb)
        tensor = transform(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        feats = model.encode(tensor).squeeze(0).cpu().numpy()
    return feats


def predict_image_single(
    model_id: str,
    image_path: str | Path,
    use_face_crop: bool = True,
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
) -> dict[str, Any]:
    """Run single-CNN image deepfake detection using a verified fine-tuned checkpoint."""
    if model_id not in IMAGE_MODEL_MAP:
        return {"model_id": model_id, "status": "unknown_model", "error": f"Unknown CNN model '{model_id}'."}

    meta = IMAGE_MODEL_MAP[model_id]
    ckpt_path = CHECKPOINTS_DIR / meta["checkpoint_file"]
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        return {
            "model_id": model_id,
            "name": meta["name"],
            "family": meta["family"],
            "status": "model_not_trained",
            "checkpoint_path": str(ckpt_path),
            "message": f"Checkpoint missing for {meta['name']}. Train via backend/training/train_image_cnns.py first.",
        }

    device = get_device()
    checkpoint = torch.load(ckpt_path, map_location=device)
    manifest = read_checkpoint_manifest(model_id, "image")
    model = build_cnn_classifier(model_id=model_id, pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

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

    latency_ms = (time.perf_counter() - t0) * 1000.0
    p_real, p_fake = float(probs[0]), float(probs[1])
    confidence = max(p_real, p_fake)
    binary_class = ID_TO_BINARY_LABEL[int(p_fake >= p_real)]

    return {
        "model_id": model_id,
        "name": meta["name"],
        "family": meta["family"],
        "model_version": (manifest or {}).get("model_version") or checkpoint.get("model_version", "v1.0.0"),
        "status": "ok",
        "prediction": binary_class,
        "raw_binary_prediction": binary_class,
        "abstain_recommended": confidence < abstention_threshold,
        "confidence": round(confidence, 4),
        "probabilities": {"REAL": round(p_real, 4), "FAKE": round(p_fake, 4)},
        "risk_level": _compute_image_risk_level(binary_class, p_fake, confidence),
        "inference_time_ms": round(latency_ms, 2),
    }


def predict_image_best(
    image_path: str | Path,
    use_face_crop: bool = True,
    model_id: str | None = None,
) -> dict[str, Any]:
    """
    Primary Function 2 (Image Detection):
    Selects the best trained CNN model (by Validation Macro F1) and classifies the image as REAL or FAKE.
    Also evaluates any other trained CNN checkpoints for comparison without fabricating missing models.
    """
    best_meta = IMAGE_MODEL_MAP.get(model_id) if model_id else select_best_cnn_model()
    per_model = [
        predict_image_single(m["id"], image_path, use_face_crop=use_face_crop)
        for m in IMAGE_MODELS
    ]

    if not best_meta:
        return {
            "status": "model_not_trained",
            "final_prediction": None,
            "confidence": None,
            "probabilities": None,
            "risk_level": None,
            "selected_model": None,
            "model_predictions": per_model,
            "consensus_note": (
                "No trained CNN deepfake checkpoints found in backend/checkpoints/image/. "
                "Train XceptionNet, EfficientNet-B0, ResNet-50, or DenseNet-121 first."
            ),
        }

    chosen_pred = next((p for p in per_model if p["model_id"] == best_meta["id"]), None)
    if not chosen_pred or chosen_pred.get("status") != "ok":
        return {
            "status": "model_not_trained",
            "final_prediction": None,
            "confidence": None,
            "probabilities": None,
            "risk_level": None,
            "selected_model": best_meta,
            "model_predictions": per_model,
            "consensus_note": f"Checkpoint unavailable for selected CNN model {best_meta['name']}.",
        }

    ready_preds = [p for p in per_model if p.get("status") == "ok"]
    spread = float(np.std([p["probabilities"]["FAKE"] for p in ready_preds])) if len(ready_preds) > 1 else 0.0
    disagreement = len({p["prediction"] for p in ready_preds}) > 1

    return {
        "status": "ok",
        "final_prediction": chosen_pred["prediction"],
        "confidence": chosen_pred["confidence"],
        "probabilities": chosen_pred["probabilities"],
        "risk_level": chosen_pred["risk_level"],
        "selected_model": {
            "id": best_meta["id"],
            "name": best_meta["name"],
            "family": best_meta.get("family"),
            "model_version": chosen_pred.get("model_version", "v1.0.0"),
            "selection_reason": best_meta.get("selection_reason") or f"Selected trained CNN '{best_meta['name']}'.",
            "inference_time_ms": chosen_pred.get("inference_time_ms"),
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


def predict_all_image_models(
    image_path: str | Path,
    use_face_crop: bool = True,
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
) -> dict[str, Any]:
    """Backward-compatible wrapper preserving multi-CNN consensus plus best-CNN verdict."""
    result = predict_image_best(image_path, use_face_crop=use_face_crop)
    if result.get("status") != "ok":
        return {**result, "final_prediction": "UNCERTAIN"}
    return result
