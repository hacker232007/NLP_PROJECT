"""
Traditional Machine Learning Baseline: TF-IDF + Logistic Regression for TruthLens AI.

Provides genuine scikit-learn training, joblib checkpoint persistence,
validation + held-out test evaluation, inference latency tracking,
and versioned checkpoint manifests.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from app.config import BINARY_LABEL_TO_ID, CHECKPOINTS_DIR, ID_TO_BINARY_LABEL, RANDOM_SEED, TEXT_MODELS
from app.services.checkpoint_manager import inspect_checkpoint_artifact, read_checkpoint_manifest, write_checkpoint_manifest
from app.services.model_registry import record_model_status, save_evaluation_record

BASELINE_META = next(m for m in TEXT_MODELS if m["id"] == "tfidf_logreg")


class TfidfLogRegBaseline:
    """Scikit-learn TF-IDF + Logistic Regression binary text classifier."""

    def __init__(
        self,
        max_features: int = 25000,
        ngram_range: tuple[int, int] = (1, 2),
        c_reg: float = 1.0,
        random_seed: int = RANDOM_SEED,
    ) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.c_reg = c_reg
        self.random_seed = random_seed
        self.pipeline = None
        self.manifest: dict[str, Any] | None = None

    def fit(self, texts: list[str], labels: list[str | int]) -> "TfidfLogRegBaseline":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        y = [BINARY_LABEL_TO_ID[str(lbl).upper()] if isinstance(lbl, str) else int(lbl) for lbl in labels]
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=self.max_features,
                        ngram_range=self.ngram_range,
                        sublinear_tf=True,
                        stop_words="english",
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=self.c_reg,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=self.random_seed,
                    ),
                ),
            ]
        )
        self.pipeline.fit(texts, y)
        return self

    def save(self, checkpoint_path: str | Path | None = None) -> Path:
        import joblib

        target = Path(checkpoint_path) if checkpoint_path else CHECKPOINTS_DIR / BASELINE_META["checkpoint_file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, target)
        return target

    def load(self, checkpoint_path: str | Path | None = None) -> None:
        import joblib

        target = Path(checkpoint_path) if checkpoint_path else CHECKPOINTS_DIR / BASELINE_META["checkpoint_file"]
        if not target.is_file() or target.stat().st_size == 0:
            raise FileNotFoundError(f"TF-IDF + Logistic Regression checkpoint missing at '{target}'.")
        self.pipeline = joblib.load(target)
        self.manifest = read_checkpoint_manifest("tfidf_logreg", "text")

    def predict(self, text: str) -> dict[str, Any]:
        if self.pipeline is None:
            self.load()
        t0 = time.perf_counter()
        probs = self.pipeline.predict_proba([text])[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        p_real, p_fake = float(probs[0]), float(probs[1])
        pred_label = ID_TO_BINARY_LABEL[int(p_fake >= p_real)]
        return {
            "model_id": "tfidf_logreg",
            "name": BASELINE_META["name"],
            "architecture": BASELINE_META["architecture"],
            "model_version": (self.manifest or {}).get("model_version", "v1.0.0"),
            "status": "ok",
            "prediction": pred_label,
            "confidence": round(max(p_real, p_fake), 4),
            "probabilities": {"REAL": round(p_real, 4), "FAKE": round(p_fake, 4)},
            "inference_time_ms": round(latency_ms, 2),
        }


def train_tfidf_baseline(
    texts: list[str],
    labels: list[str | int],
    dataset_name: str,
    *,
    val_texts: list[str] | None = None,
    val_labels: list[str | int] | None = None,
    test_texts: list[str] | None = None,
    test_labels: list[str | int] | None = None,
    max_features: int = 25000,
    ngram_range: tuple[int, int] = (1, 2),
    c_reg: float = 1.0,
    seed: int = RANDOM_SEED,
    model_version: str = "v1.0.0",
) -> dict[str, Any]:
    """Train TF-IDF + Logistic Regression baseline, evaluate val/test cleanly, and write manifest."""
    training_cfg = {
        "model_id": "tfidf_logreg",
        "max_features": max_features,
        "ngram_range": list(ngram_range),
        "c_reg": c_reg,
        "seed": seed,
        "model_version": model_version,
    }
    record_model_status(
        "tfidf_logreg",
        "text",
        "Training",
        dataset_name=dataset_name,
        model_version=model_version,
        training_config=training_cfg,
    )
    t0 = time.perf_counter()
    try:
        import numpy as np
        from app.evaluation.metrics import evaluate_binary_predictions, measure_inference_latency

        model = TfidfLogRegBaseline(
            max_features=max_features,
            ngram_range=ngram_range,
            c_reg=c_reg,
            random_seed=seed,
        ).fit(texts, labels)
        ckpt_path = model.save()
        elapsed = round(time.perf_counter() - t0, 3)
        _, model_size_mb = inspect_checkpoint_artifact(ckpt_path)

        latency_samples = (test_texts or val_texts or texts)[:16]
        latency_ms = measure_inference_latency(lambda txt: model.predict(txt), latency_samples)

        val_metrics = None
        if val_texts and val_labels:
            y_val = np.array([BINARY_LABEL_TO_ID[str(l).upper()] if isinstance(l, str) else int(l) for l in val_labels])
            p_val = model.pipeline.predict_proba(val_texts)[:, 1]
            val_metrics = evaluate_binary_predictions(y_val, p_val)
            save_evaluation_record(
                model_id="tfidf_logreg",
                modality="text",
                dataset_name=dataset_name,
                split="val",
                metrics=val_metrics,
                train_time_sec=elapsed,
                inference_time_ms=latency_ms,
                model_size_mb=model_size_mb,
                checkpoint_path=str(ckpt_path),
                model_version=model_version,
                training_config=training_cfg,
            )

        test_metrics = None
        if test_texts and test_labels:
            y_test = np.array([BINARY_LABEL_TO_ID[str(l).upper()] if isinstance(l, str) else int(l) for l in test_labels])
            p_test = model.pipeline.predict_proba(test_texts)[:, 1]
            test_metrics = evaluate_binary_predictions(y_test, p_test)
            save_evaluation_record(
                model_id="tfidf_logreg",
                modality="text",
                dataset_name=dataset_name,
                split="test",
                metrics=test_metrics,
                train_time_sec=elapsed,
                inference_time_ms=latency_ms,
                model_size_mb=model_size_mb,
                checkpoint_path=str(ckpt_path),
                model_version=model_version,
                training_config=training_cfg,
            )

        write_checkpoint_manifest(
            model_id="tfidf_logreg",
            modality="text",
            architecture=BASELINE_META["architecture"],
            dataset_name=dataset_name,
            model_version=model_version,
            training_config=training_cfg,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            checkpoint_path=ckpt_path,
        )
        record_model_status(
            "tfidf_logreg",
            "text",
            "Trained",
            dataset_name=dataset_name,
            model_version=model_version,
            training_config=training_cfg,
        )
        return {
            "model_id": "tfidf_logreg",
            "status": "Trained",
            "model_version": model_version,
            "dataset_name": dataset_name,
            "checkpoint_path": str(ckpt_path),
            "train_time_sec": elapsed,
            "inference_time_ms": latency_ms,
            "model_size_mb": model_size_mb,
            "best_val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
    except Exception as exc:
        record_model_status(
            "tfidf_logreg",
            "text",
            "Failed",
            dataset_name=dataset_name,
            model_version=model_version,
            training_config=training_cfg,
            error_message=str(exc),
        )
        raise


def predict_tfidf_baseline(text: str) -> dict[str, Any]:
    ckpt_path = CHECKPOINTS_DIR / BASELINE_META["checkpoint_file"]
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        return {
            "model_id": "tfidf_logreg",
            "name": BASELINE_META["name"],
            "status": "Not Trained",
            "checkpoint_path": str(ckpt_path),
            "message": "Trained TF-IDF + Logistic Regression artifact missing.",
        }
    baseline = TfidfLogRegBaseline()
    return baseline.predict(text)
