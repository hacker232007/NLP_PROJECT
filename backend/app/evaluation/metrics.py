"""
Comprehensive Evaluation Metrics Module for TruthLens AI.

Computes:
- Accuracy, Macro & Weighted Precision, Recall, F1-score, Per-class REAL/FAKE F1
- Confusion matrix
- ROC-AUC & PR-AUC (with curve coordinates for dashboard plotting)
- Expected Calibration Error (ECE)
- Selective Prediction metrics (coverage, abstention rate, covered-sample accuracy)
  explicitly separating UNCERTAIN abstentions from REAL/FAKE correctness
- Inference latency benchmarking helper (ms per sample)
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def expected_calibration_error(y_true: np.ndarray, y_prob_pos: np.ndarray, n_bins: int = 10) -> float:
    """Compute ECE across confidence bins."""
    confidences = np.maximum(y_prob_pos, 1.0 - y_prob_pos)
    preds = (y_prob_pos >= 0.5).astype(int)
    accuracies = (preds == y_true).astype(float)

    bin_boundaries = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences >= low) & (confidences <= high if i == n_bins - 1 else confidences < high)
        prop = float(np.mean(in_bin))
        if prop > 0:
            acc_bin = float(np.mean(accuracies[in_bin]))
            conf_bin = float(np.mean(confidences[in_bin]))
            ece += abs(acc_bin - conf_bin) * prop
    return round(float(ece), 5)


def compute_selective_prediction_metrics(
    y_true: np.ndarray,
    y_prob_pos: np.ndarray,
    threshold: float = 0.62,
) -> dict[str, Any]:
    """Evaluate 3-class REAL / FAKE / UNCERTAIN abstention behavior without inflating accuracy."""
    confidences = np.maximum(y_prob_pos, 1.0 - y_prob_pos)
    preds = (y_prob_pos >= 0.5).astype(int)
    covered_mask = confidences >= threshold

    total = len(y_true)
    covered_count = int(np.sum(covered_mask))
    abstained_count = total - covered_count

    coverage = round(covered_count / total, 4) if total > 0 else 0.0
    abstention_rate = round(abstained_count / total, 4) if total > 0 else 0.0
    covered_accuracy = (
        round(float(np.mean(preds[covered_mask] == y_true[covered_mask])), 4) if covered_count > 0 else None
    )

    threshold_sweep = []
    for t in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        mask = confidences >= t
        cov = round(float(np.mean(mask)), 4) if total > 0 else 0.0
        acc = round(float(np.mean(preds[mask] == y_true[mask])), 4) if np.sum(mask) > 0 else None
        threshold_sweep.append({"threshold": t, "coverage": cov, "covered_accuracy": acc})

    return {
        "threshold": threshold,
        "coverage": coverage,
        "abstention_rate": abstention_rate,
        "covered_samples": covered_count,
        "abstained_samples": abstained_count,
        "covered_accuracy": covered_accuracy,
        "threshold_sweep": threshold_sweep,
    }


def measure_inference_latency(
    predict_one_fn: Callable[[Any], Any],
    samples: Sequence[Any],
    *,
    warmup: int = 2,
    max_samples: int = 32,
) -> float | None:
    """Measure mean per-sample inference time in milliseconds without affecting model weights."""
    subset = list(samples)[:max_samples]
    if not subset:
        return None
    for item in subset[: min(warmup, len(subset))]:
        predict_one_fn(item)

    t0 = time.perf_counter()
    for item in subset:
        predict_one_fn(item)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / len(subset), 3)


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob_pos: np.ndarray,
    abstention_threshold: float = 0.62,
) -> dict[str, Any]:
    """Compute complete classification, ROC/PR curve, calibration, and selective metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob_pos = np.asarray(y_prob_pos, dtype=float)
    y_pred = (y_prob_pos >= 0.5).astype(int)

    acc = float(accuracy_score(y_true, y_pred)) if len(y_true) > 0 else 0.0
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        output_dict=True,
        zero_division=0,
    )

    has_both_classes = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_prob_pos)) if has_both_classes else None
    pr_auc = float(average_precision_score(y_true, y_prob_pos)) if has_both_classes else None

    roc_points = []
    pr_points = []
    if has_both_classes:
        fpr, tpr, _ = roc_curve(y_true, y_prob_pos)
        step_r = max(1, len(fpr) // 30)
        roc_points = [{"fpr": round(float(x), 4), "tpr": round(float(y), 4)} for x, y in zip(fpr[::step_r], tpr[::step_r])]

        prec, rec, _ = precision_recall_curve(y_true, y_prob_pos)
        step_p = max(1, len(prec) // 30)
        pr_points = [{"recall": round(float(r), 4), "precision": round(float(p), 4)} for r, p in zip(rec[::step_p], prec[::step_p])]

    selective = compute_selective_prediction_metrics(y_true, y_prob_pos, threshold=abstention_threshold)

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(p_weighted), 4),
        "recall_weighted": round(float(r_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "ece": expected_calibration_error(y_true, y_prob_pos),
        "confusion_matrix": cm,
        "per_class": report,
        "roc_curve": roc_points,
        "pr_curve": pr_points,
        "selective_prediction": selective,
    }
