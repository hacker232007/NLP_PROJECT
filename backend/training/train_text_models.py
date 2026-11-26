"""
Train and compare all Module A text models (TF-IDF + Logistic Regression baseline
plus BERT, RoBERTa, DistilBERT, and DeBERTa-v3) using ingested SQLite text_samples.

Strict Split Discipline:
- Training split: fitting / gradient optimization only
- Validation split: early stopping, best checkpoint saving, and best text model selection (Macro F1)
- Held-out Test split: untouched until training finishes, then evaluated once per trained model

Usage:
    python backend/training/train_text_models.py --dataset-name my_text_ds --epochs 3 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import RANDOM_SEED, TEXT_MODELS  # noqa: E402
from app.database.db import get_connection, init_db  # noqa: E402
from app.models.text.text_models import select_best_text_model, train_text_transformer  # noqa: E402
from app.models.text.tfidf_baseline import train_tfidf_baseline  # noqa: E402
from app.services.model_registry import update_training_job_status  # noqa: E402


def _load_text_split_rows(dataset_name: str | None, dataset_id: str | None) -> tuple[str, list[dict]]:
    with get_connection() as conn:
        if dataset_id:
            rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM text_samples WHERE dataset_id = ?", (dataset_id,)).fetchall()
            ]
        elif dataset_name:
            rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM text_samples WHERE dataset_name = ?", (dataset_name,)).fetchall()
            ]
        else:
            rows = [dict(r) for r in conn.execute("SELECT * FROM text_samples").fetchall()]

    if not rows:
        raise RuntimeError("No text_samples found in SQLite. Upload and split a text dataset first.")

    ds_name = dataset_name or rows[0]["dataset_name"]
    if not dataset_id and not dataset_name:
        # Keep rows belonging to the most recent dataset_name if multiple datasets exist
        rows = [r for r in rows if r["dataset_name"] == ds_name]
    return ds_name, rows


def main() -> None:
    valid_ids = [m["id"] for m in TEXT_MODELS]
    parser = argparse.ArgumentParser(description="Train Module A NLP & Baseline Models")
    parser.add_argument("--dataset-id", default=None, help="Filter SQLite text_samples by dataset_id")
    parser.add_argument("--dataset-name", default=None, help="Filter SQLite text_samples by dataset_name")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--model-version", default="v1.0.0")
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--models", nargs="+", default=valid_ids)
    args = parser.parse_args()

    init_db()
    update_training_job_status(args.job_id, "running")

    try:
        ds_name, rows = _load_text_split_rows(args.dataset_name, args.dataset_id)
        train_rows = [r for r in rows if r.get("split") == "train"]
        val_rows = [r for r in rows if r.get("split") == "val"]
        test_rows = [r for r in rows if r.get("split") == "test"]

        if not train_rows or not val_rows:
            raise RuntimeError(
                f"Dataset '{ds_name}' requires non-empty train and val splits "
                f"(found train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)})."
            )

        selected_models = [m for m in args.models if m in valid_ids]
        if not selected_models:
            raise ValueError(f"No valid model IDs specified. Allowed: {valid_ids}")

        results = []
        if "tfidf_logreg" in selected_models:
            print(f"[Text Training] Training TF-IDF + Logistic Regression on '{ds_name}'...")
            res = train_tfidf_baseline(
                [r["cleaned_text"] for r in train_rows],
                [r["label"] for r in train_rows],
                dataset_name=ds_name,
                val_texts=[r["cleaned_text"] for r in val_rows],
                val_labels=[r["label"] for r in val_rows],
                test_texts=[r["cleaned_text"] for r in test_rows] if test_rows else None,
                test_labels=[r["label"] for r in test_rows] if test_rows else None,
                seed=args.seed,
                model_version=args.model_version,
            )
            results.append(res)
            val_f1 = (res.get("best_val_metrics") or {}).get("f1_macro")
            test_f1 = (res.get("test_metrics") or {}).get("f1_macro")
            print(f"  -> TF-IDF + LogReg complete | Val Macro F1={val_f1} | Test Macro F1={test_f1}")

        for mid in selected_models:
            if mid == "tfidf_logreg":
                continue
            print(f"[Text Training] Fine-tuning Transformer '{mid}' on '{ds_name}'...")
            out = train_text_transformer(
                model_id=mid,
                train_records=train_rows,
                val_records=val_rows,
                test_records=test_rows if test_rows else None,
                dataset_name=ds_name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                max_length=args.max_length,
                warmup_ratio=args.warmup_ratio,
                weight_decay=args.weight_decay,
                early_stopping_patience=args.patience,
                fp16=not args.no_fp16,
                seed=args.seed,
                model_version=args.model_version,
            )
            results.append(out)
            val_f1 = (out.get("best_val_metrics") or {}).get("f1_macro")
            test_f1 = (out.get("test_metrics") or {}).get("f1_macro")
            print(f"  -> {mid} complete | Val Macro F1={val_f1} | Test Macro F1={test_f1}")

        best = select_best_text_model(prefer_transformers=True)
        update_training_job_status(
            args.job_id,
            "completed",
            checkpoint_path=best.get("checkpoint_path") if best else None,
        )
        print("Best Selected Text Model (by Validation Macro F1):", json.dumps(best, indent=2, default=str))
    except Exception as exc:
        update_training_job_status(args.job_id, "failed", error_message=str(exc))
        raise


if __name__ == "__main__":
    main()
