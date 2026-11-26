"""
Train and compare all 4 Module B CNN image models ONLY:
1. XceptionNet (299px)
2. EfficientNet-B0 (224px)
3. ResNet-50 (224px)
4. DenseNet-121 (224px)
(No Vision Transformers / ViT backbones permitted.)

Strict Split Discipline:
- Training split: training augmentations + optimization only
- Validation split: deterministic eval transforms + early stopping + best checkpoint selection (Macro F1)
- Held-out Test split: untouched until training finishes, evaluated once per trained CNN

Usage:
    python backend/training/train_image_cnns.py --epochs 8 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import sys
import random
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import IMAGE_MODELS, RANDOM_SEED  # noqa: E402
from app.database.db import get_connection, init_db  # noqa: E402
from app.datasets.loader import ImageDeepfakeDataset  # noqa: E402
from app.models.image.image_models import select_best_cnn_model, train_image_model  # noqa: E402
from app.preprocessing.image_transforms import (  # noqa: E402
    detect_and_crop_face,
    get_eval_transforms,
    get_train_transforms,
)
from app.services.model_registry import update_training_job_status  # noqa: E402


def _load_image_split_rows(dataset_name: str | None, dataset_id: str | None) -> tuple[str, list[dict]]:
    with get_connection() as conn:
        if dataset_id:
            rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM image_samples WHERE dataset_id = ?", (dataset_id,)).fetchall()
            ]
        elif dataset_name:
            rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM image_samples WHERE dataset_name = ?", (dataset_name,)).fetchall()
            ]
        else:
            rows = [dict(r) for r in conn.execute("SELECT * FROM image_samples").fetchall()]

    if not rows:
        raise RuntimeError("No image_samples found in SQLite. Upload and split REAL/FAKE images first.")

    ds_name = dataset_name or rows[0]["dataset_name"]
    if not dataset_id and not dataset_name:
        rows = [r for r in rows if r["dataset_name"] == ds_name]
    return ds_name, rows


def main() -> None:
    valid_ids = [m["id"] for m in IMAGE_MODELS]
    parser = argparse.ArgumentParser(description="Train Module B CNN Image Deepfake Models (CNN Only)")
    parser.add_argument("--dataset-id", default=None, help="Filter SQLite image_samples by dataset_id")
    parser.add_argument("--dataset-name", default=None, help="Filter SQLite image_samples by dataset_name")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--model-version", default="v1.0.0")
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-face-crop", action="store_true")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--models", nargs="+", default=valid_ids)
    args = parser.parse_args()

    init_db()
    update_training_job_status(args.job_id, "running")

    try:
        ds_name, rows = _load_image_split_rows(args.dataset_name, args.dataset_id)
        train_rows = [r for r in rows if r.get("split") == "train"]
        val_rows = [r for r in rows if r.get("split") == "val"]
        test_rows = [r for r in rows if r.get("split") == "test"]

                # Balanced training subset: 5,000 REAL + 5,000 FAKE
        real_rows = [
            r for r in train_rows
            if str(r.get("label", "")).upper() == "REAL"
        ]
        fake_rows = [
            r for r in train_rows
            if str(r.get("label", "")).upper() == "FAKE"
        ]

        if len(real_rows) < 5000 or len(fake_rows) < 5000:
            raise RuntimeError(
                f"Not enough images: REAL={len(real_rows)}, FAKE={len(fake_rows)}"
            )

        rng = random.Random(args.seed)

        train_rows = (
            rng.sample(real_rows, 5000)
            + rng.sample(fake_rows, 5000)
        )
        rng.shuffle(train_rows)

        print("[Balanced Training Subset]")
        print("REAL: 5000")
        print("FAKE: 5000")
        print("TOTAL:", len(train_rows))

        if not train_rows or not val_rows:
            raise RuntimeError(
                f"Dataset '{ds_name}' requires non-empty train and val splits "
                f"(found train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)})."
            )

        meta_map = {m["id"]: m for m in IMAGE_MODELS}
        selected_models = [m for m in args.models if m in meta_map]
        if not selected_models:
            raise ValueError(f"Unsupported CNN model list. Allowed CNNs only: {valid_ids}")

        use_face_crop = not args.no_face_crop
        face_crop_fn = (lambda img: detect_and_crop_face(img)[0]) if use_face_crop else None

        for mid in selected_models:
            size = meta_map[mid]["input_size"]
            train_ds = ImageDeepfakeDataset(train_rows, transform=get_train_transforms(size), face_crop_fn=face_crop_fn)
            val_ds = ImageDeepfakeDataset(val_rows, transform=get_eval_transforms(size), face_crop_fn=face_crop_fn)
            test_ds = (
                ImageDeepfakeDataset(test_rows, transform=get_eval_transforms(size), face_crop_fn=face_crop_fn)
                if test_rows
                else None
            )

            print(f"[Image CNN Training] Training '{meta_map[mid]['name']}' ({size}px) on '{ds_name}'...")
            res = train_image_model(
                model_id=mid,
                train_dataset=train_ds,
                val_dataset=val_ds,
                test_dataset=test_ds,
                dataset_name=ds_name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                use_class_weights=not args.no_class_weights,
                fp16=not args.no_fp16,
                seed=args.seed,
                model_version=args.model_version,
                num_workers=args.num_workers,
                training_config={"use_face_crop": use_face_crop},
            )
            test_f1 = (res.get("test_metrics") or {}).get("f1_macro")
            print(f"  -> {mid} complete | Val Macro F1={res['best_val_f1']} | Test Macro F1={test_f1}")

        best = select_best_cnn_model()
        update_training_job_status(
            args.job_id,
            "completed",
            checkpoint_path=best.get("checkpoint_path") if best else None,
        )
        print("Best Selected CNN Model (by Validation Macro F1):", json.dumps(best, indent=2, default=str))
    except Exception as exc:
        update_training_job_status(args.job_id, "failed", error_message=str(exc))
        raise


if __name__ == "__main__":
    main()
