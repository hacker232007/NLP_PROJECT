"""
Train Module C Multimodal Fusion models (Late Fusion Logistic Meta-Classifier & Early Fusion Joint MLP)
from paired (text, image_path, label) CSV manifests using the selected best NLP and CNN models.

Usage:
    python backend/training/train_fusion.py --paired-csv data/paired_multimodal.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import BINARY_LABEL_TO_ID, CHECKPOINTS_DIR, RANDOM_SEED  # noqa: E402
from app.models.fusion.multimodal_fusion import EARLY_FUSION_CKPT, LATE_FUSION_CKPT  # noqa: E402
from app.models.image.image_models import extract_image_embedding, predict_image_best, select_best_cnn_model  # noqa: E402
from app.models.text.text_models import TransformerTextClassifier, predict_text_best, select_best_text_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Module C Multimodal Fusion")
    parser.add_argument("--paired-csv", required=True, help="CSV with columns: text, image_path, label")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    best_text = select_best_text_model(prefer_transformers=True)
    best_cnn = select_best_cnn_model()
    if not best_text or not best_cnn:
        raise RuntimeError("Both a trained text model and a trained CNN image model are required before fusion training.")

    with Path(args.paired_csv).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("Paired CSV contains no rows.")

    late_feats, early_feats, y = [], [], []
    text_clf = (
        TransformerTextClassifier(best_text["id"])
        if best_text["id"] != "tfidf_logreg"
        else None
    )

    for row in rows:
        txt = row["text"]
        img_path = Path(row["image_path"])
        lbl = BINARY_LABEL_TO_ID[row["label"].strip().upper()]
        t_pred = predict_text_best(txt, model_id=best_text["id"])
        i_pred = predict_image_best(img_path, model_id=best_cnn["id"])
        if t_pred.get("status") != "ok" or i_pred.get("status") != "ok":
            continue

        p_ft = float(t_pred["probabilities"]["FAKE"])
        p_fi = float(i_pred["probabilities"]["FAKE"])
        late_feats.append([p_ft, p_fi, float(t_pred["confidence"]), float(i_pred["confidence"]), abs(p_ft - p_fi)])
        y.append(lbl)

        if text_clf is not None:
            t_emb = text_clf.encode_embedding(txt)
            i_emb = extract_image_embedding(best_cnn["id"], img_path)
            early_feats.append(np.concatenate([t_emb, i_emb]).astype(np.float32))

    if len(y) < 4:
        raise RuntimeError("Need at least 4 valid paired samples to fit fusion classifiers.")

    (CHECKPOINTS_DIR / "fusion").mkdir(parents=True, exist_ok=True)
    meta_clf = LogisticRegression(random_state=RANDOM_SEED, class_weight="balanced")
    meta_clf.fit(np.array(late_feats), np.array(y))
    joblib.dump(meta_clf, LATE_FUSION_CKPT)
    print(f"Saved Late Fusion meta-classifier to {LATE_FUSION_CKPT}")

    if len(early_feats) == len(y) and len(early_feats) > 0:
        x_t = torch.from_numpy(np.stack(early_feats))
        y_t = torch.tensor(y, dtype=torch.long)
        in_dim = x_t.shape[1]
        mlp = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 2))
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(args.epochs):
            opt.zero_grad()
            loss = loss_fn(mlp(x_t), y_t)
            loss.backward()
            opt.step()
        torch.save({"input_dim": in_dim, "state_dict": mlp.state_dict()}, EARLY_FUSION_CKPT)
        print(f"Saved Early Fusion MLP to {EARLY_FUSION_CKPT}")


if __name__ == "__main__":
    main()
