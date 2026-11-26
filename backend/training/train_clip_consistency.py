import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)

SEED = 42
EPOCHS = 40
BATCH_SIZE = 128
PATIENCE = 7

BASE = Path("data/multimodal/consistency_coco")
CSV_PATH = BASE / "processed/consistency_pairs.csv"
EMBED_PATH = BASE / "embeddings/coco_clip_embeddings.npz"
MODEL_DIR = BASE / "models"
REPORT_DIR = BASE / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", device)

print("\nLoading dataset and CLIP embeddings...")
df = pd.read_csv(CSV_PATH)

with np.load(EMBED_PATH) as data:
    image_ids = data["image_ids"].astype(np.int64)
    image_vectors = data["image_embeddings"].astype(np.float32)
    texts = data["texts"].astype(str)
    text_vectors = data["text_embeddings"].astype(np.float32)

image_lookup = {
    int(image_id): image_vectors[i]
    for i, image_id in enumerate(image_ids)
}
text_lookup = {
    text: text_vectors[i]
    for i, text in enumerate(texts)
}

print("Building image-text pair features...")
image_features = []
text_features = []
labels = []
splits = []

for row in df.itertuples(index=False):
    image_vector = image_lookup[int(row.image_id)]
    text_vector = text_lookup[str(row.text)]

    image_features.append(image_vector)
    text_features.append(text_vector)
    labels.append(int(row.label))
    splits.append(str(row.split))

image_features = np.asarray(image_features, dtype=np.float32)
text_features = np.asarray(text_features, dtype=np.float32)
labels = np.asarray(labels, dtype=np.int64)
splits = np.asarray(splits)

cosine_scores = np.sum(image_features * text_features, axis=1)

# Baseline: one-dimensional CLIP cosine similarity.
print("\nTraining cosine similarity baseline...")
baseline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000, random_state=SEED)
)
baseline.fit(cosine_scores[splits == "train"].reshape(-1, 1),
             labels[splits == "train"])

joblib.dump(baseline, MODEL_DIR / "clip_similarity_baseline.joblib")

# Pair-level multimodal features.
# 512 image + 512 text + 512 absolute difference
# + 512 elementwise product + 1 cosine similarity = 2049.
pair_features = np.concatenate(
    [
        image_features,
        text_features,
        np.abs(image_features - text_features),
        image_features * text_features,
        cosine_scores.reshape(-1, 1),
    ],
    axis=1,
).astype(np.float32)

train_mask = splits == "train"
val_mask = splits == "val"
test_mask = splits == "test"

X_train = torch.from_numpy(pair_features[train_mask])
y_train = torch.from_numpy(labels[train_mask]).long()
X_val = torch.from_numpy(pair_features[val_mask])
y_val = labels[val_mask]
X_test = torch.from_numpy(pair_features[test_mask])
y_test = labels[test_mask]

print("Feature dimension:", pair_features.shape[1])
print("Train:", len(X_train), "Validation:", len(X_val), "Test:", len(X_test))

class ConsistencyMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(1)

model = ConsistencyMLP(pair_features.shape[1]).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.001, weight_decay=1e-4
)
criterion = nn.BCEWithLogitsLoss()

train_loader = DataLoader(
    TensorDataset(X_train, y_train.float()),
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
)

X_val_device = X_val.to(device)
best_f1 = -1.0
best_state = None
best_epoch = 0
patience_counter = 0

print("\nTraining multimodal MLP...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    with torch.inference_mode():
        val_prob = torch.sigmoid(model(X_val_device)).cpu().numpy()

    val_pred = (val_prob >= 0.5).astype(int)
    val_f1 = f1_score(y_val, val_pred, average="macro")

    avg_loss = total_loss / max(1, len(train_loader))
    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Loss: {avg_loss:.4f} | Val Macro F1: {val_f1:.4f}"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_epoch = epoch
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        patience_counter = 0
    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("Early stopping triggered.")
        break

if best_state is None:
    raise RuntimeError("No valid MLP checkpoint was produced.")

model.load_state_dict(best_state)
model.eval()

with torch.inference_mode():
    test_prob = torch.sigmoid(
        model(X_test.to(device))
    ).cpu().numpy()

test_pred = (test_prob >= 0.5).astype(int)

with torch.inference_mode():
    baseline_prob = baseline.predict_proba(
        cosine_scores[test_mask].reshape(-1, 1)
    )[:, 1]

baseline_pred = (baseline_prob >= 0.5).astype(int)

def evaluate(y_true, probability, prediction):
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro")),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "confusion_matrix": confusion_matrix(y_true, prediction).tolist(),
        "classification_report": classification_report(
            y_true, prediction,
            target_names=["MISMATCH", "MATCH"],
            output_dict=True,
            zero_division=0,
        ),
    }

results = {
    "dataset": "COCO 2017 image-text consistency",
    "seed": SEED,
    "best_epoch": best_epoch,
    "best_validation_macro_f1": float(best_f1),
    "test_samples": int(test_mask.sum()),
    "baseline_cosine_similarity": evaluate(
        y_test, baseline_prob, baseline_pred
    ),
    "multimodal_mlp": evaluate(
        y_test, test_prob, test_pred
    ),
    "feature_dimension": int(pair_features.shape[1]),
    "model": "CLIP ViT-B-32 frozen embeddings + MLP",
    "negative_sampling": "Random different-image captions within each split",
}

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_dim": pair_features.shape[1],
        "architecture": "ConsistencyMLP",
        "clip_model": "ViT-B-32",
        "clip_pretrained": "laion2b_s34b_b79k",
        "best_epoch": best_epoch,
        "threshold": 0.5,
    },
    MODEL_DIR / "clip_consistency_mlp.pt",
)

report_path = REPORT_DIR / "consistency_training_metrics.json"
report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

print("\n========== TEST RESULTS ==========")
print(json.dumps(results, indent=2))
print("\nSaved MLP:", MODEL_DIR / "clip_consistency_mlp.pt")
print("Saved baseline:", MODEL_DIR / "clip_similarity_baseline.joblib")
print("Saved report:", report_path)
