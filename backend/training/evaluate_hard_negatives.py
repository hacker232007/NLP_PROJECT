import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

BASE = Path("data/multimodal/consistency_coco")
CSV_PATH = BASE / "processed/consistency_pairs.csv"
EMBED_PATH = BASE / "embeddings/coco_clip_embeddings.npz"
MODEL_PATH = BASE / "models/clip_consistency_mlp.pt"
BASELINE_PATH = BASE / "models/clip_similarity_baseline.joblib"

REPORT_DIR = BASE / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

print("Loading test data and embeddings...")
df = pd.read_csv(CSV_PATH)
test_df = df[(df["split"] == "test") & (df["label"] == 1)].copy()
test_df = test_df.sort_values("image_id").reset_index(drop=True)

with np.load(EMBED_PATH) as data:
    all_image_ids = data["image_ids"].astype(np.int64)
    all_image_vectors = data["image_embeddings"].astype(np.float32)
    all_texts = data["texts"].astype(str)
    all_text_vectors = data["text_embeddings"].astype(np.float32)

image_lookup = {
    int(image_id): all_image_vectors[i]
    for i, image_id in enumerate(all_image_ids)
}
text_lookup = {
    text: all_text_vectors[i]
    for i, text in enumerate(all_texts)
}

image_ids = test_df["image_id"].astype(int).tolist()
image_matrix = np.stack([image_lookup[i] for i in image_ids])

# Find the most visually similar DIFFERENT test image.
similarity_matrix = image_matrix @ image_matrix.T
np.fill_diagonal(similarity_matrix, -np.inf)
nearest_indices = np.argmax(similarity_matrix, axis=1)

print("Creating visually similar image-caption mismatches...")
rows = []

for i, row in test_df.iterrows():
    source_index = int(nearest_indices[i])
    source_row = test_df.iloc[source_index]

    rows.append({
        "image_id": int(row["image_id"]),
        "caption_image_id": int(row["image_id"]),
        "text": str(row["text"]),
        "label": 1,
        "label_name": "MATCH",
        "image_similarity": 1.0,
    })

    rows.append({
        "image_id": int(row["image_id"]),
        "caption_image_id": int(source_row["image_id"]),
        "text": str(source_row["text"]),
        "label": 0,
        "label_name": "MISMATCH",
        "image_similarity": float(similarity_matrix[i, source_index]),
    })

benchmark = pd.DataFrame(rows)
benchmark_path = BASE / "processed/hard_negative_benchmark.csv"
benchmark.to_csv(benchmark_path, index=False, encoding="utf-8-sig")

print("Benchmark pairs:", len(benchmark))
print("Positive pairs:", int((benchmark["label"] == 1).sum()))
print("Hard negative pairs:", int((benchmark["label"] == 0).sum()))

# Build the same 2049-dimensional features used during training.
image_features = np.stack([
    image_lookup[int(row.image_id)]
    for row in benchmark.itertuples(index=False)
])
text_features = np.stack([
    text_lookup[str(row.text)]
    for row in benchmark.itertuples(index=False)
])

cosine = np.sum(image_features * text_features, axis=1)

features = np.concatenate([
    image_features,
    text_features,
    np.abs(image_features - text_features),
    image_features * text_features,
    cosine.reshape(-1, 1),
], axis=1).astype(np.float32)

labels = benchmark["label"].to_numpy(dtype=np.int64)

print("\nLoading trained models...")
checkpoint = torch.load(
    MODEL_PATH, map_location=device, weights_only=False
)

model = ConsistencyMLP(checkpoint["input_dim"]).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

with torch.inference_mode():
    probabilities = torch.sigmoid(
        model(torch.from_numpy(features).to(device))
    ).cpu().numpy()

predictions = (probabilities >= 0.5).astype(int)

baseline = joblib.load(BASELINE_PATH)
baseline_probabilities = baseline.predict_proba(
    cosine.reshape(-1, 1)
)[:, 1]
baseline_predictions = (baseline_probabilities >= 0.5).astype(int)

def evaluate(y, prob, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "roc_auc": float(roc_auc_score(y, prob)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }

results = {
    "benchmark": "COCO visually similar image hard negatives",
    "samples": len(labels),
    "positive_pairs": int((labels == 1).sum()),
    "hard_negative_pairs": int((labels == 0).sum()),
    "average_nearest_image_similarity": float(
        benchmark[benchmark["label"] == 0]["image_similarity"].mean()
    ),
    "cosine_baseline": evaluate(
        labels, baseline_probabilities, baseline_predictions
    ),
    "multimodal_mlp": evaluate(labels, probabilities, predictions),
    "limitation": (
        "Automatically generated hard negatives are not human-verified. "
        "Some captions may also describe the target image."
    ),
}

report_path = REPORT_DIR / "hard_negative_metrics.json"
report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

print("\n========== HARD-NEGATIVE RESULTS ==========")
print(json.dumps(results, indent=2))
print("\nBenchmark CSV:", benchmark_path)
print("Metrics:", report_path)
