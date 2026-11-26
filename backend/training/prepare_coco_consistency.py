import json
import random
import csv
from pathlib import Path
from collections import defaultdict

SEED = 42
TOTAL_IMAGES = 4000

BASE = Path("data/multimodal/consistency_coco")
ANNOTATION_FILE = BASE / "annotations/annotations/captions_val2017.json"
IMAGE_DIR = BASE / "images/val2017"
OUTPUT_DIR = BASE / "processed"

random.seed(SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading COCO captions...")
with ANNOTATION_FILE.open("r", encoding="utf-8") as f:
    coco = json.load(f)

image_info = {
    item["id"]: item["file_name"]
    for item in coco["images"]
}

captions_by_image = defaultdict(list)
for item in coco["annotations"]:
    captions_by_image[item["image_id"]].append(item["caption"])

valid_ids = sorted(
    image_id for image_id in captions_by_image
    if image_id in image_info
    and (IMAGE_DIR / image_info[image_id]).is_file()
)

if len(valid_ids) < TOTAL_IMAGES:
    raise RuntimeError(f"Only {len(valid_ids)} valid images found.")

selected_ids = random.sample(valid_ids, TOTAL_IMAGES)
random.shuffle(selected_ids)

# Split by image ID before creating pairs.
train_end = int(TOTAL_IMAGES * 0.70)
val_end = train_end + int(TOTAL_IMAGES * 0.15)

split_ids = {
    "train": selected_ids[:train_end],
    "val": selected_ids[train_end:val_end],
    "test": selected_ids[val_end:],
}

rows = []

for split, ids in split_ids.items():
    for image_id in ids:
        correct_captions = captions_by_image[image_id]
        positive_caption = random.choice(correct_captions)

        negative_image_id = random.choice(
            [candidate for candidate in ids if candidate != image_id]
        )
        negative_caption = random.choice(captions_by_image[negative_image_id])

        image_path = str((IMAGE_DIR / image_info[image_id]).as_posix())

        rows.append({
            "sample_id": f"{split}_{image_id}_match",
            "image_id": image_id,
            "image_path": image_path,
            "text": positive_caption,
            "label": 1,
            "label_name": "MATCH",
            "split": split,
            "source_group": str(image_id),
            "caption_image_id": image_id,
        })

        rows.append({
            "sample_id": f"{split}_{image_id}_mismatch",
            "image_id": image_id,
            "image_path": image_path,
            "text": negative_caption,
            "label": 0,
            "label_name": "MISMATCH",
            "split": split,
            "source_group": str(image_id),
            "caption_image_id": negative_image_id,
        })

random.shuffle(rows)

output_csv = OUTPUT_DIR / "consistency_pairs.csv"
with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "dataset": "COCO 2017 Validation",
    "seed": SEED,
    "selected_images": TOTAL_IMAGES,
    "total_pairs": len(rows),
    "labels": {
        "MATCH": sum(r["label"] == 1 for r in rows),
        "MISMATCH": sum(r["label"] == 0 for r in rows),
    },
    "splits": {
        split: {
            "images": len(ids),
            "pairs": sum(r["split"] == split for r in rows),
        }
        for split, ids in split_ids.items()
    },
    "negative_sampling": "Different image caption, sampled within the same split",
    "note": "Random negatives are a baseline and may be easier than semantically hard negatives."
}

summary_file = OUTPUT_DIR / "dataset_summary.json"
summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\nDataset created successfully.")
print(json.dumps(summary, indent=2))
print(f"\nCSV: {output_csv}")
print(f"Summary: {summary_file}")
