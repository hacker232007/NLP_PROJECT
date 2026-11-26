import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image
from tqdm import tqdm

BASE = Path("data/multimodal/consistency_coco")
CSV_PATH = BASE / "processed/consistency_pairs.csv"
OUTPUT_DIR = BASE / "embeddings"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8
MODEL_NAME = "ViT-B-32"
PREFERRED_WEIGHTS = [
    "laion2b_s34b_b79k",
    "openai",
]

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    df = pd.read_csv(CSV_PATH)
    images = (
        df[["image_id", "image_path"]]
        .drop_duplicates("image_id")
        .sort_values("image_id")
        .reset_index(drop=True)
    )

    texts = sorted(df["text"].dropna().astype(str).unique().tolist())

    print("Unique images:", len(images))
    print("Unique captions:", len(texts))

    available = [
        pretrained
        for name, pretrained in open_clip.list_pretrained()
        if name == MODEL_NAME
    ]

    if not available:
        raise RuntimeError(f"No pretrained weights found for {MODEL_NAME}")

    pretrained = next(
        (p for p in PREFERRED_WEIGHTS if p in available),
        available[0]
    )

    print(f"Loading {MODEL_NAME} ({pretrained})...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME,
        pretrained=pretrained,
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()

    def encode_image_batch(batch_paths):
        tensors = []
        for path in batch_paths:
            with Image.open(path) as image:
                tensors.append(preprocess(image.convert("RGB")))
        batch = torch.stack(tensors).to(device)

        with torch.inference_mode():
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    features = model.encode_image(batch)
            else:
                features = model.encode_image(batch)

            features = features / features.norm(dim=-1, keepdim=True)

        return features.float().cpu().numpy()

    image_embeddings = []
    image_ids = images["image_id"].tolist()
    image_paths = images["image_path"].tolist()

    for start in tqdm(range(0, len(image_paths), BATCH_SIZE), desc="Encoding images"):
        batch_paths = image_paths[start:start + BATCH_SIZE]
        image_embeddings.append(encode_image_batch(batch_paths))

    image_embeddings = np.concatenate(image_embeddings, axis=0)

    text_embeddings = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="Encoding captions"):
        batch_texts = texts[start:start + BATCH_SIZE]
        tokens = tokenizer(batch_texts).to(device)

        with torch.inference_mode():
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    features = model.encode_text(tokens)
            else:
                features = model.encode_text(tokens)

            features = features / features.norm(dim=-1, keepdim=True)

        text_embeddings.append(features.float().cpu().numpy())

    text_embeddings = np.concatenate(text_embeddings, axis=0)

    output_file = OUTPUT_DIR / "coco_clip_embeddings.npz"
    np.savez_compressed(
        output_file,
        image_ids=np.asarray(image_ids),
        image_embeddings=image_embeddings,
        texts=np.asarray(texts),
        text_embeddings=text_embeddings,
    )

    metadata = {
        "model": MODEL_NAME,
        "pretrained_weights": pretrained,
        "device": device,
        "batch_size": BATCH_SIZE,
        "unique_images": len(image_ids),
        "unique_captions": len(texts),
        "embedding_dimension": int(image_embeddings.shape[1]),
        "normalized": True,
    }

    (OUTPUT_DIR / "embedding_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nEmbedding extraction completed.")
    print(json.dumps(metadata, indent=2))
    print("Saved:", output_file)

if __name__ == "__main__":
    main()
