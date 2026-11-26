from pathlib import Path

import torch
import torch.nn as nn
import open_clip
from PIL import Image


BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = BASE_DIR / "data/multimodal/consistency_coco/models"
CHECKPOINT_PATH = MODEL_DIR / "clip_consistency_mlp.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ConsistencyMLP(nn.Module):
    def __init__(self, input_dim=2049):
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


class CLIPConsistencyService:
    def __init__(self):
        self.device = DEVICE
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.classifier = None
        self.threshold = 0.5
        self.load_error = None



    def _load(self):
        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"Consistency checkpoint not found: {CHECKPOINT_PATH}"
            )

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k",
            device=self.device,
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.model.eval()

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=False,
        )

        if checkpoint.get("input_dim") != 2049:
            raise ValueError("Unexpected consistency model input dimension.")

        self.classifier = ConsistencyMLP(checkpoint["input_dim"]).to(self.device)
        self.classifier.load_state_dict(checkpoint["model_state_dict"])
        self.classifier.eval()
        self.threshold = float(checkpoint.get("threshold", 0.5))

    def predict(self, image_path: Path, text: str):
        if self.model is None and self.load_error is None:
            try:
                self._load()
            except Exception as exc:
                self.load_error = str(exc)

        if self.load_error:
            return {
                "status": "model_unavailable",
                "message": self.load_error,
            }

        if not image_path.exists():
            return {"status": "invalid_input", "message": "Image file not found."}

        try:
            with Image.open(image_path) as image:
                image_tensor = self.preprocess(image.convert("RGB")).unsqueeze(0)
            text_tokens = self.tokenizer([text])

            image_tensor = image_tensor.to(self.device)
            text_tokens = text_tokens.to(self.device)

            with torch.inference_mode():
                if self.device == "cuda":
                    with torch.autocast("cuda", dtype=torch.float16):
                        image_features = self.model.encode_image(image_tensor)
                        text_features = self.model.encode_text(text_tokens)
                else:
                    image_features = self.model.encode_image(image_tensor)
                    text_features = self.model.encode_text(text_tokens)

                image_features = image_features / image_features.norm(
                    dim=-1, keepdim=True
                )
                text_features = text_features / text_features.norm(
                    dim=-1, keepdim=True
                )

                difference = torch.abs(image_features - text_features)
                product = image_features * text_features
                cosine = torch.sum(image_features * text_features, dim=1, keepdim=True)

                features = torch.cat(
                    [
                        image_features,
                        text_features,
                        difference,
                        product,
                        cosine,
                    ],
                    dim=1,
                ).float()

                logit = self.classifier(features)
                match_probability = torch.sigmoid(logit).item()

            prediction = (
                "MATCH"
                if match_probability >= self.threshold
                else "MISMATCH"
            )

            return {
                "status": "ok",
                "prediction": prediction,
                "probabilities": {
                    "match": round(match_probability, 6),
                    "mismatch": round(1.0 - match_probability, 6),
                },
                "threshold": self.threshold,
                "clip_similarity": round(float(cosine.item()), 6),
                "model": "CLIP ViT-B-32 + Consistency MLP",
                "device": self.device,
                "limitation": (
                    "Checks image-text semantic consistency only. "
                    "Does not verify factual truth or authenticity."
                ),
            }

        except Exception as exc:
            return {
                "status": "inference_error",
                "message": str(exc),
            }


clip_consistency_service = CLIPConsistencyService()

