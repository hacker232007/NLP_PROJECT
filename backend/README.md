# TruthLens AI — Python FastAPI Backend (Text, CNN Image & Multimodal Detection)

Modular Python 3.10/3.11 FastAPI backend supporting TruthLens AI's three primary detection functions (Text Detection, CNN Image Detection, Multimodal Fusion), preprocessing, explainability (Token Attribution & Grad-CAM), and evaluation.

## Setup & Installation

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run FastAPI Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

Verify health:

```bash
curl http://127.0.0.1:8001/health
```

## Training & Checkpoints

Train models using the reproducible Python training scripts (place checkpoints under `backend/checkpoints/`):

- Text Models (`backend/training/train_text_models.py` -> `backend/checkpoints/text/`):
  - `bert`, `roberta`, `distilbert`, `deberta_v3`, `tfidf_logreg.joblib`
- CNN Image Models (`backend/training/train_image_cnns.py` -> `backend/checkpoints/image/`):
  - `xception.pt` (XceptionNet)
  - `efficientnet_b0.pt` (EfficientNet-B0)
  - `resnet50.pt` (ResNet-50)
  - `densenet121.pt` (DenseNet-121 CNN)
- Multimodal Fusion (`backend/training/train_fusion.py` -> `backend/checkpoints/fusion/`):
  - `late_fusion_meta.joblib`, `early_fusion_mlp.pt`

The backend checks these checkpoints at runtime and reports `model_not_trained` / `prerequisites_missing` when weights are absent—never returning fabricated predictions.
