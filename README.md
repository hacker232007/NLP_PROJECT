# TruthLens AI — Image-Based Deepfake Detection & Explainable Visual Verification

Research-oriented full-stack system combining a **React + TypeScript** verification workbench with a **Python FastAPI + PyTorch** vision deepfake detection backend.

## Architecture Overview

- **Frontend (`src/`)**: Responsive Light/Dark research dashboard with 9 modules: Dashboard, Image Analysis, Image Dataset Management, Model Comparison, Explainability (Grad-CAM), Experiment Center, Error Analysis, Research Reports, and About Project.
- **API Bridge (`server.ts`)**: Runs on port `3000`, serves the Vite frontend, proxies ML/inference requests to Python FastAPI (`PYTHON_BACKEND_URL`, default `http://127.0.0.1:8001`), runs `backend/app/cli_dataset.py` for ZIP/image ingestion and SQLite persistence, and handles server-side Gemini explanation synthesis (`@google/genai`) strictly grounded in Python model outputs.
- **Python ML Backend (`backend/`)**: FastAPI server with PyTorch & `timm` (`XceptionNet`, `EfficientNet-B0`, `ResNet-50`, `ViT-B/16`), OpenCV face detection/cropping & Laplacian blur quality assessment, `pytorch-grad-cam` spatial heatmaps, and SQLite persistence (`data/truthlens.db`).
- **Training Notebooks (`notebooks/`)**: Reproducible Colab/Jupyter pipelines `01_dataset_preprocessing.ipynb` through `04_gradcam_explainability.ipynb`.

## Commands to Run

### 1. Frontend + Node API Bridge (Port 3000)

```bash
npm install
npm run dev
```

### 2. Python FastAPI ML Backend (Port 8001)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

Optional environment variable to connect a remote/Colab FastAPI tunnel:

```bash
export PYTHON_BACKEND_URL="http://127.0.0.1:8001"
```

## Scientific Integrity Policy

- No CSV or JSON files are required to upload or manage image datasets; upload `.zip` folders organized by `REAL/` and `FAKE/` or individual `.jpg/.jpeg/.png/.webp` images.
- No fabricated accuracy numbers, synthetic evaluation tables, or dummy predictions.
- Untrained models explicitly report `model_not_trained`.
- Gemini API summarizes only verified Python model outputs and Grad-CAM evidence.
