"""Module A — Text-Based Fake Content Detection Models (4 Transformers + TF-IDF Baseline)."""

from app.models.text.text_models import (
    TransformerTextClassifier,
    get_text_model_specs,
    predict_text_transformer,
    update_text_model_status,
)
from app.models.text.tfidf_baseline import (
    TfidfLogRegBaseline,
    predict_tfidf_baseline,
    train_tfidf_baseline,
)

__all__ = [
    "TransformerTextClassifier",
    "TfidfLogRegBaseline",
    "get_text_model_specs",
    "predict_text_transformer",
    "predict_tfidf_baseline",
    "train_tfidf_baseline",
    "update_text_model_status",
]
