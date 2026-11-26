"""FastAPI routes for generating downloadable research reports from image deepfake evaluations."""

from __future__ import annotations

from fastapi import APIRouter

from app.cli_dataset import (
    get_dashboard_overview,
    get_dataset_summary,
    get_error_cases,
    get_text_dataset_summary,
)
from app.experiments.runner import list_experiments_status

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("")
def list_and_build_reports():
    overview = get_dashboard_overview()
    dataset = get_dataset_summary()
    text_dataset = get_text_dataset_summary()
    experiments = list_experiments_status()
    errors = get_error_cases()

    return {
        "generated_from_real_db": True,
        "dataset_summary": {
            "total_images": dataset["total_images"],
            "real_count": dataset["real_count"],
            "fake_count": dataset["fake_count"],
            "distributions": dataset["distributions"],
            "group_leakage_count": dataset["group_leakage_count"],
        },
        "text_dataset_summary": {
            "total_samples": text_dataset["total_samples"],
            "real_count": text_dataset["real_count"],
            "fake_count": text_dataset["fake_count"],
            "distributions": text_dataset["distributions"],
        },
        "text_models": overview.get("text_models"),
        "image_models": overview.get("checkpoints"),
        "fusion_models": overview.get("fusion_models"),
        "model_evaluations": overview["evaluations"],
        "experiments": experiments,
        "error_analysis_count": len(errors),
        "error_cases": errors,
    }
