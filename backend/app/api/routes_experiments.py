"""FastAPI routes for mandatory experiments, error analysis, and results."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.cli_dataset import get_dashboard_overview, get_error_cases
from app.experiments.runner import list_experiments_status, run_experiment

router = APIRouter(tags=["experiments"])


class RunExperimentRequest(BaseModel):
    experiment_key: str


@router.get("/experiments")
def get_experiments():
    return {"experiments": list_experiments_status()}


@router.post("/experiments/run")
def trigger_experiment(req: RunExperimentRequest):
    return run_experiment(req.experiment_key)


@router.get("/experiments/results")
def get_experiment_results():
    overview = get_dashboard_overview()
    return {
        "evaluations": overview["evaluations"],
        "experiments": overview["latest_experiments"],
    }


@router.get("/error-analysis")
def error_analysis():
    cases = get_error_cases()
    return {
        "total_cases": len(cases),
        "minimum_target": 15,
        "cases": cases,
    }
