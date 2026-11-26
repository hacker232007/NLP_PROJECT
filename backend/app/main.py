"""
TruthLens AI â€” Python FastAPI Entry Point (Phase 2 Backend Foundation).

Run locally or in Colab via:
    cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
"""

from __future__ import annotations

import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api import (  # noqa: E402
    routes_analysis,
    routes_consistency,
    routes_dataset,
    routes_experiments,
    routes_explainability,
    routes_models,
    routes_reports,
    routes_text_models,
)
from app.config import CORS_ORIGINS, ensure_directories  # noqa: E402
from app.database.db import init_db  # noqa: E402
from app.logging_config import logger  # noqa: E402


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_directories()
    init_db()
    logger.info("TruthLens AI FastAPI backend initialized (SQLite + checkpoint registries ready).")
    yield
    logger.info("TruthLens AI FastAPI backend shutting down.")


app = FastAPI(
    title="TruthLens AI â€” Multimodal Deepfake & Fake Content Detection API",
    description=(
        "Modular Python FastAPI backend supporting Text Detection (NLP), "
        "Image Detection (CNNs), and Multimodal Fusion with SQLite persistence."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS if "*" not in CORS_ORIGINS else ["*"],
    allow_credentials="*" not in CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning("Validation error on %s %s: %s", request.method, request.url.path, exc.errors())
    return JSONResponse(
        status_code=422,
        content={
            "status": "validation_error",
            "error": "Request input validation failed.",
            "details": exc.errors(),
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning("HTTP %s on %s %s: %s", exc.status_code, request.method, request.url.path, exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "error": str(exc.detail),
            "detail": exc.detail,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={
            "status": "internal_error",
            "error": "Internal backend error while processing detection request.",
        },
    )


app.include_router(routes_models.router)
app.include_router(routes_dataset.router)
app.include_router(routes_analysis.router)
app.include_router(routes_consistency.router)
app.include_router(routes_experiments.router)
app.include_router(routes_explainability.router)
app.include_router(routes_reports.router)
app.include_router(routes_text_models.router)

