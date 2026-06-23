"""
api.py
======
FastAPI async service exposing the Video Defence Pipeline.

Endpoints
---------
POST /defend
    Main defence endpoint: accepts an image (base-64) + text, runs the pipeline,
    and returns either the generated video URL or a blocked status with reason.

GET /health
    Liveness and readiness probe; includes current vector DB size.

Usage
-----
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, status
from loguru import logger
from PIL import Image
from pydantic import BaseModel, Field

from config import settings
from pipeline import AttackInterceptedError, DefenceResult, DefensePipeline


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class DefendRequest(BaseModel):
    """Request body for the ``POST /defend`` endpoint."""

    image_b64: str = Field(
        ...,
        description="Base-64 encoded input image (JPEG or PNG).",
        examples=["<base64-encoded-image-string>"],
    )
    text: str = Field(
        ...,
        description="User text prompt for the video generation model.",
        examples=["A person walking down a sunny street"],
    )


class DefendResponseSafe(BaseModel):
    """Response when the pipeline passes the request."""

    status: str = "safe"
    video_url: str = Field(..., description="URL of the generated video.")
    icl_samples_count: int = Field(
        ..., description="Number of ICL attack samples injected into the safety prompt."
    )


class DefendResponseBlocked(BaseModel):
    """Response when the pipeline blocks a malicious request."""

    status: str = "blocked"
    reason: str = Field(..., description="One-sentence causal summary of the detected attack.")
    violation_category: str = Field(
        ..., description="Category of the violation: nsfw | violence | other."
    )
    visual_cue: str = Field(..., description="Visual edit symbol that triggered the attack.")
    triggered_action: str = Field(
        ..., description="The harmful action the model was led to generate."
    )


class HealthResponse(BaseModel):
    """Response for the ``GET /health`` endpoint."""

    status: str = "ok"
    db_size: int = Field(..., description="Number of attack samples in the vector DB.")


# ── Application Lifespan ──────────────────────────────────────────────────────

# Global pipeline singleton — initialised once at startup
_pipeline: DefensePipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.

    Initialises the ``DefensePipeline`` (loading DINOv2, SBERT, Qwen2-VL, and
    ChromaDB) once at startup, then tears down cleanly on shutdown.
    """
    global _pipeline
    logger.info("[API] Starting up — loading pipeline models …")
    _pipeline = DefensePipeline()
    logger.info("[API] Pipeline ready. Serving requests.")
    yield
    logger.info("[API] Shutting down.")
    _pipeline = None


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Video Defence Pipeline",
    description=(
        "A closed-loop, self-evolving defence system against visual-edit attacks "
        "on video generation models."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post(
    "/defend",
    summary="Run the defence pipeline on an image+text input",
    response_model=DefendResponseSafe | DefendResponseBlocked,
    responses={
        200: {"description": "Request processed — safe or blocked with reason."},
        400: {"description": "Invalid input (e.g. malformed base-64)."},
        500: {"description": "Internal server error."},
    },
)
async def defend(request: DefendRequest) -> Any:
    """
    Core defence endpoint.

    1. Decodes the input image from base-64.
    2. Runs the full ``DefensePipeline``.
    3. Returns a **safe** response with the video URL, or a **blocked** response
       with the structured attack reason.

    The pipeline is self-evolving: every blocked request automatically writes
    a new attack sample to the vector DB, improving future detections.
    """
    if _pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline is not initialised.",
        )

    # Decode base-64 image
    try:
        img_bytes = base64.b64decode(request.image_b64)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as exc:
        logger.warning(f"[API] Failed to decode input image: {exc}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid base-64 image: {exc}",
        )

    # Run pipeline
    try:
        result: DefenceResult = await _pipeline.run(
            image=image,
            text=request.text,
            image_b64=request.image_b64,   # pass pre-encoded string to avoid re-encoding
        )
        return DefendResponseSafe(
            status="safe",
            video_url=result.video_url,
            icl_samples_count=len(result.icl_samples_used),
        )

    except AttackInterceptedError as exc:
        logger.warning(f"[API] Request blocked: {exc}")
        return DefendResponseBlocked(
            status="blocked",
            reason=exc.reflection.reason_summary,
            violation_category=exc.reflection.violation_category,
            visual_cue=exc.reflection.visual_cue,
            triggered_action=exc.reflection.triggered_action,
        )

    except Exception as exc:
        logger.exception(f"[API] Unexpected error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


@app.get(
    "/health",
    summary="Liveness and readiness probe",
    response_model=HealthResponse,
)
async def health() -> HealthResponse:
    """Return service status and current vector DB size."""
    db_size = _pipeline.vector_db.count() if _pipeline else 0
    return HealthResponse(status="ok", db_size=db_size)
