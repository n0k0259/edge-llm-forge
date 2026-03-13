"""FastAPI application for Edge LLM Forge."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Edge LLM Forge API",
    version="0.1.0",
    description="API for privacy-safe dataset curation, small LLM fine-tuning, and evaluation",
)


# --- Response Models ---


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str


class TrainRequest(BaseModel):
    """Training request."""

    config_path: str = Field(
        default="configs/models/qwen2_05b.yaml",
        description="Path to training config file",
    )


class TrainResponse(BaseModel):
    """Training response."""

    status: str
    job_id: str
    message: str


class EvalRequest(BaseModel):
    """Evaluation request."""

    model_path: str = Field(..., description="Path to model directory")
    config_path: str = Field(
        default="configs/evaluation/edge_bench.yaml",
        description="Path to evaluation config file",
    )


class EvalResponse(BaseModel):
    """Evaluation response."""

    status: str
    job_id: str
    message: str


class ModelListResponse(BaseModel):
    """Model list response."""

    models: list[dict]


class DataIngestRequest(BaseModel):
    """Data ingestion request."""

    config_path: str = Field(
        default="configs/data/automotive.yaml",
        description="Path to data config file",
    )


class DataIngestResponse(BaseModel):
    """Data ingestion response."""

    status: str
    job_id: str
    message: str


# --- Endpoints ---


@app.get("/", response_model=HealthResponse)
async def root() -> HealthResponse:
    """Root endpoint."""
    return HealthResponse(status="healthy", version="0.1.0")


@app.get("/api/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="healthy", version="0.1.0")


@app.post("/api/v1/train", response_model=TrainResponse)
async def start_training(req: TrainRequest) -> TrainResponse:
    """Start a training job.

    Args:
        req: Training request with config path

    Returns:
        Training response with job ID
    """
    job_id = str(uuid.uuid4())

    # TODO: Implement actual training logic
    # For now, just return a queued response

    return TrainResponse(
        status="accepted",
        job_id=job_id,
        message=f"Training job queued with config: {req.config_path}",
    )


@app.post("/api/v1/eval", response_model=EvalResponse)
async def start_eval(req: EvalRequest) -> EvalResponse:
    """Start an evaluation job.

    Args:
        req: Evaluation request with model path and config

    Returns:
        Evaluation response with job ID
    """
    # Validate model path exists
    model_path = Path(req.model_path)
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model not found: {req.model_path}")

    job_id = str(uuid.uuid4())

    # TODO: Implement actual evaluation logic

    return EvalResponse(
        status="accepted",
        job_id=job_id,
        message=f"Evaluation job queued for model: {req.model_path}",
    )


@app.get("/api/v1/models", response_model=ModelListResponse)
async def list_models() -> ModelListResponse:
    """List all registered models.

    Returns:
        List of registered models
    """
    # TODO: Connect to actual registry
    # For now, return empty list

    return ModelListResponse(models=[])


@app.post("/api/v1/data/ingest", response_model=DataIngestResponse)
async def ingest_data(req: DataIngestRequest) -> DataIngestResponse:
    """Start a data ingestion job.

    Args:
        req: Data ingestion request with config path

    Returns:
        Data ingestion response with job ID
    """
    job_id = str(uuid.uuid4())

    # TODO: Implement actual data ingestion logic

    return DataIngestResponse(
        status="accepted",
        job_id=job_id,
        message=f"Data ingestion job queued with config: {req.config_path}",
    )


@app.post("/api/v1/data/build")
async def build_data(req: DataIngestRequest) -> DataIngestResponse:
    """Build instruction/preference/synthetic datasets.

    Args:
        req: Data build request with config path

    Returns:
        Data build response with job ID
    """
    job_id = str(uuid.uuid4())

    # TODO: Implement actual dataset building logic

    return DataIngestResponse(
        status="accepted",
        job_id=job_id,
        message=f"Dataset building job queued with config: {req.config_path}",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
