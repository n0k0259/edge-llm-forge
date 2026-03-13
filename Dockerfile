# Multi-stage Dockerfile for Edge LLM Forge

# Builder stage
FROM python:3.10-slim AS builder

WORKDIR /app

# Copy project files
COPY pyproject.toml .
COPY src/ src/

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# Runtime stage
FROM python:3.10-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /app .

# Copy configs
COPY configs/ configs/

# Create directories for data and output
RUN mkdir -p /app/data /app/output /app/logs

# Expose ports
EXPOSE 8000 8501

# Default command (FastAPI)
CMD ["uvicorn", "edge_llm_forge.serving.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
