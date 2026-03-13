.PHONY: install dev test lint format typecheck clean docker-build docker-up docker-down

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest tests/unit -v --tb=short

test-all:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/unit -v --tb=short --cov=edge_llm_forge --cov-report=term-missing

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

typecheck:
	mypy src/edge_llm_forge/

clean:
	rm -rf dist/ build/ *.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +

smoke:
	pytest tests/integration/test_pipeline_smoke.py -v --tb=short -m "not gpu"

# CLI shortcuts
data-ingest:
	forge data ingest --config configs/data/automotive.yaml

train:
	forge train --config configs/models/qwen2_05b.yaml

eval:
	forge eval --config configs/evaluation/edge_bench.yaml

dashboard:
	streamlit run src/edge_llm_forge/serving/dashboard/app.py

api:
	uvicorn edge_llm_forge.serving.api.main:app --reload --port 8000

# Docker commands
docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f
